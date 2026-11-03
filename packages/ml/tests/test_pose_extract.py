from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from safe_guard_core.poses import NUM_LANDMARKS, PoseSequence
from safe_guard_ml.extract import FramePose, extract_one, pose_file
from safe_guard_ml.fixtures import make_fixture_dataset
from safe_guard_ml.index import Clip, ClipIndex
from safe_guard_ml.pose import PoseConfig, fetch_pose_model, sha256_file
from safe_guard_ml.qa import assess, longest_gap_s, render_skeleton

cv2 = pytest.importorskip("cv2")


def _write_video(path: Path, n: int = 30, fps: float = 15.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), fps, (64, 48))
    for i in range(n):
        frame = np.full((48, 64, 3), (i * 8) % 255, dtype=np.uint8)
        w.write(frame)
    w.release()


class FakeLandmarker:
    """Detects a person in every frame except every fifth; records timestamps."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def detect(self, rgb: np.ndarray, t_ms: int) -> FramePose | None:
        assert rgb.ndim == 3
        assert rgb.shape[2] == 3
        self.calls.append(t_ms)
        if len(self.calls) % 5 == 0:
            return None
        return FramePose(
            landmarks=np.full((NUM_LANDMARKS, 3), 0.5, dtype=np.float32),
            visibility=np.full((NUM_LANDMARKS,), 0.9, dtype=np.float32),
        )


def _clip(video_rel: str) -> Clip:
    return Clip(
        clip_id="d/c1",
        dataset="d",
        video=video_rel,
        group="g",
        fps=15,
        n_frames=30,
        width=64,
        height=48,
        fall_label="descent",
    )


def test_extract_one_writes_and_caches(tmp_path: Path) -> None:
    data, poses = tmp_path / "data", tmp_path / "poses"
    _write_video(data / "raw" / "c1.avi")
    clip = _clip("raw/c1.avi")
    fakes: list[FakeLandmarker] = []

    @contextlib.contextmanager
    def factory() -> Iterator[FakeLandmarker]:
        fakes.append(FakeLandmarker())
        yield fakes[-1]

    res = extract_one(clip, data, poses, "model-sha", factory)
    assert res.status == "extracted", res.error
    seq = PoseSequence.load(pose_file(poses, clip))
    assert len(seq) == 30
    assert seq.detection_rate == pytest.approx(24 / 30)
    assert np.all(np.diff(fakes[0].calls) > 0)
    assert seq.meta["video_sha256"] == sha256_file(data / "raw" / "c1.avi")
    assert np.isnan(seq.landmarks[4]).all()

    assert extract_one(clip, data, poses, "model-sha", factory).status == "cached"
    assert extract_one(clip, data, poses, "other-model", factory).status == "extracted"
    assert len(fakes) == 2


def test_extract_one_reports_failures(tmp_path: Path) -> None:
    res = extract_one(_clip("raw/missing.avi"), tmp_path, tmp_path / "p", "m", FakeLandmarker)  # type: ignore[arg-type]
    assert res.status == "failed"
    assert "missing.avi" in res.error


def test_qa_and_render(tmp_path: Path) -> None:
    n = 50
    pres = np.ones(n, dtype=np.float32)
    pres[10:30] = 0  # 20 missing frames at 25 fps
    seq = PoseSequence(
        t_ms=np.arange(n, dtype=np.int64) * 40,
        landmarks=np.full((n, NUM_LANDMARKS, 3), 0.5, dtype=np.float32),
        visibility=np.full((n, NUM_LANDMARKS), 0.9, dtype=np.float32),
        presence=pres,
    )
    assert longest_gap_s(seq) == pytest.approx(0.84)
    qa = assess("d/c", seq)
    assert qa.flagged
    assert any("detection rate" in r for r in qa.reasons)

    video = tmp_path / "v.avi"
    _write_video(video, n=n, fps=25)
    out = render_skeleton(video, seq, tmp_path / "overlay.mp4")
    assert out.exists()
    assert out.stat().st_size > 0


def test_fetch_pose_model_records_and_checks_hash(tmp_path: Path) -> None:
    src = tmp_path / "src.task"
    src.write_bytes(b"fake model bytes")
    cfg_path = tmp_path / "pose.yaml"
    cfg_path.write_text(
        "# comment kept\nmodel:\n  name: plm\n  version: 1\n"
        f"  url: {src.as_uri()}\n  sha256: null\n"
    )
    data = tmp_path / "data"
    path, sha = fetch_pose_model(cfg_path, data)
    assert path.read_bytes() == b"fake model bytes"
    cfg = PoseConfig.load(cfg_path)
    assert cfg.model.sha256 == sha
    assert cfg.model_id == f"plm-v1-{sha[:8]}"
    assert "# comment kept" in cfg_path.read_text(encoding="utf-8")

    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        fetch_pose_model(cfg_path, data)


def test_fixture_dataset(tmp_path: Path) -> None:
    idx = make_fixture_dataset(tmp_path / "poses", tmp_path / "index.jsonl", n_per_class=5)
    assert len(idx) == 15
    back = ClipIndex.read_jsonl(tmp_path / "index.jsonl")
    falls = [c for c in back if c.has_fall]
    assert len(falls) == 5
    assert {c.split for c in falls} == {"train", "val", "test"}
    seq = PoseSequence.load(tmp_path / "poses" / f"{falls[0].clip_id}.npz")
    assert len(seq) == falls[0].n_frames
    # The hip ends far lower (closer to the floor line) after the fall than before it.
    hip_y = np.nanmean(seq.landmarks[:, 23:25, 1], axis=1)
    assert hip_y[-1] - hip_y[0] > 0.2


def test_box_agreement_counts_ghosts(tmp_path: Path) -> None:
    n = 10
    lms = np.full((n, NUM_LANDMARKS, 3), 0.5, dtype=np.float32)
    lms[5:, :, 0] = 0.05  # last five poses are far left of the person box
    pres = np.ones(n, dtype=np.float32)
    pres[0] = 0
    seq = PoseSequence(
        t_ms=np.arange(n, dtype=np.int64) * 40,
        landmarks=lms,
        visibility=np.full((n, NUM_LANDMARKS), 0.9, dtype=np.float32),
        presence=pres,
    )
    boxes = {i: (0.4, 0.3, 0.6, 0.8) for i in range(n)}
    qa = assess("d/c", seq, boxes=boxes)
    assert qa.box_frames == 10
    assert qa.on_person_rate == pytest.approx(0.4)
    assert qa.ghost_rate == pytest.approx(0.5)
    assert any("outside the person box" in r for r in qa.reasons)
    assert assess("d/c", seq).ghost_rate is None


def test_person_boxes_from_annotations(tmp_path: Path) -> None:
    from safe_guard_ml.boxes import person_boxes

    cau = tmp_path / "raw" / "Subject.1" / "Walk"
    cau.mkdir(parents=True)
    (cau / "WalkS1.avi").write_bytes(b"")
    (cau / "cas100001.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    (cau / "cas100002.txt").write_text("0 0.6 0.5 0.2 0.4\n")
    clip = Clip(
        clip_id="caucafall/s01/walk",
        dataset="caucafall",
        video="raw/Subject.1/Walk/WalkS1.avi",
        group="S01",
        fps=20,
        n_frames=2,
        width=720,
        height=480,
        fall_label="onset_to_end",
    )
    boxes = person_boxes(clip, tmp_path)
    assert boxes[0] == pytest.approx((0.4, 0.3, 0.6, 0.7))
    assert boxes[1][0] == pytest.approx(0.5)

    le = tmp_path / "raw" / "LE2i" / "Home_01"
    (le / "Videos").mkdir(parents=True)
    (le / "Annotation_files").mkdir()
    (le / "Videos" / "video (1).avi").write_bytes(b"")
    (le / "Annotation_files" / "video (1).txt").write_text("48\n80\n1,1,32,24,64,72\n2,0,0,0,0,0\n")
    clip2 = Clip(
        clip_id="le2i/home_01/video_01",
        dataset="le2i",
        video="raw/LE2i/Home_01/Videos/video (1).avi",
        group="g",
        fps=25,
        n_frames=100,
        width=320,
        height=240,
        fall_label="descent",
    )
    assert person_boxes(clip2, tmp_path) == {0: pytest.approx((0.1, 0.1, 0.2, 0.3))}
