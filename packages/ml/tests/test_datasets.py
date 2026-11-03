from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from safe_guard_ml.config import DatasetConfig
from safe_guard_ml.datasets import scan_dataset
from safe_guard_ml.datasets.caucafall import read_frame_labels
from safe_guard_ml.datasets.le2i import parse_annotation
from safe_guard_ml.video import VideoInfo

from .conftest import write_video_stub

Probe = Callable[[Path], VideoInfo]


def _cfg(**kw: object) -> DatasetConfig:
    return DatasetConfig.model_validate(kw)


# --------------------------------------------------------------------------- CAUCAFall
def _caucafall_folder(root: Path, subject: int, activity: str, labels: list[int]) -> Path:
    folder = root / f"Subject.{subject}" / activity
    write_video_stub(folder / f"{activity.replace(' ', '')}S{subject}.avi", 20, len(labels))
    (folder / "classes.txt").write_text("nofall\nfall\n")
    for i, c in enumerate(labels, start=1):
        (folder / f"cas{subject}{i:05d}.txt").write_text(f"{c} 0.5 0.5 0.2 0.4\n")
    return folder


def test_caucafall_scan(tmp_path: Path, fake_probe: Probe) -> None:
    root = tmp_path / "raw" / "CAUCAFall" / "CAUCAFall"
    _caucafall_folder(root, 1, "Fall forward", [0] * 40 + [1] * 60)
    walk = _caucafall_folder(root, 1, "Walk", [0] * 80)
    _caucafall_folder(root, 10, "Fall left", [0] * 20 + [1] * 30)
    # macOS metadata and an odd duplicate label file are ignored
    (walk / "._cas100001.txt").write_bytes(b"\xb0\x00")
    (walk / "cams100040w.txt").write_text("1 0 0 0 0\n")
    (root / "._Subject.1").write_bytes(b"")

    cfg = _cfg(
        name="caucafall",
        adapter="caucafall",
        root="raw/CAUCAFall/CAUCAFall",
        fall_label="onset_to_end",
        split={"strategy": "group"},
    )
    clips = {c.clip_id: c for c in scan_dataset(cfg, tmp_path, fake_probe)}

    assert set(clips) == {
        "caucafall/s01/fall_forward",
        "caucafall/s01/walk",
        "caucafall/s10/fall_left",
    }
    ff = clips["caucafall/s01/fall_forward"]
    assert ff.subject == "S01"
    assert ff.group == "S01"
    assert ff.falls[0].start_s == pytest.approx(2.0)  # frame 40 at 20 fps
    assert ff.falls[0].end_s == pytest.approx(5.0)
    assert ff.video == "raw/CAUCAFall/CAUCAFall/Subject.1/Fall forward/FallforwardS1.avi"
    assert not clips["caucafall/s01/walk"].has_fall
    assert clips["caucafall/s10/fall_left"].falls[0].start_s == pytest.approx(1.0)


def test_caucafall_frame_numbers_with_gap(tmp_path: Path) -> None:
    folder = tmp_path / "f"
    folder.mkdir()
    for n, c in [(500001, 0), (500002, 0), (500004, 1)]:
        (folder / f"cas{n}.txt").write_text(f"{c} 0 0 0 0")
    assert read_frame_labels(folder) == {0: 0, 1: 0, 3: 1}


def test_caucafall_dashed_label_names(tmp_path: Path) -> None:
    folder = tmp_path / "f"
    folder.mkdir()
    for i, c in enumerate([0, 0, 1], start=1):
        (folder / f"cfs1-{i:05d}.txt").write_text(f"{c} 0 0 0 0")
    (folder / "sals800096a.txt").write_text("1 0 0 0 0")  # duplicate with a suffix: ignored
    assert read_frame_labels(folder) == {0: 0, 1: 0, 2: 1}


def test_caucafall_folder_without_labels_is_an_error(tmp_path: Path, fake_probe: Probe) -> None:
    root = tmp_path / "raw" / "C"
    write_video_stub(root / "Subject.1" / "Walk" / "WalkS1.avi")
    cfg = _cfg(
        name="caucafall",
        adapter="caucafall",
        root="raw/C",
        fall_label="onset_to_end",
        split={"strategy": "group"},
    )
    with pytest.raises(ValueError, match="no per-frame label files"):
        scan_dataset(cfg, tmp_path, fake_probe)


# --------------------------------------------------------------------------- LE2i
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("48\n80\n1,1,0,0,0,0\n", (48, 80)),
        ("0\n0\n1,1,0,0,0,0\n", None),
        ("1,1,72,58,132,170\n2,1,72,58,132,170\n", None),
        ("", None),
        ("80\n48\n", None),
    ],
)
def test_le2i_parse_annotation(text: str, expected: tuple[int, int] | None) -> None:
    assert parse_annotation(text) == expected


def test_le2i_scan(tmp_path: Path, fake_probe: Probe) -> None:
    root = tmp_path / "raw" / "LE2i"
    for scene, n, ann in [
        ("Coffee_room_01", 1, "48\n80\n1,1,0,0,0,0\n"),
        ("Coffee_room_01", 10, "0\n0\n"),
        ("Home_01", 2, "26\n50\n"),
    ]:
        fps = 24 if scene == "Home_01" else 25
        write_video_stub(root / scene / "Videos" / f"video ({n}).avi", fps, 250, 320, 240)
        ann_dir = root / scene / "Annotation_files"
        ann_dir.mkdir(parents=True, exist_ok=True)
        (ann_dir / f"video ({n}).txt").write_text(ann)
    write_video_stub(root / "Office" / "video (1).avi")  # excluded scene, never read

    cfg = _cfg(
        name="le2i",
        adapter="le2i",
        root="raw/LE2i",
        fall_label="descent",
        scenes=["Coffee_room_01", "Home_01"],
        split={"strategy": "stratified"},
    )
    clips = {c.clip_id: c for c in scan_dataset(cfg, tmp_path, fake_probe)}
    assert set(clips) == {
        "le2i/coffee_room_01/video_01",
        "le2i/coffee_room_01/video_10",
        "le2i/home_01/video_02",
    }
    c1 = clips["le2i/coffee_room_01/video_01"]
    assert c1.falls[0].start_s == pytest.approx(47 / 25)
    assert c1.falls[0].end_s == pytest.approx(80 / 25)
    assert c1.group == c1.clip_id
    assert not clips["le2i/coffee_room_01/video_10"].has_fall
    assert clips["le2i/home_01/video_02"].fps == 24


def test_le2i_missing_annotation_is_an_error(tmp_path: Path, fake_probe: Probe) -> None:
    root = tmp_path / "raw" / "LE2i"
    write_video_stub(root / "Home_02" / "Videos" / "video (1).avi")
    (root / "Home_02" / "Annotation_files").mkdir(parents=True)
    cfg = _cfg(
        name="le2i",
        adapter="le2i",
        root="raw/LE2i",
        fall_label="descent",
        scenes=["Home_02"],
        split={"strategy": "stratified"},
    )
    with pytest.raises(FileNotFoundError, match="missing annotation"):
        scan_dataset(cfg, tmp_path, fake_probe)


# --------------------------------------------------------------------------- replay
def test_replay_scan_skips_unannotated_falls(
    tmp_path: Path, fake_probe: Probe, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "replay_clips"
    for p in [
        "corridor/corridor_back_1.mp4",
        "corridor/corridor_back_2.mp4",
        "corridor_adl/corridor_walk_1.mp4",
    ]:
        write_video_stub(root / p, 15, 400, 640, 480)
    cfg = _cfg(
        name="replay",
        adapter="replay",
        root="replay_clips",
        fall_label="descent",
        split={"strategy": "fixed"},
        clips=[
            {
                "path": "corridor/corridor_back_1.mp4",
                "environment": "corridor",
                "label": "fall",
                "fall_start_s": 10.0,
                "fall_end_s": 11.2,
            },
            {"path": "corridor/corridor_back_2.mp4", "environment": "corridor", "label": "fall"},
            {"path": "corridor_adl/corridor_walk_1.mp4", "environment": "corridor", "label": "adl"},
        ],
    )
    clips = {c.clip_id: c for c in scan_dataset(cfg, tmp_path, fake_probe)}
    assert set(clips) == {"replay/corridor_back_1", "replay/corridor_walk_1"}
    assert clips["replay/corridor_back_1"].falls[0].end_s == 11.2
    assert clips["replay/corridor_walk_1"].activity == "corridor_walk"
    assert "corridor_back_2.mp4" in caplog.text


def test_missing_dataset_root(tmp_path: Path, fake_probe: Probe) -> None:
    cfg = _cfg(
        name="x", adapter="le2i", root="nope", fall_label="descent", split={"strategy": "fixed"}
    )
    with pytest.raises(FileNotFoundError, match="dataset folder not found"):
        scan_dataset(cfg, tmp_path, fake_probe)


def test_replay_clip_mode_keeps_unannotated_falls(tmp_path: Path, fake_probe: Probe) -> None:
    root = tmp_path / "replay_clips"
    write_video_stub(root / "corridor/corridor_back_1.mp4", 15, 300, 640, 480)
    cfg = _cfg(
        name="replay", adapter="replay", root="replay_clips", fall_label="descent",
        evaluation="clip", split={"strategy": "fixed"},
        clips=[{"path": "corridor/corridor_back_1.mp4", "environment": "corridor",
                "label": "fall"}],
    )  # fmt: skip
    (clip,) = scan_dataset(cfg, tmp_path, fake_probe)
    assert clip.evaluation == "clip"
    assert clip.falls[0].start_s == 0.0
    assert clip.falls[0].end_s == pytest.approx(20.0)
