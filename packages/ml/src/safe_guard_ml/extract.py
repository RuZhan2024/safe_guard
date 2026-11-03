"""Pose extraction from video with MediaPipe Pose Landmarker (``sg-ml extract-poses``).

Each clip becomes ``<poses_dir>/<clip_id>.npz`` (a :class:`PoseSequence`). A file is
reused when its recorded video hash and pose-model hash match, so the command is
resumable and only redoes work when an input changed.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from safe_guard_core.poses import NUM_LANDMARKS, PoseSequence
from safe_guard_ml.index import Clip
from safe_guard_ml.pose import LandmarkerOptions, sha256_file

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FramePose:
    landmarks: np.ndarray  # [33, 3]
    visibility: np.ndarray  # [33]


class Landmarker(Protocol):
    def detect(self, rgb: np.ndarray, t_ms: int) -> FramePose | None: ...


class MediaPipeLandmarker(AbstractContextManager["MediaPipeLandmarker"]):
    """MediaPipe Pose Landmarker in VIDEO mode (one instance per video stream)."""

    def __init__(self, model_path: Path, options: LandmarkerOptions) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=options.num_poses,
            min_pose_detection_confidence=options.min_pose_detection_confidence,
            min_pose_presence_confidence=options.min_pose_presence_confidence,
            min_tracking_confidence=options.min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._lm = vision.PoseLandmarker.create_from_options(opts)

    def detect(self, rgb: np.ndarray, t_ms: int) -> FramePose | None:
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        result = self._lm.detect_for_video(image, t_ms)
        if not result.pose_landmarks:
            return None
        pts = result.pose_landmarks[0]
        lms = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
        vis = np.array(
            [p.visibility if p.visibility is not None else 0.0 for p in pts], dtype=np.float32
        )
        return FramePose(landmarks=lms, visibility=vis)

    def __exit__(self, *exc: object) -> None:
        self._lm.close()


def iter_frames(video: Path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(t_ms, rgb_frame)``. Timestamps come from the frame index and the video's
    nominal frame rate, which is exact for constant-rate files and strictly increasing."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    try:
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            yield round(idx * 1000.0 / fps), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()


def extract_video(video: Path, landmarker: Landmarker, meta: dict[str, Any]) -> PoseSequence:
    t_list: list[int] = []
    lms: list[np.ndarray] = []
    vis: list[np.ndarray] = []
    pres: list[float] = []
    nan = np.full((NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
    zero = np.zeros((NUM_LANDMARKS,), dtype=np.float32)
    for t_ms, rgb in iter_frames(video):
        pose = landmarker.detect(rgb, t_ms)
        t_list.append(t_ms)
        lms.append(pose.landmarks if pose else nan)
        vis.append(pose.visibility if pose else zero)
        pres.append(1.0 if pose else 0.0)
    if not t_list:
        raise ValueError(f"no frames decoded from {video}")
    return PoseSequence(
        t_ms=np.asarray(t_list, dtype=np.int64),
        landmarks=np.stack(lms).astype(np.float32),
        visibility=np.stack(vis).astype(np.float32),
        presence=np.asarray(pres, dtype=np.float32),
        meta=meta,
    )


def pose_file(poses_dir: Path, clip: Clip) -> Path:
    return poses_dir / f"{clip.clip_id}.npz"


def is_up_to_date(path: Path, video_sha: str, model_sha: str) -> bool:
    if not path.exists():
        return False
    try:
        meta = PoseSequence.read_meta(path)
    except (OSError, ValueError, KeyError):
        return False
    return meta.get("video_sha256") == video_sha and meta.get("pose_model_sha256") == model_sha


# --------------------------------------------------------------------------- batch
LandmarkerFactory = Callable[[], AbstractContextManager[Landmarker]]


@dataclass(frozen=True)
class ExtractResult:
    clip_id: str
    status: str  # "extracted" | "cached" | "failed"
    frames: int = 0
    detection_rate: float = 0.0
    seconds: float = 0.0
    error: str = ""


def extract_one(
    clip: Clip,
    data_dir: Path,
    poses_dir: Path,
    model_sha: str,
    factory: LandmarkerFactory,
    *,
    force: bool = False,
) -> ExtractResult:
    started = time.perf_counter()
    video = data_dir / clip.video
    out = pose_file(poses_dir, clip)
    try:
        video_sha = sha256_file(video)
        if not force and is_up_to_date(out, video_sha, model_sha):
            return ExtractResult(clip.clip_id, "cached")
        meta = {
            "clip_id": clip.clip_id,
            "video": clip.video,
            "video_sha256": video_sha,
            "pose_model_sha256": model_sha,
            "width": clip.width,
            "height": clip.height,
        }
        # A fresh landmarker per video: VIDEO mode tracks across frames and needs
        # monotonically increasing timestamps within one stream.
        with factory() as lm:
            seq = extract_video(video, lm, meta)
        seq.save(out)
        return ExtractResult(
            clip.clip_id, "extracted", len(seq), seq.detection_rate, time.perf_counter() - started
        )
    except Exception as exc:  # recorded per clip; the batch carries on
        return ExtractResult(clip.clip_id, "failed", error=f"{type(exc).__name__}: {exc}")


# Worker-process state for the process pool.
_WORKER: dict[str, Any] = {}


def _init_worker(model_path: str, options_json: str) -> None:
    _WORKER["model_path"] = Path(model_path)
    _WORKER["options"] = LandmarkerOptions.model_validate_json(options_json)


def _worker_extract(args: tuple[Clip, Path, Path, str, bool]) -> ExtractResult:
    clip, data_dir, poses_dir, model_sha, force = args

    def factory() -> MediaPipeLandmarker:
        return MediaPipeLandmarker(_WORKER["model_path"], _WORKER["options"])

    return extract_one(clip, data_dir, poses_dir, model_sha, factory, force=force)


def extract_many(
    clips: Sequence[Clip],
    *,
    data_dir: Path,
    poses_dir: Path,
    model_path: Path,
    model_sha: str,
    options: LandmarkerOptions,
    workers: int | None = None,
    force: bool = False,
    on_result: Callable[[ExtractResult], None] | None = None,
) -> list[ExtractResult]:
    """Extract poses for ``clips`` in parallel processes; failures are logged to
    ``<poses_dir>/failures.jsonl`` and do not stop the batch."""
    n_workers = workers or max(1, (os.cpu_count() or 2) - 1)
    results: list[ExtractResult] = []
    jobs = [(c, data_dir, poses_dir, model_sha, force) for c in clips]
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(str(model_path), options.model_dump_json()),
    ) as pool:
        futures = [pool.submit(_worker_extract, j) for j in jobs]
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            if on_result:
                on_result(res)
    failed = [r for r in results if r.status == "failed"]
    if failed:
        poses_dir.mkdir(parents=True, exist_ok=True)
        with (poses_dir / "failures.jsonl").open("a", encoding="utf-8") as fh:
            for r in failed:
                fh.write(json.dumps({"clip_id": r.clip_id, "error": r.error}) + "\n")
    return sorted(results, key=lambda r: r.clip_id)
