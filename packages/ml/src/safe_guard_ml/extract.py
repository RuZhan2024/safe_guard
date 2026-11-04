"""Pose extraction from video with MediaPipe Pose Landmarker (``sg-ml extract-poses``).

Each clip becomes ``<poses_dir>/<clip_id>.npz`` (a :class:`PoseSequence`). A file is
reused when its recorded video hash and pose-model hash match, so the command is
resumable and only redoes work when an input changed.

**Crop view** (``crop=True``, as v2's c2_bbox): each frame is first cut to the dataset's
person box (enlarged by ``CROP_MARGIN``), which gives the pose model a larger, clearer
person; landmarks are mapped back to full-frame coordinates, so the result has the same
format as a full-frame extraction. Boxes exist only in the datasets, not in the product,
so crop poses are used as an additional *training* view only (never for validation, test
or the replay clips).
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
from safe_guard_ml.boxes import Box, person_boxes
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


#: Upper limit for the default number of extraction processes.
DEFAULT_MAX_WORKERS = 4

#: Each side of a person box is extended by this fraction of the box size before cropping.
CROP_MARGIN = 0.25
#: Crops are at least this fraction of the frame's width and height.
CROP_MIN = 0.2
#: A frame without a box uses the nearest box up to this many frames away.
CROP_HOLD = 10


def crop_regions(boxes: dict[int, Box], n_frames: int) -> list[Box | None]:
    """Crop region per frame (normalised x1, y1, x2, y2), or None to use the full frame.

    Boxes are enlarged by ``CROP_MARGIN``, given a minimum size, and averaged over five
    frames so the crop does not jitter (the pose model tracks across frames)."""
    if not boxes:
        return [None] * n_frames
    keys = np.array(sorted(boxes))
    raw: list[Box | None] = []
    for i in range(n_frames):
        j = int(np.argmin(np.abs(keys - i)))
        raw.append(boxes[int(keys[j])] if abs(int(keys[j]) - i) <= CROP_HOLD else None)
    out: list[Box | None] = []
    for i in range(n_frames):
        near = [b for b in raw[max(0, i - 2) : i + 3] if b is not None]
        if raw[i] is None or not near:
            out.append(None)
            continue
        x1, y1, x2, y2 = (float(np.mean([b[k] for b in near])) for k in range(4))
        w, h = x2 - x1, y2 - y1
        w2 = max(w * (1 + 2 * CROP_MARGIN), CROP_MIN) / 2
        h2 = max(h * (1 + 2 * CROP_MARGIN), CROP_MIN) / 2
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        out.append((max(0.0, cx - w2), max(0.0, cy - h2), min(1.0, cx + w2), min(1.0, cy + h2)))
    return out


def detect_in_region(
    landmarker: Landmarker, rgb: np.ndarray, t_ms: int, region: Box | None
) -> FramePose | None:
    """Detect in a crop of the frame and map the landmarks back to full-frame coordinates."""
    if region is None:
        return landmarker.detect(rgb, t_ms)
    h, w = rgb.shape[:2]
    x0, y0 = int(region[0] * w), int(region[1] * h)
    x1, y1 = max(x0 + 2, int(np.ceil(region[2] * w))), max(y0 + 2, int(np.ceil(region[3] * h)))
    pose = landmarker.detect(rgb[y0:y1, x0:x1], t_ms)
    if pose is None:
        return None
    lm = pose.landmarks.copy()
    lm[:, 0] = (x0 + lm[:, 0] * (x1 - x0)) / w
    lm[:, 1] = (y0 + lm[:, 1] * (y1 - y0)) / h
    lm[:, 2] = lm[:, 2] * (x1 - x0) / w  # z is in units of the image width
    return FramePose(landmarks=lm, visibility=pose.visibility)


def extract_video(
    video: Path,
    landmarker: Landmarker,
    meta: dict[str, Any],
    regions: Sequence[Box | None] | None = None,
) -> PoseSequence:
    t_list: list[int] = []
    lms: list[np.ndarray] = []
    vis: list[np.ndarray] = []
    pres: list[float] = []
    nan = np.full((NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
    zero = np.zeros((NUM_LANDMARKS,), dtype=np.float32)
    for i, (t_ms, rgb) in enumerate(iter_frames(video)):
        region = regions[i] if regions is not None and i < len(regions) else None
        pose = detect_in_region(landmarker, rgb, t_ms, region)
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
    crop: bool = False,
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
        regions = None
        if crop:
            boxes = person_boxes(clip, data_dir)
            regions = crop_regions(boxes, clip.n_frames)
            meta["crop"] = {
                "margin": CROP_MARGIN,
                "frames_cropped": sum(r is not None for r in regions),
            }
        # A fresh landmarker per video: VIDEO mode tracks across frames and needs
        # monotonically increasing timestamps within one stream.
        with factory() as lm:
            seq = extract_video(video, lm, meta, regions)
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


def _worker_extract(args: tuple[Clip, Path, Path, str, bool, bool]) -> ExtractResult:
    clip, data_dir, poses_dir, model_sha, force, crop = args

    def factory() -> MediaPipeLandmarker:
        return MediaPipeLandmarker(_WORKER["model_path"], _WORKER["options"])

    return extract_one(clip, data_dir, poses_dir, model_sha, factory, force=force, crop=crop)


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
    crop: bool = False,
    on_result: Callable[[ExtractResult], None] | None = None,
) -> list[ExtractResult]:
    """Extract poses for ``clips`` in parallel processes; failures are logged to
    ``<poses_dir>/failures.jsonl`` and do not stop the batch."""
    # Each worker holds its own copy of OpenCV and the heavy pose model (several hundred MB),
    # so the default stays modest; too many at once exhausts memory on Windows ("the paging
    # file is too small").
    n_workers = workers or max(1, min((os.cpu_count() or 2) - 1, DEFAULT_MAX_WORKERS))
    results: list[ExtractResult] = []
    jobs = [(c, data_dir, poses_dir, model_sha, force, crop) for c in clips]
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
