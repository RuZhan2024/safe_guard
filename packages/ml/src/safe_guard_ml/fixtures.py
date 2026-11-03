"""Synthetic stick-figure dataset for fast tests and the CI pipeline smoke test (M1-12).

Generates pose sequences directly (no video) for three activities: ``walk``, ``sit`` and
``fall``. Falls rotate the body about the feet to the floor and then lie still, so the
fall interval is known exactly.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from safe_guard_core.poses import NUM_LANDMARKS, PoseSequence
from safe_guard_core.skeleton import L
from safe_guard_ml.index import Clip, ClipIndex, FallInterval

DATASET = "synthetic"

# Standing pose in a 1 x 1 image: (x, y) per landmark, person about 0.6 tall, feet at y=0.85.
_STAND: dict[int, tuple[float, float]] = {
    L.NOSE: (0.50, 0.28), L.LEFT_EYE_INNER: (0.505, 0.27), L.LEFT_EYE: (0.51, 0.27),
    L.LEFT_EYE_OUTER: (0.515, 0.27), L.RIGHT_EYE_INNER: (0.495, 0.27), L.RIGHT_EYE: (0.49, 0.27),
    L.RIGHT_EYE_OUTER: (0.485, 0.27), L.LEFT_EAR: (0.525, 0.275), L.RIGHT_EAR: (0.475, 0.275),
    L.MOUTH_LEFT: (0.507, 0.29), L.MOUTH_RIGHT: (0.493, 0.29),
    L.LEFT_SHOULDER: (0.55, 0.36), L.RIGHT_SHOULDER: (0.45, 0.36),
    L.LEFT_ELBOW: (0.57, 0.46), L.RIGHT_ELBOW: (0.43, 0.46),
    L.LEFT_WRIST: (0.575, 0.55), L.RIGHT_WRIST: (0.425, 0.55),
    L.LEFT_PINKY: (0.578, 0.57), L.RIGHT_PINKY: (0.422, 0.57),
    L.LEFT_INDEX: (0.576, 0.575), L.RIGHT_INDEX: (0.424, 0.575),
    L.LEFT_THUMB: (0.57, 0.565), L.RIGHT_THUMB: (0.43, 0.565),
    L.LEFT_HIP: (0.53, 0.56), L.RIGHT_HIP: (0.47, 0.56),
    L.LEFT_KNEE: (0.53, 0.70), L.RIGHT_KNEE: (0.47, 0.70),
    L.LEFT_ANKLE: (0.53, 0.83), L.RIGHT_ANKLE: (0.47, 0.83),
    L.LEFT_HEEL: (0.525, 0.85), L.RIGHT_HEEL: (0.465, 0.85),
    L.LEFT_FOOT_INDEX: (0.545, 0.86), L.RIGHT_FOOT_INDEX: (0.485, 0.86),
}  # fmt: skip
_BASE = np.array([_STAND[i] for i in range(NUM_LANDMARKS)], dtype=np.float32)
_LEGS = [L.LEFT_KNEE, L.RIGHT_KNEE, L.LEFT_ANKLE, L.RIGHT_ANKLE, L.LEFT_HEEL, L.RIGHT_HEEL,
         L.LEFT_FOOT_INDEX, L.RIGHT_FOOT_INDEX]  # fmt: skip
_UPPER = [i for i in range(NUM_LANDMARKS) if i not in _LEGS]


def _sequence(
    xy: np.ndarray, fps: float, rng: np.random.Generator, meta: dict[str, object]
) -> PoseSequence:
    t = xy.shape[0]
    noisy = xy + rng.normal(0.0, 0.003, size=xy.shape).astype(np.float32)
    lms = np.concatenate([noisy, np.zeros((t, NUM_LANDMARKS, 1), dtype=np.float32)], axis=2)
    return PoseSequence(
        t_ms=np.round(np.arange(t) * 1000.0 / fps).astype(np.int64),
        landmarks=lms.astype(np.float32),
        visibility=np.full((t, NUM_LANDMARKS), 0.95, dtype=np.float32),
        presence=np.ones((t,), dtype=np.float32),
        meta=meta,
    )


def walk(seconds: float, fps: float, rng: np.random.Generator) -> np.ndarray:
    n = round(seconds * fps)
    xy = np.repeat(_BASE[None], n, axis=0)
    direction = rng.choice([-1.0, 1.0])
    for k in range(n):
        tt = k / fps
        xy[k, :, 0] += direction * (0.08 * tt - 0.2)
        swing = 0.02 * math.sin(2 * math.pi * 1.5 * tt)
        for i, j in [
            (L.LEFT_ANKLE, 1),
            (L.RIGHT_ANKLE, -1),
            (L.LEFT_FOOT_INDEX, 1),
            (L.RIGHT_FOOT_INDEX, -1),
        ]:
            xy[k, i, 0] += j * swing
        xy[k, :, 1] += 0.005 * abs(math.sin(2 * math.pi * 1.5 * tt))
    return xy


def sit(seconds: float, fps: float, rng: np.random.Generator) -> np.ndarray:
    n = round(seconds * fps)
    xy = np.repeat(_BASE[None], n, axis=0)
    down_at = rng.uniform(0.3, 0.5) * seconds
    for k in range(n):
        a = min(1.0, max(0.0, (k / fps - down_at) / 1.5))  # 1.5 s to sit down
        xy[k, _UPPER, 1] += 0.14 * a
        for knee in (L.LEFT_KNEE, L.RIGHT_KNEE):
            xy[k, knee, 1] += 0.05 * a
            xy[k, knee, 0] += 0.06 * a  # knees come forward when seated
    return xy


def fall(seconds: float, fps: float, rng: np.random.Generator) -> tuple[np.ndarray, FallInterval]:
    """Standing, then rotating 90 degrees about the feet over ``dur`` seconds, then lying."""
    n = round(seconds * fps)
    xy = np.repeat(_BASE[None], n, axis=0)
    start = rng.uniform(0.3, 0.5) * seconds
    dur = rng.uniform(0.6, 1.2)
    direction = rng.choice([-1.0, 1.0])
    pivot = np.array([0.5, 0.85], dtype=np.float32)
    for k in range(n):
        a = min(1.0, max(0.0, (k / fps - start) / dur))
        ang = direction * (math.pi / 2) * (a**2)  # accelerating, like gravity
        c, s = math.cos(ang), math.sin(ang)
        rel = _BASE - pivot
        rot = np.stack([rel[:, 0] * c - rel[:, 1] * s, rel[:, 0] * s + rel[:, 1] * c], axis=1)
        xy[k] = rot + pivot
    return xy, FallInterval(start_s=start, end_s=start + dur)


def make_fixture_dataset(
    poses_dir: Path,
    index_file: Path,
    *,
    n_per_class: int = 6,
    seconds: float = 8.0,
    fps: float = 25.0,
    seed: int = 0,
) -> ClipIndex:
    """Write ``3 * n_per_class`` synthetic clips (walk, sit, fall) and their index.

    Splits: about 60/20/20 per activity, assigned in order so every split has falls.
    """
    rng = np.random.default_rng(seed)
    clips: list[Clip] = []
    for activity in ("walk", "sit", "fall"):
        for i in range(n_per_class):
            clip_id = f"{DATASET}/{activity}_{i:02d}"
            falls: list[FallInterval] = []
            if activity == "fall":
                xy, interval = fall(seconds, fps, rng)
                falls.append(interval)
            elif activity == "sit":
                xy = sit(seconds, fps, rng)
            else:
                xy = walk(seconds, fps, rng)
            seq = _sequence(xy, fps, rng, {"clip_id": clip_id, "synthetic": True})
            seq.save(poses_dir / f"{clip_id}.npz")
            frac = i / n_per_class
            split = "train" if frac < 0.6 else ("val" if frac < 0.8 else "test")
            clips.append(
                Clip(
                    clip_id=clip_id,
                    dataset=DATASET,
                    video=f"synthetic/{clip_id}.mp4",
                    group=clip_id,
                    activity=activity,
                    fps=fps,
                    n_frames=len(seq),
                    width=640,
                    height=480,
                    fall_label="descent",
                    falls=falls,
                    split=split,
                )
            )
    index = ClipIndex(clips)
    index.write_jsonl(index_file)
    return index
