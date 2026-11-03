"""Pose sequences: the common format for extracted and streamed MediaPipe poses.

A :class:`PoseSequence` holds one person's 33 MediaPipe pose landmarks over time.
The same format is produced by offline extraction (``safe_guard_ml``) and by the
browser stream (``safe_guard_api``), so preprocessing sees identical input in
training and in production.

Coordinates are MediaPipe *normalised image* landmarks: ``x`` and ``y`` in [0, 1]
relative to image width and height (values slightly outside are possible), and
``z`` the relative depth with the hip midpoint as origin. Frames where no person
was detected have ``presence == 0`` and NaN landmarks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

NUM_LANDMARKS = 33
FORMAT_VERSION = 1

FloatArray = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class PoseSequence:
    """Landmarks for one person over ``T`` frames.

    Attributes:
        t_ms: frame timestamps in milliseconds, shape ``[T]``, strictly increasing.
        landmarks: ``[T, 33, 3]`` normalised ``x, y, z``; NaN where not detected.
        visibility: ``[T, 33]`` per-landmark visibility in [0, 1]; 0 where not detected.
        presence: ``[T]`` 1.0 when a person was detected in the frame, else 0.0.
        meta: free-form provenance (pose model sha256, source video, image size, ...).
    """

    t_ms: IntArray
    landmarks: FloatArray
    visibility: FloatArray
    presence: FloatArray
    meta: dict[str, Any] = field(default_factory=dict[str, Any])

    def __post_init__(self) -> None:
        n = self.t_ms.shape[0]
        if self.t_ms.ndim != 1:
            raise ValueError(f"t_ms must be 1-D, got shape {self.t_ms.shape}")
        if self.landmarks.shape != (n, NUM_LANDMARKS, 3):
            raise ValueError(f"landmarks must be [{n}, 33, 3], got {self.landmarks.shape}")
        if self.visibility.shape != (n, NUM_LANDMARKS):
            raise ValueError(f"visibility must be [{n}, 33], got {self.visibility.shape}")
        if self.presence.shape != (n,):
            raise ValueError(f"presence must be [{n}], got {self.presence.shape}")
        if n > 1 and not bool(np.all(np.diff(self.t_ms) > 0)):
            raise ValueError("t_ms must be strictly increasing")

    def __len__(self) -> int:
        return int(self.t_ms.shape[0])

    @property
    def duration_s(self) -> float:
        if len(self) < 2:
            return 0.0
        return float(self.t_ms[-1] - self.t_ms[0]) / 1000.0

    @property
    def detection_rate(self) -> float:
        """Fraction of frames where a person was detected."""
        if len(self) == 0:
            return 0.0
        return float(np.mean(self.presence > 0))

    @classmethod
    def empty(cls, meta: dict[str, Any] | None = None) -> PoseSequence:
        return cls(
            t_ms=np.zeros((0,), dtype=np.int64),
            landmarks=np.zeros((0, NUM_LANDMARKS, 3), dtype=np.float32),
            visibility=np.zeros((0, NUM_LANDMARKS), dtype=np.float32),
            presence=np.zeros((0,), dtype=np.float32),
            meta=dict(meta or {}),
        )

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        """Write to a compressed ``.npz`` (atomic: written to a temp file, then renamed)."""
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                format_version=np.array(FORMAT_VERSION),
                t_ms=self.t_ms.astype(np.int64),
                landmarks=self.landmarks.astype(np.float32),
                visibility=self.visibility.astype(np.float32),
                presence=self.presence.astype(np.float32),
                meta_json=np.array(json.dumps(self.meta, sort_keys=True)),
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> PoseSequence:
        import json

        with np.load(path, allow_pickle=False) as z:
            version = int(z["format_version"])
            if version != FORMAT_VERSION:
                raise ValueError(f"{path}: unsupported pose format version {version}")
            meta: dict[str, Any] = json.loads(str(z["meta_json"]))
            return cls(
                t_ms=z["t_ms"].astype(np.int64),
                landmarks=z["landmarks"].astype(np.float32),
                visibility=z["visibility"].astype(np.float32),
                presence=z["presence"].astype(np.float32),
                meta=meta,
            )

    @staticmethod
    def read_meta(path: Path) -> dict[str, Any]:
        """Read only the metadata of a saved sequence (cheap cache check)."""
        import json

        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z["meta_json"]))
