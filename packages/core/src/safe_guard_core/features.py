"""Window preprocessing and features, shared by training and the live product.

A window is the ``window_s`` seconds of pose data **ending at** a time ``end_ms``. Only
frames at or before ``end_ms`` are used, so a window can be computed the moment its last
frame arrives: offline scoring of a recorded clip and frame-by-frame streaming give
identical features (see :mod:`safe_guard_core.runtime`).

Steps:

0. **Usable frames**: a frame counts if a person was detected. Optionally
   (``min_core_in_frame > 0``) it also needs that share of the core body (shoulders,
   hips, knees, ankles) inside the image, with visibility of at least
   ``min_core_visibility``: a body cut off by the frame edge gives misleading poses. Off
   by default: with visibility 0.5 it also discarded people lying on the floor (MediaPipe
   reports low visibility for lying poses), which cost recall on validation.
1. **Resample** the usable frames onto a fixed grid of ``rate_hz`` ending at ``end_ms``.
   Gaps up to ``max_gap_s`` between detections are linearly interpolated; after the last
   detection the pose is held for up to ``hold_s``. Other grid points are marked invalid.
2. **Normalise** the window: divide by the median torso length over the valid frames
   (camera distance), and subtract a hip centre. With ``center="window"`` that is the
   median hip centre of the window, which keeps the motion of the whole body within the
   window (a fall shows as a large drop of the hips). With ``center="frame"`` it is each
   frame's own hip centre, so positions and velocities describe the body's *shape* and
   how it changes, and moving through the picture (walking towards a high camera, for
   example) is invisible; ``root_velocity`` then adds the hip centre's own velocity back
   as two separate channels. Body-centred features are what v2 used.
3. **Featurise** each frame: positions and velocities of a 13-joint body subset, joint
   visibility, torso orientation, and a valid-frame flag.

A window with fewer than ``min_valid_fraction`` valid frames is not scorable: it never
produces an alert (score 0) and is not used for training (see :func:`scorable`).

:func:`left_view` tells the alert policy whether the person has just walked out of the
picture, so that a possible fall can be confirmed before an alert is raised.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from safe_guard_core.poses import NUM_LANDMARKS, PoseSequence
from safe_guard_core.skeleton import L

FloatArray = npt.NDArray[np.float32]
BoolArray = npt.NDArray[np.bool_]

#: Body subset used by the model (MediaPipe landmark indices).
BODY13: tuple[int, ...] = (
    L.NOSE,
    L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_ELBOW, L.RIGHT_ELBOW, L.LEFT_WRIST, L.RIGHT_WRIST,
    L.LEFT_HIP, L.RIGHT_HIP, L.LEFT_KNEE, L.RIGHT_KNEE, L.LEFT_ANKLE, L.RIGHT_ANKLE,
)  # fmt: skip

#: Joints that must be visible inside the image for a frame to be usable.
CORE_JOINTS: tuple[int, ...] = (
    L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_HIP, L.RIGHT_HIP,
    L.LEFT_KNEE, L.RIGHT_KNEE, L.LEFT_ANKLE, L.RIGHT_ANKLE,
)  # fmt: skip

#: Joints whose position decides whether a person was last seen at the image border.
TORSO_JOINTS: tuple[int, ...] = (L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_HIP, L.RIGHT_HIP)

#: No detection for this long counts as the person being gone.
EXIT_ABSENT_S = 0.5
#: A torso joint this close to the image border (or beyond it) counts as leaving the view.
EXIT_EDGE_MARGIN = 0.05

MIN_SCALE = 1e-3


class FeatureSpec(BaseModel):
    """Everything that defines the model input. Stored in every model bundle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal["v2"] = "v2"
    rate_hz: float = Field(default=25.0, gt=0)
    window_s: float = Field(default=2.0, gt=0)
    stride_s: float = Field(default=0.25, gt=0)
    max_gap_s: float = Field(default=0.5, ge=0)
    hold_s: float = Field(default=0.2, ge=0)
    joints: tuple[int, ...] = BODY13
    min_core_in_frame: float = Field(default=0.0, ge=0, le=1)
    min_core_visibility: float = Field(default=0.0, ge=0, le=1)
    edge_margin: float = Field(default=0.01, ge=0, lt=0.5)
    min_valid_fraction: float = Field(default=0.5, ge=0, le=1)
    center: Literal["window", "frame"] = "window"
    root_velocity: bool = False

    @property
    def n_frames(self) -> int:
        """Grid points per window."""
        return round(self.window_s * self.rate_hz)

    @property
    def n_features(self) -> int:
        j = len(self.joints)
        root = 2 if self.root_velocity else 0
        return 2 * j + 2 * j + j + 2 + root + 1  # pos, vel, vis, torso sin/cos, [root], valid

    def feature_names(self) -> list[str]:
        names: list[str] = []
        for kind in ("x", "y"):
            names += [f"pos_{kind}_{j}" for j in self.joints]
        for kind in ("x", "y"):
            names += [f"vel_{kind}_{j}" for j in self.joints]
        names += [f"vis_{j}" for j in self.joints]
        names += ["torso_sin", "torso_cos"]
        if self.root_velocity:
            names += ["root_vel_x", "root_vel_y"]
        return [*names, "valid"]


@dataclass(frozen=True)
class Window:
    """A resampled window. ``xy`` is in aspect-corrected image units (x * width / height, y)."""

    t_ms: npt.NDArray[np.float64]  # [T] grid times
    xy: FloatArray  # [T, 33, 2]
    vis: FloatArray  # [T, 33]
    valid: BoolArray  # [T]


def usable_frames(seq: PoseSequence, spec: FeatureSpec) -> BoolArray:
    """Frames with a detected person whose core body is visible inside the image."""
    if len(seq) == 0:
        return np.zeros((0,), dtype=np.bool_)
    if spec.min_core_in_frame <= 0:
        return seq.presence > 0
    core = list(CORE_JOINTS)
    xy = seq.landmarks[:, core, :2]
    m = spec.edge_margin
    with np.errstate(invalid="ignore"):
        inside = np.all((xy >= m) & (xy <= 1.0 - m), axis=2)
    seen = inside & (seq.visibility[:, core] >= spec.min_core_visibility)
    return (seq.presence > 0) & (seen.mean(axis=1) >= spec.min_core_in_frame)


def resample_window(seq: PoseSequence, end_ms: float, spec: FeatureSpec, aspect: float) -> Window:
    """Resample the frames at or before ``end_ms`` onto the window grid (causal)."""
    n = spec.n_frames
    step_ms = 1000.0 / spec.rate_hz
    grid = end_ms - step_ms * np.arange(n - 1, -1, -1, dtype=np.float64)
    xy = np.zeros((n, NUM_LANDMARKS, 2), dtype=np.float32)
    vis = np.zeros((n, NUM_LANDMARKS), dtype=np.float32)
    valid = np.zeros((n,), dtype=np.bool_)

    upto = int(np.searchsorted(seq.t_ms, end_ms, side="right"))
    det = np.flatnonzero(usable_frames(seq, spec)[:upto])
    if det.size == 0:
        return Window(grid, xy, vis, valid)
    t_det = seq.t_ms[det].astype(np.float64)
    pts = seq.landmarks[det, :, :2].astype(np.float64)
    pts[:, :, 0] *= aspect
    v_det = seq.visibility[det].astype(np.float64)

    # Validity of each grid point from the detections around it.
    nxt = np.searchsorted(t_det, grid, side="left")  # first detection >= t
    prv = nxt - 1  # last detection < t (or == t handled via nxt)
    exact = (nxt < t_det.size) & (t_det[np.minimum(nxt, t_det.size - 1)] == grid)
    has_prev = prv >= 0
    has_next = nxt < t_det.size
    prev_t = np.where(has_prev, t_det[np.maximum(prv, 0)], -np.inf)
    next_t = np.where(has_next, t_det[np.minimum(nxt, t_det.size - 1)], np.inf)
    gap_ok = has_prev & has_next & ((next_t - prev_t) <= spec.max_gap_s * 1000.0)
    hold_ok = has_prev & ~has_next & ((grid - prev_t) <= spec.hold_s * 1000.0)
    valid = exact | gap_ok | hold_ok
    if not valid.any():
        return Window(grid, xy, vis, valid)

    # np.interp clamps beyond the last detection, which implements the hold.
    g = grid[valid]
    for j in range(NUM_LANDMARKS):
        xy[valid, j, 0] = np.interp(g, t_det, pts[:, j, 0])
        xy[valid, j, 1] = np.interp(g, t_det, pts[:, j, 1])
        vis[valid, j] = np.interp(g, t_det, v_det[:, j])
    return Window(grid, xy, vis, valid)


def _mid(xy: FloatArray, a: int, b: int) -> FloatArray:
    return (xy[:, a] + xy[:, b]) * np.float32(0.5)


def featurize(win: Window, spec: FeatureSpec) -> FloatArray:
    """Model input ``[T, n_features]`` for one window (zeros where the frame is invalid)."""
    n = win.xy.shape[0]
    out = np.zeros((n, spec.n_features), dtype=np.float32)
    if not win.valid.any():
        return out
    hip = _mid(win.xy, L.LEFT_HIP, L.RIGHT_HIP)
    shoulder = _mid(win.xy, L.LEFT_SHOULDER, L.RIGHT_SHOULDER)
    v = win.valid
    torso = np.linalg.norm(shoulder - hip, axis=1)
    scale = float(max(np.median(torso[v]), MIN_SCALE))
    rate = np.float32(spec.rate_hz)
    both = v[1:] & v[:-1]

    joints = list(spec.joints)
    if spec.center == "frame":
        pos = (win.xy[:, joints] - hip[:, None, :]) / np.float32(scale)  # [T, J, 2]
    else:
        pos = (win.xy[:, joints] - np.median(hip[v], axis=0)) / np.float32(scale)
    vel = np.zeros_like(pos)
    vel[1:][both] = (pos[1:][both] - pos[:-1][both]) * rate
    up = shoulder - hip
    norm = np.maximum(np.linalg.norm(up, axis=1, keepdims=True), MIN_SCALE)
    unit = up / norm  # image y points down: an upright person has unit ~ (0, -1)

    cols = [pos[:, :, 0], pos[:, :, 1], vel[:, :, 0], vel[:, :, 1], win.vis[:, joints]]
    cols += [unit[:, 0:1], -unit[:, 1:2]]
    if spec.root_velocity:
        root = np.zeros((n, 2), dtype=np.float32)
        root[1:][both] = (hip[1:][both] - hip[:-1][both]) / np.float32(scale) * rate
        cols.append(root)
    feats = np.concatenate([*cols, v[:, None].astype(np.float32)], axis=1)
    if feats.shape[1] != spec.n_features:  # pragma: no cover - guards FeatureSpec.n_features
        raise AssertionError("feature layout does not match FeatureSpec.n_features")
    out[v] = feats[v]
    return out


def scorable(features: FloatArray, spec: FeatureSpec) -> bool:
    """Whether a window has enough valid frames to be scored (``valid`` is the last column)."""
    return bool(features[:, -1].mean() >= spec.min_valid_fraction) if features.size else False


def window_features(
    seq: PoseSequence, end_ms: float, spec: FeatureSpec, aspect: float
) -> FloatArray:
    """Resample and featurise the window ending at ``end_ms``."""
    return featurize(resample_window(seq, end_ms, spec, aspect), spec)


def left_view(seq: PoseSequence, end_ms: float, spec: FeatureSpec) -> bool:
    """Whether the person has walked out of the picture by ``end_ms``.

    True when nobody has been detected for :data:`EXIT_ABSENT_S` and the last detection
    within the past ``window_s`` had a torso joint at or beyond the image border. A person
    who is lost in the middle of the image (for example lying on the floor, where pose
    detection often fails) has not left the view. Uses only frames at or before ``end_ms``.
    """
    if len(seq) == 0:
        return False
    upto = int(np.searchsorted(seq.t_ms, end_ms, side="right"))
    recent = seq.t_ms[:upto] > end_ms - spec.window_s * 1000.0
    det = np.flatnonzero((seq.presence[:upto] > 0) & recent)
    if det.size == 0:
        return False
    last = int(det[-1])
    if end_ms - float(seq.t_ms[last]) < EXIT_ABSENT_S * 1000.0:
        return False
    xy = seq.landmarks[last, list(TORSO_JOINTS), :2]
    m = EXIT_EDGE_MARGIN
    with np.errstate(invalid="ignore"):
        return bool(np.any(~np.isfinite(xy) | (xy < m) | (xy > 1.0 - m)))


def window_ends(seq: PoseSequence, spec: FeatureSpec) -> npt.NDArray[np.float64]:
    """Window end times for scoring a whole sequence: first window ends ``window_s`` after
    the first frame, then every ``stride_s``, up to the last frame."""
    if len(seq) == 0:
        return np.zeros((0,), dtype=np.float64)
    t0 = float(seq.t_ms[0])
    first = t0 + spec.window_s * 1000.0
    last = float(seq.t_ms[-1])
    if last < first:
        return np.zeros((0,), dtype=np.float64)
    n = int(np.floor((last - first) / (spec.stride_s * 1000.0) + 1e-9)) + 1
    return first + spec.stride_s * 1000.0 * np.arange(n, dtype=np.float64)
