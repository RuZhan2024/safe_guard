"""Training-time augmentation of raw pose sequences (task M2-05).

Augmentations are applied to the raw landmarks around one window, before resampling and
featurisation, so they exercise the same preprocessing the product uses:

- **mirror**: left/right flip of the image and landmark identities;
- **rotate**: small in-plane rotation about the person's hips (camera roll);
- **jitter**: Gaussian landmark noise (browser pose estimates are noisier);
- **frame drop**: random missing detections (tests gap handling);
- **time warp**: faster or slower motion around the window end.
"""

from __future__ import annotations

import math

import numpy as np

from safe_guard_core.features import FeatureSpec
from safe_guard_core.poses import PoseSequence
from safe_guard_core.skeleton import MIRROR, L
from safe_guard_ml.experiment import AugmentConfig


def segment(seq: PoseSequence, start_ms: float, end_ms: float) -> PoseSequence:
    lo = int(np.searchsorted(seq.t_ms, start_ms, side="left"))
    hi = int(np.searchsorted(seq.t_ms, end_ms, side="right"))
    return PoseSequence(
        seq.t_ms[lo:hi], seq.landmarks[lo:hi], seq.visibility[lo:hi], seq.presence[lo:hi], seq.meta
    )


def augment_segment(
    seq: PoseSequence,
    end_ms: float,
    spec: FeatureSpec,
    aspect: float,
    cfg: AugmentConfig,
    rng: np.random.Generator,
) -> PoseSequence:
    """Return an augmented copy of the frames that a window ending at ``end_ms`` can use."""
    warp = 1.0 + rng.uniform(-cfg.time_warp, cfg.time_warp) if cfg.time_warp > 0 else 1.0
    span_ms = (spec.window_s + spec.max_gap_s + 0.5) * 1000.0 * max(warp, 1.0)
    seg = segment(seq, end_ms - span_ms, end_ms)
    if len(seg) == 0:
        return seg
    t = seg.t_ms.astype(np.float64)
    lms = seg.landmarks.copy()
    vis = seg.visibility.copy()
    pres = seg.presence.copy()

    if warp != 1.0:  # stretch time around the window end
        t = end_ms - (end_ms - t) / warp
    t_int = np.round(t).astype(np.int64)
    keep = np.concatenate([[True], np.diff(t_int) > 0])
    t_int, lms, vis, pres = t_int[keep], lms[keep], vis[keep], pres[keep]

    det = pres > 0
    if rng.random() < cfg.mirror_p:
        lms = lms[:, list(MIRROR)]
        vis = vis[:, list(MIRROR)]
        lms[:, :, 0] = 1.0 - lms[:, :, 0]

    if cfg.rotate_deg > 0 and det.any():
        ang = math.radians(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
        c, s = math.cos(ang), math.sin(ang)
        hips = lms[det][:, [L.LEFT_HIP, L.RIGHT_HIP], :2].reshape(-1, 2)
        cx, cy = float(np.nanmean(hips[:, 0])) * aspect, float(np.nanmean(hips[:, 1]))
        x = lms[:, :, 0] * aspect - cx
        y = lms[:, :, 1] - cy
        lms[:, :, 0] = (x * c - y * s + cx) / aspect
        lms[:, :, 1] = x * s + y * c + cy

    if cfg.jitter > 0:
        lms[:, :, :2] += rng.normal(0.0, cfg.jitter, size=lms[:, :, :2].shape).astype(np.float32)

    if cfg.frame_drop_p > 0:
        drop = rng.random(pres.shape[0]) < cfg.frame_drop_p
        pres = np.where(drop, 0.0, pres).astype(np.float32)

    return PoseSequence(
        t_ms=t_int,
        landmarks=lms.astype(np.float32),
        visibility=vis.astype(np.float32),
        presence=pres.astype(np.float32),
        meta=seq.meta,
    )
