from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from safe_guard_core.features import FeatureSpec, window_features
from safe_guard_core.poses import PoseSequence
from safe_guard_ml.augment import augment_segment
from safe_guard_ml.experiment import AugmentConfig, LabelRule
from safe_guard_ml.fixtures import make_fixture_dataset
from safe_guard_ml.index import Clip
from safe_guard_ml.windows import WindowSet, window_label

RULE = LabelRule(descent_s=1.5, min_overlap_s=0.3, ignore_after_s=2.0)


def _clip(fall: tuple[float, float] | None, label: str = "descent") -> Clip:
    return Clip.model_validate(
        {"clip_id": "d/c", "dataset": "d", "video": "v", "group": "g", "fps": 25,
         "n_frames": 500, "width": 640, "height": 480, "fall_label": label,
         "falls": [{"start_s": fall[0], "end_s": fall[1]}] if fall else []}
    )  # fmt: skip


# Descent 5.0-6.0 s, 2.0 s windows, min overlap 0.3 s, ignore up to 2.0 s after the descent.
@pytest.mark.parametrize(
    ("end_s", "expected"),
    [
        (4.0, (0, 1.0)),  # window 2.0-4.0: before the fall
        (5.1, (0, 0.0)),  # 0.1 s overlap: too little, ignored
        (5.3, (1, 1.0)),  # 0.3 s overlap
        (7.0, (1, 1.0)),  # window 5.0-7.0 contains the whole descent
        (7.9, (0, 0.0)),  # window 5.9-7.9: 0.1 s overlap, ends within the ignore zone
        (8.5, (0, 1.0)),  # window 6.5-8.5: lying only, past the ignore zone: negative
        (12.0, (0, 1.0)),
    ],
)
def test_window_label_descent(end_s: float, expected: tuple[int, float]) -> None:
    assert window_label(_clip((5.0, 6.0)), end_s, 2.0, RULE) == expected


def test_window_label_onset_to_end_uses_descent_s() -> None:
    clip = _clip((5.0, 15.0), label="onset_to_end")  # labelled to the end of the clip
    assert window_label(clip, 6.0, 2.0, RULE) == (1, 1.0)  # descent taken as 5.0-6.5
    assert window_label(clip, 8.4, 2.0, RULE) == (0, 0.0)  # 0.1 s overlap: ignored
    assert window_label(clip, 9.0, 2.0, RULE) == (0, 1.0)  # lying, past the ignore zone
    assert window_label(clip, 12.0, 2.0, RULE) == (0, 1.0)


def test_short_descent_needs_only_its_own_length() -> None:
    clip = _clip((5.0, 5.2))  # 0.2 s descent, shorter than min_overlap_s
    assert window_label(clip, 6.0, 2.0, RULE) == (1, 1.0)
    assert window_label(clip, 5.1, 2.0, RULE) == (0, 0.0)


def test_window_set_on_fixture(tmp_path: Path) -> None:
    idx = make_fixture_dataset(tmp_path / "poses", tmp_path / "i.jsonl", n_per_class=3, seconds=6)
    spec = FeatureSpec(rate_hz=25, window_s=2.0, stride_s=0.25)
    ws = WindowSet(list(idx), tmp_path / "poses", spec, RULE)
    summary = ws.summary()
    assert summary["clips"] == 9
    assert summary["positive"] > 0
    assert summary["negative"] > summary["positive"]
    x = ws.all_features()
    assert x.shape == (len(ws), 50, spec.n_features)
    assert np.isfinite(x).all()
    # positives only come from fall clips
    fall_clips = {i for i, c in enumerate(ws.clips) if c.has_fall}
    assert all(s.clip in fall_clips for s in ws.samples if s.label == 1)
    per_clip = ws.clip_indices()
    assert sum(len(v) for v in per_clip.values()) == len(ws)


def test_window_set_reports_missing_poses(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="extract-poses"):
        WindowSet([_clip(None)], tmp_path, FeatureSpec(), RULE)


def test_augmentation_keeps_shapes_and_changes_values(tmp_path: Path) -> None:
    idx = make_fixture_dataset(tmp_path / "p", tmp_path / "i.jsonl", n_per_class=1, seconds=6)
    clip = next(c for c in idx if c.has_fall)
    seq = PoseSequence.load(tmp_path / "p" / f"{clip.clip_id}.npz")
    spec = FeatureSpec()
    end = 5000.0
    rng = np.random.default_rng(0)
    cfg = AugmentConfig(mirror_p=1.0, rotate_deg=10, jitter=0.01, frame_drop_p=0.1, time_warp=0.2)
    aug = augment_segment(seq, end, spec, 4 / 3, cfg, rng)
    assert aug.t_ms[-1] <= end
    assert np.all(np.diff(aug.t_ms) > 0)
    base = window_features(seq, end, spec, 4 / 3)
    new = window_features(aug, end, spec, 4 / 3)
    assert new.shape == base.shape
    assert np.isfinite(new).all()
    assert not np.allclose(new, base)
    # No augmentation at all leaves the features unchanged.
    off = AugmentConfig(mirror_p=0, rotate_deg=0, jitter=0, frame_drop_p=0, time_warp=0)
    same = window_features(augment_segment(seq, end, spec, 4 / 3, off, rng), end, spec, 4 / 3)
    np.testing.assert_allclose(same, base, atol=1e-6)


def test_clip_mode_fall_windows_are_unlabelled() -> None:
    clip = _clip((0.0, 20.0)).model_copy(update={"evaluation": "clip"})
    assert window_label(clip, 6.0, 2.0, RULE) == (0, 0.0)


def test_limit_dataset_keeps_balanced_subset(tmp_path: Path) -> None:
    idx = make_fixture_dataset(tmp_path / "p", tmp_path / "i.jsonl", n_per_class=4, seconds=6)
    ws = WindowSet(list(idx), tmp_path / "p", FeatureSpec(), RULE)
    n_pos = int(((ws.labels == 1) & (ws.weights > 0)).sum())
    ws.limit_dataset("synthetic", 10, balanced=True, rng=np.random.default_rng(0))
    assert ws.count("synthetic") == 10
    kept_pos = int(((ws.labels == 1) & (ws.weights > 0)).sum())
    assert kept_pos == min(5, n_pos)
