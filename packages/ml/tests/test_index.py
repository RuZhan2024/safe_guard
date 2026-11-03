from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from safe_guard_ml.index import Clip, ClipIndex, FallInterval


def make_clip(clip_id: str = "d/a", **kw: object) -> Clip:
    base: dict[str, object] = {
        "clip_id": clip_id,
        "dataset": "d",
        "video": "raw/d/a.avi",
        "group": "g1",
        "fps": 20.0,
        "n_frames": 200,
        "width": 720,
        "height": 480,
        "fall_label": "descent",
    }
    base.update(kw)
    return Clip.model_validate(base)


def test_fall_interval_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        FallInterval(start_s=2.0, end_s=1.0)


def test_fall_must_lie_inside_clip() -> None:
    with pytest.raises(ValidationError):
        make_clip(falls=[{"start_s": 9.0, "end_s": 12.0}])  # clip is 10 s
    clip = make_clip(falls=[{"start_s": 9.0, "end_s": 10.2}])  # within tolerance
    assert clip.has_fall
    assert clip.duration_s == pytest.approx(10.0)


def test_index_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ClipIndex([make_clip("d/a"), make_clip("d/a")])


def test_jsonl_round_trip_and_fingerprint(tmp_path: Path) -> None:
    idx = ClipIndex(
        [make_clip("d/a"), make_clip("d/b", falls=[{"start_s": 1.0, "end_s": 2.0}], split="test")]
    )
    path = tmp_path / "index" / "clips.jsonl"
    idx.write_jsonl(path)
    back = ClipIndex.read_jsonl(path)
    assert [c.clip_id for c in back] == ["d/a", "d/b"]
    assert back["d/b"].falls[0].end_s == 2.0
    assert back.fingerprint() == idx.fingerprint()
    assert len(back.filter(split="test")) == 1
