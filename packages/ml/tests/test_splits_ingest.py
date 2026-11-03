from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from safe_guard_ml.config import DatasetConfig, SplitName
from safe_guard_ml.index import Clip, ClipIndex
from safe_guard_ml.ingest import Paths, build_index
from safe_guard_ml.report import data_report
from safe_guard_ml.splits import SplitAssignment, check_no_leakage, make_assignment
from safe_guard_ml.video import VideoInfo

from .conftest import write_video_stub

Probe = Callable[[Path], VideoInfo]


def _clip(cid: str, group: str, fall: bool, dataset: str = "d") -> Clip:
    return Clip.model_validate(
        {
            "clip_id": cid,
            "dataset": dataset,
            "video": f"{cid}.avi",
            "group": group,
            "fps": 20,
            "n_frames": 200,
            "width": 10,
            "height": 10,
            "fall_label": "descent",
            "falls": [{"start_s": 1, "end_s": 2}] if fall else [],
        }
    )


def _cfg(strategy: str) -> DatasetConfig:
    return DatasetConfig.model_validate(
        {
            "name": "d",
            "adapter": "le2i",
            "root": "x",
            "fall_label": "descent",
            "split": {"strategy": strategy, "seed": 7},
        }
    )


def test_group_split_keeps_groups_together_and_is_deterministic() -> None:
    clips = [_clip(f"d/s{s}_{a}", f"S{s:02d}", a < 5) for s in range(10) for a in range(10)]
    a1 = make_assignment(_cfg("group"), clips)
    a2 = make_assignment(_cfg("group"), clips)
    assert a1 == a2
    assert [len(a1.members[s]) for s in ("train", "val", "test")] == [6, 2, 2]
    assigned = [c.model_copy(update={"split": a1.split_of(c)}) for c in clips]
    check_no_leakage(assigned)


def test_stratified_split_balances_falls() -> None:
    clips = [_clip(f"d/c{i:03d}", f"d/c{i:03d}", i < 60) for i in range(100)]
    a = make_assignment(_cfg("stratified"), clips)
    by_id = {c.clip_id: c for c in clips}
    expected: tuple[tuple[SplitName, int], ...] = (("train", 36), ("val", 12), ("test", 12))
    for split, n_fall in expected:
        assert sum(by_id[i].has_fall for i in a.members[split]) == n_fall


def test_leakage_is_detected() -> None:
    clips = [
        _clip("d/a", "S01", True).model_copy(update={"split": "train"}),
        _clip("d/b", "S01", False).model_copy(update={"split": "test"}),
    ]
    with pytest.raises(ValueError, match="leakage"):
        check_no_leakage(clips)


def test_unknown_clip_in_split_file_is_reported() -> None:
    a = SplitAssignment(
        dataset="d",
        strategy="stratified",
        unit="clip",
        members={"train": ["d/a"], "val": [], "test": []},
    )
    with pytest.raises(KeyError, match="make-splits"):
        a.split_of(_clip("d/zzz", "d/zzz", False))


def _write_le2i(data: Path) -> None:
    root = data / "raw" / "LE2i"
    for n in range(1, 11):
        write_video_stub(root / "Home_01" / "Videos" / f"video ({n}).avi", 25, 250, 320, 240)
        ann = root / "Home_01" / "Annotation_files"
        ann.mkdir(parents=True, exist_ok=True)
        (ann / f"video ({n}).txt").write_text("48\n80\n" if n <= 6 else "0\n0\n")


def test_build_index_end_to_end(tmp_path: Path, fake_probe: Probe) -> None:
    data, configs = tmp_path / "data", tmp_path / "configs"
    _write_le2i(data)
    (configs / "datasets").mkdir(parents=True)
    (configs / "datasets" / "le2i.yaml").write_text(
        "name: le2i\nadapter: le2i\nroot: raw/LE2i\nfall_label: descent\n"
        "scenes: [Home_01]\nsplit: {strategy: stratified, seed: 1}\n"
    )
    paths = Paths(data_dir=data, configs_dir=configs)
    index = build_index(paths, probe=fake_probe)

    assert len(index) == 10
    assert all(c.split is not None for c in index)
    assert paths.split_file("le2i").exists()
    assert ClipIndex.read_jsonl(paths.index_file).fingerprint() == index.fingerprint()

    # A second run reuses the committed split file.
    saved = paths.split_file("le2i").read_text(encoding="utf-8")
    again = build_index(paths, probe=fake_probe)
    assert paths.split_file("le2i").read_text(encoding="utf-8") == saved
    assert [c.split for c in again] == [c.split for c in index]

    report = data_report(index)
    assert "| le2i | 10 | 6 | 4 |" in report
    assert "## Splits" in report
