"""CLI tests. They need Typer (installed by `python tasks.py setup`) and OpenCV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

typer_testing = pytest.importorskip("typer.testing")
cv2 = pytest.importorskip("cv2")

from safe_guard_ml.cli import app  # noqa: E402


def _video(path: Path, n: int = 60, fps: float = 25.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), fps, (32, 24))
    for _ in range(n):
        w.write(np.zeros((24, 32, 3), dtype=np.uint8))
    w.release()


def test_ingest_report_and_splits(tmp_path: Path) -> None:
    data, configs = tmp_path / "data", tmp_path / "configs"
    scene = data / "raw" / "LE2i" / "Home_01"
    (scene / "Annotation_files").mkdir(parents=True)
    for n in range(1, 7):
        _video(scene / "Videos" / f"video ({n}).avi")
        (scene / "Annotation_files" / f"video ({n}).txt").write_text(
            "10\n30\n" if n <= 3 else "0\n0\n"
        )
    (configs / "datasets").mkdir(parents=True)
    (configs / "datasets" / "le2i.yaml").write_text(
        "name: le2i\nadapter: le2i\nroot: raw/LE2i\nfall_label: descent\n"
        "scenes: [Home_01]\nsplit: {strategy: stratified}\n"
    )
    runner = typer_testing.CliRunner()
    common = ["--data-dir", str(data), "--configs-dir", str(configs)]

    res = runner.invoke(app, ["ingest", *common])
    assert res.exit_code == 0, res.output
    assert "le2i" in res.output
    assert (configs / "splits" / "le2i.yaml").exists()

    res = runner.invoke(app, ["make-splits", *common])
    assert res.exit_code == 1  # refuses to overwrite without --force
    res = runner.invoke(app, ["make-splits", "--force", *common])
    assert res.exit_code == 0, res.output

    out = tmp_path / "report.md"
    res = runner.invoke(app, ["report-data", "--out", str(out), "--data-dir", str(data)])
    assert res.exit_code == 0, res.output
    assert "| le2i | 6 | 3 | 3 |" in out.read_text(encoding="utf-8")


def test_make_fixture(tmp_path: Path) -> None:
    res = typer_testing.CliRunner().invoke(app, ["make-fixture", str(tmp_path), "--per-class", "3"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "index" / "clips.jsonl").exists()
