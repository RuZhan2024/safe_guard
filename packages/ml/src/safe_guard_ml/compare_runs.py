"""Compare experiments across seeds (``sg-ml compare-runs``).

One training run is one draw: on these small validation sets two settings can differ by a
clip or two purely by chance. Each experiment is therefore trained with several seeds
(runs named ``<experiment>_s<seed>``) and compared by the mean and spread of its
validation results. Test and replay columns are reported for information only.
"""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_RUN = re.compile(r"^\d{8}-\d{6}-(?P<exp>.+)_s(?P<seed>\d+)$")


@dataclass
class Group:
    experiment: str
    runs: dict[int, Path] = field(default_factory=dict[int, Path])  # seed -> newest run
    rows: list[dict[str, float]] = field(default_factory=list[dict[str, float]])


def _row(run: Path) -> dict[str, float]:
    m: dict[str, Any] = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    res: dict[str, dict[str, Any]] = m["results"]["balanced"]
    out: dict[str, float] = {"val_ap": float(m["best_val_ap"])}
    for name, key in (("val", "val"), ("caucafall test", "cauc"), ("le2i test", "le2i"),
                      ("replay test", "replay")):  # fmt: skip
        r = res.get(name)
        if not r:
            continue
        out[f"{key}_falls"] = float(r["n_detected"])
        out[f"{key}_n_falls"] = float(r["n_falls"])
        out[f"{key}_adl_alert"] = float(r["adl_clips_with_alert"])
        out[f"{key}_n_adl"] = float(r["n_adl_clips"])
        out[f"{key}_correct"] = float(r["correct_clips"])
        out[f"{key}_n"] = float(r["n_clips"])
    return out


def collect(runs_dir: Path, experiments: Sequence[str]) -> list[Group]:
    groups = {e: Group(e) for e in experiments}
    for run in sorted(runs_dir.iterdir()) if runs_dir.is_dir() else []:
        m = _RUN.match(run.name)
        if not m or m["exp"] not in groups or not (run / "metrics.json").is_file():
            continue
        groups[m["exp"]].runs[int(m["seed"])] = run  # sorted by time: newest wins
    for g in groups.values():
        g.rows = [_row(r) for _seed, r in sorted(g.runs.items())]
    return list(groups.values())


def _stat(rows: list[dict[str, float]], key: str, digits: int = 1) -> str:
    vals = [r[key] for r in rows if key in r]
    if not vals:
        return "-"
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def _of(rows: list[dict[str, float]], key: str, total: str) -> str:
    vals = [r[total] for r in rows if total in r]
    return f"{_stat(rows, key)} / {vals[0]:.0f}" if vals else "-"


def render(groups: Sequence[Group]) -> str:
    lines = [
        "# Experiments over seeds",
        "",
        "Mean ± standard deviation over seeds (balanced preset). Choose on the validation "
        "columns; test and replay are for information.",
        "",
        "| Experiment | Seeds | Val AP | Val falls | Val ADL clips with alert | Val clips correct "
        "| CAUCAFall test falls | LE2i test falls | Replay correct |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for g in groups:
        r = g.rows
        lines.append(
            f"| {g.experiment} | {len(r)} | {_stat(r, 'val_ap', 3)} | "
            f"{_of(r, 'val_falls', 'val_n_falls')} | {_of(r, 'val_adl_alert', 'val_n_adl')} | "
            f"{_of(r, 'val_correct', 'val_n')} | {_of(r, 'cauc_falls', 'cauc_n_falls')} | "
            f"{_of(r, 'le2i_falls', 'le2i_n_falls')} | {_of(r, 'replay_correct', 'replay_n')} |"
        )
    lines += ["", "Runs:", ""]
    for g in groups:
        for seed, run in sorted(g.runs.items()):
            lines.append(f"- {g.experiment} seed {seed}: `{run.name}`")
    return "\n".join(lines) + "\n"
