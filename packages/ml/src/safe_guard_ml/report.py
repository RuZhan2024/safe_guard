"""Markdown summary of the clip index (``sg-ml report-data``)."""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Sequence

from safe_guard_ml.index import Clip, ClipIndex
from safe_guard_ml.splits import SPLITS


def _fmt_hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f}"


def _row(cells: Sequence[object]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def data_report(index: ClipIndex, title: str = "Data report") -> str:
    lines = [f"# {title}", "", f"Index fingerprint: `{index.fingerprint()}`", ""]
    lines += [
        "## Overview",
        "",
        _row(
            [
                "Dataset",
                "Clips",
                "Fall clips",
                "ADL clips",
                "Hours",
                "ADL hours",
                "Groups",
                "Frame rates",
                "Sizes",
                "Fall label",
            ]
        ),
        _row(["---"] * 10),
    ]
    for name in index.datasets():
        clips = list(index.filter(dataset=name))
        falls = [c for c in clips if c.has_fall]
        fps = Counter(f"{c.fps:g}" for c in clips)
        sizes = Counter(f"{c.width}x{c.height}" for c in clips)
        lines.append(
            _row(
                [
                    name,
                    len(clips),
                    len(falls),
                    len(clips) - len(falls),
                    _fmt_hours(sum(c.duration_s for c in clips)),
                    _fmt_hours(sum(c.duration_s for c in clips if not c.has_fall)),
                    len({c.group for c in clips}),
                    ", ".join(f"{k} ({v})" for k, v in sorted(fps.items())),
                    ", ".join(f"{k} ({v})" for k, v in sorted(sizes.items())),
                    clips[0].fall_label,
                ]
            )
        )
    lines += [
        "",
        "## Fall intervals",
        "",
        _row(["Dataset", "Falls", "Duration min", "median", "max (s)", "Onset median (s)"]),
        _row(["---"] * 6),
    ]
    for name in index.datasets():
        durs = [f.end_s - f.start_s for c in index.filter(dataset=name) for f in c.falls]
        onsets = [f.start_s for c in index.filter(dataset=name) for f in c.falls]
        if durs:
            lines.append(
                _row(
                    [
                        name,
                        len(durs),
                        f"{min(durs):.2f}",
                        f"{statistics.median(durs):.2f}",
                        f"{max(durs):.2f}",
                        f"{statistics.median(onsets):.2f}",
                    ]
                )
            )
        else:
            lines.append(_row([name, 0, "-", "-", "-", "-"]))
    lines += [
        "",
        "## Splits",
        "",
        _row(["Dataset", "Split", "Clips", "Fall clips", "ADL hours", "Groups"]),
        _row(["---"] * 6),
    ]
    for name in index.datasets():
        for split in SPLITS:
            clips: list[Clip] = list(index.filter(dataset=name, split=split))
            if not clips:
                continue
            lines.append(
                _row(
                    [
                        name,
                        split,
                        len(clips),
                        sum(c.has_fall for c in clips),
                        _fmt_hours(sum(c.duration_s for c in clips if not c.has_fall)),
                        ", ".join(sorted({c.group for c in clips}))
                        if len({c.group for c in clips}) <= 12
                        else len({c.group for c in clips}),
                    ]
                )
            )
    lines += ["", "## Activities", ""]
    for name in index.datasets():
        acts = Counter(c.activity or c.scene or "-" for c in index.filter(dataset=name))
        lines.append(f"- **{name}**: " + ", ".join(f"{k} ({v})" for k, v in sorted(acts.items())))
    return "\n".join(lines) + "\n"
