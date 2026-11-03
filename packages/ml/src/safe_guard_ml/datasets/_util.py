"""Small helpers shared by the dataset adapters."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

from safe_guard_ml.video import VideoInfo

Prober = Callable[[Path], VideoInfo]


def slug(text: str) -> str:
    """Lower-case identifier: letters, digits and underscores."""
    out = "".join(ch.lower() if ch.isalnum() else "_" for ch in text.strip())
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def rel_posix(path: Path, data_dir: Path) -> str:
    return path.relative_to(data_dir).as_posix()


def is_hidden(name: str) -> bool:
    """macOS metadata (``._*``, ``.DS_Store``) and other dot files."""
    return name.startswith(".")


def subdirs(folder: Path) -> Iterator[Path]:
    """Visible sub-folders, sorted by name."""
    return iter(sorted(p for p in folder.iterdir() if p.is_dir() and not is_hidden(p.name)))
