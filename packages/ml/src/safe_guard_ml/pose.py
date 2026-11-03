"""Pose model configuration and download (``configs/pose.yaml``)."""

from __future__ import annotations

import hashlib
import re
import urllib.request
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class PoseModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    version: int
    url: str
    sha256: str | None = None


class LandmarkerOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    num_poses: int = Field(default=1, ge=1)
    min_pose_detection_confidence: float = Field(default=0.5, ge=0, le=1)
    min_pose_presence_confidence: float = Field(default=0.5, ge=0, le=1)
    min_tracking_confidence: float = Field(default=0.5, ge=0, le=1)


class PoseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: PoseModelSpec
    landmarker: LandmarkerOptions = LandmarkerOptions()

    @classmethod
    def load(cls, path: Path) -> PoseConfig:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    @property
    def model_id(self) -> str:
        """Folder name for poses made with this model, e.g. ``pose_landmarker_full-v1-1a2b3c4d``."""
        if not self.model.sha256:
            raise ValueError("pose model sha256 is not recorded yet; run `sg-ml fetch-pose-model`")
        return f"{self.model.name}-v{self.model.version}-{self.model.sha256[:8]}"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def model_path(cfg: PoseConfig, data_dir: Path) -> Path:
    return data_dir / "models" / "pose" / f"{cfg.model.name}-v{cfg.model.version}.task"


def record_sha256(config_path: Path, sha: str) -> None:
    """Write the sha256 into ``configs/pose.yaml`` while keeping its comments."""
    text = config_path.read_text(encoding="utf-8")
    new, n = re.subn(r"(?m)^(\s*sha256:)\s*(null|~)?\s*$", rf"\1 {sha}", text, count=1)
    if n != 1:
        raise ValueError(f"could not find an empty `sha256:` entry in {config_path}")
    config_path.write_text(new, encoding="utf-8", newline="\n")


def fetch_pose_model(config_path: Path, data_dir: Path) -> tuple[Path, str]:
    """Download the pose model if needed and verify its hash.

    On the first download (no hash in the config yet) the hash is recorded in the config,
    which should then be committed. Returns ``(path, sha256)``.
    """
    cfg = PoseConfig.load(config_path)
    dest = model_path(cfg, data_dir)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(cfg.model.url, timeout=60) as resp, tmp.open("wb") as out:
            while block := resp.read(1 << 20):
                out.write(block)
        tmp.replace(dest)
    sha = sha256_file(dest)
    if cfg.model.sha256 is None:
        record_sha256(config_path, sha)
    elif sha != cfg.model.sha256:
        raise ValueError(
            f"pose model hash mismatch for {dest}: expected {cfg.model.sha256}, got {sha}. "
            "Delete the file to download it again, or update configs/pose.yaml deliberately."
        )
    return dest, sha
