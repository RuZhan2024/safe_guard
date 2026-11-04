"""Model bundles: the only contract between the ML pipeline and the product (task M3-01).

A bundle is a folder::

    model.onnx      the network: features [batch, T, F] -> logit [batch]
    bundle.yaml     everything else the product needs (see :class:`BundleManifest`)
    golden.npz      a few real input windows with the logits the exporter measured
    MODEL_CARD.md   data, results and limitations, for people

The API loads a bundle with :meth:`ModelBundle.load`, which checks the model file's
hash, and scores with :meth:`ModelBundle.predictor`. Thresholds, the feature spec and the
pose-model hash live only here, so the training pipeline and the product cannot disagree.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from safe_guard_core.features import FeatureSpec
from safe_guard_core.policy import PolicyConfig

MANIFEST = "bundle.yaml"
GOLDEN = "golden.npz"
MODEL_CARD = "MODEL_CARD.md"

#: Largest allowed difference between the exporter's probabilities and the runtime's.
PARITY_TOLERANCE = 1e-5

LogitsFn = Callable[[npt.NDArray[np.float32]], npt.NDArray[np.float64]]


class BundleError(Exception):
    """A bundle is missing, inconsistent or does not reproduce its golden outputs."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PoseModelRef(_Model):
    """The MediaPipe model the poses must come from (browser and training alike)."""

    name: str
    version: int
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    url: str


class Provenance(_Model):
    run: str
    experiment: str
    config_file: str | None = None
    git: str | None = None
    index_fingerprint: str | None = None
    poses: str | None = None
    torch: str | None = None
    trained_utc: str | None = None


class GateResult(_Model):
    name: str
    passed: bool
    detail: str


Metrics = dict[str, dict[str, float | int | None]]


class BundleManifest(_Model):
    format_version: Literal[1] = 1
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    version: str
    created_utc: str
    model_file: str = "model.onnx"
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_name: str = "features"
    output_name: str = "logit"
    members_name: str | None = Field(
        default=None, description="Second ONNX output with the members' logits (ensembles)"
    )
    opset: int
    features: FeatureSpec
    pose_model: PoseModelRef
    temperature: float = Field(gt=0)
    default_preset: str = "balanced"
    presets: dict[str, PolicyConfig]
    metrics: Metrics = Field(
        default_factory=dict[str, dict[str, float | int | None]],
        description="Evaluation results per set (default preset), from the training run",
    )
    runtime_metrics: Metrics = Field(
        default_factory=dict[str, dict[str, float | int | None]],
        description="The same sets scored again through this bundle's runtime path",
    )
    gates: list[GateResult] = Field(default_factory=list[GateResult])
    accepted_failed_gates: str | None = Field(
        default=None, description="Why the bundle was promoted although a gate failed"
    )
    provenance: Provenance

    @model_validator(mode="after")
    def _default_preset_exists(self) -> BundleManifest:
        if self.default_preset not in self.presets:
            raise ValueError(f"default preset {self.default_preset!r} is not in presets")
        return self

    @property
    def gates_passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def write(self, folder: Path) -> None:
        text = yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
        (folder / MANIFEST).write_text(text, encoding="utf-8", newline="\n")

    @classmethod
    def read(cls, folder: Path) -> BundleManifest:
        path = folder / MANIFEST
        if not path.is_file():
            raise BundleError(f"no {MANIFEST} in {folder}")
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def sigmoid(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return 0.5 * (1.0 + np.tanh(0.5 * x))  # stable for large |x|


@dataclass(frozen=True)
class ModelBundle:
    path: Path
    manifest: BundleManifest

    @classmethod
    def load(cls, path: Path) -> ModelBundle:
        """Read and check a bundle (manifest valid, model file present with the right hash)."""
        manifest = BundleManifest.read(path)
        model = path / manifest.model_file
        if not model.is_file():
            raise BundleError(f"model file {model} is missing")
        if sha256_file(model) != manifest.model_sha256:
            raise BundleError(f"{model} does not match the sha256 in {MANIFEST}")
        return cls(path, manifest)

    @property
    def model_path(self) -> Path:
        return self.path / self.manifest.model_file

    @property
    def spec(self) -> FeatureSpec:
        return self.manifest.features

    def policy(self, preset: str | None = None) -> PolicyConfig:
        name = preset or self.manifest.default_preset
        try:
            return self.manifest.presets[name]
        except KeyError:
            raise BundleError(f"unknown preset {name!r}") from None

    def probabilities(
        self, logits: npt.NDArray[np.float64] | npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float64]:
        """Calibrated probabilities from raw logits."""
        return sigmoid(np.asarray(logits, dtype=np.float64) / self.manifest.temperature)

    def _onnx(self, threads: int) -> Any:
        from safe_guard_core.onnx_model import OnnxModel

        m = self.manifest
        return OnnxModel(
            self.model_path,
            m.input_name,
            m.output_name,
            threads=threads,
            members_name=m.members_name,
        )

    def logits_fn(self, threads: int = 1) -> LogitsFn:
        fn: LogitsFn = self._onnx(threads).logits
        return fn

    def spread(self, member_logits: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """How much ensemble members disagree: std of their calibrated probabilities."""
        return np.asarray(self.probabilities(member_logits).std(axis=-1), dtype=np.float64)

    def predictor(
        self, threads: int = 1
    ) -> Callable[[npt.NDArray[np.float32]], tuple[float, float]]:
        """``features [T, F] -> (calibrated probability, members' spread)`` for
        :mod:`safe_guard_core.runtime`; the spread is 0 for a single model."""
        model = self._onnx(threads)

        def predict(features: npt.NDArray[np.float32]) -> tuple[float, float]:
            logits, members = model.run(features[None])
            p = float(self.probabilities(logits)[0])
            return p, (float(self.spread(members)[0]) if members is not None else 0.0)

        return predict

    def check_golden(self, logits: LogitsFn | None = None) -> float:
        """Run the golden inputs and return the largest probability difference. Raises
        :class:`BundleError` if it exceeds :data:`PARITY_TOLERANCE`."""
        path = self.path / GOLDEN
        if not path.is_file():
            raise BundleError(f"no {GOLDEN} in {self.path}")
        with np.load(path) as z:
            x = z["features"].astype(np.float32)
            expected = z["logits"].astype(np.float64)
        spec = self.spec
        want = (spec.n_frames, spec.n_features)
        if x.shape[1:] != want:
            raise BundleError(
                f"golden inputs have shape {x.shape[1:]}, the feature spec needs {want}"
            )
        got = (logits or self.logits_fn())(x)
        diff = float(np.max(np.abs(self.probabilities(got) - self.probabilities(expected))))
        if not math.isfinite(diff) or diff > PARITY_TOLERANCE:
            raise BundleError(f"golden check failed: max |dp| = {diff:.3g} > {PARITY_TOLERANCE}")
        return diff


def write_golden(
    folder: Path, features: npt.NDArray[np.float32], logits: npt.NDArray[np.float64]
) -> None:
    np.savez_compressed(
        folder / GOLDEN,
        features=np.asarray(features, dtype=np.float32),
        logits=np.asarray(logits, dtype=np.float64),
    )
