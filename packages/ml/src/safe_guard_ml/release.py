"""From a training run to a product bundle (tasks M3-02 to M3-07).

``build_bundle`` exports the run's network to ONNX, checks that ONNX Runtime reproduces
PyTorch's probabilities, stores golden inputs, scores every test set again through the
product's own runtime path (``StreamScorer`` + ONNX + ``AlertPolicy``, frame by frame),
checks the acceptance gates of PLAN.md section 8 and writes the model card.
``promote`` copies a bundle to ``models/`` once the gates pass, or with a recorded reason.

This module needs no PyTorch; the exporter is passed in (see :mod:`safe_guard_ml.export`).
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import yaml

from safe_guard_core.bundle import (
    MODEL_CARD,
    PARITY_TOLERANCE,
    BundleError,
    BundleManifest,
    GateResult,
    Metrics,
    ModelBundle,
    PoseModelRef,
    Provenance,
    sha256_file,
    write_golden,
)
from safe_guard_core.features import FeatureSpec
from safe_guard_core.policy import AlertPolicy, PolicyConfig
from safe_guard_core.poses import PoseSequence
from safe_guard_core.runtime import Predictor, StreamScorer
from safe_guard_ml.experiment import ExperimentConfig
from safe_guard_ml.index import Clip, ClipIndex
from safe_guard_ml.metrics import ClipResult, MatchConfig, evaluate_clip, summarize, wilson_interval
from safe_guard_ml.windows import WindowSet

Log = Callable[[str], None]
LogitsFn = Callable[[npt.NDArray[np.float32]], npt.NDArray[np.float64]]


MODEL_FILE = "model.onnx"
RUNTIME_EVAL = "runtime_eval.json"
GOLDEN_PER_CLASS = 8
MAX_BUNDLE_BYTES = 20_000_000
PARITY_WINDOWS = 512

METRIC_KEYS = (
    "window_ap",
    "n_falls",
    "n_detected",
    "recall",
    "precision",
    "n_adl_clips",
    "adl_clips_with_alert",
    "false_alerts_adl",
    "false_alerts_per_hour",
    "correct_clips",
    "n_clips",
    "median_delay_s",
)


# --------------------------------------------------------------------------- gates


@dataclass(frozen=True)
class Gate:
    """An acceptance gate of PLAN.md section 8, checked on one evaluation set."""

    name: str
    set_name: str
    check: Callable[[dict[str, float | int | None]], bool]


def _num(m: dict[str, float | int | None], key: str) -> float:
    v = m.get(key)
    return math.nan if v is None else float(v)


GATES: tuple[Gate, ...] = (
    Gate(
        "CAUCAFall test: event recall >= 0.95",
        "caucafall test",
        lambda m: _num(m, "recall") >= 0.95,
    ),
    Gate(
        "Replay: >= 23/24 clips correct with 0 missed falls",
        "replay test",
        lambda m: _num(m, "correct_clips") >= 23 and _num(m, "n_detected") == _num(m, "n_falls"),
    ),
)


def _describe(m: dict[str, float | int | None]) -> str:
    parts = [f"falls {m.get('n_detected')}/{m.get('n_falls')}"]
    if m.get("n_adl_clips"):
        parts.append(
            f"ADL clips with an alert {m.get('adl_clips_with_alert')}/{m.get('n_adl_clips')}"
        )
    parts.append(f"clips correct {m.get('correct_clips')}/{m.get('n_clips')}")
    return ", ".join(parts)


def check_gates(metrics: Metrics) -> list[GateResult]:
    out: list[GateResult] = []
    for gate in GATES:
        m = metrics.get(gate.set_name)
        if m is None:
            out.append(GateResult(name=gate.name, passed=False, detail="set not evaluated"))
        else:
            out.append(GateResult(name=gate.name, passed=gate.check(m), detail=_describe(m)))
    return out


# --------------------------------------------------------------------------- run folder


@dataclass(frozen=True)
class RunInfo:
    path: Path
    config: ExperimentConfig
    meta: dict[str, Any]
    temperature: float
    presets: dict[str, PolicyConfig]
    metrics: dict[str, Any]

    @property
    def run_id(self) -> str:
        return self.path.name

    def set_metrics(self, preset: str) -> Metrics:
        res: dict[str, dict[str, Any]] = self.metrics["results"][preset]
        return {
            name: {k: m.get(k) for k in METRIC_KEYS} for name, m in res.items() if name != "val"
        }


def read_run(run_dir: Path) -> RunInfo:
    def need(name: str) -> Path:
        p = run_dir / name
        if not p.is_file():
            raise BundleError(f"{run_dir} has no {name}; is it a finished training run?")
        return p

    cfg = ExperimentConfig.load(need("config.yaml"))
    meta: dict[str, Any] = json.loads(need("meta.json").read_text(encoding="utf-8"))
    calibration: dict[str, Any] = json.loads(need("calibration.json").read_text(encoding="utf-8"))
    raw: Any = yaml.safe_load(need("policy.yaml").read_text(encoding="utf-8"))
    presets = {k: PolicyConfig.model_validate(v) for k, v in raw.items()}
    metrics: dict[str, Any] = json.loads(need("metrics.json").read_text(encoding="utf-8"))
    need("model.pt")
    return RunInfo(run_dir, cfg, meta, float(calibration["temperature"]), presets, metrics)


# --------------------------------------------------------------------------- export


@dataclass(frozen=True)
class Exported:
    opset: int
    input_name: str
    output_name: str
    torch_logits: LogitsFn  # the trained network in PyTorch, for the parity check
    members_name: str | None = None  # ensembles: output with the members' logits


class Exporter(Protocol):
    def __call__(self, run_dir: Path, spec: FeatureSpec, out: Path) -> Exported: ...


def parity_inputs(
    windows: WindowSet, n: int = PARITY_WINDOWS
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Up to ``n`` scorable windows (all positives first, then evenly spaced negatives)
    and their labels. Deterministic."""
    feats = windows.all_features()
    labels = windows.labels
    ok = windows.scorable
    pos = np.flatnonzero(ok & (labels == 1))[: n // 2]
    neg_all = np.flatnonzero(ok & (labels == 0))
    n_neg = min(len(neg_all), n - len(pos))
    neg = (
        neg_all[np.linspace(0, len(neg_all) - 1, n_neg).round().astype(int)]
        if n_neg
        else neg_all[:0]
    )
    idx = np.concatenate([pos, neg])
    return feats[idx], labels[idx] == 1


def golden_subset(
    is_pos: npt.NDArray[np.bool_], k: int = GOLDEN_PER_CLASS
) -> npt.NDArray[np.int64]:
    pos = np.flatnonzero(is_pos)
    neg = np.flatnonzero(~is_pos)
    pick = [
        p[np.linspace(0, len(p) - 1, min(k, len(p))).round().astype(int)]
        for p in (pos, neg)
        if len(p)
    ]
    return np.concatenate(pick).astype(np.int64)


# --------------------------------------------------------------------------- runtime evaluation


def stream_clip(
    seq: PoseSequence,
    predict: Predictor,
    spec: FeatureSpec,
    policy: PolicyConfig,
    aspect: float,
) -> AlertPolicy:
    """Feed a recorded clip to the product's runtime frame by frame, as the API would."""
    scorer = StreamScorer(predict, spec, aspect)
    alerts = AlertPolicy(policy)
    for i in range(len(seq)):
        present = bool(seq.presence[i] > 0)
        for score in scorer.push(
            int(seq.t_ms[i]),
            seq.landmarks[i] if present else None,
            seq.visibility[i] if present else None,
        ):
            alerts.update(score.end_ms / 1000.0, score.p, score.left_view, score.spread)
    alerts.finish()
    return alerts


def runtime_evaluate(
    clips_by_set: Mapping[str, Sequence[Clip]],
    poses_dir: Path,
    predict: Predictor,
    spec: FeatureSpec,
    policy: PolicyConfig,
    match: MatchConfig,
    transform: Callable[[PoseSequence], PoseSequence] | None = None,
) -> tuple[Metrics, list[dict[str, Any]]]:
    """Clip-level results of every set through the runtime path, and one row per clip.
    ``transform`` changes each pose sequence first (e.g. drops frames)."""
    metrics: Metrics = {}
    rows: list[dict[str, Any]] = []
    for set_name, clips in clips_by_set.items():
        results: list[ClipResult] = []
        for clip in clips:
            seq = PoseSequence.load(poses_dir / f"{clip.clip_id}.npz")
            if transform is not None:
                seq = transform(seq)
            events = stream_clip(seq, predict, spec, policy, clip.width / clip.height).events
            r = evaluate_clip(clip, events, match)
            results.append(r)
            rows.append(
                {
                    "set": set_name,
                    "clip_id": clip.clip_id,
                    "has_fall": clip.has_fall,
                    "detected": r.detected,
                    "false_alerts": r.false_alerts,
                    "alerts_s": [round(e.start_s, 2) for e in events],
                    "correct": r.detected if clip.has_fall else r.false_alerts == 0,
                }
            )
        s = summarize(results).as_dict()
        metrics[set_name] = {
            k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in s.items()
            if k in METRIC_KEYS
        }
    return metrics, rows


# --------------------------------------------------------------------------- model card


def _ci(k: float | int | None, n: float | int | None) -> str:
    if k is None or not n:
        return ""
    lo, hi = wilson_interval(int(k), int(n))
    return f" [{lo:.2f}-{hi:.2f}]"


def render_model_card(
    manifest: BundleManifest, rows: Sequence[dict[str, Any]], data_summary: dict[str, str]
) -> str:
    m = manifest
    p = m.presets[m.default_preset]
    ensemble = m.members_name is not None
    network = (
        "an ensemble of small temporal convolutional networks (trained with different seeds; "
        "their logits are averaged)"
        if ensemble
        else "a small temporal convolutional network"
    )
    lines = [
        f"# Model card: {m.name} {m.version}",
        "",
        "Fall detection from body pose. The browser runs MediaPipe Pose Landmarker on the camera",
        "image; only the skeleton reaches the server, which scores 2-second windows of movement",
        f"with {network} and raises an alert through a fixed policy.",
        "",
        "## Intended use",
        "",
        "- Indoor monitoring of one person by a single fixed camera, as an aid to a caregiver.",
        "- Not a medical device. Falls can be missed; it does not replace other safety measures.",
        "",
        "## Inputs",
        "",
        f"- Pose model: `{m.pose_model.name}` v{m.pose_model.version} "
        f"(sha256 `{m.pose_model.sha256[:16]}…`). Poses from any other model are out of scope.",
        f"- Windows of {m.features.window_s:g} s resampled to {m.features.rate_hz:g} Hz, one every "
        f"{m.features.stride_s:g} s; {len(m.features.joints)} joints; {m.features.n_features} "
        "features per frame (positions, velocities, visibility, torso angle, valid flag).",
        f"- Windows with under {m.features.min_valid_fraction:.0%} valid pose frames are not "
        "scored.",
        "",
        "## Alert policy (default preset)",
        "",
        f"`{m.default_preset}`: EMA alpha {p.ema_alpha:g}, enter {p.enter_threshold:g}, exit "
        f"{p.exit_threshold:g}, {p.k} of {p.n}, cooldown {p.cooldown_s:g} s, confirmation "
        f"{p.confirm_s:g} s (dropped if the person walks out of the picture first). "
        f"Fitted on validation data only. Temperature {m.temperature:.3f}.",
        "",
        "## Training data",
        "",
        *[f"- {k}: {v}" for k, v in data_summary.items()],
        "",
        "## Results",
        "",
        "Default preset, 95% Wilson intervals in brackets. *Training run*: the pipeline's own",
        "evaluation. *Runtime*: the same clips streamed frame by frame through this bundle",
        "(ONNX), exactly as the product scores them.",
        "",
        "| Set | Falls caught (run) | Falls caught (runtime) | ADL clips with alert (runtime) "
        "| Clips correct (runtime) | Window AP | Median delay (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in m.runtime_metrics.items():
        t = m.metrics.get(name, {})
        delay = r.get("median_delay_s")
        ap = t.get("window_ap")
        caught = (
            f"{r.get('n_detected')}/{r.get('n_falls')}{_ci(r.get('n_detected'), r.get('n_falls'))}"
        )
        right = f"{r.get('correct_clips')}/{r.get('n_clips')}"
        right += _ci(r.get("correct_clips"), r.get("n_clips"))
        lines.append(
            f"| {name} | {t.get('n_detected')}/{t.get('n_falls')} | {caught} | "
            f"{r.get('adl_clips_with_alert')}/{r.get('n_adl_clips')} | {right} | "
            f"{'-' if ap is None else f'{float(ap):.3f}'} | "
            f"{'-' if delay is None else f'{float(delay):.2f}'} |"
        )
    lines += ["", "## Acceptance gates (PLAN.md §8)", ""]
    for g in m.gates:
        lines.append(f"- {'PASS' if g.passed else 'FAIL'}: {g.name} ({g.detail})")
    if m.accepted_failed_gates:
        lines += ["", f"Promoted with failed gates. Reason: {m.accepted_failed_gates}"]
    wrong = [r for r in rows if r["set"] == "replay test" and not r["correct"]]
    if any(r["set"] == "replay test" for r in rows):
        lines += ["", "### Replay clips handled wrongly (runtime)", ""]
        if not wrong:
            lines.append("None.")
        for r in wrong:
            what = "missed fall" if r["has_fall"] else f"false alert at {r['alerts_s']} s"
            lines.append(f"- `{r['clip_id']}`: {what}")
    lines += [
        "",
        "## Limitations",
        "",
        "- **Camera viewpoint.** Training data comes from wall- or corner-mounted cameras. From a",
        "  steep overhead camera, falls away from the camera look unlike the training falls and",
        "  can be missed (docs/data-notes.md finding 8).",
        "- **Little everyday-activity footage.** Each test split holds only minutes of ADL video,",
        "  so false-alert rates per hour are rough.",
        (
            "- **Seed noise.** Single models trained with different seeds differ by a few"
            " points; the ensemble averages that out but does not remove it. The members'"
            f" spread (output `{m.members_name}`) is reported as uncertainty."
            if ensemble
            else "- **One training seed.** Differences of a few points between models are within"
            " noise."
        ),
        "- **Pose detection.** MediaPipe often loses people lying on the floor; the policy does",
        "  not cancel an alert when that happens, but a fall that is never seen is not detected.",
        "- **Delay.** The 1.5 s confirmation adds to the alert delay by design.",
        "",
        "## Provenance",
        "",
        f"- Run `{m.provenance.run}` (experiment `{m.provenance.experiment}`), git "
        f"`{m.provenance.git}`, data index `{m.provenance.index_fingerprint}`, torch "
        f"`{m.provenance.torch}`.",
        f"- Bundle created {m.created_utc}; ONNX opset {m.opset}; model sha256 "
        f"`{m.model_sha256[:16]}…`.",
        "",
    ]
    return "\n".join(lines)


def summarize_training_data(index: ClipIndex, cfg: ExperimentConfig) -> dict[str, str]:
    out: dict[str, str] = {}
    for split, datasets in (("train", cfg.data.train), ("validation", cfg.data.val)):
        parts: list[str] = []
        for ds in datasets:
            clips = [
                c
                for c in index
                if c.dataset == ds and c.split == ("val" if split == "validation" else split)
            ]
            falls = sum(len(c.falls) for c in clips)
            parts.append(f"{ds} {len(clips)} clips ({falls} falls)")
        out[split] = ", ".join(parts)
    return out


# --------------------------------------------------------------------------- build and promote


def build_bundle(
    run_dir: Path,
    out_dir: Path,
    *,
    index_file: Path,
    poses_dir: Path,
    pose_model: PoseModelRef,
    exporter: Exporter,
    name: str = "safe-guard",
    version: str = "dev",
    log: Log = print,
) -> ModelBundle:
    """Write a complete bundle for a training run into ``out_dir`` (replaced if present)."""
    run = read_run(run_dir)
    cfg = run.config
    spec = cfg.features
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    log(f"exporting {run.run_id} to ONNX")
    exported = exporter(run_dir, spec, out_dir / MODEL_FILE)

    index = ClipIndex.read_jsonl(index_file)
    val = WindowSet(
        [c for c in index if c.dataset in cfg.data.val and c.split == "val"],
        poses_dir,
        spec,
        cfg.labels,
    )
    x, is_pos = parity_inputs(val)
    torch_logits = exported.torch_logits(x)
    gold = golden_subset(is_pos)
    write_golden(out_dir, x[gold], torch_logits[gold])

    preset = "balanced" if "balanced" in run.presets else next(iter(run.presets))
    manifest = BundleManifest(
        name=name,
        version=version,
        created_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        model_file=MODEL_FILE,
        model_sha256=sha256_file(out_dir / MODEL_FILE),
        input_name=exported.input_name,
        output_name=exported.output_name,
        members_name=exported.members_name,
        opset=exported.opset,
        features=spec,
        pose_model=pose_model,
        temperature=run.temperature,
        default_preset=preset,
        presets=run.presets,
        metrics=run.set_metrics(preset),
        provenance=Provenance(
            run=run.run_id,
            experiment=cfg.name,
            config_file=run.meta.get("config_file"),
            git=run.meta.get("git"),
            index_fingerprint=run.meta.get("index_fingerprint"),
            poses=run.meta.get("pose_model"),
            torch=run.meta.get("torch"),
            trained_utc=run.meta.get("created_utc"),
        ),
    )
    manifest.write(out_dir)
    bundle = ModelBundle.load(out_dir)

    logits = bundle.logits_fn()
    onnx_logits = logits(x)
    diff = float(
        np.max(np.abs(bundle.probabilities(onnx_logits) - bundle.probabilities(torch_logits)))
    )
    log(
        f"parity on {len(x)} validation windows: max |dp| = {diff:.2e} (limit {PARITY_TOLERANCE:g})"
    )
    if not diff <= PARITY_TOLERANCE:
        raise BundleError(f"ONNX does not reproduce PyTorch: max |dp| = {diff:.3g}")
    bundle.check_golden(logits)

    log("scoring the test sets through the runtime path")
    clips_by_set = {
        f"{ds} test": [c for c in index if c.dataset == ds and c.split == "test"]
        for ds in cfg.data.test
    }
    clips_by_set = {k: v for k, v in clips_by_set.items() if v}
    match = MatchConfig(pre_s=cfg.policy.match_pre_s, post_s=cfg.policy.match_post_s)
    runtime_metrics, rows = runtime_evaluate(
        clips_by_set, poses_dir, bundle.predictor(), spec, bundle.policy(), match
    )
    for set_name, r in runtime_metrics.items():
        t = manifest.metrics.get(set_name, {})
        same = r.get("correct_clips") == t.get("correct_clips") and r.get("n_detected") == t.get(
            "n_detected"
        )
        log(
            f"  {set_name}: runtime {_describe(r)}"
            + ("" if same else f"  (training run: {_describe(t)})")
        )
    manifest = manifest.model_copy(
        update={"runtime_metrics": runtime_metrics, "gates": check_gates(runtime_metrics)}
    )
    manifest.write(out_dir)
    (out_dir / RUNTIME_EVAL).write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
    data_summary = summarize_training_data(index, cfg)
    (out_dir / "data_summary.json").write_text(
        json.dumps(data_summary, indent=1), encoding="utf-8", newline="\n"
    )
    (out_dir / MODEL_CARD).write_text(
        render_model_card(manifest, rows, data_summary), encoding="utf-8", newline="\n"
    )
    for g in manifest.gates:
        log(f"gate {'PASS' if g.passed else 'FAIL'}: {g.name} ({g.detail})")
    return ModelBundle.load(out_dir)


def promote(
    bundle_dir: Path,
    models_dir: Path,
    *,
    version: str,
    accept_failed_gates: str | None = None,
    replace: bool = False,
) -> Path:
    """Copy a built bundle to ``models/<name>-<version>/``. Refuses if a gate failed,
    unless ``accept_failed_gates`` gives a reason (recorded in the bundle and model card)."""
    bundle = ModelBundle.load(bundle_dir)
    bundle.check_golden()
    size = sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file())
    if size > MAX_BUNDLE_BYTES:
        raise BundleError(
            f"bundle is {size / 1e6:.1f} MB; bundles are committed to git and must stay "
            f"under {MAX_BUNDLE_BYTES / 1e6:.0f} MB (ADR 0007)"
        )
    m = bundle.manifest
    failed = [g for g in m.gates if not g.passed]
    if failed and not accept_failed_gates:
        names = "; ".join(f"{g.name} ({g.detail})" for g in failed)
        raise BundleError(f"gates failed: {names}. Pass a reason to promote anyway.")
    dest = models_dir / f"{m.name}-{version}"
    if dest.exists():
        if not replace:
            raise BundleError(f"{dest} already exists")
        shutil.rmtree(dest)
    shutil.copytree(bundle_dir, dest)
    manifest = m.model_copy(
        update={
            "version": version,
            "accepted_failed_gates": accept_failed_gates if failed else None,
        }
    )
    manifest.write(dest)
    rows: list[dict[str, Any]] = json.loads((dest / RUNTIME_EVAL).read_text(encoding="utf-8"))
    summary: dict[str, str] = json.loads((dest / "data_summary.json").read_text(encoding="utf-8"))
    (dest / MODEL_CARD).write_text(
        render_model_card(manifest, rows, summary), encoding="utf-8", newline="\n"
    )
    ModelBundle.load(dest).check_golden()
    return dest
