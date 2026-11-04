"""One experiment end to end: train, calibrate, fit alert presets, evaluate (``sg-ml train``)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml

from safe_guard_ml.calibration import (
    average_precision,
    expected_calibration_error,
    fit_temperature,
    sigmoid,
)
from safe_guard_ml.diagnostics import alert_rows, render_false_alerts, save_scores
from safe_guard_ml.evaluation import SetResult, evaluate_set, render_report
from safe_guard_ml.experiment import (
    ExperimentConfig,
    git_revision,
    new_run_dir,
    write_run_meta,
)
from safe_guard_ml.index import Clip, ClipIndex
from safe_guard_ml.metrics import MatchConfig
from safe_guard_ml.policy_fit import PRESETS, ClipScores, ClipTrack, fit_policy
from safe_guard_ml.windows import WindowSet

Log = Callable[[str], None]


def _select(index: ClipIndex, datasets: Sequence[str], split: str) -> list[Clip]:
    return [c for c in index if c.dataset in datasets and c.split == split]


def clip_scores(
    windows: WindowSet,
    probs: npt.NDArray[np.float64],
    spread: npt.NDArray[np.float64] | None = None,
) -> ClipScores:
    """Per-clip scores; windows the product would not score are set to 0, as in the API."""
    probs = np.where(windows.scorable, probs, 0.0)
    if spread is not None:
        spread = np.where(windows.scorable, spread, 0.0)
    out: dict[str, ClipTrack] = {}
    for clip_id, idx in windows.clip_indices().items():
        times = np.array([windows.samples[i].end_ms / 1000.0 for i in idx], dtype=np.float64)
        sp = None if spread is None else spread[idx]
        out[clip_id] = ClipTrack(times, probs[idx], windows.left_view[idx], sp)
    return out


def member_spread(
    member_logits: npt.NDArray[np.float64], temperature: float
) -> npt.NDArray[np.float64]:
    """Std of the members' calibrated probabilities (as the product computes it)."""
    return np.asarray(sigmoid(member_logits / temperature).std(axis=1), dtype=np.float64)


def _clean(x: float) -> float | None:
    return None if isinstance(x, float) and math.isnan(x) else x


def run_experiment(
    cfg: ExperimentConfig,
    *,
    index_file: Path,
    poses_dir: Path,
    runs_dir: Path,
    repo_dir: Path = Path(),
    extra_meta: dict[str, Any] | None = None,
    log: Log = print,
    train_fn: Callable[..., Any] | None = None,
    predict_fn: Callable[..., npt.NDArray[np.float64]] | None = None,
    members_fn: Callable[..., npt.NDArray[np.float64]] | None = None,
) -> Path:
    """Run one experiment. ``train_fn`` / ``predict_fn`` default to the PyTorch trainer;
    tests pass lightweight stand-ins."""
    if train_fn is None or predict_fn is None:
        from safe_guard_ml.trainer import predict_logits, train

        train_fn, predict_fn = train, predict_logits
    try:
        import torch

        torch_version = torch.__version__
    except ImportError:  # pragma: no cover - only in environments without torch
        torch_version = "not installed"

    index = ClipIndex.read_jsonl(index_file)
    spec, rule = cfg.features, cfg.labels
    train_clips = _select(index, cfg.data.train, "train")
    train_set = WindowSet(train_clips, poses_dir, spec, rule)
    if "crop" in cfg.data.train_views:
        crop_dir = poses_dir.with_name(poses_dir.name + "-crop")
        if not crop_dir.is_dir():
            raise FileNotFoundError(
                f"no crop poses in {crop_dir}; run `sg-ml extract-poses --crop`"
            )
        crop_set = WindowSet(train_clips, crop_dir, spec, rule)
        log(f"crop view: {len(crop_set)} extra training windows from {crop_dir}")
        train_set.extend(crop_set)
    for dataset, limit in cfg.data.limits.items():
        n_keep = round(limit.fraction * train_set.count(limit.relative_to))
        before = train_set.count(dataset)
        train_set.limit_dataset(
            dataset, n_keep, balanced=limit.balanced, rng=np.random.default_rng(cfg.seed)
        )
        log(f"{dataset}: kept {train_set.count(dataset)} of {before} training windows")
    val_set = WindowSet(_select(index, cfg.data.val, "val"), poses_dir, spec, rule)
    tests = {
        ds: WindowSet(_select(index, [ds], "test"), poses_dir, spec, rule) for ds in cfg.data.test
    }
    tests = {k: v for k, v in tests.items() if len(v)}

    run_dir = new_run_dir(runs_dir, cfg.name)
    log(f"run folder: {run_dir}")
    write_run_meta(
        run_dir,
        cfg,
        {
            "git": git_revision(repo_dir),
            "index_fingerprint": index.fingerprint(),
            "poses_dir": poses_dir.as_posix(),
            "torch": torch_version,
            **(extra_meta or {}),
        },
    )

    result = train_fn(cfg, train_set, val_set, run_dir, log)
    model, device = result.model, result.device

    # Calibration on validation windows.
    val_logits = predict_fn(model, val_set.all_features(), device)
    temperature = fit_temperature(val_logits, val_set.labels, val_set.weights)
    val_probs = sigmoid(val_logits / temperature)
    calibration = {
        "temperature": temperature,
        "val_ece_before": expected_calibration_error(
            sigmoid(val_logits), val_set.labels, val_set.weights
        ),
        "val_ece_after": expected_calibration_error(val_probs, val_set.labels, val_set.weights),
    }
    log(f"temperature {temperature:.3f}")

    # Alert presets on validation clips.
    def spread_of(ws: WindowSet) -> npt.NDArray[np.float64] | None:
        if members_fn is None:
            return None
        return member_spread(members_fn(model, ws.all_features(), device), temperature)

    val_scores = clip_scores(val_set, val_probs, spread_of(val_set))
    presets, candidates = fit_policy(val_set.clips, val_scores, cfg.policy)
    match = MatchConfig(pre_s=cfg.policy.match_pre_s, post_s=cfg.policy.match_post_s)

    # Evaluation.
    sets: dict[str, tuple[WindowSet, ClipScores, float]] = {
        "val": (val_set, val_scores, average_precision(val_probs, val_set.labels, val_set.weights))
    }
    for name, ws in tests.items():
        probs = sigmoid(predict_fn(model, ws.all_features(), device) / temperature)
        sets[f"{name} test"] = (
            ws,
            clip_scores(ws, probs, spread_of(ws)),
            average_precision(probs, ws.labels, ws.weights),
        )
    results: dict[str, list[SetResult]] = {}
    for preset in PRESETS:
        results[preset] = [
            evaluate_set(name, ws.clips, scores, presets[preset].config, match, ap)
            for name, (ws, scores, ap) in sets.items()
        ]

    # Outputs.
    (run_dir / "calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8", newline="\n"
    )
    (run_dir / "policy.yaml").write_text(
        yaml.safe_dump(
            {k: v.config.model_dump(mode="json") for k, v in presets.items()}, sort_keys=False
        ),
        encoding="utf-8",
        newline="\n",
    )
    metrics: dict[str, Any] = {
        "best_epoch": result.best_epoch,
        "best_val_ap": result.best_val_ap,
        "parameters": result.parameters,
        "calibration": calibration,
        "results": {
            preset: {
                r.name: {
                    "window_ap": _clean(r.window_ap),
                    **{k: _clean(v) for k, v in r.events.as_dict().items()},
                }
                for r in rs
            }
            for preset, rs in results.items()
        },
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8", newline="\n"
    )
    with (run_dir / "policy_candidates.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for c in candidates:
            row = {**c.config.model_dump(mode="json"), **c.metrics.as_dict()}
            fh.write(json.dumps({k: _clean(v) for k, v in row.items()}) + "\n")
    balanced = presets["balanced"].config
    alerts: list[dict[str, Any]] = []
    for name, (ws, scores, _ap) in sets.items():
        save_scores(run_dir / "scores" / f"{name.replace(' ', '_')}.npz", scores)
        alerts += alert_rows(name, ws, scores, balanced)
    with (run_dir / "alerts.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in alerts:
            fh.write(json.dumps(row) + "\n")
    summary = {"train": train_set.summary(), "val": val_set.summary()}
    summary.update({f"{k} test": v.summary() for k, v in tests.items()})
    report = render_report(
        f"Run {run_dir.name}",
        {
            "experiment": cfg.name,
            "best epoch": result.best_epoch,
            "best val AP": round(result.best_val_ap, 4),
            "parameters": result.parameters,
            "device": str(device),
        },
        summary,
        calibration,
        {k: v.config for k, v in presets.items()},
        results,
    )
    report += render_false_alerts(alerts)
    (run_dir / "report.md").write_text(report, encoding="utf-8", newline="\n")
    log(report)
    return run_dir
