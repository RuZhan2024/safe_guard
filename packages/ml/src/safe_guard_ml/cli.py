"""``sg-ml`` command-line entry point.

Run from the repository root; paths default to ``data/`` and ``configs/``.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer

import safe_guard_core
import safe_guard_ml
from safe_guard_core.bundle import PoseModelRef

app = typer.Typer(help="Safe Guard ML pipeline.", no_args_is_help=True, add_completion=False)

#: Datasets with per-frame person boxes (crop view, M2 follow-up).
CROP_DATASETS = ("caucafall", "le2i")

DataDir = Annotated[Path, typer.Option("--data-dir", help="Data directory (git-ignored).")]
ConfigsDir = Annotated[Path, typer.Option("--configs-dir", help="Configs directory.")]
DatasetOpt = Annotated[
    list[str] | None, typer.Option("--dataset", "-d", help="Limit to these datasets.")
]


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    """Safe Guard ML pipeline."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command()
def version() -> None:
    """Print package versions."""
    typer.echo(f"safe-guard-ml {safe_guard_ml.__version__}")
    typer.echo(f"safe-guard-core {safe_guard_core.__version__}")


# --------------------------------------------------------------------------- data
@app.command()
def ingest(
    dataset: DatasetOpt = None,
    regenerate_splits: Annotated[
        bool, typer.Option(help="Recreate configs/splits/*.yaml instead of reusing them.")
    ] = False,
    data_dir: DataDir = Path("data"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Scan the datasets in configs/datasets and write data/index/clips.jsonl."""
    from safe_guard_ml.ingest import Paths, build_index

    paths = Paths(data_dir=data_dir, configs_dir=configs_dir)
    index = build_index(paths, datasets=dataset, regenerate_splits=regenerate_splits)
    by_ds = Counter(c.dataset for c in index)
    for name, n in sorted(by_ds.items()):
        falls = sum(c.has_fall for c in index.filter(dataset=name))
        typer.echo(f"{name:10} {n:4} clips  {falls:4} with a fall")
    typer.echo(f"wrote {paths.index_file} ({len(index)} clips, fingerprint {index.fingerprint()})")


@app.command("make-splits")
def make_splits(
    dataset: DatasetOpt = None,
    force: Annotated[bool, typer.Option(help="Overwrite existing split files.")] = False,
    data_dir: DataDir = Path("data"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Create configs/splits/<dataset>.yaml (use --force to replace existing ones)."""
    if not force:
        existing = sorted((configs_dir / "splits").glob("*.yaml"))
        if existing:
            typer.echo(
                "split files exist; pass --force to regenerate: " + ", ".join(map(str, existing))
            )
            raise typer.Exit(1)
    ingest(dataset=dataset, regenerate_splits=True, data_dir=data_dir, configs_dir=configs_dir)


@app.command("report-data")
def report_data(
    out: Annotated[Path, typer.Option(help="Markdown file to write.")] = Path(
        "docs/data-report.md"
    ),
    data_dir: DataDir = Path("data"),
) -> None:
    """Summarise the clip index (counts, durations, fall intervals, splits)."""
    from safe_guard_ml.index import ClipIndex
    from safe_guard_ml.report import data_report

    index = ClipIndex.read_jsonl(data_dir / "index" / "clips.jsonl")
    text = data_report(index)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    typer.echo(text)
    typer.echo(f"wrote {out}")


# --------------------------------------------------------------------------- poses
@app.command("fetch-pose-model")
def fetch_pose_model_cmd(
    data_dir: DataDir = Path("data"), configs_dir: ConfigsDir = Path("configs")
) -> None:
    """Download the MediaPipe pose model and verify (or record) its sha256."""
    from safe_guard_ml.pose import fetch_pose_model

    path, sha = fetch_pose_model(configs_dir / "pose.yaml", data_dir)
    typer.echo(f"{path}  sha256={sha}")


def _poses_dir(data_dir: Path, configs_dir: Path) -> Path:
    from safe_guard_ml.pose import PoseConfig

    return data_dir / "poses" / PoseConfig.load(configs_dir / "pose.yaml").model_id


@app.command("extract-poses")
def extract_poses(
    dataset: DatasetOpt = None,
    workers: Annotated[
        int | None, typer.Option(help="Parallel processes (default: CPUs - 1, at most 4).")
    ] = None,
    force: Annotated[bool, typer.Option(help="Re-extract even if up to date.")] = False,
    limit: Annotated[
        int | None, typer.Option(help="Only the first N clips (for a trial run).")
    ] = None,
    crop: Annotated[
        bool,
        typer.Option(
            help="Crop each frame to the dataset's person box first (training view only; "
            "datasets with boxes: caucafall, le2i). Writes to data/poses/<model>-crop."
        ),
    ] = False,
    data_dir: DataDir = Path("data"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Run MediaPipe Pose Landmarker on every indexed clip (resumable)."""
    from safe_guard_ml.extract import ExtractResult, extract_many
    from safe_guard_ml.index import ClipIndex
    from safe_guard_ml.pose import PoseConfig, fetch_pose_model

    model_path, sha = fetch_pose_model(configs_dir / "pose.yaml", data_dir)
    cfg = PoseConfig.load(configs_dir / "pose.yaml")
    index = ClipIndex.read_jsonl(data_dir / "index" / "clips.jsonl")
    clips = [c for c in index if not dataset or c.dataset in dataset]
    if crop:
        clips = [c for c in clips if c.dataset in CROP_DATASETS]
    clips = clips[:limit]
    poses_dir = data_dir / "poses" / (cfg.model_id + ("-crop" if crop else ""))
    done = 0

    def progress(r: ExtractResult) -> None:
        nonlocal done
        done += 1
        if r.status == "failed":
            detail = r.error
        elif r.status == "extracted":
            detail = f"{r.frames} frames, detected {r.detection_rate:.0%}"
        else:
            detail = ""
        typer.echo(f"[{done}/{len(clips)}] {r.status:9} {r.clip_id}  {detail}")

    results = extract_many(
        clips,
        data_dir=data_dir,
        poses_dir=poses_dir,
        model_path=model_path,
        model_sha=sha,
        options=cfg.landmarker,
        workers=workers,
        force=force,
        crop=crop,
        on_result=progress,
    )
    counts = Counter(r.status for r in results)
    typer.echo(f"done: {dict(counts)}  -> {poses_dir}")
    if counts.get("failed"):
        typer.echo(f"failures logged in {poses_dir / 'failures.jsonl'}")
        raise typer.Exit(1)


@app.command("pose-qa")
def pose_qa(
    dataset: DatasetOpt = None,
    data_dir: DataDir = Path("data"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Detection rate, visibility and gaps per clip; lists clips that need a look."""
    from safe_guard_core.poses import PoseSequence
    from safe_guard_ml.boxes import person_boxes
    from safe_guard_ml.index import ClipIndex
    from safe_guard_ml.qa import assess

    poses_dir = _poses_dir(data_dir, configs_dir)
    index = ClipIndex.read_jsonl(data_dir / "index" / "clips.jsonl")
    rows = []
    missing = []
    for clip in index:
        if dataset and clip.dataset not in dataset:
            continue
        path = poses_dir / f"{clip.clip_id}.npz"
        if not path.exists():
            missing.append(clip.clip_id)
            continue
        boxes = person_boxes(clip, data_dir)
        rows.append(assess(clip.clip_id, PoseSequence.load(path), boxes=boxes))
    out = poses_dir / "qa.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r.as_dict()) + "\n")
    flagged = [r for r in rows if r.flagged]
    for ds in sorted({r.clip_id.split("/")[0] for r in rows}):
        sub = [r for r in rows if r.clip_id.startswith(ds + "/")]
        mean_det = sum(r.detection_rate for r in sub) / len(sub)
        boxed = [r for r in sub if r.box_frames]
        box_text = ""
        if boxed:
            n = sum(r.box_frames for r in boxed)
            on = sum((r.on_person_rate or 0.0) * r.box_frames for r in boxed) / n
            ghost = sum((r.ghost_rate or 0.0) * r.box_frames for r in boxed) / n
            box_text = f"  on person {on:.1%}  ghost {ghost:.1%}"
        typer.echo(
            f"{ds:10} {len(sub):4} clips  mean detection {mean_det:.1%}{box_text}  "
            f"flagged {sum(r.flagged for r in sub)}"
        )
    for r in flagged:
        typer.echo(f"  FLAG {r.clip_id}: {'; '.join(r.reasons)}")
    if missing:
        typer.echo(f"{len(missing)} clip(s) have no poses yet; run `sg-ml extract-poses`")
    typer.echo(f"wrote {out}")


@app.command("render-skeleton")
def render_skeleton_cmd(
    clip_id: str,
    out: Annotated[
        Path | None, typer.Option(help="Output mp4 (default: data/qa/<clip>.mp4).")
    ] = None,
    data_dir: DataDir = Path("data"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Draw the extracted skeleton over a clip's video, for spot checks."""
    from safe_guard_core.poses import PoseSequence
    from safe_guard_ml.index import ClipIndex
    from safe_guard_ml.qa import render_skeleton

    clip = ClipIndex.read_jsonl(data_dir / "index" / "clips.jsonl")[clip_id]
    seq = PoseSequence.load(_poses_dir(data_dir, configs_dir) / f"{clip_id}.npz")
    target = out or data_dir / "qa" / f"{clip_id.replace('/', '__')}.mp4"
    render_skeleton(data_dir / clip.video, seq, target)
    typer.echo(f"wrote {target}")


@app.command("compare-poses")
def compare_poses(
    variant: Annotated[
        list[str] | None, typer.Option("--variant", help="Variant names (default: all).")
    ] = None,
    workers: Annotated[int | None, typer.Option(help="Parallel processes.")] = None,
    data_dir: DataDir = Path("data"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Compare pose models and thresholds on poorly detected fall clips (M1-10)."""
    from safe_guard_ml.compare import (
        DEFAULT_VARIANTS,
        download_model,
        report,
        select_clips,
        time_per_frame,
    )
    from safe_guard_ml.extract import extract_many
    from safe_guard_ml.index import ClipIndex

    variants = [v for v in DEFAULT_VARIANTS if not variant or v.name in variant]
    index = ClipIndex.read_jsonl(data_dir / "index" / "clips.jsonl")
    baseline = _poses_dir(data_dir, configs_dir)
    weak, control_clips = select_clips(list(index), baseline)
    clips = weak + control_clips
    controls = {c.clip_id for c in control_clips}
    typer.echo(f"{len(weak)} weak fall clips + {len(controls)} controls")
    root = data_dir / "pose_compare"
    speed: dict[str, float] = {}
    for v in variants:
        model_path, sha = download_model(v.model, data_dir / "models" / "pose")
        typer.echo(f"--- {v.name}: {model_path.name} (sha256 {sha[:12]})")
        results = extract_many(
            clips,
            data_dir=data_dir,
            poses_dir=root / v.name,
            model_path=model_path,
            model_sha=f"{sha}:{v.threshold}",
            options=v.options,
            workers=workers,
        )
        failed = [r for r in results if r.status == "failed"]
        for r in failed:
            typer.echo(f"  failed {r.clip_id}: {r.error}")
        speed[v.name] = time_per_frame(model_path, v.options, data_dir / clips[0].video)
        typer.echo(f"  {speed[v.name] * 1000:.1f} ms/frame (single process)")
    text = report(clips, variants, root, speed, controls)
    out = data_dir / "logs" / "pose-compare.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    typer.echo(text)
    typer.echo(f"wrote {out}")


@app.command()
def train(
    config: Annotated[
        Path, typer.Argument(help="Experiment config, e.g. configs/experiments/mixed_tcn.yaml")
    ],
    epochs: Annotated[int | None, typer.Option(help="Override the number of epochs.")] = None,
    seed: Annotated[
        int | None, typer.Option(help="Override the seed; the run is named <experiment>_s<seed>.")
    ] = None,
    runs_dir: Annotated[Path, typer.Option(help="Where run folders are created.")] = Path("runs"),
    data_dir: DataDir = Path("data"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Train, calibrate, fit alert presets and evaluate one experiment; writes runs/<id>/."""
    from safe_guard_ml.experiment import ExperimentConfig
    from safe_guard_ml.pipeline import run_experiment
    from safe_guard_ml.pose import PoseConfig

    cfg = ExperimentConfig.load(config)
    if epochs is not None:
        cfg = cfg.model_copy(update={"train": cfg.train.model_copy(update={"epochs": epochs})})
    if seed is not None:
        cfg = cfg.model_copy(update={"seed": seed, "name": f"{cfg.name}_s{seed}"})
    pose_id = PoseConfig.load(configs_dir / "pose.yaml").model_id
    run_dir = run_experiment(
        cfg,
        index_file=data_dir / "index" / "clips.jsonl",
        poses_dir=data_dir / "poses" / pose_id,
        runs_dir=runs_dir,
        extra_meta={"pose_model": pose_id, "config_file": config.as_posix()},
        log=typer.echo,
    )
    typer.echo(f"done: {run_dir}")


@app.command()
def smoke(
    work_dir: Annotated[Path, typer.Option(help="Scratch folder.")] = Path("data/smoke"),
) -> None:
    """Run the whole training pipeline on the synthetic dataset in about a minute (CI)."""
    import shutil

    from safe_guard_ml.cli_config import smoke_config
    from safe_guard_ml.fixtures import make_fixture_dataset
    from safe_guard_ml.pipeline import run_experiment

    shutil.rmtree(work_dir, ignore_errors=True)
    make_fixture_dataset(work_dir / "poses", work_dir / "index" / "clips.jsonl", n_per_class=6)
    run_dir = run_experiment(
        smoke_config(),
        index_file=work_dir / "index" / "clips.jsonl",
        poses_dir=work_dir / "poses",
        runs_dir=work_dir / "runs",
        log=typer.echo,
    )
    typer.echo(f"smoke run ok: {run_dir}")


@app.command("make-fixture")
def make_fixture(
    out_dir: Annotated[Path, typer.Argument(help="Folder for the synthetic poses and index.")],
    per_class: Annotated[int, typer.Option(help="Clips per activity.")] = 6,
    seed: int = 0,
) -> None:
    """Write a small synthetic dataset (walk / sit / fall) for tests and smoke runs."""
    from safe_guard_ml.fixtures import make_fixture_dataset

    idx = make_fixture_dataset(
        out_dir / "poses", out_dir / "index" / "clips.jsonl", n_per_class=per_class, seed=seed
    )
    typer.echo(f"wrote {len(idx)} synthetic clips to {out_dir}")


@app.command("ensemble")
def ensemble_cmd(
    runs: Annotated[list[Path], typer.Argument(help="Member run folders (same experiment).")],
    name: Annotated[str, typer.Option(help="Name of the ensemble run.")],
    runs_dir: Annotated[Path, typer.Option(help="Where the run folder is created.")] = Path("runs"),
    data_dir: DataDir = Path("data"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Average the members' logits and evaluate the ensemble like any run (no training)."""
    from safe_guard_ml.ensemble import ensemble_train_fn, member_configs, predict_member_logits
    from safe_guard_ml.pipeline import run_experiment
    from safe_guard_ml.pose import PoseConfig
    from safe_guard_ml.trainer import predict_logits

    base = member_configs(runs)
    # The members' disagreement can gate alerts; whether it helps is decided on validation.
    policy = base.policy.model_copy(update={"max_spread": [None, 0.05, 0.1, 0.2]})
    cfg = base.model_copy(
        update={
            "name": name,
            "description": f"Ensemble of {', '.join(r.name for r in runs)}",
            "policy": policy,
        }
    )
    pose_id = PoseConfig.load(configs_dir / "pose.yaml").model_id
    run_dir = run_experiment(
        cfg,
        index_file=data_dir / "index" / "clips.jsonl",
        poses_dir=data_dir / "poses" / pose_id,
        runs_dir=runs_dir,
        extra_meta={"pose_model": pose_id, "members": [r.name for r in runs]},
        log=typer.echo,
        train_fn=ensemble_train_fn(runs),
        predict_fn=predict_logits,
        members_fn=predict_member_logits,
    )
    typer.echo(f"done: {run_dir}")


@app.command("compare-runs")
def compare_runs(
    experiments: Annotated[list[str], typer.Argument(help="Experiment names, e.g. mixed_tcn.")],
    runs_dir: Annotated[Path, typer.Option(help="Run folders.")] = Path("runs"),
    out: Annotated[Path, typer.Option(help="Markdown report.")] = Path("data/logs/compare.md"),
) -> None:
    """Compare experiments over seeds (runs named <experiment>_s<seed>): mean and spread."""
    from safe_guard_ml.compare_runs import collect, render

    groups = collect(runs_dir, experiments)
    text = render(groups)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    typer.echo(text)
    typer.echo(f"written to {out}")


# --------------------------------------------------------------------------- bundles (M3)


def _pose_ref(configs_dir: Path) -> PoseModelRef:
    from safe_guard_ml.pose import PoseConfig

    m = PoseConfig.load(configs_dir / "pose.yaml").model
    if not m.sha256:
        raise typer.BadParameter("configs/pose.yaml has no sha256; run `sg-ml fetch-pose-model`")
    return PoseModelRef(name=m.name, version=m.version, sha256=m.sha256, url=m.url)


def _build(
    run: Path, out: Path, index_file: Path, poses_dir: Path, configs_dir: Path, name: str
) -> None:
    from safe_guard_ml.export import export_run
    from safe_guard_ml.release import build_bundle

    bundle = build_bundle(
        run,
        out,
        index_file=index_file,
        poses_dir=poses_dir,
        pose_model=_pose_ref(configs_dir),
        exporter=export_run,
        name=name,
        log=typer.echo,
    )
    typer.echo(f"bundle written: {bundle.path}")


@app.command("export")
def export_cmd(
    run: Annotated[Path, typer.Argument(help="Training run folder, e.g. runs/<id>.")],
    out: Annotated[Path | None, typer.Option(help="Bundle folder [default: <run>/bundle].")] = None,
    name: Annotated[str, typer.Option(help="Bundle name.")] = "safe-guard",
    data_dir: DataDir = Path("data"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Export a run to a model bundle: ONNX + parity check + runtime evaluation + model card."""
    from safe_guard_ml.pose import PoseConfig

    pose_id = PoseConfig.load(configs_dir / "pose.yaml").model_id
    _build(
        run,
        out or run / "bundle",
        data_dir / "index" / "clips.jsonl",
        data_dir / "poses" / pose_id,
        configs_dir,
        name,
    )


@app.command("fps-check")
def fps_check_cmd(
    bundle: Annotated[Path, typer.Argument(help="Bundle folder, e.g. models/<name>.")],
    rate: Annotated[
        list[float] | None,
        typer.Option("--fps", help="Frame rates to test; 0 = every recorded frame."),
    ] = None,
    dataset: Annotated[
        list[str] | None, typer.Option("--dataset", help="Datasets (default: caucafall, le2i).")
    ] = None,
    out: Annotated[Path, typer.Option(help="Markdown report.")] = Path("data/logs/fps_check.md"),
    data_dir: DataDir = Path("data"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Clip-level results of a bundle when the pose engine runs at a lower frame rate
    (validation and test splits of the public datasets, through the runtime path)."""
    from safe_guard_core.bundle import ModelBundle
    from safe_guard_ml.fps_check import (
        DEFAULT_DATASETS,
        DEFAULT_RATES,
        clip_sets,
        fps_check,
        render,
    )
    from safe_guard_ml.index import ClipIndex
    from safe_guard_ml.pose import PoseConfig

    if "replay" in (dataset or []):
        raise typer.BadParameter("the replay clips are a test set; use the public datasets")
    b = ModelBundle.load(bundle)
    pose_id = PoseConfig.load(configs_dir / "pose.yaml").model_id
    index = ClipIndex.read_jsonl(data_dir / "index" / "clips.jsonl")
    sets = clip_sets(index, dataset or DEFAULT_DATASETS)
    results = fps_check(
        b, sets, data_dir / "poses" / pose_id, rate or DEFAULT_RATES, log=typer.echo
    )
    text = render(results, f"Frame-rate check: {b.manifest.name} {b.manifest.version}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    typer.echo(text)
    typer.echo(f"written: {out}")


@app.command("validate-bundle")
def validate_bundle(
    bundle: Annotated[Path, typer.Argument(help="Bundle folder.")],
) -> None:
    """Load a bundle, check its model hash and reproduce its golden outputs with ONNX Runtime."""
    from safe_guard_core.bundle import ModelBundle

    b = ModelBundle.load(bundle)
    diff = b.check_golden()
    m = b.manifest
    typer.echo(f"{m.name} {m.version}: ok (golden max |dp| = {diff:.2e})")
    for g in m.gates:
        typer.echo(f"  gate {'PASS' if g.passed else 'FAIL'}: {g.name} ({g.detail})")
    if m.accepted_failed_gates:
        typer.echo(f"  promoted with failed gates: {m.accepted_failed_gates}")


@app.command("promote")
def promote_cmd(
    bundle: Annotated[Path, typer.Argument(help="Built bundle, e.g. runs/<id>/bundle.")],
    version: Annotated[str, typer.Option(help="Product model version, e.g. 3.0.0.")],
    models_dir: Annotated[Path, typer.Option(help="Promoted bundles.")] = Path("models"),
    accept_failed_gates: Annotated[
        str | None, typer.Option(help="Promote although a gate failed; the reason is recorded.")
    ] = None,
    replace: Annotated[bool, typer.Option(help="Overwrite an existing version.")] = False,
) -> None:
    """Copy a bundle to models/<name>-<version>/ after checking the acceptance gates."""
    from safe_guard_core.bundle import BundleError
    from safe_guard_ml.release import promote

    try:
        dest = promote(
            bundle,
            models_dir,
            version=version,
            accept_failed_gates=accept_failed_gates,
            replace=replace,
        )
    except BundleError as exc:
        typer.echo(f"not promoted: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"promoted: {dest}")


@app.command("make-test-bundle")
def make_test_bundle(
    out: Annotated[Path, typer.Option(help="Where the fixture bundle goes.")] = Path(
        "apps/api/tests/fixtures/bundle"
    ),
    work_dir: Annotated[Path, typer.Option(help="Scratch folder.")] = Path("data/smoke-bundle"),
    configs_dir: ConfigsDir = Path("configs"),
) -> None:
    """Train a tiny model on synthetic data and export it as a test bundle for the API."""
    import shutil

    from safe_guard_ml.cli_config import smoke_config
    from safe_guard_ml.fixtures import make_fixture_dataset
    from safe_guard_ml.pipeline import run_experiment

    shutil.rmtree(work_dir, ignore_errors=True)
    index_file = work_dir / "index" / "clips.jsonl"
    make_fixture_dataset(work_dir / "poses", index_file, n_per_class=6)
    run_dir = run_experiment(
        smoke_config(),
        index_file=index_file,
        poses_dir=work_dir / "poses",
        runs_dir=work_dir / "runs",
        log=lambda _msg: None,
    )
    _build(run_dir, out, index_file, work_dir / "poses", configs_dir, "test-fixture")


if __name__ == "__main__":
    app()
