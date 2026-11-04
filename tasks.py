#!/usr/bin/env python3
"""Cross-platform task runner for Safe Guard v3 (Windows PowerShell, macOS, Linux).

Usage:
    python tasks.py setup        first-time install (uv, Python 3.12 env, web packages), then checks
    python tasks.py check        lint + typecheck + tests (what CI runs)
    python tasks.py <task> --dry-run   print the commands without running them
    python tasks.py --help       list all tasks

Only the standard library is used, so any Python 3.10+ can run this file,
including before the project environment exists.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# The uv cache and the project are often on different drives on Windows, where hardlinks fail.
os.environ.setdefault("UV_LINK_MODE", "copy")
WEB = ROOT / "apps" / "web"
DRY_RUN = False


class TaskError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- tool discovery
def _pythons() -> list[str]:
    """Interpreters to try: the current one and, inside a virtual environment, its base."""
    found = [sys.executable]
    base = getattr(sys, "_base_executable", None) or ""
    if sys.prefix != sys.base_prefix and base and Path(base).exists() and base not in found:
        found.append(base)
    return found


def _uv_locations() -> list[Path]:
    """Places where uv's own installer and `pip install --user uv` put the executable."""
    exe = "uv.exe" if os.name == "nt" else "uv"
    home = Path.home()
    spots = [home / ".local" / "bin" / exe, home / ".cargo" / "bin" / exe]
    appdata = os.environ.get("APPDATA")
    if appdata:  # Windows: %APPDATA%\Python\Python3XX\Scripts\uv.exe
        spots += sorted(Path(appdata).glob(f"Python/Python3*/Scripts/{exe}"), reverse=True)
    spots += sorted(home.glob(f"Library/Python/3.*/bin/{exe}"), reverse=True)  # macOS --user
    return spots


def _uv() -> list[str]:
    """Return the command prefix for uv (an executable, or `<python> -m uv`)."""
    exe = shutil.which("uv")
    if exe:
        return [exe]
    for spot in _uv_locations():
        if spot.exists():
            return [str(spot)]
    for py in _pythons():
        probe = subprocess.run(
            [py, "-m", "uv", "--version"], capture_output=True, text=True, check=False
        )
        if probe.returncode == 0:
            return [py, "-m", "uv"]
    raise TaskError("uv is not installed. Run `python tasks.py setup` to install it.")


def _npm() -> list[str]:
    """Return the npm executable (npm.cmd on Windows), checking PATH then a local .tools/node-*."""
    exe = shutil.which("npm")
    if exe:
        return [exe]
    for node_dir in sorted(ROOT.glob(".tools/node-*"), reverse=True):
        candidates = [node_dir / "npm.cmd", node_dir / "bin" / "npm"]
        for cand in candidates:
            if cand.exists():
                node_bin = cand.parent
                os.environ["PATH"] = f"{node_bin}{os.pathsep}{os.environ.get('PATH', '')}"
                return [str(cand)]
    raise TaskError("npm was not found. Install Node.js 22 from https://nodejs.org and retry.")


def run(cmd: Sequence[str], *, cwd: Path = ROOT, log: Path | None = None) -> None:
    """Echo and run one command; stop the task on failure.

    With ``log``, output is shown on screen and also written to that file.
    """
    shown = " ".join(cmd)
    rel = cwd.relative_to(ROOT).as_posix() if cwd != ROOT else "."
    print(f"\n>>> [{rel}] {shown}", flush=True)
    if DRY_RUN:
        return
    if log is None:
        returncode = subprocess.run(list(cmd), cwd=cwd, check=False).returncode
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        with (
            log.open("w", encoding="utf-8") as fh,
            subprocess.Popen(
                list(cmd),
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as proc,
        ):
            fh.write(f"$ {shown}\n")
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                fh.write(line)
                fh.flush()
            returncode = proc.wait()
    if returncode != 0:
        raise TaskError(f"command failed with exit code {returncode}: {shown}")


def uv(*args: str) -> None:
    run([*_uv(), *args])


def npm(*args: str) -> None:
    run([*_npm(), *args], cwd=WEB)


# ----------------------------------------------------------------------------- tasks
def _install_uv() -> None:
    """Install uv with pip into the user site of a Python that has pip (not a bare venv)."""
    for py in reversed(_pythons()):  # prefer the base interpreter
        has_pip = subprocess.run([py, "-m", "pip", "--version"], capture_output=True, check=False)
        if has_pip.returncode == 0:
            print("uv not found: installing it with pip (user install)...")
            run([py, "-m", "pip", "install", "--user", "--upgrade", "uv"])
            return
    raise TaskError(
        "uv is not installed and no Python with pip was found. Install uv from "
        "https://docs.astral.sh/uv/getting-started/installation/ and retry."
    )


def _repair_opencv() -> None:
    """Reinstall OpenCV if `cv2` is broken.

    Two OpenCV distributions share the `cv2` folder; uninstalling one deletes files the
    other needs. The project uses only `opencv-contrib-python` (via mediapipe).
    """
    if DRY_RUN:
        return
    probe = subprocess.run(
        [*_uv(), "run", "python", "-c", "import cv2; cv2.VideoCapture"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        print("OpenCV (cv2) is broken in .venv: reinstalling opencv-contrib-python...")
        uv("sync", "--all-packages", "--reinstall-package", "opencv-contrib-python")


def task_setup() -> None:
    """Install uv if missing, sync .venv (Python 3.12) and web packages, then run all checks."""
    try:
        _uv()
    except TaskError:
        _install_uv()
    uv("sync", "--all-packages")
    _repair_opencv()
    # `npm install` (not `npm ci`) so a changed package.json updates the lock file locally;
    # CI uses `npm ci` against the committed lock.
    npm("install")
    task_check()
    print("\nSetup complete.")


def task_lock() -> None:
    """Refresh uv.lock and apps/web/package-lock.json."""
    uv("lock")
    npm("install", "--package-lock-only")


def task_dev() -> None:
    """Run the web dev server on http://localhost:5173 (start the API with `api`)."""
    npm("run", "dev")


def task_lint() -> None:
    """Lint Python (ruff) and web (eslint, prettier)."""
    uv("run", "ruff", "check", ".")
    uv("run", "ruff", "format", "--check", ".")
    npm("run", "lint")
    npm("run", "format:check")


def task_fmt() -> None:
    """Auto-format Python and web code."""
    uv("run", "ruff", "check", "--fix", ".")
    uv("run", "ruff", "format", ".")
    npm("run", "format")


def task_typecheck() -> None:
    """Type-check Python (pyright) and web (tsc)."""
    uv("run", "pyright")
    npm("run", "typecheck")


def task_test_py() -> None:
    """Python unit tests."""
    uv("run", "pytest")


def task_test_web() -> None:
    """Web unit tests."""
    npm("test")


def task_test() -> None:
    """All unit tests."""
    task_test_py()
    task_test_web()


def task_check() -> None:
    """Lint, type-check and test: the same as CI."""
    task_lint()
    task_typecheck()
    task_test()


LOGS = ROOT / "data" / "logs"


def sg_ml(*args: str, log: str) -> None:
    run([*_uv(), "run", "sg-ml", *args], log=LOGS / log)


def task_poses() -> None:
    """Build the clip index, download the pose model, extract poses (3-clip trial first), QA.

    Logs go to data/logs/. Safe to re-run: finished clips are skipped.
    """
    sg_ml("ingest", log="ingest.log")
    sg_ml("fetch-pose-model", log="fetch-pose-model.log")
    sg_ml("extract-poses", "--limit", "3", log="extract-trial.log")
    sg_ml("extract-poses", log="extract.log")
    sg_ml("pose-qa", log="pose-qa.log")
    print(f"\nPoses done. Logs are in {LOGS}.")


EXPERIMENTS = (
    "caucafall_tcn",
    "mix25_tcn",
    "le2i_tcn",
    "mixed_tcn",
    "mixed_tcn_inframe",
    "mixed_tcn_body",
    "mixed_tcn_body_root",
    "mixed_tcn_crop",
)
SEEDS = ("42", "43", "44")
EXTRA: list[str] = []  # extra command-line arguments (e.g. experiment names for `train`)


def task_train() -> None:
    """Update the index and poses, then train the experiments (all, or those named after
    `train`, e.g. `python tasks.py train mixed_tcn_body`)."""
    names = EXTRA or list(EXPERIMENTS)
    unknown = [n for n in names if not (ROOT / "configs" / "experiments" / f"{n}.yaml").is_file()]
    if unknown:
        raise TaskError(f"no experiment config for: {', '.join(unknown)}")
    sg_ml("ingest", log="ingest.log")
    sg_ml("extract-poses", log="extract.log")  # only new or changed clips are processed
    for name in names:
        sg_ml("train", f"configs/experiments/{name}.yaml", log=f"train-{name}.log")
    print(f"\nTraining done. Reports are in runs/*/report.md; logs in {LOGS}.")


def task_poses_crop() -> None:
    """Extract a second, person-box-cropped pose view of CAUCAFall and LE2i (training only)."""
    sg_ml("extract-poses", "--crop", log="extract-crop.log")
    print(f"\nCrop poses done. Log: {LOGS / 'extract-crop.log'}")


def task_compare() -> None:
    """Train experiments with seeds 42, 43, 44 and compare them (default: mixed_tcn vs
    mixed_tcn_crop; or name them, e.g. `python tasks.py compare mixed_tcn mixed_tcn_body`)."""
    names = EXTRA or ["mixed_tcn", "mixed_tcn_crop"]
    unknown = [n for n in names if not (ROOT / "configs" / "experiments" / f"{n}.yaml").is_file()]
    if unknown:
        raise TaskError(f"no experiment config for: {', '.join(unknown)}")
    for name in names:
        for seed in SEEDS:
            sg_ml(
                "train",
                f"configs/experiments/{name}.yaml",
                "--seed",
                seed,
                log=f"train-{name}-s{seed}.log",
            )
    sg_ml("compare-runs", *names, log="compare-runs.log")
    print(f"\nComparison: {ROOT / 'data' / 'logs' / 'compare.md'}")


def task_ensemble() -> None:
    """Average the seed-42/43/44 runs of an experiment (default mixed_tcn) into one model and
    evaluate it (`python tasks.py ensemble mixed_tcn`). Run `compare` first."""
    for name in EXTRA or ["mixed_tcn"]:
        members: list[str] = []
        for seed in SEEDS:
            found = sorted((ROOT / "runs").glob(f"*-{name}_s{seed}"))
            if not found:
                raise TaskError(f"no run of {name} with seed {seed}; run `python tasks.py compare`")
            members.append(found[-1].relative_to(ROOT).as_posix())
        sg_ml("ensemble", *members, "--name", f"{name}_ens", log=f"ensemble-{name}.log")


def _newest_bundle() -> str:
    """The promoted bundle the API would load (newest ``created_utc``)."""
    found: list[tuple[str, Path]] = []
    for manifest in (ROOT / "models").glob("*/bundle.yaml"):
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.startswith("created_utc:"):
                found.append((line.split(":", 1)[1].strip().strip("'\""), manifest.parent))
                break
    if not found:
        raise TaskError("no promoted bundle in models/")
    return max(found)[1].relative_to(ROOT).as_posix()


def task_fps() -> None:
    """How the promoted model copes with slow pose estimation: public validation and test
    clips at every frame, 15, 10, 7.5 and 5 frames/s (or a bundle: `fps models/<name>`)."""
    bundle = EXTRA[0] if EXTRA else _newest_bundle()
    sg_ml("fps-check", bundle, log="fps-check.log")


def task_sg_ml() -> None:
    """Run any sg-ml command without uv on PATH, e.g. `python tasks.py sg-ml export runs/<id>`."""
    if not EXTRA:
        raise TaskError("give the sg-ml command, e.g. `python tasks.py sg-ml --help`")
    run([*_uv(), "run", "sg-ml", *EXTRA])


def task_smoke() -> None:
    """Run the full training pipeline on synthetic data (about a minute)."""
    sg_ml("smoke", log="smoke.log")


def task_pose_compare() -> None:
    """Compare pose models and thresholds on poorly detected fall clips (M1-10)."""
    sg_ml("compare-poses", log="pose-compare.log")
    print(f"\nComparison done. Report: {LOGS / 'pose-compare.md'}")


def task_api() -> None:
    """Run the API on http://127.0.0.1:8000 with auto-reload (reads .env; needs a bundle)."""
    uv("run", "python", "-m", "safe_guard_api", "--reload")


def task_test_bundle() -> None:
    """Train a tiny model on synthetic data and export it as the API test bundle."""
    sg_ml("make-test-bundle", log="make-test-bundle.log")


def task_openapi() -> None:
    """Write the API schema to apps/web/src/api/ and regenerate the web app's types."""
    uv("run", "python", "-m", "safe_guard_api.openapi")
    npm("run", "api:types")


def task_bench() -> None:
    """Scoring latency with 8 concurrent sessions on the promoted bundle (target p95 < 50 ms)."""
    uv("run", "python", "-m", "safe_guard_api.bench", "--sessions", "8", "--seconds", "60")


def task_e2e() -> None:
    """End-to-end test against a running stack (default http://127.0.0.1:8000; set
    SG_E2E_URL, e.g. http://localhost:5173 for the dev server, and SG_E2E_PASSWORD)."""
    if not os.environ.get("SG_E2E_PASSWORD"):
        raise TaskError("set SG_E2E_PASSWORD to the admin password of the running instance")
    npm("exec", "--", "playwright", "install", "chromium")  # once; quick when present
    npm("run", "e2e")


def task_audit() -> None:
    """Report known vulnerabilities in web dependencies (npm audit)."""
    npm("audit")


def task_build() -> None:
    """Production build of the web app."""
    npm("run", "build")


TASKS: dict[str, Callable[[], None]] = {
    "setup": task_setup,
    "lock": task_lock,
    "dev": task_dev,
    "api": task_api,
    "lint": task_lint,
    "fmt": task_fmt,
    "typecheck": task_typecheck,
    "test": task_test,
    "test-py": task_test_py,
    "test-web": task_test_web,
    "check": task_check,
    "build": task_build,
    "audit": task_audit,
    "poses": task_poses,
    "pose-compare": task_pose_compare,
    "smoke": task_smoke,
    "train": task_train,
    "test-bundle": task_test_bundle,
    "poses-crop": task_poses_crop,
    "compare": task_compare,
    "ensemble": task_ensemble,
    "openapi": task_openapi,
    "bench": task_bench,
    "fps": task_fps,
    "sg-ml": task_sg_ml,
    "e2e": task_e2e,
}


def main(argv: Sequence[str] | None = None) -> int:
    global DRY_RUN
    lines = [f"  {name:<10} {(fn.__doc__ or '').strip()}" for name, fn in TASKS.items()]
    parser = argparse.ArgumentParser(
        prog="python tasks.py",
        description="Safe Guard v3 tasks.",
        epilog="tasks:\n" + "\n".join(lines),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("task", choices=sorted(TASKS), metavar="task")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running")
    parser.add_argument("extra", nargs="*", help="arguments for the task (see its help)")
    argv = list(sys.argv[1:] if argv is None else argv)
    if "sg-ml" in argv:  # pass everything after it to sg-ml unchanged (options included)
        i = argv.index("sg-ml")
        args = parser.parse_args(argv[: i + 1])
        args.extra = argv[i + 1 :]
    else:
        args = parser.parse_args(argv)
    DRY_RUN = args.dry_run
    EXTRA[:] = args.extra
    try:
        TASKS[args.task]()
    except TaskError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
