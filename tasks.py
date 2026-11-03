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
def _uv() -> list[str]:
    """Return the command prefix for uv: the uv executable, or `python -m uv` as a fallback."""
    exe = shutil.which("uv")
    if exe:
        return [exe]
    probe = subprocess.run(
        [sys.executable, "-m", "uv", "--version"], capture_output=True, text=True, check=False
    )
    if probe.returncode == 0:
        return [sys.executable, "-m", "uv"]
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


def run(cmd: Sequence[str], *, cwd: Path = ROOT) -> None:
    """Echo and run one command; stop the task on failure."""
    shown = " ".join(cmd)
    rel = cwd.relative_to(ROOT).as_posix() if cwd != ROOT else "."
    print(f"\n>>> [{rel}] {shown}", flush=True)
    if DRY_RUN:
        return
    result = subprocess.run(list(cmd), cwd=cwd, check=False)
    if result.returncode != 0:
        raise TaskError(f"command failed with exit code {result.returncode}: {shown}")


def uv(*args: str) -> None:
    run([*_uv(), *args])


def npm(*args: str) -> None:
    run([*_npm(), *args], cwd=WEB)


# ----------------------------------------------------------------------------- tasks
def task_setup() -> None:
    """Install uv if missing, sync .venv (Python 3.12) and web packages, then run all checks."""
    try:
        _uv()
    except TaskError:
        print("uv not found: installing it with pip (user install)...")
        run([sys.executable, "-m", "pip", "install", "--user", "--upgrade", "uv"])
    uv("sync", "--all-packages")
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
    """Run the web dev server on http://localhost:5173 (the API is added in M4)."""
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
    "lint": task_lint,
    "fmt": task_fmt,
    "typecheck": task_typecheck,
    "test": task_test,
    "test-py": task_test_py,
    "test-web": task_test_web,
    "check": task_check,
    "build": task_build,
    "audit": task_audit,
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
    args = parser.parse_args(argv)
    DRY_RUN = args.dry_run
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
