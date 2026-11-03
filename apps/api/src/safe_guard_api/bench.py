"""Scoring latency with many concurrent sessions (task M4-12).

``python -m safe_guard_api.bench --bundle models/<bundle> --sessions 8 --seconds 60``

Feeds synthetic 25 fps pose streams to N sessions in round-robin, as one API worker would
see them, and reports the time of each scoring step (window features + ONNX + policy).
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np

from safe_guard_api.app import resolve_bundle
from safe_guard_api.pipeline import Frame, SessionPipeline
from safe_guard_core.bundle import ModelBundle
from safe_guard_core.poses import NUM_LANDMARKS


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m safe_guard_api.bench")
    ap.add_argument("--bundle", type=Path, default=Path("models"))
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--fps", type=float, default=25.0)
    args = ap.parse_args()

    bundle = ModelBundle.load(resolve_bundle(args.bundle))
    predict = bundle.predictor()
    rng = np.random.default_rng(0)
    pipes = [
        SessionPipeline(predict, bundle.spec, bundle.policy(), 4 / 3) for _ in range(args.sessions)
    ]
    base = rng.uniform(0.3, 0.7, (NUM_LANDMARKS, 3)).astype(np.float32)
    vis = np.full((NUM_LANDMARKS,), 0.9, dtype=np.float32)
    steps: list[float] = []
    n = int(args.seconds * args.fps)
    for i in range(n):
        t_ms = round(i * 1000 / args.fps)
        for p in pipes:
            lm = base + rng.normal(0, 0.003, base.shape).astype(np.float32)
            t0 = time.perf_counter()
            out = p.push(Frame(t_ms, lm, vis))
            dt = (time.perf_counter() - t0) * 1000.0
            if out.statuses:
                steps.append(dt)
    steps.sort()
    p95 = steps[int(0.95 * (len(steps) - 1))]
    print(
        f"{args.sessions} sessions, {len(steps)} scoring steps: "
        f"median {statistics.median(steps):.2f} ms, p95 {p95:.2f} ms, max {steps[-1]:.2f} ms "
        f"({'within' if p95 < 50 else 'over'} the 50 ms target)"
    )


if __name__ == "__main__":
    main()
