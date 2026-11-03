# 0004. Training hardware and PyTorch builds

- Status: Accepted (CPU part; the CUDA extra is added only if a GPU is confirmed)
- Date: 2026-11-03

## Context
The baseline model (a TCN under 1M parameters on pose sequences) is small enough to train on CPU in reasonable time, but a local GPU would speed up sweeps. PyTorch wheels on PyPI for Linux include CUDA libraries (several GB), which would slow CI.

## Decision
- PyTorch is added to `safe-guard-ml` in M2.
- The default lock uses CPU wheels (from the PyTorch CPU index, configured in the root `pyproject.toml`) on Linux and Windows so CI and laptops stay light.
- An optional `cuda` extra (configured with uv's conflicting-extras support) installs CUDA wheels for a local GPU.
- The API never depends on PyTorch; it serves ONNX (see PLAN.md §3).

## Consequences
- `python tasks.py setup` stays fast; GPU users run `uv sync --all-packages --extra cuda`.
- To confirm: whether a CUDA-capable GPU is available on the training machine.
