# 0006. Model architectures: TCN first

- Status: Proposed
- Date: 2026-11-03

## Context
A temporal convolutional network over pose sequences is small, fast on CPU and exports cleanly to ONNX. Graph models (ST-GCN, CTR-GCN) can model joint structure but are heavier and harder to export.

## Decision
- v3.0 ships a TCN baseline.
- ST-GCN is added later as a comparison model behind the same bundle interface; it ships only if it beats the TCN on the acceptance gates at acceptable latency.

## Consequences
- The bundle schema and runtime must not assume a specific architecture (input spec and ONNX graph only).
