"""ONNX Runtime wrapper (task M3-03). Needs the optional extra: ``safe-guard-core[onnx]``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


class OnnxModel:
    """A window classifier exported to ONNX: ``[batch, T, F] float32 -> [batch]`` logits.

    Runs on the CPU with one thread by default: a single window is tiny, and the API
    serves many sessions in parallel rather than one large batch.
    """

    def __init__(
        self,
        path: Path,
        input_name: str = "features",
        output_name: str = "logit",
        threads: int = 1,
        members_name: str | None = None,
    ) -> None:
        try:
            import onnxruntime as ort  # pyright: ignore[reportMissingTypeStubs]
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "onnxruntime is not installed; install safe-guard-core[onnx]"
            ) from exc
        ort_any: Any = ort
        opts = ort_any.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3  # errors only
        self._session: Any = ort_any.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = input_name
        self.output_name = output_name
        self.members_name = members_name
        names = [i.name for i in self._session.get_inputs()]
        if input_name not in names:
            raise ValueError(f"{path} has inputs {names}, expected {input_name!r}")

    def logits(self, x: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        return self.run(x)[0]

    def run(
        self, x: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64] | None]:
        """Logits ``[batch]`` and, for an ensemble, the members' logits ``[batch, members]``."""
        batch = np.ascontiguousarray(x, dtype=np.float32)
        if batch.ndim != 3:
            raise ValueError(f"expected [batch, T, F], got shape {batch.shape}")
        n = batch.shape[0]
        if n == 0:
            return np.zeros((0,), dtype=np.float64), None
        names = [self.output_name] + ([self.members_name] if self.members_name else [])
        outs = self._session.run(names, {self.input_name: batch})
        logits = np.asarray(outs[0], dtype=np.float64).reshape(n)
        members = (
            np.asarray(outs[1], dtype=np.float64).reshape(n, -1) if self.members_name else None
        )
        return logits, members
