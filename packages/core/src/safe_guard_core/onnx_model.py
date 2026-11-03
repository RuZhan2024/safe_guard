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
        names = [i.name for i in self._session.get_inputs()]
        if input_name not in names:
            raise ValueError(f"{path} has inputs {names}, expected {input_name!r}")

    def logits(self, x: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        batch = np.ascontiguousarray(x, dtype=np.float32)
        if batch.ndim != 3:
            raise ValueError(f"expected [batch, T, F], got shape {batch.shape}")
        if batch.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        (out,) = self._session.run([self.output_name], {self.input_name: batch})
        return np.asarray(out, dtype=np.float64).reshape(batch.shape[0])
