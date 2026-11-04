"""PyTorch to ONNX export (task M3-02)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from safe_guard_core.features import FeatureSpec
from safe_guard_ml.experiment import ModelConfig
from safe_guard_ml.model_tcn import Ensemble, EnsembleWithMembers, build_model
from safe_guard_ml.release import Exported
from safe_guard_ml.trainer import predict_logits

OPSET = 18
LEGACY_OPSET = 17
INPUT = "features"
OUTPUT = "logit"
MEMBERS = "member_logits"


def load_network(run_dir: Path) -> tuple[torch.nn.Module, FeatureSpec]:
    """The trained network of a run, in evaluation mode on the CPU."""
    ckpt: dict[str, Any] = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    spec = FeatureSpec.model_validate(ckpt["features"])
    cfg = ModelConfig.model_validate(ckpt["model"])
    if "members" in ckpt:  # seed ensemble (sg-ml ensemble)
        members: list[torch.nn.Module] = []
        for state in ckpt["members"]:
            m = build_model(spec.n_features, cfg)
            m.load_state_dict(state)
            members.append(m)
        model: torch.nn.Module = Ensemble(members)
    else:
        model = build_model(spec.n_features, cfg)
        model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, spec


def _export(model: torch.nn.Module, spec: FeatureSpec, out: Path) -> None:
    x = torch.zeros((2, spec.n_frames, spec.n_features), dtype=torch.float32)
    outputs = [OUTPUT]
    if isinstance(model, Ensemble):  # second output: the members' logits
        model = EnsembleWithMembers(model).eval()
        outputs.append(MEMBERS)
    errors: list[str] = []
    try:  # the current exporter (needs onnxscript)
        batch = torch.export.Dim("batch", min=1, max=65536)
        torch.onnx.export(
            model,
            (x,),
            str(out),
            dynamo=True,
            opset_version=OPSET,
            input_names=[INPUT],
            output_names=outputs,
            dynamic_shapes=({0: batch},),
            external_data=False,
        )
        return
    except Exception as exc:  # fall back to the TorchScript exporter
        errors.append(f"dynamo exporter: {type(exc).__name__}: {exc}")
    try:
        torch.onnx.export(
            model,
            (x,),
            str(out),
            dynamo=False,
            opset_version=LEGACY_OPSET,
            input_names=[INPUT],
            output_names=outputs,
            dynamic_axes={INPUT: {0: "batch"}} | {o: {0: "batch"} for o in outputs},
        )
    except Exception as exc:
        errors.append(f"TorchScript exporter: {type(exc).__name__}: {exc}")
        raise RuntimeError("ONNX export failed:\n" + "\n".join(errors)) from exc


def export_run(run_dir: Path, spec: FeatureSpec, out: Path) -> Exported:
    """Export a run's network to a single ``.onnx`` file; see :class:`release.Exporter`."""
    import onnx

    model, saved_spec = load_network(run_dir)
    if saved_spec != spec:
        raise ValueError("the run's config and checkpoint disagree on the feature spec")
    out.unlink(missing_ok=True)
    _export(model, spec, out)
    side = out.with_name(out.name + ".data")
    if side.exists():
        raise RuntimeError(f"the exporter wrote external weights ({side}); expected one file")
    proto: Any = onnx.load(str(out))
    onnx.checker.check_model(proto)
    opset = max(int(o.version) for o in proto.opset_import if o.domain in ("", "ai.onnx"))

    def torch_logits(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        return predict_logits(model, x, torch.device("cpu"))

    return Exported(
        opset=opset,
        input_name=str(proto.graph.input[0].name),
        output_name=str(proto.graph.output[0].name),
        torch_logits=torch_logits,
        members_name=str(proto.graph.output[1].name) if len(proto.graph.output) > 1 else None,
    )
