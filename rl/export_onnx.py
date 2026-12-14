"""Export deterministic actor mean with baked-in obs normalization to ONNX & JSON."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from rl.policy import NumpyPolicy
from rl.spec import (
    ACTION_DIM,
    ACTION_SCALE,
    CTRL_HZ,
    DEFAULT_OBS_CLIP,
    GAIT_PERIOD_S,
    LEG_JOINTS,
    OBS_DIM,
    GaitTable,
)
from sim.hal import CROUCH_POSE, JOINTS

OPSET_VERSION = 17
ONNX_IR_VERSION = 8
DEFAULT_PARITY_TOL = 1e-5

LayerSpec = tuple[np.ndarray, np.ndarray, str]


def default_manifest(*, walk_gait: GaitTable | None = None) -> dict[str, Any]:
    """Return a self-describing deployment manifest matching the frozen rl.spec contract."""
    manifest: dict[str, Any] = {
        "joint_order": list(JOINTS),
        "leg_joints": list(LEG_JOINTS),
        "crouch_pose": dict(CROUCH_POSE),
        "action_scale": ACTION_SCALE,
        "gait_period_s": GAIT_PERIOD_S,
        "ctrl_hz": CTRL_HZ,
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
    }
    if walk_gait is not None:
        manifest["walk_gait"] = walk_gait.to_dict()
    return manifest


def extract_mlp_layers(actor_net: Any) -> list[LayerSpec]:
    """Extract (weight, bias, activation) tuples from a sequential PyTorch MLP."""
    modules = list(actor_net.children())
    layers: list[LayerSpec] = []
    i = 0
    while i < len(modules):
        mod = modules[i]
        if mod.__class__.__name__ != "Linear":
            raise ValueError(f"Expected Linear layer at index {i}, got {mod.__class__.__name__}")
        w = mod.weight.detach().cpu().numpy().astype(np.float32, copy=True)
        b = mod.bias.detach().cpu().numpy().astype(np.float32, copy=True)
        act = "linear"
        if i + 1 < len(modules):
            nxt = modules[i + 1].__class__.__name__
            if nxt == "Tanh":
                act = "tanh"
                i += 1
            elif nxt != "Linear":
                raise ValueError(f"Unsupported activation module: {nxt}")
        layers.append((w, b, act))
        i += 1
    if not layers:
        raise ValueError("actor_net contains no Linear layers")
    return layers


def _build_onnx_model(
    layers: Sequence[LayerSpec],
    mean: np.ndarray,
    std: np.ndarray,
    obs_clip: float,
) -> onnx.ModelProto:
    """Construct an opset-17 ONNX ModelProto with baked-in normalization and clipping."""
    obs_vi = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, OBS_DIM])
    act_vi = helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, ACTION_DIM])

    initializers = [
        numpy_helper.from_array(mean, name="obs_mean"),
        numpy_helper.from_array(std, name="obs_std"),
        numpy_helper.from_array(np.array(-obs_clip, dtype=np.float32), name="clip_min"),
        numpy_helper.from_array(np.array(obs_clip, dtype=np.float32), name="clip_max"),
    ]
    nodes = [
        helper.make_node("Sub", ["obs", "obs_mean"], ["obs_centered"]),
        helper.make_node("Div", ["obs_centered", "obs_std"], ["obs_scaled"]),
        helper.make_node("Clip", ["obs_scaled", "clip_min", "clip_max"], ["h_0"]),
    ]

    prev = "h_0"
    last_idx = len(layers) - 1
    for idx, (w, b, act) in enumerate(layers):
        w_name, b_name = f"w_{idx}", f"b_{idx}"
        initializers.extend(
            (numpy_helper.from_array(w, name=w_name), numpy_helper.from_array(b, name=b_name))
        )
        is_last = idx == last_idx
        gemm_out = "action" if (is_last and act == "linear") else f"z_{idx}"
        nodes.append(helper.make_node("Gemm", [prev, w_name, b_name], [gemm_out], transB=1))
        if act == "tanh":
            prev = "action" if is_last else f"h_{idx + 1}"
            nodes.append(helper.make_node("Tanh", [gemm_out], [prev]))
        else:
            prev = gemm_out

    graph = helper.make_graph(nodes, "duck_policy", [obs_vi], [act_vi], initializer=initializers)
    model = helper.make_model(
        graph,
        producer_name="bipedal_duck",
        ir_version=ONNX_IR_VERSION,
        opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
    )
    onnx.checker.check_model(model)
    return model


def verify_onnx_parity(
    onnx_path: str | Path,
    json_path: str | Path,
    *,
    torch_actor: Any | None = None,
    num_samples: int = 64,
    tol: float = DEFAULT_PARITY_TOL,
    seed: int = 0,
) -> float:
    """Verify ONNX Runtime output matches NumPy JSON (and optional PyTorch) within tol."""
    import onnxruntime as ort

    np_policy = NumpyPolicy(json_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    in_name = session.get_inputs()[0].name

    rng = np.random.default_rng(seed)
    half = max(1, num_samples // 2)
    obs_batch = np.concatenate(
        [
            rng.normal(0.0, 1.0, (half, OBS_DIM)),
            rng.normal(0.0, 25.0, (num_samples - half, OBS_DIM)),
        ]
    ).astype(np.float32)

    ort_outs = np.vstack(
        [session.run(None, {in_name: obs_batch[i : i + 1]})[0] for i in range(num_samples)]
    )
    max_err = float(np.max(np.abs(ort_outs - np_policy.forward(obs_batch, clip=False))))

    if torch_actor is not None:
        import torch

        mean, std = np_policy.mean.astype(np.float32), np_policy.std.astype(np.float32)
        with torch.no_grad():
            scaled = np.clip((obs_batch - mean) / std, -np_policy.obs_clip, np_policy.obs_clip)
            pt_outs = torch_actor(torch.from_numpy(scaled)).cpu().numpy()
        max_err = max(max_err, float(np.max(np.abs(ort_outs - pt_outs))))

    if max_err >= tol:
        raise AssertionError(f"ONNX parity error {max_err:.3e} >= tol {tol:.3e}")
    return max_err


def export_policy(
    layers: Sequence[LayerSpec],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    onnx_path: str | Path,
    json_path: str | Path,
    *,
    obs_clip: float = DEFAULT_OBS_CLIP,
    torch_actor: Any | None = None,
    parity_tol: float = DEFAULT_PARITY_TOL,
    manifest: Mapping[str, Any] | None = None,
    walk_gait: GaitTable | None = None,
) -> float:
    """Export actor weights and normalization to opset-17 ONNX and JSON, then verify parity."""
    if manifest is not None and walk_gait is not None:
        raise ValueError("pass at most one of manifest and walk_gait")
    policy = NumpyPolicy.from_arrays(layers, obs_mean, obs_std, obs_clip, manifest=manifest)
    mean, std = policy.mean.astype(np.float32), policy.std.astype(np.float32)
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0.0)):
        raise ValueError("obs_mean/obs_std cannot be represented cleanly in float32")
    val_layers = [
        (w64.astype(np.float32), b64.astype(np.float32), act)
        for (_, _, act), (w64, b64, _) in zip(layers, policy.layers, strict=True)
    ]
    if any(not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))) for w, b, _ in val_layers):
        raise ValueError("layer weights/biases overflow float32")

    manifest_obj = (
        policy.manifest if policy.manifest is not None else default_manifest(walk_gait=walk_gait)
    )
    weights_payload = {
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "obs_clip": policy.obs_clip,
        "obs_mean": mean.tolist(),
        "obs_std": std.tolist(),
        "layers": [
            {"weight": w.tolist(), "bias": b.tolist(), "activation": act}
            for w, b, act in val_layers
        ],
        "manifest": manifest_obj,
    }
    json_text = json.dumps(weights_payload, allow_nan=False)

    onnx_out, json_out = Path(onnx_path), Path(json_path)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(_build_onnx_model(val_layers, mean, std, policy.obs_clip), str(onnx_out))
    json_out.write_text(json_text)

    try:
        return verify_onnx_parity(onnx_out, json_out, torch_actor=torch_actor, tol=parity_tol)
    except Exception:
        onnx_out.unlink(missing_ok=True)
        json_out.unlink(missing_ok=True)
        raise
