"""Export deterministic actor mean with baked-in obs normalization to ONNX & JSON."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from rl.spec import ACTION_DIM, OBS_DIM

OPSET_VERSION = 17
ONNX_IR_VERSION = 8
DEFAULT_OBS_CLIP = 10.0
DEFAULT_PARITY_TOL = 1e-5

LayerSpec = tuple[np.ndarray, np.ndarray, str]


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


def _validate_export_spec(
    layers: Sequence[LayerSpec],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    obs_clip: float,
) -> tuple[list[LayerSpec], np.ndarray, np.ndarray, float]:
    """Validate normalization stats and layer dimensions before building ONNX/JSON."""
    mean = np.asarray(obs_mean, dtype=np.float32)
    std = np.asarray(obs_std, dtype=np.float32)
    if mean.shape != (OBS_DIM,) or not np.all(np.isfinite(mean)):
        raise ValueError(f"obs_mean must have finite shape ({OBS_DIM},), got {mean.shape}")
    if std.shape != (OBS_DIM,) or not np.all(np.isfinite(std)) or np.any(std <= 0.0):
        raise ValueError(f"obs_std must be finite and > 0 with shape ({OBS_DIM},)")
    clip_val = float(obs_clip)
    if not math.isfinite(clip_val) or clip_val <= 0.0:
        raise ValueError(f"obs_clip must be finite and > 0, got {obs_clip!r}")

    validated: list[LayerSpec] = []
    width = OBS_DIM
    for idx, (w_raw, b_raw, act) in enumerate(layers):
        w = np.asarray(w_raw, dtype=np.float32)
        b = np.asarray(b_raw, dtype=np.float32)
        if w.ndim != 2 or w.shape[1] != width or b.shape != (w.shape[0],):
            raise ValueError(
                f"Layer {idx} shape mismatch: expected (*, {width}), got w={w.shape}, b={b.shape}"
            )
        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(b)):
            raise ValueError(f"Layer {idx} weights must be finite")
        if act not in ("tanh", "linear"):
            raise ValueError(f"Unsupported activation {act!r} at layer {idx}")
        validated.append((w, b, act))
        width = w.shape[0]
    if width != ACTION_DIM:
        raise ValueError(f"Final layer output dim must be {ACTION_DIM}, got {width}")
    return validated, mean, std, clip_val


def _numpy_forward(
    obs: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    obs_clip: float,
    layers: Sequence[LayerSpec],
) -> np.ndarray:
    """Reference float32 forward pass matching ONNX graph and NumpyPolicy."""
    x = np.clip((obs.astype(np.float32) - mean) / std, -obs_clip, obs_clip)
    for w, b, act in layers:
        x = x @ w.T + b
        if act == "tanh":
            x = np.tanh(x)
    return x.astype(np.float32)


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
        numpy_helper.from_array(mean.astype(np.float32), name="obs_mean"),
        numpy_helper.from_array(std.astype(np.float32), name="obs_std"),
        numpy_helper.from_array(np.array(-obs_clip, dtype=np.float32), name="clip_min"),
        numpy_helper.from_array(np.array(obs_clip, dtype=np.float32), name="clip_max"),
    ]
    nodes = [
        helper.make_node("Sub", ["obs", "obs_mean"], ["obs_centered"]),
        helper.make_node("Div", ["obs_centered", "obs_std"], ["obs_scaled"]),
        helper.make_node("Clip", ["obs_scaled", "clip_min", "clip_max"], ["h_0"]),
    ]

    prev_name = "h_0"
    last_idx = len(layers) - 1
    for idx, (w, b, act) in enumerate(layers):
        w_name = f"w_{idx}"
        b_name = f"b_{idx}"
        initializers.append(numpy_helper.from_array(w.astype(np.float32), name=w_name))
        initializers.append(numpy_helper.from_array(b.astype(np.float32), name=b_name))

        is_last = idx == last_idx
        gemm_out = "action" if (is_last and act == "linear") else f"z_{idx}"
        nodes.append(
            helper.make_node("Gemm", [prev_name, w_name, b_name], [gemm_out], transB=1)
        )
        if act == "tanh":
            act_out = "action" if is_last else f"h_{idx + 1}"
            nodes.append(helper.make_node("Tanh", [gemm_out], [act_out]))
            prev_name = act_out
        else:
            prev_name = gemm_out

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

    spec = json.loads(Path(json_path).read_text())
    mean = np.asarray(spec["obs_mean"], dtype=np.float32)
    std = np.asarray(spec["obs_std"], dtype=np.float32)
    obs_clip = float(spec["obs_clip"])
    layers: list[LayerSpec] = [
        (
            np.asarray(layer["weight"], dtype=np.float32),
            np.asarray(layer["bias"], dtype=np.float32),
            str(layer["activation"]),
        )
        for layer in spec["layers"]
    ]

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
            rng.normal(0.0, 1.0, size=(half, OBS_DIM)),
            rng.normal(0.0, 25.0, size=(num_samples - half, OBS_DIM)),
        ],
        axis=0,
    ).astype(np.float32)

    ort_outs = np.vstack(
        [session.run(None, {in_name: obs_batch[i : i + 1]})[0] for i in range(num_samples)]
    )
    np_outs = _numpy_forward(obs_batch, mean, std, obs_clip, layers)
    max_err = float(np.max(np.abs(ort_outs - np_outs)))

    if torch_actor is not None:
        import torch

        with torch.no_grad():
            x_t = torch.from_numpy(
                np.clip((obs_batch - mean) / std, -obs_clip, obs_clip)
            )
            pt_outs = torch_actor(x_t).cpu().numpy()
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
) -> float:
    """Export actor weights and normalization to opset-17 ONNX and JSON, then verify parity."""
    val_layers, mean, std, clip_val = _validate_export_spec(layers, obs_mean, obs_std, obs_clip)
    onnx_out = Path(onnx_path)
    json_out = Path(json_path)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.parent.mkdir(parents=True, exist_ok=True)

    model = _build_onnx_model(val_layers, mean, std, clip_val)
    onnx.save(model, str(onnx_out))

    weights_payload = {
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "obs_clip": clip_val,
        "obs_mean": mean.tolist(),
        "obs_std": std.tolist(),
        "layers": [
            {
                "weight": w.tolist(),
                "bias": b.tolist(),
                "activation": act,
            }
            for w, b, act in val_layers
        ],
    }
    json_out.write_text(json.dumps(weights_payload))

    return verify_onnx_parity(
        onnx_out, json_out, torch_actor=torch_actor, tol=parity_tol
    )
