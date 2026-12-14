"""Portable 50 Hz policy runtime: onnxruntime primary, pure-NumPy fallback (no torch)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from rl.spec import ACTION_DIM, DEFAULT_OBS_CLIP, OBS_DIM
from sim.hal import is_real


def _validate_obs(obs: np.ndarray, *, allow_batch: bool) -> np.ndarray:
    """Validate numeric non-bool finite 1D (or optional 2D batch) observation array."""
    raw = np.asarray(obs)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"obs must have numeric dtype, got {raw.dtype}")
    valid_shape = raw.shape == (OBS_DIM,) or (
        allow_batch and raw.ndim == 2 and raw.shape[1] == OBS_DIM
    )
    if not valid_shape:
        expected = f"({OBS_DIM},) or (N, {OBS_DIM})" if allow_batch else f"({OBS_DIM},)"
        raise ValueError(f"obs must have shape {expected}, got {raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise ValueError("obs must be finite")
    return raw


def _check_obs(obs: np.ndarray) -> np.ndarray:
    """Return obs as float32 (OBS_DIM,); raise ValueError on wrong shape or non-finite values."""
    arr = _validate_obs(obs, allow_batch=False).astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError("obs must be finite")
    return arr


def _as_float64_array(values: object, name: str) -> np.ndarray:
    """Convert numeric non-bool finite array-like to an owned float64 ndarray."""
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must have numeric dtype, got {raw.dtype}")
    arr = raw.astype(np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


class OnnxPolicy:
    """ONNX actor on a single-threaded CPU session: obs (41,) -> action (10,) in [-1, 1]."""

    def __init__(self, path: str | Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input = self.session.get_inputs()[0].name

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = _check_obs(obs)[None, :]
        (out,) = self.session.run(None, {self._input: x})
        if out.shape != (1, ACTION_DIM):
            raise ValueError(f"policy output must have shape (1, {ACTION_DIM}), got {out.shape}")
        return np.clip(out[0], -1.0, 1.0).astype(np.float32)


class NumpyPolicy:
    """Pure-NumPy MLP from policy_weights.json; same `act` contract as OnnxPolicy."""

    _ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "tanh": np.tanh,
        "linear": lambda x: x,
    }

    def __init__(self, path: str | Path) -> None:
        spec = json.loads(Path(path).read_text())
        if not isinstance(spec, dict):
            raise ValueError("weights JSON must be an object")
        required = {"obs_dim", "action_dim", "obs_clip", "obs_mean", "obs_std", "layers"}
        missing = required - spec.keys()
        if missing:
            raise ValueError(f"weights JSON missing keys: {sorted(missing)}")
        if spec["obs_dim"] != OBS_DIM or spec["action_dim"] != ACTION_DIM:
            raise ValueError(
                f"weights are {spec['obs_dim']}->{spec['action_dim']}, "
                f"expected {OBS_DIM}->{ACTION_DIM}"
            )
        raw_layers = spec["layers"]
        if not isinstance(raw_layers, list) or not raw_layers:
            raise ValueError("weights JSON 'layers' must be a non-empty list")
        layers: list[tuple[np.ndarray, np.ndarray, str]] = []
        for idx, layer in enumerate(raw_layers):
            if not isinstance(layer, dict) or not {"weight", "bias", "activation"} <= layer.keys():
                raise ValueError(f"weights JSON layer {idx} is malformed")
            layers.append((layer["weight"], layer["bias"], layer["activation"]))
        self._init_arrays(layers, spec["obs_mean"], spec["obs_std"], spec["obs_clip"])

    @classmethod
    def from_arrays(
        cls,
        layers: Sequence[tuple[np.ndarray, np.ndarray, str]],
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        obs_clip: float = DEFAULT_OBS_CLIP,
    ) -> NumpyPolicy:
        """Construct a validated NumpyPolicy directly from weight/bias arrays."""
        policy = cls.__new__(cls)
        policy._init_arrays(layers, obs_mean, obs_std, obs_clip)
        return policy

    def _init_arrays(
        self,
        layers: Sequence[tuple[np.ndarray, np.ndarray, str]],
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        obs_clip: float,
    ) -> None:
        mean = _as_float64_array(obs_mean, "obs_mean")
        std = _as_float64_array(obs_std, "obs_std")
        if mean.shape != (OBS_DIM,):
            raise ValueError(f"obs_mean must have shape ({OBS_DIM},), got {mean.shape}")
        if std.shape != (OBS_DIM,) or np.any(std <= 0.0):
            raise ValueError(f"obs_std must be > 0 with shape ({OBS_DIM},), got {std.shape}")
        if not is_real(obs_clip):
            raise ValueError(f"obs_clip must be finite and > 0, got {obs_clip!r}")
        clip_val = float(obs_clip)
        if not math.isfinite(clip_val) or clip_val <= 0.0:
            raise ValueError(f"obs_clip must be finite and > 0, got {obs_clip!r}")

        if not layers:
            raise ValueError("layers must be non-empty")
        parsed: list[tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]] = []
        width = OBS_DIM
        for idx, (w_raw, b_raw, act) in enumerate(layers):
            w = _as_float64_array(w_raw, f"layer[{idx}].weight")
            b = _as_float64_array(b_raw, f"layer[{idx}].bias")
            if w.ndim != 2 or w.shape[1] != width or b.shape != (w.shape[0],):
                raise ValueError(f"layer {idx} shape mismatch: weight {w.shape}, bias {b.shape}")
            if not isinstance(act, str) or act not in self._ACTIVATIONS:
                raise ValueError(f"unsupported activation {act!r}")
            parsed.append((w, b, self._ACTIVATIONS[act]))
            width = w.shape[0]
        if width != ACTION_DIM:
            raise ValueError(f"final layer width must be {ACTION_DIM}, got {width}")

        self.obs_clip = clip_val
        self.mean = mean
        self.std = std
        self.layers = parsed

    def forward(self, obs: np.ndarray, *, clip: bool = True) -> np.ndarray:
        """Run normalized MLP forward pass on 1D (OBS_DIM,) or 2D (N, OBS_DIM) observations."""
        arr = _validate_obs(obs, allow_batch=True).astype(np.float64, copy=False)
        x = np.clip((arr - self.mean) / self.std, -self.obs_clip, self.obs_clip)
        for w, b, activation in self.layers:
            x = activation(x @ w.T + b)
        if clip:
            x = np.clip(x, -1.0, 1.0)
        return x.astype(np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.forward(_check_obs(obs), clip=True)


def load_policy(path: str | Path) -> OnnxPolicy | NumpyPolicy:
    """Load `.onnx` as OnnxPolicy or `.json` as NumpyPolicy; fail loudly otherwise."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"policy artifact not found: {p}")
    if p.suffix == ".onnx":
        return OnnxPolicy(p)
    if p.suffix == ".json":
        return NumpyPolicy(p)
    raise ValueError(f"unsupported policy file {p.name!r}; expected .onnx or .json")
