"""Portable 50 Hz policy runtime: onnxruntime primary, pure-NumPy fallback (no torch)."""

import json
from pathlib import Path

import numpy as np

from rl.spec import ACTION_DIM, OBS_DIM


def _check_obs(obs: np.ndarray) -> np.ndarray:
    """Return obs as float32 (OBS_DIM,); raise ValueError on wrong shape or non-finite values."""
    arr = np.asarray(obs, dtype=np.float32)
    if arr.shape != (OBS_DIM,):
        raise ValueError(f"obs must have shape ({OBS_DIM},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("obs must be finite")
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

    _ACTIVATIONS = {"tanh": np.tanh, "linear": lambda x: x}

    def __init__(self, path: str | Path) -> None:
        spec = json.loads(Path(path).read_text())
        if spec["obs_dim"] != OBS_DIM or spec["action_dim"] != ACTION_DIM:
            raise ValueError(
                f"weights are {spec['obs_dim']}->{spec['action_dim']}, "
                f"expected {OBS_DIM}->{ACTION_DIM}"
            )
        self.obs_clip = float(spec["obs_clip"])
        self.mean = np.asarray(spec["obs_mean"], dtype=np.float64)
        self.std = np.asarray(spec["obs_std"], dtype=np.float64)
        self.layers = []
        width = OBS_DIM
        for layer in spec["layers"]:
            w = np.asarray(layer["weight"], dtype=np.float64)
            b = np.asarray(layer["bias"], dtype=np.float64)
            if w.ndim != 2 or w.shape[1] != width or b.shape != (w.shape[0],):
                raise ValueError(f"layer shape mismatch: weight {w.shape}, bias {b.shape}")
            if layer["activation"] not in self._ACTIVATIONS:
                raise ValueError(f"unsupported activation {layer['activation']!r}")
            self.layers.append((w, b, self._ACTIVATIONS[layer["activation"]]))
            width = w.shape[0]
        if width != ACTION_DIM or self.mean.shape != (OBS_DIM,) or self.std.shape != (OBS_DIM,):
            raise ValueError("weights JSON dimensions are inconsistent")

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = (_check_obs(obs).astype(np.float64) - self.mean) / self.std
        x = np.clip(x, -self.obs_clip, self.obs_clip)
        for w, b, activation in self.layers:
            x = activation(w @ x + b)
        return np.clip(x, -1.0, 1.0).astype(np.float32)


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
