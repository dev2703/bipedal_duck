"""Portable 50 Hz policy runtime: onnxruntime primary, pure-NumPy fallback (no torch)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rl.spec import ACTION_DIM, DEFAULT_OBS_CLIP, OBS_DIM
from sim.hal import require_real, require_vec


def _to_array(values: object, name: str, dtype: Any, *, copy: bool = False) -> np.ndarray:
    """Convert `values` to a finite numeric non-bool array of `dtype`."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have numeric dtype, got {raw.dtype}")
    arr = raw.astype(dtype, copy=copy)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _check_obs(
    obs: np.ndarray, *, dtype: Any = np.float32, allow_batch: bool = False
) -> np.ndarray:
    """Validate 1D (or optional 2D batch) observation array, check finiteness, and cast."""
    raw = np.asarray(obs)
    if raw.shape != (OBS_DIM,) and not (allow_batch and raw.ndim == 2 and raw.shape[1] == OBS_DIM):
        expected = f"({OBS_DIM},) or (N, {OBS_DIM})" if allow_batch else f"({OBS_DIM},)"
        raise ValueError(f"obs must have shape {expected}, got {raw.shape}")
    return _to_array(raw, "obs", dtype)


def _read_weights_json(path: Path) -> dict[str, Any]:
    spec = json.loads(path.read_text())
    if not isinstance(spec, dict):
        raise ValueError("weights JSON must be an object")
    return spec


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
        self.manifest: dict[str, Any] | None = load_manifest(path)

    def act(self, obs: np.ndarray) -> np.ndarray:
        (out,) = self.session.run(None, {self._input: _check_obs(obs)[None, :]})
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
        spec = _read_weights_json(Path(path))
        required = {"obs_dim", "action_dim", "obs_clip", "obs_mean", "obs_std", "layers"}
        if missing := required - spec.keys():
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
        self._init_arrays(
            layers,
            spec["obs_mean"],
            spec["obs_std"],
            spec["obs_clip"],
            manifest=spec.get("manifest"),
        )

    @classmethod
    def from_arrays(
        cls,
        layers: Sequence[tuple[np.ndarray, np.ndarray, str]],
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        obs_clip: float = DEFAULT_OBS_CLIP,
        *,
        manifest: Mapping[str, Any] | None = None,
    ) -> NumpyPolicy:
        """Construct a validated NumpyPolicy directly from weight/bias arrays."""
        policy = cls.__new__(cls)
        policy._init_arrays(layers, obs_mean, obs_std, obs_clip, manifest=manifest)
        return policy

    def _init_arrays(
        self,
        layers: Sequence[tuple[np.ndarray, np.ndarray, str]],
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        obs_clip: float,
        *,
        manifest: Mapping[str, Any] | None = None,
    ) -> None:
        mean = require_vec(obs_mean, OBS_DIM, "obs_mean")
        std = require_vec(obs_std, OBS_DIM, "obs_std")
        if np.any(std <= 0.0):
            raise ValueError(f"obs_std must be > 0 with shape ({OBS_DIM},), got {std.shape}")
        clip_val = require_real(obs_clip, "obs_clip", gt=0.0)
        if manifest is not None and not isinstance(manifest, Mapping):
            raise ValueError("weights JSON 'manifest' must be an object")
        if not layers:
            raise ValueError("layers must be non-empty")

        parsed: list[tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]] = []
        width = OBS_DIM
        for idx, (w_raw, b_raw, act) in enumerate(layers):
            w = _to_array(w_raw, f"layer[{idx}].weight", dtype=np.float64, copy=True)
            b = _to_array(b_raw, f"layer[{idx}].bias", dtype=np.float64, copy=True)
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
        self.manifest: dict[str, Any] | None = dict(manifest) if manifest is not None else None

    def forward(self, obs: np.ndarray, *, clip: bool = True) -> np.ndarray:
        """Run normalized MLP forward pass on 1D (OBS_DIM,) or 2D (N, OBS_DIM) observations."""
        arr = _check_obs(obs, dtype=np.float64, allow_batch=True)
        x = np.clip((arr - self.mean) / self.std, -self.obs_clip, self.obs_clip)
        for w, b, activation in self.layers:
            x = activation(x @ w.T + b)
        return (np.clip(x, -1.0, 1.0) if clip else x).astype(np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.forward(_check_obs(obs), clip=True)


def load_manifest(path: str | Path) -> dict[str, Any] | None:
    """Return embedded 'manifest' dict from a weights JSON or sibling JSON of an ONNX file."""
    p = Path(path)
    if not p.is_file():
        return None
    candidates: tuple[Path, ...] = ()
    if p.suffix == ".onnx":
        candidates = (
            (p.with_suffix(".json"), p.with_name("policy_weights.json"))
            if p.name == "policy.onnx"
            else (p.with_suffix(".json"),)
        )
    elif p.suffix == ".json":
        candidates = (p,)
    json_path = next((c for c in candidates if c.is_file()), None)
    if json_path is None:
        return None
    manifest = _read_weights_json(json_path).get("manifest")
    if manifest is not None and not isinstance(manifest, dict):
        raise ValueError("weights JSON 'manifest' must be an object")
    return manifest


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
