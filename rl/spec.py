# SPDX-License-Identifier: Apache-2.0
"""Frozen RL observation, command, and residual action contract."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from sim.hal import CROUCH_POSE, JOINTS, Obs, ramp_factor, require_real, require_vec

if TYPE_CHECKING:
    import mujoco

    from sim.gait import ReferenceGait

_T = TypeVar("_T")

LEG_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 11, 12, 13, 14, 15)
_LEG_IDX_ARR = np.asarray(LEG_IDX, dtype=np.intp)
LEG_JOINTS: tuple[str, ...] = tuple(JOINTS[i] for i in LEG_IDX)
CROUCH_LEG: np.ndarray = np.array([CROUCH_POSE.get(j, 0.0) for j in LEG_JOINTS], dtype=np.float64)
CROUCH_LEG.setflags(write=False)

CTRL_HZ = 50
SUBSTEPS = 10
ACTION_SCALE = 0.25
OBS_DIM = 41
ACTION_DIM = 10
GAIT_PERIOD_S = 0.5
DEFAULT_OBS_CLIP = 10.0

COMMANDS: dict[str, tuple[float, float, float]] = {
    "stand": (0.0, 0.0, 0.0),
    "walk": (0.10, 0.0, 0.0),
}


@dataclass(frozen=True)
class GaitTable:
    """Pure-NumPy periodic joint trajectory table (MuJoCo-free deployable sidecar)."""

    period: float
    qpos: np.ndarray

    def __post_init__(self) -> None:
        period = require_real(self.period, "period", gt=0.0)
        raw = np.asarray(self.qpos)
        mixed_bool = isinstance(self.qpos, Sequence) and any(
            (isinstance(row, np.ndarray) and row.dtype == np.bool_)
            or (
                isinstance(row, Sequence)
                and not isinstance(row, str | bytes)
                and any(isinstance(v, bool | np.bool_) for v in row)
            )
            for row in self.qpos
        )
        if (
            mixed_bool
            or raw.dtype.kind not in "iuf"
            or raw.ndim != 2
            or raw.shape[0] < 1
            or raw.shape[1] != len(JOINTS)
            or not np.all(np.isfinite(raw))
        ):
            raise ValueError(
                f"qpos must have finite numeric shape (N, {len(JOINTS)}) with N >= 1, "
                f"got {raw.shape} (dtype={raw.dtype})"
            )
        arr = np.array(raw, dtype=np.float64, copy=True)
        arr.setflags(write=False)
        object.__setattr__(self, "period", period)
        object.__setattr__(self, "qpos", arr)

    def targets(self, t: float) -> dict[str, float]:
        """Return 16-joint logical targets at time t via periodic linear wrap interpolation."""
        n = len(self.qpos)
        phase = (require_real(t, "t") / self.period) % 1.0
        phase = 0.0 if phase >= 1.0 else phase
        k0 = int(math.floor(phase * n)) % n
        alpha = phase * n - math.floor(phase * n)
        k1 = (k0 + 1) % n
        q = (1.0 - alpha) * self.qpos[k0] + alpha * self.qpos[k1]
        return dict(zip(JOINTS, q.tolist(), strict=True))

    @classmethod
    def from_reference(cls, gait: ReferenceGait) -> GaitTable:
        """Build a GaitTable snapshot from a MuJoCo-generated ReferenceGait."""
        return cls(period=gait.spec.period, qpos=gait.qpos)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {"period": self.period, "qpos": self.qpos.tolist()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GaitTable:
        """Deserialize and validate a GaitTable from a dict."""
        if not isinstance(data, Mapping) or not {"period", "qpos"} <= data.keys():
            raise ValueError("GaitTable dict must contain 'period' and 'qpos'")
        return cls(period=data["period"], qpos=data["qpos"])


def build_obs(
    obs: Obs,
    prev_a: np.ndarray,
    t_rel: float,
    cmd: Sequence[float],
    period: float = GAIT_PERIOD_S,
) -> np.ndarray:
    """Build the 41-dim float32 policy observation in logical HAL joint space."""
    prev_a_arr = require_vec(prev_a, ACTION_DIM, "prev_a")
    cmd_arr = require_vec(cmd, 3, "cmd")
    t_val = require_real(t_rel, "t_rel", lo=0.0)
    period_val = require_real(period, "period", gt=0.0)

    if obs.gravity is None or obs.gyro is None:
        raise ValueError("obs.gravity and obs.gyro are required for build_obs")
    proj_g = require_vec(obs.gravity, 3, "obs.gravity")
    gyro = require_vec(obs.gyro, 3, "obs.gyro")
    leg_q = obs.qpos[_LEG_IDX_ARR]
    leg_qd = obs.qvel[_LEG_IDX_ARR]

    phase = (t_val / period_val) % 1.0
    angle = 2.0 * math.pi * phase
    phase_vec = np.array([math.sin(angle), math.cos(angle)], dtype=np.float64)

    out = np.concatenate(
        [proj_g, gyro, leg_q - CROUCH_LEG, leg_qd, prev_a_arr, phase_vec, cmd_arr]
    ).astype(np.float32)
    return out


def make_reference_gaits(model: mujoco.MjModel) -> dict[str, ReferenceGait]:
    """Precompute reference gait trajectories for locomotion commands."""
    from sim.gait import GaitSpec, generate_gait

    # 2 Hz waddle: 526/520 symmetric single-support substeps, -0.0244 m backward open-loop drift
    # (the policy must learn forward progress).
    spec = GaitSpec(
        vx=0.08, period=GAIT_PERIOD_S, step_height=0.008, sway_y=0.0195, double_support=0.15
    )
    return {"walk": generate_gait(model, spec)}


def ref_targets(
    t_rel: float,
    cmd: Sequence[float],
    gaits: Mapping[str, Any],
) -> dict[str, float]:
    """Return 16-joint logical reference targets for a supported command."""
    t_val = require_real(t_rel, "t_rel", lo=0.0)
    cmd_arr = require_vec(cmd, 3, "cmd")

    if np.allclose(cmd_arr, COMMANDS["stand"], atol=1e-6, rtol=0.0):
        return {**dict.fromkeys(JOINTS, 0.0), **CROUCH_POSE}
    if np.allclose(cmd_arr, COMMANDS["walk"], atol=1e-6, rtol=0.0):
        if "walk" not in gaits:
            raise ValueError("Missing 'walk' entry in reference gaits")
        return gaits["walk"].targets(t_val)
    raise ValueError(f"Unknown command: {tuple(cmd_arr.tolist())}")


def base_targets(
    t_rel: float,
    cmd: Sequence[float],
    gaits: Mapping[str, Any],
) -> dict[str, float]:
    """Blend CROUCH_POSE to ref_targets via ramp_factor across all JOINTS."""
    ref = ref_targets(t_rel, cmd, gaits)
    ramp = ramp_factor(t_rel)
    out: dict[str, float] = {}
    for j in JOINTS:
        crouch = CROUCH_POSE.get(j, 0.0)
        out[j] = crouch + ramp * (ref.get(j, crouch) - crouch)
    return out


def apply_residual(base_targets: Mapping[str, float], action: np.ndarray) -> dict[str, float]:
    """Clip 10-dim residual action to [-1, 1], add to leg targets, zero head/antennas."""
    action_arr = np.clip(require_vec(action, ACTION_DIM, "action"), -1.0, 1.0)
    targets = dict.fromkeys(JOINTS, 0.0)
    for joint, delta in zip(LEG_JOINTS, ACTION_SCALE * action_arr, strict=True):
        if joint not in base_targets:
            raise ValueError(f"Missing leg joint in base_targets: {joint!r}")
        targets[joint] = require_real(base_targets[joint], joint) + float(delta)
    return targets


def _require_nonneg_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


@dataclass(frozen=True)
class ObsNoise:
    """Zero-mean Gaussian std per IMU/encoder field (gravity, gyro, qpos, qvel)."""

    gravity: float = 0.0
    gyro: float = 0.0
    qpos: float = 0.0
    qvel: float = 0.0

    def __post_init__(self) -> None:
        for name in ("gravity", "gyro", "qpos", "qvel"):
            val = require_real(getattr(self, name), f"ObsNoise.{name}", lo=0.0)
            object.__setattr__(self, name, val)

    def apply(self, obs: Obs, rng: np.random.Generator) -> Obs:
        """Return `obs` with Gaussian noise in fixed field order; IMU is required.

        Only `gravity`, `gyro`, `qpos`, and `qvel` are perturbed; `t`, `torque`, `root_z`, and
        `trunk_up_z` stay untouched ground truth (`runtime.loop` tilt safety reads `obs.gravity`).
        """
        if obs.gravity is None or obs.gyro is None:
            raise ValueError("obs.gravity and obs.gyro are required for ObsNoise.apply")
        updates: dict[str, np.ndarray] = {}
        for name in ("gravity", "gyro", "qpos", "qvel"):
            sigma = getattr(self, name)
            if sigma != 0.0:
                clean = getattr(obs, name)
                updates[name] = clean + rng.normal(0.0, sigma, size=clean.shape)
        return replace(obs, **updates) if updates else obs


STRESS_NOISE = ObsNoise(
    gravity=0.05, gyro=0.10, qpos=0.03, qvel=0.10
)  # est. MuJoCo Playground (Apache-2.0) / nominal sensor-noise scale; bench-unverified
CAD_HEAD_KG = 0.0766  # est. head mass_kg from make cad (76.55 g), point payload


class Sim2Real:
    """Per-rollout I/O channel: noisy, IMU-lagged observations and lagged actuator commands."""

    def __init__(
        self,
        *,
        imu_delay_ticks: int = 0,
        action_delay_ticks: int = 0,
        noise: ObsNoise | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        imu_ticks = _require_nonneg_int(imu_delay_ticks, "imu_delay_ticks")
        act_ticks = _require_nonneg_int(action_delay_ticks, "action_delay_ticks")
        if noise is not None:
            if not isinstance(noise, ObsNoise):
                raise TypeError(f"noise must be ObsNoise or None, got {type(noise).__name__}")
            if rng is None:
                raise ValueError("rng is required when noise is provided")
        self._noise = noise
        self._rng = rng
        self._imu: deque[Obs] = deque(maxlen=imu_ticks + 1)
        self._act: deque[Any] = deque([None] * act_ticks)

    def observe(self, live: Obs) -> Obs:
        """Sample sensor noise and lag gravity/gyro by `imu_delay_ticks`.

        `t`, `torque`, `root_z`, and `trunk_up_z` remain ground truth so `runtime.loop` tilt
        safety (`check_tilt=True`) sees the perturbed/lagged IMU via `obs.gravity`.
        """
        obs = live if self._noise is None else self._noise.apply(live, self._rng)
        if self._imu.maxlen == 1:
            return obs
        if not self._imu:
            self._imu.extend([obs] * self._imu.maxlen)
        else:
            self._imu.append(obs)
        lag = self._imu[0]
        return obs if lag is obs else replace(obs, gravity=lag.gravity, gyro=lag.gyro)

    def command(self, targets: _T) -> _T | None:
        """Delay commands by `action_delay_ticks`; returns `None` for the initial hold ticks."""
        if not self._act:
            return targets
        self._act.append(targets)
        return self._act.popleft()
