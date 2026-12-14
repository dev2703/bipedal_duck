"""Frozen RL observation, command, and residual action contract."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from sim.hal import CROUCH_POSE, JOINTS, ramp_factor, require_real, require_vec

if TYPE_CHECKING:
    import mujoco

    from sim.gait import ReferenceGait
    from sim.hal import SimHAL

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


def imu(hal: SimHAL) -> tuple[np.ndarray, np.ndarray]:
    """Return sim-only (projected_gravity, body_local_gyro) from the base freejoint."""
    import mujoco

    mat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, hal.data.qpos[3:7])
    proj_g = mat.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    gyro = hal.data.qvel[3:6].copy()
    return proj_g, gyro


def build_obs(
    hal: SimHAL,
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

    obs = hal.read_obs()
    leg_q = obs.qpos[_LEG_IDX_ARR]
    leg_qd = obs.qvel[_LEG_IDX_ARR]
    proj_g, gyro = imu(hal)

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
