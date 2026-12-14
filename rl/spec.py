"""Frozen RL observation, command, and residual action contract."""

import math
from collections.abc import Mapping, Sequence

import mujoco
import numpy as np

from sim.duck import CROUCH_POSE
from sim.gait import GaitSpec, ReferenceGait, generate_gait
from sim.hal import JOINTS, SimHAL, is_real
from sim.lqr import ramp_factor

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


def _validate_real(value: object, name: str) -> float:
    """Validate that value is a finite non-bool real scalar and return float."""
    if not is_real(value) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real number: {value!r}")
    return float(value)


def _validate_vec(values: object, length: int, name: str) -> np.ndarray:
    """Validate a 1D numeric non-bool finite vector of expected length."""
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a numeric vector, got dtype={raw.dtype}")
    arr = raw.astype(np.float64, copy=False)
    if arr.shape != (length,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must have shape ({length},) with finite values, got {arr.shape}")
    return arr


def imu(hal: SimHAL) -> tuple[np.ndarray, np.ndarray]:
    """Return sim-only (projected_gravity, body_local_gyro) from the base freejoint."""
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
    prev_a_arr = _validate_vec(prev_a, ACTION_DIM, "prev_a")
    cmd_arr = _validate_vec(cmd, 3, "cmd")
    t_val = _validate_real(t_rel, "t_rel")
    if t_val < 0.0:
        raise ValueError(f"t_rel must be >= 0: {t_val!r}")
    period_val = _validate_real(period, "period")
    if period_val <= 0.0:
        raise ValueError(f"period must be > 0: {period_val!r}")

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
    # 2 Hz waddle: 526/520 symmetric single-support substeps, -0.0244 m backward open-loop drift
    # (the policy must learn forward progress).
    spec = GaitSpec(
        vx=0.08, period=GAIT_PERIOD_S, step_height=0.008, sway_y=0.0195, double_support=0.15
    )
    return {"walk": generate_gait(model, spec)}


def ref_targets(
    t_rel: float,
    cmd: Sequence[float],
    gaits: Mapping[str, ReferenceGait],
) -> dict[str, float]:
    """Return 16-joint logical reference targets for a supported command."""
    t_val = _validate_real(t_rel, "t_rel")
    if t_val < 0.0:
        raise ValueError(f"t_rel must be >= 0: {t_val!r}")
    cmd_arr = _validate_vec(cmd, 3, "cmd")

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
    gaits: Mapping[str, ReferenceGait],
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
    action_arr = np.clip(_validate_vec(action, ACTION_DIM, "action"), -1.0, 1.0)
    targets = dict.fromkeys(JOINTS, 0.0)
    for joint, delta in zip(LEG_JOINTS, ACTION_SCALE * action_arr, strict=True):
        if joint not in base_targets:
            raise ValueError(f"Missing leg joint in base_targets: {joint!r}")
        targets[joint] = _validate_real(base_targets[joint], joint) + float(delta)
    return targets
