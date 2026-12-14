"""Hardware Abstraction Layer (HAL v0) contract for Open Duck Mini v2.

Controllers consume `Obs` (logical joint space, ordered by JOINTS) and drive the robot via
`step` / `apply_targets`, timing themselves with `Obs.t` and `dt`. Anything MuJoCo-specific
(`model`, `data`, `has_self_collision`, `sim_warnings`, push forces) is sim-only: a hardware
adapter for real servos need not provide it. MuJoCo is imported lazily, so this module (contract,
constants, validators) also imports on a robot computer without MuJoCo.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    import mujoco

JOINTS: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "left_antenna",
    "right_antenna",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
_JOINT_SET: frozenset[str] = frozenset(JOINTS)
HEAD_JOINTS: tuple[str, ...] = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
ANTENNA_JOINTS: frozenset[str] = frozenset({"left_antenna", "right_antenna"})
STS3215_STALL_NM = 1.86
STS3215_MAX_VEL_RAD_S = 5.2  # est. ~50 rpm no-load at 7.4V; pending Slice 4 SysID
MG90S_STALL_NM = 0.20
STALL_NM: dict[str, float] = {
    j: MG90S_STALL_NM if j in ANTENNA_JOINTS else STS3215_STALL_NM for j in JOINTS
}
STALL_ARR: np.ndarray = np.array([STALL_NM[j] for j in JOINTS], dtype=float)
# right_hip_pitch (+Y) and right_antenna mirror left-side axes;
# roll/yaw use right-handed world axes.
DEFAULT_SIGNS: dict[str, float] = {"right_hip_pitch": -1.0, "right_antenna": -1.0}
RAMP_S = 0.5
MIN_UP_Z = 0.7  # uprightness limit: cosine of the trunk tilt angle
# Symmetric logical pose in HAL space (SimHAL handles right_hip_pitch sign flip).
CROUCH_POSE: dict[str, float] = {
    "left_hip_pitch": -0.35,
    "right_hip_pitch": -0.35,
    "left_knee": 0.70,
    "right_knee": 0.70,
    "left_ankle": -0.35,
    "right_ankle": -0.35,
}


def ramp_factor(t: float) -> float:
    """Linearly ramp from 0.0 to 1.0 over [0, RAMP_S]."""
    return min(1.0, max(0.0, t) / RAMP_S)


def is_real(value: object) -> bool:
    """Return True for real numbers, excluding bool and np.bool_."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool | np.bool_)


def require_real(
    value: object,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    gt: float | None = None,
) -> float:
    """Return `value` as a finite float; `lo`/`hi` are inclusive bounds, `gt` is exclusive.

    Raises ValueError naming `name` for bools, non-reals, NaN/inf, overflow and bound violations.
    """
    try:
        out = float(value) if is_real(value) else float("nan")
    except OverflowError:
        out = float("nan")
    if (
        not isfinite(out)
        or (lo is not None and out < lo)
        or (hi is not None and out > hi)
        or (gt is not None and out <= gt)
    ):
        limits = ((">=", lo), ("<=", hi), (">", gt))
        bounds = "".join(f" and {op} {v}" for op, v in limits if v is not None)
        raise ValueError(f"{name} must be a finite real number{bounds}: {value!r}")
    return out


def require_vec(values: object, length: int, name: str) -> np.ndarray:
    """Return `values` as a new finite float64 array of shape (length,).

    Raises ValueError naming `name` for bools, non-numeric dtypes, wrong shape or NaN/inf.
    """
    raw = np.asarray(values)
    # numpy silently promotes a bool mixed into a float list, so lists are checked per element.
    mixed_bool = isinstance(values, list | tuple) and any(
        isinstance(v, bool | np.bool_) for v in values
    )
    if mixed_bool or raw.dtype.kind not in "iuf" or raw.shape != (length,):
        raise ValueError(f"{name} must be {length} finite numbers: {values!r}")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} must be {length} finite numbers: {values!r}")
    return raw.astype(np.float64)


def is_tilted(gravity: np.ndarray) -> bool:
    """Return True if body-frame projected gravity shows the trunk past the uprightness limit."""
    g = require_vec(gravity, 3, "gravity")
    return bool(float(-g[2]) < MIN_UP_Z)


@dataclass(frozen=True)
class Calibration:
    """Validated per-joint sign and offset arrays ordered by JOINTS."""

    signs: np.ndarray
    offsets: np.ndarray

    @classmethod
    def from_overrides(
        cls,
        signs: Mapping[str, float] | None = None,
        offsets: Mapping[str, float] | None = None,
    ) -> Calibration:
        """Merge sign overrides onto DEFAULT_SIGNS and validate everything once."""
        sign_map = {**DEFAULT_SIGNS, **(signs or {})}
        offset_map = dict(offsets or {})
        unknown = (sign_map.keys() | offset_map.keys()) - set(JOINTS)
        if unknown:
            raise ValueError(f"Unknown joint(s) in calibration: {sorted(unknown)}")
        bad_signs = {k: v for k, v in sign_map.items() if not is_real(v) or abs(v) != 1.0}
        if bad_signs:
            raise ValueError(f"Calibration signs must be +-1: {bad_signs}")
        bad_offsets = {k: v for k, v in offset_map.items() if not is_real(v) or not isfinite(v)}
        if bad_offsets:
            raise ValueError(f"Calibration offsets must be finite real numbers: {bad_offsets}")
        return cls(
            signs=np.array([sign_map.get(n, 1.0) for n in JOINTS], dtype=float),
            offsets=np.array([offset_map.get(n, 0.0) for n in JOINTS], dtype=float),
        )


def pack_joints(values: dict[str, float], label: str = "Targets") -> np.ndarray:
    """Validate full finite 16-joint dict and pack into a JOINTS-ordered float array."""
    if values.keys() != _JOINT_SET:
        missing = sorted(_JOINT_SET - values.keys())
        extra = sorted(values.keys() - _JOINT_SET)
        raise ValueError(f"{label} mismatch: missing={missing}, extra={extra}")
    vec = np.array([values[n] for n in JOINTS], dtype=float)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{label} values must be finite")
    return vec


@dataclass(frozen=True)
class Obs:
    """Portable logical-space state snapshot; joint arrays are ordered by JOINTS.

    `gravity` (unit vector) and `gyro` (rad/s) are body-frame IMU readings. `root_z` is None
    where trunk height is unobservable (hardware).
    """

    t: float
    qpos: np.ndarray
    qvel: np.ndarray
    torque: np.ndarray
    root_z: float | None
    trunk_up_z: float
    gravity: np.ndarray | None = None
    gyro: np.ndarray | None = None


class SimHAL:
    """Name-based MuJoCo backend enforcing joint ordering, signs, offsets, and limits.

    Portable contract: `JOINTS`, `Obs`, `dt`, `joint_limits`, `read_obs`, `apply_targets`,
    `step`, `apply_torques`, `step_torque`. Sim-only extras: `model`/`data` (viewer, tooling),
    `has_self_collision`, `sim_warnings`, and the `push_xy` argument of `step`/`step_torque`.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        signs: dict[str, float] | None = None,
        offsets: dict[str, float] | None = None,
    ) -> None:
        import mujoco

        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)

        self.base_id = model.body("base").id
        if (
            model.body_jntnum[self.base_id] < 1
            or model.jnt_type[model.body_jntadr[self.base_id]] != mujoco.mjtJoint.mjJNT_FREE
        ):
            raise ValueError("Model base body must have a freejoint")

        self.act_ids = [model.actuator(n).id for n in JOINTS]
        bias = model.actuator_biastype[self.act_ids]
        if np.all(bias == mujoco.mjtBias.mjBIAS_AFFINE):
            self.mode: Literal["motor", "position"] = "position"
        elif np.all(bias == mujoco.mjtBias.mjBIAS_NONE):
            if not np.all(model.actuator_ctrllimited[self.act_ids]):
                raise ValueError("Mode A motor actuators must be ctrl-limited")
            self.mode = "motor"
        else:
            raise ValueError(
                "SimHAL requires uniform Mode A (motor) or Mode B (position) actuators"
            )

        self.qpos_adr = [model.jnt_qposadr[model.joint(n).id] for n in JOINTS]
        self.dof_adr = [model.jnt_dofadr[model.joint(n).id] for n in JOINTS]
        self.trunk_id = model.body("trunk_assembly").id
        self.floor_id = model.body("floor").id
        self.index = {n: i for i, n in enumerate(JOINTS)}

        calibration = Calibration.from_overrides(signs, offsets)
        self.signs = calibration.signs
        self.offsets = calibration.offsets

    @property
    def dt(self) -> float:
        """Control/physics step in seconds (one `step` advances `Obs.t` by this)."""
        return float(self.model.opt.timestep)

    def joint_limits(self, name: str) -> tuple[float, float]:
        """Return logical (min, max) position bounds for one joint."""
        i = self.index[name]
        aid = self.act_ids[i]
        raw = (
            self.model.actuator_ctrlrange[aid]
            if self.mode == "position" and self.model.actuator_ctrllimited[aid]
            else self.model.jnt_range[self.model.joint(name).id]
        )
        a, b = (raw - self.offsets[i]) * self.signs[i]
        return float(min(a, b)), float(max(a, b))

    def read_qpos(self) -> np.ndarray:
        """Read logical-space joint positions ordered by JOINTS."""
        return (self.data.qpos[self.qpos_adr] - self.offsets) * self.signs

    def set_qpos(self, qpos: np.ndarray) -> None:
        """Write logical-space joint positions (JOINTS order) into data.qpos."""
        self.data.qpos[self.qpos_adr] = np.asarray(qpos, dtype=float) * self.signs + self.offsets

    def read_obs(self) -> Obs:
        """Read logical-space state ordered by JOINTS."""
        import mujoco

        mat = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, self.data.qpos[3:7])
        return Obs(
            t=float(self.data.time),
            qpos=self.read_qpos(),
            qvel=self.data.qvel[self.dof_adr] * self.signs,
            torque=self.data.actuator_force[self.act_ids] * self.signs,
            root_z=float(self.data.xpos[self.base_id, 2]),
            trunk_up_z=float(self.data.xmat[self.trunk_id, 8]),
            gravity=mat.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64),
            gyro=self.data.qvel[3:6].copy(),
        )

    def _write_ctrl(self, raw: np.ndarray) -> None:
        limited = self.model.actuator_ctrllimited[self.act_ids].astype(bool)
        if limited.any():
            cr = self.model.actuator_ctrlrange[self.act_ids]
            raw[limited] = np.clip(raw[limited], cr[limited, 0], cr[limited, 1])
        self.data.ctrl[self.act_ids] = raw

    def _advance(self, push_xy: tuple[float, float] | None) -> Obs:
        if push_xy is not None:
            self.data.xfrc_applied[self.trunk_id, :2] = push_xy
        import mujoco

        mujoco.mj_step(self.model, self.data)
        return self.read_obs()

    def apply_targets(self, targets: dict[str, float]) -> None:
        """Validate Mode B targets, apply sign/offset, clip ctrlrange, and write."""
        if self.mode != "position":
            raise ValueError("apply_targets requires Mode B position actuators")
        self._write_ctrl(pack_joints(targets, "Targets") * self.signs + self.offsets)

    def apply_torques(self, torques: dict[str, float]) -> None:
        """Validate Mode A torques, apply sign (no offsets), clip ctrlrange, and write."""
        if self.mode != "motor":
            raise ValueError("apply_torques requires Mode A motor actuators")
        self._write_ctrl(pack_joints(torques, "Torques") * self.signs)

    def step(
        self, targets: dict[str, float], push_xy: tuple[float, float] | None = None
    ) -> Obs:
        """Apply Mode B targets and optional trunk push, step once, and return Obs."""
        self.apply_targets(targets)
        return self._advance(push_xy)

    def step_torque(
        self, torques: dict[str, float], push_xy: tuple[float, float] | None = None
    ) -> Obs:
        """Apply Mode A torques and optional trunk push, step once, and return Obs."""
        self.apply_torques(torques)
        return self._advance(push_xy)

    def has_self_collision(self) -> bool:
        """Return True if any active contact pair excludes the floor."""
        if not self.data.ncon:
            return False
        bodies = self.model.geom_bodyid[self.data.contact.geom]
        return bool((bodies != self.floor_id).all(axis=1).any())

    def sim_warnings(self) -> dict[str, int]:
        """Return nonzero MuJoCo warning counts keyed by name (e.g. "BADQPOS"); {} if clean.

        Sim-only diagnostic: a hardware HAL would report its own faults instead.
        """
        import mujoco

        return {
            w.name.removeprefix("mjWARN_"): int(self.data.warning[w.value].number)
            for w in mujoco.mjtWarning.__members__.values()
            if w != mujoco.mjtWarning.mjNWARNING and self.data.warning[w.value].number
        }
