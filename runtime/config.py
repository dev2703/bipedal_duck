# SPDX-License-Identifier: Apache-2.0
"""Per-robot hardware calibration, servo ID mapping, and joint limits (no MuJoCo)."""

from __future__ import annotations

import json
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from electronics.spec import RAILS
from sim.hal import ANTENNA_JOINTS, DEFAULT_SIGNS, JOINTS, Calibration, require_real

STS_JOINTS: tuple[str, ...] = tuple(j for j in JOINTS if j not in ANTENNA_JOINTS)
_STS_JOINT_SET: frozenset[str] = frozenset(STS_JOINTS)
_JOINT_SET: frozenset[str] = frozenset(JOINTS)

DEFAULT_SERVO_IDS: dict[str, int] = {
    "left_hip_yaw": 20,
    "left_hip_roll": 21,
    "left_hip_pitch": 22,
    "left_knee": 23,
    "left_ankle": 24,
    "neck_pitch": 30,
    "head_pitch": 31,
    "head_yaw": 32,
    "head_roll": 33,
    "right_hip_yaw": 10,
    "right_hip_roll": 11,
    "right_hip_pitch": 12,
    "right_knee": 13,
    "right_ankle": 14,
}
DEFAULT_CENTRE_TICK = 2048  # est. mid-range until bench calibration
MIN_TICK = 0
MAX_TICK = 4095
MIN_SERVO_ID = 1
MAX_SERVO_ID = 253

# Logical-space mechanical bounds matching Open Duck Mini v2 (`SimHAL.joint_limits`).
DEFAULT_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "left_hip_yaw": (-0.523599, 0.523599),
    "left_hip_roll": (-0.436332, 0.436332),
    "left_hip_pitch": (-1.22173, 0.523599),
    "left_knee": (-1.5708, 1.5708),
    "left_ankle": (-1.5708, 1.5708),
    "neck_pitch": (-0.349066, 1.13446),
    "head_pitch": (-0.785398, 0.785398),
    "head_yaw": (-2.79253, 2.79253),
    "head_roll": (-0.523599, 0.523599),
    "left_antenna": (-1.5708, 1.5708),
    "right_antenna": (-1.5708, 1.5708),
    "right_hip_yaw": (-0.523599, 0.523599),
    "right_hip_roll": (-0.436332, 0.436332),
    "right_hip_pitch": (-1.22173, 0.523599),
    "right_knee": (-1.5708, 1.5708),
    "right_ankle": (-1.5708, 1.5708),
}


def _require_int(value: object, name: str, lo: int, hi: int) -> int:
    """Validate an integer in [lo, hi], rejecting bools and floats."""
    if (
        not isinstance(value, numbers.Integral)
        or isinstance(value, bool | np.bool_)
        or not (lo <= int(value) <= hi)
    ):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]: {value!r}")
    return int(value)


def _contains_bool(obj: object) -> bool:
    """Recursively detect Python or NumPy booleans inside nested sequences."""
    if isinstance(obj, bool | np.bool_):
        return True
    if isinstance(obj, list | tuple):
        return any(_contains_bool(item) for item in obj)
    return False


def _validate_rot3(mat: object) -> np.ndarray:
    """Validate a right-handed 3x3 rotation matrix and return a read-only float64 copy."""
    if _contains_bool(mat):
        raise ValueError(f"imu_to_robot must be a 3x3 rotation matrix: {mat!r}")
    raw = np.asarray(mat)
    if raw.dtype.kind not in "iuf" or raw.shape != (3, 3):
        raise ValueError(f"imu_to_robot must be a 3x3 numeric matrix: {mat!r}")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError("imu_to_robot entries must be finite")
    if float(np.max(np.abs(arr.T @ arr - np.eye(3)))) >= 1e-4:
        raise ValueError("imu_to_robot must be orthonormal (||R.T @ R - I||_inf < 1e-4)")
    if float(np.linalg.det(arr)) <= 0.999:
        raise ValueError("imu_to_robot must be right-handed (det > 0.999)")
    arr.setflags(write=False)
    return arr


def _validate_servos(servos: object) -> dict[str, tuple[int, int]]:
    if not isinstance(servos, Mapping):
        raise ValueError("servos must be a mapping of joint -> (servo_id, centre_tick)")
    if servos.keys() != _STS_JOINT_SET:
        missing = sorted(_STS_JOINT_SET - servos.keys())
        extra = sorted(servos.keys() - _STS_JOINT_SET)
        raise ValueError(f"servos joint mismatch: missing={missing}, extra={extra}")
    out: dict[str, tuple[int, int]] = {}
    seen_ids: dict[int, str] = {}
    for joint in STS_JOINTS:
        entry = servos[joint]
        if isinstance(entry, str | bytes) or not isinstance(entry, tuple | list) or len(entry) != 2:
            raise ValueError(f"servos[{joint!r}] must be a (servo_id, centre_tick) pair: {entry!r}")
        sid = _require_int(entry[0], f"servos[{joint!r}][0]", MIN_SERVO_ID, MAX_SERVO_ID)
        tick = _require_int(entry[1], f"servos[{joint!r}][1]", MIN_TICK, MAX_TICK)
        if sid in seen_ids:
            raise ValueError(f"Duplicate servo ID {sid} for {seen_ids[sid]!r} and {joint!r}")
        seen_ids[sid] = joint
        out[joint] = (sid, tick)
    return out


def _validate_limits(limits: object) -> dict[str, tuple[float, float]]:
    if not isinstance(limits, Mapping):
        raise ValueError("limits must be a mapping of joint -> (lo, hi)")
    if limits.keys() != _JOINT_SET:
        missing = sorted(_JOINT_SET - limits.keys())
        extra = sorted(limits.keys() - _JOINT_SET)
        raise ValueError(f"limits joint mismatch: missing={missing}, extra={extra}")
    out: dict[str, tuple[float, float]] = {}
    for joint in JOINTS:
        pair = limits[joint]
        if isinstance(pair, str | bytes) or not isinstance(pair, tuple | list) or len(pair) != 2:
            raise ValueError(f"limits[{joint!r}] must be a (lo, hi) pair: {pair!r}")
        lo = require_real(pair[0], f"limits[{joint!r}][0]")
        hi = require_real(pair[1], f"limits[{joint!r}][1]")
        if lo >= hi:
            raise ValueError(f"limits[{joint!r}] requires lo < hi: ({lo}, {hi})")
        out[joint] = (lo, hi)
    return out


@dataclass(frozen=True)
class RobotConfig:
    """Validated per-robot hardware calibration, IMU mount frame, and joint limits."""

    sku: str
    servos: dict[str, tuple[int, int]]
    signs: dict[str, float]
    imu_to_robot: np.ndarray
    limits: dict[str, tuple[float, float]]

    def __post_init__(self) -> None:
        if not isinstance(self.sku, str) or self.sku not in RAILS:
            raise ValueError(f"sku must be one of {tuple(RAILS)}: {self.sku!r}")
        if not isinstance(self.signs, Mapping):
            raise ValueError("signs must be a mapping of joint -> +-1.0")
        cal = Calibration.from_overrides(self.signs)
        normalized_signs = {j: float(cal.signs[i]) for i, j in enumerate(JOINTS)}
        object.__setattr__(self, "servos", _validate_servos(self.servos))
        object.__setattr__(self, "signs", normalized_signs)
        object.__setattr__(self, "imu_to_robot", _validate_rot3(self.imu_to_robot))
        object.__setattr__(self, "limits", _validate_limits(self.limits))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RobotConfig):
            return NotImplemented
        return (
            self.sku == other.sku
            and self.servos == other.servos
            and self.signs == other.signs
            and self.limits == other.limits
            and np.array_equal(self.imu_to_robot, other.imu_to_robot)
        )

    @classmethod
    def default(cls, sku: str = "base") -> RobotConfig:
        """Build a default config with canonical IDs (docs/WIRING.md) and est. centre tick 2048."""
        return cls(
            sku=sku,
            servos={j: (DEFAULT_SERVO_IDS[j], DEFAULT_CENTRE_TICK) for j in STS_JOINTS},
            signs={j: DEFAULT_SIGNS.get(j, 1.0) for j in JOINTS},
            imu_to_robot=np.eye(3, dtype=np.float64),
            limits=dict(DEFAULT_JOINT_LIMITS),
        )

    def save(self, path: str | Path) -> None:
        """Serialize configuration to a UTF-8 JSON file."""
        payload = {
            "sku": self.sku,
            "servos": {j: [sid, tick] for j, (sid, tick) in self.servos.items()},
            "signs": dict(self.signs),
            "imu_to_robot": self.imu_to_robot.tolist(),
            "limits": {j: [lo, hi] for j, (lo, hi) in self.limits.items()},
        }
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> RobotConfig:
        """Load and validate configuration from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = {"sku", "servos", "signs", "imu_to_robot", "limits"}
        if not isinstance(data, dict) or data.keys() != expected:
            raise ValueError(f"Config JSON must contain exact keys {sorted(expected)}")
        return cls(
            sku=data["sku"],
            servos=data["servos"],
            signs=data["signs"],
            imu_to_robot=data["imu_to_robot"],
            limits=data["limits"],
        )
