"""Pure-NumPy joint-space PID controller for Mode A torque control."""

import math

import numpy as np

from sim.hal import JOINTS, Obs, pack_joints


def _check_nonneg(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0: {value!r}")
    return float(value)


class JointPID:
    """Joint-space PID with derivative-on-measurement and symmetric anti-windup."""

    def __init__(
        self, kp: float, ki: float = 0.0, kd: float = 0.0, i_limit: float = 0.2
    ) -> None:
        self.kp = _check_nonneg(kp, "kp")
        self.ki = _check_nonneg(ki, "ki")
        self.kd = _check_nonneg(kd, "kd")
        self.i_limit = _check_nonneg(i_limit, "i_limit")
        if self.ki > 0.0 and self.i_limit == 0.0:
            raise ValueError(
                "i_limit must be > 0 when ki > 0 (integral would be silently disabled)"
            )
        self.integral = np.zeros(len(JOINTS), dtype=float)

    def reset(self) -> None:
        """Zero accumulated integral error."""
        self.integral.fill(0.0)

    def __call__(self, targets: dict[str, float], obs: Obs, dt: float) -> dict[str, float]:
        """Compute Mode A logical torque commands ordered by JOINTS."""
        if isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0:
            raise ValueError(f"dt must be finite and > 0: {dt!r}")
        q_des = pack_joints(targets)

        err = q_des - obs.qpos
        if self.ki > 0.0:
            self.integral = np.clip(self.integral + err * dt, -self.i_limit, self.i_limit)
        tau = self.kp * err + self.ki * self.integral - self.kd * obs.qvel
        return dict(zip(JOINTS, tau.tolist(), strict=True))
