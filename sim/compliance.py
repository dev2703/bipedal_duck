"""Standing compliance: Mode A CoM impedance (torque) vs. Mode B admittance (position)."""

import math
import numbers
from collections import deque

import mujoco
import numpy as np

from sim.hal import (
    ANTENNA_JOINTS,
    HEAD_JOINTS,
    JOINTS,
    STALL_ARR,
    STS3215_STALL_NM,
    Obs,
    SimHAL,
    pack_joints,
)
from sim.lqr import com_balance_jacobian, foot_mid, ramp_factor, settle
from sim.rollout import Controller, Push

LEG_JOINTS: tuple[str, ...] = tuple(
    j for j in JOINTS if j not in HEAD_JOINTS and j not in ANTENNA_JOINTS
)
_LEG_SET: frozenset[str] = frozenset(LEG_JOINTS)
SUSTAINED_PUSH: tuple[Push, ...] = (Push(3.0, 1.0, (1.5, 0.0)),)


def _check(value: float, name: str, *, positive: bool) -> float:
    """Return value as float if it is a finite non-bool real that is > 0 (or >= 0)."""
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, bool | np.bool_)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(f"{name} must be finite and {'> 0' if positive else '>= 0'}: {value!r}")
    return float(value)


class ModeAImpedance:
    """Mode A virtual spring-damper on the foot-relative CoM plus a soft joint posture.

    The CoM wrench is mapped through the live CoM Jacobian (`J^T f`) on top of the settled
    gravity feed-forward, so the body yields to a push instead of rigidly holding posture.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        k_com_scale: float = 2.5,
        zeta: float = 0.8,
        k_q: float = 12.0,
        d_q: float = 0.6,
    ) -> None:
        k_com_scale = _check(k_com_scale, "k_com_scale", positive=True)
        zeta = _check(zeta, "zeta", positive=True)
        self.k_q = _check(k_q, "k_q", positive=False)
        self.d_q = _check(d_q, "d_q", positive=False)
        eq = settle(model, expected_mode="motor")
        self.model = model
        self.ctrl0 = eq.data.ctrl.copy()
        self.lf_id = model.body("left_foot").id
        self.rf_id = model.body("right_foot").id
        total_mass = float(model.body_mass.sum())
        com0 = eq.data.subtree_com[eq.base_id].copy()
        self.com_rel0 = com0[:2] - foot_mid(eq.data, self.lf_id, self.rf_id)
        g = abs(float(model.opt.gravity[2]))
        self.k_c = k_com_scale * (total_mass * g / float(com0[2]))
        self.d_c = 2.0 * zeta * math.sqrt(self.k_c * total_mass)
        self.posture_scale = STALL_ARR / STS3215_STALL_NM

    def compute(self, hal: SimHAL, targets: dict[str, float], t: float) -> dict[str, float]:
        """Compute Mode A logical torque commands: gravity FF + CoM impedance + soft posture."""
        if hal.model is not self.model:
            raise ValueError("SimHAL model does not match ModeAImpedance model")
        jac_bal = com_balance_jacobian(self.model, hal.data, hal.base_id, self.lf_id, self.rf_id)
        com_rel = hal.data.subtree_com[hal.base_id, :2] - foot_mid(hal.data, self.lf_id, self.rf_id)
        e_com = self.com_rel0 - com_rel
        ramp = ramp_factor(t)
        f_com = self.k_c * e_com - self.d_c * (jac_bal @ hal.data.qvel)
        tau_com = (jac_bal[:, hal.dof_adr].T @ f_com) * hal.signs
        tau_ff = (self.ctrl0[hal.act_ids] * hal.signs) * ramp
        obs = hal.read_obs()
        tau_posture = self.posture_scale * (
            self.k_q * (pack_joints(targets) - obs.qpos) - self.d_q * obs.qvel
        )
        return dict(zip(JOINTS, (tau_ff + tau_com + tau_posture).tolist(), strict=True))

    def bind(self, hal: SimHAL) -> Controller:
        """Bind this impedance policy to a matching Mode A SimHAL rollout controller."""
        if hal.model is not self.model:
            raise ValueError("SimHAL model does not match ModeAImpedance model")
        return lambda targets, obs, _dt: self.compute(hal, targets, obs.t)


class ModeBAdmittance:
    """Mode B admittance: measured leg torque deviations shift position targets.

    Each joint integrates `m_a*dd + b_a*d' + k_a*d = -(tau_meas - tau_nom)` (leg joints only),
    so the servo's stiff position loop yields to external load. `delay_steps` models bus lag on
    the torque read-back only; `delta` is clipped to `+-max_delta` rad with outward velocity zeroed.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        m_a: float = 0.08,
        b_a: float = 0.8,
        k_a: float = 4.0,
        max_delta: float = 0.25,
        delay_steps: int = 0,
    ) -> None:
        self.m_a = _check(m_a, "m_a", positive=True)
        self.b_a = _check(b_a, "b_a", positive=False)
        self.k_a = _check(k_a, "k_a", positive=True)
        self.max_delta = _check(max_delta, "max_delta", positive=True)
        if (
            not isinstance(delay_steps, numbers.Integral)
            or isinstance(delay_steps, bool | np.bool_)
            or delay_steps < 0
        ):
            raise ValueError(f"delay_steps must be an int >= 0: {delay_steps!r}")
        steps = int(delay_steps)
        eq = settle(model, expected_mode="position")
        self.tau_nom = eq.read_obs().torque.copy()
        self.dt = eq.dt
        self.delay_steps = steps
        self.delay_ms = steps * eq.dt * 1000.0
        self.leg_mask = np.array([j in _LEG_SET for j in JOINTS], dtype=float)
        self.delta = np.zeros(len(JOINTS))
        self.delta_vel = np.zeros(len(JOINTS))
        self._buf: deque[np.ndarray] = deque(maxlen=steps + 1)

    def reset(self) -> None:
        """Zero the admittance state and drop buffered torque readings."""
        self.delta.fill(0.0)
        self.delta_vel.fill(0.0)
        self._buf.clear()

    def __call__(self, targets: dict[str, float], obs: Obs, dt: float) -> dict[str, float]:
        """Compute Mode B logical position targets shifted by the admittance state."""
        dt = _check(dt, "dt", positive=True)
        q_des = pack_joints(targets)
        ramp = ramp_factor(obs.t)
        self._buf.append(obs.torque.copy())
        tau_ref = self.tau_nom * ramp
        tau_meas = self._buf[0] if len(self._buf) > self.delay_steps else tau_ref
        tau_err = -(tau_meas - tau_ref) * self.leg_mask
        acc = (tau_err - self.b_a * self.delta_vel - self.k_a * self.delta) / self.m_a
        self.delta_vel += acc * dt
        next_delta = self.delta + self.delta_vel * dt
        clipped = np.clip(next_delta, -self.max_delta, self.max_delta)
        outward = ((next_delta > self.max_delta) & (self.delta_vel > 0.0)) | (
            (next_delta < -self.max_delta) & (self.delta_vel < 0.0)
        )
        self.delta_vel = np.where(outward, 0.0, self.delta_vel)
        self.delta = clipped
        return dict(zip(JOINTS, (q_des + self.delta).tolist(), strict=True))
