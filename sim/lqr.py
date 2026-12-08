"""Whole-body CoM-Jacobian LQR standing balance controller for Mode A motors."""

from collections.abc import Callable
from typing import Literal

import mujoco
import numpy as np

from sim.duck import INIT_Z, RAMP_S, standing_targets
from sim.hal import (
    ANTENNA_JOINTS,
    HEAD_JOINTS,
    JOINTS,
    STALL_ARR,
    Obs,
    SimHAL,
    pack_joints,
)
from sim.pid import JointPID

SETTLE_S = 2.0
FD_EPS = 1e-6
STRONG_PUSH_N = 6.5

W_COM_POS = 800.0
W_COM_VEL = 60.0
W_BASE_Z = 5.0
W_BASE_ORI = 200.0
W_BASE_YAW = 2.0
W_BASE_VEL_LIN = 5.0
W_BASE_VEL_ORI = 25.0
W_JOINT_POS = 12.0
W_JOINT_VEL = 2.0
W_ANTENNA_POS = 1.0
W_ANTENNA_VEL = 0.02
R_SCALE = 0.25


def solve_dare(
    a: np.ndarray,
    b: np.ndarray,
    q: np.ndarray,
    r: np.ndarray,
    max_iter: int = 60,
    tol: float = 1e-10,
) -> np.ndarray:
    """Solve discrete-time algebraic Riccati equation via doubling (SDA)."""
    if a.ndim != 2 or b.ndim != 2 or q.ndim != 2 or r.ndim != 2:
        raise ValueError("DARE inputs must be 2D matrices")
    n, m = b.shape
    if n == 0 or m == 0 or a.shape != (n, n) or q.shape != (n, n) or r.shape != (m, m):
        raise ValueError(
            f"Incompatible DARE shapes: A={a.shape} B={b.shape} Q={q.shape} R={r.shape}"
        )
    if not all(np.all(np.isfinite(mat)) for mat in (a, b, q, r)):
        raise ValueError("DARE matrices must be finite")

    ak = np.array(a, dtype=float, copy=True)
    gk = b @ np.linalg.solve(r, b.T)
    hk = np.array(q, dtype=float, copy=True)
    eye = np.eye(n)
    for _ in range(max_iter):
        m_mat = eye + gk @ hk
        m_inv_ak = np.linalg.solve(m_mat, ak)
        ak_next = ak @ m_inv_ak
        gk_next = gk + ak @ np.linalg.solve(m_mat, gk @ ak.T)
        gk_next = 0.5 * (gk_next + gk_next.T)
        hk_next = hk + ak.T @ hk @ m_inv_ak
        hk_next = 0.5 * (hk_next + hk_next.T)
        if not np.all(np.isfinite(hk_next)):
            raise ValueError("DARE solver diverged")
        if np.max(np.abs(hk_next - hk)) < tol * max(1.0, float(np.max(np.abs(hk_next)))):
            return hk_next
        ak, gk, hk = ak_next, gk_next, hk_next
    raise ValueError("DARE solver did not converge")


def ramp_factor(t: float) -> float:
    """Linearly ramp from 0.0 to 1.0 over [0, RAMP_S]."""
    return min(1.0, max(0.0, t) / RAMP_S)


def foot_mid(data: mujoco.MjData, lf_id: int, rf_id: int) -> np.ndarray:
    """Return the XY midpoint between the left and right feet."""
    return 0.5 * (data.xpos[lf_id, :2] + data.xpos[rf_id, :2])


def com_balance_jacobian(
    model: mujoco.MjModel, data: mujoco.MjData, base_id: int, lf_id: int, rf_id: int
) -> np.ndarray:
    """Return the 2 x nv XY CoM Jacobian relative to the foot midpoint."""
    nv = model.nv
    jac_com, jac_lf, jac_rf = np.zeros((3, nv)), np.zeros((3, nv)), np.zeros((3, nv))
    mujoco.mj_jacSubtreeCom(model, data, jac_com, base_id)
    mujoco.mj_jacBody(model, data, jac_lf, None, lf_id)
    mujoco.mj_jacBody(model, data, jac_rf, None, rf_id)
    return jac_com[:2] - 0.5 * (jac_lf[:2] + jac_rf[:2])


def settle(
    model: mujoco.MjModel, expected_mode: Literal["motor", "position"] | None = None
) -> SimHAL:
    """Return a SimHAL held at the crouched equilibrium (zero velocity) after SETTLE_S."""
    if expected_mode not in (None, "motor", "position"):
        raise ValueError(f"Unsupported expected_mode: {expected_mode!r}")
    eq = SimHAL(model)
    if expected_mode is not None and eq.mode != expected_mode:
        label = "A (motor)" if expected_mode == "motor" else "B (position)"
        raise ValueError(f"Requires Mode {label} model, got {eq.mode!r}")
    dt = eq.dt
    obs = eq.read_obs()
    static_tgt = standing_targets(1.0, head_override=dict.fromkeys(HEAD_JOINTS, 0.0))
    if eq.mode == "motor":
        pid = JointPID(15.0, 15.0, 0.6)
        for _ in range(int(SETTLE_S / dt)):
            obs = eq.step_torque(pid(static_tgt, obs, dt))
    else:
        for _ in range(int(SETTLE_S / dt)):
            obs = eq.step(static_tgt)
    eq.data.qvel[:] = 0.0
    mujoco.mj_forward(model, eq.data)
    return eq


class StandingLQR:
    """Foot-relative CoM-Jacobian LQR linearized around crouched equilibrium."""

    def __init__(self, model: mujoco.MjModel) -> None:
        eq = settle(model, expected_mode="motor")
        self.model = model
        self.qpos0 = eq.data.qpos.copy()
        self.ctrl0 = eq.data.ctrl.copy()
        self.lf_id = model.body("left_foot").id
        self.rf_id = model.body("right_foot").id
        self.base_qpos = int(model.jnt_qposadr[model.body_jntadr[eq.base_id]])
        base_dof = int(model.jnt_dofadr[model.body_jntadr[eq.base_id]])
        foot_mid0 = foot_mid(eq.data, self.lf_id, self.rf_id)
        self.base_xy_rel0 = self.qpos0[self.base_qpos : self.base_qpos + 2] - foot_mid0

        nv, nu = model.nv, model.nu
        a_mat = np.zeros((2 * nv, 2 * nv))
        b_mat = np.zeros((2 * nv, nu))
        mujoco.mjd_transitionFD(model, eq.data, FD_EPS, True, a_mat, b_mat, None, None)

        jac_bal = com_balance_jacobian(model, eq.data, eq.base_id, self.lf_id, self.rf_id)

        w_pos, w_vel = np.zeros(nv), np.zeros(nv)
        w_pos[base_dof + 2] = W_BASE_Z
        w_pos[base_dof + 3 : base_dof + 5] = W_BASE_ORI
        w_pos[base_dof + 5] = W_BASE_YAW
        w_vel[base_dof : base_dof + 3] = W_BASE_VEL_LIN
        w_vel[base_dof + 3 : base_dof + 5] = W_BASE_VEL_ORI
        for joint, d_adr in zip(JOINTS, eq.dof_adr, strict=True):
            is_ant = joint in ANTENNA_JOINTS
            w_pos[d_adr] = W_ANTENNA_POS if is_ant else W_JOINT_POS
            w_vel[d_adr] = W_ANTENNA_VEL if is_ant else W_JOINT_VEL

        q_mat = np.zeros((2 * nv, 2 * nv))
        q_mat[:nv, :nv] = W_COM_POS * (jac_bal.T @ jac_bal) + np.diag(w_pos)
        q_mat[nv:, nv:] = W_COM_VEL * (jac_bal.T @ jac_bal) + np.diag(w_vel)
        act_stall = np.zeros(nu)
        for j_i, aid in enumerate(eq.act_ids):
            act_stall[aid] = STALL_ARR[j_i]
        r_mat = np.diag(R_SCALE / (act_stall**2))

        p_mat = solve_dare(a_mat, b_mat, q_mat, r_mat)
        self.gain = np.linalg.solve(r_mat + b_mat.T @ p_mat @ b_mat, b_mat.T @ p_mat @ a_mat)

    def compute(self, hal: SimHAL, targets: dict[str, float], t: float) -> dict[str, float]:
        """Compute Mode A logical torque commands for foot-relative standing LQR."""
        if hal.model is not self.model:
            raise ValueError("SimHAL model does not match StandingLQR model")
        q_des = pack_joints(targets)
        ramp = ramp_factor(t)
        mid = foot_mid(hal.data, self.lf_id, self.rf_id)
        qpos_ref = self.qpos0.copy()
        qpos_ref[self.base_qpos : self.base_qpos + 2] = mid + self.base_xy_rel0
        qpos_ref[self.base_qpos + 2] = INIT_Z + (self.qpos0[self.base_qpos + 2] - INIT_Z) * ramp
        qpos_ref[hal.qpos_adr] = q_des * hal.signs + hal.offsets

        dq = np.zeros_like(hal.data.qvel)
        mujoco.mj_differentiatePos(self.model, dq, 1.0, qpos_ref, hal.data.qpos)
        x = np.concatenate([dq, hal.data.qvel])
        u_raw = self.ctrl0 * ramp - self.gain @ x
        return dict(zip(JOINTS, (u_raw[hal.act_ids] * hal.signs).tolist(), strict=True))

    def bind(self, hal: SimHAL) -> Callable[[dict[str, float], Obs, float], dict[str, float]]:
        """Bind this LQR policy to a matching Mode A SimHAL rollout controller."""
        if hal.model is not self.model:
            raise ValueError("SimHAL model does not match StandingLQR model")
        return lambda targets, obs, _dt: self.compute(hal, targets, obs.t)
