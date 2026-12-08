"""Periodic kinematic gait generator and validator for Open Duck Mini v2."""

import math
import numbers
from dataclasses import dataclass
from typing import NamedTuple

import mujoco
import numpy as np

from sim.duck import RAMP_S
from sim.hal import JOINTS, STS3215_MAX_VEL_RAD_S, SimHAL
from sim.lqr import ramp_factor, settle
from sim.rollout import has_fallen, max_pct

OPEN_LOOP_S = 4.0

_LEG_SIDES: tuple[tuple[str, float], ...] = (("left", 0.0), ("right", 0.5))
_LEG_JOINTS: tuple[str, ...] = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
_MIN_FRAMES = 8
_IK_DAMPING = 1e-6
_IK_MAX_ITERS = 100
_IK_POS_TOL = 1e-7
_IK_ORI_TOL = 1e-6
MAX_CLOSURE_ERR_RAD = 1e-4
_MAX_IK_POS_ERR_M = 1e-4
_MAX_IK_ORI_ERR_RAD = 1e-3
MIN_CLEARANCE_RATIO = 0.8


def _check_real(value: object, name: str) -> float:
    """Validate that value is a finite non-bool real number and return float."""
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, bool | np.bool_)
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite real number: {value!r}")
    return float(value)


def _check_int(value: object, name: str) -> int:
    """Validate that value is a non-bool integral number and return int."""
    if not isinstance(value, numbers.Integral) or isinstance(value, bool | np.bool_):
        raise ValueError(f"{name} must be an integer: {value!r}")
    return int(value)


@dataclass(frozen=True)
class GaitSpec:
    """Validated kinematic gait specification for periodic bipedal locomotion."""

    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0
    period: float = 0.8
    step_height: float = 0.010
    double_support: float = 0.2
    sway_y: float = 0.010
    fps: int = 50

    def __post_init__(self) -> None:
        vx = _check_real(self.vx, "vx")
        vy = _check_real(self.vy, "vy")
        vyaw = _check_real(self.vyaw, "vyaw")
        period = _check_real(self.period, "period")
        step_height = _check_real(self.step_height, "step_height")
        double_support = _check_real(self.double_support, "double_support")
        sway_y = _check_real(self.sway_y, "sway_y")
        fps = _check_int(self.fps, "fps")

        if period <= 0.0:
            raise ValueError(f"period must be > 0: {period!r}")
        if step_height < 0.0:
            raise ValueError(f"step_height must be >= 0: {step_height!r}")
        if not (0.0 <= double_support < 1.0):
            raise ValueError(f"double_support must be in [0.0, 1.0): {double_support!r}")
        if sway_y < 0.0:
            raise ValueError(f"sway_y must be >= 0: {sway_y!r}")
        if fps < 1:
            raise ValueError(f"fps must be >= 1: {fps!r}")
        if round(period * fps) < _MIN_FRAMES:
            raise ValueError(
                f"round(period * fps) must be >= {_MIN_FRAMES}, got {round(period * fps)}"
            )

        object.__setattr__(self, "vx", vx)
        object.__setattr__(self, "vy", vy)
        object.__setattr__(self, "vyaw", vyaw)
        object.__setattr__(self, "period", period)
        object.__setattr__(self, "step_height", step_height)
        object.__setattr__(self, "double_support", double_support)
        object.__setattr__(self, "sway_y", sway_y)
        object.__setattr__(self, "fps", fps)


class GaitFrame(NamedTuple):
    """Interpolated reference gait state at a normalized phase in [0, 1)."""

    phase: float
    qpos: np.ndarray
    qvel: np.ndarray
    foot_pos: np.ndarray
    contacts: np.ndarray


@dataclass(frozen=True, eq=False)
class ReferenceGait:
    """Immutable periodic kinematic gait trajectory and IK quality metrics.

    Axis 1 of `foot_pos` and `contacts` is ordered `(left, right)`.
    """

    spec: GaitSpec
    qpos: np.ndarray
    qvel: np.ndarray
    foot_pos: np.ndarray
    contacts: np.ndarray
    ik_pos_err_m: float
    ik_ori_err_rad: float
    closure_err_rad: float
    max_foot_roll_rad: float

    def __post_init__(self) -> None:
        for field_name in ("qpos", "qvel", "foot_pos", "contacts"):
            arr = np.array(getattr(self, field_name), copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, field_name, arr)

    def frame(self, t: float) -> GaitFrame:
        """Return linearly interpolated gait state at time t (periodic over spec.period)."""
        t_val = _check_real(t, "t")
        n = self.qpos.shape[0]
        phase = (t_val / self.spec.period) % 1.0
        if phase >= 1.0:
            phase = 0.0
        pos = phase * n
        k0 = int(math.floor(pos)) % n
        alpha = pos - math.floor(pos)
        k1 = (k0 + 1) % n
        k_near = k0 if alpha < 0.5 else k1

        return GaitFrame(
            phase=float(phase),
            qpos=(1.0 - alpha) * self.qpos[k0] + alpha * self.qpos[k1],
            qvel=(1.0 - alpha) * self.qvel[k0] + alpha * self.qvel[k1],
            foot_pos=(1.0 - alpha) * self.foot_pos[k0] + alpha * self.foot_pos[k1],
            contacts=self.contacts[k_near].copy(),
        )

    def targets(self, t: float) -> dict[str, float]:
        """Return full 16-joint logical position targets at time t."""
        return dict(zip(JOINTS, self.frame(t).qpos.tolist(), strict=True))


class GaitReport(NamedTuple):
    """Kinematic validation gates and open-loop Mode B probe summary."""

    within_limits: bool
    min_limit_margin_rad: float
    self_col: bool
    max_joint_vel: float
    closure_err_rad: float
    clearance_m: float
    ik_pos_err_m: float
    ik_ori_err_rad: float
    max_foot_roll_rad: float
    kinematic_passed: bool
    open_loop_survived_s: float
    open_loop_fell: bool
    open_loop_peak_pct: float
    open_loop_rms_pct: float
    open_loop_dist_x: float


def _cubic_hermite(
    s: float,
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    duration: float,
) -> np.ndarray:
    """Evaluate cubic Hermite spline on s in [0, 1] with endpoint time-derivatives v0, v1."""
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    return h00 * p0 + h10 * (duration * v0) + h01 * p1 + h11 * (duration * v1)


def _foot_displacement(
    phi: float, phase_offset: float, spec: GaitSpec
) -> tuple[np.ndarray, float, bool]:
    """Compute pelvis-relative (dx, dy, dyaw), vertical lift z, and stance flag."""
    ds = spec.double_support
    t_stance = (0.5 + 0.5 * ds) * spec.period
    t_swing = spec.period - t_stance
    stride = np.array([spec.vx, spec.vy, spec.vyaw], dtype=float) * t_stance

    sw_start = 0.25 * ds
    sw_dur = 0.5 - 0.5 * ds
    eps = 1e-9
    # Shift phase origin to swing start with +eps so boundary noise never wraps stance backward.
    u = (phi - phase_offset - sw_start + eps) % 1.0
    if u < sw_dur:
        s = max(0.0, min(1.0, (u - eps) / sw_dur))
        v_end = -stride / t_stance
        disp = _cubic_hermite(s, -0.5 * stride, 0.5 * stride, v_end, v_end, t_swing)
        z = spec.step_height * 0.5 * (1.0 - math.cos(2.0 * math.pi * s))
        return disp, z, False

    t_in_stance = max(0.0, u - sw_dur - eps) * spec.period
    disp = 0.5 * stride - stride * (t_in_stance / t_stance)
    return disp, 0.0, True


def _foot_targets(
    phi: float,
    spec: GaitSpec,
    center_xy: np.ndarray,
    nom_pos: dict[str, np.ndarray],
    nom_rot: dict[str, np.ndarray],
) -> dict[str, tuple[np.ndarray, np.ndarray, bool]]:
    """Build world-frame target (position, rotation, contact) per leg at phase phi."""
    targets: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {}
    for side, offset in _LEG_SIDES:
        disp, z, in_stance = _foot_displacement(phi, offset, spec)
        cos_y, sin_y = math.cos(disp[2]), math.sin(disp[2])
        rot_z = np.array(
            [[cos_y, -sin_y, 0.0], [sin_y, cos_y, 0.0], [0.0, 0.0, 1.0]], dtype=float
        )
        pos = nom_pos[side].copy()
        pos[:2] = center_xy + rot_z[:2, :2] @ (nom_pos[side][:2] - center_xy)
        pos[0] += disp[0]
        pos[1] += disp[1]
        pos[2] += z
        targets[side] = (pos, rot_z @ nom_rot[side], in_stance)
    return targets


def _pose_err(
    data: mujoco.MjData, fid: int, p_tgt: np.ndarray, r_tgt: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return world position error and target-frame orientation error vector for body `fid`."""
    q_tgt, q_curr, q_inv, q_err = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
    rot_err_world = np.zeros(3)
    mujoco.mju_mat2Quat(q_tgt, r_tgt.ravel())
    mujoco.mju_mat2Quat(q_curr, data.xmat[fid])
    mujoco.mju_negQuat(q_inv, q_curr)
    mujoco.mju_mulQuat(q_err, q_tgt, q_inv)
    mujoco.mju_quat2Vel(rot_err_world, q_err, 1.0)
    return p_tgt - data.xpos[fid], r_tgt.T @ rot_err_world


def _solve_frame_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    foot_ids: dict[str, int],
    leg_qpos_adr: dict[str, list[int]],
    leg_dof_adr: dict[str, list[int]],
    targets: dict[str, tuple[np.ndarray, np.ndarray, bool]],
) -> tuple[float, float, float]:
    """Solve 5-DOF damped-least-squares IK in-place for both legs (base fixed)."""
    nv = model.nv
    jac_p = np.zeros((3, nv), dtype=float)
    jac_r = np.zeros((3, nv), dtype=float)
    damping_eye = _IK_DAMPING * np.eye(len(_LEG_JOINTS))

    for it in range(_IK_MAX_ITERS):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        max_pos = 0.0
        max_ori = 0.0
        for side, (p_tgt, r_tgt, _) in targets.items():
            fid = foot_ids[side]
            mujoco.mj_jacBody(model, data, jac_p, jac_r, fid)
            err_pos, err_ori_local = _pose_err(data, fid, p_tgt, r_tgt)
            err = np.concatenate([err_pos, err_ori_local[1:]])

            dofs = leg_dof_adr[side]
            jac = np.vstack([jac_p[:, dofs], (r_tgt.T @ jac_r[:, dofs])[1:]])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping_eye, err)
            data.qpos[leg_qpos_adr[side]] += dq

            max_pos = max(max_pos, float(np.linalg.norm(err_pos)))
            max_ori = max(max_ori, float(np.linalg.norm(err_ori_local[1:])))
        if it >= 2 and max_pos < _IK_POS_TOL and max_ori < _IK_ORI_TOL:
            break

    mujoco.mj_fwdPosition(model, data)
    final_pos_err = 0.0
    final_ori_err = 0.0
    final_roll_err = 0.0
    for side, (p_tgt, r_tgt, _) in targets.items():
        err_pos, err_ori_local = _pose_err(data, foot_ids[side], p_tgt, r_tgt)
        final_pos_err = max(final_pos_err, float(np.linalg.norm(err_pos)))
        final_ori_err = max(final_ori_err, float(np.linalg.norm(err_ori_local[1:])))
        final_roll_err = max(final_roll_err, abs(float(err_ori_local[0])))
    return final_pos_err, final_ori_err, final_roll_err


def generate_gait(model: mujoco.MjModel, spec: GaitSpec = GaitSpec()) -> ReferenceGait:
    """Generate a periodic 5-DOF bipedal reference gait around the settled crouch."""
    eq = settle(model)
    base_qpos_adr = int(model.jnt_qposadr[model.body_jntadr[eq.base_id]])
    q0_base = eq.data.qpos[base_qpos_adr : base_qpos_adr + 7].copy()
    center_xy = q0_base[:2].copy()

    foot_ids = {side: model.body(f"{side}_foot").id for side, _ in _LEG_SIDES}
    nom_pos = {side: eq.data.xpos[fid].copy() for side, fid in foot_ids.items()}
    nom_rot = {side: eq.data.xmat[fid].reshape(3, 3).copy() for side, fid in foot_ids.items()}

    leg_dof_adr = {
        side: [eq.dof_adr[eq.index[f"{side}_{j}"]] for j in _LEG_JOINTS]
        for side, _ in _LEG_SIDES
    }
    leg_qpos_adr = {
        side: [eq.qpos_adr[eq.index[f"{side}_{j}"]] for j in _LEG_JOINTS]
        for side, _ in _LEG_SIDES
    }
    leg_joint_set = {f"{side}_{j}" for side, _ in _LEG_SIDES for j in _LEG_JOINTS}
    non_leg_idx = [i for i, j in enumerate(JOINTS) if j not in leg_joint_set]
    non_leg_qpos_adr = [eq.qpos_adr[i] for i in non_leg_idx]
    non_leg_zero_raw = eq.offsets[non_leg_idx]

    n = round(spec.period * spec.fps)
    qpos_arr = np.zeros((n, len(JOINTS)), dtype=float)
    foot_pos_arr = np.zeros((n, len(_LEG_SIDES), 3), dtype=float)
    contacts_arr = np.zeros((n, len(_LEG_SIDES)), dtype=bool)

    scratch = SimHAL(model)
    scratch.data.qpos[:] = eq.data.qpos

    ik_pos_err_m = 0.0
    ik_ori_err_rad = 0.0
    max_foot_roll_rad = 0.0
    closure_err_rad = 0.0

    for k in range(n + 1):
        phi = k / n
        scratch.data.qpos[base_qpos_adr : base_qpos_adr + 7] = q0_base
        scratch.data.qpos[base_qpos_adr + 1] -= spec.sway_y * math.sin(2.0 * math.pi * phi)
        scratch.data.qpos[non_leg_qpos_adr] = non_leg_zero_raw

        targets = _foot_targets(phi, spec, center_xy, nom_pos, nom_rot)
        pos_err, ori_err, roll_err = _solve_frame_ik(
            model, scratch.data, foot_ids, leg_qpos_adr, leg_dof_adr, targets
        )
        q_logical = scratch.read_qpos()
        q_logical[non_leg_idx] = 0.0

        if k < n:
            qpos_arr[k] = q_logical
            for s_idx, (side, _) in enumerate(_LEG_SIDES):
                foot_pos_arr[k, s_idx] = (
                    scratch.data.xpos[foot_ids[side]] - scratch.data.xpos[eq.base_id]
                )
                contacts_arr[k, s_idx] = targets[side][2]
            ik_pos_err_m = max(ik_pos_err_m, pos_err)
            ik_ori_err_rad = max(ik_ori_err_rad, ori_err)
            max_foot_roll_rad = max(max_foot_roll_rad, roll_err)
        else:
            closure_err_rad = float(np.max(np.abs(q_logical - qpos_arr[0])))

    dt = spec.period / n
    qvel_arr = (np.roll(qpos_arr, -1, axis=0) - np.roll(qpos_arr, 1, axis=0)) / (2.0 * dt)

    return ReferenceGait(
        spec=spec,
        qpos=qpos_arr,
        qvel=qvel_arr,
        foot_pos=foot_pos_arr,
        contacts=contacts_arr,
        ik_pos_err_m=ik_pos_err_m,
        ik_ori_err_rad=ik_ori_err_rad,
        closure_err_rad=closure_err_rad,
        max_foot_roll_rad=max_foot_roll_rad,
    )


def inspect_gait(
    model: mujoco.MjModel,
    gait: ReferenceGait,
    *,
    open_loop_s: float = OPEN_LOOP_S,
) -> GaitReport:
    """Validate kinematic feasibility and run an open-loop Mode B replay probe."""
    open_loop_dur = _check_real(open_loop_s, "open_loop_s")
    if open_loop_dur < 0.0:
        raise ValueError(f"open_loop_s must be >= 0: {open_loop_dur!r}")

    eq = settle(model, expected_mode="position")

    lo = np.array([eq.joint_limits(j)[0] for j in JOINTS], dtype=float)
    hi = np.array([eq.joint_limits(j)[1] for j in JOINTS], dtype=float)
    min_limit_margin_rad = float(min(np.min(gait.qpos - lo), np.min(hi - gait.qpos)))
    within_limits = bool(min_limit_margin_rad >= 0.0)

    kin_hal = SimHAL(model)
    kin_hal.data.qpos[:] = eq.data.qpos
    self_col = False
    for k in range(gait.qpos.shape[0]):
        kin_hal.set_qpos(gait.qpos[k])
        mujoco.mj_kinematics(model, kin_hal.data)
        mujoco.mj_collision(model, kin_hal.data)
        if kin_hal.has_self_collision():
            self_col = True
            break

    max_joint_vel = float(np.max(np.abs(gait.qvel)))
    clearance_m = float(np.min(np.ptp(gait.foot_pos[:, :, 2], axis=0)))
    kinematic_passed = bool(
        within_limits
        and (not self_col)
        and (max_joint_vel < STS3215_MAX_VEL_RAD_S)
        and (gait.closure_err_rad < MAX_CLOSURE_ERR_RAD)
        and (clearance_m >= MIN_CLEARANCE_RATIO * gait.spec.step_height)
        and (gait.ik_pos_err_m < _MAX_IK_POS_ERR_M)
        and (gait.ik_ori_err_rad < _MAX_IK_ORI_ERR_RAD)
    )

    obs = eq.read_obs()
    t0 = obs.t
    x0 = float(eq.data.xpos[eq.base_id, 0])
    q_start = obs.qpos.copy()
    q_gait0 = gait.frame(0.0).qpos
    dt = eq.dt
    total_steps = round((RAMP_S + open_loop_dur) / dt)

    peak = np.zeros(len(JOINTS), dtype=float)
    sq_force = np.zeros(len(JOINTS), dtype=float)
    n_meas = 0
    fell = False
    survived_s = open_loop_dur

    for _ in range(total_steps):
        elapsed = obs.t - t0
        if elapsed < RAMP_S:
            alpha = ramp_factor(elapsed)
            q_tgt = (1.0 - alpha) * q_start + alpha * q_gait0
            targets = dict(zip(JOINTS, q_tgt.tolist(), strict=True))
        else:
            targets = gait.targets(elapsed - RAMP_S)

        obs = eq.step(targets)
        if elapsed >= RAMP_S:
            force = np.abs(obs.torque)
            peak = np.maximum(peak, force)
            sq_force += force * force
            n_meas += 1
        if has_fallen(obs):
            fell = True
            survived_s = max(0.0, min(open_loop_dur, (obs.t - t0) - RAMP_S))
            break

    peak_pct = max_pct(peak)[0] if n_meas > 0 else 0.0
    rms_pct = max_pct(np.sqrt(sq_force / n_meas))[0] if n_meas > 0 else 0.0
    dist_x = float(eq.data.xpos[eq.base_id, 0] - x0)

    return GaitReport(
        within_limits=within_limits,
        min_limit_margin_rad=min_limit_margin_rad,
        self_col=self_col,
        max_joint_vel=max_joint_vel,
        closure_err_rad=float(gait.closure_err_rad),
        clearance_m=clearance_m,
        ik_pos_err_m=float(gait.ik_pos_err_m),
        ik_ori_err_rad=float(gait.ik_ori_err_rad),
        max_foot_roll_rad=float(gait.max_foot_roll_rad),
        kinematic_passed=kinematic_passed,
        open_loop_survived_s=survived_s,
        open_loop_fell=fell,
        open_loop_peak_pct=peak_pct,
        open_loop_rms_pct=rms_pct,
        open_loop_dist_x=dist_x,
    )
