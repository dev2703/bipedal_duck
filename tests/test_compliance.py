"""Pytest suite for Slice 2c Mode A CoM impedance vs. Mode B admittance compliance."""

import math

import mujoco
import numpy as np
import pytest

from scripts.compliance_lab import rows_for_dt, run_lab
from sim.compliance import (
    LEG_JOINTS,
    SUSTAINED_PUSH,
    ModeAImpedance,
    ModeBAdmittance,
)
from sim.duck import RAMP_S, build_model, standing_targets
from sim.hal import ANTENNA_JOINTS, HEAD_JOINTS, JOINTS, Obs, SimHAL, pack_joints
from sim.lqr import SETTLE_S, StandingLQR, settle
from sim.rollout import (
    DEFAULT_PUSHES,
    MAX_PEAK_PCT,
    MAX_RMS_PCT,
    Push,
    RolloutResult,
    run_standing_rollout,
)

LEG_IDX = np.array([JOINTS.index(j) for j in LEG_JOINTS])
NON_LEG_IDX = np.array([i for i, j in enumerate(JOINTS) if j not in LEG_JOINTS])
STEADY_T = 1.0  # any t >= RAMP_S: ramp == 1.0, so tau_ref == tau_nom exactly
DT = 0.002
BAD_REALS = (float("nan"), float("inf"), float("-inf"), True, np.bool_(True), "1.0")


@pytest.fixture(scope="module")
def motor() -> mujoco.MjModel:
    return build_model("motor")


@pytest.fixture(scope="module")
def position() -> mujoco.MjModel:
    return build_model("position")


def _obs(torque: np.ndarray, t: float = STEADY_T) -> Obs:
    """Synthetic Obs: only `t` and `torque` are read by ModeBAdmittance."""
    zeros = np.zeros(len(JOINTS))
    return Obs(t=t, qpos=zeros, qvel=zeros, torque=torque, root_z=0.3, trunk_up_z=1.0)


def _balance_terms(model: mujoco.MjModel, hal: SimHAL) -> tuple[np.ndarray, np.ndarray]:
    """Independently compute foot-relative CoM Jacobian (2 x nv) and CoM xy offset."""
    nv = model.nv
    lf, rf = model.body("left_foot").id, model.body("right_foot").id
    jac_com, jac_lf, jac_rf = np.zeros((3, nv)), np.zeros((3, nv)), np.zeros((3, nv))
    mujoco.mj_jacSubtreeCom(model, hal.data, jac_com, hal.base_id)
    mujoco.mj_jacBody(model, hal.data, jac_lf, None, lf)
    mujoco.mj_jacBody(model, hal.data, jac_rf, None, rf)
    jac_bal = jac_com[:2] - 0.5 * (jac_lf[:2] + jac_rf[:2])
    foot_mid = 0.5 * (hal.data.xpos[lf, :2] + hal.data.xpos[rf, :2])
    return jac_bal, hal.data.subtree_com[hal.base_id, :2] - foot_mid


def _as_targets(vec: np.ndarray) -> dict[str, float]:
    return dict(zip(JOINTS, vec.tolist(), strict=True))


def _vec(cmd: dict[str, float]) -> np.ndarray:
    return pack_joints(cmd)


# --- 1. ModeBAdmittance unit tests on synthetic Obs -------------------------------------


def test_leg_joints_and_sustained_push_constants() -> None:
    """LEG_JOINTS is the 10 hip/knee/ankle joints in JOINTS order; push matches ADR 2c."""
    assert len(LEG_JOINTS) == 10
    assert list(LEG_JOINTS) == [j for j in JOINTS if j in LEG_JOINTS]
    assert not set(LEG_JOINTS) & (set(HEAD_JOINTS) | ANTENNA_JOINTS)
    assert all(any(k in j for k in ("hip", "knee", "ankle")) for j in LEG_JOINTS)
    assert SUSTAINED_PUSH == (Push(3.0, 1.0, (1.5, 0.0)),)


def test_admittance_steady_state_converges_to_minus_delta_tau_over_k_a(
    position: mujoco.MjModel,
) -> None:
    """Constant torque deviation drives leg delta to -delta_tau/k_a; head/antennas stay 0."""
    adm = ModeBAdmittance(position)
    assert adm.dt == pytest.approx(DT)
    delta_tau = np.random.default_rng(0).uniform(-0.8, 0.8, len(JOINTS))
    q_des = standing_targets(STEADY_T)
    obs = _obs(adm.tau_nom + delta_tau)

    for _ in range(5000):
        cmd = adm(q_des, obs, DT)

    expected = np.zeros(len(JOINTS))
    expected[LEG_IDX] = -delta_tau[LEG_IDX] / adm.k_a
    assert np.all(np.abs(expected) < adm.max_delta)
    np.testing.assert_allclose(adm.delta, expected, atol=1e-12)
    np.testing.assert_allclose(adm.delta_vel, 0.0, atol=1e-12)
    assert np.all(adm.delta[NON_LEG_IDX] == 0.0)
    np.testing.assert_allclose(_vec(cmd), pack_joints(q_des) + expected, atol=1e-12)


@pytest.mark.parametrize("max_delta", [0.25, 0.1])
def test_admittance_saturates_at_max_delta(position: mujoco.MjModel, max_delta: float) -> None:
    """Large torque deviations clip delta exactly at -/+max_delta (opposite to delta_tau)."""
    adm = ModeBAdmittance(position, max_delta=max_delta)
    delta_tau = np.where(np.arange(len(JOINTS)) % 2 == 0, 5.0, -5.0)
    q_des = standing_targets(STEADY_T)
    obs = _obs(adm.tau_nom + delta_tau)

    for _ in range(2000):
        cmd = adm(q_des, obs, DT)
        assert np.all(np.abs(adm.delta) <= max_delta)

    np.testing.assert_array_equal(adm.delta[LEG_IDX], -max_delta * np.sign(delta_tau[LEG_IDX]))
    assert np.all(adm.delta[NON_LEG_IDX] == 0.0)
    assert np.all(np.isfinite(adm.delta_vel))
    np.testing.assert_allclose(adm.delta_vel, 0.0, atol=1e-12)
    np.testing.assert_allclose(_vec(cmd), pack_joints(q_des) + adm.delta, atol=1e-15)


def test_admittance_anti_windup_recovers_without_delay_after_saturation(
    position: mujoco.MjModel,
) -> None:
    """Zeroing outward velocity at +-max_delta lets delta pull back immediately on load drop."""
    adm = ModeBAdmittance(position, b_a=0.0, max_delta=0.1)
    q_des = standing_targets(STEADY_T)
    heavy = _obs(adm.tau_nom - 5.0)
    for _ in range(1000):
        adm(q_des, heavy, DT)
    np.testing.assert_array_equal(adm.delta[LEG_IDX], 0.1)
    np.testing.assert_array_equal(adm.delta_vel[LEG_IDX], 0.0)

    # Dropping external load to zero must immediately pull delta inward on the very next tick.
    adm(q_des, _obs(adm.tau_nom.copy()), DT)
    assert np.all(adm.delta[LEG_IDX] < 0.1)
    assert np.all(adm.delta_vel[LEG_IDX] < 0.0)


def test_admittance_reset_zeros_state_and_drops_buffered_torque(
    position: mujoco.MjModel,
) -> None:
    """reset() zeros delta/delta_vel and stale delayed readings no longer reach the output."""
    n = 3
    adm = ModeBAdmittance(position, delay_steps=n)
    q_des = standing_targets(STEADY_T)
    pushed = _obs(adm.tau_nom + 0.5)
    for _ in range(50):
        adm(q_des, pushed, DT)
    assert np.all(adm.delta[LEG_IDX] != 0.0)
    assert np.all(adm.delta_vel[LEG_IDX] != 0.0)

    adm.reset()
    assert np.all(adm.delta == 0.0)
    assert np.all(adm.delta_vel == 0.0)

    nominal = _obs(adm.tau_nom.copy())
    for _ in range(n + 3):
        cmd = adm(q_des, nominal, DT)
        assert np.all(adm.delta == 0.0), "stale pre-reset torque leaked through the delay buffer"
    assert cmd == q_des


@pytest.mark.parametrize("n", [0, 1, 3])
def test_admittance_delay_steps_from_empty_buffer(position: mujoco.MjModel, n: int) -> None:
    """With delay_steps=N a torque step from tick 1 leaves delta == 0 until tick N + 1."""
    adm = ModeBAdmittance(position, delay_steps=n)
    q_des = standing_targets(STEADY_T)
    stepped = _obs(adm.tau_nom + 0.4)
    for _ in range(n):
        assert adm(q_des, stepped, DT) == q_des
        assert np.all(adm.delta == 0.0)
    adm(q_des, stepped, DT)
    assert np.all(adm.delta[LEG_IDX] < 0.0)
    assert np.all(adm.delta[NON_LEG_IDX] == 0.0)


@pytest.mark.parametrize("n", [0, 1, 3, 5])
def test_admittance_delay_steps_lag_with_full_buffer(position: mujoco.MjModel, n: int) -> None:
    """After the buffer is full of nominal readings, a torque step reaches delta N ticks late."""
    adm = ModeBAdmittance(position, delay_steps=n)
    assert adm.delay_ms == pytest.approx(n * DT * 1000.0)
    q_des = standing_targets(STEADY_T)
    nominal, stepped = _obs(adm.tau_nom.copy()), _obs(adm.tau_nom - 0.4)
    for _ in range(n + 5):
        adm(q_des, nominal, DT)
    assert np.all(adm.delta == 0.0)

    for _ in range(n):
        adm(q_des, stepped, DT)
        assert np.all(adm.delta == 0.0)
    adm(q_des, stepped, DT)
    assert np.all(adm.delta[LEG_IDX] > 0.0)
    assert np.all(adm.delta[NON_LEG_IDX] == 0.0)


def test_admittance_ramps_tau_nom_reference(position: mujoco.MjModel) -> None:
    """Before RAMP_S the reference torque is tau_nom * ramp, so a ramped reading is nominal."""
    adm = ModeBAdmittance(position)
    q_des = standing_targets(STEADY_T)
    t = 0.5 * RAMP_S
    assert adm(q_des, _obs(adm.tau_nom * 0.5, t=t), DT) == q_des
    adm(q_des, _obs(adm.tau_nom, t=t), DT)
    assert np.any(adm.delta[LEG_IDX] != 0.0)


# --- 2. Series-spring stiffness ---------------------------------------------------------


@pytest.mark.parametrize("k_a", [4.0, 8.0])
def test_admittance_in_series_with_position_servo_gives_series_stiffness(
    position: mujoco.MjModel, k_a: float
) -> None:
    """Ideal servo tau = kp*(q_cmd - q) + admittance yields kp*k_a/(kp + k_a) on legs."""
    hal = SimHAL(position)
    kp = float(position.actuator_gainprm[hal.act_ids[JOINTS.index("left_knee")], 0])
    assert kp == pytest.approx(15.0)
    adm = ModeBAdmittance(position, k_a=k_a)
    q_des_map = standing_targets(STEADY_T)
    q_des = pack_joints(q_des_map)
    displacement = 0.05
    q = q_des - displacement  # joints held displaced; head/antennas too, as a stiff control

    q_cmd = q_des.copy()
    for _ in range(5000):
        tau = adm.tau_nom + kp * (q_cmd - q)
        q_cmd = _vec(adm(q_des_map, _obs(tau), DT))
    tau = adm.tau_nom + kp * (q_cmd - q)
    stiffness = (tau - adm.tau_nom) / (q_des - q)

    k_series = kp * k_a / (kp + k_a)
    np.testing.assert_allclose(stiffness[LEG_IDX], k_series, rtol=1e-9)
    np.testing.assert_allclose(adm.delta[LEG_IDX], -kp * displacement / (kp + k_a), rtol=1e-9)
    np.testing.assert_allclose(stiffness[NON_LEG_IDX], kp, rtol=1e-12)
    left_knee = JOINTS.index("left_knee")
    assert stiffness[left_knee] == pytest.approx(k_series, rel=1e-9)
    assert stiffness[left_knee] < kp


# --- 3. Validation & mode/model guards --------------------------------------------------


def test_settle_mode_guards_and_equilibrium(
    motor: mujoco.MjModel, position: mujoco.MjModel
) -> None:
    """settle() rejects a mismatched expected_mode and returns a zero-velocity equilibrium."""
    with pytest.raises(ValueError, match="Unsupported expected_mode"):
        settle(position, "bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"Requires Mode A \(motor\) model, got 'position'"):
        settle(position, expected_mode="motor")
    with pytest.raises(ValueError, match=r"Requires Mode B \(position\) model, got 'motor'"):
        settle(motor, expected_mode="position")
    with pytest.raises(ValueError, match="Mode A"):
        StandingLQR(position)

    for model, mode in ((motor, "motor"), (position, "position"), (motor, None)):
        eq = settle(model, expected_mode=mode)
        assert eq.mode == ("motor" if model is motor else "position")
        assert eq.data.time == pytest.approx(SETTLE_S, abs=eq.dt)
        assert np.all(eq.data.qvel == 0.0)
        assert not eq.sim_warnings()


def test_impedance_mode_and_model_guards(motor: mujoco.MjModel, position: mujoco.MjModel) -> None:
    """ModeAImpedance rejects Mode B models and HALs built on a different model."""
    with pytest.raises(ValueError, match="Mode A"):
        ModeAImpedance(position)
    imp = ModeAImpedance(motor)
    other = SimHAL(build_model("motor"))
    with pytest.raises(ValueError, match="model"):
        imp.compute(other, dict.fromkeys(JOINTS, 0.0), STEADY_T)
    with pytest.raises(ValueError, match="model"):
        imp.bind(other)


@pytest.mark.parametrize(
    ("name", "bads"),
    [
        ("k_com_scale", (0.0, -1.0, *BAD_REALS)),
        ("zeta", (0.0, -0.5, *BAD_REALS)),
        ("k_q", (-1e-9, -1.0, *BAD_REALS)),
        ("d_q", (-1e-9, -1.0, *BAD_REALS)),
    ],
)
def test_impedance_rejects_invalid_gains(
    motor: mujoco.MjModel, name: str, bads: tuple[object, ...]
) -> None:
    """Gains must be finite non-bool reals; k_com_scale/zeta > 0, k_q/d_q >= 0."""
    for bad in bads:
        with pytest.raises(ValueError, match=name):
            ModeAImpedance(motor, **{name: bad})


def test_impedance_accepts_zero_posture_gains(motor: mujoco.MjModel) -> None:
    """k_q = d_q = 0 is valid (pure CoM impedance); ints are accepted and stored as float."""
    imp = ModeAImpedance(motor, k_q=0, d_q=0.0)
    assert imp.k_q == 0.0 and isinstance(imp.k_q, float)
    assert imp.d_q == 0.0


def test_admittance_mode_guard(motor: mujoco.MjModel) -> None:
    """ModeBAdmittance rejects Mode A motor models."""
    with pytest.raises(ValueError, match="Mode B"):
        ModeBAdmittance(motor)


@pytest.mark.parametrize(
    ("name", "bads"),
    [
        ("m_a", (0.0, -0.08, *BAD_REALS)),
        ("b_a", (-1e-9, -0.8, *BAD_REALS)),
        ("k_a", (0.0, -4.0, *BAD_REALS)),
        ("max_delta", (0.0, -0.25, *BAD_REALS)),
        ("delay_steps", (-1, True, False, 1.0, 2.5, "1", None)),
    ],
)
def test_admittance_rejects_invalid_parameters(
    position: mujoco.MjModel, name: str, bads: tuple[object, ...]
) -> None:
    """m_a/k_a/max_delta > 0, b_a >= 0 (finite, non-bool); delay_steps is an int >= 0."""
    for bad in bads:
        with pytest.raises(ValueError, match=name):
            ModeBAdmittance(position, **{name: bad})


def test_admittance_accepts_zero_damping_and_numpy_integral_delay(
    position: mujoco.MjModel,
) -> None:
    """b_a = 0 is valid, and numpy integer scalars like np.int64 work for delay_steps."""
    assert ModeBAdmittance(position, b_a=0.0).b_a == 0.0
    adm = ModeBAdmittance(position, delay_steps=np.int64(2))  # type: ignore[arg-type]
    assert adm.delay_steps == 2 and isinstance(adm.delay_steps, int)
    assert adm.delay_ms == pytest.approx(2 * DT * 1000.0)


def test_admittance_call_rejects_bad_dt_and_targets_without_mutating_state(
    position: mujoco.MjModel,
) -> None:
    """Invalid dt/targets raise before touching delta or the delayed torque buffer."""
    adm = ModeBAdmittance(position, delay_steps=1)
    q_des = standing_targets(STEADY_T)
    stepped = _obs(adm.tau_nom + 0.4)

    for bad_dt in (0.0, -DT, float("nan"), float("inf"), True, np.bool_(True)):
        with pytest.raises(ValueError, match="dt"):
            adm(q_des, stepped, bad_dt)
    with pytest.raises(ValueError, match="missing="):
        adm({"left_knee": 0.1}, stepped, DT)
    with pytest.raises(ValueError, match="extra="):
        adm({**q_des, "bad_joint": 0.1}, stepped, DT)
    for bad_val in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            adm({**q_des, "left_knee": bad_val}, stepped, DT)

    assert np.all(adm.delta == 0.0) and np.all(adm.delta_vel == 0.0)
    # Rejected calls must not have queued readings: tick 1 is still inside the 1-step delay.
    assert adm(q_des, stepped, DT) == q_des
    adm(q_des, stepped, DT)
    assert np.all(adm.delta[LEG_IDX] < 0.0)


# --- 4. ModeAImpedance Jacobian & equilibrium math --------------------------------------


def test_impedance_gains_follow_adr_formulas(motor: mujoco.MjModel) -> None:
    """k_c = k_com_scale * m g / h_com and d_c = 2 zeta sqrt(k_c m) at the settled pose."""
    eq = settle(motor, expected_mode="motor")
    mass = float(motor.body_mass.sum())
    g = abs(float(motor.opt.gravity[2]))
    h_com = float(eq.data.subtree_com[eq.base_id, 2])
    for scale, zeta in ((2.5, 0.8), (1.0, 0.5)):
        imp = ModeAImpedance(motor, k_com_scale=scale, zeta=zeta)
        assert imp.k_c == pytest.approx(scale * mass * g / h_com, rel=1e-12)
        assert imp.d_c == pytest.approx(2.0 * zeta * math.sqrt(imp.k_c * mass), rel=1e-12)
        np.testing.assert_array_equal(imp.ctrl0, eq.data.ctrl)


def test_impedance_equilibrium_torque_is_gravity_feed_forward(motor: mujoco.MjModel) -> None:
    """At the settled pose with q == q_des and qvel == 0, torque == ctrl0 * signs * ramp."""
    imp = ModeAImpedance(motor)
    hal = settle(motor, expected_mode="motor")
    obs = hal.read_obs()
    q_eq = _as_targets(obs.qpos)
    tau_ff = imp.ctrl0[hal.act_ids] * hal.signs
    assert np.any(np.abs(tau_ff) > 0.05)

    for t in (RAMP_S, STEADY_T, 5.0):
        np.testing.assert_allclose(_vec(imp.compute(hal, q_eq, t)), tau_ff, rtol=0, atol=1e-12)
    for t, ramp in ((-1.0, 0.0), (0.0, 0.0), (0.5 * RAMP_S, 0.5)):
        np.testing.assert_allclose(
            _vec(imp.compute(hal, q_eq, t)), ramp * tau_ff, rtol=0, atol=1e-12
        )

    # The PID-settled pose is not exactly the static targets, so the soft posture PD adds
    # k_q * (q_des - q) on top of the feed-forward (not zero as a literal reading implies).
    static = standing_targets(1.0, head_override=dict.fromkeys(HEAD_JOINTS, 0.0))
    posture = imp.posture_scale * imp.k_q * (pack_joints(static) - obs.qpos)
    np.testing.assert_allclose(
        _vec(imp.compute(hal, static, STEADY_T)), tau_ff + posture, rtol=0, atol=1e-12
    )


def test_impedance_is_invariant_to_base_translation(motor: mujoco.MjModel) -> None:
    """Shifting the base +1 cm in x moves CoM and feet together: e_com == 0, torque unchanged."""
    imp = ModeAImpedance(motor)
    hal = settle(motor, expected_mode="motor")
    q_eq = _as_targets(hal.read_obs().qpos)
    tau_eq = _vec(imp.compute(hal, q_eq, STEADY_T))
    base_qpos = int(motor.jnt_qposadr[motor.body_jntadr[hal.base_id]])

    hal.data.qpos[base_qpos] += 0.01
    mujoco.mj_forward(motor, hal.data)
    jac_bal, com_rel = _balance_terms(motor, hal)
    e_com = imp.com_rel0 - com_rel
    np.testing.assert_allclose(e_com, 0.0, atol=1e-12)
    expected = (jac_bal[:, hal.dof_adr].T @ (imp.k_c * e_com)) * hal.signs
    np.testing.assert_allclose(
        _vec(imp.compute(hal, q_eq, STEADY_T)) - tau_eq, expected, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(("joint", "dq"), [("left_hip_pitch", 0.02), ("right_ankle", -0.03)])
def test_impedance_com_spring_matches_jacobian_transpose(
    motor: mujoco.MjModel, joint: str, dq: float
) -> None:
    """Displacing a leg joint (q == q_des, qvel == 0) adds exactly (J_bal^T k_c e_com) * signs."""
    imp = ModeAImpedance(motor)
    hal = settle(motor, expected_mode="motor")
    _, com_rel0 = _balance_terms(motor, hal)
    np.testing.assert_allclose(imp.com_rel0, com_rel0, atol=1e-15)
    tau_ff = imp.ctrl0[hal.act_ids] * hal.signs

    hal.data.qpos[hal.qpos_adr[JOINTS.index(joint)]] += dq
    mujoco.mj_forward(motor, hal.data)
    q_now = _as_targets(hal.read_obs().qpos)
    jac_bal, com_rel = _balance_terms(motor, hal)
    e_com = com_rel0 - com_rel
    expected = (jac_bal[:, hal.dof_adr].T @ (imp.k_c * e_com)) * hal.signs
    delta_tau = _vec(imp.compute(hal, q_now, STEADY_T)) - tau_ff

    assert np.linalg.norm(e_com) > 1e-4
    assert np.linalg.norm(delta_tau) > 1e-3
    np.testing.assert_allclose(delta_tau, expected, rtol=1e-9, atol=1e-12)
    # Virtual spring is restoring: the raw torque on the displaced joint opposes dq.
    i = JOINTS.index(joint)
    assert delta_tau[i] * hal.signs[i] * dq < 0.0


# --- 5. MuJoCo integration (Base +0g) ---------------------------------------------------

CONTROLLERS = ("lqr", "impedance", "stiff", "admittance_0ms")
SCHEDULES = {"default": DEFAULT_PUSHES, "sustained": SUSTAINED_PUSH}


@pytest.fixture(scope="module")
def base_rollouts(
    motor: mujoco.MjModel, position: mujoco.MjModel
) -> dict[tuple[str, str], RolloutResult]:
    """Run the four gated Base +0g controllers under both push schedules once per module."""
    lqr, imp = StandingLQR(motor), ModeAImpedance(motor)
    results: dict[tuple[str, str], RolloutResult] = {}
    for sched, pushes in SCHEDULES.items():
        lqr_hal, imp_hal = SimHAL(motor), SimHAL(motor)
        results["lqr", sched] = run_standing_rollout(lqr_hal, lqr.bind(lqr_hal), pushes=pushes)
        results["impedance", sched] = run_standing_rollout(
            imp_hal, imp.bind(imp_hal), pushes=pushes
        )
        results["stiff", sched] = run_standing_rollout(SimHAL(position), pushes=pushes)
        results["admittance_0ms", sched] = run_standing_rollout(
            SimHAL(position), ModeBAdmittance(position, delay_steps=0), pushes=pushes
        )
    return results


@pytest.mark.parametrize("sched", list(SCHEDULES))
@pytest.mark.parametrize("name", CONTROLLERS)
def test_base_0g_adr_gates(
    base_rollouts: dict[tuple[str, str], RolloutResult], name: str, sched: str
) -> None:
    """ADR-0001 2c gate: <50% peak, <30% RMS, no fall/self-collision/warnings at Base +0g."""
    res = base_rollouts[name, sched]
    assert not res.fell
    assert not res.self_col
    assert not res.warned
    assert res.peak_pct < MAX_PEAK_PCT
    assert res.rms_pct < MAX_RMS_PCT
    assert res.passed


def test_sustained_push_compliance_contrast(
    base_rollouts: dict[tuple[str, str], RolloutResult],
) -> None:
    """Under SUSTAINED_PUSH the compliant controllers track posture measurably more loosely."""
    lqr = base_rollouts["lqr", "sustained"]
    imp = base_rollouts["impedance", "sustained"]
    stiff = base_rollouts["stiff", "sustained"]
    adm = base_rollouts["admittance_0ms", "sustained"]
    # Observed (Base +0g): impedance 0.0168 vs LQR 0.0128; admittance 0.0174 vs stiff 0.0155.
    assert imp.err_rms > lqr.err_rms + 0.0015
    assert adm.err_rms > stiff.err_rms + 0.0008


# --- 6. Lab CLI integration -------------------------------------------------------------


def test_compliance_lab_passes(capsys: pytest.CaptureFixture[str]) -> None:
    """scripts.compliance_lab.run_lab() exits 0 and prints the honesty tables and verdict."""
    assert run_lab() == 0
    out = capsys.readouterr().out
    assert "| Pass  | Peak% | RMS%  | err_rms | Hardware Honesty Caveat" in out
    for row in rows_for_dt(DT):
        assert row.label in out
    assert "Base +0g | sustained 1.5N x 1.0s (gated)" in out
    assert "Sustained push compliance" in out
    assert out.rstrip().endswith("Overall: PASS")
