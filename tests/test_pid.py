"""Pytest suite for Mode A JointPID controller and standing curriculum parity."""

import pytest

from sim.duck import build_model
from sim.hal import JOINTS, Obs, SimHAL
from sim.pid import JointPID
from sim.rollout import HEAD_BUDGET_G, MAX_PEAK_PCT, run_standing_rollout


def test_joint_pid_validation_and_anti_windup() -> None:
    """Verify JointPID input validation, exact P/I/D math, anti-windup clamp, and reset."""
    for idx in range(4):
        for bad in (-1.0, float("nan"), float("inf"), True):
            args = [1.0, 1.0, 1.0, 1.0]
            args[idx] = bad
            with pytest.raises(ValueError):
                JointPID(*args)

    with pytest.raises(ValueError, match="i_limit"):
        JointPID(1.0, ki=1.0, i_limit=0.0)
    JointPID(1.0, ki=0.0, i_limit=0.0)  # integral off by choice is fine

    pid = JointPID(kp=10.0, ki=5.0, kd=2.0, i_limit=0.1)
    full = dict.fromkeys(JOINTS, 0.0)
    obs = SimHAL(build_model("motor")).read_obs()

    for bad_dt in (0.0, -0.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="dt"):
            pid(full, obs, bad_dt)
    with pytest.raises(ValueError, match="missing="):
        pid({"head_yaw": 0.1}, obs, 0.01)
    with pytest.raises(ValueError, match="extra="):
        pid({**full, "bad_joint": 0.1}, obs, 0.01)
    for bad_val in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            pid({**full, "head_yaw": bad_val}, obs, 0.01)

    targets = {**full, "head_yaw": 1.0}
    tau_1 = pid(targets, obs, dt=0.05)
    assert tau_1["head_yaw"] == pytest.approx(10.0 * 1.0 + 5.0 * 0.05)

    obs_moving = Obs(
        t=0.05,
        qpos=obs.qpos,
        qvel=obs.qvel + 1.5,
        torque=obs.torque,
        root_z=obs.root_z,
        trunk_up_z=obs.trunk_up_z,
    )
    tau_2 = pid(targets, obs_moving, dt=0.5)
    assert tau_2["head_yaw"] == pytest.approx(10.0 * 1.0 + 5.0 * 0.1 - 2.0 * 1.5)

    tau_neg = pid({**full, "head_yaw": -1.0}, obs, dt=1.0)
    assert tau_neg["head_yaw"] == pytest.approx(-10.0 * 1.0 - 5.0 * 0.1)

    pid.reset()
    tau_3 = pid(targets, obs, dt=0.01)
    assert tau_3["head_yaw"] == pytest.approx(10.0 * 1.0 + 5.0 * 0.01)


def test_mode_a_pd_parity_and_pid_tracking() -> None:
    """Verify Mode A PD parity with Mode B, P-only failure, and PID tracking improvement."""
    pos_res = run_standing_rollout(SimHAL(build_model("position")))
    pd_0 = run_standing_rollout(SimHAL(build_model("motor")), JointPID(15.0, 0.0, 0.6))
    p_0 = run_standing_rollout(SimHAL(build_model("motor")), JointPID(15.0, 0.0, 0.0))
    assert pd_0.passed
    assert pd_0.peak_pct == pytest.approx(pos_res.peak_pct, abs=0.2)
    assert pd_0.rms_pct == pytest.approx(pos_res.rms_pct, abs=0.2)
    assert not p_0.passed and p_0.peak_pct >= MAX_PEAK_PCT

    m_100 = build_model("motor", head_delta_kg=HEAD_BUDGET_G / 1000.0)
    pd_100 = run_standing_rollout(SimHAL(m_100), JointPID(15.0, 0.0, 0.6))
    pid_100 = run_standing_rollout(SimHAL(m_100), JointPID(15.0, 15.0, 0.6))
    assert pd_100.passed and pid_100.passed
    assert pid_100.err_rms < pd_100.err_rms
