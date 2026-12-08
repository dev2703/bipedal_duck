"""Pytest suite for pure-NumPy DARE solver and Mode A whole-body StandingLQR."""

import numpy as np
import pytest

from sim.duck import build_model
from sim.hal import JOINTS, SimHAL
from sim.lqr import STRONG_PUSH_N, StandingLQR, solve_dare
from sim.pid import JointPID
from sim.rollout import HEAD_BUDGET_G, default_pushes, run_standing_rollout


def test_solve_dare_accuracy_and_validation() -> None:
    """Verify SDA Riccati residual on 2x2 double integrator and invalid input checks."""
    dt = 0.01
    a = np.array([[1.0, dt], [0.0, 1.0]])
    b = np.array([[0.5 * dt * dt], [dt]])
    q = np.diag([10.0, 1.0])
    r = np.array([[0.1]])

    p = solve_dare(a, b, q, r)
    k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    residual = float(np.max(np.abs(p - (q + a.T @ p @ a - a.T @ p @ b @ k))))
    assert residual < 1e-12
    assert float(np.max(np.abs(np.linalg.eigvals(a - b @ k)))) < 1.0

    for bad_q in (
        np.ones(2),
        np.ones((2, 3)),
        np.empty((0, 0)),
        np.array([[1.0, 0.0], [0.0, float("nan")]]),
    ):
        with pytest.raises(ValueError):
            solve_dare(a, b, bad_q, r)


def test_standing_lqr_guards_and_performance() -> None:
    """Verify StandingLQR guards, torque-margin improvement over PID, and 6.5N push survival."""
    with pytest.raises(ValueError, match="Mode A"):
        StandingLQR(build_model("position"))

    m_0 = build_model("motor")
    m_100 = build_model("motor", head_delta_kg=HEAD_BUDGET_G / 1000.0)
    lqr_0 = StandingLQR(m_0)
    lqr_100 = StandingLQR(m_100)

    assert lqr_0.gain.shape == (m_0.nu, 2 * m_0.nv)
    assert np.all(np.isfinite(lqr_0.gain))
    with pytest.raises(ValueError, match="model"):
        lqr_0.bind(SimHAL(m_100))
    with pytest.raises(ValueError, match="model"):
        lqr_0.compute(SimHAL(m_100), dict.fromkeys(JOINTS, 0.0), 0.0)

    for model, lqr in ((m_0, lqr_0), (m_100, lqr_100)):
        pid_res = run_standing_rollout(SimHAL(model), JointPID(15.0, 15.0, 0.6))
        hal_lqr = SimHAL(model)
        lqr_res = run_standing_rollout(hal_lqr, lqr.bind(hal_lqr))
        assert lqr_res.passed
        assert lqr_res.peak_pct < pid_res.peak_pct
        assert lqr_res.rms_pct < pid_res.rms_pct

    pid_strong = run_standing_rollout(
        SimHAL(m_0), JointPID(15.0, 15.0, 0.6), pushes=default_pushes(STRONG_PUSH_N)
    )
    hal_strong = SimHAL(m_0)
    lqr_strong = run_standing_rollout(
        hal_strong, lqr_0.bind(hal_strong), pushes=default_pushes(STRONG_PUSH_N)
    )
    assert not pid_strong.passed and pid_strong.fell
    assert lqr_strong.passed and not lqr_strong.fell
