"""Tests enforcing the +100g head payload budget across all hardware SKUs."""

import pytest

from scripts.torque_sweep import HEAD_BUDGET_G, SKUS, run_rollout
from sim.rollout import MAX_PEAK_PCT, MAX_RMS_PCT


@pytest.mark.parametrize("sku,trunk_g", SKUS)
def test_head_payload_budget(sku: str, trunk_g: int) -> None:
    """Verify Base and Edge SKUs pass the standing + push rollout at HEAD_BUDGET_G."""
    res = run_rollout(trunk_g, HEAD_BUDGET_G)
    assert res.passed, f"{sku} failed at +{HEAD_BUDGET_G}g: {res}"


def test_gate_rejects_heavy_payload() -> None:
    """Base +300g must fail because the robot falls or peak torque exceeds the threshold."""
    res = run_rollout(0, 300)
    assert not res.passed
    assert res.fell or res.peak_pct >= MAX_PEAK_PCT, res


def test_gate_brackets_budget() -> None:
    """Base +100g passes while +200g stays upright yet fails on torque thresholds."""
    ok = run_rollout(0, HEAD_BUDGET_G)
    heavy = run_rollout(0, 200)
    assert ok.passed, ok
    assert not heavy.passed
    assert not heavy.fell and not heavy.self_col and not heavy.warned, heavy
    assert heavy.peak_pct >= MAX_PEAK_PCT or heavy.rms_pct >= MAX_RMS_PCT, heavy
