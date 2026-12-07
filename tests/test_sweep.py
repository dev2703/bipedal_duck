"""Tests enforcing the +100g head payload budget across all hardware SKUs."""

import pytest

from scripts.torque_sweep import HEAD_BUDGET_G, SKUS, run_rollout


@pytest.mark.parametrize("sku,trunk_g", SKUS)
def test_head_payload_budget(sku: str, trunk_g: int) -> None:
    """Verify Base and Edge SKUs pass the standing + push rollout at HEAD_BUDGET_G."""
    res = run_rollout(trunk_g, HEAD_BUDGET_G)
    assert res.passed, f"{sku} failed at +{HEAD_BUDGET_G}g: {res}"
