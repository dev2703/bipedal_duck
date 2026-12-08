"""Tests for sim.rollout: push schedule, HAL seam, warning plumbing, budget_ceiling."""

import pytest

from scripts.torque_sweep import run_rollout
from sim.duck import build_model
from sim.hal import JOINTS, SimHAL
from sim.rollout import (
    DEFAULT_PUSHES,
    PUSH_DUR_S,
    PUSH_N,
    Push,
    _push_at,
    budget_ceiling,
    run_standing_rollout,
)


class PortableHAL:
    """Exposes only the portable contract plus has_self_collision/sim_warnings."""

    JOINTS = JOINTS

    def __init__(self, warnings: dict[str, int] | None = None) -> None:
        self._hal = SimHAL(build_model("position"))
        self._warnings = warnings or {}

    @property
    def dt(self) -> float:
        return self._hal.dt

    def read_obs(self):
        return self._hal.read_obs()

    def step(self, targets, push_xy=None):
        return self._hal.step(targets, push_xy)

    def has_self_collision(self) -> bool:
        return self._hal.has_self_collision()

    def sim_warnings(self) -> dict[str, int]:
        return self._warnings


def _old_push(t: float) -> tuple[float, float]:
    return (
        PUSH_N if 3.0 <= t < 3.0 + PUSH_DUR_S else 0.0,
        PUSH_N if 6.0 <= t < 6.0 + PUSH_DUR_S else 0.0,
    )


def test_default_pushes_match_legacy_schedule() -> None:
    for i in range(0, 10000):
        t = i * 0.002
        assert _push_at(t, DEFAULT_PUSHES) == _old_push(t)
    assert _push_at(3.0, DEFAULT_PUSHES) == (2.5, 0.0)
    assert _push_at(6.1, DEFAULT_PUSHES) == (0.0, 2.5)
    assert _push_at(1.0, DEFAULT_PUSHES) == (0.0, 0.0)


def test_overlapping_pushes_sum() -> None:
    pushes = (Push(1.0, 1.0, (1.0, 0.0)), Push(1.5, 1.0, (2.0, 3.0)))
    assert _push_at(1.25, pushes) == (1.0, 0.0)
    assert _push_at(1.75, pushes) == (3.0, 3.0)
    assert _push_at(2.25, pushes) == (2.0, 3.0)


def test_no_pushes_passes_at_zero_payload() -> None:
    res = run_rollout_with(pushes=())
    assert res.passed, res


def run_rollout_with(pushes):
    return run_standing_rollout(SimHAL(build_model("position")), pushes=pushes)


def test_strong_push_makes_robot_fall() -> None:
    res = run_rollout_with(DEFAULT_PUSHES + (Push(4.0, 0.3, (30.0, 0.0)),))
    assert res.fell and not res.passed, res


def test_rollout_matches_run_rollout_wrapper() -> None:
    assert run_rollout(0, 0) == run_rollout_with(DEFAULT_PUSHES)


def test_rollout_uses_only_portable_contract() -> None:
    res = run_standing_rollout(PortableHAL(), duration_s=2.0, pushes=())  # type: ignore[arg-type]
    assert not res.warned


def test_warned_when_sim_warnings_nonempty() -> None:
    hal = PortableHAL({"BADQPOS": 3})
    res = run_standing_rollout(hal, duration_s=1.0, pushes=())  # type: ignore[arg-type]
    assert res.warned and not res.passed


@pytest.mark.parametrize(
    "results,expected",
    [
        ([(0, True), (50, True), (100, True)], 100),
        ([(0, True), (50, False), (100, True)], 0),
        ([(0, False), (50, True)], None),
        ([], None),
        ([(100, True), (0, True), (50, False)], 0),
    ],
)
def test_budget_ceiling(results: list[tuple[int, bool]], expected: int | None) -> None:
    assert budget_ceiling(results) == expected
