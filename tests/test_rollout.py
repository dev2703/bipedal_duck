"""Tests for sim.rollout: push schedule, HAL seam, warning plumbing, budget_ceiling."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.torque_sweep import run_rollout
from sim.duck import build_model
from sim.hal import JOINTS, MG90S_STALL_NM, STS3215_STALL_NM, Obs, SimHAL
from sim.rollout import (
    DEFAULT_PUSHES,
    FALL_Z,
    MIN_UP_Z,
    PUSH_DUR_S,
    PUSH_N,
    Push,
    StallMeter,
    budget_ceiling,
    has_fallen,
    is_tilted,
    push_at,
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
        assert push_at(t, DEFAULT_PUSHES) == _old_push(t)
    assert push_at(3.0, DEFAULT_PUSHES) == (2.5, 0.0)
    assert push_at(6.1, DEFAULT_PUSHES) == (0.0, 2.5)
    assert push_at(1.0, DEFAULT_PUSHES) == (0.0, 0.0)


def test_overlapping_pushes_sum() -> None:
    pushes = (Push(1.0, 1.0, (1.0, 0.0)), Push(1.5, 1.0, (2.0, 3.0)))
    assert push_at(1.25, pushes) == (1.0, 0.0)
    assert push_at(1.75, pushes) == (3.0, 3.0)
    assert push_at(2.25, pushes) == (2.0, 3.0)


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


def test_stall_meter_empty_reports_zero() -> None:
    meter = StallMeter()
    assert meter.peak_pct() == (0.0, JOINTS[0])
    assert meter.rms_pct() == (0.0, JOINTS[0])


def test_stall_meter_peak_and_rms_use_magnitude() -> None:
    knee = JOINTS.index("left_knee")
    meter = StallMeter()
    for tau in (0.93, -0.93, 0.0, 0.0):
        sample = np.zeros(len(JOINTS))
        sample[knee] = tau
        meter.add(sample)
    assert meter.n_samples == 4
    assert meter.peak_pct() == (pytest.approx(50.0), "left_knee")
    rms = 0.93 * np.sqrt(0.5) / STS3215_STALL_NM * 100.0
    assert meter.rms_pct() == (pytest.approx(rms), "left_knee")


def test_stall_meter_scales_per_actuator_stall() -> None:
    knee, ant = JOINTS.index("right_knee"), JOINTS.index("right_antenna")
    sample = np.zeros(len(JOINTS))
    sample[knee], sample[ant] = 0.5, -0.1  # 26.9 % of STS3215 vs 50 % of MG90S
    meter = StallMeter()
    meter.add(sample)
    assert meter.peak_pct() == (pytest.approx(0.1 / MG90S_STALL_NM * 100.0), "right_antenna")
    sample[knee] = 1.0  # 53.8 % of STS3215 now beats the antenna
    meter.add(sample)
    assert meter.peak_pct() == (pytest.approx(1.0 / STS3215_STALL_NM * 100.0), "right_knee")


_Z = np.zeros(len(JOINTS))
_UPRIGHT = Obs(t=0.0, qpos=_Z, qvel=_Z, torque=_Z, root_z=0.2, trunk_up_z=1.0)


def test_has_fallen_thresholds_and_requires_root_z() -> None:
    assert (FALL_Z, MIN_UP_Z) == (0.12, 0.7)
    assert not has_fallen(_UPRIGHT)
    assert not has_fallen(replace(_UPRIGHT, root_z=FALL_Z, trunk_up_z=MIN_UP_Z))
    assert has_fallen(replace(_UPRIGHT, root_z=0.119))
    assert has_fallen(replace(_UPRIGHT, trunk_up_z=0.69))
    with pytest.raises(ValueError, match="root_z"):
        has_fallen(replace(_UPRIGHT, root_z=None))  # hardware Obs: trunk height unobservable


def test_has_fallen_on_sim_obs() -> None:
    obs = SimHAL(build_model("position")).read_obs()
    assert obs.root_z is not None and not has_fallen(obs)


@pytest.mark.parametrize(
    ("gravity", "tilted"),
    [
        ((0.0, 0.0, -1.0), False),
        ((0.0, -0.714, -0.7), False),  # exactly MIN_UP_Z: not tilted
        ((0.0, -0.72, -0.69), True),
        ((1.0, 0.0, 0.0), True),
        ((0.0, 0.0, 1.0), True),  # upside down
        (np.array([0, 0, -1]), False),  # integer dtype accepted
    ],
)
def test_is_tilted_uses_min_up_z(gravity, tilted: bool) -> None:
    assert is_tilted(gravity) is tilted


@pytest.mark.parametrize(
    "gravity",
    [
        (0.0, -1.0),
        np.zeros((3, 1)),
        (0.0, 0.0, np.nan),
        (0.0, np.inf, -1.0),
        np.array([True, False, True]),
        [0.0, True, -1.0],
        True,
        None,
        ("0", "0", "-1"),
    ],
)
def test_is_tilted_rejects_non_3d_non_finite_and_bool(gravity) -> None:
    with pytest.raises(ValueError, match="gravity must be 3 finite numbers"):
        is_tilted(gravity)
