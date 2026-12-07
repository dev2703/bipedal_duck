"""Standing rollout through the portable HAL contract, with pass/fail torque thresholds."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from sim.duck import RAMP_S, standing_targets
from sim.hal import JOINTS, STALL_ARR, SimHAL

HEAD_BUDGET_G = 100
FALL_Z = 0.12
MIN_UP_Z = 0.7
MAX_PEAK_PCT = 50.0
MAX_RMS_PCT = 30.0
PUSH_N = 2.5
PUSH_DUR_S = 0.15
PUSH_X_T = 3.0
PUSH_Y_T = 6.0


class Push(NamedTuple):
    """A constant trunk force active for start_s <= t < start_s + duration_s."""

    start_s: float
    duration_s: float
    force_xy: tuple[float, float]


DEFAULT_PUSHES: tuple[Push, ...] = (
    Push(PUSH_X_T, PUSH_DUR_S, (PUSH_N, 0.0)),
    Push(PUSH_Y_T, PUSH_DUR_S, (0.0, PUSH_N)),
)


class RolloutResult(NamedTuple):
    """Summary metrics and pass/fail status for a single payload rollout."""

    fell: bool
    self_col: bool
    warned: bool
    peak_pct: float
    peak_joint: str
    rms_pct: float
    rms_joint: str
    passed: bool


def _max_pct(forces: np.ndarray) -> tuple[float, str]:
    pcts = forces / STALL_ARR * 100.0
    idx = int(pcts.argmax())
    return float(pcts[idx]), JOINTS[idx]


def _push_at(t: float, pushes: Sequence[Push]) -> tuple[float, float]:
    """Sum of forces of all pushes active at time t; (0.0, 0.0) when none."""
    fx = fy = 0.0
    for p in pushes:
        if p.start_s <= t < p.start_s + p.duration_s:
            fx += p.force_xy[0]
            fy += p.force_xy[1]
    return fx, fy


def budget_ceiling(results: Sequence[tuple[int, bool]]) -> int | None:
    """Largest payload (g) that passed along with every lighter step; None if none qualify.

    `results` is (payload_g, passed) pairs; they are evaluated in ascending payload order.
    """
    ceiling: int | None = None
    for grams, passed in sorted(results):
        if not passed:
            break
        ceiling = grams
    return ceiling


def run_standing_rollout(
    hal: SimHAL, duration_s: float = 10.0, pushes: Sequence[Push] = DEFAULT_PUSHES
) -> RolloutResult:
    """Simulate crouched standing with head bob and scheduled pushes, returning pass metrics."""
    dt = hal.dt
    steps = int(duration_s / dt)
    measure_start = int(RAMP_S / dt)

    peak = np.zeros(len(JOINTS))
    sq_force = np.zeros(len(JOINTS))
    fell = False
    self_col = False

    obs = hal.read_obs()
    for k in range(steps):
        t = obs.t
        obs = hal.step(standing_targets(t), _push_at(t, pushes))
        fell = fell or obs.root_z < FALL_Z or obs.trunk_up_z < MIN_UP_Z
        self_col = self_col or hal.has_self_collision()
        if k >= measure_start:
            force = np.abs(obs.torque)
            peak = np.maximum(peak, force)
            sq_force += force * force

    peak_pct, peak_joint = _max_pct(peak)
    rms_pct, rms_joint = _max_pct(np.sqrt(sq_force / max(1, steps - measure_start)))
    warned = bool(hal.sim_warnings())
    passed = (
        (not fell)
        and (not self_col)
        and (not warned)
        and peak_pct < MAX_PEAK_PCT
        and rms_pct < MAX_RMS_PCT
    )
    return RolloutResult(
        fell=fell,
        self_col=self_col,
        warned=warned,
        peak_pct=peak_pct,
        peak_joint=peak_joint,
        rms_pct=rms_pct,
        rms_joint=rms_joint,
        passed=passed,
    )
