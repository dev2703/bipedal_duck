"""Standing rollout evaluator through the HAL contract, with pass/fail torque thresholds."""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from sim.duck import RAMP_S, standing_targets
from sim.hal import JOINTS, STALL_ARR, Obs, SimHAL, pack_joints

HEAD_BUDGET_G = 100
FALL_Z = 0.12
MIN_UP_Z = 0.7
MAX_PEAK_PCT = 50.0
MAX_RMS_PCT = 30.0
PUSH_N = 2.5
PUSH_DUR_S = 0.15
PUSH_X_T = 3.0
PUSH_Y_T = 6.0

Controller = Callable[[dict[str, float], Obs, float], dict[str, float]]


class Push(NamedTuple):
    """A constant trunk force active for start_s <= t < start_s + duration_s."""

    start_s: float
    duration_s: float
    force_xy: tuple[float, float]


def default_pushes(push_n: float = PUSH_N) -> tuple[Push, ...]:
    """Return the standard X then Y trunk push schedule of magnitude push_n."""
    return (
        Push(PUSH_X_T, PUSH_DUR_S, (push_n, 0.0)),
        Push(PUSH_Y_T, PUSH_DUR_S, (0.0, push_n)),
    )


DEFAULT_PUSHES: tuple[Push, ...] = default_pushes()


class RolloutResult(NamedTuple):
    """Summary metrics and pass/fail status for a single standing rollout."""

    fell: bool
    self_col: bool
    warned: bool
    peak_pct: float
    peak_joint: str
    rms_pct: float
    rms_joint: str
    err_rms: float
    passed: bool


def max_pct(forces: np.ndarray) -> tuple[float, str]:
    """Return peak (percent_of_stall, joint_name) across JOINTS."""
    pcts = forces / STALL_ARR * 100.0
    idx = int(pcts.argmax())
    return float(pcts[idx]), JOINTS[idx]


def is_fallen(root_z: float, trunk_up_z: float) -> bool:
    """Return True if trunk height or uprightness violates standing thresholds."""
    return root_z < FALL_Z or trunk_up_z < MIN_UP_Z


def has_fallen(obs: Obs) -> bool:
    """Return True if trunk height or uprightness violates standing thresholds."""
    return is_fallen(obs.root_z, obs.trunk_up_z)


def push_at(t: float, pushes: Sequence[Push]) -> tuple[float, float]:
    """Sum of forces of all pushes active at time t; (0.0, 0.0) when none."""
    fx = fy = 0.0
    for p in pushes:
        if p.start_s <= t < p.start_s + p.duration_s:
            fx += p.force_xy[0]
            fy += p.force_xy[1]
    return fx, fy


_push_at = push_at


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
    hal: SimHAL,
    controller: Controller | None = None,
    *,
    duration_s: float = 10.0,
    pushes: Sequence[Push] = DEFAULT_PUSHES,
) -> RolloutResult:
    """Run crouched standing + scheduled pushes via Mode B targets or Mode A/B controller."""
    dt = hal.dt
    steps = int(duration_s / dt)
    measure_start = int(RAMP_S / dt)

    peak = np.zeros(len(JOINTS))
    sq_force = np.zeros(len(JOINTS))
    sq_err = 0.0
    fell = False
    self_col = False

    obs = hal.read_obs()
    for k in range(steps):
        t = obs.t
        targets = standing_targets(t)
        push = push_at(t, pushes)
        cmd = targets if controller is None else controller(targets, obs, dt)
        obs = (
            hal.step(cmd, push)
            if controller is None or hal.mode == "position"
            else hal.step_torque(cmd, push)
        )
        fell = fell or has_fallen(obs)
        self_col = self_col or hal.has_self_collision()
        if k >= measure_start:
            force = np.abs(obs.torque)
            peak = np.maximum(peak, force)
            sq_force += force * force
            err = pack_joints(targets) - obs.qpos
            sq_err += float(np.dot(err, err))

    n_meas = max(1, steps - measure_start)
    peak_pct, peak_joint = max_pct(peak)
    rms_pct, rms_joint = max_pct(np.sqrt(sq_force / n_meas))
    err_rms = float(np.sqrt(sq_err / (n_meas * len(JOINTS))))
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
        err_rms=err_rms,
        passed=passed,
    )
