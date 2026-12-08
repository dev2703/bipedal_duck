
from collections.abc import Sequence
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from sim.duck import RAMP_S, standing_targets
from sim.hal import JOINTS, STALL_ARR, SimHAL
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
TorqueController = Callable[[dict[str, float], Obs, float], dict[str, float]]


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


def _max_pct(forces: np.ndarray) -> tuple[float, str]:
    pcts = forces / STALL_ARR * 100.0
    idx = int(pcts.argmax())
    return float(pcts[idx]), JOINTS[idx]


def run_standing_rollout(
    hal: SimHAL,
    controller: TorqueController | None = None,
    duration_s: float = 10.0,
    push_n: float = PUSH_N,
) -> RolloutResult:
    """Run crouched standing + X/Y trunk pushes via Mode B targets or Mode A controller."""
    obs = hal.read_obs()
    dt = hal.model.opt.timestep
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
    sq_err = 0.0
    fell = False
    self_col = False

    for k in range(steps):
        t = obs.t
        targets = standing_targets(t)
        push = (
            push_n if PUSH_X_T <= t < PUSH_X_T + PUSH_DUR_S else 0.0,
            push_n if PUSH_Y_T <= t < PUSH_Y_T + PUSH_DUR_S else 0.0,
        )
        obs = (
            hal.step(targets, push)
            if controller is None
            else hal.step_torque(controller(targets, obs, dt), push)
        )
        fell = fell or obs.root_z < FALL_Z or obs.trunk_up_z < MIN_UP_Z
        self_col = self_col or hal.has_self_collision()
        if k >= measure_start:
            force = np.abs(obs.torque)
            peak = np.maximum(peak, force)
            sq_force += force * force
            err = pack_joints(targets) - obs.qpos
            sq_err += float(np.dot(err, err))

    n_meas = max(1, steps - measure_start)
    peak_pct, peak_joint = _max_pct(peak)
    rms_pct, rms_joint = _max_pct(np.sqrt(sq_force / n_meas))
    err_rms = float(np.sqrt(sq_err / (n_meas * len(JOINTS))))
    warned = int(hal.data.warning.number.sum()) > 0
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
