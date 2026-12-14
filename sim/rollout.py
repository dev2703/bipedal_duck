"""Standing rollout evaluator through the HAL contract, with pass/fail torque thresholds."""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from sim.duck import standing_targets
from sim.hal import JOINTS, RAMP_S, STALL_ARR, Obs, SimHAL, pack_joints
from sim.hal import MIN_UP_Z as MIN_UP_Z
from sim.hal import is_tilted as is_tilted

HEAD_BUDGET_G = 100
FALL_Z = 0.12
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


class StallMeter:
    """Peak and RMS joint torque over the samples added, as percent of each servo's stall."""

    def __init__(self) -> None:
        self.peak = np.zeros(len(JOINTS))
        self.sq_force = np.zeros(len(JOINTS))
        self.n_samples = 0

    def add(self, force: np.ndarray) -> None:
        """Accumulate one JOINTS-ordered torque sample (N.m, either sign)."""
        arr = np.asarray(force, dtype=float)
        if arr.shape != (len(JOINTS),):
            raise ValueError(f"force must have shape ({len(JOINTS)},), got {arr.shape}")
        mag = np.abs(arr)
        self.peak = np.maximum(self.peak, mag)
        self.sq_force += mag * mag
        self.n_samples += 1

    def peak_pct(self) -> tuple[float, str]:
        """Return (percent_of_stall, joint_name) of the worst peak; 0 % with no samples."""
        return max_pct(self.peak)

    def rms_pct(self) -> tuple[float, str]:
        """Return (percent_of_stall, joint_name) of the worst RMS; 0 % with no samples."""
        return max_pct(np.sqrt(self.sq_force / max(1, self.n_samples)))


def is_fallen(root_z: float, trunk_up_z: float) -> bool:
    """Return True if trunk height or uprightness violates standing thresholds."""
    return root_z < FALL_Z or trunk_up_z < MIN_UP_Z


def has_fallen(obs: Obs) -> bool:
    """Return True if trunk height or uprightness violates standing thresholds (sim only)."""
    if obs.root_z is None:
        raise ValueError("obs.root_z is required for sim fall detection")
    return is_fallen(obs.root_z, obs.trunk_up_z)


def push_at(t: float, pushes: Sequence[Push]) -> tuple[float, float]:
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

    meter = StallMeter()
    sq_err = 0.0
    fell = self_col = False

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
            meter.add(obs.torque)
            err = pack_joints(targets) - obs.qpos
            sq_err += float(np.dot(err, err))

    peak_pct, peak_joint = meter.peak_pct()
    rms_pct, rms_joint = meter.rms_pct()
    err_rms = float(np.sqrt(sq_err / (max(1, meter.n_samples) * len(JOINTS))))
    warned = bool(hal.sim_warnings())
    passed = not (fell or self_col or warned) and peak_pct < MAX_PEAK_PCT and rms_pct < MAX_RMS_PCT
    return RolloutResult(
        fell, self_col, warned, peak_pct, peak_joint, rms_pct, rms_joint, err_rms, passed
    )
