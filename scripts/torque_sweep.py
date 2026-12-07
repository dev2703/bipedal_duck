"""Torque-margin payload sweep for crouched standing."""

from typing import NamedTuple
import numpy as np
from sim.duck import RAMP_S, build_model, standing_targets
from sim.hal import JOINTS, STALL_ARR, SimHAL

SKUS = (("Base (Pi0 +0g)", 0), ("Edge (Pi5 +60g)", 60))
HEAD_STEPS_G = range(0, 301, 50)
FALL_Z = 0.12
MIN_UP_Z = 0.7
MAX_PEAK_PCT = 50.0
MAX_RMS_PCT = 30.0
PUSH_N = 2.5
PUSH_DUR_S = 0.15
PUSH_X_T = 3.0
PUSH_Y_T = 6.0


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


def run_rollout(trunk_g: int, head_g: int, duration_s: float = 10.0) -> RolloutResult:
    """Simulate crouched standing with head bob and 2.5N pushes, returning pass metrics."""
    hal = SimHAL(build_model("position", trunk_g / 1000.0, head_g / 1000.0))
    dt = hal.model.opt.timestep
    steps = int(duration_s / dt)
    measure_start = int(RAMP_S / dt)

    peak = np.zeros(len(JOINTS))
    sq_force = np.zeros(len(JOINTS))
    fell = False
    self_col = False

    for k in range(steps):
        t = hal.data.time
        push = (
            PUSH_N if PUSH_X_T <= t < PUSH_X_T + PUSH_DUR_S else 0.0,
            PUSH_N if PUSH_Y_T <= t < PUSH_Y_T + PUSH_DUR_S else 0.0,
        )
        obs = hal.step(standing_targets(t), push)
        fell = fell or obs.root_z < FALL_Z or obs.trunk_up_z < MIN_UP_Z
        self_col = self_col or hal.has_self_collision()
        if k >= measure_start:
            force = np.abs(obs.torque)
            peak = np.maximum(peak, force)
            sq_force += force * force

    peak_pct, peak_joint = _max_pct(peak)
    rms_pct, rms_joint = _max_pct(np.sqrt(sq_force / max(1, steps - measure_start)))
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
        passed=passed,
    )


def run_sweep() -> int:
    """Print Base vs. Edge payload sweep table and return 0 if +0g baselines pass."""
    baselines_ok = True
    for sku, trunk_g in SKUS:
        max_pass: int | None = None
        for head_g in HEAD_STEPS_G:
            res = run_rollout(trunk_g, head_g)
            if res.passed:
                max_pass = head_g
            elif head_g == 0:
                baselines_ok = False
            status = "PASS" if res.passed else "FAIL"
            print(
                f"{sku:16s} head+{head_g:3d}g | fell={str(res.fell):5s} "
                f"col={str(res.self_col):5s} peak={res.peak_pct:4.1f}% "
                f"({res.peak_joint:15s}) rms={res.rms_pct:4.1f}% "
                f"({res.rms_joint:15s}) | {status}"
            )
        print(f"=> {sku}: max passing head payload = +{max_pass}g\n" if max_pass is not None else f"=> {sku}: ALL FAILED\n")
    return 0 if baselines_ok else 1


def main() -> int:
    """Run the torque-margin payload sweep."""
    return run_sweep()


if __name__ == "__main__":
    raise SystemExit(main())
