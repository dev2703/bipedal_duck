"""Torque-margin payload sweep for crouched standing."""

from sim.duck import build_model
from sim.hal import SimHAL
from sim.rollout import HEAD_BUDGET_G, RolloutResult, run_standing_rollout

SKUS = (("Base (Pi0 +0g)", 0), ("Edge (Pi5 +60g)", 60))
HEAD_STEPS_G = range(0, 301, 50)


def run_rollout(trunk_g: int, head_g: int, duration_s: float = 10.0) -> RolloutResult:
    """Simulate Mode B crouched standing with head bob and 2.5N pushes."""
    hal = SimHAL(build_model("position", trunk_g / 1000.0, head_g / 1000.0))
    return run_standing_rollout(hal, duration_s=duration_s)


def run_sweep() -> int:
    """Print Base vs. Edge sweep table and return 0 if all steps <= HEAD_BUDGET_G pass."""
    budget_ok = True
    for sku, trunk_g in SKUS:
        max_pass: int | None = None
        for head_g in HEAD_STEPS_G:
            res = run_rollout(trunk_g, head_g)
            if res.passed:
                max_pass = head_g
            elif head_g <= HEAD_BUDGET_G:
                budget_ok = False
            status = "PASS" if res.passed else "FAIL"
            print(
                f"{sku:16s} head+{head_g:3d}g | fell={str(res.fell):5s} "
                f"col={str(res.self_col):5s} warn={str(res.warned):5s} "
                f"peak={res.peak_pct:4.1f}% ({res.peak_joint:15s}) "
                f"rms={res.rms_pct:4.1f}% ({res.rms_joint:15s}) | {status}"
            )
        summary = (
            f"=> {sku}: max passing head payload = +{max_pass}g\n"
            if max_pass is not None
            else f"=> {sku}: ALL FAILED\n"
        )
        print(summary)
    return 0 if budget_ok else 1


if __name__ == "__main__":
    raise SystemExit(run_sweep())
