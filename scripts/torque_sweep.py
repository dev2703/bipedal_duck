"""Torque-margin payload sweep for crouched standing (CLI over sim.rollout)."""

from sim.duck import TRUNK_PAYLOAD_POS, build_model
from sim.hal import SimHAL
from sim.rollout import HEAD_BUDGET_G, RolloutResult, budget_ceiling, run_standing_rollout

SKUS = (("Base (Pi0 +0g)", 0), ("Edge (Pi5 +60g)", 60))
HEAD_STEPS_G = range(0, 301, 50)
SENSITIVITY_SKU = SKUS[1]
SENSITIVITY_X = (-0.04, 0.0, 0.04)

__all__ = ["HEAD_BUDGET_G", "HEAD_STEPS_G", "SKUS", "run_rollout", "run_sweep"]


def run_rollout(
    trunk_g: int,
    head_g: int,
    duration_s: float = 10.0,
    *,
    trunk_payload_pos: tuple[float, float, float] = TRUNK_PAYLOAD_POS,
) -> RolloutResult:
    """Build a payload model and run the standing rollout on it."""
    model = build_model(
        "position", trunk_g / 1000.0, head_g / 1000.0, trunk_payload_pos=trunk_payload_pos
    )
    return run_standing_rollout(SimHAL(model), duration_s)


def _row(label: str, head_g: int, res: RolloutResult) -> str:
    status = "PASS" if res.passed else "FAIL"
    return (
        f"{label:16s} head+{head_g:3d}g | fell={str(res.fell):5s} "
        f"col={str(res.self_col):5s} warn={str(res.warned):5s} "
        f"peak={res.peak_pct:4.1f}% ({res.peak_joint:15s}) "
        f"rms={res.rms_pct:4.1f}% ({res.rms_joint:15s}) | {status}"
    )
  
def run_rollout(trunk_g: int, head_g: int, duration_s: float = 10.0) -> RolloutResult:
    """Simulate Mode B crouched standing with head bob and 2.5N pushes."""
    hal = SimHAL(build_model("position", trunk_g / 1000.0, head_g / 1000.0))
    return run_standing_rollout(hal, duration_s=duration_s)

def run_sweep() -> int:
    """Print Base vs. Edge sweep tables; return 0 if all steps <= HEAD_BUDGET_G pass."""
    budget_ok = True
    for sku, trunk_g in SKUS:
        results: list[tuple[int, bool]] = []
        for head_g in HEAD_STEPS_G:
            res = run_rollout(trunk_g, head_g)
            results.append((head_g, res.passed))
            if not res.passed and head_g <= HEAD_BUDGET_G:
                budget_ok = False
            print(_row(sku, head_g, res))
        ceiling = budget_ceiling(results)
        if ceiling is None:
            print(f"=> {sku}: ALL FAILED\n")
        else:
            print(f"=> {sku}: max passing head payload (all lighter steps pass) = +{ceiling}g\n")

    sku, trunk_g = SENSITIVITY_SKU
    print(
        f"Trunk-placement sensitivity ({sku}, head+{HEAD_BUDGET_G}g): "
        "informational only, does not affect the exit code"
    )
    for x in SENSITIVITY_X:
        pos = (x, TRUNK_PAYLOAD_POS[1], TRUNK_PAYLOAD_POS[2])
        res = run_rollout(trunk_g, HEAD_BUDGET_G, trunk_payload_pos=pos)
        print(f"trunk x={x:+.2f} | {_row(sku, HEAD_BUDGET_G, res)}")
    return 0 if budget_ok else 1


if __name__ == "__main__":
    raise SystemExit(run_sweep())
