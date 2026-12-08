"""Mode A torque-control curriculum lab: P vs. PD vs. PID crouched standing."""

from sim.duck import build_model
from sim.hal import SimHAL
from sim.pid import JointPID
from sim.rollout import HEAD_BUDGET_G, run_standing_rollout

PAYLOADS_G = (0, HEAD_BUDGET_G)
CONTROLLERS: tuple[tuple[str, float, float, float, bool], ...] = (
    ("P  (15, 0,  0.0)", 15.0, 0.0, 0.0, False),
    ("PD (15, 0,  0.6)", 15.0, 0.0, 0.6, True),
    ("PID(15, 15, 0.6)", 15.0, 15.0, 0.6, True),
)


def run_lab() -> int:
    """Compare P, PD, and PID on Mode A motors at +0g and +100g head payload."""
    ok = True
    for head_g in PAYLOADS_G:
        model = build_model("motor", head_delta_kg=head_g / 1000.0)
        for label, kp, ki, kd, must_pass in CONTROLLERS:
            res = run_standing_rollout(SimHAL(model), JointPID(kp, ki, kd))
            if must_pass and not res.passed:
                ok = False
            status = "PASS" if res.passed else "FAIL"
            print(
                f"head+{head_g:3d}g | {label} | fell={str(res.fell):5s} "
                f"col={str(res.self_col):5s} warn={str(res.warned):5s} "
                f"peak={res.peak_pct:4.1f}% rms={res.rms_pct:4.1f}% "
                f"err_rms={res.err_rms:.4f} rad | {status}"
            )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_lab())
