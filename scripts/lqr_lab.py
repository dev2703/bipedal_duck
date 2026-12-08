"""Mode A torque-control curriculum lab: Joint PID vs. whole-body CoM-Jacobian LQR."""

from sim.duck import build_model
from sim.hal import SimHAL
from sim.lqr import STRONG_PUSH_N, StandingLQR
from sim.pid import JointPID
from sim.rollout import HEAD_BUDGET_G, PUSH_N, default_pushes, run_standing_rollout

SCENARIOS: tuple[tuple[int, float, bool], ...] = (
    (0, PUSH_N, True),
    (HEAD_BUDGET_G, PUSH_N, True),
    (0, STRONG_PUSH_N, False),
)


def run_lab() -> int:
    """Compare JointPID vs. StandingLQR across payloads and strong pushes."""
    models = {
        hg: build_model("motor", head_delta_kg=hg / 1000.0) for hg in {s[0] for s in SCENARIOS}
    }
    lqrs = {hg: StandingLQR(m) for hg, m in models.items()}

    ok = True
    for head_g, push_n, pid_must_pass in SCENARIOS:
        model = models[head_g]
        controllers = (
            ("PID", JointPID(15.0, 15.0, 0.6), pid_must_pass),
            ("LQR", lqrs[head_g], True),
        )
        for label, policy, must_pass in controllers:
            hal = SimHAL(model)
            ctrl = policy.bind(hal) if isinstance(policy, StandingLQR) else policy
            res = run_standing_rollout(hal, ctrl, pushes=default_pushes(push_n))
            if must_pass and not res.passed:
                ok = False
            status = "PASS" if res.passed else "FAIL"
            print(
                f"head+{head_g:3d}g push={push_n:.1f}N | {label} | fell={str(res.fell):5s} "
                f"col={str(res.self_col):5s} warn={str(res.warned):5s} "
                f"peak={res.peak_pct:5.1f}% rms={res.rms_pct:5.1f}% "
                f"err_rms={res.err_rms:.4f} rad | {status}"
            )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_lab())
