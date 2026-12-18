"""Head lab: expression stall gates + ACT-style (chunking + ensembling) gaze policy vs teacher."""

import time

from sim.hal import SimHAL
from sim.head_act import ChunkPolicy, EvalMetrics, collect_demos, evaluate_gaze
from sim.head_ai import EXPRESSIONS, ExpressionPlayer, build_head_model
from sim.rollout import MAX_PEAK_PCT, MAX_RMS_PCT, RolloutResult, run_standing_rollout

EXPRESSION_S = 6.0
SWEEP_ORDER = ("idle", "happy", "alert", "listening", "curious")
SWEEP_DWELL_S = 2.0
FIT_BUDGET_S = 5.0
TEACHER_MAX_ERR_DEG = 5.0
ACT_MARGIN_DEG = 2.0

HEADER = f"""\
Head AI lab: expressions + ACT-style gaze policy (Slice 6)

GATING (mg90s_est=True model, standing, no pushes):
  - every expression and the transition sweep: peak < {MAX_PEAK_PCT:.0f}% and
    RMS < {MAX_RMS_PCT:.0f}% of stall over all 16 joints, no fall, no self-collision,
    no MuJoCo warning
  - demos + closed-form chunk fit in < {FIT_BUDGET_S:.0f} s
  - teacher mean gaze error < {TEACHER_MAX_ERR_DEG:.0f} deg; ACT (chunk + temporal ensemble)
    within teacher + {ACT_MARGIN_DEG:.0f} deg and passing the same stall gates

NON-GATING honesty rows: MG90S est. off (default STS3215 armature/friction on the antennas),
ACT without ensembling, ACT with chunk size 1. Reported, never fail the lab.
"""

FOOTNOTE = """\
Honesty notes:
  (a) Antenna armature/friction are est. MG90S values (0.002 / 0.01), not bench-measured.
  (b) The default-parameter rows show why: STS3215-class antenna friction alone eats a large
      share of the 0.20 N.m MG90S stall.
  (c) This implements ACT's action chunking and temporal ensembling only: no CVAE, no
      transformer, no camera pixels; the policy is a closed-form ridge fit to a scripted teacher.
"""

EXPR_COLUMNS = f"{'Row':34s} | Pass  | Peak% | RMS%  | Notes"
ACT_COLUMNS = f"{'Policy':34s} | Pass  | Err(deg) | Peak% | RMS%  | Notes"


def _expression_rollout(name: str | None, *, mg90s_est: bool) -> RolloutResult:
    """Roll out one expression, or (name=None) the timed transition sweep."""
    hal = SimHAL(build_head_model(mg90s_est=mg90s_est))
    player = ExpressionPlayer.for_hal(hal)
    inner = player.controller()
    first = name or SWEEP_ORDER[0]
    player.set_expression(first, 0.0)

    def controller(targets, obs, dt):
        if name is None:
            player.set_expression(SWEEP_ORDER[int(obs.t / SWEEP_DWELL_S) % len(SWEEP_ORDER)], obs.t)
        return inner(targets, obs, dt)

    duration = SWEEP_DWELL_S * len(SWEEP_ORDER) if name is None else EXPRESSION_S
    return run_standing_rollout(hal, controller, duration_s=duration, pushes=())


def _expression_row(label: str, res: RolloutResult, gating: bool) -> str:
    notes = []
    if res.fell:
        notes.append("FELL")
    if res.self_col:
        notes.append("self-collision")
    if res.warned:
        notes.append("MuJoCo warning")
    notes.append(f"worst {res.peak_joint}" if not res.passed else "")
    notes.append("" if gating else "[non-gating]")
    return (
        f"{label:34s} | {'PASS' if res.passed else 'FAIL':5s} | {res.peak_pct:5.1f} | "
        f"{res.rms_pct:5.1f} | {' '.join(n for n in notes if n)}"
    ).rstrip()


def _act_row(label: str, m: EvalMetrics, ok: bool, note: str) -> str:
    checks = (("FELL", m.fell), ("self-col", m.self_col), ("warn", m.warned))
    flags = [name for name, hit in checks if hit]
    return (
        f"{label:34s} | {'PASS' if ok else 'FAIL':5s} | {m.mean_err_deg:8.2f} | "
        f"{m.peak_pct:5.1f} | {m.rms_pct:5.1f} | {' '.join([*flags, note])}"
    ).rstrip()


def _expression_section() -> bool:
    print(EXPR_COLUMNS)
    print("-" * len(EXPR_COLUMNS))
    ok = True
    for mg90s_est in (True, False):  # the est.-off pass is reported but never gates
        for name in (*EXPRESSIONS, None):
            res = _expression_rollout(name, mg90s_est=mg90s_est)
            label = (name or "transition sweep") + ("" if mg90s_est else " (est. off)")
            print(_expression_row(label, res, mg90s_est))
            ok &= res.passed or not mg90s_est
    return ok


def _act_section() -> bool:
    model = build_head_model(mg90s_est=True)
    start = time.perf_counter()
    demos = collect_demos(model, seed=0)
    policy = ChunkPolicy.fit(demos)
    fit_s = time.perf_counter() - start
    fit_ok = fit_s < FIT_BUDGET_S
    verdict = "PASS" if fit_ok else "FAIL"
    print(f"\nDemos + fit: {fit_s:.2f} s (budget < {FIT_BUDGET_S:.0f} s): {verdict}")

    teacher = evaluate_gaze(model, None, max_err_deg=TEACHER_MAX_ERR_DEG)
    act = evaluate_gaze(model, policy, max_err_deg=teacher.mean_err_deg + ACT_MARGIN_DEG)
    no_ens = evaluate_gaze(model, policy, ensemble=False)
    k1 = evaluate_gaze(model, ChunkPolicy.fit(demos, chunk_size=1))

    print(f"\n{ACT_COLUMNS}\n{'-' * len(ACT_COLUMNS)}")
    teacher_note = f"< {TEACHER_MAX_ERR_DEG:.0f} deg"
    act_note = f"<= teacher + {ACT_MARGIN_DEG:.0f} deg"
    print(_act_row("Teacher (scripted P control)", teacher, teacher.passed, teacher_note))
    print(_act_row("ACT Ensembled (K=10)", act, act.passed, act_note))
    print(_act_row("ACT No-Ensemble (K=10)", no_ens, no_ens.passed, "[non-gating]"))
    print(_act_row("ACT Chunk K=1", k1, k1.passed, "[non-gating]"))
    return fit_ok and teacher.passed and act.passed


def run_lab() -> int:
    """Print expression and gaze tables; return 0 iff every gating check passes."""
    print(HEADER)
    expr_ok = _expression_section()
    act_ok = _act_section()
    print(f"\n{FOOTNOTE}")
    ok = expr_ok and act_ok
    print(f"Overall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_lab())
