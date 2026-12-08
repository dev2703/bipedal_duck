"""Standing compliance lab: Mode A impedance vs. Mode B admittance honesty table."""

from collections.abc import Sequence
from typing import NamedTuple

from sim.compliance import SUSTAINED_PUSH, ModeAImpedance, ModeBAdmittance
from sim.duck import build_model
from sim.hal import SimHAL
from sim.lqr import StandingLQR
from sim.rollout import DEFAULT_PUSHES, Push, RolloutResult, run_standing_rollout

SCENARIOS: tuple[tuple[str, int, int, bool], ...] = (
    ("Base +0g", 0, 0, True),
    ("Base +100g", 0, 100, False),
    ("Edge +100g", 60, 100, False),
)
DELAY_STEPS = (0, 5, 10)
LQR_LABEL = "Mode A LQR"
IMPEDANCE_LABEL = "Mode A Impedance"
STIFF_LABEL = "Mode B Stiff"
ADMITTANCE_0MS_LABEL = "Mode B Admittance 0ms"


class RowSpec(NamedTuple):
    """Display, gating, and hardware honesty metadata for one compliance table row."""

    label: str
    gating: bool
    caveat: str


def rows_for_dt(dt: float) -> tuple[RowSpec, ...]:
    """Build ordered table row metadata using the active model timestep `dt`."""
    adm_rows = []
    for steps in DELAY_STEPS:
        ms = round(steps * dt * 1000.0)
        if steps == 0:
            caveat = "sim reads exact clipped torque; real servo load is noisy"
        elif ms >= 20:
            caveat = (
                f"{steps}-step torque-readback lag (models 16ms USB-TTL latency timer); "
                "noisy real load"
            )
        else:
            caveat = f"{steps}-step torque-readback bus lag; noisy real load"
        adm_rows.append(RowSpec(f"Mode B Admittance {ms}ms", steps == 0, caveat))
    return (
        RowSpec(LQR_LABEL, True, "stiff reference; needs Mode A torque control"),
        RowSpec(IMPEDANCE_LABEL, True, "sim-only: STS3215 has no torque mode"),
        RowSpec(STIFF_LABEL, True, "kp=15, kv=0.6: uncalibrated pre-SysID baseline"),
        *adm_rows,
    )


def _evaluate(trunk_g: int, head_g: int, pushes: Sequence[Push]) -> dict[str, RolloutResult]:
    """Run all compliance modes on one payload configuration under `pushes`."""
    motor = build_model("motor", trunk_g / 1000.0, head_g / 1000.0)
    position = build_model("position", trunk_g / 1000.0, head_g / 1000.0)
    lqr_hal, imp_hal = SimHAL(motor), SimHAL(motor)
    results = {
        LQR_LABEL: run_standing_rollout(lqr_hal, StandingLQR(motor).bind(lqr_hal), pushes=pushes),
        IMPEDANCE_LABEL: run_standing_rollout(
            imp_hal, ModeAImpedance(motor).bind(imp_hal), pushes=pushes
        ),
        STIFF_LABEL: run_standing_rollout(SimHAL(position), pushes=pushes),
    }
    for steps in DELAY_STEPS:
        adm = ModeBAdmittance(position, delay_steps=steps)
        ms = round(adm.delay_ms)
        results[f"Mode B Admittance {ms}ms"] = run_standing_rollout(
            SimHAL(position), adm, pushes=pushes
        )
    return results


def _print_table(
    title: str, rows: Sequence[RowSpec], results: dict[str, RolloutResult]
) -> None:
    print(f"\n{title}")
    print(f"{'Mode':24s} | Pass  | Peak% | RMS%  | err_rms | Hardware Honesty Caveat")
    for row in rows:
        res = results[row.label]
        status = "PASS" if res.passed else "FAIL"
        note = f"{row.caveat}{'' if row.gating else ' [non-gating]'}"
        if res.fell:
            note = f"FELL; {note}"
        print(
            f"{row.label:24s} | {status:5s} | {res.peak_pct:5.1f} | {res.rms_pct:5.1f} | "
            f"{res.err_rms:.4f}  | {note}"
        )


def _gate(rows: Sequence[RowSpec], results: dict[str, RolloutResult]) -> bool:
    """True iff every gating row passed."""
    return all(results[row.label].passed for row in rows if row.gating)


def run_lab() -> int:
    """Print standard/sustained push tables; return 0 iff gated Base +0g checks hold."""
    rows = rows_for_dt(build_model("position").opt.timestep)
    ok = True
    has_gated = False
    for name, trunk_g, head_g, gated in SCENARIOS:
        tag = "gated" if gated else "informational, not gated"
        standard = _evaluate(trunk_g, head_g, DEFAULT_PUSHES)
        _print_table(f"{name} | standard 2.5N x 0.15s ({tag})", rows, standard)
        if gated:
            has_gated = True
            sustained = _evaluate(trunk_g, head_g, SUSTAINED_PUSH)
            _print_table(f"{name} | sustained 1.5N x 1.0s ({tag})", rows, sustained)
            lqr = sustained[LQR_LABEL]
            imp = sustained[IMPEDANCE_LABEL]
            stiff = sustained[STIFF_LABEL]
            adm0 = sustained[ADMITTANCE_0MS_LABEL]
            more_a = imp.err_rms > lqr.err_rms
            more_b = adm0.err_rms > stiff.err_rms
            ok &= _gate(rows, standard) and _gate(rows, sustained) and more_a and more_b
            print(
                f"\nSustained push compliance ({name}, includes head-bob tracking): "
                f"impedance err_rms {imp.err_rms:.4f} > LQR {lqr.err_rms:.4f}: {more_a}; "
                f"admittance 0ms err_rms {adm0.err_rms:.4f} > stiff {stiff.err_rms:.4f}: {more_b}"
            )
    ok &= has_gated
    print(f"\nOverall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_lab())
