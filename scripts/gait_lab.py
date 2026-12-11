"""Gait lab: kinematic gates for the open-loop gait generator + non-gating Mode B replay probe."""

from sim.duck import build_model
from sim.gait import (
    MAX_CLOSURE_ERR_RAD,
    MIN_CLEARANCE_RATIO,
    GaitReport,
    GaitSpec,
    generate_gait,
    inspect_gait,
)
from sim.hal import STS3215_MAX_VEL_RAD_S

SUITE: tuple[tuple[str, GaitSpec], ...] = (
    ("march", GaitSpec(0.0, 0.0, 0.0)),
    ("walk_fwd", GaitSpec(0.10, 0.0, 0.0)),
    ("strafe", GaitSpec(0.0, 0.05, 0.0)),
    ("turn", GaitSpec(0.0, 0.0, 0.30)),
)

HEADER = f"""\
Gait lab: open-loop gait generation (Slice 2d)

GATING (kinematic, must hold for every command):
  - Mode B joint limits respected at every sample (Margin = smallest remaining limit margin)
  - no self-collision along the whole cycle
  - max joint velocity < STS3215_MAX_VEL_RAD_S ({STS3215_MAX_VEL_RAD_S:.1f} rad/s, est. no-load)
  - periodic closure < {MAX_CLOSURE_ERR_RAD:.0e} (cycle end state == cycle start state)
  - swing-foot clearance at the marker origin >= {MIN_CLEARANCE_RATIO:.1f} * step_height
  - IK errors (IKErr) within tolerance

NON-GATING honesty probe (OL_*): the same trajectory replayed open-loop through the
Mode B position model with no balance feedback. Informational only; never fails the lab.
"""

FOOTNOTE = f"""\
Honesty notes:
  (a) Clear(orig) is measured at the foot marker origin. The foot_assembly sole sits slightly
      lower because of max_foot_roll_rad, so true sole clearance differs from this column.
  (b) Step height (1.2-2 cm at P=0.8, depending on command) is capped by the STS3215
      ~{STS3215_MAX_VEL_RAD_S:.1f} rad/s (est.) no-load velocity limit, not by geometry; the real
      servo loses speed under load.
  (c) Open-loop Mode B playback saturates peak stall torque (100%) and walk_fwd drifts backward
      without balance feedback. That is expected, and is why Slice 5 closed-loop RL is required.
"""

COLUMNS = (
    ("Cmd", "{:<9s}"),
    ("KinPass", "{:<7s}"),
    ("Margin", "{:>8s}"),
    ("MaxVel", "{:>7s}"),
    ("Clear(orig)", "{:>11s}"),
    ("IKErr", "{:>9s}"),
    ("Closure", "{:>9s}"),
    ("FootRoll", "{:>8s}"),
    ("SelfCol", "{:<7s}"),
    ("OL_Surv", "{:>7s}"),
    ("OL_Peak%", "{:>8s}"),
    ("OL_RMS%", "{:>7s}"),
    ("OL_DistX", "{:>8s}"),
)


def _format_row(name: str, r: GaitReport) -> str:
    ol_surv = (
        f"FELL@{r.open_loop_survived_s:.1f}"
        if r.open_loop_fell
        else f"{r.open_loop_survived_s:.2f}s"
    )
    cells = (
        name,
        "PASS" if r.kinematic_passed else "FAIL",
        f"{r.min_limit_margin_rad:.3f}",
        f"{r.max_joint_vel:.2f}",
        f"{r.clearance_m:.4f}",
        f"{r.ik_pos_err_m:.1e}",
        f"{r.closure_err_rad:.1e}",
        f"{r.max_foot_roll_rad:.3f}",
        "YES" if r.self_col else "no",
        ol_surv,
        f"{r.open_loop_peak_pct:.1f}",
        f"{r.open_loop_rms_pct:.1f}",
        f"{r.open_loop_dist_x:+.3f}",
    )
    return " | ".join(fmt.format(cell) for (_, fmt), cell in zip(COLUMNS, cells, strict=True))


def run_lab() -> int:
    """Print the gait table; return 0 iff every SUITE row passes its kinematic gates."""
    model = build_model("position")
    print(HEADER)
    head = " | ".join(fmt.format(title) for title, fmt in COLUMNS)
    print(head)
    print("-" * len(head))
    ok = True
    for name, spec in SUITE:
        report = inspect_gait(model, generate_gait(model, spec))
        print(_format_row(name, report))
        ok &= report.kinematic_passed
    print()
    print(FOOTNOTE)
    print(f"Overall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_lab())
