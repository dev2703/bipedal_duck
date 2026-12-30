# SPDX-License-Identifier: Apache-2.0
"""RL policy deployment-path lab: run the ONNX policy through SimHAL and gate the rollouts."""

import argparse
import math
from pathlib import Path

from rl.eval_sim2sim import run_stress_suite, run_suite
from rl.model_card import format_text_table
from rl.policy import load_policy

DEFAULT_POLICY = Path(__file__).resolve().parents[1] / "rl" / "artifacts" / "policy.onnx"
HONESTY_NOTE = (
    "Note: this gate validates the deployment path (ONNX, SimHAL, 50 Hz zero-order hold) "
    "on bare +0g pre-SysID Mode B "
    "(kp=15, flat stall, no latency/backlash, noise-free IMU and encoders; "
    "pass --stress for 1-tick latency, obs noise, CAD head, and 4-dir push sensitivity).\n"
    "It is not a cross-engine sim-to-sim transfer test."
)
STRESS_NOTE = (
    "Note: stress scenarios are report-only (not gated; exit 0) on the deployment path "
    "under synthetic perturbations (not a cross-engine sim-to-sim transfer test)."
)


def run_lab(policy_path: Path, duration_s: float, *, stress: bool = False) -> int:
    """Print the scenario table; return 0 iff every gating scenario passes."""
    if isinstance(duration_s, bool) or not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(f"duration_s must be finite and > 0, got {duration_s!r}")
    if not policy_path.is_file():
        raise SystemExit(f"policy artifact not found: {policy_path}. Run `make rl_train` first.")
    suite = run_stress_suite if stress else run_suite
    results = suite(load_policy(policy_path), duration_s=duration_s)
    print(format_text_table(results))
    print(STRESS_NOTE if stress else HONESTY_NOTE)
    return 0 if all(r.passed for r in results if r.gating) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--stress", action="store_true")
    args = ap.parse_args()
    return run_lab(args.policy, args.duration, stress=args.stress)


if __name__ == "__main__":
    raise SystemExit(main())
