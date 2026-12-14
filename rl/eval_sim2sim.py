"""Deployment-path gate: run a 50 Hz policy through SimHAL (MuJoCo C) and score the rollout.

Validates ONNX + SimHAL + portable observations + 50 Hz zero-order hold; it is not a
cross-engine sim-to-sim transfer test.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple, Protocol

import mujoco
import numpy as np

from rl.spec import (
    ACTION_DIM,
    COMMANDS,
    SUBSTEPS,
    apply_residual,
    base_targets,
    build_obs,
    make_reference_gaits,
)
from sim.duck import RAMP_S, build_model
from sim.hal import JOINTS
from sim.lqr import settle
from sim.rollout import (
    DEFAULT_PUSHES,
    MAX_PEAK_PCT,
    MAX_RMS_PCT,
    Push,
    has_fallen,
    max_pct,
    push_at,
)

WALK_CMD = COMMANDS["walk"]
MIN_WALK_DIST_M = 0.10
MIN_UPRIGHT_S = 5.0
SCENARIO_STAND = "stand +0g"
SCENARIO_WALK = "walk vx=0.1 +0g"
SCENARIO_PUSH = "walk +0g + pushes"
SCENARIO_HEAD_100G = "walk +100g"


class Policy(Protocol):
    def act(self, obs: np.ndarray) -> np.ndarray: ...


class ScenarioResult(NamedTuple):
    """Metrics and pass/fail for one policy rollout; `gating=False` rows are report-only."""

    name: str
    gating: bool
    upright_s: float
    dist_x_m: float
    peak_pct: float
    peak_joint: str
    rms_pct: float
    rms_joint: str
    fell: bool
    self_col: bool
    warned: bool
    passed: bool


def eval_scenario(
    policy: Policy,
    *,
    name: str,
    cmd: tuple[float, float, float],
    head_delta_kg: float = 0.0,
    pushes: Sequence[Push] = (),
    duration_s: float = 8.0,
    min_upright_s: float = MIN_UPRIGHT_S,
    min_dist_x_m: float | None = None,
    gating: bool = True,
) -> ScenarioResult:
    """Roll `policy` from the settled crouch for `duration_s` and score it against the gates."""
    if isinstance(duration_s, bool) or not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(f"duration_s must be finite and > 0, got {duration_s!r}")

    model = build_model("position", head_delta_kg=head_delta_kg)
    hal = settle(model, "position")
    steps = int(duration_s / hal.dt)
    if steps < 1:
        raise ValueError(f"duration_s ({duration_s}) yields < 1 control step at dt={hal.dt}")

    t0 = hal.read_obs().t
    gaits = make_reference_gaits(model)
    base_adr = int(model.jnt_qposadr[model.body_jntadr[hal.base_id]])
    start_x = float(hal.data.qpos[base_adr])

    measure_start = int(RAMP_S / hal.dt)
    peak = np.zeros(len(JOINTS))
    sq_force = np.zeros(len(JOINTS))
    prev_a = np.zeros(ACTION_DIM, dtype=np.float32)
    fell = self_col = False
    upright_s = duration_s

    for k in range(steps):
        t_rel = hal.data.time - t0
        if k % SUBSTEPS == 0:
            prev_a = policy.act(build_obs(hal, prev_a, t_rel, cmd))
            hal.apply_targets(apply_residual(base_targets(t_rel, cmd, gaits), prev_a))
        fx, fy = push_at(t_rel, pushes)
        hal.data.xfrc_applied[hal.trunk_id, :2] = (fx, fy)
        mujoco.mj_step(model, hal.data)
        self_col = self_col or hal.has_self_collision()
        if k >= measure_start:
            force = np.abs(hal.data.actuator_force[hal.act_ids])
            peak = np.maximum(peak, force)
            sq_force += force * force
        if has_fallen(hal.read_obs()):
            fell, upright_s = True, hal.data.time - t0
            break
    hal.data.xfrc_applied[hal.trunk_id, :2] = 0.0

    n_meas = max(1, k + 1 - measure_start)
    peak_pct, peak_joint = max_pct(peak)
    rms_pct, rms_joint = max_pct(np.sqrt(sq_force / n_meas))
    dist_x = float(hal.data.qpos[base_adr]) - start_x
    warned = bool(hal.sim_warnings())
    passed = (
        upright_s >= min_upright_s
        and not fell
        and not self_col
        and not warned
        and peak_pct < MAX_PEAK_PCT
        and rms_pct < MAX_RMS_PCT
        and (min_dist_x_m is None or dist_x >= min_dist_x_m)
    )
    return ScenarioResult(
        name, gating, float(upright_s), dist_x, peak_pct, peak_joint, rms_pct, rms_joint,
        fell, self_col, warned, passed,
    )


def run_suite(policy: Policy, *, duration_s: float = 8.0) -> list[ScenarioResult]:
    """Run stand, walk, walk+pushes (gated) and walk+100g (report-only)."""
    scenarios = (
        dict(name=SCENARIO_STAND, cmd=COMMANDS["stand"]),
        dict(name=SCENARIO_WALK, cmd=WALK_CMD, min_dist_x_m=MIN_WALK_DIST_M),
        dict(
            name=SCENARIO_PUSH,
            cmd=WALK_CMD,
            pushes=DEFAULT_PUSHES,
            min_dist_x_m=MIN_WALK_DIST_M,
        ),
        dict(
            name=SCENARIO_HEAD_100G,
            cmd=WALK_CMD,
            head_delta_kg=0.10,
            min_dist_x_m=MIN_WALK_DIST_M,
            gating=False,
        ),
    )
    return [eval_scenario(policy, duration_s=duration_s, **s) for s in scenarios]
