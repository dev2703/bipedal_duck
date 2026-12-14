"""Deployment-path gate: run a 50 Hz policy through SimHAL (MuJoCo C) and score the rollout.

Validates ONNX + SimHAL + portable observations + 50 Hz zero-order hold; it is not a
cross-engine sim-to-sim transfer test.
"""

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
from sim.duck import build_model
from sim.hal import RAMP_S, require_real
from sim.lqr import settle
from sim.rollout import (
    DEFAULT_PUSHES,
    MAX_PEAK_PCT,
    MAX_RMS_PCT,
    Push,
    StallMeter,
    has_fallen,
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
    duration_s = require_real(duration_s, "duration_s", gt=0.0)

    model = build_model("position", head_delta_kg=head_delta_kg)
    hal = settle(model, "position")
    steps = int(duration_s / hal.dt)
    if steps < 1:
        raise ValueError(f"duration_s ({duration_s}) yields < 1 control step at dt={hal.dt}")

    obs = hal.read_obs()
    t0 = obs.t
    gaits = make_reference_gaits(model)
    base_adr = int(model.jnt_qposadr[model.body_jntadr[hal.base_id]])
    start_x = float(hal.data.qpos[base_adr])

    measure_start = int(RAMP_S / hal.dt)
    meter = StallMeter()
    prev_a = np.zeros(ACTION_DIM, dtype=np.float32)
    fell = self_col = False
    upright_s = duration_s

    for k in range(steps):
        t_rel = hal.data.time - t0
        if k % SUBSTEPS == 0:
            prev_a = policy.act(build_obs(obs, prev_a, t_rel, cmd))
            hal.apply_targets(apply_residual(base_targets(t_rel, cmd, gaits), prev_a))
        fx, fy = push_at(t_rel, pushes)
        hal.data.xfrc_applied[hal.trunk_id, :2] = (fx, fy)
        mujoco.mj_step(model, hal.data)
        self_col = self_col or hal.has_self_collision()
        obs = hal.read_obs()
        if k >= measure_start:
            meter.add(obs.torque)
        if has_fallen(obs):
            fell, upright_s = True, hal.data.time - t0
            break
    hal.data.xfrc_applied[hal.trunk_id, :2] = 0.0

    peak_pct, peak_joint = meter.peak_pct()
    rms_pct, rms_joint = meter.rms_pct()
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
