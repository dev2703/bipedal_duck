# SPDX-License-Identifier: Apache-2.0
"""Deployment-path gate: run a 50 Hz policy through SimHAL (MuJoCo C) and score the rollout.

Validates ONNX + SimHAL + portable observations + 50 Hz zero-order hold; it is not a
cross-engine sim-to-sim transfer test.
"""

from collections.abc import Sequence
from typing import NamedTuple

from rl.spec import COMMANDS, ObsNoise, make_reference_gaits
from runtime.loop import Policy, run
from runtime.sim_robot import SimRobot
from sim.duck import build_model
from sim.hal import RAMP_S, require_real
from sim.lqr import settle
from sim.rollout import (
    DEFAULT_PUSHES,
    MAX_PEAK_PCT,
    MAX_RMS_PCT,
    PUSH_N,
    PUSH_X_T,
    PUSH_Y_T,
    Push,
    StallMeter,
)

WALK_CMD = COMMANDS["walk"]
MIN_WALK_DIST_M = 0.10
MIN_UPRIGHT_S = 5.0
SCENARIO_STAND = "stand +0g"
SCENARIO_WALK = "walk vx=0.1 +0g"
SCENARIO_PUSH = "walk +0g + pushes"
SCENARIO_HEAD_100G = "walk +100g"
STRESS_NOISE = ObsNoise(
    gravity=0.05, gyro=0.10, qpos=0.03, qvel=0.10
)  # est. MuJoCo Playground (Apache-2.0) / nominal sensor-noise scale; bench-unverified
CAD_HEAD_KG = 0.0766  # est. head mass_kg from make cad (76.55 g), point payload
STRESS_PUSH_S = 0.20
STRESS_PUSH_TIMES = (PUSH_X_T, PUSH_Y_T)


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
    imu_delay_ticks: int = 0,
    action_delay_ticks: int = 0,
    obs_noise: ObsNoise | None = None,
    seed: int = 0,
) -> ScenarioResult:
    """Roll `policy` from the settled crouch for `duration_s` and score it against the gates."""
    duration_s = require_real(duration_s, "duration_s", gt=0.0)

    model = build_model("position", head_delta_kg=head_delta_kg)
    hal = settle(model, "position")
    steps = int(duration_s / hal.dt)
    if steps < 1:
        raise ValueError(f"duration_s ({duration_s}) yields < 1 control step at dt={hal.dt}")

    gaits = make_reference_gaits(model)
    meter = StallMeter()
    robot = SimRobot(
        hal,
        pushes=pushes,
        meter=meter,
        measure_after_s=RAMP_S,
        imu_delay_ticks=imu_delay_ticks,
        action_delay_ticks=action_delay_ticks,
        obs_noise=obs_noise,
        seed=seed,
    )
    reason, _ = run(
        robot, policy, cmd, seconds=duration_s, gaits=gaits,
        ramp_s=0.0, realtime=False, ease_on_soft_fault=False, check_tilt=False,
    )
    if reason == "interrupt":  # `run` absorbs Ctrl-C; a truncated rollout must not be scored
        raise KeyboardInterrupt
    if reason not in ("ok", "sim_fall"):  # loop/config/IMU faults must never produce a score
        raise RuntimeError(f"eval_scenario {name!r} stopped unexpectedly: reason={reason!r}")
    fell, self_col = robot.sim_fell, robot.self_collided
    upright_s = robot.upright_s if fell else duration_s

    peak_pct, peak_joint = meter.peak_pct()
    rms_pct, rms_joint = meter.rms_pct()
    dist_x = robot.dist_x_m()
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


def run_stress_suite(
    policy: Policy, *, duration_s: float = 8.0, seed: int = 0
) -> list[ScenarioResult]:
    """Run 9 report-only sensitivity scenarios (latency, obs noise, CAD head, 4-dir pushes)."""
    push_dirs = (
        ("+x", (PUSH_N, 0.0)),
        ("-x", (-PUSH_N, 0.0)),
        ("+y", (0.0, PUSH_N)),
        ("-y", (0.0, -PUSH_N)),
    )
    scenarios = [
        dict(name="stand imu+1t", cmd=COMMANDS["stand"], imu_delay_ticks=1, gating=False),
        dict(name="stand act+1t", cmd=COMMANDS["stand"], action_delay_ticks=1, gating=False),
        dict(
            name="stand noise",
            cmd=COMMANDS["stand"],
            obs_noise=STRESS_NOISE,
            seed=seed,
            gating=False,
        ),
        dict(
            name="walk noise",
            cmd=WALK_CMD,
            obs_noise=STRESS_NOISE,
            seed=seed,
            min_dist_x_m=MIN_WALK_DIST_M,
            gating=False,
        ),
        dict(
            name="walk +76.6g CAD",
            cmd=WALK_CMD,
            head_delta_kg=CAD_HEAD_KG,
            min_dist_x_m=MIN_WALK_DIST_M,
            gating=False,
        ),
        *(
            dict(
                name=f"walk push {label}",
                cmd=WALK_CMD,
                pushes=tuple(Push(t, STRESS_PUSH_S, fxy) for t in STRESS_PUSH_TIMES),
                min_dist_x_m=MIN_WALK_DIST_M,
                gating=False,
            )
            for label, fxy in push_dirs
        ),
    ]
    return [eval_scenario(policy, duration_s=duration_s, **s) for s in scenarios]
