# SPDX-License-Identifier: Apache-2.0
"""50 Hz control loop shared by the simulator and the hardware (no MuJoCo at import time).

Software faults (`estop`, `low_volts`, `hot`, `fall`, `imu_stale`, ...) supplement and NEVER
replace the latching hardware E-stop that cuts the 2S servo rail directly (`docs/ADR-0001.md`).
"""

from __future__ import annotations

import argparse
import contextlib
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import numpy as np

from rl.spec import (
    ACTION_DIM,
    COMMANDS,
    CTRL_HZ,
    GaitTable,
    apply_residual,
    base_targets,
    build_obs,
    make_reference_gaits,
)
from sim.hal import CROUCH_POSE, JOINTS, Obs, is_tilted, pack_joints, require_real

SOFT_FAULTS = frozenset({"imu_stale", "bus", "servo", "low_volts", "hot"})
FATAL_FAULTS = frozenset({"estop", "pico", "fall", "sim_fall"})
CROUCH_HOME: dict[str, float] = {**dict.fromkeys(JOINTS, 0.0), **CROUCH_POSE}


class Robot(Protocol):
    """What the loop needs from a robot; `StsRobot` and `SimRobot` both satisfy it."""

    def read(self) -> Obs: ...
    def tick(self, targets: Mapping[str, float]) -> Obs: ...
    def torque(self, on: bool) -> None: ...
    def fault(self) -> str | None: ...
    def close(self) -> None: ...


class Policy(Protocol):
    def act(self, obs: np.ndarray) -> np.ndarray: ...


class TickSink(Protocol):
    def record(
        self,
        obs: Obs,
        *,
        action: Sequence[float] | None = None,
        targets: Mapping[str, float] | None = None,
        volts: float | None = None,
        temp_c: float | None = None,
        why: str | None = None,
    ) -> None: ...


class Stats(NamedTuple):
    """Per-tick work time (excluding realtime sleep); late means over the 1/CTRL_HZ budget."""

    ticks: int
    late_ticks: int
    max_work_ms: float
    p99_work_ms: float


class RampAbort(RuntimeError):
    """`ramp_to` stopped on a fault; `reason` is the label `run` reports.

    `torque_on` is False when the ramp was refused before torque was enabled.
    """

    def __init__(self, reason: str, *, torque_on: bool = True) -> None:
        super().__init__(f"ramp_to aborted on {reason}")
        self.reason = reason
        self.torque_on = torque_on


class HoldPose:
    """Zero residual: the robot follows the base (crouch or reference gait) targets unchanged."""

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(ACTION_DIM, dtype=np.float32)


class HeadWave(HoldPose):
    """Zero leg residual plus a gentle head sine, for bench direction and loop-timing checks."""

    def __init__(self, amp: float = 0.2, freq_hz: float = 0.5) -> None:
        # Lazy: keeps `electronics` out of the training container, which imports this module.
        from runtime.config import DEFAULT_JOINT_LIMITS

        self.amp = require_real(amp, "amp", gt=0.0, hi=DEFAULT_JOINT_LIMITS["head_pitch"][1])
        self.freq_hz = require_real(freq_hz, "freq_hz", gt=0.0)

    def head_targets(self, t_rel: float) -> dict[str, float]:
        """Pass as `run(head_fn=...)`."""
        angle = self.amp * math.sin(2.0 * math.pi * self.freq_hz * t_rel)
        return {"head_yaw": angle, "head_pitch": angle}


def _n_ticks(seconds: float) -> int:
    return max(1, int(round(seconds * CTRL_HZ)))


def _sleep_out_tick(start: float) -> None:
    time.sleep(max(0.0, start + 1.0 / CTRL_HZ - time.perf_counter()))


def _smooth_poses(
    q0: np.ndarray, q1: np.ndarray, seconds: float, realtime: bool
) -> Iterator[dict[str, float]]:
    """Yield smoothstep waypoints from q0 (exclusive) to q1, one per control tick."""
    steps = _n_ticks(seconds)
    for k in range(1, steps + 1):
        start = time.perf_counter()
        s = k / steps
        q = q0 + s * s * (3.0 - 2.0 * s) * (q1 - q0)
        yield dict(zip(JOINTS, q.tolist(), strict=True))
        if realtime:
            _sleep_out_tick(start)


def _fault_or_fall(robot: Robot, obs: Obs, *, check_tilt: bool = True) -> str | None:
    """Fatal fault, tilt, soft fault, then missing IMU: a soft fault never hides a fall."""
    fault = robot.fault()
    if fault in FATAL_FAULTS:
        return fault
    if check_tilt and obs.gravity is not None and is_tilted(obs.gravity):
        return "fall"
    if fault is None and check_tilt and obs.gravity is None:
        return "imu_stale"
    return fault


def ramp_to(
    robot: Robot,
    target_pose: Mapping[str, float],
    seconds: float = 3.0,
    *,
    realtime: bool = False,
    check_tilt: bool = True,
) -> None:
    """Enable torque and smoothstep from the present pose to `target_pose`.

    Raises `RampAbort` (a RuntimeError) on any fault, fall or (with `check_tilt`) missing IMU,
    leaving torque as it is: the caller owns torque-off. Anything seen before enabling leaves
    torque untouched. Software checks never replace the latching hardware E-stop.
    """
    seconds = require_real(seconds, "seconds", gt=0.0)
    goal = pack_joints(dict(target_pose), "target_pose")
    obs = robot.read()  # hold-before-enable: never enable torque before the present pose is read
    if (fault := _fault_or_fall(robot, obs, check_tilt=check_tilt)) is not None:
        raise RampAbort(fault, torque_on=False)
    robot.torque(True)
    for pose in _smooth_poses(obs.qpos, goal, seconds, realtime):
        obs = robot.tick(pose)
        if (fault := _fault_or_fall(robot, obs, check_tilt=check_tilt)) is not None:
            raise RampAbort(fault, torque_on=True)


def ease_down(
    robot: Robot, seconds: float = 1.5, *, realtime: bool = False, check_tilt: bool = True
) -> None:
    """Best-effort smoothstep to the home crouch after a soft fault; the caller cuts torque.

    Returns early on a fatal fault, a fall, Ctrl-C or a failing bus, so it never blocks torque-off.
    """
    seconds = require_real(seconds, "seconds", gt=0.0)
    try:
        obs = robot.read()
        for pose in _smooth_poses(obs.qpos, pack_joints(CROUCH_HOME), seconds, realtime):
            if _fault_or_fall(robot, obs, check_tilt=check_tilt) in FATAL_FAULTS:
                return
            obs = robot.tick(pose)
    except (KeyboardInterrupt, OSError, RuntimeError, ValueError):
        return


def gaits_from_manifest(manifest: Mapping[str, Any] | None) -> dict[str, GaitTable]:
    """Return the deployment manifest's `walk_gait` as `run` gaits, or {} if it has none."""
    if manifest is None or manifest.get("walk_gait") is None:
        return {}
    return {"walk": GaitTable.from_dict(manifest["walk_gait"])}


def run(
    robot: Robot,
    policy: Policy,
    cmd: Sequence[float],
    *,
    seconds: float,
    gaits: Mapping[str, Any] = (),
    ramp_s: float = 0.0,
    realtime: bool = False,
    ease_on_soft_fault: bool = False,
    check_tilt: bool = True,
    log: TickSink | None = None,
    head_fn: Callable[[float], Mapping[str, float]] | None = None,
) -> tuple[str, Stats]:
    """Run `policy` residuals on the base targets for `seconds`; return (reason, Stats).

    `reason` is "ok", "interrupt", or the fault that stopped the loop. With `ramp_s > 0` the robot
    is torqued on and ramped to the home crouch first; with 0 the caller must already hold it there
    with torque on. Torque-off is always attempted on exit; its errors propagate unless another
    exception is already propagating. Phase time follows `Obs.t`, so delayed observations delay the
    phase too. Empty `gaits` fall back to the policy manifest's `walk_gait`.

    Software faults supplement and NEVER replace the latching hardware E-stop cutting the 2S servo
    rail directly (`docs/ADR-0001.md`).
    """
    seconds = require_real(seconds, "seconds", gt=0.0)
    ramp_s = require_real(ramp_s, "ramp_s", lo=0.0)
    if not gaits:
        gaits = gaits_from_manifest(getattr(policy, "manifest", None))
    base_targets(0.0, cmd, gaits)  # reject a bad command or missing gait before any torque
    prev_a = np.zeros(ACTION_DIM, dtype=np.float32)
    work_ms: list[float] = []
    reason = "error"
    torque_enabled = ramp_s == 0.0
    body_exc: BaseException | None = None
    try:
        if ramp_s > 0.0:
            ramp_to(robot, CROUCH_HOME, ramp_s, realtime=realtime, check_tilt=check_tilt)
            torque_enabled = True
        obs = robot.read()
        t0 = obs.t
        for _ in range(_n_ticks(seconds)):
            start = time.perf_counter()
            # Before `policy.act`: covers tick 0 and faults raised during the realtime sleep.
            if (pre := _fault_or_fall(robot, obs, check_tilt=check_tilt)) is not None:
                reason = pre
                break
            if obs.gravity is None or obs.gyro is None:
                reason = "imu_stale"
                break
            t_rel = obs.t - t0
            prev_a = np.asarray(policy.act(build_obs(obs, prev_a, t_rel, cmd)), dtype=np.float32)
            targets = apply_residual(base_targets(t_rel, cmd, gaits), prev_a)
            if head_fn is not None:
                targets.update(head_fn(t_rel))
            obs = robot.tick(targets)
            stop = _fault_or_fall(robot, obs, check_tilt=check_tilt)
            if log is not None:
                log.record(
                    obs,
                    action=prev_a,
                    targets=targets,
                    volts=getattr(robot, "last_min_volts", None),  # hardware telemetry only
                    temp_c=getattr(robot, "last_max_temp_c", None),
                    why=stop,
                )
            work_ms.append((time.perf_counter() - start) * 1000.0)
            if stop is not None:
                reason = stop
                break
            if realtime:
                _sleep_out_tick(start)
        else:
            reason = "ok"
    except RampAbort as abort:
        reason, torque_enabled = abort.reason, abort.torque_on
    except KeyboardInterrupt:
        reason = "interrupt"
    except BaseException as exc:
        body_exc = exc
        raise
    finally:
        try:
            if ease_on_soft_fault and torque_enabled and reason in SOFT_FAULTS:
                ease_down(robot, realtime=realtime, check_tilt=check_tilt)
        finally:
            try:
                robot.torque(False)
            except (OSError, TimeoutError, RuntimeError):
                if body_exc is None:  # never mask the exception already propagating
                    raise
    return reason, Stats(
        ticks=len(work_ms),
        late_ticks=sum(w > 1000.0 / CTRL_HZ for w in work_ms),
        max_work_ms=max(work_ms, default=0.0),
        p99_work_ms=float(np.percentile(work_ms, 99)) if work_ms else 0.0,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m runtime.loop``."""
    ap = argparse.ArgumentParser(prog="python -m runtime.loop", description=__doc__)
    ap.add_argument("--sim", action="store_true", required=True, help="run in SimHAL")
    ap.add_argument("--policy", default="hold", help="'hold', 'head_wave', or an .onnx/.json path")
    ap.add_argument("--cmd", choices=tuple(COMMANDS), default="stand")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--delay-ticks", type=int, default=0)
    ap.add_argument("--log", type=Path, help="write per-tick JSONL telemetry here")
    args = ap.parse_args(argv)

    from runtime.sim_robot import SimRobot
    from sim.duck import build_model
    from sim.lqr import settle

    head_fn = None
    if args.policy == "hold":
        policy: Policy = HoldPose()
    elif args.policy == "head_wave":
        policy = HeadWave()
        head_fn = policy.head_targets
    else:
        from rl.policy import load_policy

        policy = load_policy(args.policy)

    gaits = gaits_from_manifest(getattr(policy, "manifest", None))
    model = build_model("position")
    robot = SimRobot(settle(model, "position"), delay_ticks=args.delay_ticks)
    sink: contextlib.AbstractContextManager = contextlib.nullcontext()
    if args.log:
        from runtime.log import TickLog  # the loop itself only needs TickSink

        sink = TickLog(args.log)
    with sink as log:
        reason, stats = run(
            robot,
            policy,
            COMMANDS[args.cmd],
            seconds=args.seconds,
            gaits=gaits or make_reference_gaits(model),
            log=log,
            head_fn=head_fn,
        )
    robot.close()
    print(
        f"reason={reason} ticks={stats.ticks} late={stats.late_ticks} "
        f"max_work_ms={stats.max_work_ms:.2f} p99_work_ms={stats.p99_work_ms:.2f} "
        f"dist_x_m={robot.dist_x_m():.3f}"
    )
    return 0 if reason == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
