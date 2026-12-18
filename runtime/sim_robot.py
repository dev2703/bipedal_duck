# SPDX-License-Identifier: Apache-2.0
"""MuJoCo adapter for `runtime.loop.Robot`: one tick is one zero-order-held 50 Hz control period."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence

import mujoco
import numpy as np

from rl.spec import SUBSTEPS, ObsNoise, Sim2Real
from sim.hal import RAMP_S, Obs, SimHAL, require_real
from sim.rollout import Push, StallMeter, has_fallen, push_at


class SimRobot:
    """Drive a Mode B `SimHAL` as a robot, adding pushes, torque metering and fall detection.

    Time starts at construction: push times, `measure_after_s`, `upright_s` and `dist_x_m` are all
    relative to the HAL state passed in. `delay_ticks` returns observations that many ticks old
    (including `Obs.t`) and stacks on `imu_delay_ticks`; `action_delay_ticks` and `obs_noise`
    model actuator latency and sensor noise. A fallen sim stops advancing.
    """

    def __init__(
        self,
        hal: SimHAL,
        *,
        pushes: Sequence[Push] = (),
        meter: StallMeter | None = None,
        delay_ticks: int = 0,
        imu_delay_ticks: int = 0,
        action_delay_ticks: int = 0,
        obs_noise: ObsNoise | None = None,
        seed: int = 0,
        measure_after_s: float = RAMP_S,
        check_sim_fall: bool = True,
    ) -> None:
        if not isinstance(delay_ticks, int) or isinstance(delay_ticks, bool) or delay_ticks < 0:
            raise ValueError(f"delay_ticks must be a non-negative int: {delay_ticks!r}")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"seed must be a non-negative int: {seed!r}")
        if obs_noise is not None and not isinstance(obs_noise, ObsNoise):
            raise TypeError(f"obs_noise must be ObsNoise or None, got {type(obs_noise).__name__}")
        measure_after_s = require_real(measure_after_s, "measure_after_s", lo=0.0)
        self.hal = hal
        self.pushes = tuple(pushes)
        self.meter = meter
        self.check_sim_fall = check_sim_fall
        self.t0 = float(hal.data.time)
        self.substeps = 0
        self.measure_start = int(measure_after_s / hal.dt)
        self.self_collided = False
        self.sim_fell = False
        self.upright_s: float | None = None  # seconds since t0 at the fall; None while upright
        self.torque_enabled = False  # recorded only: the sim's position actuators are always live
        self._x_adr = int(hal.model.jnt_qposadr[hal.model.body_jntadr[hal.base_id]])
        self._start_x = float(hal.data.qpos[self._x_adr])
        self._io = Sim2Real(
            imu_delay_ticks=imu_delay_ticks,
            action_delay_ticks=action_delay_ticks,
            noise=obs_noise,
            rng=None if obs_noise is None else np.random.default_rng(seed),
        )
        obs0 = self._io.observe(hal.read_obs())
        self._history = deque([obs0] * (delay_ticks + 1), maxlen=delay_ticks + 1)

    def read(self) -> Obs:
        return self._history[0]

    def tick(self, targets: Mapping[str, float]) -> Obs:
        """Hold `targets` for SUBSTEPS physics steps and return the (possibly delayed) Obs."""
        if self.sim_fell:
            return self.read()
        hal = self.hal
        if (cmd := self._io.command(dict(targets))) is not None:
            hal.apply_targets(cmd)
        for _ in range(SUBSTEPS):
            t_rel = float(hal.data.time) - self.t0
            hal.data.xfrc_applied[hal.trunk_id, :2] = push_at(t_rel, self.pushes)
            mujoco.mj_step(hal.model, hal.data)
            self.self_collided = self.self_collided or hal.has_self_collision()
            live = hal.read_obs()
            if self.meter is not None and self.substeps >= self.measure_start:
                self.meter.add(hal.data.actuator_force[hal.act_ids])
            self.substeps += 1
            if self.check_sim_fall and has_fallen(live):
                self.sim_fell = True
                self.upright_s = float(hal.data.time) - self.t0
                break
        hal.data.xfrc_applied[hal.trunk_id, :2] = 0.0
        self._history.append(self._io.observe(live))
        return self.read()

    def torque(self, on: bool) -> None:
        self.torque_enabled = on

    def fault(self) -> str | None:
        return "sim_fall" if self.sim_fell else None

    def close(self) -> None:
        self.hal.data.xfrc_applied[self.hal.trunk_id, :2] = 0.0

    def dist_x_m(self) -> float:
        """World-frame x travel of the trunk root since construction."""
        return float(self.hal.data.qpos[self._x_adr]) - self._start_x
