# SPDX-License-Identifier: Apache-2.0
"""Vectorized MuJoCo C environment with ThreadPoolExecutor and domain randomization."""

from __future__ import annotations

import contextlib
import copy
import math
import multiprocessing as mp
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from rl.spec import (
    ACTION_DIM,
    COMMANDS,
    CTRL_HZ,
    GAIT_PERIOD_S,
    SUBSTEPS,
    ObsNoise,
    Sim2Real,
    apply_residual,
    base_targets,
    build_obs,
    make_reference_gaits,
)
from sim.duck import build_model
from sim.gait import ReferenceGait
from sim.hal import JOINTS, RAMP_S, STALL_ARR, SimHAL, require_real
from sim.lqr import settle
from sim.rollout import PUSH_DUR_S, PUSH_N, Push, is_fallen, push_at

_CTRL_DT = 1.0 / CTRL_HZ
_STATE_SPEC = mujoco.mjtState.mjSTATE_FULLPHYSICS
_DEFAULT_PAYLOADS = (0.0, 0.05)
_COMMANDS = (COMMANDS["stand"], COMMANDS["walk"])
_CMD_PROBS = np.array([0.3, 0.7], dtype=np.float64)


def _validate_delay_range(pair: tuple[int, int], name: str) -> tuple[int, int]:
    """Return `pair` as (lo, hi) ints with 0 <= lo <= hi; raise ValueError naming `name`."""
    if (
        isinstance(pair, (str, bytes))
        or not isinstance(pair, Sequence)
        or len(pair) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in pair)
        or not 0 <= pair[0] <= pair[1]
    ):
        raise ValueError(f"{name} must be (lo, hi) ints with 0 <= lo <= hi, got {pair!r}")
    return int(pair[0]), int(pair[1])


def _validate_real_range(
    pair: tuple[float, float],
    name: str,
    *,
    lo_min: float,
    strict_lo: bool,
) -> tuple[float, float]:
    """Return `pair` as (lo, hi) finite reals with lo_min <(=) lo <= hi."""
    if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
        raise ValueError(f"{name} must be (lo, hi) finite reals, got {pair!r}")
    lo = require_real(
        pair[0],
        f"{name}[0]",
        lo=None if strict_lo else lo_min,
        gt=lo_min if strict_lo else None,
    )
    hi = require_real(pair[1], f"{name}[1]", lo=lo)
    return lo, hi


@dataclass
class _BaseContext:
    """Immutable per-payload base model, settled physics snapshot, and reference gaits."""

    model: mujoco.MjModel
    settled_state: np.ndarray
    settled_ctrl: np.ndarray
    t0: float
    gaits: dict[str, ReferenceGait]
    base_friction: np.ndarray
    base_gainprm0: np.ndarray
    base_biasprm1: np.ndarray


@dataclass
class _SlotModel:
    """Mutable per-worker model + SimHAL pair bound to one payload mass."""

    ctx: _BaseContext
    model: mujoco.MjModel
    hal: SimHAL
    lf_id: int
    rf_id: int


def _compute_reward(
    *,
    cmd_vx: float,
    upright: float,
    proj_g: np.ndarray,
    vx_feet: float,
    vy_feet: float,
    yaw_rate: float,
    phase: float,
    t_rel_next: float,
    c_l: bool,
    c_r: bool,
    a_clipped: np.ndarray,
    prev_a: np.ndarray,
    peak_ratio: float,
    ep_rms_ratio: float,
    mean_tau_sq: float,
    new_peak_excess: float,
    terminated: bool,
    action_rate_w: float = 0.15,
) -> float:
    """Stage-7 per-step reward; termination overrides every shaping term."""
    if terminated:
        return -20.0
    r_ori = 0.8 * math.exp(-8.0 * float(proj_g[0] ** 2 + proj_g[1] ** 2))
    if cmd_vx > 0.0 and t_rel_next >= RAMP_S:
        airborne = not (c_l or c_r)
        if 0.10 <= phase < 0.40:
            good, bonus = c_l and not c_r, 1.5
        elif 0.60 <= phase < 0.90:
            good, bonus = c_r and not c_l, 1.5
        else:
            good, bonus = c_l and c_r, 0.3
        r_contact = bonus * upright if good else (-0.5 if airborne else 0.0)
    else:
        r_contact = 0.5 * upright if (c_l and c_r) else 0.0
    if cmd_vx > 0.0:
        r_vel = (
            5.0 * upright * math.exp(-((vx_feet - 0.030) ** 2 + 2.0 * (vy_feet**2)) / 0.0005)
            + 25.0 * upright * max(-0.05, min(vx_feet, 0.040))
        )
        p_stand_action = 0.0
    else:
        r_vel = 3.0 * upright * math.exp(-(vx_feet**2 + vy_feet**2) / 0.002)
        p_stand_action = 0.30 * float(np.sum(a_clipped**2))
    p_peak = (
        12.0 * max(0.0, peak_ratio - 0.43)
        + 18.0 * max(0.0, min(peak_ratio, 0.60) - 0.47)
        + 15.0 * new_peak_excess
    )
    p_rms = 6.0 * max(0.0, ep_rms_ratio - 0.26) + 18.0 * (max(0.0, ep_rms_ratio - 0.285) ** 2)
    p_torque = 0.35 * mean_tau_sq
    p_action_rate = action_rate_w * float(np.sum((a_clipped - prev_a) ** 2))
    p_yaw = 0.15 * (yaw_rate**2)
    return max(
        -12.0,
        1.5 * upright + r_vel + r_contact + r_ori
        - p_peak - p_rms - p_torque - p_action_rate - p_stand_action - p_yaw,
    )


class _WorkerState:
    """Per-environment mutable state isolated from other ThreadPoolExecutor workers."""

    def __init__(
        self,
        contexts: dict[float, _BaseContext],
        max_episode_steps: int,
        randomize: bool,
        imu_range: tuple[int, int],
        act_range: tuple[int, int],
        obs_noise: ObsNoise | None,
        push_dur_range: tuple[float, float],
        noise_scale_range: tuple[float, float],
        action_rate_w: float,
        seed_seq: np.random.SeedSequence,
    ) -> None:
        self.slots: dict[float, _SlotModel] = {}
        for delta, ctx in contexts.items():
            m = copy.copy(ctx.model)
            feet = [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
                for name in ("foot_assembly", "foot_assembly_2")
            ]
            if min(feet) < 0:
                raise ValueError(f"Missing foot body in model (ids={feet})")
            self.slots[delta] = _SlotModel(ctx, m, SimHAL(m), *feet)
        self.payload_keys = tuple(contexts)
        self.max_episode_steps = max_episode_steps
        self.randomize = randomize
        self.imu_range = imu_range
        self.act_range = act_range
        self.obs_noise = obs_noise
        self.push_dur_range = push_dur_range
        self.noise_scale_range = noise_scale_range
        self.action_rate_w = action_rate_w
        self.rng = np.random.default_rng(seed_seq)
        self.noise_rng = np.random.default_rng(seed_seq.spawn(1)[0])
        self.io = Sim2Real()

        self.active_payload = self.payload_keys[0]
        self.cmd: tuple[float, float, float] = _COMMANDS[0]
        self.step_count = self.ep_meas_substeps = 0
        self.start_x = self.prev_fx = self.prev_fy = 0.0
        self.ep_return = self.ep_peak_pct = 0.0
        self.prev_a = np.zeros(ACTION_DIM, dtype=np.float64)
        self.ep_max_sq_by_joint = np.zeros(len(JOINTS), dtype=np.float64)
        self.pushes: list[Push] = []

    def reset_episode(self) -> np.ndarray:
        """Sample command & domain randomization, restore settled state, and return obs."""
        p_idx = c_idx = 0
        if self.randomize:
            p_idx = int(self.rng.integers(len(self.payload_keys)))
            c_idx = int(self.rng.choice(len(_COMMANDS), p=_CMD_PROBS))
        self.active_payload, self.cmd = self.payload_keys[p_idx], _COMMANDS[c_idx]

        slot = self.slots[self.active_payload]
        ctx, m, hal = slot.ctx, slot.model, slot.hal
        d = hal.data

        fric_scale = float(self.rng.uniform(0.8, 1.2)) if self.randomize else 1.0
        kp_scale = float(self.rng.uniform(0.9, 1.1)) if self.randomize else 1.0
        m.geom_friction[:] = ctx.base_friction * fric_scale
        m.actuator_gainprm[hal.act_ids, 0] = ctx.base_gainprm0 * kp_scale
        m.actuator_biasprm[hal.act_ids, 1] = ctx.base_biasprm1 * kp_scale

        mujoco.mj_setState(m, d, ctx.settled_state, _STATE_SPEC)
        d.ctrl[:] = ctx.settled_ctrl
        d.xfrc_applied[:] = 0.0
        self.pushes = []
        if self.randomize:
            d.qpos[7:] += self.rng.uniform(-0.015, 0.015, size=len(JOINTS))
            d.qvel[:] += self.rng.uniform(-0.03, 0.03, size=m.nv)
            self.pushes = self._sample_pushes()
        # Drawn after every other draw; degenerate (k, k) ranges consume none, so off == old stream.
        (imu_lo, imu_hi), (act_lo, act_hi) = self.imu_range, self.act_range
        imu_k = imu_lo if imu_lo == imu_hi else int(self.rng.integers(imu_lo, imu_hi + 1))
        act_k = act_lo if act_lo == act_hi else int(self.rng.integers(act_lo, act_hi + 1))
        noise = self.obs_noise
        if noise is not None:
            n_lo, n_hi = self.noise_scale_range
            if n_lo != n_hi or n_lo != 1.0:
                scale = n_lo if n_lo == n_hi else float(self.noise_rng.uniform(n_lo, n_hi))
                noise = ObsNoise(
                    gravity=noise.gravity * scale,
                    gyro=noise.gyro * scale,
                    qpos=noise.qpos * scale,
                    qvel=noise.qvel * scale,
                )
        self.io = Sim2Real(
            imu_delay_ticks=imu_k,
            action_delay_ticks=act_k,
            noise=noise,
            rng=None if noise is None else self.noise_rng,
        )
        mujoco.mj_forward(m, d)

        self.step_count = self.ep_meas_substeps = 0
        self.ep_return = self.ep_peak_pct = 0.0
        self.prev_a.fill(0.0)
        self.ep_max_sq_by_joint.fill(0.0)
        self.start_x = float(d.xpos[hal.base_id, 0])
        self.prev_fx = 0.5 * float(d.xpos[slot.lf_id, 0] + d.xpos[slot.rf_id, 0])
        self.prev_fy = 0.5 * float(d.xpos[slot.lf_id, 1] + d.xpos[slot.rf_id, 1])
        return build_obs(self.io.observe(hal.read_obs()), self.prev_a, 0.0, self.cmd)

    def _sample_pushes(self) -> list[Push]:
        """Sample up to 3 non-overlapping trunk pushes (>= 1.5 s apart) in random directions."""
        dur_lo, dur_hi = self.push_dur_range
        latest = self.max_episode_steps * _CTRL_DT - dur_hi
        pushes = []
        # The last two windows bracket the eval push times without hardcoding exact timestamps.
        for lo, hi in ((1.0, 1.5), (3.0, 3.6), (5.6, 6.2)):
            if lo <= latest:
                start = float(self.rng.uniform(lo, min(hi, latest)))
                angle = 2.0 * math.pi * float(self.rng.random())
                dur = dur_lo if dur_lo == dur_hi else float(self.rng.uniform(dur_lo, dur_hi))
                force = (PUSH_N * math.cos(angle), PUSH_N * math.sin(angle))
                pushes.append(Push(start, dur, force))
        return pushes

    def step_episode(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one 50 Hz control step (10 physics substeps) and auto-reset on done."""
        slot = self.slots[self.active_payload]
        ctx, m, hal = slot.ctx, slot.model, slot.hal
        d = hal.data
        lf_id, rf_id = slot.lf_id, slot.rf_id

        a_clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        t_rel = max(0.0, float(d.time) - ctx.t0)
        cmd = self.io.command(apply_residual(base_targets(t_rel, self.cmd, ctx.gaits), a_clipped))
        if cmd is not None:
            hal.apply_targets(cmd)

        peak_pct = sq_ratio_sum = 0.0
        self_col = fell = False
        prev_ep_peak_pct = self.ep_peak_pct
        for _ in range(SUBSTEPS):
            d.xfrc_applied[hal.trunk_id, :2] = push_at(float(d.time) - ctx.t0, self.pushes)
            mujoco.mj_step(m, d)
            ratios = np.abs(d.actuator_force[hal.act_ids]) / STALL_ARR
            ratios_sq = ratios * ratios
            step_peak = float(np.max(ratios) * 100.0)
            peak_pct = max(peak_pct, step_peak)
            sq_ratio_sum += float(np.mean(ratios_sq))
            if (float(d.time) - ctx.t0) >= RAMP_S:
                self.ep_peak_pct = max(self.ep_peak_pct, step_peak)
                self.ep_max_sq_by_joint += ratios_sq
                self.ep_meas_substeps += 1
            self_col |= hal.has_self_collision()
            fell |= is_fallen(float(d.xpos[hal.base_id, 2]), float(d.xmat[hal.trunk_id, 8]))

        d.xfrc_applied[hal.trunk_id, :2] = 0.0
        bodies = m.geom_bodyid[d.contact.geom[: d.ncon]]  # (ncon, 2) body ids per contact
        on_floor = (bodies == hal.floor_id).any(axis=1)
        c_l, c_r = (
            bool((on_floor & (bodies == foot).any(axis=1)).any()) for foot in (lf_id, rf_id)
        )
        self.step_count += 1

        x_now = float(d.xpos[hal.base_id, 0])
        fx_now = 0.5 * (float(d.xpos[lf_id, 0]) + float(d.xpos[rf_id, 0]))
        fy_now = 0.5 * (float(d.xpos[lf_id, 1]) + float(d.xpos[rf_id, 1]))
        vx_feet = (fx_now - self.prev_fx) / _CTRL_DT
        vy_feet = (fy_now - self.prev_fy) / _CTRL_DT
        self.prev_fx, self.prev_fy = fx_now, fy_now

        obs_hal = hal.read_obs()
        t_rel_next = max(0.0, obs_hal.t - ctx.t0)
        terminated = fell or self_col
        truncated = (not terminated) and (self.step_count >= self.max_episode_steps)

        # Worst-joint RMS torque / stall over the post-ramp substeps (0.0 before any).
        n_meas = self.ep_meas_substeps
        ep_rms_ratio = (
            math.sqrt(float(np.max(self.ep_max_sq_by_joint)) / n_meas) if n_meas else 0.0
        )
        capped_now = min(self.ep_peak_pct, 60.0)
        capped_prev = max(44.0, min(prev_ep_peak_pct, 60.0))
        reward = _compute_reward(
            cmd_vx=self.cmd[0],
            upright=max(0.0, (obs_hal.trunk_up_z - 0.88) / 0.12),
            proj_g=obs_hal.gravity,
            vx_feet=vx_feet,
            vy_feet=vy_feet,
            yaw_rate=float(d.qvel[5]),
            phase=(t_rel_next / GAIT_PERIOD_S) % 1.0,
            t_rel_next=t_rel_next,
            c_l=c_l,
            c_r=c_r,
            a_clipped=a_clipped,
            prev_a=self.prev_a,
            peak_ratio=peak_pct / 100.0,
            ep_rms_ratio=ep_rms_ratio,
            mean_tau_sq=sq_ratio_sum / SUBSTEPS,
            new_peak_excess=max(0.0, (capped_now - capped_prev) / 100.0),
            terminated=terminated,
            action_rate_w=self.action_rate_w,
        )

        self.ep_return += reward
        self.prev_a[:] = a_clipped
        final_obs = next_obs = build_obs(
            self.io.observe(obs_hal), self.prev_a, t_rel_next, self.cmd
        )

        episodes: list[dict[str, Any]] = []
        if terminated or truncated:
            episodes.append(
                {
                    "return": self.ep_return,
                    "length": self.step_count,
                    "peak_pct": self.ep_peak_pct,
                    "rms_pct": ep_rms_ratio * 100.0,
                    "dist_x": round(x_now - self.start_x, 4),
                    "fell": fell,
                    "self_col": self_col,
                    "cmd_vx": self.cmd[0],
                }
            )
            next_obs = self.reset_episode()

        info = {"final_obs": final_obs, "episodes": episodes}
        return next_obs, float(reward), terminated, truncated, info


def _build_base_context(head_delta_kg: float) -> _BaseContext:
    """Compile model, settle equilibrium, snapshot state, and precompute gaits."""
    model = build_model("position", head_delta_kg=head_delta_kg)
    eq = settle(model, expected_mode="position")
    settled_state = np.empty(mujoco.mj_stateSize(model, _STATE_SPEC), dtype=np.float64)
    mujoco.mj_getState(model, eq.data, settled_state, _STATE_SPEC)
    return _BaseContext(
        model=model,
        settled_state=settled_state,
        settled_ctrl=eq.data.ctrl.copy(),
        t0=float(eq.data.time),
        gaits=make_reference_gaits(model),
        base_friction=model.geom_friction.copy(),
        base_gainprm0=model.actuator_gainprm[eq.act_ids, 0].copy(),
        base_biasprm1=model.actuator_biasprm[eq.act_ids, 1].copy(),
    )


def _make_workers(
    payloads_kg: tuple[float, ...],
    max_episode_steps: int,
    randomize: bool,
    imu_range: tuple[int, int],
    act_range: tuple[int, int],
    obs_noise: ObsNoise | None,
    push_dur_range: tuple[float, float],
    noise_scale_range: tuple[float, float],
    action_rate_w: float,
    seed_seqs: list[np.random.SeedSequence],
) -> list[_WorkerState]:
    """One _WorkerState per seed, all sharing freshly built per-payload base contexts."""
    contexts = {float(delta): _build_base_context(float(delta)) for delta in payloads_kg}
    return [
        _WorkerState(
            contexts,
            max_episode_steps,
            randomize,
            imu_range,
            act_range,
            obs_noise,
            push_dur_range,
            noise_scale_range,
            action_rate_w,
            seq,
        )
        for seq in seed_seqs
    ]


def _apply(worker: _WorkerState, op: str, arg: Any) -> Any:
    """Run one op on one env: "step" takes an action, "reset" an optional new SeedSequence."""
    if op == "step":
        return worker.step_episode(arg)
    if op == "reset":
        if arg is not None:
            worker.rng = np.random.default_rng(arg)
            worker.noise_rng = np.random.default_rng(arg.spawn(1)[0])
        return worker.reset_episode()
    raise ValueError(f"Unknown worker command: {op!r}")


def _mp_worker_loop(conn: Any, *worker_args: Any) -> None:
    """Process worker hosting one or more MuJoCo C environments cleanly free of the GIL."""
    try:
        workers = _make_workers(*worker_args)
        while True:
            try:
                op, payloads = conn.recv()
            except EOFError:
                break
            if op == "close":
                break
            conn.send([_apply(w, op, arg) for w, arg in zip(workers, payloads, strict=True)])
    finally:
        conn.close()


class VecDuckEnv:
    """Vectorized MuJoCo C environment using a thread or spawn process worker pool.

    Sim2real stress: `imu_delay_range` and `action_delay_range` are inclusive `(lo, hi)`
    control-tick ranges; each reset samples one delay per range from the env RNG, regardless of
    `randomize`, whenever `lo != hi` (a `(k, k)` range uses `k` and draws nothing, so the default
    `(0, 0)` leaves the RNG stream unchanged). `obs_noise` draws from a dedicated child RNG stream
    (`noise_rng`) so toggling noise perturbs policy observations only and never shifts
    `randomize=True` episode sequences; rewards and termination always use noise-free, undelayed
    state. `push_dur_range` widens randomized push durations `(lo, hi)` in seconds,
    `noise_scale_range` scales `obs_noise` per episode from `noise_rng`, and `action_rate_w`
    weights the action-rate reward penalty.
    """

    def __init__(
        self,
        num_envs: int = 16,
        *,
        seed: int = 0,
        max_episode_steps: int = 500,
        randomize: bool = True,
        payloads_kg: tuple[float, ...] = _DEFAULT_PAYLOADS,
        num_workers: int | None = None,
        use_mp: bool = False,
        imu_delay_range: tuple[int, int] = (0, 0),
        action_delay_range: tuple[int, int] = (0, 0),
        obs_noise: ObsNoise | None = None,
        push_dur_range: tuple[float, float] = (PUSH_DUR_S, PUSH_DUR_S),
        noise_scale_range: tuple[float, float] = (1.0, 1.0),
        action_rate_w: float = 0.15,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be >= 1, got {max_episode_steps}")
        if not payloads_kg:
            raise ValueError("payloads_kg must not be empty")
        if num_workers is not None and num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        imu_range = _validate_delay_range(imu_delay_range, "imu_delay_range")
        act_range = _validate_delay_range(action_delay_range, "action_delay_range")
        if obs_noise is not None and not isinstance(obs_noise, ObsNoise):
            raise TypeError(f"obs_noise must be ObsNoise or None, got {type(obs_noise).__name__}")
        push_dur_r = _validate_real_range(
            push_dur_range, "push_dur_range", lo_min=0.0, strict_lo=True
        )
        noise_scale_r = _validate_real_range(
            noise_scale_range, "noise_scale_range", lo_min=0.0, strict_lo=False
        )
        action_rate_w = require_real(action_rate_w, "action_rate_w", lo=0.0)

        self.num_envs = int(num_envs)
        self.max_episode_steps = int(max_episode_steps)
        self.randomize = bool(randomize)
        self._use_mp = bool(use_mp)
        self._closed = False

        child_seqs = np.random.SeedSequence(int(seed)).spawn(self.num_envs)

        cpu_avail = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 4)
        )
        requested = max(1, cpu_avail) if num_workers is None else int(num_workers)
        self.num_workers = min(self.num_envs, requested)

        self._workers: list[_WorkerState] = []
        self._executor: ThreadPoolExecutor | None = None
        self._mp_conns: list[Any] = []
        self._mp_procs: list[Any] = []
        self._mp_slices: list[slice] = []
        worker_args = (
            tuple(payloads_kg),
            self.max_episode_steps,
            self.randomize,
            imu_range,
            act_range,
            obs_noise,
            push_dur_r,
            noise_scale_r,
            action_rate_w,
        )

        if not self._use_mp:
            self._workers = _make_workers(*worker_args, child_seqs)
            self._executor = ThreadPoolExecutor(max_workers=self.num_workers)
            return

        ctx_mp = mp.get_context("spawn")
        chunks = np.array_split(np.arange(self.num_envs), self.num_workers)
        self._mp_slices = [slice(int(c[0]), int(c[-1]) + 1) for c in chunks if len(c)]
        for sl in self._mp_slices:
            parent_conn, child_conn = ctx_mp.Pipe()
            proc = ctx_mp.Process(
                target=_mp_worker_loop,
                args=(child_conn, *worker_args, list(child_seqs[sl])),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._mp_conns.append(parent_conn)
            self._mp_procs.append(proc)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("VecDuckEnv has been closed")

    def _dispatch(self, op: str, payloads: Any) -> list[Any]:
        """Apply op to every env with its payload; results come back in env order."""
        if not self._use_mp:
            assert self._executor is not None
            return list(
                self._executor.map(lambda w, arg: _apply(w, op, arg), self._workers, payloads)
            )
        for conn, sl in zip(self._mp_conns, self._mp_slices, strict=True):
            conn.send((op, payloads[sl]))
        return [result for conn in self._mp_conns for result in conn.recv()]

    def reset(self, *, seed: int | None = None) -> np.ndarray:
        """Reset all environments and return float32 observations of shape (num_envs, 41)."""
        self._require_open()
        seqs = (
            [None] * self.num_envs
            if seed is None
            else np.random.SeedSequence(int(seed)).spawn(self.num_envs)
        )
        return np.stack(self._dispatch("reset", seqs)).astype(np.float32)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Step all environments by one 50 Hz control tick."""
        self._require_open()
        act_arr = np.asarray(actions, dtype=np.float64)
        if act_arr.shape != (self.num_envs, ACTION_DIM) or not np.all(np.isfinite(act_arr)):
            raise ValueError(
                f"actions must have shape ({self.num_envs}, {ACTION_DIM}) with finite values, "
                f"got {act_arr.shape}"
            )

        obs, rewards, terminated, truncated, infos = zip(
            *self._dispatch("step", act_arr), strict=True
        )
        info: dict[str, Any] = {
            "final_obs": np.stack([i["final_obs"] for i in infos]).astype(np.float32),
            "episodes": [ep for i in infos for ep in i["episodes"]],
        }
        return (
            np.stack(obs).astype(np.float32),
            np.array(rewards, dtype=np.float32),
            np.array(terminated, dtype=bool),
            np.array(truncated, dtype=bool),
            info,
        )

    def close(self) -> None:
        """Shut down the worker pool cleanly."""
        if self._closed:
            return
        self._closed = True
        for conn in self._mp_conns:
            with contextlib.suppress(EOFError, OSError):
                conn.send(("close", None))
            conn.close()
        for proc in self._mp_procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        self._mp_conns.clear()
        self._mp_procs.clear()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __enter__(self) -> VecDuckEnv:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
