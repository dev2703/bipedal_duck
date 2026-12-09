"""Vectorized MuJoCo C environment with ThreadPoolExecutor and domain randomization."""

from __future__ import annotations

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
    apply_residual,
    build_obs,
    imu,
    make_reference_gaits,
    ref_targets,
)
from sim.duck import CROUCH_POSE, RAMP_S, build_model
from sim.gait import ReferenceGait
from sim.hal import JOINTS, STALL_ARR, SimHAL
from sim.lqr import ramp_factor, settle
from sim.rollout import FALL_Z, MAX_PEAK_PCT, MAX_RMS_PCT, MIN_UP_Z, PUSH_N

_CTRL_DT = 1.0 / CTRL_HZ
_STATE_SPEC = mujoco.mjtState.mjSTATE_FULLPHYSICS
_DEFAULT_PAYLOADS = (0.0, 0.05)
_PUSH_DUR_S = 0.15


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
    floor_id: int


class _WorkerState:
    """Per-environment mutable state isolated from other ThreadPoolExecutor workers."""

    def __init__(
        self,
        contexts: dict[float, _BaseContext],
        commands: tuple[tuple[float, float, float], ...],
        cmd_probs: np.ndarray,
        max_episode_steps: int,
        randomize: bool,
        seed_seq: np.random.SeedSequence,
    ) -> None:
        self.slots: dict[float, _SlotModel] = {}
        for delta, ctx in contexts.items():
            m_copy = copy.copy(ctx.model)
            ids = [
                mujoco.mj_name2id(m_copy, mujoco.mjtObj.mjOBJ_BODY, name)
                for name in ("foot_assembly", "foot_assembly_2", "floor")
            ]
            if min(ids) < 0:
                raise ValueError(f"Missing foot/floor body in model (ids={ids})")
            self.slots[delta] = _SlotModel(
                ctx=ctx,
                model=m_copy,
                hal=SimHAL(m_copy),
                lf_id=ids[0],
                rf_id=ids[1],
                floor_id=ids[2],
            )
        self.payload_keys = tuple(contexts.keys())
        self.commands = commands
        self.cmd_probs = cmd_probs
        self.max_episode_steps = max_episode_steps
        self.randomize = randomize
        self.rng = np.random.default_rng(seed_seq)

        self.active_payload = self.payload_keys[0]
        self.cmd: tuple[float, float, float] = self.commands[0]
        self._crouch = {j: CROUCH_POSE.get(j, 0.0) for j in JOINTS}
        self.step_count = 0
        self.prev_a = np.zeros(ACTION_DIM, dtype=np.float64)
        self.start_x = 0.0
        self.prev_fx = 0.0
        self.prev_fy = 0.0
        self.ep_return = 0.0
        self.ep_peak_pct = 0.0
        self.ep_sq_ratio_sum = 0.0
        self.ep_max_sq_by_joint = np.zeros(len(JOINTS), dtype=np.float64)
        self.ep_substeps = 0
        self.ep_meas_substeps = 0
        self.pushes: list[tuple[float, float, float]] = []

    def reset_episode(self) -> np.ndarray:
        """Sample command & domain randomization, restore settled state, and return obs."""
        if self.randomize:
            p_idx = int(self.rng.integers(len(self.payload_keys)))
            self.active_payload = self.payload_keys[p_idx]
            c_idx = int(self.rng.choice(len(self.commands), p=self.cmd_probs))
            self.cmd = self.commands[c_idx]
        else:
            self.active_payload = self.payload_keys[0]
            self.cmd = self.commands[0]

        slot = self.slots[self.active_payload]
        ctx = slot.ctx
        hal = slot.hal
        m = slot.model

        if self.randomize:
            fric_scale = float(self.rng.uniform(0.8, 1.2))
            kp_scale = float(self.rng.uniform(0.9, 1.1))
            m.geom_friction[:] = ctx.base_friction * fric_scale
            m.actuator_gainprm[hal.act_ids, 0] = ctx.base_gainprm0 * kp_scale
            m.actuator_biasprm[hal.act_ids, 1] = ctx.base_biasprm1 * kp_scale
        else:
            m.geom_friction[:] = ctx.base_friction
            m.actuator_gainprm[hal.act_ids, 0] = ctx.base_gainprm0
            m.actuator_biasprm[hal.act_ids, 1] = ctx.base_biasprm1

        mujoco.mj_setState(m, hal.data, ctx.settled_state, _STATE_SPEC)
        hal.data.ctrl[:] = ctx.settled_ctrl
        hal.data.xfrc_applied[:] = 0.0
        if self.randomize:
            hal.data.qpos[7:] += self.rng.uniform(-0.015, 0.015, size=len(JOINTS))
            hal.data.qvel[:] += self.rng.uniform(-0.03, 0.03, size=m.nv)
            self.pushes = self._sample_pushes()
        else:
            self.pushes = []
        mujoco.mj_forward(m, hal.data)

        self.step_count = 0
        self.prev_a.fill(0.0)
        self.start_x = float(hal.data.xpos[hal.base_id, 0])
        self.prev_fx = 0.5 * float(hal.data.xpos[slot.lf_id, 0] + hal.data.xpos[slot.rf_id, 0])
        self.prev_fy = 0.5 * float(hal.data.xpos[slot.lf_id, 1] + hal.data.xpos[slot.rf_id, 1])
        self.ep_return = 0.0
        self.ep_peak_pct = 0.0
        self.ep_sq_ratio_sum = 0.0
        self.ep_max_sq_by_joint.fill(0.0)
        self.ep_substeps = 0
        self.ep_meas_substeps = 0
        return build_obs(hal, self.prev_a, 0.0, self.cmd)

    def _sample_pushes(self) -> list[tuple[float, float, float]]:
        """Sample 1-2 short horizontal trunk pushes as (start_s, fx, fy) after the ramp."""
        latest = max(RAMP_S + 1e-3, self.max_episode_steps * _CTRL_DT - _PUSH_DUR_S)
        pushes = []
        for _ in range(int(self.rng.integers(1, 3))):
            start = float(self.rng.uniform(RAMP_S, latest))
            angle = float(self.rng.uniform(0.0, 2.0 * math.pi))
            pushes.append((start, PUSH_N * math.cos(angle), PUSH_N * math.sin(angle)))
        return pushes

    def step_episode(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, np.ndarray, dict[str, Any]]:
        """Execute one 50 Hz control step (10 physics substeps) and auto-reset on done."""
        slot = self.slots[self.active_payload]
        ctx = slot.ctx
        hal = slot.hal
        m = slot.model
        d = hal.data
        lf_id, rf_id, floor_id = slot.lf_id, slot.rf_id, slot.floor_id

        a_clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        t_rel = max(0.0, float(d.time) - ctx.t0)
        ref = ref_targets(t_rel, self.cmd, ctx.gaits)
        ramp = ramp_factor(t_rel)
        base_targets = {
            j: self._crouch[j] + ramp * (ref.get(j, self._crouch[j]) - self._crouch[j])
            for j in JOINTS
        }
        targets = apply_residual(base_targets, a_clipped)
        hal.apply_targets(targets)

        peak_pct = 0.0
        sq_ratio_sum = 0.0
        self_col = False
        fell = False
        for _ in range(SUBSTEPS):
            if self.pushes:
                t_push = float(d.time) - ctx.t0
                d.xfrc_applied[hal.trunk_id, :2] = [
                    sum(f[k] for f in self.pushes if f[0] <= t_push < f[0] + _PUSH_DUR_S)
                    for k in (1, 2)
                ]
            mujoco.mj_step(m, d)
            forces = np.abs(d.actuator_force[hal.act_ids])
            ratios = forces / STALL_ARR
            ratios_sq = ratios * ratios
            step_peak = float(np.max(ratios) * 100.0)
            if step_peak > peak_pct:
                peak_pct = step_peak
            sq_ratio_sum += float(np.mean(ratios_sq))
            if (float(d.time) - ctx.t0) >= RAMP_S:
                if step_peak > self.ep_peak_pct:
                    self.ep_peak_pct = step_peak
                self.ep_max_sq_by_joint += ratios_sq
                self.ep_meas_substeps += 1
            if hal.has_self_collision():
                self_col = True
            root_z = float(d.xpos[hal.base_id, 2])
            trunk_up_z = float(d.xmat[hal.trunk_id, 8])
            if root_z < FALL_Z or trunk_up_z < MIN_UP_Z:
                fell = True

        d.xfrc_applied[hal.trunk_id, :2] = 0.0
        c_l = c_r = False
        for con in d.contact[: d.ncon]:
            pair = {int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])}
            if pair == {lf_id, floor_id}:
                c_l = True
            elif pair == {rf_id, floor_id}:
                c_r = True
        self.step_count += 1
        self.ep_substeps += SUBSTEPS
        self.ep_sq_ratio_sum += sq_ratio_sum

        x_now = float(d.xpos[hal.base_id, 0])
        fx_now = 0.5 * (float(d.xpos[lf_id, 0]) + float(d.xpos[rf_id, 0]))
        fy_now = 0.5 * (float(d.xpos[lf_id, 1]) + float(d.xpos[rf_id, 1]))
        vx_feet = (fx_now - self.prev_fx) / _CTRL_DT
        vy_feet = (fy_now - self.prev_fy) / _CTRL_DT
        self.prev_fx, self.prev_fy = fx_now, fy_now
        yaw_rate = float(d.qvel[5])

        obs_hal = hal.read_obs()
        t_rel_next = max(0.0, obs_hal.t - ctx.t0)

        mean_tau_sq = sq_ratio_sum / SUBSTEPS
        peak_ratio = peak_pct / 100.0
        ep_rms_ratio = (
            math.sqrt(float(np.max(self.ep_max_sq_by_joint)) / self.ep_meas_substeps)
            if self.ep_meas_substeps > 0
            else 0.0
        )

        upright = max(0.0, (obs_hal.trunk_up_z - 0.88) / 0.12)
        proj_g, _ = imu(hal)
        r_ori = 0.8 * math.exp(-8.0 * float(proj_g[0] ** 2 + proj_g[1] ** 2))
        phase = (t_rel_next / GAIT_PERIOD_S) % 1.0
        if self.cmd[0] > 0.0 and t_rel_next >= RAMP_S:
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
        if self.cmd[0] > 0.0:
            r_vel = (
                4.0 * upright * math.exp(-((vx_feet - 0.032) ** 2 + 2.0 * (vy_feet**2)) / 0.0015)
                + 14.0 * upright * max(-0.05, min(vx_feet, 0.045))
            )
            p_stand_action = 0.0
        else:
            r_vel = 3.0 * upright * math.exp(-(vx_feet**2 + vy_feet**2) / 0.002)
            p_stand_action = 0.30 * float(np.sum(a_clipped**2))
        p_peak = 10.0 * max(0.0, peak_ratio - 0.38) + 30.0 * (max(0.0, peak_ratio - 0.44) ** 2)
        p_rms = 6.0 * max(0.0, ep_rms_ratio - 0.24) + 18.0 * (max(0.0, ep_rms_ratio - 0.27) ** 2)
        p_torque = 0.35 * mean_tau_sq
        p_action_rate = 0.15 * float(np.sum((a_clipped - self.prev_a) ** 2))
        p_yaw = 0.15 * (yaw_rate**2)

        terminated = fell or self_col
        truncated = (not terminated) and (self.step_count >= self.max_episode_steps)

        reward = max(
            -4.0,
            1.5 * upright
            + r_vel
            + r_contact
            + r_ori
            - p_peak
            - p_rms
            - p_torque
            - p_action_rate
            - p_stand_action
            - p_yaw,
        )
        if terminated:
            reward = -20.0

        self.ep_return += reward
        self.prev_a[:] = a_clipped
        final_obs = build_obs(hal, self.prev_a, t_rel_next, self.cmd)

        rms_pct = float(math.sqrt(sq_ratio_sum / SUBSTEPS) * 100.0)
        info: dict[str, Any] = {
            "vx": vx_feet,
            "peak_pct": peak_pct,
            "rms_pct": rms_pct,
            "fell": fell,
            "self_col": self_col,
            "within_torque_gate": (peak_pct < MAX_PEAK_PCT) and (rms_pct < MAX_RMS_PCT),
        }

        if terminated or truncated:
            if self.ep_meas_substeps > 0:
                ep_rms_pct = float(
                    math.sqrt(float(np.max(self.ep_max_sq_by_joint)) / self.ep_meas_substeps)
                    * 100.0
                )
            else:
                ep_rms_pct = float(
                    math.sqrt(self.ep_sq_ratio_sum / max(1, self.ep_substeps)) * 100.0
                )
            info["episode"] = {
                "return": self.ep_return,
                "length": self.step_count,
                "peak_pct": self.ep_peak_pct,
                "rms_pct": ep_rms_pct,
                "dist_x": round(x_now - self.start_x, 4),
                "fell": fell,
                "self_col": self_col,
                "cmd_vx": self.cmd[0],
            }
            next_obs = self.reset_episode()
        else:
            next_obs = final_obs

        return next_obs, float(reward), terminated, truncated, final_obs, info


def _build_base_context(head_delta_kg: float) -> _BaseContext:
    """Compile model, settle equilibrium, snapshot state, and precompute gaits."""
    model = build_model("position", head_delta_kg=head_delta_kg)
    eq = settle(model, expected_mode="position")
    state_size = mujoco.mj_stateSize(model, _STATE_SPEC)
    settled_state = np.empty(state_size, dtype=np.float64)
    mujoco.mj_getState(model, eq.data, settled_state, _STATE_SPEC)
    gaits = make_reference_gaits(model)
    return _BaseContext(
        model=model,
        settled_state=settled_state,
        settled_ctrl=eq.data.ctrl.copy(),
        t0=float(eq.data.time),
        gaits=gaits,
        base_friction=model.geom_friction.copy(),
        base_gainprm0=model.actuator_gainprm[eq.act_ids, 0].copy(),
        base_biasprm1=model.actuator_biasprm[eq.act_ids, 1].copy(),
    )


def _mp_worker_loop(
    conn: Any,
    payloads_kg: tuple[float, ...],
    commands: tuple[tuple[float, float, float], ...],
    cmd_probs: np.ndarray,
    max_episode_steps: int,
    randomize: bool,
    seed_seqs: list[np.random.SeedSequence],
) -> None:
    """Process worker hosting one or more MuJoCo C environments cleanly free of the GIL."""
    try:
        contexts = {float(delta): _build_base_context(float(delta)) for delta in payloads_kg}
        workers = [
            _WorkerState(
                contexts=contexts,
                commands=commands,
                cmd_probs=cmd_probs,
                max_episode_steps=max_episode_steps,
                randomize=randomize,
                seed_seq=seq,
            )
            for seq in seed_seqs
        ]
        while True:
            try:
                cmd, payload = conn.recv()
            except EOFError:
                break
            if cmd == "reset":
                if payload is not None:
                    for w, seq in zip(workers, payload, strict=True):
                        w.rng = np.random.default_rng(seq)
                conn.send([w.reset_episode() for w in workers])
            elif cmd == "step":
                conn.send([w.step_episode(act) for w, act in zip(workers, payload, strict=True)])
            elif cmd == "close":
                break
            else:
                raise ValueError(f"Unknown worker command: {cmd!r}")
    finally:
        conn.close()


class VecDuckEnv:
    """Vectorized MuJoCo C environment using a thread or spawn process worker pool."""

    def __init__(
        self,
        num_envs: int = 16,
        *,
        seed: int = 0,
        max_episode_steps: int = 500,
        randomize: bool = True,
        payloads_kg: tuple[float, ...] = _DEFAULT_PAYLOADS,
        commands: Sequence[tuple[float, float, float]] | None = None,
        num_workers: int | None = None,
        use_mp: bool = False,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be >= 1, got {max_episode_steps}")
        if not payloads_kg:
            raise ValueError("payloads_kg must not be empty")
        if num_workers is not None and num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")

        self.num_envs = int(num_envs)
        self.max_episode_steps = int(max_episode_steps)
        self.randomize = bool(randomize)
        self._use_mp = bool(use_mp)
        self._closed = False

        cmd_list = (
            tuple(tuple(float(v) for v in c) for c in commands)
            if commands is not None
            else (COMMANDS["stand"], COMMANDS["walk"])
        )
        if not cmd_list:
            raise ValueError("commands must not be empty")
        if commands is None and len(cmd_list) == 2:
            cmd_probs = np.array([0.3, 0.7], dtype=np.float64)
        else:
            cmd_probs = np.full(len(cmd_list), 1.0 / len(cmd_list), dtype=np.float64)

        self._seed = int(seed)
        root_seq = np.random.SeedSequence(self._seed)
        child_seqs = root_seq.spawn(self.num_envs)

        if num_workers is not None:
            self.num_workers = min(self.num_envs, int(num_workers))
        else:
            cpu_avail = (
                len(os.sched_getaffinity(0))
                if hasattr(os, "sched_getaffinity")
                else (os.cpu_count() or 4)
            )
            self.num_workers = min(self.num_envs, max(1, cpu_avail))

        self._workers: list[_WorkerState] = []
        self._executor: ThreadPoolExecutor | None = None
        self._mp_conns: list[Any] = []
        self._mp_procs: list[Any] = []
        self._mp_slices: list[slice] = []

        if self._use_mp:
            ctx_mp = mp.get_context("spawn")
            chunks = np.array_split(np.arange(self.num_envs), self.num_workers)
            self._mp_slices = [slice(int(c[0]), int(c[-1]) + 1) for c in chunks if len(c)]
            for sl in self._mp_slices:
                parent_conn, child_conn = ctx_mp.Pipe()
                proc = ctx_mp.Process(
                    target=_mp_worker_loop,
                    args=(
                        child_conn,
                        tuple(float(d) for d in payloads_kg),
                        cmd_list,
                        cmd_probs,
                        self.max_episode_steps,
                        self.randomize,
                        list(child_seqs[sl]),
                    ),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._mp_conns.append(parent_conn)
                self._mp_procs.append(proc)
        else:
            contexts = {float(delta): _build_base_context(float(delta)) for delta in payloads_kg}
            self._workers = [
                _WorkerState(
                    contexts=contexts,
                    commands=cmd_list,
                    cmd_probs=cmd_probs,
                    max_episode_steps=self.max_episode_steps,
                    randomize=self.randomize,
                    seed_seq=seq,
                )
                for seq in child_seqs
            ]
            self._executor = ThreadPoolExecutor(max_workers=self.num_workers)

    def reset(self, *, seed: int | None = None) -> np.ndarray:
        """Reset all environments and return float32 observations of shape (num_envs, 41)."""
        if self._closed or (not self._use_mp and self._executor is None):
            raise RuntimeError("VecDuckEnv has been closed")
        child_seqs = (
            np.random.SeedSequence(int(seed)).spawn(self.num_envs) if seed is not None else None
        )
        if self._use_mp:
            for conn, sl in zip(self._mp_conns, self._mp_slices, strict=True):
                payload = list(child_seqs[sl]) if child_seqs is not None else None
                conn.send(("reset", payload))
            obs_list: list[np.ndarray] = []
            for conn in self._mp_conns:
                obs_list.extend(conn.recv())
        else:
            if child_seqs is not None:
                for w, seq in zip(self._workers, child_seqs, strict=True):
                    w.rng = np.random.default_rng(seq)
            assert self._executor is not None
            obs_list = list(self._executor.map(lambda w: w.reset_episode(), self._workers))
        return np.stack(obs_list, axis=0).astype(np.float32)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Step all environments by one 50 Hz control tick."""
        if self._closed or (not self._use_mp and self._executor is None):
            raise RuntimeError("VecDuckEnv has been closed")
        act_arr = np.asarray(actions, dtype=np.float64)
        if act_arr.shape != (self.num_envs, ACTION_DIM) or not np.all(np.isfinite(act_arr)):
            raise ValueError(
                f"actions must have shape ({self.num_envs}, {ACTION_DIM}) with finite values, "
                f"got {act_arr.shape}"
            )

        if self._use_mp:
            for conn, sl in zip(self._mp_conns, self._mp_slices, strict=True):
                conn.send(("step", act_arr[sl]))
            results: list[tuple[np.ndarray, float, bool, bool, np.ndarray, dict[str, Any]]] = []
            for conn in self._mp_conns:
                results.extend(conn.recv())
        else:
            assert self._executor is not None
            results = list(
                self._executor.map(
                    lambda pair: pair[0].step_episode(pair[1]),
                    zip(self._workers, act_arr, strict=True),
                )
            )
        obs = np.stack([r[0] for r in results], axis=0).astype(np.float32)
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        terminated = np.array([r[2] for r in results], dtype=bool)
        truncated = np.array([r[3] for r in results], dtype=bool)
        final_obs = np.stack([r[4] for r in results], axis=0).astype(np.float32)

        step_infos = [r[5] for r in results]
        episodes = [inf["episode"] for inf in step_infos if "episode" in inf]
        info: dict[str, Any] = {
            "final_obs": final_obs,
            "episodes": episodes,
            "peak_pct": np.array([inf["peak_pct"] for inf in step_infos], dtype=np.float32),
            "rms_pct": np.array([inf["rms_pct"] for inf in step_infos], dtype=np.float32),
            "vx": np.array([inf["vx"] for inf in step_infos], dtype=np.float32),
            "within_torque_gate": all(inf["within_torque_gate"] for inf in step_infos),
        }
        return obs, rewards, terminated, truncated, info

    def close(self) -> None:
        """Shut down the worker pool cleanly."""
        if self._closed:
            return
        self._closed = True
        if self._use_mp:
            for conn in self._mp_conns:
                try:
                    conn.send(("close", None))
                except (BrokenPipeError, EOFError, OSError):
                    pass
                conn.close()
            for proc in self._mp_procs:
                proc.join(timeout=5.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
            self._mp_conns.clear()
            self._mp_procs.clear()
        elif self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __enter__(self) -> VecDuckEnv:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
