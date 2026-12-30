# SPDX-License-Identifier: Apache-2.0
"""Clean-room CPU PPO trainer for Modal (32 vCPU) and local `--smoke` verification.

Training is configured by a named `Profile`: `bare` is the original noise-free recipe, `stress`
adds latency, observation noise, payload and push randomization, and `polish` is the gentler
Stage-2 recipe without `action_delay` shock (all values `est.` until SysID). Modal runs land in
`/artifacts/runs/<run_id>` and the local entrypoint writes to `rl/artifacts/candidate`; neither ever
overwrites the promoted `rl/artifacts/policy.*`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from rl.spec import CAD_HEAD_KG, STRESS_NOISE, ObsNoise

try:
    import modal
except ImportError:
    modal = None

APP_NAME = "bipedal-duck-rl"
VOLUME_NAME = "bipedal-duck-rl-artifacts"
REMOTE_ARTIFACTS_DIR = Path("/artifacts")
MAX_STEPS = 25_000_000
SMOKE_STEPS = 20_000
DEADLINE_S = 780.0
MODAL_TIMEOUT_S = 900
MODAL_DEADLINE_CAP_S = MODAL_TIMEOUT_S - 60.0  # margin to export before Modal kills the container
EARLY_STOP_PEAK_PCT = 48.0
EARLY_STOP_DIST_M = 0.105
STRESS_SELECT_SEED = 1  # `make rl_stress` reports seed 0; selecting on 1 avoids overfitting it
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

if modal is not None:
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "mujoco==4.1.0",
            "numpy>=2.0",
            "onnx>=1.16",
            "onnxruntime>=1.19",
            "wandb>=0.19,<1",
        )
        .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
        .workdir("/root")
        .env({"PYTHONPATH": "/root", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        .add_local_dir("sim", remote_path="/root/sim", ignore=["__pycache__", "*.pyc"])
        .add_local_dir("rl", remote_path="/root/rl", ignore=["__pycache__", "*.pyc", "artifacts"])
        .add_local_dir("runtime", remote_path="/root/runtime", ignore=["__pycache__", "*.pyc"])
        .add_local_dir(
            "third_party/open_duck_mini_v2",
            remote_path="/root/third_party/open_duck_mini_v2",
            ignore=[".git"],
        )
    )
    app = modal.App(APP_NAME, image=image)
    artifacts_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
else:
    image = None
    app = None
    artifacts_vol = None


@dataclass(frozen=True)
class Profile:
    """One training recipe: env randomization, PPO hyperparameters and eval cadence.

    `minibatch_size=None` means `min(512, max(64, batch_size // 4))`; an int is clamped to the
    batch. `resume_*` fields override the base value on `--resume`; `None` keeps it.
    """

    name: str
    imu_delay_range: tuple[int, int]
    action_delay_range: tuple[int, int]
    obs_noise: ObsNoise | None
    noise_scale_range: tuple[float, float]
    payloads_kg: tuple[float, ...]
    push_dur_range: tuple[float, float]
    action_rate_w: float
    log_std_init: float
    lr: tuple[float, float]
    ent_coef: float
    target_kl: float
    minibatch_size: int | None
    eval_every: int
    resume_log_std_init: float | None = None
    resume_lr: tuple[float, float] | None = None
    resume_eval_every: int | None = None
    critic_lr_scale: float = 1.0  # != 1.0 splits actor/critic optimizer groups and grad clipping


PROFILES: Mapping[str, Profile] = MappingProxyType(
    {
        "bare": Profile(
            name="bare",
            imu_delay_range=(0, 0),
            action_delay_range=(0, 0),
            obs_noise=None,
            noise_scale_range=(1.0, 1.0),
            payloads_kg=(0.0, 0.05),
            push_dur_range=(0.15, 0.15),
            action_rate_w=0.15,
            log_std_init=-1.6,
            lr=(3e-4, 8e-5),
            ent_coef=0.001,
            target_kl=0.03,
            minibatch_size=None,
            eval_every=30,
            resume_log_std_init=-3.3,
            resume_lr=(4e-5, 1e-5),
            resume_eval_every=5,
        ),
        # est.: every stress value is a pre-SysID guess, not a bench measurement.
        "stress": Profile(
            name="stress",
            imu_delay_range=(0, 1),
            action_delay_range=(0, 1),
            obs_noise=STRESS_NOISE,
            noise_scale_range=(0.0, 1.25),
            payloads_kg=(0.0, 0.05, CAD_HEAD_KG),
            push_dur_range=(0.15, 0.25),
            action_rate_w=0.40,
            log_std_init=-2.0,
            lr=(1.5e-4, 2e-5),
            ent_coef=0.0,
            target_kl=0.02,
            minibatch_size=1024,
            eval_every=25,
            resume_log_std_init=-3.0,
            resume_lr=(1e-4, 2e-5),
            critic_lr_scale=5.0,
        ),
        # est.: Stage-2 polish from a stress checkpoint without act-delay saturation.
        "polish": Profile(
            name="polish",
            imu_delay_range=(0, 1),
            action_delay_range=(0, 0),
            obs_noise=STRESS_NOISE,
            noise_scale_range=(0.0, 0.25),
            payloads_kg=(0.0, 0.05, CAD_HEAD_KG),
            push_dur_range=(0.15, 0.25),
            action_rate_w=0.20,
            log_std_init=-2.0,
            lr=(8e-5, 1.5e-5),
            ent_coef=0.0,
            target_kl=0.02,
            minibatch_size=1024,
            eval_every=10,
            resume_log_std_init=-3.3,
            resume_lr=(4e-5, 1e-5),
            critic_lr_scale=5.0,
        ),
    }
)


class _RunningMeanStd:
    """Welford running mean/variance tracker in float64 for observation normalization."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(eps)

    def update(self, batch: Any) -> None:
        x = np.asarray(batch, dtype=np.float64)
        n = x.shape[0]
        if n == 0:
            return
        delta = np.mean(x, axis=0) - self.mean
        total = self.count + n
        m2 = self.var * self.count + np.var(x, axis=0) * n
        m2 = m2 + (delta * delta) * (self.count * n / total)
        self.mean = self.mean + delta * (n / total)
        self.var = m2 / total
        self.count = total

    def stats(self) -> tuple[Any, Any]:
        std = np.sqrt(np.maximum(self.var, 1e-6)).astype(np.float32)
        return self.mean.astype(np.float32), std

    def normalize(self, obs: Any, clip: float) -> Any:
        mean, std = self.stats()
        z = (np.asarray(obs, dtype=np.float32) - mean) / std
        return np.clip(z, -clip, clip).astype(np.float32)


class _BestSnapshot(NamedTuple):
    """Best snapshot under one selection score (`_Selector` keeps one per objective)."""

    score: tuple[float, ...]
    state_dict: dict[str, Any]
    obs_rms: _RunningMeanStd
    update: int


def _mean_or_none(vals: list[float], ndigits: int) -> float | None:
    """Rounded mean, or None for an empty or NaN-mean window."""
    if not vals:
        return None
    mean = float(np.mean(vals))
    return None if math.isnan(mean) else round(mean, ndigits)


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    last_values: np.ndarray,
    trunc_values: dict[tuple[int, int], float],
    gamma: float,
    gae_lambda: float,
) -> np.ndarray:
    """GAE over (T, N) buffers; truncation bootstraps its final obs but still cuts the trace."""
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(rewards.shape[0])):
        nonterminal = 1.0 - terminated[t]
        next_val = last_values.copy() if t == rewards.shape[0] - 1 else values[t + 1].copy()
        for env_i in np.flatnonzero(truncated[t]):
            next_val[env_i] = trunc_values[(t, int(env_i))]
        delta = rewards[t] + gamma * next_val * nonterminal - values[t]
        not_done = 1.0 - np.logical_or(terminated[t] > 0.5, truncated[t]).astype(np.float32)
        last_gae = delta + gamma * gae_lambda * not_done * last_gae
        advantages[t] = last_gae
    return advantages


def _mlp(dims: tuple[int, ...], out_gain: float) -> list[Any]:
    """Orthogonal-init Linear layers with Tanh between, as a flat list (stable state_dict keys)."""
    import torch.nn as nn

    layers: list[Any] = []
    for i, (n_in, n_out) in enumerate(pairwise(dims)):
        linear = nn.Linear(n_in, n_out)
        gain = out_gain if i == len(dims) - 2 else math.sqrt(2.0)
        nn.init.orthogonal_(linear.weight, gain=gain)
        nn.init.constant_(linear.bias, 0.0)
        layers += [linear, nn.Tanh()]
    return layers[:-1]


def _build_actor_critic(obs_dim: int, action_dim: int, log_std_init: float = -1.6) -> Any:
    """Construct [128, 128] tanh actor-critic with orthogonal initialization."""
    import torch
    import torch.nn as nn

    class ActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.actor = nn.Sequential(*_mlp((obs_dim, 128, 128, action_dim), 0.01), nn.Tanh())
            self.critic = nn.Sequential(*_mlp((obs_dim, 128, 128, 1), 1.0))
            self.log_std = nn.Parameter(torch.full((action_dim,), log_std_init))

        def value(self, obs: torch.Tensor) -> torch.Tensor:
            return self.critic(obs).squeeze(-1)

        def act_and_eval(
            self, obs: torch.Tensor, action: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            from torch.distributions import Normal

            mean = self.actor(obs)
            std = torch.exp(torch.clamp(self.log_std, -4.0, 0.5)).expand_as(mean)
            dist = Normal(mean, std)
            if action is None:
                action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            return action, log_prob, dist.entropy().sum(dim=-1), self.value(obs)

    return ActorCritic()


class _EvalResult(NamedTuple):
    score: tuple[float, float, float, float]  # (gated_passed, stress_passed, -margin, min_walk_dx)
    line: str
    ready: bool
    stress_score: tuple[float, float] | None  # (stress_passed, -stress_margin); None if not run


def _margin(rows: Any) -> float:
    """Summed hinge penalty toward the 50% peak / 30% RMS / 0.10 m walk gates (0 = comfortable)."""
    from rl.eval_sim2sim import MIN_WALK_DIST_M
    from sim.rollout import MAX_PEAK_PCT, MAX_RMS_PCT

    return sum(
        max(0.0, r.peak_pct - MAX_PEAK_PCT) / 5.0
        + max(0.0, r.peak_pct - 45.0) / 50.0
        + max(0.0, r.rms_pct - MAX_RMS_PCT) / 3.0
        + max(0.0, r.rms_pct - 28.0) / 30.0
        + (
            max(0.0, MIN_WALK_DIST_M - r.dist_x_m) * 20.0
            + max(0.0, EARLY_STOP_DIST_M - r.dist_x_m) * 2.0
            if r.name.startswith("walk")
            else 0.0
        )
        + (10.0 if r.fell or r.self_col else 0.0)
        for r in rows
    )


def _eval_snapshot(layers: Any, obs_rms: _RunningMeanStd, profile: str = "bare") -> _EvalResult:
    """Run the real ADR gates (plus stress on non-bare profiles once all gates pass)."""
    from rl.eval_sim2sim import (
        SCENARIO_PUSH,
        SCENARIO_STAND,
        SCENARIO_WALK,
        run_stress_suite,
        run_suite,
    )
    from rl.policy import NumpyPolicy
    from rl.spec import DEFAULT_OBS_CLIP

    mean, std = obs_rms.stats()
    policy = NumpyPolicy.from_arrays(layers, mean, std, DEFAULT_OBS_CLIP)
    gated = [r for r in run_suite(policy) if r.gating]
    gated_passed = sum(r.passed for r in gated)
    all_gated = gated_passed == len(gated)
    # Stress is the slow suite: skip it for bare or candidates that already lose a gated row.
    use_stress = profile != "bare"
    stress = run_stress_suite(policy, seed=STRESS_SELECT_SEED) if use_stress and all_gated else []
    stress_passed = sum(r.passed for r in stress)
    stress_margin = _margin(stress)
    min_walk_dx = min(r.dist_x_m for r in gated if r.name.startswith("walk"))
    score = (gated_passed, stress_passed, -(_margin(gated) + 0.5 * stress_margin), min_walk_dx)

    by_name = {r.name: r for r in gated}
    stand, walk, push = (by_name[n] for n in (SCENARIO_STAND, SCENARIO_WALK, SCENARIO_PUSH))
    line = f"passed={gated_passed}/{len(gated)} stand_rms={stand.rms_pct:.1f} " + " ".join(
        f"{tag}_dx={r.dist_x_m:+.3f} {tag}_up={r.upright_s:.1f} {tag}_peak={r.peak_pct:.1f} "
        f"{tag}_rms={r.rms_pct:.1f} {tag}_col={r.self_col} {tag}_fell={r.fell}"
        for tag, r in (("walk", walk), ("push", push))
    )

    def comfortable(rows: Any) -> bool:
        return all(
            r.peak_pct < EARLY_STOP_PEAK_PCT and r.dist_x_m >= EARLY_STOP_DIST_M for r in rows
        )

    ready = all_gated and comfortable((walk, push))
    if use_stress:
        line += f" stress={stress_passed}/{len(stress)} stress_margin={stress_margin:.2f}"
        ready = (
            ready
            and bool(stress)
            and stress_passed == len(stress)
            and comfortable(r for r in stress if r.name.startswith("walk"))
        )
    return _EvalResult(score, line, ready, (stress_passed, -stress_margin) if stress else None)


def _snapshot(
    agent: Any, obs_rms: _RunningMeanStd, score: tuple[float, ...], update: int
) -> _BestSnapshot:
    state = {k: v.detach().clone() for k, v in agent.state_dict().items()}
    return _BestSnapshot(score, state, copy.deepcopy(obs_rms), update)


class _Selector:
    """Multi-objective checkpoint selection; `best` is what gets exported as the policy.

    `best` maximises `(gated_passed, stress_passed, -(gated_margin + 0.5 * stress_margin),
    min_walk_dx)`. On non-bare profiles (`stress`, `polish`), the stress suite (seed
    `STRESS_SELECT_SEED`) runs only for candidates passing every gated row. `best_stress` tracks
    the best `(stress_passed, -stress_margin)` snapshot among those evaluations and is exported as
    `best_stress/*` for diagnosis only; it is never auto-promoted.
    """

    def __init__(self, profile: str, on_log: Callable[[dict[str, Any]], None] | None) -> None:
        self.profile = profile
        self.on_log = on_log
        self.log: list[dict[str, Any]] = []
        self.best: _BestSnapshot | None = None
        self.best_stress: _BestSnapshot | None = None

    def evaluate(self, upd: int, agent: Any, obs_rms: _RunningMeanStd) -> bool:
        """Score the current policy, update the snapshots, and return whether to stop early."""
        from rl.export_onnx import extract_mlp_layers

        t0 = time.monotonic()
        res = _eval_snapshot(extract_mlp_layers(agent.actor), obs_rms, self.profile)
        eval_s = round(time.monotonic() - t0, 2)
        print(f"[eval upd={upd} t={eval_s:.1f}s] {res.line}")
        self.log.append(
            {"update": upd, "score": list(res.score), "summary": res.line, "eval_s": eval_s}
        )
        if self.best is None or res.score > self.best.score:
            self.best = _snapshot(agent, obs_rms, res.score, upd)
        if res.stress_score is not None and (
            self.best_stress is None or res.stress_score > self.best_stress.score
        ):
            self.best_stress = _snapshot(agent, obs_rms, res.stress_score, upd)
        if self.on_log is not None:
            gated_passed, stress_passed, neg_margin, min_walk_dx = res.score
            self.on_log(
                {
                    "update": upd,
                    "eval/gated_passed": gated_passed,
                    "eval/stress_passed": stress_passed,
                    "eval/neg_margin": neg_margin,
                    "eval/min_walk_dx": min_walk_dx,
                    "eval/eval_s": eval_s,
                }
            )
        return res.ready


@dataclass(frozen=True)
class PPOConfig:
    """PPO hyperparameters for one run (rollout shape, optimizer schedule, loss weights)."""

    num_envs: int
    rollout_steps: int
    minibatch_size: int
    lr_start: float
    lr_end: float
    ent_coef: float
    target_kl: float
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.rollout_steps

    @property
    def kl_stop(self) -> float:
        return 1.5 * self.target_kl


def _make_ppo_config(
    profile: Profile, *, resumed: bool, num_envs: int, rollout_steps: int
) -> PPOConfig:
    batch_size = num_envs * rollout_steps
    if profile.minibatch_size is None:
        minibatch_size = min(512, max(64, batch_size // 4))
    else:
        minibatch_size = min(profile.minibatch_size, batch_size)
    lr_start, lr_end = profile.resume_lr if resumed and profile.resume_lr else profile.lr
    return PPOConfig(
        num_envs=num_envs,
        rollout_steps=rollout_steps,
        minibatch_size=minibatch_size,
        lr_start=lr_start,
        lr_end=lr_end,
        ent_coef=0.0 if resumed else profile.ent_coef,  # resume fine-tunes without exploration
        target_kl=profile.target_kl,
    )


class _Rollout(NamedTuple):
    """One (T, N) on-policy batch plus what GAE needs to bootstrap it."""

    obs: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    values: np.ndarray
    last_raw_obs: np.ndarray
    trunc_records: list[tuple[int, int, np.ndarray]]
    episodes: list[dict[str, Any]]


def _collect_rollout(
    env: Any, agent: Any, obs_rms: _RunningMeanStd, raw_obs: np.ndarray, cfg: PPOConfig
) -> _Rollout:
    import torch

    from rl.spec import ACTION_DIM, DEFAULT_OBS_CLIP, OBS_DIM

    shape = (cfg.rollout_steps, cfg.num_envs)
    buf_obs = np.zeros((*shape, OBS_DIM), dtype=np.float32)
    buf_actions = np.zeros((*shape, ACTION_DIM), dtype=np.float32)
    buf_log_probs, buf_rewards, buf_terminated, buf_values = (
        np.zeros(shape, dtype=np.float32) for _ in range(4)
    )
    buf_truncated = np.zeros(shape, dtype=bool)
    trunc_records: list[tuple[int, int, np.ndarray]] = []
    episodes: list[dict[str, Any]] = []

    for step_t in range(cfg.rollout_steps):
        obs_rms.update(raw_obs)
        norm_obs = obs_rms.normalize(raw_obs, DEFAULT_OBS_CLIP)
        with torch.no_grad():
            act_t, logp_t, _, val_t = agent.act_and_eval(torch.from_numpy(norm_obs))
        actions_np = act_t.numpy()
        buf_obs[step_t], buf_actions[step_t] = norm_obs, actions_np
        buf_log_probs[step_t], buf_values[step_t] = logp_t.numpy(), val_t.numpy()

        raw_obs, rewards, terminated, truncated, info = env.step(np.clip(actions_np, -1.0, 1.0))
        buf_rewards[step_t] = rewards
        buf_terminated[step_t] = terminated
        buf_truncated[step_t] = truncated
        for env_i in np.flatnonzero(truncated):
            trunc_records.append((step_t, int(env_i), info["final_obs"][env_i].copy()))
        episodes.extend(info["episodes"])

    return _Rollout(
        buf_obs,
        buf_actions,
        buf_log_probs,
        buf_rewards,
        buf_terminated,
        buf_truncated,
        buf_values,
        raw_obs,
        trunc_records,
        episodes,
    )


class _UpdateStats(NamedTuple):
    pg_loss: float
    v_loss: float
    entropy: float
    approx_kl: float


def _ppo_update(
    agent: Any, optimizer: Any, roll: _Rollout, obs_rms: _RunningMeanStd, cfg: PPOConfig
) -> _UpdateStats:
    """GAE, then clipped-PPO epochs over shuffled minibatches with KL early-stop."""
    import torch
    import torch.nn as nn

    from rl.spec import DEFAULT_OBS_CLIP

    def value_of(raw: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return agent.value(torch.from_numpy(obs_rms.normalize(raw, DEFAULT_OBS_CLIP))).numpy()

    last_values = value_of(roll.last_raw_obs)
    trunc_values: dict[tuple[int, int], float] = {}
    if roll.trunc_records:
        tv = value_of(np.stack([rec[2] for rec in roll.trunc_records]))
        for (st, ei, _), v_val in zip(roll.trunc_records, tv, strict=True):
            trunc_values[(st, ei)] = float(v_val)

    advantages = _compute_gae(
        roll.rewards,
        roll.values,
        roll.terminated,
        roll.truncated,
        last_values,
        trunc_values,
        cfg.gamma,
        cfg.gae_lambda,
    )
    b_obs = torch.from_numpy(roll.obs.reshape(-1, roll.obs.shape[-1]))
    b_actions = torch.from_numpy(roll.actions.reshape(-1, roll.actions.shape[-1]))
    b_log_probs, b_advantages, b_returns = (
        torch.from_numpy(a.reshape(-1))
        for a in (roll.log_probs, advantages, advantages + roll.values)
    )
    b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

    indices = np.arange(cfg.batch_size)
    pg = v = ent = kl = 0.0
    for _ in range(cfg.ppo_epochs):
        np.random.shuffle(indices)
        for start in range(0, cfg.batch_size, cfg.minibatch_size):
            mb_idx = torch.from_numpy(indices[start : start + cfg.minibatch_size])
            _, new_logp, entropy, new_val = agent.act_and_eval(b_obs[mb_idx], b_actions[mb_idx])
            log_ratio = new_logp - b_log_probs[mb_idx]
            ratio = torch.exp(log_ratio)
            with torch.no_grad():
                kl = float(((ratio - 1.0) - log_ratio).mean().item())
            if kl > cfg.kl_stop:
                break

            mb_adv = b_advantages[mb_idx]
            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()
            v_loss = 0.5 * ((new_val - b_returns[mb_idx]) ** 2).mean()
            ent_loss = entropy.mean()
            loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent_loss

            optimizer.zero_grad()
            loss.backward()
            # One group on `bare` (joint clip); actor/critic split on non-unit critic_lr_scale.
            for pg in optimizer.param_groups:
                nn.utils.clip_grad_norm_(pg["params"], cfg.max_grad_norm)
            optimizer.step()

            pg, v, ent = float(pg_loss.item()), float(v_loss.item()), float(ent_loss.item())
        if kl > cfg.kl_stop:  # the KL break above ends all remaining epochs too
            break
    return _UpdateStats(pg, v, ent, kl)


def _export(
    agent: Any,
    optimizer: Any,
    obs_rms: _RunningMeanStd,
    best_stress: _BestSnapshot | None,
    ckpt_extra: dict[str, Any],
    summary: dict[str, Any],
    last_snap: _BestSnapshot | None = None,
) -> dict[str, bytes]:
    """Export `policy.onnx`, `policy_weights.json`, `ckpt.pt`, `train_log.json` (+ extras).

    `agent`/`obs_rms` must already hold the selected policy. `last/ckpt.pt` (the resumable final
    policy when it differs from the selection) and `best_stress/*` are never auto-promoted.
    """
    import torch

    from rl.export_onnx import export_policy, extract_mlp_layers
    from rl.spec import DEFAULT_OBS_CLIP, GaitTable, make_reference_gaits
    from sim.duck import build_model

    walk_gait = GaitTable.from_reference(make_reference_gaits(build_model("position"))["walk"])
    names = ["policy.onnx", "policy_weights.json", "ckpt.pt", "train_log.json"]

    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)

        def export_policy_files(rms: _RunningMeanStd, subdir: str) -> float:
            out = root / subdir
            out.mkdir(exist_ok=True)
            mean, std = rms.stats()
            return export_policy(
                extract_mlp_layers(agent.actor),
                mean,
                std,
                out / "policy.onnx",
                out / "policy_weights.json",
                obs_clip=DEFAULT_OBS_CLIP,
                torch_actor=agent.actor,
                walk_gait=walk_gait,
            )

        summary["onnx_parity_err"] = export_policy_files(obs_rms, "")

        def save_ckpt(state: Any, rms: _RunningMeanStd, path: Path) -> None:
            mean, std = rms.stats()
            torch.save(
                {
                    "model_state_dict": state,
                    "obs_mean": mean.tolist(),
                    "obs_std": std.tolist(),
                    "obs_count": float(rms.count),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "obs_clip": DEFAULT_OBS_CLIP,
                    **ckpt_extra,
                },
                path,
            )

        # `ckpt.pt` holds the best-eval weights with the latest Adam moments.
        save_ckpt(agent.state_dict(), obs_rms, root / "ckpt.pt")
        if last_snap is not None:
            (root / "last").mkdir(exist_ok=True)
            names.append("last/ckpt.pt")
            save_ckpt(last_snap.state_dict, last_snap.obs_rms, root / "last" / "ckpt.pt")
        if best_stress is not None:
            agent.load_state_dict(best_stress.state_dict)  # after ckpt.pt: it holds the selection
            names += ["best_stress/policy.onnx", "best_stress/policy_weights.json"]
            summary["best_stress_parity_err"] = export_policy_files(
                best_stress.obs_rms, "best_stress"
            )
        (root / "train_log.json").write_text(json.dumps(summary, indent=2))
        return {name: (root / name).read_bytes() for name in names}


def train_ppo(
    *,
    max_steps: int = MAX_STEPS,
    deadline_s: float = DEADLINE_S,
    seed: int = 0,
    num_envs: int = 16,
    rollout_steps: int = 128,
    num_workers: int | None = None,
    use_mp: bool = False,
    eval_every_updates: int | None = None,
    resume_ckpt: Path | None = None,
    profile: str = "bare",
    on_log: Callable[[dict[str, Any]], None] | None = None,
    meta: Mapping[str, Any] = MappingProxyType({}),
) -> dict[str, bytes]:
    """Train residual PPO on CPU, export ONNX/JSON/ckpt/log, and return artifact bytes.

    `profile` selects a `PROFILES` recipe; `on_log` receives every update/eval entry; `meta`
    (git_sha, run_id, wandb_url, ...) is merged into the `train_log.json` summary.
    """
    import torch

    from rl.env import VecDuckEnv
    from rl.spec import ACTION_DIM, OBS_DIM

    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {sorted(PROFILES)}, got {profile!r}")
    prof = PROFILES[profile]
    resumed = resume_ckpt is not None
    if eval_every_updates is None:
        resumed_every = prof.resume_eval_every if resumed else None
        eval_every_updates = resumed_every if resumed_every is not None else prof.eval_every
    for name, value, bad, rule in (
        ("max_steps", max_steps, max_steps < 1, ">= 1"),
        ("deadline_s", deadline_s, deadline_s <= 0.0, "> 0"),
        ("num_envs", num_envs, num_envs < 1, ">= 1"),
        ("rollout_steps", rollout_steps, rollout_steps < 1, ">= 1"),
        ("eval_every_updates", eval_every_updates, eval_every_updates < 0, ">= 0"),
    ):
        if bad:
            raise ValueError(f"{name} must be {rule}, got {value}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    cfg = _make_ppo_config(prof, resumed=resumed, num_envs=num_envs, rollout_steps=rollout_steps)

    agent = _build_actor_critic(OBS_DIM, ACTION_DIM, prof.log_std_init)
    obs_rms = _RunningMeanStd((OBS_DIM,))
    optimizer_state = None
    if resume_ckpt is not None:
        if not resume_ckpt.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_ckpt}")
        ckpt = torch.load(resume_ckpt, map_location="cpu", weights_only=True)
        ckpt_profile = ckpt.get("profile", "bare")
        if ckpt_profile == profile:
            agent.load_state_dict(ckpt["model_state_dict"])
            optimizer_state = ckpt.get("optimizer_state_dict")
        else:  # the old critic's value scale and Adam moments don't transfer across recipes
            print(
                f"Cross-profile resume ({ckpt_profile} -> {profile}): "
                "resetting critic and optimizer"
            )
            actor_state = {
                k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("critic.")
            }
            missing, unexpected = agent.load_state_dict(actor_state, strict=False)
            bad_missing = [k for k in missing if not k.startswith("critic.")]
            if bad_missing or unexpected:
                raise ValueError(
                    f"Cross-profile checkpoint key mismatch: "
                    f"missing={bad_missing}, unexpected={unexpected}"
                )
        resume_std = prof.resume_log_std_init
        with torch.no_grad():
            agent.log_std.fill_(prof.log_std_init if resume_std is None else resume_std)
        obs_rms.mean = np.asarray(ckpt["obs_mean"], dtype=np.float64)
        obs_rms.var = np.asarray(ckpt["obs_std"], dtype=np.float64) ** 2
        obs_rms.count = float(ckpt.get("obs_count", 1_000_000.0))
    log_std_init = agent.log_std[0].item()
    groups = (
        ((list(agent.parameters()), 1.0),)
        if prof.critic_lr_scale == 1.0
        else (
            ([*agent.actor.parameters(), agent.log_std], 1.0),
            (list(agent.critic.parameters()), prof.critic_lr_scale),
        )
    )
    optimizer = torch.optim.Adam(
        [{"params": p, "lr": cfg.lr_start * k, "lr_scale": k} for p, k in groups],
        lr=cfg.lr_start,
        eps=1e-5,
    )
    if optimizer_state is not None:
        if len(optimizer_state.get("param_groups", ())) == len(optimizer.param_groups):
            optimizer.load_state_dict(optimizer_state)
            for pg, (_, scale) in zip(optimizer.param_groups, groups, strict=True):
                pg["lr_scale"] = scale
                pg["lr"] = cfg.lr_start * scale
        else:
            print("WARNING: optimizer param-group mismatch in checkpoint; optimizer reset")

    t_start = time.monotonic()
    total_steps = update_idx = 0
    log_entries: list[dict[str, Any]] = []
    recent_episodes: list[dict[str, Any]] = []
    selector = _Selector(profile, on_log)
    run_evals = deadline_s >= 60.0 and eval_every_updates > 0

    with VecDuckEnv(
        num_envs,
        seed=seed,
        max_episode_steps=500,
        randomize=True,
        payloads_kg=prof.payloads_kg,
        num_workers=num_workers,
        use_mp=use_mp,
        imu_delay_range=prof.imu_delay_range,
        action_delay_range=prof.action_delay_range,
        obs_noise=prof.obs_noise,
        push_dur_range=prof.push_dur_range,
        noise_scale_range=prof.noise_scale_range,
        action_rate_w=prof.action_rate_w,
    ) as env:
        print(
            f"PPO start: profile={profile} num_envs={num_envs} num_workers={env.num_workers} "
            f"use_mp={use_mp} cpu_count={os.cpu_count()} "
            f"max_steps={max_steps} deadline_s={deadline_s}"
        )
        raw_obs = env.reset(seed=seed)
        if run_evals and resumed:
            selector.evaluate(0, agent, obs_rms)  # baseline: nothing worse is ever exported

        while total_steps < max_steps:
            elapsed = time.monotonic() - t_start
            if elapsed >= deadline_s:
                break

            frac = min(1.0, max(total_steps / max_steps, elapsed / deadline_s))
            lr_now = cfg.lr_start + (cfg.lr_end - cfg.lr_start) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now * pg.get("lr_scale", 1.0)

            roll = _collect_rollout(env, agent, obs_rms, raw_obs, cfg)
            raw_obs = roll.last_raw_obs
            recent_episodes.extend(roll.episodes)
            total_steps += cfg.batch_size
            stats = _ppo_update(agent, optimizer, roll, obs_rms, cfg)

            update_idx += 1
            if (
                run_evals
                and update_idx % eval_every_updates == 0
                and selector.evaluate(update_idx, agent, obs_rms)
            ):
                print(
                    f"Early stop at upd={update_idx}: all gates"
                    f"{' + stress' if profile != 'bare' else ''}, walk/push "
                    f"peak<{EARLY_STOP_PEAK_PCT:.0f}%, dx>={EARLY_STOP_DIST_M} m"
                )
                break
            elapsed = time.monotonic() - t_start
            if update_idx == 1 or update_idx % 10 == 0 or total_steps >= max_steps:
                ep_window = recent_episodes[-50:]
                walk_eps = [e for e in ep_window if e.get("cmd_vx", 0.0) > 0.0]
                sps = total_steps / max(elapsed, 1e-6)
                entry = {
                    "update": update_idx,
                    "steps": total_steps,
                    "elapsed_s": round(elapsed, 2),
                    "sps": round(sps, 1),
                    "mean_return": _mean_or_none([e["return"] for e in ep_window], 2),
                    "mean_len": _mean_or_none([e["length"] for e in ep_window], 1),
                    "mean_peak_pct": _mean_or_none([e["peak_pct"] for e in ep_window], 1),
                    "mean_rms_pct": _mean_or_none([e["rms_pct"] for e in ep_window], 1),
                    "mean_walk_dist_x": _mean_or_none([e["dist_x"] for e in walk_eps], 4),
                    "pg_loss": round(stats.pg_loss, 4),
                    "v_loss": round(stats.v_loss, 4),
                    "entropy": round(stats.entropy, 4),
                    "approx_kl": round(stats.approx_kl, 5),
                }
                log_entries.append(entry)
                if on_log is not None:
                    on_log(entry)
                print(
                    f"[upd={update_idx:4d} steps={total_steps:8d} t={elapsed:6.1f}s "
                    f"sps={sps:7.1f}] ret={entry['mean_return']} len={entry['mean_len']} "
                    f"peak={entry['mean_peak_pct']}% rms={entry['mean_rms_pct']}% "
                    f"walk_dx={entry['mean_walk_dist_x']} kl={stats.approx_kl:.4f}"
                )

    last_snap = None
    if run_evals:
        if not selector.log or selector.log[-1]["update"] != update_idx:
            selector.evaluate(update_idx, agent, obs_rms)
        best = selector.best
        assert best is not None
        if best.update != update_idx:
            last_snap = _snapshot(agent, obs_rms, (), update_idx)
        agent.load_state_dict(best.state_dict)
        obs_rms = best.obs_rms
        print(f"Exporting best checkpoint from update {best.update} score={best.score}")

    total_elapsed = time.monotonic() - t_start
    best_stress = selector.best_stress
    summary = {
        "steps": total_steps,
        "elapsed_s": round(total_elapsed, 3),
        "throughput_sps": round(total_steps / max(total_elapsed, 1e-6), 1),
        "num_envs": num_envs,
        "seed": seed,
        "resumed": resumed,
        "profile": profile,
        "log_std_init": log_std_init,
        "lr_start": cfg.lr_start,
        "lr_end": cfg.lr_end,
        "ent_coef": cfg.ent_coef,
        "updates": log_entries,
        "evals": selector.log,
        "best_eval_update": selector.best.update if selector.best is not None else None,
        "best_stress_update": best_stress.update if best_stress is not None else None,
        **meta,
    }
    ckpt_extra = {
        "steps": total_steps,
        "elapsed_s": total_elapsed,
        "seed": seed,
        "profile": profile,
    }
    artifacts = _export(agent, optimizer, obs_rms, best_stress, ckpt_extra, summary, last_snap)
    print(
        f"Export complete: {total_steps} steps in {total_elapsed:.2f}s "
        f"({summary['throughput_sps']:.1f} steps/s), "
        f"ONNX max parity err={summary['onnx_parity_err']:.3e}"
    )
    return artifacts


def _warn_wandb(action: str, exc: Exception) -> None:
    print(f"WARNING: W&B {action} failed (training continues): {exc!r}", file=sys.stderr)


_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _validate_run_id(run_id: str) -> str:
    """Validate `run_id` as a safe single directory name (rejects `.`, `..`, slashes)."""
    if run_id in (".", "..") or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError(f"run_id must be a safe single directory name, got {run_id!r}")
    return run_id


def _wandb_logger(
    config: dict[str, Any], *, enabled: bool, run_name: str
) -> tuple[Callable[[dict[str, Any]], None] | None, Callable[[], None], str | None]:
    """Optional W&B run as `(log_fn, finish_fn, url)`; W&B can never crash training.

    Without `enabled` and `WANDB_API_KEY` this returns no-ops without importing `wandb`.
    """
    if not enabled:
        return None, lambda: None, None
    if not os.environ.get("WANDB_API_KEY"):
        print("info: W&B skipped (WANDB_API_KEY not set)", file=sys.stderr)
        return None, lambda: None, None
    try:
        import wandb

        run = wandb.init(
            project="bipedal-duck",
            name=run_name,
            config=config,
            settings=wandb.Settings(init_timeout=30),
        )
        url = getattr(run, "url", None)
    except Exception as exc:
        _warn_wandb("init", exc)
        return None, lambda: None, None

    def log_fn(data: dict[str, Any]) -> None:
        try:
            run.log(data)
        except Exception as exc:
            _warn_wandb("log", exc)

    def finish_fn() -> None:
        try:
            run.finish()
        except Exception as exc:
            _warn_wandb("finish", exc)

    return log_fn, finish_fn, url


def _train_logged(
    *,
    wandb_enabled: bool,
    run_name: str,
    meta: Mapping[str, Any],
    on_complete: Callable[[dict[str, bytes]], None] | None = None,
    **train_kwargs: Any,
) -> dict[str, bytes]:
    """`train_ppo` wrapped in an optional W&B run; persists artifacts before `finish()`."""
    config = {k: str(v) if isinstance(v, Path) else v for k, v in train_kwargs.items()}
    on_log, finish, url = _wandb_logger(
        {**config, **meta}, enabled=wandb_enabled, run_name=run_name
    )
    try:
        artifacts = train_ppo(**train_kwargs, on_log=on_log, meta={**meta, "wandb_url": url})
        if on_complete is not None:
            on_complete(artifacts)
        return artifacts
    finally:
        finish()


def _resolve_resume_path(root: Path, resume_from: str) -> Path:
    """Resolve `resume_from` strictly inside `root`; absolute paths and `..` are rejected."""
    rel = Path(resume_from)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"resume_from must be relative to {root}, no '..': got {resume_from!r}")
    path = root / rel
    if not path.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {path}")
    return path


def _git_sha() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def _check_modal_deadline(deadline_s: float) -> None:
    if not 0.0 < deadline_s <= MODAL_DEADLINE_CAP_S:
        raise ValueError(
            f"deadline_s must be in (0, {MODAL_DEADLINE_CAP_S}] on Modal, got {deadline_s}"
        )


if app is not None:

    @app.function(
        cpu=32.0,
        memory=16384,
        gpu=None,
        timeout=MODAL_TIMEOUT_S,
        retries=0,
        volumes={str(REMOTE_ARTIFACTS_DIR): artifacts_vol},
        secrets=(
            [modal.Secret.from_name("wandb")]
            if os.environ.get("BIPEDAL_DUCK_MODAL_WANDB", "1") != "0"
            else []
        ),
    )
    def train_remote(
        max_steps: int = MAX_STEPS,
        deadline_s: float = DEADLINE_S,
        seed: int = 0,
        resume: bool = False,
        resume_from: str = "ckpt.pt",
        profile: str = "bare",
        eval_every_updates: int | None = None,
        wandb_enabled: bool = True,
        git_sha: str = "unknown",
        run_id: str = "run",
    ) -> dict[str, bytes]:
        """Run CPU PPO in a 32-core Modal container; artifacts go to /artifacts/runs/<run_id>."""
        _check_modal_deadline(deadline_s)
        _validate_run_id(run_id)
        resume_ckpt = _resolve_resume_path(REMOTE_ARTIFACTS_DIR, resume_from) if resume else None

        def _persist(artifacts: dict[str, bytes]) -> None:
            _write_artifacts(artifacts, REMOTE_ARTIFACTS_DIR / "runs" / run_id)
            if artifacts_vol is not None:
                artifacts_vol.commit()

        return _train_logged(
            wandb_enabled=wandb_enabled,
            run_name=run_id,
            meta={"git_sha": git_sha, "run_id": run_id},
            on_complete=_persist,
            max_steps=max_steps,
            deadline_s=deadline_s,
            seed=seed,
            num_envs=64,
            rollout_steps=64,
            num_workers=32,
            use_mp=True,
            eval_every_updates=eval_every_updates,
            resume_ckpt=resume_ckpt,
            profile=profile,
        )

    @app.local_entrypoint()
    def main(
        steps: int = MAX_STEPS,
        deadline_s: float = DEADLINE_S,
        seed: int = 0,
        resume: bool = False,
        resume_from: str = "ckpt.pt",
        profile: str = "bare",
        eval_every: int = -1,  # -1: profile default; 0: no evals
        wandb: bool = True,
        out_dir: str = str(ARTIFACTS_DIR / "candidate"),
    ) -> None:
        """Launch Modal CPU PPO training and write artifacts into rl/artifacts/candidate/."""
        _check_modal_deadline(deadline_s)
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {sorted(PROFILES)}, got {profile!r}")
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{profile}-s{seed}"
        src = resume_from if resume else "scratch"
        print(
            f"Launching Modal run_id={run_id} (profile={profile}, resume={src}) "
            f"-> /artifacts/runs/{run_id}"
        )
        artifacts = train_remote.remote(
            max_steps=steps,
            deadline_s=deadline_s,
            seed=seed,
            resume=resume,
            resume_from=resume_from,
            profile=profile,
            eval_every_updates=None if eval_every < 0 else eval_every,
            wandb_enabled=wandb,
            git_sha=_git_sha(),
            run_id=run_id,
        )
        _write_artifacts(artifacts, Path(out_dir))


def _write_artifacts(artifacts: dict[str, bytes], out_dir: Path) -> None:
    """Persist exported policy and log bytes (names may be nested) to out_dir."""
    for name, payload in artifacts.items():
        (out_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / name).write_bytes(payload)
    print(f"Wrote {sorted(artifacts)} to {out_dir}")


def _parse_args() -> argparse.Namespace:
    description = "Train residual PPO locally (--smoke) or via Modal."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--smoke", action="store_true", help="Run local CPU PPO smoke test.")
    parser.add_argument("--steps", type=int, default=None, help="Total environment steps.")
    parser.add_argument("--num-envs", type=int, default=None, help="Number of parallel envs.")
    parser.add_argument("--deadline-s", type=float, default=DEADLINE_S, help="Wall-clock cap (s).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="bare", help="Recipe.")
    parser.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help="Gate-eval every N updates (0 = never; default: profile, or 0 under --smoke).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from --resume-from.")
    parser.add_argument(
        "--resume-from",
        default="ckpt.pt",
        help="Checkpoint path relative to rl/artifacts/ (/artifacts on Modal).",
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Enable optional W&B logging on local --smoke runs."
    )
    out_help = "Output directory for artifacts."
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR / "smoke", help=out_help)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.smoke:
        raise SystemExit(
            "Use `modal run rl/train_modal.py` for cloud training "
            "or `python -m rl.train_modal --smoke` locally."
        )
    cpu_cnt = os.cpu_count() or 4
    n_envs = args.num_envs if args.num_envs is not None else min(8, cpu_cnt)
    steps = args.steps if args.steps is not None else SMOKE_STEPS
    result = _train_logged(
        wandb_enabled=args.wandb,
        run_name=f"smoke-{args.profile}-s{args.seed}",
        meta={"git_sha": _git_sha(), "run_id": "smoke"},
        max_steps=steps,
        deadline_s=args.deadline_s,
        seed=args.seed,
        num_envs=n_envs,
        rollout_steps=128,
        eval_every_updates=0 if args.eval_every is None else args.eval_every,  # fast by default
        resume_ckpt=_resolve_resume_path(ARTIFACTS_DIR, args.resume_from) if args.resume else None,
        profile=args.profile,
    )
    _write_artifacts(result, args.out_dir)
