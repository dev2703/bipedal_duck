"""Clean-room CPU PPO trainer for Modal (16 vCPU) and local `--smoke` verification."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

try:
    import modal
except ImportError:
    modal = None

APP_NAME = "bipedal-duck-rl"
VOLUME_NAME = "bipedal-duck-rl-artifacts"
REMOTE_ARTIFACTS_DIR = Path("/artifacts")
MAX_STEPS = 25_000_000
SMOKE_STEPS = 20_000
DEADLINE_S = 720.0
MODAL_TIMEOUT_S = 900
MODAL_DEADLINE_CAP_S = MODAL_TIMEOUT_S - 60.0  # margin to export before Modal kills the container
EARLY_STOP_PEAK_PCT = 48.0
EARLY_STOP_DIST_M = 0.105
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

if modal is not None:
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "mujoco==4.1.0",
            "numpy>=2.0",
            "onnx>=1.16",
            "onnxruntime>=1.19",
        )
        .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
        .workdir("/root")
        .env({"PYTHONPATH": "/root", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        .add_local_dir("sim", remote_path="/root/sim", ignore=["__pycache__", "*.pyc"])
        .add_local_dir(
            "rl", remote_path="/root/rl", ignore=["__pycache__", "*.pyc", "artifacts"]
        )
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


class _RunningMeanStd:
    """Welford running mean/variance tracker in float64 for observation normalization."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(eps)

    def update(self, batch: Any) -> None:
        x = np.asarray(batch, dtype=np.float64)
        batch_count = x.shape[0]
        if batch_count == 0:
            return
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta * delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def stats(self) -> tuple[Any, Any]:
        std = np.sqrt(np.maximum(self.var, 1e-6)).astype(np.float32)
        return self.mean.astype(np.float32), std

    def normalize(self, obs: Any, clip: float) -> Any:
        mean, std = self.stats()
        return np.clip((np.asarray(obs, dtype=np.float32) - mean) / std, -clip, clip).astype(
            np.float32
        )


class _BestSnapshot(NamedTuple):
    """Best gate-eval snapshot seen so far."""

    score: tuple[int, int, float, float]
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


def _build_actor_critic(obs_dim: int, action_dim: int) -> Any:
    """Construct [128, 128] tanh actor-critic with orthogonal initialization."""
    import torch
    import torch.nn as nn

    def _init_linear(layer: nn.Linear, gain: float) -> nn.Linear:
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0.0)
        return layer

    class ActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            hidden_gain = math.sqrt(2.0)
            self.actor = nn.Sequential(
                _init_linear(nn.Linear(obs_dim, 128), hidden_gain),
                nn.Tanh(),
                _init_linear(nn.Linear(128, 128), hidden_gain),
                nn.Tanh(),
                _init_linear(nn.Linear(128, action_dim), 0.01),
                nn.Tanh(),
            )
            self.critic = nn.Sequential(
                _init_linear(nn.Linear(obs_dim, 128), hidden_gain),
                nn.Tanh(),
                _init_linear(nn.Linear(128, 128), hidden_gain),
                nn.Tanh(),
                _init_linear(nn.Linear(128, 1), 1.0),
            )
            self.log_std = nn.Parameter(torch.full((action_dim,), -1.6))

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
            entropy = dist.entropy().sum(dim=-1)
            return action, log_prob, entropy, self.value(obs)

    return ActorCritic()


def _eval_snapshot(layers: Any, obs_rms: _RunningMeanStd) -> Any:
    """Run the real ADR gates on an in-memory policy; return (score, summary, ready_to_stop)."""
    from rl.eval_sim2sim import (
        MIN_UPRIGHT_S,
        MIN_WALK_DIST_M,
        SCENARIO_PUSH,
        SCENARIO_STAND,
        SCENARIO_WALK,
        run_suite,
    )
    from rl.policy import NumpyPolicy
    from rl.spec import DEFAULT_OBS_CLIP
    from sim.rollout import MAX_PEAK_PCT, MAX_RMS_PCT

    mean, std = obs_rms.stats()
    results = run_suite(NumpyPolicy.from_arrays(layers, mean, std, DEFAULT_OBS_CLIP))
    gated = [r for r in results if r.gating]
    margin = sum(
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
        for r in gated
    )
    walk_dx = [r.dist_x_m for r in gated if r.name.startswith("walk")]
    n_walk_upright_walking = sum(
        (not r.fell)
        and (not r.self_col)
        and (r.upright_s >= MIN_UPRIGHT_S)
        and (r.dist_x_m >= MIN_WALK_DIST_M)
        for r in gated
        if r.name.startswith("walk")
    )
    score = (sum(r.passed for r in gated), n_walk_upright_walking, -margin, min(walk_dx))
    by_name = {r.name: r for r in gated}
    stand, walk, push = (by_name[n] for n in (SCENARIO_STAND, SCENARIO_WALK, SCENARIO_PUSH))
    line = (
        f"passed={score[0]}/{len(gated)} stand_rms={stand.rms_pct:.1f} "
        f"walk_dx={walk.dist_x_m:+.3f} walk_up={walk.upright_s:.1f} walk_peak={walk.peak_pct:.1f} "
        f"walk_rms={walk.rms_pct:.1f} walk_col={walk.self_col} walk_fell={walk.fell} "
        f"push_dx={push.dist_x_m:+.3f} push_up={push.upright_s:.1f} push_peak={push.peak_pct:.1f} "
        f"push_rms={push.rms_pct:.1f} push_col={push.self_col} push_fell={push.fell}"
    )
    ready = (
        score[0] == len(gated)
        and max(walk.peak_pct, push.peak_pct) < EARLY_STOP_PEAK_PCT
        and min(walk.dist_x_m, push.dist_x_m) >= EARLY_STOP_DIST_M
    )
    return score, line, ready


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
) -> dict[str, bytes]:
    """Train residual PPO on CPU, export ONNX/JSON/ckpt/log, and return artifact bytes."""
    import torch
    import torch.nn as nn

    from rl.env import VecDuckEnv
    from rl.export_onnx import export_policy, extract_mlp_layers
    from rl.spec import ACTION_DIM, DEFAULT_OBS_CLIP, OBS_DIM

    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if deadline_s <= 0.0:
        raise ValueError(f"deadline_s must be > 0, got {deadline_s}")
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    if rollout_steps < 1:
        raise ValueError(f"rollout_steps must be >= 1, got {rollout_steps}")
    if eval_every_updates is None:
        eval_every_updates = 5 if resume_ckpt is not None else 30
    if eval_every_updates < 0:
        raise ValueError(f"eval_every_updates must be >= 0, got {eval_every_updates}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.2
    ent_coef = 0.001
    vf_coef = 0.5
    max_grad_norm = 0.5
    lr_start = 3e-4
    lr_end = 8e-5
    ppo_epochs = 4
    target_kl = 0.03

    batch_size = num_envs * rollout_steps
    minibatch_size = min(512, max(64, batch_size // 4))

    agent = _build_actor_critic(OBS_DIM, ACTION_DIM)
    obs_rms = _RunningMeanStd((OBS_DIM,))
    optimizer_state = None
    if resume_ckpt is not None:
        if not resume_ckpt.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_ckpt}")
        ckpt = torch.load(resume_ckpt, map_location="cpu", weights_only=True)
        agent.load_state_dict(ckpt["model_state_dict"])
        with torch.no_grad():
            agent.log_std.fill_(-3.3)
        obs_rms.mean = np.asarray(ckpt["obs_mean"], dtype=np.float64)
        obs_rms.var = np.asarray(ckpt["obs_std"], dtype=np.float64) ** 2
        obs_rms.count = float(ckpt.get("obs_count", 1_000_000.0))
        optimizer_state = ckpt.get("optimizer_state_dict")
        ent_coef = 0.0
        lr_start = 4e-5
        lr_end = 1e-5
    log_std_init = agent.log_std[0].item()
    optimizer = torch.optim.Adam(agent.parameters(), lr=lr_start, eps=1e-5)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_start

    t_start = time.monotonic()
    total_steps = 0
    update_idx = 0
    log_entries: list[dict[str, Any]] = []
    recent_episodes: list[dict[str, Any]] = []
    eval_log: list[dict[str, Any]] = []
    best: _BestSnapshot | None = None
    run_evals = deadline_s >= 60.0 and eval_every_updates > 0

    def evaluate(upd: int) -> bool:
        nonlocal best
        layers = extract_mlp_layers(agent.actor)
        score, line, ready = _eval_snapshot(layers, obs_rms)
        print(f"[eval upd={upd}] {line}")
        eval_log.append({"update": upd, "score": list(score), "summary": line})
        if best is None or score > best.score:
            state = {k: v.detach().clone() for k, v in agent.state_dict().items()}
            best = _BestSnapshot(score, state, copy.deepcopy(obs_rms), upd)
        return ready

    with VecDuckEnv(
        num_envs=num_envs,
        seed=seed,
        max_episode_steps=500,
        randomize=True,
        num_workers=num_workers,
        use_mp=use_mp,
    ) as env:
        print(
            f"PPO start: num_envs={num_envs} num_workers={env.num_workers} "
            f"use_mp={use_mp} cpu_count={os.cpu_count()} "
            f"max_steps={max_steps} deadline_s={deadline_s}"
        )
        raw_obs = env.reset(seed=seed)
        if run_evals and resume_ckpt is not None:
            evaluate(0)

        while total_steps < max_steps:
            elapsed = time.monotonic() - t_start
            if elapsed >= deadline_s:
                break

            frac = min(1.0, max(total_steps / max_steps, elapsed / deadline_s))
            lr_now = lr_start + (lr_end - lr_start) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            buf_obs = np.zeros((rollout_steps, num_envs, OBS_DIM), dtype=np.float32)
            buf_actions = np.zeros((rollout_steps, num_envs, ACTION_DIM), dtype=np.float32)
            buf_log_probs = np.zeros((rollout_steps, num_envs), dtype=np.float32)
            buf_rewards = np.zeros((rollout_steps, num_envs), dtype=np.float32)
            buf_terminated = np.zeros((rollout_steps, num_envs), dtype=np.float32)
            buf_truncated = np.zeros((rollout_steps, num_envs), dtype=bool)
            buf_values = np.zeros((rollout_steps, num_envs), dtype=np.float32)
            trunc_records: list[tuple[int, int, np.ndarray]] = []

            for step_t in range(rollout_steps):
                obs_rms.update(raw_obs)
                norm_obs = obs_rms.normalize(raw_obs, DEFAULT_OBS_CLIP)
                buf_obs[step_t] = norm_obs

                with torch.no_grad():
                    obs_t = torch.from_numpy(norm_obs)
                    act_t, logp_t, _ent_t, val_t = agent.act_and_eval(obs_t)
                actions_np = act_t.cpu().numpy()
                buf_actions[step_t] = actions_np
                buf_log_probs[step_t] = logp_t.cpu().numpy()
                buf_values[step_t] = val_t.cpu().numpy()

                next_raw_obs, rewards, terminated, truncated, info = env.step(
                    np.clip(actions_np, -1.0, 1.0)
                )
                buf_rewards[step_t] = rewards
                buf_terminated[step_t] = terminated.astype(np.float32)
                buf_truncated[step_t] = truncated

                if np.any(truncated):
                    final_obs = info["final_obs"]
                    for env_i in np.flatnonzero(truncated):
                        trunc_records.append((step_t, int(env_i), final_obs[env_i].copy()))

                if info["episodes"]:
                    recent_episodes.extend(info["episodes"])
                raw_obs = next_raw_obs
                total_steps += num_envs

            with torch.no_grad():
                next_norm_obs = obs_rms.normalize(raw_obs, DEFAULT_OBS_CLIP)
                last_values = agent.value(torch.from_numpy(next_norm_obs)).cpu().numpy()

            trunc_values: dict[tuple[int, int], float] = {}
            if trunc_records:
                trunc_raw = np.stack([rec[2] for rec in trunc_records], axis=0)
                trunc_norm = obs_rms.normalize(trunc_raw, DEFAULT_OBS_CLIP)
                with torch.no_grad():
                    tv = agent.value(torch.from_numpy(trunc_norm)).cpu().numpy()
                for (st, ei, _), v_val in zip(trunc_records, tv, strict=True):
                    trunc_values[(st, ei)] = float(v_val)

            advantages = _compute_gae(
                buf_rewards,
                buf_values,
                buf_terminated,
                buf_truncated,
                last_values,
                trunc_values,
                gamma,
                gae_lambda,
            )
            returns = advantages + buf_values

            b_obs = torch.from_numpy(buf_obs.reshape(-1, OBS_DIM))
            b_actions = torch.from_numpy(buf_actions.reshape(-1, ACTION_DIM))
            b_log_probs = torch.from_numpy(buf_log_probs.reshape(-1))
            b_advantages = torch.from_numpy(advantages.reshape(-1))
            b_returns = torch.from_numpy(returns.reshape(-1))

            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

            indices = np.arange(batch_size)
            last_pg_loss = 0.0
            last_v_loss = 0.0
            last_ent = 0.0
            last_kl = 0.0
            for _ in range(ppo_epochs):
                np.random.shuffle(indices)
                stop_early = False
                for start in range(0, batch_size, minibatch_size):
                    mb_idx = torch.from_numpy(indices[start : start + minibatch_size])
                    _, new_logp, entropy, new_val = agent.act_and_eval(
                        b_obs[mb_idx], b_actions[mb_idx]
                    )
                    log_ratio = new_logp - b_log_probs[mb_idx]
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    last_kl = approx_kl
                    if approx_kl > 1.5 * target_kl:
                        stop_early = True
                        break

                    mb_adv = b_advantages[mb_idx]
                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss = 0.5 * ((new_val - b_returns[mb_idx]) ** 2).mean()

                    ent_loss = entropy.mean()
                    loss = pg_loss + vf_coef * v_loss - ent_coef * ent_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                    optimizer.step()

                    last_pg_loss = float(pg_loss.item())
                    last_v_loss = float(v_loss.item())
                    last_ent = float(ent_loss.item())
                if stop_early:
                    break

            update_idx += 1
            if run_evals and update_idx % eval_every_updates == 0 and evaluate(update_idx):
                print(
                    f"Early stop at upd={update_idx}: all gates, walk/push "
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
                    "pg_loss": round(last_pg_loss, 4),
                    "v_loss": round(last_v_loss, 4),
                    "entropy": round(last_ent, 4),
                    "approx_kl": round(last_kl, 5),
                }
                log_entries.append(entry)
                print(
                    f"[upd={update_idx:4d} steps={total_steps:8d} t={elapsed:6.1f}s "
                    f"sps={sps:7.1f}] ret={entry['mean_return']} len={entry['mean_len']} "
                    f"peak={entry['mean_peak_pct']}% rms={entry['mean_rms_pct']}% "
                    f"walk_dx={entry['mean_walk_dist_x']} kl={last_kl:.4f}"
                )

    if run_evals:
        if not eval_log or eval_log[-1]["update"] != update_idx:
            evaluate(update_idx)
        assert best is not None
        agent.load_state_dict(best.state_dict)
        obs_rms = best.obs_rms
        print(f"Exporting best checkpoint from update {best.update} score={best.score}")

    total_elapsed = time.monotonic() - t_start
    obs_mean, obs_std = obs_rms.stats()
    layers = extract_mlp_layers(agent.actor)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        onnx_path = tmp / "policy.onnx"
        json_path = tmp / "policy_weights.json"
        ckpt_path = tmp / "ckpt.pt"
        log_path = tmp / "train_log.json"

        parity_err = export_policy(
            layers,
            obs_mean,
            obs_std,
            onnx_path,
            json_path,
            obs_clip=DEFAULT_OBS_CLIP,
            torch_actor=agent.actor,
        )
        torch.save(
            {
                "model_state_dict": agent.state_dict(),
                "obs_mean": obs_mean.tolist(),
                "obs_std": obs_std.tolist(),
                "obs_count": float(obs_rms.count),
                # Latest Adam moments, even when an earlier best-eval model is exported.
                "optimizer_state_dict": optimizer.state_dict(),
                "obs_clip": DEFAULT_OBS_CLIP,
                "steps": total_steps,
                "elapsed_s": total_elapsed,
                "seed": seed,
            },
            ckpt_path,
        )
        summary = {
            "steps": total_steps,
            "elapsed_s": round(total_elapsed, 3),
            "throughput_sps": round(total_steps / max(total_elapsed, 1e-6), 1),
            "num_envs": num_envs,
            "seed": seed,
            "resumed": resume_ckpt is not None,
            "log_std_init": log_std_init,
            "lr_start": lr_start,
            "lr_end": lr_end,
            "ent_coef": ent_coef,
            "onnx_parity_err": parity_err,
            "updates": log_entries,
            "evals": eval_log,
            "best_eval_update": best.update if best is not None else None,
        }
        log_path.write_text(json.dumps(summary, indent=2))
        print(
            f"Export complete: {total_steps} steps in {total_elapsed:.2f}s "
            f"({summary['throughput_sps']:.1f} steps/s), ONNX max parity err={parity_err:.3e}"
        )

        return {
            "policy.onnx": onnx_path.read_bytes(),
            "policy_weights.json": json_path.read_bytes(),
            "ckpt.pt": ckpt_path.read_bytes(),
            "train_log.json": log_path.read_bytes(),
        }


def _check_modal_deadline(deadline_s: float) -> None:
    if not 0.0 < deadline_s <= MODAL_DEADLINE_CAP_S:
        raise ValueError(
            f"deadline_s must be in (0, {MODAL_DEADLINE_CAP_S}] on Modal, got {deadline_s}"
        )


if app is not None:

    @app.function(
        cpu=16,
        memory=8192,
        gpu=None,
        timeout=MODAL_TIMEOUT_S,
        retries=0,
        volumes={str(REMOTE_ARTIFACTS_DIR): artifacts_vol},
    )
    def train_remote(
        max_steps: int = MAX_STEPS,
        deadline_s: float = DEADLINE_S,
        seed: int = 0,
        resume: bool = False,
    ) -> dict[str, bytes]:
        """Run CPU PPO training inside a 16-core Modal container."""
        _check_modal_deadline(deadline_s)
        artifacts = train_ppo(
            max_steps=max_steps,
            deadline_s=deadline_s,
            seed=seed,
            num_envs=32,
            rollout_steps=128,
            num_workers=16,
            use_mp=True,
            resume_ckpt=REMOTE_ARTIFACTS_DIR / "ckpt.pt" if resume else None,
        )
        _write_artifacts(artifacts, REMOTE_ARTIFACTS_DIR)
        if artifacts_vol is not None:
            artifacts_vol.commit()
        return artifacts

    @app.local_entrypoint()
    def main(
        steps: int = MAX_STEPS,
        deadline_s: float = DEADLINE_S,
        seed: int = 0,
        resume: bool = False,
    ) -> None:
        """Launch Modal CPU PPO training and write artifacts into rl/artifacts/."""
        _check_modal_deadline(deadline_s)
        artifacts = train_remote.remote(
            max_steps=steps, deadline_s=deadline_s, seed=seed, resume=resume
        )
        _write_artifacts(artifacts, ARTIFACTS_DIR)


def _write_artifacts(artifacts: dict[str, bytes], out_dir: Path) -> None:
    """Persist exported policy and log bytes to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in artifacts.items():
        (out_dir / name).write_bytes(payload)
    print(f"Wrote {sorted(artifacts)} to {out_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train residual PPO locally (--smoke) or via Modal."
    )
    parser.add_argument("--smoke", action="store_true", help="Run local CPU PPO smoke test.")
    parser.add_argument("--steps", type=int, default=None, help="Total environment steps.")
    parser.add_argument("--num-envs", type=int, default=None, help="Number of parallel envs.")
    parser.add_argument("--deadline-s", type=float, default=DEADLINE_S, help="Wall-clock cap (s).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--resume", action="store_true", help="Resume from artifacts/ckpt.pt.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ARTIFACTS_DIR / "smoke",
        help="Output directory for artifacts.",
    )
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
    result = train_ppo(
        max_steps=steps,
        deadline_s=args.deadline_s,
        seed=args.seed,
        num_envs=n_envs,
        rollout_steps=128,
        eval_every_updates=0,  # keep --smoke fast: no real-gate suite
        resume_ckpt=ARTIFACTS_DIR / "ckpt.pt" if args.resume else None,
    )
    _write_artifacts(result, args.out_dir)
