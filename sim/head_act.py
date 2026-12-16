"""Pure-NumPy ACT-style action-chunking gaze policy, teacher, evaluator, and export.

Implements ACT action chunking and temporal ensembling via closed-form ridge regression
(no CVAE or transformer).
"""

from __future__ import annotations

import itertools
import json
import math
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

from sim.duck import standing_targets
from sim.hal import HEAD_JOINTS, RAMP_S, Obs, SimHAL, require_real, require_vec
from sim.head_ai import ANTENNA_ORDER, Bearing, clamp, set_target, target_bearing
from sim.rollout import run_standing_rollout

CONTROL_HZ = 50
CHUNK_SIZE = 10
ENSEMBLE_M = 0.1
HEAD_OBS_DIM = 8
HEAD_ACTION_DIM = len(HEAD_JOINTS)

_TEACHER_GAIN = 0.85
_NECK_PITCH_SHARE = 0.3
_HEAD_PITCH_SHARE = 0.7


def decim_steps(hal: SimHAL) -> int:
    """Physics steps per 50 Hz control period."""
    return max(1, round(1.0 / (CONTROL_HZ * hal.dt)))


def head_cmd_dict(head_cmd: np.ndarray) -> dict[str, float]:
    """Map a 4-dim head command to HAL targets with both antennas held at zero."""
    head = dict(zip(HEAD_JOINTS, np.asarray(head_cmd).tolist(), strict=True))
    return {**head, **dict.fromkeys(ANTENNA_ORDER, 0.0)}


def _clamp_head(cmd: np.ndarray, limits: Mapping[str, tuple[float, float]]) -> np.ndarray:
    return np.array([clamp(float(cmd[i]), limits[j]) for i, j in enumerate(HEAD_JOINTS)])


def teacher_head_targets(
    bearing: Bearing,
    current_head: np.ndarray,
    limits: Mapping[str, tuple[float, float]],
) -> np.ndarray:
    """Proportional gaze controller on (az, el) with 0.3/0.7 neck/head pitch split."""
    q = require_vec(current_head, len(HEAD_JOINTS), "current_head")
    if missing := [j for j in HEAD_JOINTS if j not in limits]:
        raise ValueError(f"limits missing head joints: {missing}")
    dpitch = _TEACHER_GAIN * float(bearing.el)
    raw = np.array(
        [
            q[0] + _NECK_PITCH_SHARE * dpitch,
            q[1] + _HEAD_PITCH_SHARE * dpitch,
            q[2] + _TEACHER_GAIN * float(bearing.az),
            0.0,
        ]
    )
    return _clamp_head(raw, limits)


class DemoEpisode(NamedTuple):
    """50 Hz teacher demonstration trajectory with 8-dim obs and 4-dim head actions."""

    obs: np.ndarray
    actions: np.ndarray
    targets_xyz: np.ndarray


def _lissajous_target(rng: np.random.Generator):
    """Draw a seeded 3D Lissajous gaze-target trajectory xyz(t) in front of the duck."""
    spans = ((0.04, 0.10), (0.16, 0.28), (0.06, 0.14), (0.5, 1.3), (0.6, 1.5), (0.7, 1.6))
    ax, ay, az, wx, wy, wz, px, py, pz = (
        float(rng.uniform(lo, hi)) for lo, hi in (*spans, *[(0.0, 2.0 * math.pi)] * 3)
    )
    return lambda t: (
        0.65 + ax * math.sin(wx * t + px),
        ay * math.sin(wy * t + py),
        0.34 + az * math.sin(wz * t + pz),
    )


def collect_demos(
    model: mujoco.MjModel,
    *,
    n_episodes: int = 6,
    duration_s: float = 2.0,
    seed: int = 0,
) -> list[DemoEpisode]:
    """Collect seeded 50 Hz teacher gaze demonstrations over Lissajous target trajectories."""
    if n_episodes < 1:
        raise ValueError(f"n_episodes must be >= 1, got {n_episodes}")
    duration_s = require_real(duration_s, "duration_s", gt=0.0)

    rng = np.random.default_rng(seed)
    n_steps = max(1, round(duration_s * CONTROL_HZ))
    episodes: list[DemoEpisode] = []

    for _ in range(n_episodes):
        hal = SimHAL(model)
        head_idx = [hal.index[j] for j in HEAD_JOINTS]
        decim = decim_steps(hal)
        target_fn = _lissajous_target(rng)
        agent = GazeAgent({j: hal.joint_limits(j) for j in HEAD_JOINTS})
        ticks: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []

        for _ in range(n_steps):
            sim_obs = hal.read_obs()
            xyz = target_fn(sim_obs.t)
            set_target(hal, xyz)
            head_cmd = agent(target_bearing(hal, rng), sim_obs.qpos[head_idx])
            ticks.append((agent.last_obs, head_cmd, xyz))
            cmd_dict = head_cmd_dict(head_cmd)
            for _ in range(decim):
                hal.step(standing_targets(hal.read_obs().t, cmd_dict))

        episodes.append(DemoEpisode(*(np.array(column) for column in zip(*ticks, strict=True))))

    return episodes


def temporal_ensemble(chunks: Sequence[np.ndarray], m: float = ENSEMBLE_M) -> np.ndarray:
    """Combine overlapping predicted chunks with ACT's oldest-first exponential weights.

    ``chunks[0]`` is the newest prediction (its element 0 is the current step), ``chunks[1]``
    one step older (its element 1 is the current step), and ``chunks[-1]`` the oldest. ACT
    weights ``w_i = exp(-m * i)`` with ``i = 0`` the oldest prediction, so the oldest chunk
    (largest index in this newest-first list) gets the highest weight. Weights are normalized.
    """
    if not chunks:
        raise ValueError("chunks must not be empty")
    m = require_real(m, "m", lo=0.0)
    selected = np.asarray(
        [np.asarray(chunk, dtype=float)[i] for i, chunk in enumerate(chunks) if i < len(chunk)],
        dtype=float,
    )
    if selected.size == 0:
        raise ValueError("No valid chunk elements available for temporal ensembling")
    weights = np.exp(-m * np.arange(len(selected) - 1, -1, -1, dtype=float))
    weights /= weights.sum()
    return (weights[:, None] * selected).sum(axis=0)


class ChunkPolicy:
    """Deterministic closed-form ridge regression mapping 8-dim obs to (chunk_size, 4)."""

    def __init__(self, weights: np.ndarray, chunk_size: int) -> None:
        self.W = weights
        self.chunk_size = int(chunk_size)

    @classmethod
    def fit(
        cls,
        demos: Sequence[DemoEpisode],
        *,
        chunk_size: int = CHUNK_SIZE,
        ridge: float = 1e-2,
    ) -> ChunkPolicy:
        """Fit closed-form ridge regression from 8-dim observations to action chunks."""
        if not demos:
            raise ValueError("demos must not be empty")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError(f"chunk_size must be an int >= 1, got {chunk_size!r}")
        if not math.isfinite(ridge) or ridge < 0.0:
            raise ValueError(f"ridge must be finite and >= 0, got {ridge}")

        x_rows: list[np.ndarray] = []
        y_rows: list[np.ndarray] = []
        for ep in demos:
            t_len = len(ep.obs)
            if t_len < chunk_size:
                raise ValueError(f"Episode length {t_len} < chunk_size {chunk_size}")
            for t in range(t_len - chunk_size + 1):
                x_rows.append(np.append(ep.obs[t], 1.0))
                y_rows.append(ep.actions[t : t + chunk_size].reshape(-1))

        x_mat = np.asarray(x_rows, dtype=np.float64)
        y_mat = np.asarray(y_rows, dtype=np.float64)
        reg = np.diag([float(ridge)] * OBS_DIM + [1e-8])
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        ridge = require_real(ridge, "ridge", lo=0.0)
        if short := [len(ep.obs) for ep in demos if len(ep.obs) < chunk_size]:
            raise ValueError(f"Episode length {short[0]} < chunk_size {chunk_size}")

        windows = [(ep, t) for ep in demos for t in range(len(ep.obs) - chunk_size + 1)]
        x_mat = np.array([np.append(ep.obs[t], 1.0) for ep, t in windows], dtype=np.float64)
        y_mat = np.array(
            [ep.actions[t : t + chunk_size].reshape(-1) for ep, t in windows], dtype=np.float64
        )
        reg = np.diag([ridge] * HEAD_OBS_DIM + [1e-8])
        weights = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ y_mat)
        return cls(weights=weights, chunk_size=chunk_size)

    def predict_chunk(self, obs8: np.ndarray) -> np.ndarray:
        """Predict an action chunk of shape (chunk_size, 4) from an 8-dim observation."""
        feat = np.append(require_vec(obs8, HEAD_OBS_DIM, "obs8"), 1.0)
        return (feat @ self.W).reshape(self.chunk_size, HEAD_ACTION_DIM)


class GazeAgent:
    """Per-control-tick gaze command source: scripted teacher, or ChunkPolicy + ensembling."""

    def __init__(
        self,
        limits: Mapping[str, tuple[float, float]],
        policy: ChunkPolicy | None = None,
        *,
        ensemble: bool = True,
        m: float = ENSEMBLE_M,
    ) -> None:
        self.limits = limits
        self.policy = policy
        self.ensemble = ensemble
        self.m = m
        self.history: deque[np.ndarray] = deque(maxlen=policy.chunk_size if policy else None)
        self.active_chunk: np.ndarray | None = None
        self.active_step = 0
        self.prev_az: float | None = None
        self.last_obs: np.ndarray | None = None

    def __call__(self, bearing: Bearing, head_q: np.ndarray) -> np.ndarray:
        """Return the clamped 4-dim head target for this tick and record `last_obs`."""
        if self.prev_az is None:
            self.prev_az = bearing.az
        head = np.asarray(head_q, dtype=float)
        self.last_obs = np.array(
            [bearing.az, bearing.el, bearing.audio_az, *head, self.prev_az], dtype=float
        )
        self.prev_az = bearing.az
        if self.policy is None:
            return teacher_head_targets(bearing, head_q, self.limits)
        pred = self.policy.predict_chunk(self.last_obs)
        if self.ensemble:
            self.history.appendleft(pred)
            cmd = temporal_ensemble(self.history, self.m)
        else:
            if self.active_chunk is None or self.active_step >= len(self.active_chunk):
                self.active_chunk, self.active_step = pred, 0
            cmd = self.active_chunk[self.active_step]
            self.active_step += 1
        return _clamp_head(cmd, self.limits)


class EvalMetrics(NamedTuple):
    """Gaze tracking error and ADR-0001 standing safety metrics."""

    mean_err_deg: float
    peak_pct: float
    rms_pct: float
    fell: bool
    self_col: bool
    warned: bool
    passed: bool


def evaluate_gaze(
    model: mujoco.MjModel,
    policy: ChunkPolicy | None,
    *,
    duration_s: float = 4.0,
    seed: int = 42,
    ensemble: bool = True,
    max_err_deg: float | None = None,
) -> EvalMetrics:
    """Evaluate teacher (policy=None) or ChunkPolicy gaze tracking and standing gates.

    `passed` is the standing-gate result, additionally requiring mean error <= `max_err_deg`
    when given.
    """
    duration_s = require_real(duration_s, "duration_s", gt=0.0)
    hal = SimHAL(model)
    head_idx = [hal.index[j] for j in HEAD_JOINTS]
    decim = decim_steps(hal)
    rng = np.random.default_rng(seed)
    target_fn = _lissajous_target(rng)
    agent = GazeAgent({j: hal.joint_limits(j) for j in HEAD_JOINTS}, policy, ensemble=ensemble)

    measure_t = RAMP_S if duration_s > RAMP_S else 0.0
    errs_deg: list[float] = []
    head_cmd = head_cmd_dict(np.zeros(HEAD_ACTION_DIM))
    ticks = itertools.count()

    def _controller(targets: dict[str, float], obs: Obs, _dt: float) -> dict[str, float]:
        if next(ticks) % decim == 0:
            set_target(hal, target_fn(obs.t))
            bearing = target_bearing(hal, rng)
            if obs.t >= measure_t:
                errs_deg.append(math.degrees(math.hypot(bearing.az, bearing.el)))
            head_cmd.update(head_cmd_dict(agent(bearing, obs.qpos[head_idx])))
        return {**targets, **head_cmd}

    res = run_standing_rollout(hal, _controller, duration_s=duration_s, pushes=())
    mean_err_deg = float(np.mean(errs_deg)) if errs_deg else float("inf")
    passed = res.passed if max_err_deg is None else (res.passed and mean_err_deg <= max_err_deg)
    return EvalMetrics(
        mean_err_deg, res.peak_pct, res.rms_pct, res.fell, res.self_col, res.warned, passed
    )


def export_dataset(demos: Sequence[DemoEpisode], out_dir: str | Path) -> dict[str, Path]:
    """Export demos to meta.json + episodes.npz using LeRobot field names.

    Note: this is a simulation pre-hardware dataset; native LeRobot v2/v3 requires
    converting episodes.npz into parquet + mp4 shards.
    """
    if not demos:
        raise ValueError("demos must not be empty")
    if any(len(ep.obs) == 0 or len(ep.obs) != len(ep.actions) for ep in demos):
        raise ValueError("episodes must be non-empty with matching obs/actions")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    ep_idx_list: list[np.ndarray] = []
    frame_idx_list: list[np.ndarray] = []
    ts_list: list[np.ndarray] = []
    done_list: list[np.ndarray] = []

    for ep_idx, ep in enumerate(demos):
        n = len(ep.obs)
        if n == 0:
            raise ValueError(f"episode {ep_idx} is empty")
        obs_list.append(np.asarray(ep.obs, dtype=np.float64))
        act_list.append(np.asarray(ep.actions, dtype=np.float64))
        ep_idx_list.append(np.full(n, ep_idx, dtype=np.int64))
        frames = np.arange(n, dtype=np.int64)
        frame_idx_list.append(frames)
        ts_list.append(frames.astype(np.float64) / float(CONTROL_HZ))
        done = np.zeros(n, dtype=bool)
        done[-1] = True
        done_list.append(done)

    frames = [np.arange(len(ep.obs), dtype=np.int64) for ep in demos]
    columns = {
        "observation.state": [np.asarray(ep.obs, dtype=np.float64) for ep in demos],
        "action": [np.asarray(ep.actions, dtype=np.float64) for ep in demos],
        "episode_index": [np.full(len(f), i, dtype=np.int64) for i, f in enumerate(frames)],
        "frame_index": frames,
        "timestamp": [f.astype(np.float64) / float(CONTROL_HZ) for f in frames],
        "next.done": [f == len(f) - 1 for f in frames],
    }
    episodes_path = root / "episodes.npz"
    np.savez(episodes_path, **{name: np.concatenate(parts) for name, parts in columns.items()})

    meta = {
        "fps": CONTROL_HZ,
        "total_episodes": len(demos),
        "total_frames": sum(len(f) for f in frames),
        "features": {
            "observation.state": {"shape": [HEAD_OBS_DIM], "dtype": "float64"},
            "action": {"shape": [HEAD_ACTION_DIM], "dtype": "float64", "names": list(HEAD_JOINTS)},
            "next.done": {"shape": [1], "dtype": "bool"},
        },
        "policy_note": (
            "ACT-style action chunking + temporal ensembling only (no CVAE or transformer)."
        ),
        "format_note": (
            "Simulation pre-hardware dataset using LeRobot field names; "
            "requires parquet/mp4 conversion for native LeRobot v2/v3."
        ),
    }
    meta_path = root / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"meta": meta_path, "episodes": episodes_path}
