"""Tests for sim.head_act: temporal ensembling, ridge chunk policy, gaze gates, and export."""

import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim.hal import HEAD_JOINTS
from sim.head_act import (
    CHUNK_SIZE,
    CONTROL_HZ,
    ENSEMBLE_M,
    ChunkPolicy,
    DemoEpisode,
    EvalMetrics,
    GazeAgent,
    collect_demos,
    evaluate_gaze,
    export_dataset,
    teacher_head_targets,
    temporal_ensemble,
)
from sim.head_ai import Bearing, build_head_model
from sim.rollout import MAX_PEAK_PCT, MAX_RMS_PCT


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_head_model()


@pytest.fixture(scope="module")
def teacher(model: mujoco.MjModel) -> EvalMetrics:
    return evaluate_gaze(model, None)


def _assert_stall_gates(res: EvalMetrics) -> None:
    assert res.peak_pct < MAX_PEAK_PCT
    assert res.rms_pct < MAX_RMS_PCT
    assert not res.fell and not res.self_col and not res.warned
    assert res.passed


# --- temporal_ensemble ---


@pytest.mark.parametrize("m", [ENSEMBLE_M, 0.0, 1.3])
def test_temporal_ensemble_exact_weights(m: float) -> None:
    rng = np.random.default_rng(7)
    chunks = [rng.normal(size=(CHUNK_SIZE, 4)) for _ in range(CHUNK_SIZE)]
    # Newest-first list: oldest (i = n - 1) gets exp(0) = 1, newest gets exp(-m * (n - 1)).
    w = np.array([math.exp(-m * (CHUNK_SIZE - 1 - i)) for i in range(CHUNK_SIZE)])
    w /= w.sum()
    expected = sum(w[i] * chunks[i][i] for i in range(CHUNK_SIZE))
    assert np.allclose(temporal_ensemble(chunks, m), expected, rtol=0.0, atol=1e-12)


def test_temporal_ensemble_newest_first_and_short_chunks() -> None:
    assert ENSEMBLE_M == 0.1
    newest, older = np.full((3, 4), 1.0), np.full((3, 4), 5.0)
    w_new, w_old = math.exp(-ENSEMBLE_M), 1.0
    expected = (w_new * 1.0 + w_old * 5.0) / (w_new + w_old)
    assert np.allclose(temporal_ensemble([newest, older]), expected)
    # Entries with i >= len(chunk) are skipped, so only chunks[0][0] remains.
    assert np.allclose(temporal_ensemble([newest, np.full((1, 4), 9.0)]), 1.0)
    assert np.allclose(temporal_ensemble([newest]), newest[0])


def test_temporal_ensemble_oldest_dominates_at_large_m() -> None:
    chunks = [np.full((3, 4), float(k)) for k in range(3)]  # chunks[-1] is the oldest
    assert np.allclose(temporal_ensemble(chunks, m=50.0), 2.0)


def test_temporal_ensemble_rejects_invalid() -> None:
    with pytest.raises(ValueError):
        temporal_ensemble([])
    with pytest.raises(ValueError):
        temporal_ensemble([np.zeros((2, 4))], m=-0.1)
    with pytest.raises(ValueError):
        temporal_ensemble([np.zeros((2, 4))], m=math.nan)


# --- demos + fit ---


def test_collect_and_fit_fast_and_bitwise_deterministic(model: mujoco.MjModel) -> None:
    weights: list[np.ndarray] = []
    for _ in range(2):
        start = time.perf_counter()
        policy = ChunkPolicy.fit(collect_demos(model, seed=0))
        assert time.perf_counter() - start < 5.0
        weights.append(policy.W)
    assert weights[0].shape == (9, CHUNK_SIZE * 4)
    assert np.all(np.isfinite(weights[0]))
    assert np.array_equal(weights[0], weights[1])
    assert weights[0].tobytes() == weights[1].tobytes()


@pytest.mark.parametrize("bad", [True, 2.5, "3", None, 0, -1])
def test_fit_rejects_bad_chunk_size(bad: object) -> None:
    ep = DemoEpisode(np.zeros((12, 8)), np.zeros((12, 4)), np.zeros((12, 3)))
    with pytest.raises(ValueError, match="chunk_size"):
        ChunkPolicy.fit([ep], chunk_size=bad)  # type: ignore[arg-type]


def test_predict_chunk_shape_and_validation(model: mujoco.MjModel) -> None:
    policy = ChunkPolicy.fit(collect_demos(model, n_episodes=1, duration_s=0.5))
    assert policy.predict_chunk(np.zeros(8)).shape == (CHUNK_SIZE, 4)
    with pytest.raises(ValueError):
        policy.predict_chunk(np.zeros(7))
    with pytest.raises(ValueError):
        policy.predict_chunk(np.full(8, math.nan))


# --- gaze evaluation gates ---


def test_teacher_tracks_target_and_passes_gates(teacher: EvalMetrics) -> None:
    assert teacher.mean_err_deg < 5.0
    _assert_stall_gates(teacher)


def test_ensembled_act_matches_teacher_and_passes_gates(
    model: mujoco.MjModel, teacher: EvalMetrics
) -> None:
    policy = ChunkPolicy.fit(collect_demos(model))
    assert CHUNK_SIZE == 10 and policy.chunk_size == 10
    act = evaluate_gaze(model, policy, ensemble=True)
    assert act.mean_err_deg <= teacher.mean_err_deg + 2.0
    _assert_stall_gates(act)


# --- GazeAgent ---

_WIDE = dict.fromkeys(HEAD_JOINTS, (-10.0, 10.0))
_K = 3


def _bearings(n: int) -> list[Bearing]:
    return [Bearing(az=0.1 * i, el=-0.05 * i, audio_az=0.2) for i in range(1, n + 1)]


def _policy(k: int = _K) -> ChunkPolicy:
    return ChunkPolicy(np.random.default_rng(3).normal(size=(9, k * 4)), k)


def test_gaze_agent_teacher_mode_and_last_obs() -> None:
    agent = GazeAgent(_WIDE)
    head = np.array([0.01, 0.02, 0.03, 0.04])
    b1, b2 = _bearings(2)
    assert np.array_equal(agent(b1, head), teacher_head_targets(b1, head, _WIDE))
    assert agent.last_obs is not None and agent.last_obs.shape == (8,)
    assert np.array_equal(agent.last_obs, [b1.az, b1.el, b1.audio_az, *head, b1.az])
    agent(b2, head)
    assert np.array_equal(agent.last_obs, [b2.az, b2.el, b2.audio_az, *head, b1.az])


def test_gaze_agent_ensembled_matches_temporal_ensemble() -> None:
    policy = _policy()
    agent = GazeAgent(_WIDE, policy, ensemble=True)
    head = np.zeros(4)
    preds: list[np.ndarray] = []
    for b in _bearings(_K + 3):  # more than K calls exercises the history maxlen
        out = agent(b, head)
        preds.append(policy.predict_chunk(agent.last_obs))
        assert np.allclose(out, temporal_ensemble(preds[::-1][:_K]), rtol=0.0, atol=1e-12)
    assert len(agent.history) == _K


def test_gaze_agent_non_ensembled_plays_chunks_open_loop() -> None:
    policy = _policy()
    agent = GazeAgent(_WIDE, policy, ensemble=False)
    head = np.zeros(4)
    outs, preds = [], []
    for b in _bearings(_K + 1):
        outs.append(agent(b, head))
        preds.append(policy.predict_chunk(agent.last_obs))
    expected = [preds[0][0], preds[0][1], preds[0][2], preds[_K][0]]
    assert np.allclose(outs, expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("policy", [None, _policy()], ids=["teacher", "policy"])
def test_gaze_agent_clamps_to_limits(policy: ChunkPolicy | None) -> None:
    narrow = dict.fromkeys(HEAD_JOINTS, (-0.01, 0.01))
    agent = GazeAgent(narrow, policy)
    outs = np.array([agent(b, np.zeros(4)) for b in _bearings(5)])
    assert np.all(np.abs(outs) <= 0.01)
    assert np.any(np.isclose(np.abs(outs), 0.01))


# --- dataset export ---


def test_export_dataset_rejects_empty_episode(tmp_path: Path) -> None:
    empty = DemoEpisode(np.zeros((0, 8)), np.zeros((0, 4)), np.zeros((0, 3)))
    with pytest.raises(ValueError, match="empty"):
        export_dataset([empty], tmp_path / "ds")


def test_export_dataset_lerobot_fields(model: mujoco.MjModel, tmp_path: Path) -> None:
    demos = collect_demos(model, n_episodes=2, duration_s=0.4)
    root = tmp_path / "ds"
    paths = export_dataset(demos, root)
    assert paths == {"meta": root / "meta.json", "episodes": root / "episodes.npz"}

    n = sum(len(ep.obs) for ep in demos)
    with np.load(paths["episodes"]) as z:
        assert set(z.files) == {
            "observation.state",
            "action",
            "episode_index",
            "frame_index",
            "timestamp",
            "next.done",
        }
        assert z["observation.state"].shape == (n, 8)
        assert z["action"].shape == (n, 4)
        assert np.array_equal(z["observation.state"], np.concatenate([ep.obs for ep in demos]))
        assert np.array_equal(z["action"], np.concatenate([ep.actions for ep in demos]))
        per_ep = len(demos[0].obs)
        assert np.array_equal(z["episode_index"], np.repeat([0, 1], per_ep))
        assert np.array_equal(z["frame_index"], np.tile(np.arange(per_ep), 2))
        assert np.allclose(z["timestamp"], z["frame_index"] / CONTROL_HZ)
        assert z["next.done"].dtype == bool
        assert np.array_equal(z["next.done"], z["frame_index"] == per_ep - 1)
        assert int(z["next.done"].sum()) == len(demos)

    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    assert meta["fps"] == CONTROL_HZ
    assert meta["total_episodes"] == 2 and meta["total_frames"] == n
    assert meta["features"]["observation.state"]["shape"] == [8]
    assert meta["features"]["action"]["names"] == list(HEAD_JOINTS)
    assert meta["features"]["next.done"] == {"shape": [1], "dtype": "bool"}
    assert "pre-hardware" in meta["format_note"]
    assert "conversion" in meta["format_note"]
    assert "no CVAE or transformer" in meta["policy_note"]


def test_export_dataset_rejects_empty(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        export_dataset([], tmp_path)
