"""Tests for rl.policy runtimes, the rl.eval_sim2sim deployment-path gate, and scripts.rl_lab."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rl.eval_sim2sim import MIN_WALK_DIST_M, ScenarioResult, run_suite
from rl.policy import NumpyPolicy, load_policy
from rl.spec import ACTION_DIM, OBS_DIM
from scripts.rl_lab import run_lab
from sim.rollout import MAX_PEAK_PCT, MAX_RMS_PCT

REPO_ROOT = Path(__file__).resolve().parents[1]

Layer = tuple[np.ndarray, np.ndarray, str]


def _zero_spec() -> tuple[list[Layer], np.ndarray, np.ndarray, float]:
    """Single all-zero 41->10 linear layer: the policy always emits a zero residual."""
    layer = (np.zeros((ACTION_DIM, OBS_DIM)), np.zeros(ACTION_DIM), "linear")
    return [layer], np.zeros(OBS_DIM), np.ones(OBS_DIM), 10.0


def _random_spec() -> tuple[list[Layer], np.ndarray, np.ndarray, float]:
    """Seeded 41->128->128->10 tanh MLP with a wide linear head so act() clipping is exercised."""
    rng = np.random.default_rng(7)
    layers: list[Layer] = []
    for fan_in, fan_out, act, gain in (
        (OBS_DIM, 128, "tanh", 1.0),
        (128, 128, "tanh", 1.0),
        (128, ACTION_DIM, "linear", 2.0),
    ):
        w = rng.normal(0.0, gain / np.sqrt(fan_in), size=(fan_out, fan_in))
        layers.append((w, rng.normal(0.0, 0.1, size=fan_out), act))
    return layers, rng.normal(0.0, 0.5, OBS_DIM), rng.uniform(0.5, 2.0, OBS_DIM), 4.0


def _f32(spec: tuple[list[Layer], np.ndarray, np.ndarray, float]):
    layers, mean, std, clip = spec
    layers = [(w.astype(np.float32), b.astype(np.float32), a) for w, b, a in layers]
    return layers, mean.astype(np.float32), std.astype(np.float32), clip


def _write_json(path: Path, spec) -> Path:
    layers, mean, std, clip = _f32(spec)
    payload = {
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "obs_clip": clip,
        "obs_mean": mean.tolist(),
        "obs_std": std.tolist(),
        "layers": [
            {"weight": w.tolist(), "bias": b.tolist(), "activation": a} for w, b, a in layers
        ],
    }
    path.write_text(json.dumps(payload))
    return path


def _write_onnx(path: Path, spec) -> Path:
    """Build an opset-17 graph: Sub -> Div -> Clip -> (Gemm [-> Tanh]) per layer."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    layers, mean, std, clip = _f32(spec)
    inits = [
        numpy_helper.from_array(mean, "mean"),
        numpy_helper.from_array(std, "std"),
        numpy_helper.from_array(np.array(-clip, np.float32), "lo"),
        numpy_helper.from_array(np.array(clip, np.float32), "hi"),
    ]
    nodes = [
        helper.make_node("Sub", ["obs", "mean"], ["c"]),
        helper.make_node("Div", ["c", "std"], ["s"]),
        helper.make_node("Clip", ["s", "lo", "hi"], ["h0"]),
    ]
    prev = "h0"
    for i, (w, b, act) in enumerate(layers):
        last = i == len(layers) - 1
        inits += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(b, f"b{i}")]
        z = "action" if last and act == "linear" else f"z{i}"
        nodes.append(helper.make_node("Gemm", [prev, f"w{i}", f"b{i}"], [z], transB=1))
        prev = z
        if act == "tanh":
            prev = "action" if last else f"h{i + 1}"
            nodes.append(helper.make_node("Tanh", [z], [prev]))
    graph = helper.make_graph(
        nodes,
        "test_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, OBS_DIM])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, ACTION_DIM])],
        initializer=inits,
    )
    model = helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _observations(n: int = 64, seed: int = 0) -> np.ndarray:
    """Half unit-scale, half wide-scale (so normalization clipping engages) float32 obs."""
    rng = np.random.default_rng(seed)
    half = n // 2
    return np.concatenate(
        [rng.normal(0.0, 1.0, (half, OBS_DIM)), rng.normal(0.0, 25.0, (n - half, OBS_DIM))]
    ).astype(np.float32)


@pytest.fixture(scope="module")
def json_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("json_policies")
    _write_json(d / "zero.json", _zero_spec())
    _write_json(d / "random.json", _random_spec())
    return d


@pytest.fixture(scope="module")
def onnx_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("onnx_policies")
    _write_onnx(d / "zero.onnx", _zero_spec())
    _write_onnx(d / "random.onnx", _random_spec())
    return d


def _assert_action(a: np.ndarray) -> None:
    assert a.shape == (ACTION_DIM,)
    assert a.dtype == np.float32
    assert np.all(np.abs(a) <= 1.0)


# --- NumpyPolicy (always runs, no onnx dependency) ---


def test_numpy_zero_policy_emits_zero_residual(json_dir: Path) -> None:
    policy = load_policy(json_dir / "zero.json")
    assert isinstance(policy, NumpyPolicy)
    for obs in _observations(8):
        a = policy.act(obs)
        _assert_action(a)
        assert np.all(a == 0.0)


def test_numpy_random_policy_is_bounded_and_clips(json_dir: Path) -> None:
    policy = load_policy(json_dir / "random.json")
    acts = np.stack([policy.act(o) for o in _observations()])
    for a in acts:
        _assert_action(a)
    saturated = np.isclose(np.abs(acts), 1.0)
    assert saturated.any() and not saturated.all(), "fixture must exercise the [-1, 1] clip"


def test_load_policy_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_policy(tmp_path / "missing.json")


def test_load_policy_unsupported_suffix(tmp_path: Path) -> None:
    path = tmp_path / "policy.pt"
    path.write_bytes(b"not a policy")
    with pytest.raises(ValueError, match="unsupported policy file"):
        load_policy(path)


@pytest.mark.parametrize("shape", [(OBS_DIM - 1,), (OBS_DIM + 1,), (1, OBS_DIM)])
def test_numpy_rejects_wrong_shape(json_dir: Path, shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="shape"):
        load_policy(json_dir / "random.json").act(np.zeros(shape, np.float32))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_numpy_rejects_non_finite(json_dir: Path, bad: float) -> None:
    obs = np.zeros(OBS_DIM, np.float32)
    obs[5] = bad
    with pytest.raises(ValueError, match="finite"):
        load_policy(json_dir / "random.json").act(obs)


# --- OnnxPolicy (skipped without the `rl` dependency group) ---


@pytest.mark.parametrize("name", ["zero", "random"])
def test_onnx_numpy_parity(onnx_dir: Path, json_dir: Path, name: str) -> None:
    from rl.policy import OnnxPolicy

    onnx_policy = load_policy(onnx_dir / f"{name}.onnx")
    numpy_policy = load_policy(json_dir / f"{name}.json")
    assert isinstance(onnx_policy, OnnxPolicy)
    diffs = []
    for obs in _observations():
        a_onnx, a_np = onnx_policy.act(obs), numpy_policy.act(obs)
        _assert_action(a_onnx)
        diffs.append(np.max(np.abs(a_onnx - a_np)))
    assert max(diffs) < 1e-5


@pytest.mark.parametrize("shape", [(OBS_DIM - 1,), (OBS_DIM + 1,), (1, OBS_DIM)])
def test_onnx_rejects_wrong_shape(onnx_dir: Path, shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="shape"):
        load_policy(onnx_dir / "random.onnx").act(np.zeros(shape, np.float32))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_onnx_rejects_non_finite(onnx_dir: Path, bad: float) -> None:
    obs = np.zeros(OBS_DIM, np.float32)
    obs[5] = bad
    with pytest.raises(ValueError, match="finite"):
        load_policy(onnx_dir / "random.onnx").act(obs)


# --- eval_sim2sim negative control: zero residual == open-loop reference replay ---


@pytest.fixture(scope="module")
def zero_suite(json_dir: Path) -> dict[str, ScenarioResult]:
    return {r.name: r for r in run_suite(load_policy(json_dir / "zero.json"))}


def test_zero_residual_stand_passes(zero_suite: dict[str, ScenarioResult]) -> None:
    r = zero_suite["stand +0g"]
    assert r.gating and r.passed
    assert r.upright_s >= 5.0
    assert r.peak_pct < MAX_PEAK_PCT and r.rms_pct < MAX_RMS_PCT
    assert not (r.fell or r.self_col or r.warned)


def test_zero_residual_walk_fails_distance_gate(zero_suite: dict[str, ScenarioResult]) -> None:
    r = zero_suite["walk vx=0.1 +0g"]
    assert r.gating and not r.passed
    assert r.dist_x_m < 0.0, "open-loop replay should drift backward"
    assert r.dist_x_m < MIN_WALK_DIST_M


def test_walk_100g_is_report_only(zero_suite: dict[str, ScenarioResult]) -> None:
    assert zero_suite["walk +100g"].gating is False


# --- scripts.rl_lab CLI ---


def test_rl_lab_missing_policy_points_to_training(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        run_lab(tmp_path / "missing.onnx", 8.0)
    assert exc.value.code not in (0, None)
    assert "make rl_train" in str(exc.value.code)


def test_rl_lab_zero_residual_prints_table_and_fails(onnx_dir: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.rl_lab", "--policy", str(onnx_dir / "zero.onnx")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, proc.stderr
    out = proc.stdout
    assert "Scenario" in out and "Upright(s)" in out and "DistX(m)" in out
    for name in ("stand +0g", "walk vx=0.1 +0g", "walk +0g + pushes", "walk +100g"):
        assert name in out
    assert "PASS" in out and "FAIL" in out and "not gated" in out
    assert "deployment path" in out and "not a cross-engine" in out
