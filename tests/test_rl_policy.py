"""Tests for rl.policy runtimes, the rl.eval_sim2sim deployment-path gate, and scripts.rl_lab."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rl.eval_sim2sim import (
    CAD_HEAD_KG,
    MIN_WALK_DIST_M,
    ScenarioResult,
    eval_scenario,
    run_stress_suite,
    run_suite,
)
from rl.policy import NumpyPolicy, load_manifest, load_policy
from rl.spec import (
    ACTION_DIM,
    ACTION_SCALE,
    COMMANDS,
    CTRL_HZ,
    GAIT_PERIOD_S,
    LEG_JOINTS,
    OBS_DIM,
    GaitTable,
)
from scripts.rl_lab import run_lab
from sim.cad_payload import load_mass_props
from sim.hal import CROUCH_POSE, JOINTS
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


def _write_json(path: Path, spec, **extra) -> Path:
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
        **extra,
    }
    path.write_text(json.dumps(payload))
    return path


def _write_onnx(path: Path, spec) -> Path:
    """Build an opset-17 graph: Sub -> Div -> Clip -> (Gemm [-> Tanh]) per layer."""
    # Independent oracle: hand-built here, not via rl/export_onnx.py, so parity is two-sided.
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


def test_from_arrays_matches_json_policy(json_dir: Path) -> None:
    layers, mean, std, clip = _f32(_random_spec())
    obs = _observations()
    np.testing.assert_array_equal(
        NumpyPolicy.from_arrays(layers, mean, std, clip).forward(obs),
        NumpyPolicy(json_dir / "random.json").forward(obs),
    )


_LAYERS, _MEAN, _STD, _ = _random_spec()
(_W0, _B0, _A0), *_REST = _LAYERS


def _with(arr: np.ndarray, idx, value: float) -> np.ndarray:
    out = arr.copy()
    out[idx] = value
    return out


def _bad(id_: str, layers=_LAYERS, mean=_MEAN, std=_STD, clip: object = 4.0):
    return pytest.param(layers, mean, std, clip, id=id_)


@pytest.mark.parametrize(
    ("layers", "mean", "std", "clip"),
    [
        _bad("no_layers", layers=[]),
        _bad("in_dim", layers=[(_W0[:, :-1], _B0, _A0), *_REST]),
        _bad("bias", layers=[(_W0, _B0[:-1], _A0), *_REST]),
        _bad("out_dim", layers=_LAYERS[:-1]),
        _bad("w_nan", layers=[(_with(_W0, (0, 0), np.nan), _B0, _A0), *_REST]),
        _bad("b_inf", layers=[(_W0, _with(_B0, 0, np.inf), _A0), *_REST]),
        _bad("w_bool", layers=[(_W0 > 0, _B0, _A0), *_REST]),
        _bad("act_relu", layers=[(_W0, _B0, "relu"), *_REST]),
        _bad("act_none", layers=[(_W0, _B0, None), *_REST]),
        _bad("mean_shape", mean=_MEAN[:-1]),
        _bad("mean_nan", mean=_with(_MEAN, 2, np.nan)),
        _bad("std_inf", std=_with(_STD, 2, np.inf)),
        _bad("std_zero", std=_with(_STD, 2, 0.0)),
        _bad("std_neg", std=_with(_STD, 2, -1.0)),
        _bad("clip_zero", clip=0.0),
        _bad("clip_neg", clip=-1.0),
        _bad("clip_nan", clip=math.nan),
        _bad("clip_inf", clip=math.inf),
        _bad("clip_bool", clip=True),
        _bad("clip_str", clip="4.0"),
    ],
)
def test_from_arrays_rejects_invalid(layers, mean, std, clip) -> None:
    with pytest.raises(ValueError):
        NumpyPolicy.from_arrays(layers, mean, std, clip)


# --- NumpyPolicy + OnnxPolicy input validation (onnx cases skip without `--group rl`) ---


@pytest.fixture(params=["json", "onnx"])
def random_policy(request: pytest.FixtureRequest, json_dir: Path):
    if request.param == "json":
        return load_policy(json_dir / "random.json")
    return load_policy(request.getfixturevalue("onnx_dir") / "random.onnx")


@pytest.mark.parametrize("shape", [(OBS_DIM - 1,), (OBS_DIM + 1,), (1, OBS_DIM)])
def test_policy_rejects_wrong_shape(random_policy, shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="shape"):
        random_policy.act(np.zeros(shape, np.float32))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_policy_rejects_non_finite(random_policy, bad: float) -> None:
    obs = np.zeros(OBS_DIM, np.float32)
    obs[5] = bad
    with pytest.raises(ValueError, match="finite"):
        random_policy.act(obs)


# --- OnnxPolicy (skipped without the `rl` dependency group) ---


@pytest.mark.parametrize("name", ["zero", "random"])
def test_onnx_numpy_parity(onnx_dir: Path, json_dir: Path, name: str) -> None:
    from rl.export_onnx import DEFAULT_PARITY_TOL  # onnx_dir already skipped without onnx
    from rl.policy import OnnxPolicy

    spec = _random_spec() if name == "random" else _zero_spec()
    onnx_policy = load_policy(onnx_dir / f"{name}.onnx")
    numpy_policy = load_policy(json_dir / f"{name}.json")
    array_policy = NumpyPolicy.from_arrays(*_f32(spec))
    assert isinstance(onnx_policy, OnnxPolicy)
    diffs = []
    for obs in _observations():
        a_onnx, a_np = onnx_policy.act(obs), numpy_policy.act(obs)
        _assert_action(a_onnx)
        np.testing.assert_array_equal(array_policy.act(obs), a_np)
        diffs.append(np.max(np.abs(a_onnx - a_np)))
    assert max(diffs) < DEFAULT_PARITY_TOL


# --- Self-describing deployment manifest ---

_GAIT = GaitTable(0.4, np.random.default_rng(4).uniform(-0.4, 0.4, (6, len(JOINTS))))


def test_numpy_policy_manifest_from_json_and_arrays(json_dir: Path, tmp_path: Path) -> None:
    assert NumpyPolicy(json_dir / "zero.json").manifest is None  # legacy file: no "manifest"
    manifest = {"joint_order": list(JOINTS), "walk_gait": _GAIT.to_dict()}
    path = _write_json(tmp_path / "m.json", _zero_spec(), manifest=manifest)
    assert NumpyPolicy(path).manifest == manifest
    src = {"ctrl_hz": CTRL_HZ}
    policy = NumpyPolicy.from_arrays(*_zero_spec(), manifest=src)
    src["ctrl_hz"] = 0  # the policy keeps its own copy
    assert policy.manifest == {"ctrl_hz": CTRL_HZ}
    assert NumpyPolicy.from_arrays(*_zero_spec()).manifest is None


@pytest.mark.parametrize("bad", [[1, 2], "walk", 3.0])
def test_manifest_must_be_an_object(tmp_path: Path, bad) -> None:
    with pytest.raises(ValueError, match="manifest"):
        NumpyPolicy.from_arrays(*_zero_spec(), manifest=bad)
    path = _write_json(tmp_path / "bad.json", _zero_spec(), manifest=bad)
    with pytest.raises(ValueError, match="manifest"):
        NumpyPolicy(path)
    with pytest.raises(ValueError, match="manifest"):
        load_manifest(path)


def test_load_manifest_json_and_onnx_sibling_rules(json_dir: Path, tmp_path: Path) -> None:
    manifest = {"ctrl_hz": CTRL_HZ}
    assert load_manifest(json_dir / "zero.json") is None  # legacy, backward compatible
    assert load_manifest(tmp_path / "missing.json") is None
    assert load_manifest(_write_json(tmp_path / "w.json", _zero_spec(), manifest=manifest)) == (
        manifest
    )

    # policy.onnx: prefer policy.json, fall back to the canonical policy_weights.json.
    d = tmp_path / "canonical"
    d.mkdir()
    (d / "policy.onnx").write_bytes(b"")
    assert load_manifest(d / "policy.onnx") is None  # no sibling JSON
    _write_json(d / "policy_weights.json", _zero_spec())  # legacy export without "manifest"
    assert load_manifest(d / "policy.onnx") is None
    assert load_manifest(d / "policy_weights.json") is None
    _write_json(d / "policy_weights.json", _zero_spec(), manifest=manifest)
    assert load_manifest(d / "policy.onnx") == manifest
    _write_json(d / "policy.json", _zero_spec(), manifest={"ctrl_hz": 1})
    assert load_manifest(d / "policy.onnx") == {"ctrl_hz": 1}

    # Any other .onnx name maps to its same-stem .json only.
    (tmp_path / "p.onnx").write_bytes(b"")
    assert load_manifest(tmp_path / "p.onnx") is None  # w.json / policy_weights.json ignored
    _write_json(tmp_path / "p.json", _zero_spec(), manifest=manifest)
    assert load_manifest(tmp_path / "p.onnx") == manifest

    (tmp_path / "p.pt").write_bytes(b"")
    assert load_manifest(tmp_path / "p.pt") is None


@pytest.fixture
def export_mod():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import rl.export_onnx as export_mod

    return export_mod


def test_default_manifest_matches_frozen_contract(export_mod) -> None:
    m = export_mod.default_manifest()
    assert m == {
        "joint_order": list(JOINTS),
        "leg_joints": list(LEG_JOINTS),
        "crouch_pose": dict(CROUCH_POSE),
        "action_scale": ACTION_SCALE,
        "gait_period_s": GAIT_PERIOD_S,
        "ctrl_hz": CTRL_HZ,
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
    }
    assert json.loads(json.dumps(m)) == m
    with_gait = export_mod.default_manifest(walk_gait=_GAIT)
    assert with_gait == {**m, "walk_gait": _GAIT.to_dict()}
    m["crouch_pose"]["left_knee"] = 0.0  # fresh copies: the frozen constants stay untouched
    assert CROUCH_POSE["left_knee"] == 0.70


@pytest.mark.parametrize("with_gait", [False, True], ids=["default", "walk_gait"])
def test_export_policy_embeds_manifest(export_mod, tmp_path: Path, with_gait: bool) -> None:
    gait = _GAIT if with_gait else None
    onnx_p, json_p = tmp_path / "policy.onnx", tmp_path / "policy_weights.json"
    manifest = export_mod.default_manifest(walk_gait=gait) if with_gait else None
    export_mod.export_policy(*_f32(_random_spec())[:3], onnx_p, json_p, manifest=manifest)

    expected = export_mod.default_manifest(walk_gait=gait)
    assert json.loads(json_p.read_text())["manifest"] == expected
    assert NumpyPolicy(json_p).manifest == expected
    assert load_policy(onnx_p).manifest == expected
    assert load_manifest(onnx_p) == load_manifest(json_p) == expected
    if with_gait:
        back = GaitTable.from_dict(load_manifest(onnx_p)["walk_gait"])
        np.testing.assert_array_equal(back.qpos, _GAIT.qpos)
        for t in (0.0, 0.123, _GAIT.period, 3.7 * _GAIT.period):
            assert back.targets(t) == _GAIT.targets(t)
    else:
        assert "walk_gait" not in expected


def test_export_policy_bad_manifest_leaves_no_partial_files(export_mod, tmp_path: Path) -> None:
    onnx_p, json_p = tmp_path / "bad.onnx", tmp_path / "bad.json"
    with pytest.raises(TypeError):
        export_mod.export_policy(
            *_f32(_random_spec())[:3], onnx_p, json_p, manifest={"bad": object()}
        )
    assert not onnx_p.exists() and not json_p.exists()


# --- eval_sim2sim negative control: zero residual == open-loop reference replay ---


@pytest.fixture(scope="module")
def zero_suite(json_dir: Path) -> dict[str, ScenarioResult]:
    return {r.name: r for r in run_suite(load_policy(json_dir / "zero.json"))}


GATED_NAMES = ["stand +0g", "walk vx=0.1 +0g", "walk +0g + pushes", "walk +100g"]
STRESS_NAMES = [
    "stand imu+1t",
    "stand act+1t",
    "stand noise",
    "walk noise",
    "walk +76.6g CAD",
    "walk push +x",
    "walk push -x",
    "walk push +y",
    "walk push -y",
]


def test_run_suite_keeps_exactly_the_four_scenarios(zero_suite) -> None:
    assert list(zero_suite) == GATED_NAMES


def test_stress_suite_is_nine_report_only_rows(json_dir: Path) -> None:
    rows = run_stress_suite(load_policy(json_dir / "zero.json"), duration_s=0.2)
    assert [r.name for r in rows] == STRESS_NAMES
    assert all(len(r.name) <= 20 and r.gating is False for r in rows)


def test_cad_head_kg_matches_tracked_mass_props() -> None:
    props = load_mass_props(REPO_ROOT / "tests" / "fixtures" / "mass_props.json")
    assert CAD_HEAD_KG == pytest.approx(props["parts"]["head"]["mass_kg"], abs=1e-4)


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


def test_eval_scenario_rejects_sub_step_duration(json_dir: Path) -> None:
    # 0.0005 s < one 0.002 s physics step: must fail loudly, not hit an unbound loop variable.
    with pytest.raises(ValueError, match="control step"):
        eval_scenario(
            load_policy(json_dir / "zero.json"),
            name="tiny",
            cmd=COMMANDS["stand"],
            duration_s=0.0005,
        )


# --- scripts.rl_lab CLI ---


def test_rl_lab_missing_policy_points_to_training(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        run_lab(tmp_path / "missing.onnx", 8.0)
    assert exc.value.code not in (0, None)
    assert "make rl_train" in str(exc.value.code)


@pytest.mark.parametrize("duration_s", [0.0, -1.0, math.nan, math.inf])
def test_rl_lab_rejects_bad_duration_before_loading(tmp_path: Path, duration_s: float) -> None:
    with pytest.raises(ValueError, match="duration_s"):
        run_lab(tmp_path / "missing.onnx", duration_s)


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


def test_rl_lab_stress_reports_without_gating(json_dir: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.rl_lab",
            "--stress",
            "--duration",
            "0.2",
            "--policy",
            str(json_dir / "zero.json"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rows = [line for line in proc.stdout.splitlines() if " | " in line][1:]
    assert [row.split(" | ")[0].rstrip() for row in rows] == STRESS_NAMES
    assert all("not gated" in row for row in rows)
    assert "deployment path" in proc.stdout and "not a cross-engine" in proc.stdout
