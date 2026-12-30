# SPDX-License-Identifier: Apache-2.0
"""Tests for the profile-driven Modal PPO trainer; torch-only tests skip cleanly."""

import json
import math
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rl.eval_sim2sim import (
    SCENARIO_HEAD_100G,
    SCENARIO_PUSH,
    SCENARIO_STAND,
    SCENARIO_WALK,
    ScenarioResult,
)
from rl.spec import GaitTable
from rl.train_modal import (
    DEADLINE_S,
    MODAL_DEADLINE_CAP_S,
    PROFILES,
    STRESS_SELECT_SEED,
    _check_modal_deadline,
    _eval_snapshot,
    _EvalResult,
    _resolve_resume_path,
    _RunningMeanStd,
    _Selector,
    _train_logged,
    _validate_run_id,
    _wandb_logger,
    _write_artifacts,
    train_ppo,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_NAMES = {"policy.onnx", "policy_weights.json", "ckpt.pt", "train_log.json"}


def test_train_modal_imports_without_mujoco_or_torch() -> None:
    code = (
        "import sys; sys.modules['mujoco'] = None; import rl.train_modal as tm; "
        "assert {'bare', 'stress'} <= set(tm.PROFILES); "
        "assert 'torch' not in sys.modules and 'rl.env' not in sys.modules; print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK", proc.stdout + proc.stderr


def test_profiles_and_unknown_profile(monkeypatch) -> None:
    assert {"bare", "stress"} <= set(PROFILES)
    assert all(prof.name == name for name, prof in PROFILES.items())
    # The profile is validated before torch is used, so a stub module keeps this torch-free.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    with pytest.raises(ValueError, match="profile"):
        train_ppo(profile="nope")


@pytest.mark.parametrize("ok", [1e-3, DEADLINE_S, MODAL_DEADLINE_CAP_S])
def test_check_modal_deadline_accepts(ok: float) -> None:
    _check_modal_deadline(ok)


@pytest.mark.parametrize("bad", [0.0, -1.0, MODAL_DEADLINE_CAP_S + 1e-6, math.nan, math.inf])
def test_check_modal_deadline_rejects(bad: float) -> None:
    with pytest.raises(ValueError, match="deadline_s"):
        _check_modal_deadline(bad)


def test_resolve_resume_path_stays_inside_root(tmp_path: Path) -> None:
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    for rel in ("ckpt.pt", "runs/r1/ckpt.pt"):
        (tmp_path / rel).write_bytes(b"x")
        assert _resolve_resume_path(tmp_path, rel) == tmp_path / rel
    for bad in (str(tmp_path / "ckpt.pt"), "../ckpt.pt", "runs/../ckpt.pt"):
        with pytest.raises(ValueError, match="resume_from"):
            _resolve_resume_path(tmp_path, bad)
    for missing in ("nope.pt", "runs"):
        with pytest.raises(FileNotFoundError):
            _resolve_resume_path(tmp_path, missing)


def _assert_noop(logger: tuple) -> None:
    log_fn, finish_fn, url = logger
    assert log_fn is None and url is None and finish_fn() is None


def test_wandb_logger_is_noop_without_key_or_when_disabled(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    _assert_noop(_wandb_logger({}, enabled=True, run_name="t"))
    monkeypatch.setenv("WANDB_API_KEY", "k")
    _assert_noop(_wandb_logger({}, enabled=False, run_name="t"))
    assert "wandb" not in sys.modules


def test_wandb_failures_never_raise(monkeypatch, capsys) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "k")
    monkeypatch.setitem(sys.modules, "wandb", None)  # import fails
    _assert_noop(_wandb_logger({}, enabled=True, run_name="t"))
    assert "W&B init failed" in capsys.readouterr().err

    class Run:
        url = "https://wandb.example/run"

        def log(self, data: dict) -> None:
            raise RuntimeError("log down")

        def finish(self) -> None:
            raise RuntimeError("finish down")

    fake = types.ModuleType("wandb")
    fake.Settings = dict
    fake.init = lambda **_k: Run()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    log_fn, finish_fn, url = _wandb_logger({}, enabled=True, run_name="t")
    assert url == Run.url
    log_fn({"x": 1})
    finish_fn()
    err = capsys.readouterr().err
    assert "W&B log failed" in err and "W&B finish failed" in err


def test_write_artifacts_creates_nested_dirs(tmp_path: Path) -> None:
    arts = {"policy.onnx": b"top", "best_stress/policy.onnx": b"nested"}
    _write_artifacts(arts, tmp_path / "out")
    assert {name: (tmp_path / "out" / name).read_bytes() for name in arts} == arts


# --- _eval_snapshot / _Selector over fake scenario rows (no torch, onnx or MuJoCo rollouts) ---

_STRESS_NAMES = (
    "stand imu+1t",
    "stand act+1t",
    "stand noise",
    "walk noise",
    "walk +76.6g CAD",
    *(f"walk push {d}" for d in ("+x", "-x", "+y", "-y")),
)


def _row(name: str, *, gating: bool = True, dx: float = 0.12) -> ScenarioResult:
    """A comfortably passing row: zero `_margin`, early-stop thresholds met."""
    dx = dx if name.startswith("walk") else 0.0
    return ScenarioResult(name, gating, 8.0, dx, 40.0, "j", 20.0, "j", False, False, False, True)


def _gated(walk_dx: float = 0.12, push_dx: float = 0.12) -> list[ScenarioResult]:
    head = _row(SCENARIO_HEAD_100G, gating=False)._replace(fell=True, passed=False)  # ignored
    return [
        _row(SCENARIO_STAND),
        _row(SCENARIO_WALK, dx=walk_dx),
        _row(SCENARIO_PUSH, dx=push_dx),
        head,
    ]


def _stress() -> list[ScenarioResult]:
    return [_row(n, gating=False) for n in _STRESS_NAMES]


class _Tensor:
    def __init__(self, tag: int) -> None:
        self.tag = tag

    def detach(self) -> "_Tensor":
        return self

    def clone(self) -> "_Tensor":
        return _Tensor(self.tag)


class _Agent:
    """Just enough of the actor-critic for `_Selector`: a tagged state_dict and an actor."""

    actor = None

    def __init__(self, tag: int) -> None:
        self.tag = tag

    def state_dict(self) -> dict:
        return {"w": _Tensor(self.tag)}


@pytest.fixture
def suites(monkeypatch) -> types.SimpleNamespace:
    """Serve `.gated` / `.stress` rows to `_eval_snapshot`; record stress-suite seeds."""
    state = types.SimpleNamespace(gated=_gated(), stress=_stress(), seeds=[])

    def run_stress_suite(_policy, *, seed: int) -> list[ScenarioResult]:
        state.seeds.append(seed)
        return state.stress

    fake_export = types.ModuleType("rl.export_onnx")
    fake_export.extract_mlp_layers = lambda _actor: []
    monkeypatch.setitem(sys.modules, "rl.export_onnx", fake_export)
    monkeypatch.setattr("rl.eval_sim2sim.run_suite", lambda _policy: state.gated)
    monkeypatch.setattr("rl.eval_sim2sim.run_stress_suite", run_stress_suite)
    monkeypatch.setattr("rl.policy.NumpyPolicy.from_arrays", lambda *_a, **_k: "policy")
    return state


def _score(suites, profile: str = "stress", gated=None, stress=None) -> tuple:
    suites.gated = _gated() if gated is None else gated
    suites.stress = _stress() if stress is None else stress
    return _eval_snapshot([], _RunningMeanStd((1,)), profile).score


def _with(rows: list, i: int, **kw) -> list:
    rows = list(rows)
    rows[i] = rows[i]._replace(**kw)
    return rows


def test_eval_score_is_lexicographic(suites) -> None:
    assert _score(suites) == (3, 9, 0.0, 0.12)  # field order; failing +100g row is ignored
    # Gated passes dominate stress passes and margin: 3/3 with 0/9 fallen stress rows still wins.
    fallen = [r._replace(fell=True, passed=False) for r in _stress()]
    two_of_three = _with(_gated(walk_dx=0.3, push_dx=0.3), 2, passed=False)
    assert _score(suites, stress=fallen) > _score(suites, gated=two_of_three)
    # Stress passes dominate margin: 9/9 at peak 47 beats 8/9 with a zero-margin failure.
    hot = [r._replace(peak_pct=47.0) for r in _stress()]
    assert _score(suites, stress=hot) > _score(suites, stress=_with(_stress(), 0, passed=False))
    # Margin dominates min_walk_dx.
    warm = [r._replace(peak_pct=46.0) for r in _gated(walk_dx=0.2, push_dx=0.2)]
    assert _score(suites, gated=_gated(0.11, 0.11)) > _score(suites, gated=warm)
    # min_walk_dx breaks ties using the worse of walk/push.
    assert _score(suites, gated=_gated(0.14, 0.14)) > _score(suites, gated=_gated(0.30, 0.13))


def test_stress_suite_runs_only_for_all_gated_with_select_seed(suites) -> None:
    rms = _RunningMeanStd((1,))
    assert _eval_snapshot([], rms, "bare").stress_score is None
    suites.gated = _with(_gated(), 1, passed=False)
    res = _eval_snapshot([], rms, "stress")
    assert res.stress_score is None and res.score[1] == 0 and not res.ready
    assert suites.seeds == []
    suites.gated = _gated()
    assert _eval_snapshot([], rms, "stress").stress_score == (9, 0.0)
    assert suites.seeds == [STRESS_SELECT_SEED] == [1]


@pytest.mark.parametrize(
    ("gated", "stress", "ready"),
    [
        pytest.param(_gated(), _stress(), True, id="all_comfortable"),  # stand dx=0 doesn't block
        pytest.param(_gated(), _with(_stress(), 0, passed=False), False, id="stress_8_of_9"),
        pytest.param(_gated(), _with(_stress(), 3, peak_pct=48.5), False, id="stress_walk_hot"),
        pytest.param(_gated(), _with(_stress(), 5, dist_x_m=0.101), False, id="stress_walk_short"),
        pytest.param(_with(_gated(), 1, peak_pct=48.5), _stress(), False, id="gated_walk_hot"),
    ],
)
def test_stress_ready_needs_all_gated_and_stress_within_early_stop(
    suites, gated, stress, ready
) -> None:
    suites.gated, suites.stress = gated, stress
    assert _eval_snapshot([], _RunningMeanStd((1,)), "stress").ready is ready


def test_bare_ready_ignores_stress(suites) -> None:
    suites.stress = [r._replace(fell=True, passed=False) for r in _stress()]
    assert _eval_snapshot([], _RunningMeanStd((1,)), "bare").ready
    assert suites.seeds == []


def _evaluate(sel: _Selector, suites, upd: int, gated=None, stress=None) -> bool:
    suites.gated = _gated() if gated is None else gated
    suites.stress = _stress() if stress is None else stress
    return sel.evaluate(upd, _Agent(upd), _RunningMeanStd((1,)))


def test_selector_update0_baseline_is_export_floor(suites) -> None:
    logged: list[dict] = []
    sel = _Selector("stress", logged.append)
    hot_stress = [r._replace(peak_pct=47.0) for r in _stress()]
    _evaluate(sel, suites, 0, gated=_gated(0.11, 0.11), stress=hot_stress)
    # 2/3 gated with better margin and distance never displaces the 3/3 baseline.
    _evaluate(sel, suites, 5, gated=_with(_gated(0.4, 0.4), 2, passed=False))
    assert sel.best.update == 0 and sel.best.state_dict["w"].tag == 0
    assert _evaluate(sel, suites, 10)  # a genuinely better 3/3 replaces it (and is ready)
    assert sel.best.update == 10 and sel.best.state_dict["w"].tag == 10
    assert [e["update"] for e in sel.log] == [e["update"] for e in logged] == [0, 5, 10]
    assert logged[1]["eval/gated_passed"] == 2


def test_selector_tracks_best_stress_independently(suites) -> None:
    sel = _Selector("stress", None)
    # A: zero gated margin, one failing stress row at peak 51 (stress margin 0.32).
    _evaluate(sel, suites, 1, stress=_with(_stress(), 3, peak_pct=51.0, passed=False))
    # B: gated rows at peak 49.9 (margin 0.294), failing stress row at peak 50.5 (margin 0.21).
    warm = [r._replace(peak_pct=49.9) if r.gating else r for r in _gated()]
    _evaluate(sel, suites, 2, gated=warm, stress=_with(_stress(), 3, peak_pct=50.5, passed=False))
    assert sel.best.update == 1
    assert sel.best_stress.update == 2 and sel.best_stress.state_dict["w"].tag == 2
    assert sel.best_stress.score == pytest.approx((8, -0.21))
    # A gated failure skips stress, so best_stress cannot move.
    _evaluate(sel, suites, 3, gated=_with(_gated(), 1, passed=False))
    assert (sel.best.update, sel.best_stress.update) == (1, 2)


# --- train_ppo smoke (needs torch + onnx) ---------------------------------------------------


@pytest.mark.parametrize("profile", ["bare", "stress"])
def test_train_ppo_smoke_exports_artifacts(tmp_path: Path, profile: str) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from rl.policy import load_manifest

    arts = train_ppo(
        max_steps=64,
        num_envs=2,
        rollout_steps=16,
        eval_every_updates=0,
        profile=profile,
        meta={"git_sha": "abc123", "run_id": "t"},
    )
    assert set(arts) == ARTIFACT_NAMES
    _write_artifacts(arts, tmp_path)
    log = json.loads((tmp_path / "train_log.json").read_text())
    prof = PROFILES[profile]
    assert log["onnx_parity_err"] < 1e-5
    assert (log["git_sha"], log["run_id"], log["profile"]) == ("abc123", "t", profile)
    assert log["steps"] == 64 and log["evals"] == [] and log["best_stress_update"] is None
    assert log["log_std_init"] == pytest.approx(prof.log_std_init)
    assert log["lr_start"] == prof.lr[0]
    GaitTable.from_dict(load_manifest(tmp_path / "policy.onnx")["walk_gait"])
    ckpt = torch.load(tmp_path / "ckpt.pt", map_location="cpu", weights_only=True)
    assert "model_state_dict" in ckpt and ckpt["steps"] == 64


def test_train_ppo_resume_exports_update0_floor_and_best_stress(
    monkeypatch, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    kw = {"num_envs": 2, "rollout_steps": 16, "profile": "stress"}
    _write_artifacts(train_ppo(max_steps=32, eval_every_updates=0, **kw), tmp_path / "base")
    # Update 0 (resumed weights) wins `best`; update 1 wins `best_stress` (consistent scores).
    results = [
        _EvalResult((3, 9, -0.1, 0.12), "u0", False, (9, -0.2)),
        _EvalResult((3, 9, -0.3, 0.12), "u1", False, (9, -0.1)),
    ]
    monkeypatch.setattr("rl.train_modal._eval_snapshot", lambda *_a: results.pop(0))
    arts = train_ppo(
        max_steps=32, eval_every_updates=1, resume_ckpt=tmp_path / "base" / "ckpt.pt", **kw
    )
    _write_artifacts(arts, tmp_path / "out")
    assert set(arts) == ARTIFACT_NAMES | {
        "best_stress/policy.onnx",
        "best_stress/policy_weights.json",
    }
    log = json.loads(arts["train_log.json"])
    assert (log["best_eval_update"], log["best_stress_update"]) == (0, 1) and not results
    assert log["resumed"] and log["best_stress_parity_err"] < 1e-5
    old, new = (
        torch.load(tmp_path / d / "ckpt.pt", map_location="cpu", weights_only=True)
        for d in ("base", "out")
    )
    actor = [k for k in old["model_state_dict"] if k.startswith("actor.")]
    assert actor and all(
        torch.equal(old["model_state_dict"][k], new["model_state_dict"][k]) for k in actor
    )
    assert arts["best_stress/policy_weights.json"] != arts["policy_weights.json"]


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "../x", "-bad", "run id"])
def test_validate_run_id_rejects_unsafe_names(bad: str) -> None:
    with pytest.raises(ValueError, match="run_id"):
        _validate_run_id(bad)


def test_validate_run_id_accepts_safe_name() -> None:
    assert _validate_run_id("20261230-stress-s0") == "20261230-stress-s0"


def test_train_logged_persists_before_wandb_finish(monkeypatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        "rl.train_modal._wandb_logger",
        lambda *_a, **_k: (None, lambda: events.append("finish"), "https://wandb.test/r"),
    )
    monkeypatch.setattr(
        "rl.train_modal.train_ppo",
        lambda **_k: (events.append("train") or {"a.bin": b"ok"}),
    )
    out = _train_logged(
        wandb_enabled=True,
        run_name="r",
        meta={"run_id": "r"},
        on_complete=lambda arts: events.append(f"persist:{sorted(arts)}"),
    )
    assert out == {"a.bin": b"ok"}
    assert events == ["train", "persist:['a.bin']", "finish"]
