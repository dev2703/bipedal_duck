# SPDX-License-Identifier: Apache-2.0
"""Tests for the profile-driven Modal PPO trainer; torch-only tests skip cleanly."""

import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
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
    PPOConfig,
    _build_actor_critic,
    _check_modal_deadline,
    _eval_snapshot,
    _EvalResult,
    _make_ppo_config,
    _ppo_update,
    _resolve_resume_path,
    _Rollout,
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


def test_polish_profile_values() -> None:
    p = PROFILES["polish"]
    assert (p.name, p.critic_lr_scale, p.action_rate_w, p.eval_every) == ("polish", 5.0, 0.20, 10)
    assert (p.action_delay_range, p.noise_scale_range) == ((0, 0), (0.0, 0.25))
    assert (p.resume_lr, p.resume_log_std_init) == ((4e-5, 1e-5), -3.3)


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


@pytest.mark.parametrize("profile", ["stress", "polish"])
def test_stress_suite_runs_only_for_all_gated_with_select_seed(suites, profile: str) -> None:
    rms = _RunningMeanStd((1,))
    assert _eval_snapshot([], rms, "bare").stress_score is None
    suites.gated = _with(_gated(), 1, passed=False)
    res = _eval_snapshot([], rms, profile)
    assert res.stress_score is None and res.score[1] == 0 and not res.ready
    assert suites.seeds == []
    suites.gated = _gated()
    assert _eval_snapshot([], rms, profile).stress_score == (9, 0.0)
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
@pytest.mark.parametrize("profile", ["stress", "polish"])
def test_stress_ready_needs_all_gated_and_stress_within_early_stop(
    suites, gated, stress, ready, profile: str
) -> None:
    suites.gated, suites.stress = gated, stress
    assert _eval_snapshot([], _RunningMeanStd((1,)), profile).ready is ready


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


def _load(path: Path) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def _train_base(tmp_path: Path, profile: str) -> Path:
    """Train a one-update checkpoint without evals; return its `ckpt.pt` path."""
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    arts = train_ppo(
        max_steps=32, num_envs=2, rollout_steps=16, eval_every_updates=0, profile=profile
    )
    _write_artifacts(arts, tmp_path / "base")
    return tmp_path / "base" / "ckpt.pt"


def _resume(
    monkeypatch, tmp_path: Path, ckpt: Path, profile: str, results: list[_EvalResult]
) -> tuple[dict[str, bytes], list]:
    """Resume for one update, scoring update 0 and 1 from `results`; return (arts, actor layers)."""
    seen: list = []

    def fake_eval(layers, *_a) -> _EvalResult:
        seen.append(layers)
        return results.pop(0)

    monkeypatch.setattr("rl.train_modal._eval_snapshot", fake_eval)
    arts = train_ppo(
        max_steps=32,
        num_envs=2,
        rollout_steps=16,
        eval_every_updates=1,
        resume_ckpt=ckpt,
        profile=profile,
    )
    assert not results and len(seen) == 2
    _write_artifacts(arts, tmp_path / "out")
    return arts, seen


def _keys(ckpt: dict, prefix: str) -> list[str]:
    keys = [k for k in ckpt["model_state_dict"] if k.startswith(prefix)]
    assert keys
    return keys


def _same(a: dict, b: dict, keys: list[str]) -> list[bool]:
    import torch

    return [torch.equal(a["model_state_dict"][k], b["model_state_dict"][k]) for k in keys]


_U0_WINS = (3, 9, -0.1, 0.12)
_U1_LOSES = (3, 9, -0.3, 0.12)


def test_train_ppo_resume_exports_update0_floor_and_best_stress(
    monkeypatch, tmp_path: Path
) -> None:
    base_path = _train_base(tmp_path, "stress")
    # Update 0 (resumed weights) wins `best`; update 1 wins `best_stress` (consistent scores).
    results = [
        _EvalResult(_U0_WINS, "u0", False, (9, -0.2)),
        _EvalResult(_U1_LOSES, "u1", False, (9, -0.1)),
    ]
    arts, seen = _resume(monkeypatch, tmp_path, base_path, "stress", results)
    assert set(arts) == ARTIFACT_NAMES | {
        "last/ckpt.pt",
        "best_stress/policy.onnx",
        "best_stress/policy_weights.json",
    }
    log = json.loads(arts["train_log.json"])
    assert (log["best_eval_update"], log["best_stress_update"]) == (0, 1)
    assert log["resumed"] and log["best_stress_parity_err"] < 1e-5
    old, new, last = (
        _load(tmp_path / d) for d in ("base/ckpt.pt", "out/ckpt.pt", "out/last/ckpt.pt")
    )
    actor = _keys(old, "actor.")
    assert all(_same(old, new, actor))
    assert arts["best_stress/policy_weights.json"] != arts["policy_weights.json"]
    # `last/ckpt.pt` keeps the update-1 policy while `ckpt.pt` keeps the update-0 export floor.
    assert last["profile"] == new["profile"] == "stress"
    assert not all(_same(new, last, actor))
    u1 = [a for w, b, _act in seen[1] for a in (w, b)]
    assert len(u1) == len(actor)
    for k, arr in zip(actor, u1, strict=True):
        assert np.array_equal(last["model_state_dict"][k].numpy(), arr), k


@pytest.mark.parametrize(
    ("src", "dst", "std", "lr"), [("bare", "stress", -3.0, 1e-4), ("stress", "polish", -3.3, 4e-5)]
)
def test_train_ppo_cross_profile_resume_resets_critic_and_optimizer(
    monkeypatch, tmp_path: Path, capsys, src: str, dst: str, std: float, lr: float
) -> None:
    base_path = _train_base(tmp_path, src)
    results = [_EvalResult(_U0_WINS, "u0", False, None), _EvalResult(_U1_LOSES, "u1", False, None)]
    arts, _ = _resume(monkeypatch, tmp_path, base_path, dst, results)
    out = capsys.readouterr().out
    assert f"Cross-profile resume ({src} -> {dst})" in out
    assert "optimizer param-group mismatch" not in out
    assert "last/ckpt.pt" in arts
    log = json.loads(arts["train_log.json"])
    prof = PROFILES[dst]
    assert log["best_eval_update"] == 0 and log["profile"] == dst
    assert log["log_std_init"] == pytest.approx(prof.resume_log_std_init) == pytest.approx(std)
    assert log["lr_start"] == prof.resume_lr[0] == lr
    base, new = _load(base_path), _load(tmp_path / "out" / "ckpt.pt")
    assert base["profile"] == src and new["profile"] == dst
    assert all(_same(base, new, _keys(base, "actor.")))
    assert not any(_same(base, new, _keys(base, "critic.")))  # reset, not carried over
    np.testing.assert_allclose(new["obs_mean"], base["obs_mean"], rtol=1e-6)
    np.testing.assert_allclose(new["obs_std"], base["obs_std"], rtol=1e-6)
    groups = new["optimizer_state_dict"]["param_groups"]
    assert [g["lr_scale"] for g in groups] == [1.0, prof.critic_lr_scale] == [1.0, 5.0]


@pytest.mark.parametrize(("profile", "n_groups"), [("bare", 1), ("stress", 2)])
def test_train_ppo_same_profile_resume_keeps_critic_and_optimizer(
    monkeypatch, tmp_path: Path, capsys, profile: str, n_groups: int
) -> None:
    base_path = _train_base(tmp_path, profile)
    stress = (9, -0.2) if profile == "stress" else None
    results = [
        _EvalResult(_U0_WINS, "u0", False, stress),
        _EvalResult(_U1_LOSES, "u1", False, stress),
    ]
    _resume(monkeypatch, tmp_path, base_path, profile, results)
    out = capsys.readouterr().out
    assert "Cross-profile resume" not in out and "param-group mismatch" not in out
    base, new = _load(base_path), _load(tmp_path / "out" / "ckpt.pt")
    assert base["profile"] == new["profile"] == profile
    assert all(_same(base, new, _keys(base, "actor.") + _keys(base, "critic.")))
    assert len(new["optimizer_state_dict"]["param_groups"]) == n_groups


def test_train_ppo_resume_resets_mismatched_legacy_optimizer(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    stress_path = _train_base(tmp_path / "stress", "stress")
    torch = pytest.importorskip("torch")
    bare = _load(_train_base(tmp_path / "bare", "bare"))
    legacy = _load(stress_path)
    assert len(legacy["optimizer_state_dict"]["param_groups"]) == 2
    legacy["optimizer_state_dict"] = bare["optimizer_state_dict"]  # one joint param group
    assert len(legacy["optimizer_state_dict"]["param_groups"]) == 1
    torch.save(legacy, tmp_path / "legacy.pt")
    results = [_EvalResult(_U0_WINS, "u0", False, None), _EvalResult(_U1_LOSES, "u1", False, None)]
    _resume(monkeypatch, tmp_path, tmp_path / "legacy.pt", "stress", results)
    out = capsys.readouterr().out
    assert "WARNING: optimizer param-group mismatch in checkpoint; optimizer reset" in out
    assert "Cross-profile resume" not in out
    new = _load(tmp_path / "out" / "ckpt.pt")
    assert all(_same(legacy, new, _keys(legacy, "actor.") + _keys(legacy, "critic.")))
    assert [g["lr_scale"] for g in new["optimizer_state_dict"]["param_groups"]] == [1.0, 5.0]


def test_train_ppo_omits_last_when_final_update_is_best(monkeypatch, tmp_path: Path) -> None:
    base_path = _train_base(tmp_path, "stress")
    results = [_EvalResult(_U1_LOSES, "u0", False, None), _EvalResult(_U0_WINS, "u1", False, None)]
    arts, _ = _resume(monkeypatch, tmp_path, base_path, "stress", results)
    assert set(arts) == ARTIFACT_NAMES  # no `last/` (and no `best_stress/` without stress scores)
    assert json.loads(arts["train_log.json"])["best_eval_update"] == 1


def test_critic_lr_scale_profiles_propagate_to_ppo_config() -> None:
    assert PROFILES["bare"].critic_lr_scale == 1.0
    assert PROFILES["stress"].critic_lr_scale == 5.0
    assert PROFILES["polish"].critic_lr_scale == 5.0
    # The scale lives only on the Profile; `train_ppo` reads it to build optimizer groups.
    for prof in PROFILES.values():
        for resumed in (False, True):
            cfg = _make_ppo_config(prof, resumed=resumed, num_envs=2, rollout_steps=16)
            assert not hasattr(cfg, "critic_lr_scale")


def _drop_actor_key(state: dict) -> None:
    del state["actor.0.weight"]


def _add_unexpected_key(state: dict) -> None:
    import torch

    state["extra.weight"] = torch.zeros(1)


@pytest.mark.parametrize("corrupt", [_drop_actor_key, _add_unexpected_key])
def test_train_ppo_cross_profile_resume_rejects_key_mismatch(tmp_path: Path, corrupt) -> None:
    base_path = _train_base(tmp_path, "bare")
    import torch

    ckpt = _load(base_path)
    corrupt(ckpt["model_state_dict"])
    torch.save(ckpt, base_path)
    with pytest.raises(ValueError, match="Cross-profile checkpoint key mismatch"):
        train_ppo(
            max_steps=32,
            num_envs=2,
            rollout_steps=16,
            eval_every_updates=0,
            resume_ckpt=base_path,
            profile="stress",
        )


def test_train_ppo_same_profile_resume_reapplies_stale_lr_scale(
    monkeypatch, tmp_path: Path
) -> None:
    base_path = _train_base(tmp_path, "stress")
    import torch

    ckpt = _load(base_path)
    ckpt["optimizer_state_dict"]["param_groups"][1]["lr_scale"] = 99.0
    torch.save(ckpt, base_path)
    results = [
        _EvalResult(_U0_WINS, "u0", False, (9, -0.2)),
        _EvalResult(_U1_LOSES, "u1", False, (9, -0.1)),
    ]
    _resume(monkeypatch, tmp_path, base_path, "stress", results)
    groups = _load(tmp_path / "out" / "ckpt.pt")["optimizer_state_dict"]["param_groups"]
    assert [g["lr_scale"] for g in groups] == [1.0, 5.0]
    assert groups[1]["lr"] / groups[0]["lr"] == pytest.approx(5.0)


@pytest.mark.parametrize("split", [False, True])
def test_ppo_update_clips_each_param_group_separately(monkeypatch, split: bool) -> None:
    torch = pytest.importorskip("torch")
    obs_dim, act_dim, t, n = 3, 2, 2, 2
    torch.manual_seed(0)
    agent = _build_actor_critic(obs_dim, act_dim)
    if split:
        groups = [[*agent.actor.parameters(), agent.log_std], list(agent.critic.parameters())]
    else:
        groups = [list(agent.parameters())]
    optimizer = torch.optim.Adam([{"params": g} for g in groups], lr=1e-4)
    obs = np.random.default_rng(0).standard_normal((t, n, obs_dim)).astype(np.float32)
    with torch.no_grad():
        actions, log_probs, _, values = agent.act_and_eval(torch.from_numpy(obs))
    zeros = np.zeros((t, n), dtype=np.float32)
    roll = _Rollout(
        obs,
        actions.numpy(),
        log_probs.numpy(),
        np.ones((t, n), dtype=np.float32),
        zeros,
        zeros.astype(bool),
        values.numpy(),
        obs[-1].astype(np.float64),
        [],
        [],
    )
    cfg = PPOConfig(
        num_envs=n,
        rollout_steps=t,
        minibatch_size=t * n,
        lr_start=1e-4,
        lr_end=1e-4,
        ent_coef=0.0,
        target_kl=1e9,  # never KL-stop: exactly one minibatch step
        ppo_epochs=1,
    )
    calls: list[list[int]] = []
    clip = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm, *a, **k):
        params = list(params)
        calls.append([id(p) for p in params])
        assert max_norm == cfg.max_grad_norm
        return clip(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    _ppo_update(agent, optimizer, roll, _RunningMeanStd((obs_dim,)), cfg)
    assert calls == [[id(p) for p in g] for g in groups]
    assert [len(c) for c in calls] == ([7, 6] if split else [13])  # actor 6 + log_std vs critic 6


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
        lambda **_k: events.append("train") or {"a.bin": b"ok"},
    )
    out = _train_logged(
        wandb_enabled=True,
        run_name="r",
        meta={"run_id": "r"},
        on_complete=lambda arts: events.append(f"persist:{sorted(arts)}"),
    )
    assert out == {"a.bin": b"ok"}
    assert events == ["train", "persist:['a.bin']", "finish"]
