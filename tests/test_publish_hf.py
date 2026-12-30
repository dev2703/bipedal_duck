# SPDX-License-Identifier: Apache-2.0
"""Tests for rl.model_card, rl.publish_hf staging/upload and the scripts.rl_lab table."""

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import rl.publish_hf as ph
import scripts.rl_lab as rl_lab
from rl.eval_sim2sim import ScenarioResult
from rl.model_card import (
    _DEFAULT_LIMITS,
    build_metrics_json,
    build_model_card,
    format_notes,
    format_text_table,
)
from rl.spec import ACTION_DIM, OBS_DIM
from sim.rollout import MAX_PEAK_PCT, MAX_RMS_PCT

ROOT = Path(__file__).resolve().parents[1]
REAL_ARTIFACTS = ROOT / "rl" / "artifacts"
BASE_FILES = {"README.md", "metrics.json", "policy.onnx", "policy_weights.json", "train_log.json"}
MEDIA_FILES = {"media/hero.png", "media/showcase.mp4"}
URL_A, URL_B = "https://wandb.example/runs/a", "https://wandb.example/runs/b"


def _row(name: str, **kw: object) -> ScenarioResult:
    base = dict(
        name=name,
        gating=True,
        upright_s=8.0,
        dist_x_m=0.3,
        peak_pct=20.0,
        peak_joint="left_knee",
        rms_pct=10.0,
        rms_joint="right_hip_pitch",
        fell=False,
        self_col=False,
        warned=False,
        passed=True,
    )
    return ScenarioResult(**{**base, **kw})


GATED = [
    _row("stand"),
    _row("walk"),
    _row("walk push"),
    _row("walk +100g", gating=False, passed=False, peak_pct=55.0),
]
STRESS = [
    _row("stand imu+1t", gating=False),
    _row("stand act+1t", gating=False, passed=False, dist_x_m=0.0, rms_pct=31.0),
    _row("walk push -x", gating=False, passed=False, fell=True, upright_s=3.12, dist_x_m=0.05),
]


@pytest.fixture
def suites(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Patch both eval suites (looked up lazily by stage_bundle); record kwargs, return rows."""
    state: dict = {"gated": GATED, "calls": []}

    def run_suite(policy: object, *, duration_s: float = 8.0) -> list[ScenarioResult]:
        state["calls"].append(("suite", duration_s))
        return state["gated"]

    def run_stress_suite(
        policy: object, *, duration_s: float = 8.0, seed: int = 0
    ) -> list[ScenarioResult]:
        state["calls"].append(("stress", duration_s, seed))
        return STRESS

    monkeypatch.setattr("rl.eval_sim2sim.run_suite", run_suite)
    monkeypatch.setattr("rl.eval_sim2sim.run_stress_suite", run_stress_suite)
    return state


def _real_artifacts() -> None:
    pytest.importorskip("onnxruntime")
    if missing := [n for n in ph.REQUIRED_ARTIFACTS if not (REAL_ARTIFACTS / n).is_file()]:
        pytest.skip(f"untracked rl/artifacts missing {missing}; run `make rl_train`")


@pytest.fixture(params=["dummy", "real"])
def artifacts(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """Artifacts dir: dummy bytes with parity/ONNX mocked, or real files with real parity."""
    d = tmp_path / "artifacts"
    d.mkdir()
    if request.param == "real":
        _real_artifacts()
        for n in ph.REQUIRED_ARTIFACTS:
            shutil.copy2(REAL_ARTIFACTS / n, d / n)
    else:
        mp = request.getfixturevalue("monkeypatch")
        mp.setattr(ph, "verify_parity", lambda *a, **k: 2.5e-7)
        mp.setattr("rl.policy.OnnxPolicy", lambda path: object())
        (d / "policy.onnx").write_bytes(b"onnx")
        (d / "policy_weights.json").write_text("{}")
        (d / "train_log.json").write_text(json.dumps({"steps": 1000, "wandb_url": URL_A}))
    return d


def test_imports_without_mujoco_or_hf_hub() -> None:
    """Card and publish helpers import with mujoco and huggingface_hub blocked."""
    code = (
        "import sys; sys.modules['mujoco'] = None; sys.modules['huggingface_hub'] = None; "
        "import rl.model_card as mc, rl.publish_hf; "
        "assert sys.modules['mujoco'] is None and sys.modules['huggingface_hub'] is None; "
        "assert not {'rl.eval_sim2sim', 'sim.rollout', 'onnxruntime'} & sys.modules.keys(); "
        "assert mc._torque_limits() == (50.0, 30.0); "
        "assert sys.modules['mujoco'] is None"
    )
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert _DEFAULT_LIMITS == (MAX_PEAK_PCT, MAX_RMS_PCT)


def test_dry_run_stages_allowlist_only(
    artifacts: Path, suites: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """--dry-run stages exactly the allowlist, drops decoys and never imports huggingface_hub."""
    (artifacts / "ckpt.pt").write_bytes(b"pickle")
    (artifacts / "bad.pkl").write_bytes(b"pickle")
    media, stage = tmp_path / "media", tmp_path / "stage"
    media.mkdir()
    for n in ("hero.png", "showcase.mp4", "extra.png"):
        (media / n).write_bytes(b"media")
    monkeypatch.delitem(sys.modules, "huggingface_hub", raising=False)
    argv = ["--artifacts-dir", str(artifacts), "--media-dir", str(media)]
    assert ph.main([*argv, "--stage-dir", str(stage), "--dry-run", "--duration", "0.2"]) == 0

    staged = {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()}
    assert staged == BASE_FILES | MEDIA_FILES
    assert not [p for p in stage.rglob("*") if p.suffix in ph.FORBIDDEN_SUFFIXES]
    assert suites["calls"] == [("suite", 0.2), ("stress", 0.2, 0)]
    m = json.loads((stage / "metrics.json").read_text())
    assert m["schema_version"] == 1 and m["repo_id"] == ph.DEFAULT_REPO_ID
    assert 0.0 <= m["onnx_parity_err"] < 1e-5
    assert (m["gated_passed"], m["gated_total"]) == (3, 3)
    assert (m["stress_passed"], m["stress_total"]) == (1, 3)
    assert {r["wandb_url"] for r in ph.MODAL_RUNS} <= set(m["wandb_urls"])
    card = (stage / "README.md").read_text()
    assert "](media/hero.png)" in card and 'src="media/showcase.mp4"' in card
    out = capsys.readouterr().out
    assert "gated: 3/3" in out and f"dry run: not uploading to {ph.DEFAULT_REPO_ID}" in out
    assert "huggingface_hub" not in sys.modules


@pytest.mark.parametrize(
    ("rel", "match"),
    [
        ("ckpt.pt", "forbidden file"),
        ("foo.pt", "forbidden file"),
        ("foo.pth", "forbidden file"),
        ("bar.pkl", "forbidden file"),
        ("baz.pickle", "forbidden file"),
        ("media/CKPT.PT", "forbidden file"),
        ("notes.txt", "allowlist"),
        ("media/extra.png", "allowlist"),
    ],
)
def test_assert_clean_stage_rejects(tmp_path: Path, rel: str, match: str) -> None:
    """Checkpoints/pickles are forbidden before the allowlist check; strays are off-list."""
    for name in (*BASE_FILES, *MEDIA_FILES, rel):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    with pytest.raises(ValueError, match=match):
        ph._assert_clean_stage(tmp_path)


def test_assert_clean_stage_accepts_allowlist(tmp_path: Path) -> None:
    (tmp_path / "media").mkdir()
    for name in (*BASE_FILES, *MEDIA_FILES):
        (tmp_path / name).write_bytes(b"x")
    assert ph._assert_clean_stage(tmp_path) == sorted(BASE_FILES | MEDIA_FILES)


@pytest.mark.parametrize("kind", ["dir", "broken"])
def test_assert_clean_stage_rejects_symlinks(tmp_path: Path, kind: str) -> None:
    """A symlinked dir hiding a checkpoint and a dangling `.pt` link are both refused."""
    stage = tmp_path / "stage"
    stage.mkdir()
    for name in BASE_FILES:
        (stage / name).write_bytes(b"x")
    if kind == "dir":
        (outside := tmp_path / "outside").mkdir()
        (outside / "ckpt.pt").write_bytes(b"pickle")
        (stage / "media").symlink_to(outside, target_is_directory=True)
    else:
        (stage / "policy.pt").symlink_to(tmp_path / "missing.pt")
    with pytest.raises(ValueError, match="Symlinks are forbidden"):
        ph._assert_clean_stage(stage)


@pytest.mark.parametrize("artifacts", ["dummy"], indirect=True)
def test_nonempty_stage_refused(
    artifacts: Path, suites: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale file in stage_dir is refused before parity or eval suites run."""
    (stale := tmp_path / "stage" / "media" / "hero.png").parent.mkdir(parents=True)
    stale.write_bytes(b"stale")
    parity_calls: list = []
    monkeypatch.setattr(ph, "verify_parity", lambda *a, **k: parity_calls.append(a))
    with pytest.raises(ValueError, match="stage_dir must be empty"):
        ph.stage_bundle(artifacts, None, tmp_path / "stage")
    assert parity_calls == [] and suites["calls"] == []
    assert stale.read_bytes() == b"stale"


@pytest.mark.parametrize("rollout_s", [0.0, -1.0, float("nan"), float("inf")])
def test_parity_rejects_nonpositive_rollout(tmp_path: Path, rollout_s: float) -> None:
    with pytest.raises(ValueError, match="rollout_s must be finite and > 0"):
        ph.verify_parity(tmp_path / "p.onnx", tmp_path / "w.json", rollout_s=rollout_s)


def test_parity_mid_list_nan_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A NaN on one mid-list observation fails even though later diffs are all zero."""
    calls: list[int] = []

    class Zeros:
        def __init__(self, path: Path) -> None:
            pass

        def act(self, obs: np.ndarray) -> np.ndarray:
            return np.zeros(ACTION_DIM, dtype=np.float32)

    class NanOnFifth(Zeros):
        def act(self, obs: np.ndarray) -> np.ndarray:
            calls.append(len(calls) + 1)
            return np.full(ACTION_DIM, np.nan if len(calls) == 5 else 0.0, dtype=np.float32)

    def eval_scenario(policy: object, **kw: object) -> None:
        for _ in range(3):
            policy.act(np.zeros(OBS_DIM, dtype=np.float32))

    monkeypatch.setattr("rl.policy.OnnxPolicy", Zeros)
    monkeypatch.setattr("rl.policy.NumpyPolicy", NanOnFifth)
    monkeypatch.setattr("rl.eval_sim2sim.eval_scenario", eval_scenario)
    with pytest.raises(ValueError, match="non-finite"):
        ph.verify_parity(tmp_path / "p.onnx", tmp_path / "w.json", n_random=8, rollout_s=0.1)
    assert calls == [1, 2, 3, 4, 5]


def test_parity_mismatch_fails_loudly(tmp_path: Path) -> None:
    """A single perturbed weight trips verify_parity and the CLI before anything is staged."""
    _real_artifacts()
    for n in ph.REQUIRED_ARTIFACTS:
        shutil.copy2(REAL_ARTIFACTS / n, tmp_path / n)
    onnx, weights = tmp_path / "policy.onnx", tmp_path / "policy_weights.json"
    assert ph.verify_parity(onnx, weights, n_random=64, rollout_s=0.1) < 1e-5
    spec = json.loads(weights.read_text())
    spec["layers"][-1]["weight"][0][0] += 0.5
    weights.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="ONNX vs NumPy max abs diff"):
        ph.verify_parity(onnx, weights, n_random=64, rollout_s=0.1)
    stage = tmp_path / "stage"
    with pytest.raises(ValueError, match="ONNX vs NumPy max abs diff"):
        ph.main(["--artifacts-dir", str(tmp_path), "--stage-dir", str(stage), "--dry-run"])
    assert not stage.exists()


@pytest.mark.parametrize("artifacts", ["dummy"], indirect=True)
def test_missing_train_log_refused(artifacts: Path, suites: dict, tmp_path: Path) -> None:
    (artifacts / "train_log.json").unlink()
    with pytest.raises(FileNotFoundError, match="train_log.json"):
        ph.stage_bundle(artifacts, None, tmp_path / "stage")
    assert not (tmp_path / "stage").exists() and suites["calls"] == []


@pytest.mark.parametrize("artifacts", ["dummy"], indirect=True)
def test_failing_gated_row_refused(artifacts: Path, suites: dict, tmp_path: Path) -> None:
    suites["gated"] = [_row("stand"), _row("walk", passed=False, dist_x_m=0.01), *GATED[2:]]
    with pytest.raises(RuntimeError, match=r"gating scenarios failed: \['walk'\]"):
        ph.stage_bundle(artifacts, None, tmp_path / "stage", duration_s=0.2)
    assert not (tmp_path / "stage").exists()


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        (
            dict(fell=True, self_col=True, warned=True, peak_pct=50.0, rms_pct=30.0, passed=False),
            "fell, self-collision, warnings, peak@left_knee, rms@right_hip_pitch",
        ),
        (dict(peak_pct=49.99, rms_pct=29.99), ""),
        (dict(passed=False), "short of min upright/dist_x"),
        (dict(passed=False, gating=False), "short of min upright/dist_x, not gated"),
        (dict(fell=True, passed=False, gating=False), "fell, not gated"),
        (dict(gating=False), "not gated"),
    ],
)
def test_format_notes(kw: dict, expected: str) -> None:
    row = _row("x", **kw)
    assert format_notes(row) == format_notes(row._asdict()) == expected


def test_format_text_table_and_rl_lab(tmp_path: Path, monkeypatch, capsys) -> None:
    """Text table columns are fixed-width; scripts.rl_lab prints it and gates on it."""
    assert format_text_table(STRESS[2:]).splitlines() == [
        "Scenario             | Pass | Upright(s) | DistX(m) | Peak% | RMS% | Notes",
        "walk push -x         | FAIL |       3.12 |    0.050 |  20.0 | 10.0 | fell, not gated",
    ]
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"onnx")
    rows = [_row("walk", passed=False, rms_pct=31.0)]
    monkeypatch.setattr(rl_lab, "load_policy", lambda path: object())
    monkeypatch.setattr(rl_lab, "run_suite", lambda policy, *, duration_s: rows)
    assert rl_lab.run_lab(policy, 0.2) == 1
    assert format_text_table(rows) in capsys.readouterr().out


@pytest.mark.parametrize("has_media", [True, False])
def test_model_card(has_media: bool) -> None:
    runs = [
        {"run_id": "r1", "wandb_url": URL_B, "summary": "s1"},
        {"run_id": "r2", "wandb_url": URL_A},
    ]
    log = {"steps": 880640, "seed": 0, "wandb_url": URL_A, "git_sha": "train9"}
    m = build_metrics_json(GATED, STRESS, log, 2.7e-7, "abc123", "o/r", extra_runs=runs)
    assert m["wandb_urls"] == [URL_A, URL_B]
    assert (m["gated_passed"], m["gated_total"], m["stress_passed"]) == (3, 3, 1)
    card = build_model_card(m, "o/r", has_hero=has_media, has_video=has_media)
    assert card.startswith("---\nlicense: apache-2.0\nlibrary_name: onnx\ntags:\n  - robotics\n")
    for text in (
        "Pre-SysID Deployment-Path Disclaimer",
        "flat `±1.86 N·m` stall `est.`",
        "(`make rl_eval`: 3/3 gated)",
        "(`make rl_stress`: 1/3 report-only)",
        "| walk +100g | FAIL | 8.00 | 0.300 | 55.0 | 10.0 | peak@left_knee, not gated |",
        "| stand act+1t | FAIL | 8.00 | 0.000 | 20.0 | 31.0 | rms@right_hip_pitch, not gated |",
        "| walk push -x | FAIL | 3.12 | 0.050 | 20.0 | 10.0 | fell, not gated |",
        "**Publisher git SHA:** `abc123`",
        "**Training git SHA:** `train9`",
        "**ONNX-vs-NumPy max parity error:** `2.700e-07`",
        f"- {URL_A}\n- {URL_B}\n",
        "| Run ID | Profile | Steps | W&B | Summary |",
        f"| r1 | - | - | [W&B]({URL_B}) | s1 |",
        f"| r2 | - | - | [W&B]({URL_A}) | - |",
        "(`ckpt.pt` / `*.pt` / `*.pkl`) are **never** uploaded",
    ):
        assert text in card, text
    for text in ("](media/hero.png)", '<video controls src="media/showcase.mp4">', "## Media"):
        assert (text in card) is has_media, text
    assert ("media/" in card) is has_media
    assert "profile=" not in card and "resumed=" not in card


def test_model_card_escapes_pipes_in_extra_runs() -> None:
    run = {"run_id": "r|1", "profile": "a|b", "steps": 1000, "summary": "x | y"}
    m = build_metrics_json(GATED, STRESS, {}, 1e-7, "sha", "o/r", extra_runs=[run])
    assert "| r\\|1 | a\\|b | 1,000 | - | x \\| y |" in build_model_card(m, "o/r")


def test_live_upload_mocked(
    artifacts: Path, suites: dict, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Without --dry-run, main creates the repo then uploads the clean temp stage."""
    calls: list = []

    class FakeApi:
        def create_repo(self, **kw: object) -> None:
            calls.append(("create_repo", kw))

        def upload_folder(self, **kw: object) -> None:
            folder = Path(str(kw["folder_path"]))
            files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
            calls.append(("upload_folder", {**kw, "folder_path": files}))

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = FakeApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    argv = ["--artifacts-dir", str(artifacts), "--no-media", "--repo-id", "me/duck"]
    assert ph.main([*argv, "--commit-message", "Test publish", "--duration", "0.2"]) == 0
    assert calls == [
        ("create_repo", dict(repo_id="me/duck", repo_type="model", exist_ok=True)),
        (
            "upload_folder",
            dict(
                folder_path=BASE_FILES,
                repo_id="me/duck",
                repo_type="model",
                commit_message="Test publish",
                allow_patterns=sorted(ph.ALLOWED_FILES),
                ignore_patterns=["*.pt", "*.pth", "*.pkl", "*.pickle"],
            ),
        ),
    ]
    assert "published: https://huggingface.co/me/duck" in capsys.readouterr().out
