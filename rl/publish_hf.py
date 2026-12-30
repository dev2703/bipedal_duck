# SPDX-License-Identifier: Apache-2.0
"""Verify, stage and publish the trained ONNX policy bundle to the Hugging Face Hub.

`huggingface_hub` and `mujoco` are imported lazily so staging helpers import without either.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from rl.model_card import build_metrics_json, build_model_card
from rl.spec import COMMANDS, OBS_DIM

DEFAULT_REPO_ID = "bottowork/bipedal-duck-policy"
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MEDIA_DIR = Path(__file__).resolve().parents[1] / "blender" / "out"
REQUIRED_ARTIFACTS = ("policy.onnx", "policy_weights.json", "train_log.json")
OPTIONAL_MEDIA = ("hero.png", "showcase.mp4")
FORBIDDEN_SUFFIXES = (".pt", ".pth", ".pkl", ".pickle")
ALLOWED_FILES = frozenset(
    {*REQUIRED_ARTIFACTS, "metrics.json", "README.md", *(f"media/{m}" for m in OPTIONAL_MEDIA)}
)
_W = "https://forge.coreweave.com/wandb/dev272-dv-uts/bipedal-duck/runs"
MODAL_RUNS: tuple[Mapping[str, Any], ...] = tuple(
    MappingProxyType(run)
    for run in (
        {
            "run_id": "20261230-165130-stress-s0",
            "profile": "stress (resumed from 9a)",
            "steps": 5_836_800,
            "elapsed_s": 783.05,
            "throughput_sps": 7453.9,
            "wandb_url": f"{_W}/d0cfb2b3",
            "summary": (
                "best_eval=0; last/ckpt.pt cut da/d(gravity) 11.3x (39.47->3.48), "
                "stand act+1t PASS (26.2%/18.3%), stress margin 93.77->72.76, "
                "walk_peak 86.5% (1/3 gated)"
            ),
        },
        {
            "run_id": "20261230-174321-polish-s0",
            "profile": (
                "polish pre-tune (from Run #1 last; not reproducible from committed profile)"
            ),
            "steps": 3_358_720,
            "elapsed_s": 481.57,
            "throughput_sps": 6974.5,
            "wandb_url": f"{_W}/zdq6qeo6",
            "summary": (
                "upd=720 cut seed-0 stress margin 45% (93.77->51.66), walk noise RMS 27.8%, "
                "walk_peak 59.6% (1/3 gated, 1/9 stress)"
            ),
        },
        {
            "run_id": "20261230-175546-polish-s0",
            "profile": "polish committed (resumed from 9a)",
            "steps": 2_523_136,
            "elapsed_s": 423.87,
            "throughput_sps": 5952.6,
            "wandb_url": f"{_W}/l4anw2xx",
            "summary": (
                "best_eval=0 (floor kept 9a); best_stress=20 3/3 gated on seed 1 (margin 92.25) "
                "but walk noise fell on seed 0; last walk_dx=+0.160m, walk_peak 57.2% (1/3 gated)"
            ),
        },
    )
)


def verify_parity(
    onnx_path: Path,
    weights_path: Path,
    *,
    n_random: int = 1024,
    tol: float = 1e-5,
    rollout_s: float = 2.0,
    seed: int = 0,
) -> float:
    """Return max |ONNX - NumPy| action diff over random and real walk observations; < `tol`."""
    if n_random < 1:
        raise ValueError(f"n_random must be >= 1, got {n_random!r}")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}")
    if not math.isfinite(rollout_s) or rollout_s <= 0.0:
        raise ValueError(f"rollout_s must be finite and > 0, got {rollout_s!r}")
    from rl.eval_sim2sim import eval_scenario
    from rl.policy import NumpyPolicy, OnnxPolicy

    onnx_pol, np_pol = OnnxPolicy(onnx_path), NumpyPolicy(weights_path)
    obs_seen = list(
        np.random.default_rng(seed).uniform(-3.0, 3.0, (n_random, OBS_DIM)).astype(np.float32)
    )

    class _Tap:
        def act(self, obs: np.ndarray) -> np.ndarray:
            obs_seen.append(np.array(obs, dtype=np.float32))
            return onnx_pol.act(obs)

    eval_scenario(_Tap(), name="parity", cmd=COMMANDS["walk"], duration_s=rollout_s, seed=seed)
    if len(obs_seen) <= n_random:
        raise RuntimeError("parity rollout recorded zero policy observations")

    max_err = 0.0
    for obs in obs_seen:
        diff = np.abs(onnx_pol.act(obs) - np_pol.act(obs))
        if not np.isfinite(diff).all():
            raise ValueError("ONNX vs NumPy parity check produced non-finite output")
        err = float(diff.max())
        if err > max_err:
            max_err = err
    if max_err >= tol:
        raise ValueError(f"ONNX vs NumPy max abs diff {max_err:.3e} >= tol {tol:.3e}")
    return max_err


def _assert_clean_stage(stage_dir: Path) -> list[str]:
    """Return sorted relative paths; reject symlinks, checkpoints, pickles and stray files."""
    files: list[str] = []
    for entry in sorted(stage_dir.rglob("*")):
        rel = entry.relative_to(stage_dir).as_posix()
        if entry.is_symlink():
            raise ValueError(f"Symlinks are forbidden in staged bundle: {rel}")
        if not entry.is_file():
            continue
        name = entry.name.lower()
        if name == "ckpt.pt" or Path(name).suffix in FORBIDDEN_SUFFIXES:
            raise ValueError(f"forbidden file in stage: {rel}")
        if rel not in ALLOWED_FILES:
            raise ValueError(f"file not in publish allowlist: {rel}")
        files.append(rel)
    return files


def _git_sha() -> str:
    repo_root = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def stage_bundle(
    artifacts_dir: Path,
    media_dir: Path | None,
    stage_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
    *,
    duration_s: float = 8.0,
    tol: float = 1e-5,
    extra_runs: Sequence[Mapping[str, Any]] = MODAL_RUNS,
) -> tuple[list[str], dict[str, Any]]:
    """Verify parity and gates, then stage the allowlisted bundle; return (files, metrics)."""
    from rl.eval_sim2sim import run_stress_suite, run_suite
    from rl.policy import OnnxPolicy

    if missing := [n for n in REQUIRED_ARTIFACTS if not (artifacts_dir / n).is_file()]:
        raise FileNotFoundError(f"missing artifacts in {artifacts_dir}: {missing}")
    train_log = json.loads((artifacts_dir / "train_log.json").read_text(encoding="utf-8"))
    if not isinstance(train_log, dict):
        raise ValueError("train_log.json must be a JSON object")
    if stage_dir.exists() and any(stage_dir.iterdir()):
        raise ValueError(f"stage_dir must be empty: {stage_dir}")

    parity_err = verify_parity(
        artifacts_dir / "policy.onnx", artifacts_dir / "policy_weights.json", tol=tol
    )
    policy = OnnxPolicy(artifacts_dir / "policy.onnx")
    suite_rows = run_suite(policy, duration_s=duration_s)
    gating_rows = [r for r in suite_rows if r.gating]
    if not gating_rows:
        raise RuntimeError("No gating scenarios returned")
    if failed := [r.name for r in gating_rows if not r.passed]:
        raise RuntimeError(f"refusing to publish: gating scenarios failed: {failed}")
    stress_rows = run_stress_suite(policy, duration_s=duration_s, seed=0)

    stage_dir.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_ARTIFACTS:
        shutil.copy2(artifacts_dir / name, stage_dir / name)
    media = [m for m in OPTIONAL_MEDIA if media_dir is not None and (media_dir / m).is_file()]
    if media:
        (stage_dir / "media").mkdir(exist_ok=True)
    for name in media:
        shutil.copy2(media_dir / name, stage_dir / "media" / name)

    metrics = build_metrics_json(
        suite_rows, stress_rows, train_log, parity_err, _git_sha(), repo_id, extra_runs=extra_runs
    )
    (stage_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    card = build_model_card(
        metrics, repo_id, has_hero="hero.png" in media, has_video="showcase.mp4" in media
    )
    (stage_dir / "README.md").write_text(card, encoding="utf-8")
    return _assert_clean_stage(stage_dir), metrics


def _upload_folder(stage_dir: Path, repo_id: str, commit_message: str) -> str:
    _assert_clean_stage(stage_dir)
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        allow_patterns=sorted(ALLOWED_FILES),
        ignore_patterns=[f"*{s}" for s in FORBIDDEN_SUFFIXES],
    )
    return f"https://huggingface.co/{repo_id}"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--media-dir", type=Path, default=DEFAULT_MEDIA_DIR)
    ap.add_argument("--no-media", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage-dir", type=Path, default=None)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--commit-message", default="Publish verified Bipedal Duck ONNX policy")
    args = ap.parse_args(argv)
    for flag in ("duration", "tol"):
        if not math.isfinite(v := getattr(args, flag)) or v <= 0.0:
            ap.error(f"--{flag} must be finite and > 0, got {v!r}")

    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = args.stage_dir or Path(tmp)
        files, m = stage_bundle(
            args.artifacts_dir,
            None if args.no_media else args.media_dir,
            stage_dir,
            args.repo_id,
            duration_s=args.duration,
            tol=args.tol,
        )
        print("staged files:", ", ".join(files))
        print(f"onnx_parity_err: {m['onnx_parity_err']:.3e}")
        print(f"gated: {m['gated_passed']}/{m['gated_total']}")
        print(f"stress: {m['stress_passed']}/{m['stress_total']}")
        if args.dry_run:
            print(f"dry run: not uploading to {args.repo_id}")
            return 0
        print(f"published: {_upload_folder(stage_dir, args.repo_id, args.commit_message)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
