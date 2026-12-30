# SPDX-License-Identifier: Apache-2.0
"""Pure-Python Hugging Face Model Card and metrics JSON builders for RL policies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from rl.spec import ACTION_DIM, OBS_DIM

if TYPE_CHECKING:
    from rl.eval_sim2sim import ScenarioResult

_DEFAULT_LIMITS = (50.0, 30.0)
_TRAIN_LOG_KEYS = (
    "steps",
    "elapsed_s",
    "throughput_sps",
    "num_envs",
    "seed",
    "best_eval_update",
    "profile",
    "resumed",
    "git_sha",
    "wandb_url",
)


def _get(row: Any, field: str) -> Any:
    return row[field] if isinstance(row, Mapping) else getattr(row, field)


def _torque_limits() -> tuple[float, float]:
    """Read torque thresholds from `sim.rollout`, falling back only when MuJoCo is absent."""
    try:
        from sim.rollout import MAX_PEAK_PCT, MAX_RMS_PCT
    except ModuleNotFoundError as exc:
        if exc.name == "mujoco":
            return _DEFAULT_LIMITS
        raise
    return MAX_PEAK_PCT, MAX_RMS_PCT


def format_notes(r: ScenarioResult | Any) -> str:
    """Format scenario failure/gating notes identically to `scripts/rl_lab.py`."""
    max_peak_pct, max_rms_pct = _torque_limits()
    notes = [
        label
        for label, bad in (
            ("fell", _get(r, "fell")),
            ("self-collision", _get(r, "self_col")),
            ("warnings", _get(r, "warned")),
        )
        if bad
    ]
    if _get(r, "peak_pct") >= max_peak_pct:
        notes.append(f"peak@{_get(r, 'peak_joint')}")
    if _get(r, "rms_pct") >= max_rms_pct:
        notes.append(f"rms@{_get(r, 'rms_joint')}")
    if not _get(r, "passed") and not notes:
        notes.append("short of min upright/dist_x")
    if not _get(r, "gating"):
        notes.append("not gated")
    return ", ".join(notes)


def format_text_table(results: Sequence[ScenarioResult | Any]) -> str:
    """Format scenario rows as a plain-text table matching `scripts/rl_lab.py`."""
    lines = [f"{'Scenario':<20} | Pass | Upright(s) | DistX(m) | Peak% | RMS% | Notes"]
    for r in results:
        status = "PASS" if _get(r, "passed") else "FAIL"
        lines.append(
            f"{_get(r, 'name'):<20} | {status:<4} | {_get(r, 'upright_s'):10.2f} | "
            f"{_get(r, 'dist_x_m'):8.3f} | {_get(r, 'peak_pct'):5.1f} | "
            f"{_get(r, 'rms_pct'):4.1f} | {format_notes(r)}"
        )
    return "\n".join(lines)


def format_markdown_table(results: Sequence[ScenarioResult | Any]) -> str:
    """Format every scenario row verbatim as a GitHub-flavored Markdown table."""
    lines = [
        "| Scenario | Pass | Upright (s) | Dist X (m) | Peak % | RMS % | Notes |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        status = "PASS" if _get(r, "passed") else "FAIL"
        notes = r["notes"] if isinstance(r, Mapping) and "notes" in r else format_notes(r)
        lines.append(
            f"| {_get(r, 'name')} | {status} | {_get(r, 'upright_s'):.2f} | "
            f"{_get(r, 'dist_x_m'):.3f} | {_get(r, 'peak_pct'):.1f} | "
            f"{_get(r, 'rms_pct'):.1f} | {notes} |"
        )
    return "\n".join(lines)


def _serialize_row(r: ScenarioResult | Any) -> dict[str, Any]:
    return {
        "name": str(_get(r, "name")),
        "gating": bool(_get(r, "gating")),
        "upright_s": float(_get(r, "upright_s")),
        "dist_x_m": float(_get(r, "dist_x_m")),
        "peak_pct": float(_get(r, "peak_pct")),
        "peak_joint": str(_get(r, "peak_joint")),
        "rms_pct": float(_get(r, "rms_pct")),
        "rms_joint": str(_get(r, "rms_joint")),
        "fell": bool(_get(r, "fell")),
        "self_col": bool(_get(r, "self_col")),
        "warned": bool(_get(r, "warned")),
        "passed": bool(_get(r, "passed")),
        "notes": format_notes(r),
    }


def _dedupe_urls(candidates: Sequence[Any]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if isinstance(candidate, str):
            url = candidate.strip()
            if url and url not in seen:
                seen.add(url)
                urls.append(url)
    return urls


def build_metrics_json(
    gated_rows: Sequence[Any],
    stress_rows: Sequence[Any],
    train_log: Mapping[str, Any],
    parity_err: float,
    git_sha: str,
    repo_id: str,
    *,
    extra_runs: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build the JSON-serializable `metrics.json` payload for a published policy."""
    gated = [_serialize_row(r) for r in gated_rows]
    stress = [_serialize_row(r) for r in stress_rows]
    runs = [dict(r) for r in extra_runs]
    gating_only = [r for r in gated if r["gating"]]
    return {
        "schema_version": 1,
        "repo_id": repo_id,
        "git_sha": git_sha,
        "onnx_parity_err": float(parity_err),
        "gated_passed": sum(1 for r in gating_only if r["passed"]),
        "gated_total": len(gating_only),
        "stress_passed": sum(1 for r in stress if r["passed"]),
        "stress_total": len(stress),
        "gated_rows": gated,
        "stress_rows": stress,
        "train_log_summary": {k: train_log.get(k) for k in _TRAIN_LOG_KEYS},
        "wandb_urls": _dedupe_urls(
            [train_log.get("wandb_url"), *(r.get("wandb_url") for r in runs)]
        ),
        "extra_runs": runs,
    }


def _fmt_int(value: Any) -> str:
    return (
        f"{value:,}"
        if isinstance(value, int) and not isinstance(value, bool)
        else (str(value) if value is not None else "-")
    )


def _fmt_float(value: Any, spec: str = ".1f") -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return format(float(value), spec)
    return "-"


def _render_media_section(*, has_hero: bool, has_video: bool) -> list[str]:
    if not (has_hero or has_video):
        return []
    lines = ["## Media", ""]
    if has_hero:
        lines.append("![Omniverse-style Filament PBR Hero Render](media/hero.png)")
        lines.append("")
    if has_video:
        lines.append('<video controls src="media/showcase.mp4"></video>')
        lines.append("")
        lines.append("[Showcase Video (50 fps H.264)](media/showcase.mp4)")
        lines.append("")
    return lines


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _render_extra_runs(extra_runs: Sequence[Mapping[str, Any]]) -> list[str]:
    if not extra_runs:
        return []
    lines = [
        "### Comparison Runs & Pareto Tradeoff",
        "",
        "| Run ID | Profile | Steps | W&B | Summary |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for run in extra_runs:
        run_id = _md_cell(run.get("run_id") or "-")
        profile = _md_cell(run.get("profile") or "-")
        steps = _fmt_int(run.get("steps"))
        url = run.get("wandb_url")
        wandb_cell = f"[W&B]({url})" if isinstance(url, str) and url.strip() else "-"
        summary = _md_cell(run.get("summary") or "-")
        lines.append(f"| {run_id} | {profile} | {steps} | {wandb_cell} | {summary} |")
    lines.append("")
    return lines


def build_model_card(
    metrics: Mapping[str, Any],
    repo_id: str,
    *,
    has_hero: bool = False,
    has_video: bool = False,
) -> str:
    """Render the Hugging Face Model Card (`README.md`) from `metrics.json`."""
    summary = metrics.get("train_log_summary") or {}
    gated_rows = metrics.get("gated_rows") or ()
    stress_rows = metrics.get("stress_rows") or ()
    extra_runs = metrics.get("extra_runs") or ()
    wandb_urls = metrics.get("wandb_urls") or ()

    gated_passed = metrics.get("gated_passed", 0)
    gated_total = metrics.get("gated_total", 0)
    stress_passed = metrics.get("stress_passed", 0)
    stress_total = metrics.get("stress_total", 0)
    parity_err = metrics.get("onnx_parity_err")
    parity_str = _fmt_float(parity_err, ".3e")
    git_sha = metrics.get("git_sha") or "unknown"

    lines = [
        "---",
        "license: apache-2.0",
        "library_name: onnx",
        "tags:",
        "  - robotics",
        "  - bipedal",
        "  - mujoco",
        "  - reinforcement-learning",
        "  - onnx",
        "  - ppo",
        "---",
        "",
        f"# {repo_id}",
        "",
        (
            "Clean-room Apache-2.0 50 Hz residual PPO ONNX walking policy for **Bipedal Duck** "
            "(Open Duck Mini v2 14-DOF legs/neck plus clean-room sensory head, "
            f"{OBS_DIM}-D portable observation -> {ACTION_DIM}-D leg joint residual targets)."
        ),
        "",
        "> [!WARNING]",
        (
            "> **Pre-SysID Deployment-Path Disclaimer:** Evaluated on MuJoCo Mode B "
            "(`kp=15`, `kv=0.6`, flat `±1.86 N·m` stall `est.`, unmodelled actuator latency, "
            "gear backlash, and speed-torque droop) with `est.` synthetic stress noise, "
            "1-tick delay, and `+100 g` / CAD head payload perturbations. This validates the "
            "ONNX + SimHAL + 50 Hz zero-order-hold deployment path; it is **not** a cross-engine "
            "sim-to-sim transfer proof or a physical hardware guarantee prior to bench SysID."
        ),
        "",
        *_render_media_section(has_hero=has_hero, has_video=has_video),
        f"## Deployment-Path Evaluation (`make rl_eval`: {gated_passed}/{gated_total} gated)",
        "",
        format_markdown_table(gated_rows),
        "",
        f"## Stress Sensitivity (`make rl_stress`: {stress_passed}/{stress_total} report-only)",
        "",
        format_markdown_table(stress_rows),
        "",
        "## Training, Parity & W&B Provenance",
        "",
        f"- **Publisher git SHA:** `{git_sha}`",
        *([f"- **Training git SHA:** `{summary['git_sha']}`"] if summary.get("git_sha") else []),
        f"- **ONNX-vs-NumPy max parity error:** `{parity_str}`",
        f"- **Training run steps:** {_fmt_int(summary.get('steps'))} "
        f"(elapsed {_fmt_float(summary.get('elapsed_s'))} s, "
        f"throughput {_fmt_float(summary.get('throughput_sps'))} sps, "
        f"envs={_fmt_int(summary.get('num_envs'))}, seed={_fmt_int(summary.get('seed'))})",
        (
            "- **Checkpoint metadata:** "
            + ", ".join(
                [
                    f"best_eval_update={_fmt_int(summary.get('best_eval_update'))}",
                    *(
                        [f"profile={summary['profile']}"]
                        if summary.get("profile") is not None
                        else []
                    ),
                    *(
                        [f"resumed={summary['resumed']}"]
                        if summary.get("resumed") is not None
                        else []
                    ),
                ]
            )
        ),
        "",
    ]

    if wandb_urls:
        lines.append("### W&B Runs")
        lines.append("")
        for url in wandb_urls:
            lines.append(f"- {url}")
        lines.append("")

    lines.extend(_render_extra_runs(extra_runs))

    included_files = [
        (
            f"- `policy.onnx` — Exported float32 ONNX actor "
            f"(`{OBS_DIM} -> {ACTION_DIM}` residual leg actions)."
        ),
        "- `policy_weights.json` — Pure-NumPy fallback weights, normalization stats, and manifest.",
        "- `train_log.json` — Training telemetry for the promoted checkpoint.",
        "- `metrics.json` — Machine-readable evaluation, stress, parity, and provenance metrics.",
        "- `README.md` — This model card.",
    ]
    if has_hero:
        included_files.append("- `media/hero.png` — Omniverse-style Filament PBR hero render.")
    if has_video:
        included_files.append("- `media/showcase.mp4` — 50 fps H.264 rollout showcase video.")

    lines.extend(
        [
            "## Included Files & Security",
            "",
            *included_files,
            "",
            (
                "**Security note:** Pickle-based training checkpoints "
                "(`ckpt.pt` / `*.pt` / `*.pkl`) are **never** uploaded to this repository; "
                "only static ONNX and JSON artifacts are published."
            ),
            "",
            "## Usage (`onnxruntime`)",
            "",
            "```python",
            "import numpy as np",
            "import onnxruntime as ort",
            "",
            'sess = ort.InferenceSession("policy.onnx", providers=["CPUExecutionProvider"])',
            "input_name = sess.get_inputs()[0].name",
            f"obs = np.zeros((1, {OBS_DIM}), dtype=np.float32)  # {OBS_DIM}-D portable observation",
            "(raw_action,) = sess.run(None, {input_name: obs})",
            (
                f"action = np.clip(raw_action[0], -1.0, 1.0)  "
                f"# {ACTION_DIM}-D residual target in [-1, 1]"
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)
