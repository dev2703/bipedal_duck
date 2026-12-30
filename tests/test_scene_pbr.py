# SPDX-License-Identifier: Apache-2.0
"""PBR studio scene: physics invariance, presets/hot-swap, scene flags and ``render_scene``.

Hermetic: CAD inputs come from ``tests/fixtures/mass_props.json`` copied into a ``tmp_path``
project with numpy-written box STLs (``cad/out/`` is gitignored). Real Filament never runs here;
classic OpenGL tests skip without an offscreen GL context.
"""

import functools
import json
import math
import shutil
import struct
import subprocess
import sys
import zlib
from itertools import permutations, product
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rl.eval_sim2sim import STRESS_PUSH_S
from scripts import render_scene as rs
from sim.cad_payload import build_cad_model
from sim.duck import build_model, standing_targets
from sim.hal import SimHAL
from sim.head_ai import build_head_model
from sim.scene_pbr import PRESETS, apply_pbr_scene, configure_scene_flags, set_lighting

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "tests/fixtures/mass_props.json"
POLICY = REPO_ROOT / "rl/artifacts/policy_weights.json"
PART_NAMES = ("torso_base", "torso_edge", "head")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
PHYSICS_PREFIXES = ("body_", "jnt_", "dof_", "actuator_", "geom_")
VISUAL_ONLY = frozenset({"geom_matid", "geom_rgba"})
STUDIO_LIGHTS = ("pbr_key", "pbr_fill", "pbr_rim")
_QUADS = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))


def _write_box_stl(path: Path, lo: tuple, hi: tuple) -> None:
    """Binary STL of an outward-wound axis-aligned box (vertex bit i -> axis i at ``hi``)."""
    bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
    corners = np.asarray(lo) + bits * (np.asarray(hi) - np.asarray(lo))
    tris = corners[[t for a, b, c, d in _QUADS for t in ((a, b, c), (a, c, d))]]
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["v"] = tris
    path.write_bytes(b"\0" * 80 + np.array(len(tris), "<u4").tobytes() + rec.tobytes())


@pytest.fixture(scope="module")
def props(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``<tmp>/cad/out/mass_props.json`` plus a box STL per part beside it."""
    out = tmp_path_factory.mktemp("proj") / "cad/out"
    out.mkdir(parents=True)
    path = out / "mass_props.json"
    path.write_text(FIXTURE.read_text())
    assert set(PART_NAMES) <= set(json.loads(path.read_text())["parts"])
    for name in PART_NAMES:
        _write_box_stl(out / f"{name}.stl", (-0.01, -0.01, -0.01), (0.02, 0.01, 0.03))
    return path


def _build(kind: str, props: Path, hook=None) -> mujoco.MjModel:
    if kind == "duck":
        return build_model("position", spec_hook=hook)
    if kind == "cad":
        return build_cad_model(
            "position", "edge", shells=True, mass_props_path=props, require_shells=True,
            spec_hook=hook,
        )
    return build_head_model(mg90s_est=True, spec_hook=hook)


def _pbr(preset: str):
    return functools.partial(apply_pbr_scene, preset=preset)


def _require_gl() -> None:
    try:
        with mujoco.Renderer(build_model("position"), 8, 8):
            pass
    except Exception as exc:  # headless runner without an offscreen GL backend
        pytest.skip(f"offscreen GL unavailable: {exc!r}")


@pytest.fixture
def cad_props(monkeypatch: pytest.MonkeyPatch, props: Path) -> None:
    """Point ``render_scene`` at the hermetic CAD project instead of the gitignored cad/out."""
    monkeypatch.setattr(
        rs, "build_cad_model", functools.partial(build_cad_model, mass_props_path=props)
    )


# --- physics invariance --------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["duck", "cad", "head"])
def test_pbr_leaves_physics_untouched(kind: str, props: Path) -> None:
    plain, pbr = _build(kind, props), _build(kind, props, apply_pbr_scene)
    for size in ("ngeom", "nbody", "njnt", "nq", "nv", "nu", "nmesh"):
        assert getattr(plain, size) == getattr(pbr, size), size

    checked = []
    for field in dir(plain):
        value = getattr(plain, field)
        if field.startswith(PHYSICS_PREFIXES) and isinstance(value, np.ndarray):
            if field not in VISUAL_ONLY:
                assert np.array_equal(value, getattr(pbr, field)), field
            checked.append(field)
    assert {"body_mass", "body_inertia", "jnt_range", "dof_armature", "actuator_gainprm",
            "geom_size", "geom_contype", "geom_friction"} <= set(checked)
    for i in range(plain.ngeom):
        assert plain.geom(i).name == pbr.geom(i).name
    for i in range(plain.nu):
        assert plain.actuator(i).name == pbr.actuator(i).name

    restyled = {
        pbr.geom(i).name
        for i in np.flatnonzero((plain.geom_rgba != pbr.geom_rgba).any(axis=1))
    }
    assert restyled == ({"head_shell", "torso_edge_shell"} if kind == "cad" else set())
    if kind == "cad":  # the tmp box STLs, never the gitignored repo cad/out meshes
        assert [pbr.mesh_vertnum[pbr.mesh(n).id] for n in restyled] == [8, 8]
    rematerialised = np.flatnonzero(plain.geom_matid != pbr.geom_matid)
    assert rematerialised.size > 0
    assert (pbr.geom_type[rematerialised] == mujoco.mjtGeom.mjGEOM_MESH).all()
    floor = pbr.geom("floor").id
    assert pbr.geom_matid[floor] == pbr.material("groundplane").id


def test_gaze_target_stays_red_for_detect_centroid(props: Path) -> None:
    plain, pbr = _build("head", props), _build("head", props, apply_pbr_scene)
    gaze = np.flatnonzero(plain.geom_bodyid == plain.body("gaze_target").id)
    assert gaze.size > 0
    assert np.array_equal(plain.geom_rgba[gaze], pbr.geom_rgba[gaze])
    assert np.array_equal(plain.geom_matid[gaze], pbr.geom_matid[gaze])
    rgb = pbr.geom_rgba[gaze, :3]
    assert (rgb[:, 0] > rgb[:, 1:].max(axis=1)).all()


def test_pbr_rollout_is_bitwise_identical() -> None:
    def rollout(model: mujoco.MjModel) -> np.ndarray:
        hal = SimHAL(model)
        traj = []
        for i in range(500):
            hal.step(standing_targets(i * hal.dt))
            traj.append(hal.data.qpos.copy())
        assert not hal.sim_warnings()
        return np.asarray(traj)

    plain = rollout(build_model("position"))
    pbr = rollout(build_model("position", spec_hook=apply_pbr_scene))
    assert not np.array_equal(plain[0], plain[-1])
    assert np.array_equal(plain, pbr)
    assert np.array_equal(plain[-1], pbr[-1])


# --- presets & hot-swap --------------------------------------------------------------------


def test_presets_compile_with_identical_asset_counts() -> None:
    assert set(PRESETS) == {"omniverse", "dark_lab", "daylight"}
    base = build_model("position")
    counts = set()
    for name in PRESETS:
        model = build_model("position", spec_hook=_pbr(name))
        counts.add((model.nlight, model.nmat, model.ntex))
        assert model.ngeom == base.ngeom
        for light in (*STUDIO_LIGHTS, "pbr_ibl"):
            model.light(light)
    assert counts == {(base.nlight + 3, base.nmat + 7, base.ntex + 1)}


def test_unknown_preset_fails_loudly() -> None:
    with pytest.raises(ValueError, match="Unknown PBR preset"):
        build_model("position", spec_hook=_pbr("studio"))
    model = build_model("position", spec_hook=apply_pbr_scene)
    with pytest.raises(ValueError, match="Unknown PBR preset"):
        set_lighting(model, "studio")


def _lighting_state(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    ids = [model.light(n).id for n in (*STUDIO_LIGHTS, "pbr_ibl")]
    gp = model.material("groundplane").id
    return {
        "light_diffuse": model.light_diffuse[ids].copy(),
        "light_specular": model.light_specular[ids].copy(),
        "light_intensity": model.light_intensity[ids].copy(),
        "light_bulbradius": model.light_bulbradius[ids].copy(),
        "light_castshadow": model.light_castshadow[ids].copy(),
        "light_cutoff": model.light_cutoff[ids].copy(),
        "light_pos": model.light_pos[ids].copy(),
        "light_dir": model.light_dir[ids].copy(),
        "mat_reflectance": model.mat_reflectance.copy(),
        "mat_roughness": model.mat_roughness[gp : gp + 1].copy(),
        "headlight_ambient": model.vis.headlight.ambient.copy(),
        "headlight_diffuse": model.vis.headlight.diffuse.copy(),
        "headlight_specular": model.vis.headlight.specular.copy(),
        "haze": model.vis.rgba.haze.copy(),
    }


@pytest.fixture(scope="module")
def preset_models() -> dict[str, mujoco.MjModel]:
    return {name: build_model("position", spec_hook=_pbr(name)) for name in PRESETS}


@pytest.mark.parametrize("src, dst", list(permutations(PRESETS, 2)))
def test_set_lighting_matches_fresh_compile(
    src: str, dst: str, preset_models: dict[str, mujoco.MjModel]
) -> None:
    model = build_model("position", spec_hook=_pbr(src))
    want = _lighting_state(preset_models[dst])
    before = _lighting_state(model)
    for key in ("light_diffuse", "light_intensity", "mat_reflectance", "headlight_diffuse",
                "haze"):
        assert not np.array_equal(before[key], want[key]), key

    set_lighting(model, dst)
    got = _lighting_state(model)
    for key, value in want.items():
        if key in ("light_pos", "light_dir"):  # the compiler renormalises directions
            np.testing.assert_allclose(got[key], value, atol=1e-9, err_msg=key)
        else:
            assert np.array_equal(got[key], value), key


def test_configure_scene_flags_toggles_each_flag() -> None:
    scene = mujoco.MjvScene(build_model("position", spec_hook=apply_pbr_scene), maxgeom=10)
    flag = mujoco.mjtRndFlag
    for shadows, reflections, haze in product((False, True), repeat=3):
        scene.flags[flag.mjRND_SKYBOX] = 0
        configure_scene_flags(scene, shadows=shadows, reflections=reflections, haze=haze)
        assert scene.flags[flag.mjRND_SHADOW] == shadows
        assert scene.flags[flag.mjRND_REFLECTION] == reflections
        assert scene.flags[flag.mjRND_HAZE] == haze
        assert scene.flags[flag.mjRND_SKYBOX] == 1


# --- scripts.render_scene ------------------------------------------------------------------


def test_import_does_not_load_filament() -> None:
    code = (
        "import sys, scripts.render_scene\n"
        "bad = [m for m in ('mujoco.mjrf', 'mujoco.rendering.filament') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr


def test_stress_pushes_use_eval_duration() -> None:
    assert STRESS_PUSH_S == pytest.approx(0.20)
    assert rs.STRESS_PUSHES and all(p.duration_s == STRESS_PUSH_S for p in rs.STRESS_PUSHES)
    assert rs.PUSH_SCHEDULES["stress"] is rs.STRESS_PUSHES


def _decode_png(blob: bytes) -> np.ndarray:
    """Decode an ``encode_png`` RGB8 PNG (filter byte 0 on every scanline)."""
    assert blob[:8] == PNG_MAGIC and blob[12:16] == b"IHDR"
    width, height, depth, color = struct.unpack(">IIBB", blob[16:26])
    assert (depth, color) == (8, 2)
    idat, pos = b"", 8
    while pos < len(blob):
        (length,), tag = struct.unpack(">I", blob[pos : pos + 4]), blob[pos + 4 : pos + 8]
        if tag == b"IDAT":
            idat += blob[pos + 8 : pos + 8 + length]
        pos += 12 + length
    rows = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(height, 1 + 3 * width)
    assert not rows[:, 0].any()
    return rows[:, 1:].reshape(height, width, 3)


def test_classic_hero_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cad_props: None
) -> None:
    _require_gl()

    def no_probe(*_: object, **__: object) -> None:
        raise AssertionError("classic must never probe Filament")

    monkeypatch.setattr(rs, "probe_filament", no_probe)
    hero = tmp_path / "hero.png"
    out = rs.render_scene(preset="omniverse", hero=hero, video=None, renderer="classic")
    assert out == rs.Summary("classic")
    img = _decode_png(hero.read_bytes())
    assert img.shape == (720, 1280, 3) and img.any() and img.std() > 0


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or not POLICY.is_file(),
    reason="needs ffmpeg on PATH and rl/artifacts/policy_weights.json",
)
def test_classic_showcase_video(tmp_path: Path, cad_props: None) -> None:
    _require_gl()
    video = tmp_path / "showcase.mp4"
    out = rs.render_scene(
        preset="dark_lab", hero=tmp_path / "hero.png", video=video, policy=POLICY,
        seconds=0.2, pushes="none", renderer="classic",
    )
    assert out.renderer == "classic" and out.failures == ()
    assert math.isfinite(out.dist_x_m)
    assert out.peak_pct is None and out.rms_pct is None  # 0.2 s <= RAMP_S: no samples yet
    assert video.read_bytes()[4:8] == b"ftyp"


@pytest.fixture
def no_filament(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rs, "probe_filament", lambda *_, **__: "no GPU (mocked)")


def test_explicit_filament_never_falls_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], no_filament: None, cad_props: None
) -> None:
    hero = tmp_path / "h.png"
    with pytest.raises(rs.RenderError, match=r"Filament renderer unavailable \(no GPU"):
        rs.render_scene(hero=hero, video=None, renderer="filament")
    argv = ["--renderer", "filament", "--no-video", "--hero", str(hero)]
    assert rs.main(argv) == 1
    assert "Filament renderer unavailable" in capsys.readouterr().err
    assert not hero.exists()


def test_auto_falls_back_to_classic_with_warning(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], no_filament: None
) -> None:
    class StubClassic:
        name = "classic"

        def __init__(self, model: mujoco.MjModel) -> None:
            self.model = model

    monkeypatch.setattr(rs, "_ClassicBackend", StubClassic)
    model = build_model("position")
    backend = rs.open_backend(model, "auto")
    assert isinstance(backend, StubClassic) and backend.model is model
    assert "warning: Filament unavailable (no GPU (mocked)); using classic" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"preset": "studio"},
        {"pushes": "gentle"},
        {"renderer": "bogus"},
        {"seconds": 0.0},
        {"seconds": -1.0},
        {"seconds": math.nan},
        {"seconds": math.inf},
    ],
)
def test_render_scene_rejects_bad_inputs(tmp_path: Path, kwargs: dict) -> None:
    hero = tmp_path / "h.png"
    kw = {"renderer": "classic", **kwargs}
    with pytest.raises(ValueError):
        rs.render_scene(hero=hero, video=None, **kw)
    assert not hero.exists()


def test_open_backend_rejects_unknown_renderer() -> None:
    with pytest.raises(ValueError, match="renderer"):
        rs.open_backend(build_model("position"), "bogus")


@pytest.mark.parametrize(
    "extra",
    [["--preset", "studio"], ["--pushes", "gentle"], ["--seconds=0"], ["--seconds=-1"],
     ["--seconds", "nan"], ["--renderer", "vulkan"]],
)
def test_main_rejects_bad_args(tmp_path: Path, extra: list[str]) -> None:
    hero = tmp_path / "h.png"
    with pytest.raises(SystemExit) as exc:
        rs.main(["--no-video", "--hero", str(hero), *extra])
    assert exc.value.code == 2
    assert not hero.exists()
