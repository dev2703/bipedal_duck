# SPDX-License-Identifier: Apache-2.0
"""Studio PBR lighting, procedural grid floor, and material assignments for MuJoCo scenes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import mujoco
import numpy as np

_FLOOR_TEX_SIZE = 1024
_ENV_FACE_SIZE = 64
_FLOOR_NOISE_SEED = 42
_TARGET_AIM_XYZ = (0.0, 0.0, 0.18)

_HEAD_SHELL_RGBA = (0.96, 0.94, 0.89, 1.0)
_TORSO_SHELL_RGBA = (0.95, 0.76, 0.20, 1.0)
DEFAULT_SCENE_FLAGS: Mapping[str, bool] = MappingProxyType(
    {"shadows": True, "reflections": True, "haze": True}
)


@dataclass(frozen=True)
class LightSpec:
    """Declarative specification for a studio light in MjSpec / MjModel."""

    name: str
    light_type: mujoco.mjtLightType | int
    pos: tuple[float, float, float]
    dir: tuple[float, float, float]
    diffuse: tuple[float, float, float]
    specular: tuple[float, float, float]
    intensity: float
    bulbradius: float
    castshadow: bool
    cutoff: float


@dataclass(frozen=True)
class Preset:
    """Complete visual preset for skybox, floor, IBL cubemap, 3-point rig, and haze.

    ``headlight_ambient``, ``headlight_diffuse``, and ``headlight_specular`` tune MuJoCo's classic
    OpenGL camera headlight; Filament PBR relies on ``pbr_ibl`` plus the 3-point ``intensity``
    lights (with ``headlight=False``).
    """

    sky_rgb1: tuple[float, float, float]
    sky_rgb2: tuple[float, float, float]
    floor_base: tuple[float, float, float]
    floor_minor: tuple[float, float, float]
    floor_major: tuple[float, float, float]
    floor_reflectance: float
    floor_roughness: float
    env_top: tuple[float, float, float]
    env_mid: tuple[float, float, float]
    env_bot: tuple[float, float, float]
    env_intensity: float
    key: LightSpec
    fill: LightSpec
    rim: LightSpec
    headlight_ambient: tuple[float, float, float]
    headlight_diffuse: tuple[float, float, float]
    headlight_specular: tuple[float, float, float]
    haze_rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class _MaterialSpec:
    """Surface response parameters for Filament PBR and classic OpenGL."""

    name: str
    metallic: float
    roughness: float
    specular: float
    shininess: float
    reflectance: float = 0.0


# All material optical coefficients are unmeasured appearance estimates (`est.`).
_MATERIALS: tuple[_MaterialSpec, ...] = (
    _MaterialSpec("pbr_body", 0.0, 0.52, 0.25, 0.35),  # est.
    _MaterialSpec("pbr_shell", 0.0, 0.32, 0.45, 0.60),  # est.
    _MaterialSpec("pbr_accent", 0.05, 0.28, 0.55, 0.65),  # est.
    _MaterialSpec("pbr_metal", 0.88, 0.24, 0.90, 0.85),  # est.
    _MaterialSpec("pbr_carbon", 0.10, 0.38, 0.40, 0.55),  # est.
    _MaterialSpec("pbr_rubber", 0.0, 0.88, 0.08, 0.12),  # est.
    _MaterialSpec("pbr_pcb", 0.15, 0.30, 0.50, 0.65),  # est.
)

_METAL_MESHES = frozenset({"drive_palonier", "passive_palonier", "leg_spacer"})
_ACCENT_MESHES = frozenset({"foot_top", "foot_side"})
_PCB_MESHES = frozenset({"bms", "usb_c_charger"})


def _aim_dir(
    pos: tuple[float, float, float],
    target: tuple[float, float, float] = _TARGET_AIM_XYZ,
) -> tuple[float, float, float]:
    """Unit direction vector from ``pos`` to ``target``."""
    dx, dy, dz = target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    return (dx / norm, dy / norm, dz / norm)


_KEY_POS = (1.6, -1.4, 2.4)
_FILL_POS = (-1.8, -1.5, 1.5)
_RIM_POS = (-1.4, 1.9, 2.0)
_DAYLIGHT_KEY_POS = (2.2, -1.6, 3.2)

# All photometric intensities, roughness, reflectance, and softbox radii are `est.`.
PRESETS: Mapping[str, Preset] = MappingProxyType({
    "omniverse": Preset(
        sky_rgb1=(0.86, 0.89, 0.93),
        sky_rgb2=(0.22, 0.25, 0.30),
        floor_base=(0.24, 0.26, 0.30),
        floor_minor=(0.31, 0.34, 0.39),
        floor_major=(0.44, 0.48, 0.55),
        floor_reflectance=0.18,  # est.
        floor_roughness=0.42,  # est.
        env_top=(0.92, 0.94, 0.98),
        env_mid=(0.64, 0.68, 0.75),
        env_bot=(0.18, 0.20, 0.24),
        env_intensity=3.0e4,  # est.
        key=LightSpec(
            name="pbr_key",
            light_type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=_KEY_POS,
            dir=_aim_dir(_KEY_POS),
            diffuse=(1.00, 0.95, 0.88),
            specular=(0.85, 0.82, 0.76),
            intensity=8.5e4,  # est.
            bulbradius=0.22,  # est.
            castshadow=True,
            cutoff=55.0,
        ),
        fill=LightSpec(
            name="pbr_fill",
            light_type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=_FILL_POS,
            dir=_aim_dir(_FILL_POS),
            diffuse=(0.38, 0.46, 0.58),
            specular=(0.25, 0.30, 0.38),
            intensity=3.2e4,  # est.
            bulbradius=0.35,  # est.
            castshadow=False,
            cutoff=65.0,
        ),
        rim=LightSpec(
            name="pbr_rim",
            light_type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=_RIM_POS,
            dir=_aim_dir(_RIM_POS),
            diffuse=(0.82, 0.90, 1.00),
            specular=(0.95, 0.98, 1.00),
            intensity=6.5e4,  # est.
            bulbradius=0.18,  # est.
            castshadow=False,
            cutoff=55.0,
        ),
        headlight_ambient=(0.16, 0.17, 0.19),
        headlight_diffuse=(0.34, 0.35, 0.37),
        headlight_specular=(0.12, 0.12, 0.12),
        haze_rgba=(0.55, 0.58, 0.64, 1.0),
    ),
    "dark_lab": Preset(
        sky_rgb1=(0.14, 0.18, 0.24),
        sky_rgb2=(0.04, 0.05, 0.08),
        floor_base=(0.09, 0.11, 0.14),
        floor_minor=(0.14, 0.19, 0.25),
        floor_major=(0.24, 0.38, 0.48),
        floor_reflectance=0.28,  # est.
        floor_roughness=0.30,  # est.
        env_top=(0.45, 0.56, 0.70),
        env_mid=(0.22, 0.28, 0.36),
        env_bot=(0.06, 0.07, 0.10),
        env_intensity=2.2e4,  # est.
        key=LightSpec(
            name="pbr_key",
            light_type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=_KEY_POS,
            dir=_aim_dir(_KEY_POS),
            diffuse=(0.90, 0.94, 1.00),
            specular=(0.80, 0.86, 0.95),
            intensity=7.0e4,  # est.
            bulbradius=0.20,  # est.
            castshadow=True,
            cutoff=55.0,
        ),
        fill=LightSpec(
            name="pbr_fill",
            light_type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=_FILL_POS,
            dir=_aim_dir(_FILL_POS),
            diffuse=(0.24, 0.32, 0.44),
            specular=(0.18, 0.24, 0.34),
            intensity=2.2e4,  # est.
            bulbradius=0.35,  # est.
            castshadow=False,
            cutoff=65.0,
        ),
        rim=LightSpec(
            name="pbr_rim",
            light_type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=_RIM_POS,
            dir=_aim_dir(_RIM_POS),
            diffuse=(0.55, 0.82, 1.00),
            specular=(0.75, 0.94, 1.00),
            intensity=7.5e4,  # est.
            bulbradius=0.18,  # est.
            castshadow=False,
            cutoff=55.0,
        ),
        headlight_ambient=(0.10, 0.11, 0.14),
        headlight_diffuse=(0.26, 0.28, 0.33),
        headlight_specular=(0.14, 0.16, 0.20),
        haze_rgba=(0.08, 0.10, 0.14, 1.0),
    ),
    "daylight": Preset(
        sky_rgb1=(0.94, 0.96, 0.99),
        sky_rgb2=(0.72, 0.77, 0.83),
        floor_base=(0.74, 0.76, 0.79),
        floor_minor=(0.66, 0.68, 0.72),
        floor_major=(0.52, 0.55, 0.60),
        floor_reflectance=0.12,  # est.
        floor_roughness=0.50,  # est.
        env_top=(0.98, 0.99, 1.00),
        env_mid=(0.82, 0.85, 0.90),
        env_bot=(0.44, 0.46, 0.50),
        env_intensity=3.6e4,  # est.
        key=LightSpec(
            name="pbr_key",
            light_type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=_DAYLIGHT_KEY_POS,
            dir=_aim_dir(_DAYLIGHT_KEY_POS),
            diffuse=(1.00, 0.98, 0.94),
            specular=(0.90, 0.88, 0.84),
            intensity=1.1e5,  # est.
            bulbradius=0.20,  # est.
            castshadow=True,
            cutoff=65.0,
        ),
        fill=LightSpec(
            name="pbr_fill",
            light_type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=_FILL_POS,
            dir=_aim_dir(_FILL_POS),
            diffuse=(0.52, 0.58, 0.68),
            specular=(0.30, 0.34, 0.40),
            intensity=4.5e4,  # est.
            bulbradius=0.35,  # est.
            castshadow=False,
            cutoff=65.0,
        ),
        rim=LightSpec(
            name="pbr_rim",
            light_type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=_RIM_POS,
            dir=_aim_dir(_RIM_POS),
            diffuse=(0.85, 0.88, 0.94),
            specular=(0.80, 0.84, 0.90),
            intensity=5.0e4,  # est.
            bulbradius=0.18,  # est.
            castshadow=False,
            cutoff=55.0,
        ),
        headlight_ambient=(0.24, 0.24, 0.25),
        headlight_diffuse=(0.42, 0.42, 0.42),
        headlight_specular=(0.10, 0.10, 0.10),
        haze_rgba=(0.82, 0.85, 0.90, 1.0),
    ),
})


def _validate_preset(preset: str) -> Preset:
    if preset not in PRESETS:
        raise ValueError(f"Unknown PBR preset: {preset!r}; expected one of {tuple(PRESETS)}")
    return PRESETS[preset]


def _make_floor_texture(p: Preset) -> np.ndarray:
    """Procedural 0.5 m major / 0.125 m minor architectural grid tile (1024x1024 RGB)."""
    size = _FLOOR_TEX_SIZE
    rng = np.random.default_rng(_FLOOR_NOISE_SEED)
    img = np.broadcast_to(np.asarray(p.floor_base, dtype=np.float32), (size, size, 3)).copy()
    # Subtle deterministic surface grain and X-periodic brushing so tiles stay seamless.
    img += rng.normal(0.0, 0.006, (size, size, 1)).astype(np.float32)
    img += rng.normal(0.0, 0.004, (size, 1, 1)).astype(np.float32)

    minor = np.asarray(p.floor_minor, dtype=np.float32)
    for idx in (256, 512, 768):
        img[idx - 1 : idx + 1, :, :] = minor
        img[:, idx - 1 : idx + 1, :] = minor

    major = np.asarray(p.floor_major, dtype=np.float32)
    for sl in (slice(0, 2), slice(size - 2, size)):
        img[sl, :, :] = major
        img[:, sl, :] = major

    return (np.clip(img, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _norm_vec(v: tuple[float, float, float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def _make_env_cubemap(p: Preset) -> np.ndarray:
    """Seamless 6x64x64 stacked cubemap with softbox studio highlights for Filament IBL."""
    s = _ENV_FACE_SIZE
    coords = (np.arange(s, dtype=np.float32) + 0.5) / s * 2.0 - 1.0
    uu, vv = np.meshgrid(coords, coords)
    ones = np.ones_like(uu)

    # MuJoCo stacked cubemap face order: +X, -X, +Y(up), -Y(down), +Z, -Z.
    faces = np.stack([
        np.stack([ones, -vv, -uu], axis=-1),
        np.stack([-ones, -vv, uu], axis=-1),
        np.stack([uu, ones, vv], axis=-1),
        np.stack([uu, -ones, -vv], axis=-1),
        np.stack([uu, -vv, ones], axis=-1),
        np.stack([-uu, -vv, -ones], axis=-1),
    ], axis=0)
    dirs = faces / np.linalg.norm(faces, axis=-1, keepdims=True)
    dy = dirs[..., 1:2]

    top = np.asarray(p.env_top, dtype=np.float32)
    mid = np.asarray(p.env_mid, dtype=np.float32)
    bot = np.asarray(p.env_bot, dtype=np.float32)
    upper = np.clip(dy, 0.0, 1.0)
    lower = np.clip(-dy, 0.0, 1.0)
    rgb = mid * (1.0 - upper - lower) + top * upper + bot * lower

    # Smooth horizon bounce band + three studio softbox lobes (key, cool fill, back rim).
    rgb += 0.12 * mid * np.exp(-((dy - 0.06) / 0.14) ** 2)
    softboxes = (
        (_norm_vec((0.45, 0.80, -0.40)), (1.00, 0.96, 0.90), 16.0, 0.85),  # est.
        (_norm_vec((-0.70, 0.55, -0.45)), (0.82, 0.90, 1.00), 12.0, 0.55),  # est.
        (_norm_vec((-0.40, 0.60, 0.70)), (0.92, 0.96, 1.00), 18.0, 0.70),  # est.
    )
    for box_dir, tint, power, gain in softboxes:
        lobe = np.maximum(0.0, np.sum(dirs * box_dir, axis=-1, keepdims=True)) ** power
        rgb += gain * np.asarray(tint, dtype=np.float32) * lobe

    return (np.clip(rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8).reshape(6 * s, s, 3)


def _apply_light_spec(light: mujoco.MjsLight, cfg: LightSpec) -> None:
    light.name = cfg.name
    light.type = cfg.light_type
    light.pos = list(cfg.pos)
    light.dir = list(cfg.dir)
    light.diffuse = list(cfg.diffuse)
    light.specular = list(cfg.specular)
    light.intensity = cfg.intensity
    light.bulbradius = cfg.bulbradius
    light.castshadow = cfg.castshadow
    light.cutoff = cfg.cutoff


def _classify_geom(geom: mujoco.MjsGeom) -> tuple[str, tuple[float, float, float, float] | None]:
    names = tuple(n for n in (geom.name, geom.meshname) if n)
    if "head_shell" in names:
        return ("pbr_shell", _HEAD_SHELL_RGBA)
    if any(n.startswith("torso_") and n.endswith("_shell") for n in names):
        return ("pbr_accent", _TORSO_SHELL_RGBA)
    if any(n in _METAL_MESHES for n in names):
        return ("pbr_metal", None)
    if any(n.endswith("_sheet") for n in names):
        return ("pbr_carbon", None)
    if "foot_bottom_tpu" in names:
        return ("pbr_rubber", None)
    if any(n in _ACCENT_MESHES for n in names):
        return ("pbr_accent", None)
    if any(n in _PCB_MESHES for n in names):
        return ("pbr_pcb", None)
    return ("pbr_body", None)


def apply_pbr_scene(spec: mujoco.MjSpec, preset: str = "omniverse") -> None:
    """Apply PBR studio skybox, grid floor, cubemap IBL, 3-point lights, and materials in place."""
    p = _validate_preset(preset)

    sky = next((t for t in spec.textures if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX), None)
    if sky is None:
        raise ValueError("Missing skybox texture in MjSpec")
    sky.rgb1 = list(p.sky_rgb1)
    sky.rgb2 = list(p.sky_rgb2)

    ground_tex = spec.texture("groundplane")
    if ground_tex is None:
        raise ValueError("Missing 'groundplane' texture in MjSpec")
    ground_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
    ground_tex.mark = mujoco.mjtMark.mjMARK_NONE
    ground_tex.width = _FLOOR_TEX_SIZE
    ground_tex.height = _FLOOR_TEX_SIZE
    ground_tex.nchannel = 3
    ground_tex.data = _make_floor_texture(p).tobytes()

    ground_mat = spec.material("groundplane")
    if ground_mat is None:
        raise ValueError("Missing 'groundplane' material in MjSpec")
    ground_mat.reflectance = p.floor_reflectance
    ground_mat.roughness = p.floor_roughness
    ground_mat.metallic = 0.0
    ground_mat.texrepeat = [2.0, 2.0]
    ground_mat.texuniform = True
    ground_mat.specular = 0.35  # est.
    ground_mat.shininess = 0.5  # est.
    rgb_role = mujoco.mjtTextureRole.mjTEXROLE_RGB.value
    if ground_mat.textures[rgb_role] != "groundplane":
        tex_roles = list(ground_mat.textures)
        tex_roles[rgb_role] = "groundplane"
        ground_mat.textures = tex_roles

    cube = spec.add_texture(
        name="pbr_env",
        type=mujoco.mjtTexture.mjTEXTURE_CUBE,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_NONE,
        mark=mujoco.mjtMark.mjMARK_NONE,
        width=_ENV_FACE_SIZE,
        height=6 * _ENV_FACE_SIZE,
        nchannel=3,
    )
    cube.data = _make_env_cubemap(p).tobytes()

    spec.worldbody.add_light(
        name="pbr_ibl",
        type=mujoco.mjtLightType.mjLIGHT_IMAGE,
        texture="pbr_env",
        intensity=p.env_intensity,
        castshadow=False,
    )

    for mat in _MATERIALS:
        spec.add_material(
            name=mat.name,
            metallic=mat.metallic,
            roughness=mat.roughness,
            specular=mat.specular,
            shininess=mat.shininess,
            reflectance=mat.reflectance,
        )

    for geom in spec.geoms:
        if geom.type != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mat_name, rgba = _classify_geom(geom)
        geom.material = mat_name
        if rgba is not None:
            geom.rgba = list(rgba)

    if not spec.lights:
        raise ValueError("Missing base light in MjSpec")
    _apply_light_spec(spec.lights[0], p.fill)
    for light_cfg in (p.key, p.rim):
        new_light = spec.worldbody.add_light()
        _apply_light_spec(new_light, light_cfg)

    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.offsamples = 8
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = list(p.headlight_ambient)
    spec.visual.headlight.diffuse = list(p.headlight_diffuse)
    spec.visual.headlight.specular = list(p.headlight_specular)
    spec.visual.rgba.haze = list(p.haze_rgba)


def set_lighting(model: mujoco.MjModel, preset: str) -> None:
    """Retune live scalar lights, floor material, headlight, and haze on a compiled ``MjModel``.

    Targets classic OpenGL viewport hot-swapping: baked skybox, floor grid, and ``pbr_env`` cubemap
    textures require a spec recompile via ``apply_pbr_scene``, and Filament ``ModelScene`` caches
    light scalars at construction.
    """
    p = _validate_preset(preset)

    for cfg in (p.key, p.fill, p.rim):
        lid = model.light(cfg.name).id
        model.light_pos[lid] = cfg.pos
        model.light_dir[lid] = cfg.dir
        model.light_diffuse[lid] = cfg.diffuse
        model.light_specular[lid] = cfg.specular
        model.light_intensity[lid] = cfg.intensity
        model.light_bulbradius[lid] = cfg.bulbradius
        model.light_castshadow[lid] = bool(cfg.castshadow)
        model.light_cutoff[lid] = cfg.cutoff

    ibl_id = model.light("pbr_ibl").id
    model.light_intensity[ibl_id] = p.env_intensity

    gp_id = model.material("groundplane").id
    model.mat_reflectance[gp_id] = p.floor_reflectance
    model.mat_roughness[gp_id] = p.floor_roughness

    model.vis.headlight.ambient[:] = p.headlight_ambient
    model.vis.headlight.diffuse[:] = p.headlight_diffuse
    model.vis.headlight.specular[:] = p.headlight_specular
    model.vis.rgba.haze[:] = p.haze_rgba


def configure_scene_flags(
    scene: mujoco.MjvScene,
    *,
    shadows: bool = True,
    reflections: bool = True,
    haze: bool = True,
) -> None:
    """Set shadow, reflection, skybox, and haze flags on an ``MjvScene``."""
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(bool(shadows))
    scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = int(bool(reflections))
    scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
    scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = int(bool(haze))
