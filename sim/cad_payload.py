# SPDX-License-Identifier: Apache-2.0
"""CAD mass properties (``cad/out/mass_props.json``, schema 1) fed back into the MuJoCo model.

Frame contract: every vector/tensor is in WORLD axes at the zero pose (qpos0), metres/kg, with the
origin at the parent body origin (``trunk_assembly`` / ``head_assembly``), matching ``sim.duck``.
STL meshes use the same frame, so a visual shell is rotated by the parent's zero-pose rotation.
"""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np

from sim.duck import build_model, zero_pose_rotations
from sim.inertia import validated_inertia

SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[1]
MASS_PROPS_PATH = REPO_ROOT / "cad/out/mass_props.json"
PARTS = {"torso_base": "trunk_assembly", "torso_edge": "trunk_assembly", "head": "head_assembly"}
PART_KEYS = (
    "parent",
    "mass_kg",
    "com_m",
    "inertia_kgm2",
    "printed_g",
    "bom",
    "stl",
    "step",
    "keepouts",
    "min_wall_mm",
)
BOM_KEYS = ("name", "mass_g", "size_m", "center_m", "est", "printed", "group")
MASS_TOL_KG = 1e-4  # part mass vs BOM sum: 0.1 g
KEEPOUT_KEYS = ("name", "center_m", "size_m")
SHELL_RGBA = (0.93, 0.78, 0.25, 1.0)


def _vec3(value: Any, what: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{what} must be 3 finite numbers")
    return arr


def _positive(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{what} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{what} must be finite and > 0")
    return float(value)


def _nonneg(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    if value < 0:
        raise ValueError(f"{what} must be >= 0")
    return float(value)


def _check_part(name: str, part: Any) -> None:
    if not isinstance(part, dict):
        raise ValueError(f"parts.{name} must be an object")
    missing = [k for k in PART_KEYS if k not in part]
    if missing:
        raise ValueError(f"parts.{name} is missing {missing}")
    if part["parent"] != PARTS[name]:
        raise ValueError(f"parts.{name}.parent must be {PARTS[name]!r}, got {part['parent']!r}")
    _positive(part["mass_kg"], f"parts.{name}.mass_kg")
    _positive(part["min_wall_mm"], f"parts.{name}.min_wall_mm")
    _vec3(part["com_m"], f"parts.{name}.com_m")
    validated_inertia(part["inertia_kgm2"], f"parts.{name}.inertia_kgm2")
    _nonneg(part["printed_g"], f"parts.{name}.printed_g")
    for key in ("stl", "step"):
        if not isinstance(part[key], str) or not part[key]:
            raise ValueError(f"parts.{name}.{key} must be a non-empty path string")
    for key, fields in (("bom", BOM_KEYS), ("keepouts", KEEPOUT_KEYS)):
        if not isinstance(part[key], list):
            raise ValueError(f"parts.{name}.{key} must be a list")
        for i, item in enumerate(part[key]):
            if not isinstance(item, dict) or any(f not in item for f in fields):
                raise ValueError(f"parts.{name}.{key}[{i}] must be an object with {fields}")
            for vec in ("size_m", "center_m"):
                if vec in item:
                    _vec3(item[vec], f"parts.{name}.{key}[{i}].{vec}")
    for i, item in enumerate(part["bom"]):
        if not isinstance(item["printed"], bool) or not isinstance(item["group"], str):
            raise ValueError(f"parts.{name}.bom[{i}] needs printed: bool and group: str")
    bom_g = [
        _nonneg(it["mass_g"], f"parts.{name}.bom[{i}].mass_g") for i, it in enumerate(part["bom"])
    ]
    bom_kg = sum(bom_g) / 1000.0
    if abs(part["mass_kg"] - bom_kg) > MASS_TOL_KG:
        raise ValueError(f"parts.{name}.mass_kg {part['mass_kg']} != BOM sum {bom_kg} kg")


def load_mass_props(path: str | Path = MASS_PROPS_PATH) -> dict:
    """Load and validate a schema-1 ``mass_props.json``; raise ``ValueError`` on any violation."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found (run `make cad` to generate it)")
    props = json.loads(path.read_text())
    if not isinstance(props, dict) or props.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version must be {SCHEMA_VERSION}")
    _positive(props.get("pla_density_g_cm3"), "pla_density_g_cm3")
    parts = props.get("parts")
    if not isinstance(parts, dict) or any(name not in parts for name in PARTS):
        raise ValueError(f"{path}: parts must contain {list(PARTS)}")
    for name in PARTS:
        _check_part(name, parts[name])
    return props


def _resolve_stl(name: str, part: dict, shell_dir: Path, base_dir: Path) -> Path | None:
    """Blender shell if present, else the CAD STL (beside mass_props.json, else repo-relative)."""
    stl = Path(part["stl"])
    shell = Path(shell_dir) / f"{name}_shell.stl"
    for cand in (shell, base_dir / stl, base_dir / stl.name, REPO_ROOT / stl):
        if cand.is_file():
            return cand.resolve()
    return None


def _shell_hook(
    props: dict, names: tuple[str, ...], shell_dir: Path, base_dir: Path, require: bool = False
) -> Callable[[mujoco.MjSpec], None]:
    """Spec hook attaching visual-only, zero-mass mesh geoms for the named parts.

    Missing STLs are skipped unless ``require``, which raises ``FileNotFoundError`` instead.
    """
    meshes = {}
    for name in names:
        found = _resolve_stl(name, props["parts"][name], shell_dir, base_dir)
        if found:
            meshes[name] = found
        elif require:
            raise FileNotFoundError(f"no visual shell/STL for {name} (run `make cad`)")

    def hook(spec: mujoco.MjSpec) -> None:
        parents = sorted({props["parts"][n]["parent"] for n in meshes})
        rots = zero_pose_rotations(spec, parents)
        for name, path in meshes.items():
            parent = props["parts"][name]["parent"]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rots[parent].T.flatten())
            spec.add_mesh(name=f"{name}_shell", file=str(path))
            spec.body(parent).add_geom(
                name=f"{name}_shell",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"{name}_shell",
                contype=0,
                conaffinity=0,
                mass=0,
                quat=quat,
                rgba=SHELL_RGBA,
            )

    return hook


def build_cad_model(
    mode: Literal["motor", "position"] = "position",
    sku: Literal["base", "edge"] = "base",
    *,
    mass_props_path: str | Path = MASS_PROPS_PATH,
    shells: bool = True,
    shell_dir: str | Path | None = None,
    require_shells: bool = False,
) -> mujoco.MjModel:
    """Compile the duck with the CAD torso bay (``sku``) and sensory head mass/CoM/inertia.

    With ``shells`` the STL meshes that exist (Blender shell preferred) are attached as
    visual-only geoms (``contype=conaffinity=0``, zero mass); missing STLs are skipped unless
    ``require_shells`` (then ``FileNotFoundError``). ``shell_dir`` defaults to ``blender/out``
    beside the ``cad/`` folder that holds ``mass_props_path``.
    """
    if sku not in ("base", "edge"):
        raise ValueError(f"Unsupported sku: {sku}")
    mass_props_path = Path(mass_props_path).resolve()
    props = load_mass_props(mass_props_path)
    trunk, head = props["parts"][f"torso_{sku}"], props["parts"]["head"]
    base_dir = mass_props_path.parent
    shell_dir = Path(shell_dir) if shell_dir else base_dir.parent.parent / "blender/out"
    hook = (
        _shell_hook(props, (f"torso_{sku}", "head"), shell_dir, base_dir, require_shells)
        if shells
        else None
    )
    return build_model(
        mode,
        trunk_delta_kg=trunk["mass_kg"],
        head_delta_kg=head["mass_kg"],
        trunk_payload_pos=tuple(trunk["com_m"]),
        head_payload_pos=tuple(head["com_m"]),
        trunk_payload_inertia=trunk["inertia_kgm2"],
        head_payload_inertia=head["inertia_kgm2"],
        spec_hook=hook,
    )
