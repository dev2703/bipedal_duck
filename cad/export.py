# SPDX-License-Identifier: Apache-2.0
"""Export clean-room STL/STEP CAD parts and compute schema-1 composite mass properties.

    python -m cad.export [--out-dir cad/out]

Exports ``torso_base``, ``torso_edge``, and ``head`` in world zero-pose metres relative to their
parent body origins (``trunk_assembly`` / ``head_assembly``) and writes ``mass_props.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import trimesh

from cad.params import (
    MM_TO_M,
    PLA_DENSITY_G_CM3,
    PLA_DENSITY_KG_M3,
    ComponentSpec,
    KeepoutBox,
    head_bom,
    head_keepouts,
    torso_bom,
    torso_keepouts,
)
from sim.inertia import box_inertia, parallel_axis

if TYPE_CHECKING:
    import build123d as bd

DEFAULT_OUT_DIR = Path("cad/out")
WALL_RAY_SAMPLES = 20_000
WALL_RAY_OFFSET_M = 1e-5


def measure_min_wall_mm(
    mesh: trimesh.Trimesh,
    seed: int = 0,
    n: int = WALL_RAY_SAMPLES,
    *,
    include_offset: bool = True,
) -> float:
    """Measure minimum inward-ray wall thickness across ``n`` surface points (mm)."""
    pts, face = trimesh.sample.sample_surface(mesh, n, seed=seed)
    normals = mesh.face_normals[face]
    origins = pts - normals * WALL_RAY_OFFSET_M
    hits, ray_idx, _ = mesh.ray.intersects_location(origins, -normals, multiple_hits=False)
    if len(ray_idx) < 0.95 * n:
        raise RuntimeError(f"Wall raycast hit only {len(ray_idx)}/{n} rays (mesh not closed?)")
    dists_m = np.linalg.norm(hits - origins[ray_idx], axis=1)
    if include_offset:
        dists_m = dists_m + WALL_RAY_OFFSET_M
    return float(dists_m.min()) * 1e3


def _composite_mass_props(
    mesh: trimesh.Trimesh,
    bom: list[ComponentSpec],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Combine printed trimesh solid with non-printed BOM boxes via the parallel-axis theorem."""
    printed_item = next(item for item in bom if item.printed)
    printed_kg = round(printed_item.mass_g, 4) * 1e-3
    components: list[tuple[float, np.ndarray, np.ndarray]] = [
        (
            printed_kg,
            np.asarray(mesh.center_mass, dtype=float),
            np.asarray(mesh.moment_inertia, dtype=float) * PLA_DENSITY_KG_M3,
        )
    ]
    for item in bom:
        if not item.printed:
            m_kg = round(item.mass_g, 4) * 1e-3
            components.append(
                (m_kg, np.asarray(item.center_m, dtype=float), box_inertia(m_kg, item.size_m))
            )

    total_kg = sum(m for m, _, _ in components)
    com_m = sum(m * c for m, c, _ in components) / total_kg
    inertia = sum(
        (parallel_axis(i_loc, m, c - com_m) for m, c, i_loc in components),
        start=np.zeros((3, 3), dtype=float),
    )
    return total_kg, com_m, 0.5 * (inertia + inertia.T)


def _export_part(
    name: str,
    parent: str,
    solid_mm: bd.Part,
    bom_fn,
    keepouts: list[KeepoutBox],
    out_dir: Path,
) -> dict:
    """Export STL (metres) + STEP (mm) and return schema-1 part metadata."""
    import build123d as bd

    stl_path, step_path = out_dir / f"{name}.stl", out_dir / f"{name}.step"
    bd.export_stl(solid_mm.scale(MM_TO_M), str(stl_path), tolerance=1e-5, angular_tolerance=0.1)
    bd.export_step(solid_mm, str(step_path))

    mesh = trimesh.load_mesh(stl_path)
    if not mesh.is_watertight:
        raise RuntimeError(f"{stl_path} is not watertight")
    printed_g = round(float(mesh.volume) * 1e6 * PLA_DENSITY_G_CM3, 4)
    bom = bom_fn(printed_g)
    total_kg, com_m, inertia = _composite_mass_props(mesh, bom)
    min_wall_mm = measure_min_wall_mm(mesh, include_offset=False)

    bom_dicts = [item.to_dict() for item in bom]
    mass_kg = round(total_kg, 7)
    if abs(mass_kg - sum(b["mass_g"] for b in bom_dicts) / 1000.0) > 1e-9:
        raise RuntimeError(f"{name}: mass_kg {mass_kg} != sum(bom.mass_g)/1000")

    return {
        "parent": parent,
        "mass_kg": mass_kg,
        "com_m": [round(float(v), 9) for v in com_m],
        "inertia_kgm2": [[round(float(x), 10) for x in row] for row in inertia],
        "printed_g": printed_g,
        "bom": bom_dicts,
        "stl": str(stl_path),
        "step": str(step_path),
        "keepouts": [ko.to_dict() for ko in keepouts],
        "min_wall_mm": round(min_wall_mm, 3),
    }


def export_all(out_dir: Path = DEFAULT_OUT_DIR) -> dict:
    """Build and export all Slice 3 CAD parts plus ``mass_props.json``."""
    from cad.sensory_head import PARENT_BODY as HEAD_PARENT
    from cad.sensory_head import build_sensory_head
    from cad.torso_bay import PARENT_BODY as TORSO_PARENT
    from cad.torso_bay import build_torso_bay

    out_dir.mkdir(parents=True, exist_ok=True)
    cradle_solid = build_torso_bay("edge")
    parts = {
        "torso_base": _export_part(
            "torso_base",
            TORSO_PARENT,
            cradle_solid,
            lambda g: torso_bom("base", g),
            torso_keepouts("base"),
            out_dir,
        ),
        "torso_edge": _export_part(
            "torso_edge",
            TORSO_PARENT,
            cradle_solid,
            lambda g: torso_bom("edge", g),
            torso_keepouts("edge"),
            out_dir,
        ),
        "head": _export_part(
            "head",
            HEAD_PARENT,
            build_sensory_head(),
            head_bom,
            head_keepouts(),
            out_dir,
        ),
    }
    props = {"schema_version": 1, "pla_density_g_cm3": PLA_DENSITY_G_CM3, "parts": parts}
    (out_dir / "mass_props.json").write_text(json.dumps(props, indent=2) + "\n")
    return props


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for exporting CAD STLs, STEPs, and ``mass_props.json``."""
    parser = argparse.ArgumentParser(prog="python -m cad.export")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    props = export_all(parser.parse_args(argv).out_dir)
    for name, part in props["parts"].items():
        print(
            f"exported {name}: printed={part['printed_g']:.2f} g, "
            f"total={part['mass_kg'] * 1e3:.2f} g, com_x={part['com_m'][0] * 1e3:+.1f} mm, "
            f"min_wall={part['min_wall_mm']:.2f} mm"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
