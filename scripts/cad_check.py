# SPDX-License-Identifier: Apache-2.0
"""CAD verification gate: exits 0 iff every STL, mass, rollout and licence check passes.

    python -m scripts.cad_check [--mass-props cad/out/mass_props.json]

Gates (ADR-0001 Decision 3 / Slice 3):
  1. STL: watertight, volume > 0, consistent winding, printed_g == volume x PLA density.
  2. Wall: minimum inward-ray thickness over 20000 surface samples >= 1.2 mm (and the declared
     ``min_wall_mm`` is >= 1.2 and not thicker than measured).
  3. Keep-outs: ``keepouts`` boxes are regions the printed part must not occupy: no solid inside
     them and >= 0.5 mm clearance from the mesh surface.
  4. Fit: the printed STL surface and every non-printed BOM box keep >= 0.5 mm from ALL ODM
     collision meshes of the parent body (no outer-shell exclusion, no containment); torso bays
     also lie inside the trunk interior. ``head_cam`` sees +-30 deg without touching head.stl.
  5. Mass/CoM: >= 4 Edge ``electronics`` BOM entries (incl. 5v_5a_buck, holdup caps) and the Edge
     bay CoM x <= 0; head assembly <= 80 g.
  6. Shells (exactly 2 per SKU) are visual-only (contype = conaffinity = 0, zero mass).
  7. Standing rollout (Base and Edge + CAD head): <50% peak, <30% RMS, no fall, no
     self-collision, no MuJoCo warning.
  8. Licences: explicit per-path SPDX map for the Slice 3 sources and cad/blender LICENSE files;
     no NC text, no ``.pkl``.
Mesh frame: metres, world axes at the zero pose, origin at the parent body (see sim/cad_payload).
"""

import argparse
import re
import sys
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from trimesh.proximity import closest_point, signed_distance

from cad.params import (
    HEAD_CAM_WORLD_MM,
    MM_TO_M,
    TRUNK_INTERIOR_HI_MM,
    TRUNK_INTERIOR_LO_MM,
)
from sim.cad_payload import MASS_PROPS_PATH, PARTS, build_cad_model, load_mass_props
from sim.duck import build_model
from sim.hal import SimHAL
from sim.rollout import MAX_PEAK_PCT, MAX_RMS_PCT, run_standing_rollout

ROOT = Path(__file__).resolve().parents[1]
N_SAMPLES = 2000
N_WALL_SAMPLES = 20_000
WALL_RAY_OFFSET_M = 1e-5
WALL_DECLARED_TOL_MM = 0.05
MIN_WALL_M = 1.2e-3
MIN_CLEARANCE_M = 0.5e-3
HEAD_TARGET_G = 80.0
HEAD_CAM_M = np.array(HEAD_CAM_WORLD_MM) * MM_TO_M  # head_assembly zero-pose frame
HEAD_CAM_HALF_FOV_DEG = 30.0
BOX_GRID_N = 5
EDGE_ELECTRONICS = ("5v_5a_buck", "holdup_caps_2x3300uF")
ODM_BODIES = ("trunk_assembly", "head_assembly")
PRINTED_G_TOL = 0.02
TRUNK_INTERIOR = np.array([TRUNK_INTERIOR_LO_MM, TRUNK_INTERIOR_HI_MM]) * MM_TO_M
SPDX = re.compile(r"SPDX-License-Identifier:\s*([A-Za-z0-9.\-+]+)")
LICENSE_TITLES = {
    "CERN Open Hardware Licence Version 2 - Permissive": "CERN-OHL-P-2.0",
    "Attribution 4.0 International": "CC-BY-4.0",
}
APACHE_FILES = (
    "sim/duck.py",
    "sim/cad_payload.py",
    "sim/inertia.py",
    "sim/png.py",
    "scripts/render_cad.py",
    "scripts/cad_check.py",
)
EXPECTED_SPDX = {
    **dict.fromkeys(APACHE_FILES, "Apache-2.0"),
    "cad/LICENSE": "CERN-OHL-P-2.0",
    "blender/LICENSE": "CC-BY-4.0",
}
NONCOMMERCIAL = re.compile(r"CC[ _-]?BY[ _-]?NC", re.IGNORECASE)

Result = tuple[bool, str]


def _load_cad(part: dict, props_dir: Path) -> trimesh.Trimesh:
    stl = Path(part["stl"])
    for cand in (props_dir / stl, props_dir / stl.name, ROOT / stl):
        if cand.is_file():
            return trimesh.load_mesh(cand)
    raise FileNotFoundError(f"{stl} not found (run `make cad`)")


def _box_sdf(points: np.ndarray, center: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Signed distance (negative inside) from points to an axis-aligned box."""
    q = np.abs(points - center) - np.asarray(size) / 2.0
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)


def _surface_points(mesh: trimesh.Trimesh) -> np.ndarray:
    samples, _ = trimesh.sample.sample_surface(mesh, N_SAMPLES, seed=0)
    return np.concatenate([mesh.vertices, samples])


def check_mesh(name: str, part: dict, mesh: trimesh.Trimesh, density: float) -> Result:
    """Watertight, positive volume, consistent winding, printed_g consistent with the volume."""
    if not (mesh.is_watertight and mesh.is_winding_consistent):
        return False, (
            f"{name}: watertight={mesh.is_watertight} winding={mesh.is_winding_consistent}"
        )
    if mesh.volume <= 0:
        return False, f"{name}: volume {mesh.volume:.3e} m^3 <= 0 (inverted normals?)"
    grams = mesh.volume * 1e6 * density
    if abs(grams - part["printed_g"]) > PRINTED_G_TOL * grams:
        return False, f"{name}: printed_g {part['printed_g']} != mesh {grams:.2f} g"
    return True, f"{name}: watertight, {mesh.volume * 1e6:.2f} cm^3, {grams:.1f} g"


def check_wall(name: str, part: dict, mesh: trimesh.Trimesh) -> Result:
    """Minimum inward-ray wall thickness over surface samples; declared value must agree."""
    pts, face = trimesh.sample.sample_surface(mesh, N_WALL_SAMPLES, seed=0)
    normals = mesh.face_normals[face]
    origins = pts - normals * WALL_RAY_OFFSET_M
    hits, ray_idx, _ = mesh.ray.intersects_location(origins, -normals, multiple_hits=False)
    if len(ray_idx) < 0.95 * N_WALL_SAMPLES:
        return False, (
            f"{name}: only {len(ray_idx)}/{N_WALL_SAMPLES} wall rays hit (mesh not closed?)"
        )
    d = np.linalg.norm(hits - origins[ray_idx], axis=1) + WALL_RAY_OFFSET_M
    measured_mm, declared_mm = float(d.min()) * 1e3, float(part["min_wall_mm"])
    ok = (
        d.min() >= MIN_WALL_M
        and declared_mm >= MIN_WALL_M * 1e3
        and declared_mm <= measured_mm + WALL_DECLARED_TOL_MM
    )
    return ok, (
        f"{name}: min wall {measured_mm:.2f} mm (>= {MIN_WALL_M * 1e3:.1f}), "
        f"declared {declared_mm} mm"
    )


def check_keepouts(name: str, part: dict, mesh: trimesh.Trimesh) -> Result:
    """No solid inside any keep-out box and >= 0.5 mm clearance between surface and box."""
    pts = _surface_points(mesh)
    worst, worst_name = np.inf, "-"
    for ko in part["keepouts"]:
        center, size = np.asarray(ko["center_m"]), np.asarray(ko["size_m"])
        axes = [np.linspace(-0.5, 0.5, 7) * s for s in size]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3) + center
        if (signed_distance(mesh, grid) > 0).any():
            return False, f"{name}: solid intersects keepout {ko['name']!r}"
        clearance = float(_box_sdf(pts, center, size).min())
        if clearance < worst:
            worst, worst_name = clearance, ko["name"]
    ok = worst >= MIN_CLEARANCE_M
    return ok, f"{name}: min keepout clearance {worst * 1e3:.2f} mm ({worst_name}), " \
        f"{len(part['keepouts'])} keepouts"


def _odm_meshes() -> dict[str, list[tuple[str, trimesh.Trimesh]]]:
    """Every ODM mesh geom per assembly body, in that body's zero-pose frame (origin at body).

    Only visual shells (``contype == conaffinity == 0`` or a ``_shell`` name) are excluded.
    """
    model = build_model("position")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    out: dict[str, list[tuple[str, trimesh.Trimesh]]] = {}
    for body in ODM_BODIES:
        bid = model.body(body).id
        origin = data.xpos[bid]
        out[body] = []
        for g in np.flatnonzero(
            (model.geom_bodyid == bid) & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        ):
            mid = model.geom_dataid[g]
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid)
            if name.endswith("_shell") or (
                model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
            ):
                continue
            v0, f0 = model.mesh_vertadr[mid], model.mesh_faceadr[mid]
            verts = model.mesh_vert[v0 : v0 + model.mesh_vertnum[mid]]
            world = verts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] - origin
            faces = model.mesh_face[f0 : f0 + model.mesh_facenum[mid]]
            out[body].append((name, trimesh.Trimesh(world, faces, process=False)))
    return out


def _box_points(center: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Grid over a box's faces and interior (``BOX_GRID_N`` per axis)."""
    axes = [np.linspace(-0.5, 0.5, BOX_GRID_N) * s for s in size]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3) + center


def _clearance_to_odm(pts: np.ndarray, odm: trimesh.Trimesh) -> float:
    """Smallest distance from ``pts`` to the ODM surface; negative if any point is inside it."""
    lo, hi = odm.bounds
    near = pts[((pts > lo - MIN_CLEARANCE_M) & (pts < hi + MIN_CLEARANCE_M)).all(axis=1)]
    if not len(near):
        return np.inf
    d = closest_point(odm, near)[1]
    if odm.is_watertight:
        d = np.where(signed_distance(odm, near) > 0, -d, d)
    return float(d.min())


def check_fit(name: str, part: dict, mesh: trimesh.Trimesh, odms: list) -> Result:
    """Printed STL and every non-printed BOM box clear ALL ODM meshes of the parent by >= 0.5 mm."""
    lo, hi = mesh.bounds
    if name.startswith("torso") and (
        (lo < TRUNK_INTERIOR[0]).any() or (hi > TRUNK_INTERIOR[1]).any()
    ):
        return False, f"{name}: bounds {np.round(lo, 4)}..{np.round(hi, 4)} outside trunk interior"
    boxes = [
        (f"bom:{b['name']}", np.asarray(b["center_m"]), np.asarray(b["size_m"]))
        for b in part["bom"]
        if not b["printed"]
    ]
    bay_pts = _surface_points(mesh)
    worst, worst_name = np.inf, "-"
    for odm_name, odm in odms:
        d = _clearance_to_odm(bay_pts, odm)
        vert = odm.vertices
        near = (vert > lo - MIN_CLEARANCE_M).all(1) & (vert < hi + MIN_CLEARANCE_M).all(1)
        if near.any():  # ODM geometry buried inside the printed solid
            d = min(d, float(-signed_distance(mesh, vert[near]).max()))
        if d < worst:
            worst, worst_name = d, f"{odm_name} vs printed"
        for box_name, center, size in boxes:
            d = _clearance_to_odm(_box_points(center, size), odm)
            odm_in_box = _box_sdf(odm.vertices, center, size).min()
            d = min(d, float(odm_in_box))
            if d < worst:
                worst, worst_name = d, f"{odm_name} vs {box_name}"
    ok = worst >= MIN_CLEARANCE_M
    detail = (
        f"all {len(odms)} ODM meshes > 0.5 mm from printed part and {len(boxes)} BOM boxes"
        if ok
        else f"{worst_name} at {worst * 1e3:.2f} mm"
    )
    return ok, f"{name}: {detail}"


def check_head_cam(mesh: trimesh.Trimesh) -> Result:
    """Rays within +-30 deg yaw/pitch of +x from ``head_cam`` must not hit head.stl."""
    ang = np.radians(np.linspace(-HEAD_CAM_HALF_FOV_DEG, HEAD_CAM_HALF_FOV_DEG, 13))
    yaw, pitch = np.meshgrid(ang, ang)
    dirs = np.stack(
        [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], -1
    ).reshape(-1, 3)
    hit = mesh.ray.intersects_any(np.tile(HEAD_CAM_M, (len(dirs), 1)), dirs)
    return not hit.any(), (
        f"head: {int(hit.sum())}/{len(dirs)} rays within +-{HEAD_CAM_HALF_FOV_DEG:.0f} deg blocked"
    )


def check_mass(props: dict) -> list[tuple[str, Result]]:
    """Edge electronics / trunk CoM x <= 0 and the head mass budget."""
    edge, head = props["parts"]["torso_edge"], props["parts"]["head"]
    elec = [b for b in edge["bom"] if b["group"] == "electronics"]
    names = {b["name"] for b in elec}
    missing = [n for n in EDGE_ELECTRONICS if n not in names]
    if len(elec) < 4 or missing:
        return [
            (
                "edge electronics CoM",
                (False, f"{len(elec)} electronics entries (need >= 4), missing {missing}"),
            )
        ]
    mass = np.array([b["mass_g"] for b in elec])
    com_x = float(mass @ np.array([b["center_m"][0] for b in elec]) / mass.sum())
    bay_x = float(edge["com_m"][0])
    head_g = head["mass_kg"] * 1e3
    return [
        (
            "edge electronics CoM x <= 0",
            (com_x <= 0.0, f"x = {com_x * 1e3:+.1f} mm ({len(elec)} parts)"),
        ),
        (
            "edge trunk CoM x <= 0",
            (bay_x <= 0.0, f"x = {bay_x * 1e3:+.1f} mm, {edge['mass_kg'] * 1e3:.1f} g"),
        ),
        ("head mass <= 80 g", (head_g <= HEAD_TARGET_G, f"{head_g:.1f} g")),
    ]


def check_rollout(sku: str, props_path: Path) -> Result:
    """Standing rollout with the CAD payloads and visual shells; shells must be inert."""
    model = build_cad_model(
        "position", sku, mass_props_path=props_path, shells=True, require_shells=True
    )
    bare = build_cad_model("position", sku, mass_props_path=props_path, shells=False)
    shells = [
        g for g in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").endswith("_shell")
    ]
    inert = len(shells) == 2 and all(
        model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0 for g in shells
    )
    inert = inert and abs(model.body_mass.sum() - bare.body_mass.sum()) < 1e-9
    res = run_standing_rollout(SimHAL(model))
    ok = res.passed and inert
    return ok, (
        f"{sku}+head: peak {res.peak_pct:.1f}% ({res.peak_joint}) < {MAX_PEAK_PCT:.0f}, "
        f"RMS {res.rms_pct:.1f}% ({res.rms_joint}) < {MAX_RMS_PCT:.0f}, fell={res.fell} "
        f"self_col={res.self_col} warned={res.warned}, {len(shells)} visual shells inert={inert}"
    )


def _spdx_of(path: Path) -> str | None:
    head = "\n".join(path.read_text(errors="ignore").splitlines()[:5])
    if m := SPDX.search(head):
        return m.group(1)
    return next((ident for title, ident in LICENSE_TITLES.items() if title in head), None)


def check_licenses(root: Path) -> Result:
    """Per-path SPDX map (Slice 3 sources + cad/blender LICENSE); no NC licences, no pickles."""
    expected = dict(EXPECTED_SPDX)
    for sub in ("cad", "blender"):
        for p in sorted((root / sub).glob("*.py")):
            if p.stat().st_size > 0:  # empty files carry nothing to license
                expected[p.relative_to(root).as_posix()] = "Apache-2.0"
    bad = []
    for rel, want in expected.items():
        path = root / rel
        got = _spdx_of(path) if path.is_file() else None
        if got != want:
            bad.append(f"{rel}: {got or 'missing/no SPDX'} != {want}")
        elif NONCOMMERCIAL.search(path.read_text(errors="ignore")):
            bad.append(f"{rel}: non-commercial licence text")
    pickles = [
        p.relative_to(root)
        for sub in ("cad", "blender", "sim", "scripts", "rl", "third_party")
        for p in (root / sub).rglob("*.pkl")
    ]
    bad += [f"{p}: .pkl binary (clean-room)" for p in pickles]
    return not bad, "; ".join(bad) if bad else f"{len(expected)} files match SPDX map, no NC/.pkl"


def run(props_path: Path) -> list[tuple[str, Result]]:
    """Run every gate and return (name, (ok, detail)) rows."""
    props = load_mass_props(props_path)
    rows: list[tuple[str, Result]] = [("mass_props schema 1", (True, str(props_path)))]
    odms = _odm_meshes()
    for name in PARTS:
        part = props["parts"][name]
        try:
            mesh = _load_cad(part, props_path.parent)
        except FileNotFoundError as exc:
            rows += [(f"{name} STL", (False, str(exc)))]
            continue
        rows += [
            (f"{name} mesh", _guard(check_mesh, name, part, mesh, props["pla_density_g_cm3"])),
            (f"{name} wall thickness", _guard(check_wall, name, part, mesh)),
            (f"{name} keepouts", _guard(check_keepouts, name, part, mesh)),
            (f"{name} ODM fit", _guard(check_fit, name, part, mesh, odms[part["parent"]])),
        ]
        if name == "head":
            rows.append(("head_cam sightline", _guard(check_head_cam, mesh)))
    rows += check_mass(props)
    for sku in ("base", "edge"):
        rows.append((f"rollout {sku}", _guard(check_rollout, sku, props_path)))
    rows.append(("licences / clean-room", check_licenses(ROOT)))
    return rows


def _guard(fn: Callable[..., Result], *args: object) -> Result:
    try:
        return fn(*args)
    except Exception as exc:  # a gate that cannot run is a failed gate
        return False, f"{type(exc).__name__}: {exc}"


def main(argv: list[str] | None = None) -> int:
    """Print the gate table and return 0 iff every gate passes."""
    parser = argparse.ArgumentParser(prog="python -m scripts.cad_check")
    parser.add_argument("--mass-props", type=Path, default=MASS_PROPS_PATH)
    args = parser.parse_args(argv)
    try:
        rows = run(args.mass_props)
    except (FileNotFoundError, ValueError) as exc:
        print(f"FAIL mass_props: {exc}", file=sys.stderr)
        return 1
    width = max(len(n) for n, _ in rows)
    for name, (ok, detail) in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
    failed = [n for n, (ok, _) in rows if not ok]
    summary = f"\n{len(rows) - len(failed)}/{len(rows)} gates passed"
    print(summary + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
