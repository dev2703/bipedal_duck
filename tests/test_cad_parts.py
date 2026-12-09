"""Slice 3 CAD parts: build123d geometry, M2.5 hole patterns, STL/STEP export, cad_check parity.

Needs ``--group cad`` (build123d + trimesh); skips cleanly without it. Exports into a tmp dir so
``cad/out/`` is never touched.
"""

import json
from pathlib import Path
from typing import get_args

import numpy as np
import pytest

bd = pytest.importorskip("build123d")
trimesh = pytest.importorskip("trimesh")

from cad import export  # noqa: E402
from cad.params import (  # noqa: E402
    BAY_BASE_Z_MM,
    BAY_PLATE_Z_MM,
    M25_HOLE_DIA_MM,
    MIN_WALL_MM,
    PLA_DENSITY_G_CM3,
    STANDOFF_HEIGHT_MM,
    STANDOFF_OD_MM,
    TORSO_SPECS,
    ComponentGroup,
)
from cad.sensory_head import build_sensory_head  # noqa: E402
from cad.torso_bay import build_torso_bay  # noqa: E402
from scripts import cad_check  # noqa: E402
from sim.cad_payload import load_mass_props  # noqa: E402

PARTS = ("torso_base", "torso_edge", "head")
FIXTURE = Path(__file__).resolve().parent / "fixtures/mass_props.json"
# Datasheet M2.5 patterns, board short axis along X and long axis along Y (trunk frame, mm):
# (board BOM name, hole centroid (x, y), hole spans (x, y), board edge -> hole offsets (-Y, +Y)).
HOLE_PATTERNS = {
    "zero2w": ("pi_zero_2w", (-72.0, 0.0), (23.0, 58.0), (3.5, 3.5)),  # 65 mm board, centered
    "pi5": ("pi5_4gb", (-72.0, -10.0), (49.0, 58.0), (3.5, 23.5)),  # 85 mm board, asymmetric
}
POS_TOL_MM = 0.1
EDGE_ELECTRONICS = {"pi5_4gb", "active_cooler", "5v_5a_buck", "holdup_caps_2x3300uF"}


@pytest.fixture(scope="module")
def solids() -> dict:
    return {
        "torso_base": build_torso_bay("base"),
        "torso_edge": build_torso_bay("edge"),
        "head": build_sensory_head(),
    }


@pytest.fixture(scope="module")
def exported(tmp_path_factory) -> tuple[Path, dict]:
    out = tmp_path_factory.mktemp("cad_out")
    return out, export.export_all(out)


def _cylinders(part, radius: float) -> list:
    faces = part.faces().filter_by(bd.GeomType.CYLINDER)
    return [f for f in faces if abs(f.radius - radius) < 1e-6]


def _xy(face) -> np.ndarray:
    c = face.center(bd.CenterOf.BOUNDING_BOX)
    return np.array([c.X, c.Y])


def test_parts_are_single_valid_solids(solids):
    for name, part in solids.items():
        assert part.is_valid, name
        assert len(part.solids()) == 1, name
        assert part.volume > 0, name


def test_bay_rejects_unknown_sku():
    with pytest.raises(ValueError, match="sku"):
        build_torso_bay("bogus")


@pytest.mark.parametrize("sku", ["base", "edge"])
def test_bay_has_both_m25_patterns(solids, sku):
    """Measured from build123d cylinder faces: centered Zero 2W 58x23 and asymmetric Pi 5 58x49."""
    part = solids[f"torso_{sku}"]
    holes = np.array([_xy(f) for f in _cylinders(part, M25_HOLE_DIA_MM / 2.0)])
    bosses = np.array([_xy(f) for f in _cylinders(part, STANDOFF_OD_MM / 2.0)])
    assert len(holes) == len(bosses) == 8
    # Every boss is coaxial with exactly one hole.
    dist = np.linalg.norm(holes[:, None, :] - bosses[None, :, :], axis=2)
    near = dist < POS_TOL_MM
    assert (near.sum(axis=0) == 1).all() and (near.sum(axis=1) == 1).all()

    specs = {s.name: s for sku_specs in TORSO_SPECS.values() for s in sku_specs}
    matched = 0
    for board, centroid, spans, edge_offsets in HOLE_PATTERNS.values():
        pts = holes[np.abs(np.abs(holes[:, 0] - centroid[0]) - spans[0] / 2.0) < POS_TOL_MM]
        assert len(pts) == 4, (board, holes)
        assert len(np.unique(pts.round(1), axis=0)) == 4
        np.testing.assert_allclose(pts.mean(axis=0), centroid, atol=POS_TOL_MM)
        np.testing.assert_allclose(np.ptp(pts, axis=0), spans, atol=POS_TOL_MM)
        # Board edges along Y from the BOM board box (center/size in metres).
        y_mm, len_y_mm = specs[board].center_m[1] * 1e3, specs[board].size_m[1] * 1e3
        lo_edge, hi_edge = y_mm - len_y_mm / 2.0, y_mm + len_y_mm / 2.0
        got = (pts[:, 1].min() - lo_edge, hi_edge - pts[:, 1].max())
        np.testing.assert_allclose(got, edge_offsets, atol=POS_TOL_MM)
        matched += len(pts)
    assert matched == 8

    # Holes pass through plate + standoff (bottom of plate to top of standoff).
    z_top = BAY_BASE_Z_MM + BAY_PLATE_Z_MM + STANDOFF_HEIGHT_MM
    for f in _cylinders(part, M25_HOLE_DIA_MM / 2.0):
        bb = f.bounding_box()
        assert bb.min.Z == pytest.approx(BAY_BASE_Z_MM, abs=POS_TOL_MM)
        assert bb.max.Z == pytest.approx(z_top, abs=POS_TOL_MM)


def test_m25_clearance_and_boss_wall():
    assert 2.5 < M25_HOLE_DIA_MM <= 2.9  # ISO 273 M2.5 clearance (fine 2.7 .. medium 2.9)
    assert (STANDOFF_OD_MM - M25_HOLE_DIA_MM) / 2.0 >= MIN_WALL_MM


def test_export_writes_into_out_dir(exported):
    out, props = exported
    for name in PARTS:
        part = props["parts"][name]
        assert Path(part["stl"]) == out / f"{name}.stl"
        assert Path(part["step"]) == out / f"{name}.step"
    assert (out / "mass_props.json").is_file()


def test_stl_meshes_match_solids(exported, solids):
    out, _ = exported
    for name in PARTS:
        mesh = trimesh.load_mesh(out / f"{name}.stl")
        assert mesh.is_watertight and mesh.is_winding_consistent, name
        assert mesh.volume > 0, name
        solid_m3 = solids[name].volume * 1e-9
        assert mesh.volume == pytest.approx(solid_m3, rel=0.01), name


def test_step_files_roundtrip(exported, solids):
    out, _ = exported
    for name in PARTS:
        step = out / f"{name}.step"
        assert step.is_file() and step.stat().st_size > 0, name
        assert bd.import_step(step).volume == pytest.approx(solids[name].volume, rel=1e-3), name


def test_mass_props_schema_and_physics(exported, solids):
    out, _ = exported
    props = load_mass_props(out / "mass_props.json")  # raises on any schema-1 violation
    assert props["schema_version"] == 1
    assert props["pla_density_g_cm3"] == PLA_DENSITY_G_CM3
    for name in PARTS:
        part = props["parts"][name]
        mesh = trimesh.load_mesh(out / f"{name}.stl")
        assert part["printed_g"] == pytest.approx(mesh.volume * 1e6 * 1.24, abs=1e-3), name
        solid_g = solids[name].volume * 1e-3 * 1.24
        assert part["printed_g"] == pytest.approx(solid_g, rel=0.01), name
        assert part["mass_kg"] * 1e3 == pytest.approx(
            sum(b["mass_g"] for b in part["bom"]), abs=1e-2
        ), name

        inertia = np.asarray(part["inertia_kgm2"])
        assert inertia.shape == (3, 3)
        np.testing.assert_allclose(inertia, inertia.T, rtol=0, atol=1e-12)
        i1, i2, i3 = np.linalg.eigvalsh(inertia)
        assert i1 > 0, name
        assert i1 + i2 >= i3 - 1e-12, name


def test_physical_budgets(exported):
    _, props = exported
    head, edge = props["parts"]["head"], props["parts"]["torso_edge"]
    assert head["mass_kg"] * 1e3 <= 80.0
    assert edge["com_m"][0] <= 0.0

    elec = [b for b in edge["bom"] if b["group"] == "electronics"]
    assert {b["name"] for b in elec} == EDGE_ELECTRONICS
    mass = np.array([b["mass_g"] for b in elec])
    com_x = mass @ np.array([b["center_m"][0] for b in elec]) / mass.sum()
    assert com_x <= 0.0


def test_unified_bom(exported):
    """One printed (est) PLA entry carrying printed_g, typed groups, measured walls, both MG90S."""
    _, props = exported
    groups = set(get_args(ComponentGroup))
    for name in PARTS:
        part = props["parts"][name]
        assert part["min_wall_mm"] >= MIN_WALL_MM, name
        for item in part["bom"]:
            assert isinstance(item["printed"], bool) and isinstance(item["est"], bool), item
            assert item["group"] in groups, item
        printed = [b for b in part["bom"] if b["printed"]]
        assert len(printed) == 1 and printed[0]["est"] is True, name  # PLA infill/density est.
        assert printed[0]["mass_g"] == part["printed_g"], name
    servos = {b["name"]: b for b in props["parts"]["head"]["bom"] if b["group"] == "actuator"}
    assert set(servos) == {"mg90s_left", "mg90s_right"}
    left, right = servos["mg90s_left"], servos["mg90s_right"]
    assert left["mass_g"] == right["mass_g"] and left["size_m"] == right["size_m"]
    assert left["center_m"][1] == -right["center_m"][1] > 0


def test_single_cradle_shared_by_both_skus(exported, solids):
    out, props = exported
    base, edge = props["parts"]["torso_base"], props["parts"]["torso_edge"]
    assert (out / "torso_base.stl").read_bytes() == (out / "torso_edge.stl").read_bytes()
    assert base["printed_g"] == edge["printed_g"] and base["min_wall_mm"] == edge["min_wall_mm"]
    assert [b for b in base["bom"] if b["printed"]] == [b for b in edge["bom"] if b["printed"]]
    a, b = solids["torso_base"], solids["torso_edge"]
    assert a.volume == pytest.approx(b.volume, rel=1e-12)
    assert a.bounding_box().min == b.bounding_box().min
    assert a.bounding_box().max == b.bounding_box().max


def _assert_same(got, want, path: str = "") -> None:
    """Structure, names and flags exact; numbers within OCCT tessellation noise across platforms."""
    if isinstance(want, dict):
        assert got.keys() == want.keys(), path
        for key in want:
            if key not in ("stl", "step"):  # out-dir specific
                _assert_same(got[key], want[key], f"{path}.{key}")
    elif isinstance(want, list):
        assert len(got) == len(want), path
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            _assert_same(g, w, f"{path}.{i}")
    elif isinstance(want, float | int) and not isinstance(want, bool):
        tol = 0.01 if path.endswith("min_wall_mm") else 1e-12
        assert got == pytest.approx(want, rel=1e-4, abs=tol), path
    else:
        assert got == want, path


def test_fixture_matches_generator(exported):
    """tests/fixtures/mass_props.json is ``python -m cad.export`` output (modulo out-dir paths)."""
    _, props = exported
    fixture = json.loads(FIXTURE.read_text())
    _assert_same(json.loads(json.dumps(props)), fixture)
    assert {fixture["parts"][n]["stl"] for n in PARTS} == {f"cad/out/{n}.stl" for n in PARTS}


def test_cad_check_all_gates_pass(exported):
    out, _ = exported
    rows = cad_check.run(out / "mass_props.json")
    failed = [(name, detail) for name, (ok, detail) in rows if not ok]
    assert not failed, failed
    names = [name for name, _ in rows]
    for part in PARTS:
        assert {f"{part} {g}" for g in ("mesh", "wall thickness", "keepouts", "ODM fit")} <= set(
            names
        )
    assert {"head_cam sightline", "head mass <= 80 g", "rollout base", "rollout edge"} <= set(
        names
    )
    assert len(rows) == 20
