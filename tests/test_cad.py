"""Slice 3: inertia/PNG helpers, CAD payload feed-back, visual shells, CAD gates and hero render.

Hermetic: never reads ``cad/out/`` or imports build123d. CAD inputs come from
``tests/fixtures/mass_props.json`` (verbatim ``python -m cad.export`` output) copied into a
``tmp_path`` project with numpy-written box STLs. Tests that need ``trimesh`` (``--group cad``)
skip without it.
"""

import ast
import copy
import importlib
import importlib.util
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import mujoco
import numpy as np
import pytest

from cad import params as P
from scripts import render_cad
from sim.cad_payload import build_cad_model, load_mass_props
from sim.duck import HEAD_PAYLOAD_DIMS, TRUNK_PAYLOAD_DIMS, build_model
from sim.hal import SimHAL
from sim.inertia import box_inertia, parallel_axis, validated_inertia
from sim.png import encode_png
from sim.rollout import run_standing_rollout

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/mass_props.json"
MODES = ("position", "motor")
SKUS = ("base", "edge")
PART_NAMES = ("torso_base", "torso_edge", "head")
MASS = 0.1
# Distinct diagonal and non-zero xy/xz/yz terms: a missed 90 deg head rotation cannot hide.
INERTIA = np.array([[4e-5, 2e-6, -3e-6], [2e-6, 6e-5, 1.5e-6], [-3e-6, 1.5e-6, 7e-5]])
PAYLOAD_POS = (0.013, -0.007, 0.021)  # world-frame offset, distinct from the sim.duck defaults
# Off-origin boxes with three distinct extents (parent zero-pose world frame, metres).
SHELL_LO, SHELL_HI = (0.01, -0.02, -0.005), (0.07, 0.03, 0.045)
CAD_LO, CAD_HI = (-0.01, -0.01, -0.01), (0.02, 0.01, 0.03)
DECOY_LO, DECOY_HI = (-0.03, -0.03, -0.03), (-0.02, -0.02, -0.02)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
DELETE = object()
_QUADS = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
BAD_INERTIA = [
    pytest.param(np.eye(2) * 1e-5, r"finite \(3, 3\)", id="shape-2x2"),
    pytest.param(np.where(np.eye(3) > 0, np.nan, 0.0), "finite", id="nan"),
    pytest.param(np.diag([np.inf, 1e-5, 1e-5]), "finite", id="inf"),
    pytest.param(INERTIA + np.triu(INERTIA, 1), "symmetric", id="asymmetric"),
    pytest.param(np.diag([0.0, 1e-5, 1e-5]), "positive definite", id="zero-eig"),
    pytest.param(np.diag([-1e-5, 2e-5, 2e-5]), "positive definite", id="negative-eig"),
    pytest.param(np.diag([1.0, 1.0, 5.0]), "triangle inequality", id="triangle"),
]


def _forward(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


def _box_inertia(dims: tuple[float, float, float], mass: float = MASS) -> np.ndarray:
    """Independent closed-form oracle (same float expression as before the extraction)."""
    a, b, c = dims
    return np.diag(
        [
            mass * (b * b + c * c) / 12.0,
            mass * (a * a + c * c) / 12.0,
            mass * (a * a + b * b) / 12.0,
        ]
    )


def _world_inertia(model: mujoco.MjModel, data: mujoco.MjData, body: str) -> np.ndarray:
    """Body inertia about its CoM in world axes, from MuJoCo's principal-axis split."""
    bid = model.body(body).id
    r = data.ximat[bid].reshape(3, 3)
    return r @ np.diag(model.body_inertia[bid]) @ r.T


def _write_box_stl(path: Path, lo: tuple, hi: tuple) -> None:
    """Binary STL of an outward-wound axis-aligned box (vertex bit i -> axis i at ``hi``)."""
    bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
    corners = np.asarray(lo) + bits * (np.asarray(hi) - np.asarray(lo))
    tris = corners[[t for a, b, c, d in _QUADS for t in ((a, b, c), (a, c, d))]]
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["v"] = tris
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * 80 + np.array(len(tris), "<u4").tobytes() + rec.tobytes())


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def _bom(props: dict, part: str, name: str) -> dict:
    return next(b for b in props["parts"][part]["bom"] if b["name"] == name)


def _set(props: dict, dotted: str, value: object) -> None:
    *keys, last = [int(k) if k.isdigit() else k for k in dotted.split(".")]
    for key in keys:
        props = props[key]
    if value is DELETE:
        del props[last]
    else:
        props[last] = value


def _mutated(tmp_path: Path, dotted: str, value: object) -> Path:
    props = _fixture()
    _set(props, dotted, value)
    path = tmp_path / "mass_props.json"
    path.write_text(json.dumps(props))
    return path


def _project(
    root: Path, *, cad_stl: bool = True, shells: bool = False, props: dict | None = None
) -> Path:
    """``<root>/cad/out/mass_props.json`` (+ box STLs beside it, + ``<root>/blender/out`` shells).

    The fixture's ``stl`` entries are ``cad/out/<name>.stl``, so they resolve by file name beside
    the copied json; ``props`` with unresolvable ``stl`` paths keeps the repo's cad/out out.
    """
    out = root / "cad/out"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "mass_props.json"
    path.write_text(json.dumps(props or _fixture()))
    for name in PART_NAMES:
        if cad_stl:
            _write_box_stl(out / f"{name}.stl", CAD_LO, CAD_HI)
        if shells:
            _write_box_stl(root / "blender/out" / f"{name}_shell.stl", SHELL_LO, SHELL_HI)
    return path


def _unresolvable_stls() -> dict:
    props = _fixture()
    for name in PART_NAMES:
        props["parts"][name]["stl"] = f"no/such/dir/{name}.stl"
    return props


def _shell_offsets(model: mujoco.MjModel, geom: str, parent: str) -> np.ndarray:
    """World-frame shell vertices at qpos0 relative to the parent body origin."""
    data = _forward(model)
    g = model.geom(geom).id
    mid = model.geom_dataid[g]
    adr = model.mesh_vertadr[mid]
    verts = model.mesh_vert[adr : adr + model.mesh_vertnum[mid]]
    world = verts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
    return world - data.xpos[model.body(parent).id]


def _assert_bounds(points: np.ndarray, lo: tuple, hi: tuple) -> None:
    np.testing.assert_allclose(points.min(axis=0), lo, atol=1e-6)
    np.testing.assert_allclose(points.max(axis=0), hi, atol=1e-6)


def _cad_check():
    pytest.importorskip("trimesh")
    return importlib.import_module("scripts.cad_check")


def _tbox(lo: tuple, hi: tuple):
    trimesh = pytest.importorskip("trimesh")
    lo, hi = np.asarray(lo), np.asarray(hi)
    move = trimesh.transformations.translation_matrix((lo + hi) / 2)
    return trimesh.creation.box(extents=hi - lo, transform=move)


def _hollow(extents: tuple, wall_m: float):
    """Closed box shell: outer box plus an inverted inner box (watertight, consistent winding)."""
    trimesh = pytest.importorskip("trimesh")
    inner = trimesh.creation.box(extents=np.asarray(extents) - 2 * wall_m)
    inner.invert()
    return trimesh.util.concatenate([trimesh.creation.box(extents=extents), inner])


# --- 1. sim.inertia and sim.png ------------------------------------------------------------------


def test_box_inertia_matches_closed_form() -> None:
    dims = (0.06, 0.05, 0.04)
    np.testing.assert_array_equal(box_inertia(MASS, dims), _box_inertia(dims))


@pytest.mark.parametrize(
    ("mass", "size"),
    [
        pytest.param(0.0, (0.01, 0.01, 0.01), id="zero-mass"),
        pytest.param(-0.1, (0.01, 0.01, 0.01), id="negative-mass"),
        pytest.param(np.nan, (0.01, 0.01, 0.01), id="nan-mass"),
        pytest.param(0.1, (0.0, 0.01, 0.01), id="zero-size"),
        pytest.param(0.1, (0.01, -0.01, 0.01), id="negative-size"),
        pytest.param(0.1, (0.01, 0.01, np.inf), id="inf-size"),
    ],
)
def test_box_inertia_rejects(mass: float, size: tuple) -> None:
    with pytest.raises(ValueError, match="box_inertia"):
        box_inertia(mass, size)


def test_parallel_axis() -> None:
    """Zero offset is identity; an offset adds m(|r|^2 E - r r^T) with Ixy = -m x y etc."""
    np.testing.assert_array_equal(parallel_axis(INERTIA, MASS, (0.0, 0.0, 0.0)), INERTIA)
    x, y, z = r = np.array([0.01, -0.02, 0.03])
    shift = MASS * np.array(
        [
            [y * y + z * z, -x * y, -x * z],
            [-x * y, x * x + z * z, -y * z],
            [-x * z, -y * z, x * x + y * y],
        ]
    )
    got = parallel_axis(INERTIA, MASS, r)
    assert got.shape == (3, 3)
    np.testing.assert_allclose(got, INERTIA + shift, rtol=0, atol=1e-15)
    validated_inertia(got)  # still a physical tensor


@pytest.mark.parametrize(
    ("inertia", "mass", "offset"),
    [
        pytest.param(np.eye(2), MASS, (0.0, 0.0, 0.0), id="shape-2x2"),
        pytest.param(INERTIA, MASS, (0.0, 0.0), id="offset-len-2"),
        pytest.param(INERTIA, MASS, (np.nan, 0.0, 0.0), id="nan-offset"),
        pytest.param(INERTIA, np.inf, (0.0, 0.0, 0.0), id="inf-mass"),
        pytest.param(INERTIA, -MASS, (0.0, 0.0, 0.0), id="negative-mass"),
    ],
)
def test_parallel_axis_rejects(inertia: np.ndarray, mass: float, offset: tuple) -> None:
    with pytest.raises(ValueError, match="parallel_axis"):
        parallel_axis(inertia, mass, offset)


def test_validated_inertia_returns_mujoco_fullinertia_order() -> None:
    assert validated_inertia(INERTIA) == (4e-5, 6e-5, 7e-5, 2e-6, -3e-6, 1.5e-6)
    assert validated_inertia(INERTIA.tolist()) == validated_inertia(INERTIA)


@pytest.mark.parametrize(("inertia", "match"), BAD_INERTIA)
def test_validated_inertia_rejects(inertia: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=f"^head_payload .*{match}"):
        validated_inertia(inertia, "head_payload")


def _png_chunks(blob: bytes) -> list[tuple[bytes, bytes]]:
    assert blob[:8] == PNG_MAGIC
    chunks, pos = [], 8
    while pos < len(blob):
        (length,) = struct.unpack(">I", blob[pos : pos + 4])
        tag, body = blob[pos + 4 : pos + 8], blob[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", blob[pos + 8 + length : pos + 12 + length])
        assert crc == zlib.crc32(tag + body), tag
        chunks.append((tag, body))
        pos += 12 + length
    return chunks


def test_encode_png_roundtrip() -> None:
    """Valid signature/CRCs, IHDR = 8-bit RGB, IDAT = filter-0 scanlines of the exact pixels."""
    img = np.random.default_rng(0).integers(0, 256, (3, 5, 3), dtype=np.uint8)
    chunks = _png_chunks(encode_png(img))
    assert [tag for tag, _ in chunks] == [b"IHDR", b"IDAT", b"IEND"]
    assert struct.unpack(">IIBBBBB", chunks[0][1]) == (5, 3, 8, 2, 0, 0, 0)
    rows = np.frombuffer(zlib.decompress(chunks[1][1]), np.uint8).reshape(3, 1 + 5 * 3)
    assert (rows[:, 0] == 0).all()
    np.testing.assert_array_equal(rows[:, 1:].reshape(3, 5, 3), img)


@pytest.mark.parametrize(
    "img",
    [
        pytest.param(np.zeros((2, 2, 3), np.float32), id="float"),
        pytest.param(np.zeros((2, 2), np.uint8), id="gray"),
        pytest.param(np.zeros((2, 2, 4), np.uint8), id="rgba"),
    ],
)
def test_encode_png_rejects(img: np.ndarray) -> None:
    with pytest.raises(ValueError, match="uint8"):
        encode_png(img)


# --- 2. sim.duck payload pose and inertia ---------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_inertia_default_and_explicit_box_are_bitwise_identical(mode: str) -> None:
    """None (default/explicit) and the box tensor passed explicitly compile to the same model."""
    default = build_model(mode, MASS, MASS)
    variants = (
        build_model(mode, MASS, MASS, trunk_payload_inertia=None, head_payload_inertia=None),
        build_model(
            mode,
            MASS,
            MASS,
            trunk_payload_inertia=_box_inertia(TRUNK_PAYLOAD_DIMS),
            head_payload_inertia=_box_inertia(HEAD_PAYLOAD_DIMS),
        ),
    )
    for model in variants:
        for name in ("body_pos", "body_mass", "body_inertia", "body_iquat", "dof_armature"):
            np.testing.assert_array_equal(getattr(model, name), getattr(default, name), name)


@pytest.mark.parametrize("explicit", [False, True], ids=["box", "full-tensor"])
@pytest.mark.parametrize(
    ("parent", "child", "prefix", "dims", "rotated"),
    [
        ("trunk_assembly", "trunk_payload", "trunk", TRUNK_PAYLOAD_DIMS, False),
        ("head_assembly", "head_payload", "head", HEAD_PAYLOAD_DIMS, True),
    ],
)
def test_payload_world_com_and_inertia(
    parent: str, child: str, prefix: str, dims: tuple, rotated: bool, explicit: bool
) -> None:
    """World CoM is exactly parent origin + world offset (no doubled ipos offset) and the full
    world 3x3 tensor survives ``rot.T @ I @ rot`` and MuJoCo's principal-axis split."""
    kwargs = {f"{prefix}_payload_pos": PAYLOAD_POS}
    if explicit:
        kwargs[f"{prefix}_payload_inertia"] = INERTIA
    model = build_model("position", MASS, MASS, **kwargs)
    data = _forward(model)
    pid, bid = model.body(parent).id, model.body(child).id
    assert np.allclose(data.xmat[pid].reshape(3, 3), np.eye(3)) != rotated
    np.testing.assert_array_equal(model.body_ipos[bid], np.zeros(3))
    np.testing.assert_allclose(data.xipos[bid], data.xpos[pid] + PAYLOAD_POS, rtol=0, atol=1e-12)
    np.testing.assert_allclose(data.xpos[bid], data.xipos[bid], rtol=0, atol=1e-12)
    want = INERTIA if explicit else _box_inertia(dims)
    np.testing.assert_allclose(_world_inertia(model, data, child), want, rtol=0, atol=1e-12)
    assert model.body_mass[bid] == MASS


@pytest.mark.parametrize("kwarg", ["trunk_payload_inertia", "head_payload_inertia"])
@pytest.mark.parametrize(
    ("delta", "inertia", "match"),
    [pytest.param(0.0, INERTIA, "delta > 0", id="zero-delta")]
    + [pytest.param(MASS, *p.values, id=p.id) for p in BAD_INERTIA],
)
def test_invalid_payload_inertia_rejected(
    kwarg: str, delta: float, inertia: np.ndarray, match: str
) -> None:
    """Non-physical tensors (or a tensor without a payload) fail loudly before compiling."""
    trunk, head = (delta, MASS) if kwarg.startswith("trunk") else (MASS, delta)
    with pytest.raises(ValueError, match=match):
        build_model("position", trunk, head, **{kwarg: inertia})


# --- 3. sim.cad_payload ---------------------------------------------------------------------------


def test_load_mass_props_accepts_fixture() -> None:
    props = load_mass_props(FIXTURE)
    assert props["schema_version"] == 1
    assert set(props["parts"]) == set(PART_NAMES)
    for part in props["parts"].values():
        assert all(isinstance(b["printed"], bool) for b in part["bom"])
        assert [b["est"] for b in part["bom"] if b["printed"]] == [True]


def test_load_mass_props_mass_tolerance(tmp_path: Path) -> None:
    """mass_kg may differ from the BOM sum by < 0.1 g (rounding), not more."""
    mass = _fixture()["parts"]["head"]["mass_kg"]
    load_mass_props(_mutated(tmp_path, "parts.head.mass_kg", mass + 0.9e-4))
    with pytest.raises(ValueError, match="BOM sum"):
        load_mass_props(_mutated(tmp_path, "parts.head.mass_kg", mass + 1.1e-4))


@pytest.mark.parametrize(
    ("dotted", "value", "match"),
    [
        pytest.param("schema_version", 2, "schema_version", id="schema"),
        pytest.param("parts.head", DELETE, "parts must contain", id="missing-part"),
        pytest.param("parts.head.inertia_kgm2", DELETE, "missing", id="missing-key"),
        pytest.param("parts.head.parent", "trunk_assembly", "parent", id="wrong-parent"),
        pytest.param("parts.torso_edge.mass_kg", 0.0, "mass_kg", id="zero-mass"),
        pytest.param("parts.torso_base.mass_kg", -0.01, "mass_kg", id="negative-mass"),
        pytest.param(
            "parts.head.inertia_kgm2",
            [[1e-5, 1e-6, 0], [0, 1e-5, 0], [0, 0, 1e-5]],
            "symmetric",
            id="asymmetric-inertia",
        ),
        pytest.param(
            "parts.head.inertia_kgm2", [[1e-5, 0], [0, 1e-5]], r"finite \(3, 3\)", id="2x2-inertia"
        ),
        pytest.param(
            "parts.torso_edge.inertia_kgm2",
            [[1e-5, 0, 0], [0, 1e-5, 0], [0, 0, -1e-5]],
            "positive definite",
            id="non-pd-inertia",
        ),
        pytest.param(
            "parts.torso_base.inertia_kgm2",
            [[1e-6, 0, 0], [0, 1e-6, 0], [0, 0, 5e-6]],
            "triangle inequality",
            id="triangle-inertia",
        ),
        pytest.param("parts.head.mass_kg", 0.0725, "BOM sum", id="mass-vs-bom"),
        pytest.param("parts.torso_edge.bom.1.mass_g", 47.0, "BOM sum", id="bom-vs-mass"),
        pytest.param("parts.head.bom.0.printed", DELETE, "must be an object with", id="no-printed"),
        pytest.param("parts.head.bom.0.printed", "yes", "printed: bool", id="str-printed"),
        pytest.param("parts.head.bom.1.printed", 0, "printed: bool", id="int-printed"),
        pytest.param("parts.head.bom.1.group", DELETE, "must be an object with", id="no-group"),
        pytest.param("parts.torso_base.bom.2.group", 3, "group: str", id="int-group"),
        pytest.param("parts.torso_base.min_wall_mm", 0.0, "min_wall_mm", id="zero-wall"),
    ],
)
def test_load_mass_props_rejects(tmp_path: Path, dotted: str, value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        load_mass_props(_mutated(tmp_path, dotted, value))


def test_load_mass_props_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_mass_props(tmp_path / "nope.json")


def test_build_cad_model_rejects_unknown_sku() -> None:
    with pytest.raises(ValueError, match="sku"):
        build_cad_model("position", "pro", mass_props_path=FIXTURE, shells=False)


@pytest.mark.parametrize("sku", SKUS)
def test_cad_payload_matches_mass_props(sku: str) -> None:
    """Payload mass, world CoM (xipos) and full world inertia equal the CAD numbers exactly."""
    parts = load_mass_props(FIXTURE)["parts"]
    model = build_cad_model("position", sku, mass_props_path=FIXTURE, shells=False)
    data = _forward(model)
    for name, child in ((f"torso_{sku}", "trunk_payload"), ("head", "head_payload")):
        part, bid = parts[name], model.body(child).id
        pid = model.body(part["parent"]).id
        assert model.body_mass[bid] == part["mass_kg"]
        offset = data.xipos[bid] - data.xpos[pid]
        np.testing.assert_allclose(offset, part["com_m"], rtol=0, atol=1e-12)
        got = _world_inertia(model, data, child)
        np.testing.assert_allclose(got, part["inertia_kgm2"], rtol=0, atol=1e-14)


@pytest.mark.parametrize("sku", SKUS)
def test_cad_model_stands(sku: str) -> None:
    """The duck with CAD payloads passes the standing gates."""
    model = build_cad_model("position", sku, mass_props_path=FIXTURE, shells=False)
    res = run_standing_rollout(SimHAL(model))
    assert res.peak_pct < 50.0 and res.rms_pct < 30.0, res
    assert not (res.fell or res.self_col or res.warned), res


@pytest.mark.parametrize("sku", SKUS)
def test_shells_are_visual_only_and_massless(sku: str, tmp_path: Path) -> None:
    props = _project(tmp_path / "proj", shells=True)
    bare = build_cad_model("position", sku, mass_props_path=props, shells=False)
    model = build_cad_model("position", sku, mass_props_path=props, require_shells=True)
    assert model.ngeom == bare.ngeom + 2
    for name in (f"torso_{sku}_shell", "head_shell"):
        g = model.geom(name).id
        assert (model.geom_contype[g], model.geom_conaffinity[g]) == (0, 0)
        assert model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
    np.testing.assert_array_equal(model.body_mass, bare.body_mass)
    np.testing.assert_array_equal(model.body_inertia, bare.body_inertia)


def test_stl_resolution_is_anchored_to_mass_props_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CAD STLs beside mass_props.json, then default ``<root>/blender/out`` shells win; decoy
    cad/out and blender/out trees under the cwd are never used. Shells are world-aligned."""
    cwd = tmp_path / "elsewhere"
    for name in PART_NAMES:
        _write_box_stl(cwd / "cad/out" / f"{name}.stl", DECOY_LO, DECOY_HI)
        _write_box_stl(cwd / "blender/out" / f"{name}_shell.stl", DECOY_LO, DECOY_HI)
    monkeypatch.chdir(cwd)
    root = tmp_path / "proj"
    props = _project(root)
    placements = (("head", "head_assembly"), ("torso_base", "trunk_assembly"))
    cad = build_cad_model("position", "base", mass_props_path=props, require_shells=True)
    _project(root, shells=True)
    shell = build_cad_model("position", "base", mass_props_path=props, require_shells=True)
    for name, parent in placements:
        _assert_bounds(_shell_offsets(cad, f"{name}_shell", parent), CAD_LO, CAD_HI)
        _assert_bounds(_shell_offsets(shell, f"{name}_shell", parent), SHELL_LO, SHELL_HI)


def test_require_shells_raises_when_missing(tmp_path: Path) -> None:
    props = _project(tmp_path / "proj", cad_stl=False, props=_unresolvable_stls())
    with pytest.raises(FileNotFoundError, match="no visual shell/STL for torso_edge"):
        build_cad_model("position", "edge", mass_props_path=props, require_shells=True)
    bare = build_cad_model("position", "edge", mass_props_path=props, shells=False)
    lenient = build_cad_model("position", "edge", mass_props_path=props)  # skips missing STLs
    assert lenient.ngeom == bare.ngeom


# --- 4. scripts.cad_check gates -------------------------------------------------------------------


@pytest.fixture(scope="module")
def odms() -> dict:
    return _cad_check()._odm_meshes()


def test_odm_meshes_include_outer_shells(odms: dict) -> None:
    """All 23 trunk / 10 head ODM meshes, including body_middle_bottom and head itself."""
    names = {body: {n for n, _ in meshes} for body, meshes in odms.items()}
    assert [len(odms[b]) for b in ("trunk_assembly", "head_assembly")] == [23, 10]
    assert {"body_middle_bottom", "body_middle_top", "trunk_bottom"} <= names["trunk_assembly"]
    assert {"head", "head_roll_mount", "head_bot_sheet"} <= names["head_assembly"]


def test_check_mesh() -> None:
    cc = _cad_check()
    trimesh = pytest.importorskip("trimesh")
    box = _tbox((0, 0, 0), (0.04, 0.03, 0.02))  # 24 cm^3
    grams = 24.0 * 1.24
    assert cc.check_mesh("box", {"printed_g": grams}, box, 1.24)[0]
    ok, msg = cc.check_mesh("box", {"printed_g": grams * 1.1}, box, 1.24)
    assert not ok and "printed_g" in msg
    torn = trimesh.Trimesh(box.vertices, box.faces[1:])
    ok, msg = cc.check_mesh("torn", {"printed_g": grams}, torn, 1.24)
    assert not ok and "watertight=False" in msg


def _finned(wall_m: float, fin_m: float):
    """2 mm-class hollow box plus a separate 10 x 10 mm plate ``fin_m`` thick above it."""
    trimesh = pytest.importorskip("trimesh")
    fin = _tbox((-0.005, -0.005, 0.03), (0.005, 0.005, 0.03 + fin_m))
    return trimesh.util.concatenate([_hollow((0.06, 0.05, 0.04), wall_m), fin])


@pytest.mark.parametrize(
    ("wall_m", "fin_m", "declared", "passes", "reason"),
    [
        pytest.param(2e-3, None, 2.0, True, "min wall 2.00 mm", id="ok"),
        pytest.param(2e-3, None, 1.9, True, "declared 1.9", id="conservative-declared"),
        pytest.param(0.8e-3, None, 0.8, False, "min wall 0.80 mm", id="thin-walls"),
        # 1.17 mm fin (< 1% of samples), declared 1.2: only the true-minimum gate can fail it
        pytest.param(2e-3, 1.17e-3, 1.2, False, "min wall 1.17 mm", id="thin-fin"),
        pytest.param(2e-3, 1.25e-3, 1.25, True, "min wall 1.25 mm", id="fin-above-floor"),
        pytest.param(2e-3, None, 2.5, False, "declared 2.5", id="inflated-declared"),
        pytest.param(2e-3, None, 1.0, False, "declared 1.0", id="declared-below-floor"),
    ],
)
def test_check_wall(
    wall_m: float, fin_m: float | None, declared: float, passes: bool, reason: str
) -> None:
    """Gate on the true minimum (a single sub-1.2 mm feature fails) and on an honest declaration."""
    cc = _cad_check()
    mesh = _hollow((0.06, 0.05, 0.04), wall_m) if fin_m is None else _finned(wall_m, fin_m)
    ok, msg = cc.check_wall("shell", {"min_wall_mm": declared}, mesh)
    assert ok == passes and reason in msg, msg


@pytest.mark.parametrize(
    ("size_x", "passes", "reason"),
    [
        (0.054, True, "clearance 1.00 mm"),  # cavity half-width 28 mm, keepout 27 mm
        (0.058, False, "solid intersects"),  # 29 mm reaches into the 28..30 mm wall
        (0.0556, False, "clearance 0.20 mm"),  # inside the cavity but < 0.5 mm from it
    ],
)
def test_check_keepouts(size_x: float, passes: bool, reason: str) -> None:
    cc = _cad_check()
    keepout = {"name": "cavity", "center_m": [0, 0, 0], "size_m": [size_x, 0.044, 0.034]}
    part = {"keepouts": [keepout]}
    ok, msg = cc.check_keepouts("shell", part, _hollow((0.06, 0.05, 0.04), 2e-3))
    assert ok == passes and reason in msg, msg


def _bom_box(name: str, lo: tuple, hi: tuple, printed: bool = False) -> dict:
    lo, hi = np.asarray(lo), np.asarray(hi)
    return {
        "name": name,
        "center_m": ((lo + hi) / 2).tolist(),
        "size_m": (hi - lo).tolist(),
        "printed": printed,
    }


# Printed boxes (lo, hi) and BOM boxes in the parent zero-pose frame, metres.
BAY = ((-0.09, -0.02, -0.008), (-0.055, 0.02, 0.0))  # clear trunk cavity at the cradle site
BAY_INTO_WALL = ((-0.09, -0.02, -0.008), (-0.055, 0.054, 0.0))  # reaches the +y side wall
HEAD_SHELL = ((0.062, -0.02, 0.0), (0.085, 0.02, 0.03))  # forward of the ODM head (x <= 59.1 mm)
HEAD_INTO_ODM = ((0.058, -0.02, 0.0), (0.085, 0.02, 0.03))
PI = _bom_box("pi", (-0.085, -0.015, 0.002), (-0.06, 0.015, 0.01))
BUCK_IN_WALL = _bom_box("buck", (-0.085, 0.03, 0.0), (-0.06, 0.053, 0.01))
IMU_AROUND_BNO055 = _bom_box("imu", (-0.1, -0.016, 0.0405), (-0.074, 0.016, 0.0442))
PRINTED_IN_WALL = _bom_box("cradle", (-0.09, 0.03, 0.0), (-0.06, 0.06, 0.01), printed=True)
SERVO_IN_HEAD = _bom_box("servo", (0.055, -0.005, 0.025), (0.065, 0.005, 0.035))
TRUNK, HEAD = "trunk_assembly", "head_assembly"


@pytest.mark.parametrize(
    ("name", "body", "box", "bom", "passes", "reason"),
    [
        pytest.param(
            "torso_x", TRUNK, BAY, [PI], True,
            "all 23 ODM meshes > 0.5 mm from printed part and 1 BOM boxes", id="trunk-ok",
        ),
        pytest.param(
            "bay", TRUNK, BAY_INTO_WALL, [], False, "body_middle_bottom vs printed",
            id="printed-in-outer-shell",
        ),
        pytest.param(
            "torso_x", TRUNK, BAY, [BUCK_IN_WALL], False, "body_middle_bottom vs bom:buck",
            id="bom-in-outer-shell",
        ),
        pytest.param(
            "torso_x", TRUNK, BAY, [IMU_AROUND_BNO055], False, "bno055 vs bom:imu",
            id="bom-contains-odm",
        ),
        pytest.param(
            "torso_x", TRUNK, BAY, [PRINTED_IN_WALL], True, "0 BOM boxes",
            id="printed-bom-uses-stl-only",
        ),
        pytest.param(
            "torso_x", TRUNK, BAY_INTO_WALL, [], False, "outside trunk interior",
            id="outside-interior",
        ),
        pytest.param("head", HEAD, HEAD_SHELL, [], True, "all 10 ODM meshes", id="head-ok"),
        pytest.param(
            "head", HEAD, HEAD_INTO_ODM, [], False, "head vs printed", id="head-printed-in-odm"
        ),
        pytest.param(
            "head", HEAD, HEAD_SHELL, [SERVO_IN_HEAD], False, "head vs bom:servo",
            id="head-bom-in-odm",
        ),
    ],
)
def test_check_fit(
    odms: dict, name: str, body: str, box: tuple, bom: list, passes: bool, reason: str
) -> None:
    cc = _cad_check()
    ok, msg = cc.check_fit(name, {"bom": bom}, _tbox(*box), odms[body])
    assert ok == passes and reason in msg, msg


@pytest.mark.parametrize(
    ("box", "passes", "reason"),
    [
        pytest.param(((0.08, -0.005, 0.015), (0.082, 0.005, 0.025)), False, "117/169",
                     id="blocker-in-front"),
        pytest.param(((0.0, -0.02, 0.0), (0.06, 0.02, 0.04)), True, "0/169", id="behind-camera"),
        pytest.param(((0.08, 0.06, 0.0), (0.082, 0.07, 0.04)), True, "0/169", id="outside-cone"),
    ],
)
def test_check_head_cam(box: tuple, passes: bool, reason: str) -> None:
    """+-30 deg rays from head_cam (0.07, 0, 0.02) must not hit the printed head."""
    ok, msg = _cad_check().check_head_cam(_tbox(*box))
    assert ok == passes and reason in msg, msg


MASS_ROWS = ["edge electronics CoM x <= 0", "edge trunk CoM x <= 0", "head mass <= 80 g"]


def test_check_mass_passes_fixture() -> None:
    rows = _cad_check().check_mass(load_mass_props(FIXTURE))
    assert [name for name, _ in rows] == MASS_ROWS
    assert all(ok for _, (ok, _) in rows), rows


def _edit_head_mass(props: dict) -> None:
    props["parts"]["head"]["mass_kg"] = 0.0805


def _edit_trunk_com(props: dict) -> None:
    props["parts"]["torso_edge"]["com_m"][0] = 0.001


def _edit_pi5_x(props: dict) -> None:
    _bom(props, "torso_edge", "pi5_4gb")["center_m"][0] = 0.2  # outweighs 9 rear carrier parts


def _edit_carrier_group(props: dict) -> None:
    _bom(props, "torso_edge", "duck_carrier_pcb")["group"] = "fastener"


def _drop_caps(props: dict) -> None:
    bom = props["parts"]["torso_edge"]["bom"]
    bom.remove(_bom(props, "torso_edge", "holdup_caps_7x1000uF"))


@pytest.mark.parametrize(
    ("edit", "row", "reason"),
    [
        (_edit_head_mass, "head mass <= 80 g", "80.5 g"),
        (_edit_trunk_com, "edge trunk CoM x <= 0", "x = +1.0 mm"),
        (_edit_pi5_x, "edge electronics CoM x <= 0", "(10 parts)"),
        (_edit_carrier_group, "edge electronics CoM", "9 electronics entries (need >= 4), "
         "missing ['duck_carrier_pcb']"),
        (_drop_caps, "edge electronics CoM", "missing ['holdup_caps_7x1000uF']"),
    ],
)
def test_check_mass_fails(edit, row: str, reason: str) -> None:
    """Electronics are selected by ``group``, not by name; each budget fails on its own row."""
    props = copy.deepcopy(load_mass_props(FIXTURE))
    edit(props)
    rows = _cad_check().check_mass(props)
    failed = [(name, msg) for name, (ok, msg) in rows if not ok]
    assert len(failed) == 1 and failed[0][0] == row and reason in failed[0][1], rows


@pytest.mark.parametrize("sku", SKUS)
@pytest.mark.parametrize("source", ["cad-stl", "blender-shell"])
def test_check_rollout(sku: str, source: str, tmp_path: Path) -> None:
    """Passes with exactly 2 inert shells from either source; never reads the repo's cad/out."""
    cc = _cad_check()
    props = _project(tmp_path / "proj", cad_stl=source == "cad-stl", shells=source != "cad-stl")
    ok, msg = cc.check_rollout(sku, props)
    assert ok and "2 visual shells inert=True" in msg, msg


def test_check_rollout_requires_shells(tmp_path: Path) -> None:
    cc = _cad_check()
    props = _project(tmp_path / "proj", cad_stl=False, props=_unresolvable_stls())
    ok, msg = cc._guard(cc.check_rollout, "base", props)
    assert not ok and msg.startswith("FileNotFoundError: no visual shell/STL"), msg


SPDX_TEXT = {
    "Apache-2.0": "# SPDX-License-Identifier: Apache-2.0\n",
    "CERN-OHL-P-2.0": "CERN Open Hardware Licence Version 2 - Permissive\n",
    "CC-BY-4.0": "Attribution 4.0 International\n",
}


def _license_tree(root: Path) -> None:
    files = {rel: SPDX_TEXT[ident] for rel, ident in _cad_check().EXPECTED_SPDX.items()}
    files |= {"cad/params.py": SPDX_TEXT["Apache-2.0"], "cad/__init__.py": ""}
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


def test_check_licenses_clean_tree(tmp_path: Path) -> None:
    """Every mapped path plus non-empty cad/blender sources; empty __init__.py is exempt."""
    cc = _cad_check()
    _license_tree(tmp_path)
    assert cc.check_licenses(tmp_path) == (
        True,
        f"{len(cc.EXPECTED_SPDX) + 1} files match SPDX map, no NC/.pkl",
    )


def test_check_licenses_repo_tree() -> None:
    cc = _cad_check()
    ok, msg = cc.check_licenses(cc.ROOT)
    assert ok, msg


@pytest.mark.parametrize(
    ("rel", "text", "reason"),
    [
        ("sim/png.py", None, "sim/png.py: missing/no SPDX != Apache-2.0"),
        ("cad/LICENSE", SPDX_TEXT["CC-BY-4.0"], "cad/LICENSE: CC-BY-4.0 != CERN-OHL-P-2.0"),
        ("blender/LICENSE", None, "blender/LICENSE: missing/no SPDX != CC-BY-4.0"),
        (
            "cad/part.py",
            "# SPDX-License-Identifier: CERN-OHL-P-2.0\n",
            "cad/part.py: CERN-OHL-P-2.0 != Apache-2.0",
        ),
        ("cad/bracket.py", "import math\n", "cad/bracket.py: missing/no SPDX != Apache-2.0"),
        (
            "blender/gpl.py",
            "# SPDX-License-Identifier: GPL-3.0\n",
            "blender/gpl.py: GPL-3.0 != Apache-2.0",
        ),
        (
            "blender/mesh.py",
            "# SPDX-License-Identifier: Apache-2.0\n# remixed from a CC BY-NC-SA duck\n",
            "blender/mesh.py: non-commercial licence text",
        ),
        ("rl/policy.pkl", "pickle", "rl/policy.pkl: .pkl binary"),
    ],
)
def test_check_licenses_flags(tmp_path: Path, rel: str, text: str | None, reason: str) -> None:
    cc = _cad_check()
    _license_tree(tmp_path)
    path = tmp_path / rel
    if text is None:
        path.unlink()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    ok, msg = cc.check_licenses(tmp_path)
    assert not ok and reason in msg, msg


# --- 5. blender/shells.py and scripts/render_cad.py -----------------------------------------------


def test_blender_shells_parses_and_exits_without_bpy() -> None:
    script = ROOT / "blender/shells.py"
    ast.parse(script.read_text())
    if importlib.util.find_spec("bpy") is not None:
        pytest.skip("bpy importable: the no-Blender exit path cannot be exercised")
    proc = subprocess.run([sys.executable, str(script)], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 2 and "bpy" in proc.stderr, proc


def _png_size(blob: bytes) -> tuple[int, int]:
    assert blob[:8] == PNG_MAGIC and blob[12:16] == b"IHDR"
    return struct.unpack(">II", blob[16:24])


def test_render_cad_fallback_never_clobbers_gl_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without GL the numpy splat draws the duck into ``<stem>_fallback.png``; ``<stem>.png``
    (an earlier real render) is left byte-for-byte untouched."""
    props = _project(tmp_path / "proj")
    monkeypatch.chdir(tmp_path)

    def no_gl(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("no GL context")

    monkeypatch.setattr(mujoco, "Renderer", no_gl)
    img, renderer = render_cad.render(build_cad_model("position", "edge", mass_props_path=props))
    assert renderer == "numpy-splat"
    assert img.shape == (720, 960, 3) and img.dtype == np.uint8 and (img != 245).any()
    out = tmp_path / "renders/hero.png"
    out.parent.mkdir()
    out.write_bytes(b"real GL render")
    assert render_cad.main(["--mass-props", str(props), "--out", str(out)]) == 0
    captured = capsys.readouterr()
    assert "numpy fallback" in captured.err and "renderer: numpy-splat" in captured.out
    assert out.read_bytes() == b"real GL render"
    assert _png_size((tmp_path / "renders/hero_fallback.png").read_bytes()) == (960, 720)


def test_render_cad_gl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    props = _project(tmp_path / "proj")
    monkeypatch.chdir(tmp_path)
    model = build_cad_model("position", "edge", mass_props_path=props)
    try:
        with mujoco.Renderer(model, 8, 8):
            pass
    except Exception as exc:  # headless CI without an offscreen GL backend
        pytest.skip(f"offscreen GL unavailable: {exc!r}")
    img, renderer = render_cad.render(model)
    assert renderer == "opengl" and "fallback" not in capsys.readouterr().err
    assert img.shape == (720, 960, 3) and img.dtype == np.uint8 and img.std() > 0
    out = tmp_path / "hero.png"
    assert render_cad.main(["--mass-props", str(props), "--out", str(out)]) == 0
    assert _png_size(out.read_bytes()) == (960, 720)
    assert not (tmp_path / "hero_fallback.png").exists()


# --- 6. cad.params carrier PCB frame and fixture parity ------------------------------------------
CARRIER_PARTS = (
    "carrier_low_parts", "k_estop_relay", "bno085", "pico2", "j_batt_xt60", "f_main_clip"
)
EDGE_ELECTRONICS = {"pi5_4gb", "active_cooler", "duck_carrier_pcb", *CARRIER_PARTS,
                    "holdup_caps_7x1000uF"}


def _spec(sku: str, name: str) -> P.ComponentSpec:
    return next(s for s in P.TORSO_SPECS[sku] if s.name == name)


def _span_mm(spec: P.ComponentSpec, axis: int) -> tuple[float, float]:
    c, h = spec.center_m[axis] * 1e3, spec.size_m[axis] * 1e3 / 2.0
    return round(c - h, 6), round(c + h, 6)


def _hole_clear_mm(hole: tuple[float, float], xs: tuple, ys: tuple) -> float:
    """Distance from a hole centre to an axis-aligned rectangle (0 when inside it)."""
    dx = max(xs[0] - hole[0], 0.0, hole[0] - xs[1])
    return float(np.hypot(dx, max(ys[0] - hole[1], 0.0, hole[1] - ys[1])))


def test_carrier_pcb_constants() -> None:
    assert (P.CARRIER_PCB_X_MM, P.CARRIER_PCB_Y_MM, P.CARRIER_PCB_Z_MM) == (60.0, 88.0, 1.6)
    assert P.CARRIER_PCB_Z_BOTTOM_MM == 30.0
    assert P.CARRIER_PCB_ORIGIN_TRUNK_MM == (-102.0, 44.0)
    assert set(P.CARRIER_PCB_HOLES_MM) == {(5.5, 25.0), (5.5, 83.0), (54.5, 25.0), (54.5, 83.0)}
    for sku in SKUS:  # the BOM board box is the PCB outline at z_bottom
        pcb = _spec(sku, "duck_carrier_pcb")
        assert pcb.size_m == (0.06, 0.088, 0.0016)
        assert [_span_mm(pcb, ax) for ax in range(3)] == [(-102.0, -42.0), (-44.0, 44.0),
                                                           (30.0, 31.6)]


@pytest.mark.parametrize(
    "pt", [(0.0, 0.0), (5.5, 25.0), (54.5, 83.0), (60.0, 88.0), (-3.25, 123.5), (1e-3, -7.7)]
)
def test_trunk_pcb_transforms_are_inverse(pt: tuple[float, float]) -> None:
    there = P.pcb_to_trunk_mm(*pt)
    assert P.trunk_to_pcb_mm(*there) == pytest.approx(pt, abs=1e-12)
    assert P.pcb_to_trunk_mm(*P.trunk_to_pcb_mm(*pt)) == pytest.approx(pt, abs=1e-12)
    if pt[0] * 4 == int(pt[0] * 4) and pt[1] * 4 == int(pt[1] * 4):  # quarter-mm grid: exact
        assert P.trunk_to_pcb_mm(*there) == pt


def test_trunk_pcb_transform_axes() -> None:
    assert P.trunk_to_pcb_mm(-102.0, 44.0) == (0.0, 0.0)
    assert P.pcb_to_trunk_mm(60.0, 88.0) == (-42.0, -44.0)  # PCB +Y runs along trunk -y
    # Carrier holes land on the Pi 5 58x49 M2.5 grid in the trunk frame.
    pi5 = {(P.BAY_CENTER_X_MM + sx * 24.5, P.PI5_HOLE_OFFSET_Y_MM + sy * 29.0)
           for sx in (-1, 1) for sy in (-1, 1)}
    assert {P.pcb_to_trunk_mm(*h) for h in P.CARRIER_PCB_HOLES_MM} == pi5
    for px, py in P.CARRIER_PCB_HOLES_MM:
        assert 0.0 < px < P.CARRIER_PCB_X_MM and 0.0 < py < P.CARRIER_PCB_Y_MM


def test_torso_keepouts_follow_carrier_layout() -> None:
    names = {sku: {k.name for k in P.torso_keepouts(sku)} for sku in SKUS}
    assert names["edge"] == EDGE_ELECTRONICS
    assert names["base"] == {"pi_zero_2w", "duck_carrier_pcb", *CARRIER_PARTS}
    assert (len(names["base"]), len(names["edge"])) == (8, 10)
    assert not any("buck" in n or "tray" in n for ns in names.values() for n in ns)
    assert set(P.CARRIER_ZONES) == {*CARRIER_PARTS, "holdup_caps_7x1000uF"}
    pcb_top = P.CARRIER_PCB_Z_BOTTOM_MM + P.CARRIER_PCB_Z_MM
    for sku in SKUS:  # each carrier spec is exactly its zone box, seated on the PCB top
        for name in names[sku] & set(P.CARRIER_ZONES):
            zone, spec = P.CARRIER_ZONES[name], _spec(sku, name)
            assert [_span_mm(spec, ax) for ax in range(3)] == [zone.x_mm, zone.y_mm, zone.z_mm]
            assert (spec.mass_g, zone.z_mm[0]) == (zone.mass_g, pcb_top), name


def test_carrier_zones_inside_pcb_disjoint_and_clear_of_holes() -> None:
    clear = P.STANDOFF_OD_MM / 2.0
    assert clear == 3.4
    assert set(P.PI5_HOLES_TRUNK_MM) == {(-96.5, -39.0), (-96.5, 19.0), (-47.5, -39.0),
                                         (-47.5, 19.0)}
    for name, zone in P.CARRIER_ZONES.items():
        assert -102.0 < zone.x_mm[0] < zone.x_mm[1] < -42.0, name  # strictly inside the outline
        assert -44.0 < zone.y_mm[0] < zone.y_mm[1] < 44.0, name
        assert zone.z_mm[0] < zone.z_mm[1] and zone.mass_g > 0.0, name
        for hole in P.PI5_HOLES_TRUNK_MM:
            assert _hole_clear_mm(hole, zone.x_mm, zone.y_mm) >= clear, (name, hole)
        px0, py0, px1, py1 = P.zone_pcb_rect(name)
        for hole in P.CARRIER_PCB_HOLES_MM:  # same clearance seen from the PCB frame
            assert _hole_clear_mm(hole, (px0, px1), (py0, py1)) >= clear, (name, hole)
    zones = list(P.CARRIER_ZONES.items())
    for i, (name_a, a) in enumerate(zones):
        for name_b, b in zones[i + 1 :]:
            gap = max(a.x_mm[0] - b.x_mm[1], b.x_mm[0] - a.x_mm[1],
                      a.y_mm[0] - b.y_mm[1], b.y_mm[0] - a.y_mm[1])
            assert gap > 0.0, (name_a, name_b, gap)


@pytest.mark.parametrize("name", list(P.CARRIER_ZONES))
def test_zone_pcb_rect_matches_zone(name: str) -> None:
    zone = P.CARRIER_ZONES[name]
    px0, py0, px1, py1 = P.zone_pcb_rect(name)
    assert 0.0 <= px0 < px1 <= P.CARRIER_PCB_X_MM and 0.0 <= py0 < py1 <= P.CARRIER_PCB_Y_MM
    w, h = zone.x_mm[1] - zone.x_mm[0], zone.y_mm[1] - zone.y_mm[0]
    assert (px1 - px0, py1 - py0) == pytest.approx((w, h), abs=1e-9)
    # PCB +Y runs along trunk -y: (px0, py1) is the trunk min corner, (px1, py0) the max.
    assert P.pcb_to_trunk_mm(px0, py1) == pytest.approx((zone.x_mm[0], zone.y_mm[0]), abs=1e-9)
    assert P.pcb_to_trunk_mm(px1, py0) == pytest.approx((zone.x_mm[1], zone.y_mm[1]), abs=1e-9)


def test_zone_pcb_rect_golden_and_unknown_name() -> None:
    assert P.zone_pcb_rect("pico2") == (8.0, 33.5, 59.0, 54.5)
    with pytest.raises(KeyError):
        P.zone_pcb_rect("pico2_bno085")


@pytest.mark.parametrize(("sku", "z0"), [("base", -4.0), ("edge", -2.4)])
def test_lid_standoffs_seat_without_gap(sku: str, z0: float) -> None:
    """Base lid posts start on the -4.0 mm cradle standoffs; Edge on the 1.6 mm Pi 5 PCB."""
    cradle_top = P.BAY_BASE_Z_MM + P.BAY_PLATE_Z_MM + P.STANDOFF_HEIGHT_MM
    seat = cradle_top + (1.6 if sku == "edge" else 0.0)
    lid = _spec(sku, "lid_standoffs")
    assert z0 == pytest.approx(seat, abs=1e-9)
    assert _span_mm(lid, 2) == pytest.approx((z0, P.CARRIER_PCB_Z_BOTTOM_MM), abs=1e-6)
    assert _span_mm(lid, 0) == pytest.approx((-99.9, -44.1), abs=1e-6)  # Pi 5 holes +- OD/2
    assert _span_mm(lid, 1) == pytest.approx((-42.4, 22.4), abs=1e-6)
    assert (lid.group, lid.keepout) == ("fastener", False)


@pytest.mark.parametrize(
    ("zone", "match"),
    [
        (P.CarrierZone((-103.0, -95.0), (0.0, 5.0), (31.6, 35.0), 1.0, ()), "outside PCB"),
        (P.CarrierZone((-99.0, -94.0), (15.0, 23.0), (31.6, 35.0), 1.0, ()), "clears hole"),
        (P.CarrierZone((-93.2, -92.5), (17.0, 20.0), (31.6, 35.0), 1.0, ()), "by 3.30 mm"),
        (P.CARRIER_ZONES["pico2"], "'pico2' and 'bad' overlap"),  # duplicate real zone
        (P.CarrierZone((-94.0, -43.0), (10.5, 11.0), (31.6, 35.0), 1.0, ()), "overlap/touch"),
    ],
    ids=["outside_pcb", "covers_hole", "hole_near_miss", "overlaps_zone", "touches_zone"],
)
def test_validate_carrier_layout_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, zone: P.CarrierZone, match: str
) -> None:
    monkeypatch.setitem(P.CARRIER_ZONES, "bad", zone)
    with pytest.raises(ValueError, match=match):
        P._validate_carrier_layout()


def test_validate_carrier_layout_accepts_real_and_clear_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    P._validate_carrier_layout()
    # 3.5 mm from hole (-96.5, 19.0), >= 1 mm from every zone: a valid extra part passes.
    monkeypatch.setitem(
        P.CARRIER_ZONES, "ok", P.CarrierZone((-93.0, -92.5), (17.0, 20.0), (31.6, 35.0), 1.0, ())
    )
    P._validate_carrier_layout()


def test_fixture_bom_and_keepouts_match_params() -> None:
    """tests/fixtures/mass_props.json BOM + keep-outs are exactly cad.params at its printed_g."""
    parts = _fixture()["parts"]
    for sku in SKUS:
        part = parts[f"torso_{sku}"]
        assert part["bom"] == [s.to_dict() for s in P.torso_bom(sku, part["printed_g"])], sku
        assert part["keepouts"] == [k.to_dict() for k in P.torso_keepouts(sku)], sku
    head = parts["head"]
    assert head["bom"] == [s.to_dict() for s in P.head_bom(head["printed_g"])]
    assert head["keepouts"] == [k.to_dict() for k in P.head_keepouts()]
    # One shared printed cradle (plate + standoffs only) for both SKUs.
    assert parts["torso_base"]["printed_g"] == parts["torso_edge"]["printed_g"]
    assert parts["torso_base"]["min_wall_mm"] == parts["torso_edge"]["min_wall_mm"]
    cradle = _bom(_fixture(), "torso_edge", "cradle")
    cradle_h = P.BAY_PLATE_Z_MM + P.STANDOFF_HEIGHT_MM
    assert cradle["size_m"] == pytest.approx([0.064, 0.0914, cradle_h * 1e-3])
    assert {b["name"] for b in parts["torso_edge"]["bom"] if b["group"] == "electronics"} == (
        EDGE_ELECTRONICS
    )
    assert head["min_wall_mm"] >= P.MIN_WALL_MM and head["mass_kg"] * 1e3 <= 80.0
