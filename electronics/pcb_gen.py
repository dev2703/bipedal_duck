# SPDX-License-Identifier: Apache-2.0
"""Deterministic KiCad 8 PCB, project rules, and JLCPCB CPL generator (ADR-0001 Slice 8)."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping
from pathlib import Path

from cad.params import (
    CARRIER_PCB_CORNER_R_MM,
    CARRIER_PCB_HOLES_MM,
    CARRIER_PCB_X_MM,
    CARRIER_PCB_Y_MM,
    CARRIER_PCB_Z_MM,
    M25_HOLE_DIA_MM,
    STANDOFF_OD_MM,
)

from . import spec
from .footprints import FOOTPRINTS, Footprint, Pad
from .sexpr import Quoted, SexprTree, det_uuid, format_sexpr

KICAD_PCB_VERSION = 20240108
SPDX_LICENSE = "CERN-OHL-P-2.0"
GENERATOR_NAME = "bipedal_duck.pcb_gen"
STATIC_DATE = "2026-01-01"
PCB_NAME = "duck_carrier.kicad_pcb"
PRO_NAME = "duck_carrier.kicad_pro"

# Slice 8a verified placement for zoned single-part refs: ref -> (x_mm, y_mm, rot_deg).
PLACEMENT: dict[str, tuple[float, float, int]] = {
    "K_ESTOP": (2.70, 3.00, 0),
    "U_PICO2": (9.37, 52.89, 90),
    "U_BNO085": (39.90, 18.50, 90),
    "J_BATT": (14.75, 83.60, 0),
    "F_MAIN": (30.30, 82.35, 0),
}

_VALID_ROTS = frozenset({0, 90, 180, 270})
_q = Quoted


def _num(v: float) -> str:
    """Format ``v`` rounded to 1 nm without scientific notation or ``-0``."""
    rounded = round(v, 6)
    if rounded == 0.0:
        return "0"
    text = f"{rounded:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _at(x: float, y: float, rot: int = 0) -> SexprTree:
    return ["at", _num(x), _num(y), *([rot] if rot else [])]


def _prop(
    name: str, value: str, x: float, y: float, layer: str, uuid_key: str, rot: int = 0
) -> SexprTree:
    return [
        "property",
        _q(name),
        _q(value),
        _at(x, y, rot),
        ["layer", _q(layer)],
        ["uuid", _q(det_uuid(uuid_key))],
        ["effects", ["font", ["size", "0.8", "0.8"], ["thickness", "0.12"]]],
    ]


def _layers_node() -> SexprTree:
    return [
        "layers",
        [0, _q("F.Cu"), "signal"],
        [1, _q("In1.Cu"), "power"],
        [2, _q("In2.Cu"), "signal"],
        [31, _q("B.Cu"), "signal"],
        [34, _q("B.Paste"), "user"],
        [35, _q("F.Paste"), "user"],
        [36, _q("B.SilkS"), "user", _q("B.Silkscreen")],
        [37, _q("F.SilkS"), "user", _q("F.Silkscreen")],
        [38, _q("B.Mask"), "user"],
        [39, _q("F.Mask"), "user"],
        [44, _q("Edge.Cuts"), "user"],
        [46, _q("B.CrtYd"), "user", _q("B.Courtyard")],
        [47, _q("F.CrtYd"), "user", _q("F.Courtyard")],
        [48, _q("B.Fab"), "user"],
        [49, _q("F.Fab"), "user"],
    ]


def _setup_node() -> SexprTree:
    def diel(name: str, dtype: str, thick: str) -> SexprTree:
        return [
            "layer",
            _q(name),
            ["type", _q(dtype)],
            ["thickness", thick],
            ["material", _q("FR4")],
            ["epsilon_r", "4.5"],
            ["loss_tangent", "0.02"],
        ]

    return [
        "setup",
        [
            "stackup",
            ["layer", _q("F.Mask"), ["type", _q("Top Solder Mask")], ["thickness", "0.01"]],
            ["layer", _q("F.Cu"), ["type", _q("copper")], ["thickness", "0.07"]],
            diel("dielectric 1", "prepreg", "0.2"),
            ["layer", _q("In1.Cu"), ["type", _q("copper")], ["thickness", "0.0175"]],
            diel("dielectric 2", "core", "1.005"),
            ["layer", _q("In2.Cu"), ["type", _q("copper")], ["thickness", "0.0175"]],
            diel("dielectric 3", "prepreg", "0.2"),
            ["layer", _q("B.Cu"), ["type", _q("copper")], ["thickness", "0.07"]],
            ["layer", _q("B.Mask"), ["type", _q("Bottom Solder Mask")], ["thickness", "0.01"]],
            ["copper_finish", _q("ENIG")],
            ["dielectric_constraints", "no"],
        ],
        ["pad_to_mask_clearance", 0],
    ]


def _net_table() -> tuple[dict[str, int], list[SexprTree]]:
    net_names = list(spec.BOARD_NETS)
    net_ids = {name: idx for idx, name in enumerate(net_names, start=1)}
    nodes: list[SexprTree] = [["net", 0, _q("")]]
    nodes.extend(["net", idx, _q(name)] for name, idx in net_ids.items())
    return net_ids, nodes


def _pad_node(ref: str, idx: int, pad: Pad, rot: int, net_ids: Mapping[str, int]) -> SexprTree:
    layers = (
        [_q("F.Cu"), _q("F.Paste"), _q("F.Mask")]
        if pad.kind == "smd"
        else [_q("*.Cu"), _q("*.Mask")]
    )
    node: SexprTree = [
        "pad",
        _q(pad.number),
        pad.kind,
        pad.shape,
        _at(pad.x, pad.y, rot),
        ["size", _num(pad.w), _num(pad.h)],
    ]
    if pad.kind != "smd":
        if pad.drill_h > 0.0:
            node.append(["drill", "oval", _num(pad.drill), _num(pad.drill_h)])
        else:
            node.append(["drill", _num(pad.drill)])
    node.append(["layers", *layers])
    if pad.shape == "roundrect":
        node.append(["roundrect_rratio", _num(pad.roundrect_rratio)])
    net_name = spec.PAD_NETS.get(f"{ref}.{pad.number}") if pad.number else None
    if net_name is not None:
        node.append(["net", net_ids[net_name], _q(net_name)])
    node.append(["uuid", _q(det_uuid(f"pcb.pad.{ref}.{idx}.{pad.number}"))])
    return node


def _footprint_node(
    ref: str,
    part: spec.PartMeta,
    fp: Footprint,
    x: float,
    y: float,
    rot: int,
    net_ids: Mapping[str, int],
) -> SexprTree:
    x0, y0, x1, y1 = fp.courtyard
    p0 = fp.pads[0]
    pin1_cx = p0.x - p0.w / 2.0 - 0.4
    pin1_cy = p0.y
    return [
        "footprint",
        _q(part.footprint),
        ["layer", _q("F.Cu")],
        ["uuid", _q(det_uuid(f"pcb.fp.{ref}"))],
        _at(x, y, rot),
        _prop("Reference", ref, 0.0, -1.0, "F.SilkS", f"pcb.ref.{ref}", rot),
        _prop("Value", part.value, 0.0, 1.0, "F.Fab", f"pcb.val.{ref}", rot),
        ["attr", "smd" if part.asm == "smt" else "through_hole"],
        [
            "fp_rect",
            ["start", _num(x0), _num(y0)],
            ["end", _num(x1), _num(y1)],
            ["stroke", ["width", "0.05"], ["type", "default"]],
            ["fill", "none"],
            ["layer", _q("F.CrtYd")],
            ["uuid", _q(det_uuid(f"pcb.crtyd.{ref}"))],
        ],
        [
            "fp_circle",
            ["center", _num(pin1_cx), _num(pin1_cy)],
            ["end", _num(pin1_cx + 0.15), _num(pin1_cy)],
            ["stroke", ["width", "0.15"], ["type", "default"]],
            ["fill", "solid"],
            ["layer", _q("F.SilkS")],
            ["uuid", _q(det_uuid(f"pcb.pin1.{ref}"))],
        ],
        *(_pad_node(ref, idx, pad, rot, net_ids) for idx, pad in enumerate(fp.pads)),
    ]


def _mounting_hole_node(ref: str, hx: float, hy: float) -> SexprTree:
    keepout = STANDOFF_OD_MM / 2.0
    return [
        "footprint",
        _q("MountingHole:MountingHole_2.7mm_M2.5"),
        ["layer", _q("F.Cu")],
        ["uuid", _q(det_uuid(f"pcb.fp.{ref}"))],
        _at(hx, hy),
        _prop("Reference", ref, 0.0, -4.2, "F.SilkS", f"pcb.ref.{ref}"),
        _prop("Value", "M2.5", 0.0, 4.2, "F.Fab", f"pcb.val.{ref}"),
        ["attr", "through_hole"],
        [
            "fp_rect",
            ["start", _num(-keepout), _num(-keepout)],
            ["end", _num(keepout), _num(keepout)],
            ["stroke", ["width", "0.05"], ["type", "default"]],
            ["fill", "none"],
            ["layer", _q("F.CrtYd")],
            ["uuid", _q(det_uuid(f"pcb.crtyd.{ref}"))],
        ],
        [
            "pad",
            _q(""),
            "np_thru_hole",
            "circle",
            ["at", "0", "0"],
            ["size", _num(M25_HOLE_DIA_MM), _num(M25_HOLE_DIA_MM)],
            ["drill", _num(M25_HOLE_DIA_MM)],
            ["layers", _q("*.Cu"), _q("*.Mask")],
            ["uuid", _q(det_uuid(f"pcb.pad.{ref}.0"))],
        ],
    ]


def _edge_cuts_nodes() -> list[SexprTree]:
    w = CARRIER_PCB_X_MM
    h = CARRIER_PCB_Y_MM
    r = CARRIER_PCB_CORNER_R_MM
    d = r * (1.0 - 1.0 / math.sqrt(2.0))

    def line(key: str, x0: float, y0: float, x1: float, y1: float) -> SexprTree:
        return [
            "gr_line",
            ["start", _num(x0), _num(y0)],
            ["end", _num(x1), _num(y1)],
            ["stroke", ["width", "0.1"], ["type", "default"]],
            ["layer", _q("Edge.Cuts")],
            ["uuid", _q(det_uuid(f"pcb.edge.{key}"))],
        ]

    def arc(
        key: str, sx: float, sy: float, mx: float, my: float, ex: float, ey: float
    ) -> SexprTree:
        return [
            "gr_arc",
            ["start", _num(sx), _num(sy)],
            ["mid", _num(mx), _num(my)],
            ["end", _num(ex), _num(ey)],
            ["stroke", ["width", "0.1"], ["type", "default"]],
            ["layer", _q("Edge.Cuts")],
            ["uuid", _q(det_uuid(f"pcb.edge.{key}"))],
        ]

    return [
        line("top", r, 0.0, w - r, 0.0),
        arc("tr", w - r, 0.0, w - d, d, w, r),
        line("right", w, r, w, h - r),
        arc("br", w, h - r, w - d, h - d, w - r, h),
        line("bottom", w - r, h, r, h),
        arc("bl", r, h, d, h - d, 0.0, h - r),
        line("left", 0.0, h - r, 0.0, r),
        arc("tl", 0.0, r, d, d, r, 0.0),
    ]


def _silk_text_node(key: str, text: str, x: float, y: float) -> SexprTree:
    return [
        "gr_text",
        _q(text),
        _at(x, y),
        ["layer", _q("F.SilkS")],
        ["uuid", _q(det_uuid(f"pcb.text.{key}"))],
        ["effects", ["font", ["size", "1", "1"], ["thickness", "0.15"]]],
    ]


def _gnd_zone_node(gnd_id: int) -> SexprTree:
    inset = 0.5
    return [
        "zone",
        ["net", gnd_id],
        ["net_name", _q("GND")],
        ["layer", _q("In1.Cu")],
        ["uuid", _q(det_uuid("pcb.zone.gnd"))],
        ["hatch", "edge", "0.5"],
        ["connect_pads", ["clearance", "0.2"]],
        ["min_thickness", "0.2"],
        ["filled_areas_thickness", "no"],
        ["fill", ["thermal_gap", "0.3"], ["thermal_bridge_width", "0.5"]],
        [
            "polygon",
            [
                "pts",
                ["xy", _num(inset), _num(inset)],
                ["xy", _num(CARRIER_PCB_X_MM - inset), _num(inset)],
                ["xy", _num(CARRIER_PCB_X_MM - inset), _num(CARRIER_PCB_Y_MM - inset)],
                ["xy", _num(inset), _num(CARRIER_PCB_Y_MM - inset)],
            ],
        ],
    ]


def _validate_placement(placement: Mapping[str, tuple[float, float, int]]) -> None:
    for ref, (x, y, rot) in placement.items():
        if ref not in spec.BOARD_PARTS:
            raise ValueError(f"Unknown refdes in placement: {ref!r}")
        for axis, val in (("x", x), ("y", y)):
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"{ref}: {axis} must be finite, got {val!r}")
        if isinstance(rot, bool) or rot not in _VALID_ROTS:
            raise ValueError(f"{ref}: rotation must be one of {sorted(_VALID_ROTS)}, got {rot!r}")


def _render_pcb(placement: Mapping[str, tuple[float, float, int]]) -> str:
    _validate_placement(placement)
    net_ids, net_nodes = _net_table()
    footprints = [
        _footprint_node(
            ref,
            spec.BOARD_PARTS[ref],
            FOOTPRINTS[spec.BOARD_PARTS[ref].footprint],
            x,
            y,
            rot,
            net_ids,
        )
        for ref in sorted(placement)
        for x, y, rot in [placement[ref]]
    ]
    holes = [
        _mounting_hole_node(f"H{idx}", hx, hy)
        for idx, (hx, hy) in enumerate(CARRIER_PCB_HOLES_MM, start=1)
    ]
    tree: SexprTree = [
        "kicad_pcb",
        ["version", KICAD_PCB_VERSION],
        ["generator", _q(GENERATOR_NAME)],
        ["generator_version", _q("8.0")],
        ["general", ["thickness", _num(CARRIER_PCB_Z_MM)], ["legacy_teardrops", "no"]],
        ["paper", _q("A4")],
        _layers_node(),
        _setup_node(),
        *net_nodes,
        *footprints,
        *holes,
        *_edge_cuts_nodes(),
        _silk_text_node("rating", "2S 8.4V MAX", 30.0, 23.0),
        _silk_text_node("spdx", f"SPDX-License-Identifier: {SPDX_LICENSE}", 30.0, 25.0),
        _gnd_zone_node(net_ids["GND"]),
    ]
    return format_sexpr(tree) + "\n"


def _render_pro() -> str:
    data = {
        "board": {
            "design_settings": {
                "defaults": {
                    "board_outline_line_width": 0.1,
                    "copper_line_width": 0.2,
                    "copper_text_size_h": 1.0,
                    "copper_text_size_v": 1.0,
                    "copper_text_thickness": 0.15,
                    "silk_line_width": 0.15,
                    "silk_text_size_h": 0.8,
                    "silk_text_size_v": 0.8,
                    "silk_text_thickness": 0.12,
                },
                "rules": {
                    "min_clearance": 0.2,
                    "min_copper_edge_clearance": 0.5,
                    "min_hole_clearance": 0.25,
                    "min_hole_to_hole": 0.5,
                    "min_through_hole_annular_width": 0.15,
                    "min_track_width": 0.2,
                    "min_via_annular_width": 0.15,
                    "min_via_diameter": 0.6,
                    "min_via_drill": 0.3,
                },
            },
        },
        "meta": {
            "filename": PRO_NAME,
            "version": 1,
        },
        "text_variables": {
            "DATE": STATIC_DATE,
            "LICENSE": SPDX_LICENSE,
        },
    }
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def write_jlcpcb_cpl(
    path: Path,
    sku: str,
    placement: Mapping[str, tuple[float, float, int]] | None = None,
) -> Path:
    """Write JLCPCB pick-and-place CSV for populated SMT parts in ``placement``."""
    if sku not in spec.SKUS:
        raise ValueError(f"Unknown SKU {sku!r}; expected one of {spec.SKUS}")
    active = PLACEMENT if placement is None else placement
    _validate_placement(active)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[list[object]] = []
    for ref in sorted(active):
        part = spec.BOARD_PARTS[ref]
        if ref in spec.DNP[sku] or part.asm != "smt":
            continue
        x, y, rot = active[ref]
        rows.append(
            [ref, f"{x:.4f}", f"{CARRIER_PCB_Y_MM - y:.4f}", "Top", (rot + part.jlc_rot) % 360]
        )
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        writer.writerows(rows)
    return out_path


def generate(
    out_dir: str | Path,
    placement: Mapping[str, tuple[float, float, int]] | None = None,
) -> dict[str, Path]:
    """Write ``duck_carrier.kicad_pcb``, ``duck_carrier.kicad_pro``, and JLCPCB CPL files."""
    active = PLACEMENT if placement is None else placement
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    files = {
        "pcb": out_path / PCB_NAME,
        "pro": out_path / PRO_NAME,
        "cpl_base": out_path / "jlcpcb_cpl_base.csv",
        "cpl_edge": out_path / "jlcpcb_cpl_edge.csv",
    }
    files["pcb"].write_text(_render_pcb(active), encoding="utf-8")
    files["pro"].write_text(_render_pro(), encoding="utf-8")
    write_jlcpcb_cpl(files["cpl_base"], "base", active)
    write_jlcpcb_cpl(files["cpl_edge"], "edge", active)
    return files
