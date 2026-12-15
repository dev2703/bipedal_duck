# SPDX-License-Identifier: Apache-2.0
"""Pure-Python DRC, completeness check, IPC-2221 sizing and SVG for duck_carrier (ADR-0001 Slice 8).

This is the oracle for the generated ``.kicad_pcb``: it shares no code with the generator and
owns every design rule (the file's ``(setup)`` rules are never read). Geometry is exact integer
arithmetic in half-nanometres, so every half-width stays an integer. Copper primitives are
axis-aligned rectangles (rect/roundrect pads) and capsules (tracks, vias, circles, slots).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from html import escape
from itertools import combinations, product
from pathlib import Path
from typing import NamedTuple

from cad.params import (
    CARRIER_PCB_CORNER_R_MM,
    CARRIER_PCB_HOLES_MM,
    CARRIER_PCB_X_MM,
    CARRIER_PCB_Y_MM,
    CARRIER_ZONES,
    M25_HOLE_DIA_MM,
    STANDOFF_OD_MM,
    zone_pcb_rect,
)

from .sexpr import SexprTree, find_child, find_children, parse_sexpr
from .spec import BOARD_NETS, BOARD_PARTS, PAD_NETS, RAILS, SKUS, Violation

CLEARANCE_MM = 0.20
HOLE_CLEARANCE_MM = 0.25
MIN_TRACK_MM = 0.20
MIN_VIA_DRILL_MM = 0.30
MIN_VIA_DIA_MM = 0.60
MIN_ANNULAR_MM = 0.15
HOLE_TO_HOLE_MM = 0.50
EDGE_CLEARANCE_MM = 0.50
HOLE_KEEPOUT_R_MM = STANDOFF_OD_MM / 2.0
IPC_DT_C = 20.0
IPC_K_OUTER = 0.048
IPC_K_INNER = 0.024
VIA_AMPS = 1.0  # est.: 0.3 mm drill current rating
GND_PLANE_AMPS = 50.0  # est.: continuous 0.5 oz In1.Cu plane; verify plane necks in KiCad 8
CU_THICKNESS_MM = {"F.Cu": 0.070, "In1.Cu": 0.0175, "In2.Cu": 0.0175, "B.Cu": 0.070}
MOUNT_REFS = ("H1", "H2", "H3", "H4")  # H<i> sits at CARRIER_PCB_HOLES_MM[i - 1].
BOARD_THICKNESS_MM = 1.6
USB_MAX_LEN_MM, USB_MAX_SKEW_MM = 25.0, 1.0

# Footprints <= 1.5 mm tall, allowed beneath a socketed module (est. heights).
UNDER_MODULE_OK: frozenset[str] = frozenset({
    "Resistor_SMD:R_0603_1608Metric",
    "Capacitor_SMD:C_0603_1608Metric",
    "Capacitor_SMD:C_0805_2012Metric",
    "Diode_SMD:D_SOD-123",
    "Fuse:Fuse_1206_3216Metric",
    "Package_TO_SOT_SMD:SOT-23-5",
    "Package_TO_SOT_SMD:SOT-23-6",
    "Package_TO_SOT_SMD:TSOT-23-6",
    "Package_TO_SOT_SMD:TDSON-8-1",
    "Package_DFN_QFN:QFN-16-1EP_3x3mm_P0.5mm_EP1.7x1.7mm",
    "Package_DFN_QFN:Texas_S-PVQFN-N14_EP2.05x2.05mm",
})
_TALL_ZONES = ("k_estop_relay", "holdup_caps_7x1000uF", "j_batt_xt60", "f_main_clip")
_MODULE_ZONES = ("pico2", "bno085")

# (net, source pads, sink pads, rail whose largest fuse sets the current)
POWER_PATHS: tuple[tuple[str, tuple[str, ...], tuple[str, ...], str], ...] = tuple(
    (net, tuple(src.split()), tuple(dst.split()), rail)
    for net, src, dst, rail in (
        ("2S_BATT", "J_BATT.1", "F_MAIN.1 F_SBC.1", "2S_BATT"),
        ("2S_FUSED", "F_MAIN.2", "Q_RP.5", "2S_BATT"),
        ("2S_PROTECTED", "Q_RP.1 Q_RP.2 Q_RP.3", "K_ESTOP.11", "2S_BATT"),
        ("2S_SERVO", "K_ESTOP.14",
         "J_STS_L.2 J_STS_R.2 J_STS_H.2 J_STS_L2.2 J_STS_R2.2 F_ANT.1", "2S_SERVO"),
        ("2S_ANT_FUSED", "F_ANT.2", "U_ANT_BEC.5", "5V_ANTENNA_BEC"),
        ("5V_ANTENNA_BEC", "L_ANT.2", "J_ANT_L.2 J_ANT_R.2", "5V_ANTENNA_BEC"),
        ("2S_SBC_FUSED", "F_SBC.2", "Q_OR.1 Q_OR.2 Q_OR.3", "5V_SBC"),
        ("2S_SBC_HOLDUP", "Q_OR.5", "U_SBC_BUCK.4 U_SBC_BUCK.5 U_SBC_BUCK.6", "5V_SBC"),
        ("5V_SBC", "L_SBC.2", "J_SBC_PWR.1 J_SBC_PWR.2", "5V_SBC"),
        ("GND", "J_BATT.2", "J_STS_L.1 J_STS_R.1 J_STS_H.1", "2S_SERVO"),
        ("GND", "J_BATT.2", "U_SBC_BUCK.2 U_SBC_BUCK.3 U_SBC_BUCK.15", "5V_SBC"),
        ("GND", "J_BATT.2", "J_SBC_PWR.3 J_SBC_PWR.4", "5V_SBC"),
        ("GND", "J_BATT.2",
         "K_ESTOP.A2 U_PICO2.3 U_PICO2.8 U_PICO2.13 U_PICO2.18 U_PICO2.23 U_PICO2.28 "
         "U_PICO2.33 U_PICO2.38", "3V3_PICO"),
    )
)

if _bad := [p for net, a, b, _ in POWER_PATHS for p in (*a, *b) if PAD_NETS.get(p) != net]:
    raise ValueError(f"POWER_PATHS pads disagree with spec.PAD_NETS: {_bad}")
if _bad := sorted(UNDER_MODULE_OK - {p.footprint for p in BOARD_PARTS.values()}):
    raise ValueError(f"UNDER_MODULE_OK names unknown footprints: {_bad}")
if _bad := sorted((set(_TALL_ZONES) | set(_MODULE_ZONES)) - set(CARRIER_ZONES)):
    raise ValueError(f"Zone keepout lists unknown CARRIER_ZONES: {_bad}")

_CU = tuple(CU_THICKNESS_MM)
_MM = 2_000_000  # internal units (half-nanometres) per mm
_ROT = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}
_INF = float("inf")


def _u(value: str | float) -> int:
    """Convert mm to internal units, rounding to 1 nm (the result is always even)."""
    return 2 * round(float(value) * 1e6)


def _max_fuse(rail: str) -> float:
    return max(RAILS[sku][rail].fuse_a for sku in SKUS)


# -- IPC-2221 ------------------------------------------------------------------------------


def _ipc_k(layer: str) -> float:
    if layer not in CU_THICKNESS_MM:
        raise ValueError(f"Unknown copper layer {layer!r}")
    return IPC_K_OUTER if layer in ("F.Cu", "B.Cu") else IPC_K_INNER


def ipc_amps(width_mm: float, layer: str) -> float:
    """IPC-2221 current for a track: ``I = k * dT^0.44 * A^0.725`` with A in mil^2."""
    k = _ipc_k(layer)
    if width_mm <= 0:
        raise ValueError(f"Track width must be positive, got {width_mm}")
    area_mil2 = (width_mm / 0.0254) * (CU_THICKNESS_MM[layer] / 0.0254)
    return k * IPC_DT_C**0.44 * area_mil2**0.725


def ipc_width_mm(amps: float, layer: str) -> float:
    """Inverse of :func:`ipc_amps`: the track width in mm that carries ``amps``."""
    k = _ipc_k(layer)
    if amps <= 0:
        raise ValueError(f"Current must be positive, got {amps}")
    area_mil2 = (amps / (k * IPC_DT_C**0.44)) ** (1 / 0.725)
    return area_mil2 * 0.0254**2 / CU_THICKNESS_MM[layer]


def ipc_table() -> list[tuple[str, float, float, float, int]]:
    """Rows ``(net_group, fuse_max_a, single_2oz_mm, twin_fb_each_mm, min_vias)``."""
    groups = (
        ("2S_BATT/FUSED/PROTECTED", "2S_BATT"),
        ("GND", "2S_BATT"),
        ("2S_SERVO", "2S_SERVO"),
        ("5V_SBC path", "5V_SBC"),
        ("5V_ANTENNA_BEC path", "5V_ANTENNA_BEC"),
    )
    return [
        (name, amps, ipc_width_mm(amps, "F.Cu"), ipc_width_mm(amps / 2, "F.Cu"),
         math.ceil(amps / VIA_AMPS))
        for name, rail in groups
        for amps in [_max_fuse(rail)]
    ]


# -- Exact geometry ------------------------------------------------------------------------

Point = tuple[int, int]


class Shape(NamedTuple):
    """A box with corners ``a``/``b``, or the segment ``a``-``b`` inflated by ``r``."""

    a: Point
    b: Point
    r: int
    box: bool


def _box(p: Point, q: Point) -> Shape:
    (x0, x1), (y0, y1) = sorted((p[0], q[0])), sorted((p[1], q[1]))
    return Shape((x0, y0), (x1, y1), 0, True)


def _dot_at(p: Point, r: int = 0) -> Shape:
    return Shape(p, p, r, False)


def _oblong(c: Point, w: int, h: int) -> Shape:
    """Circle or oval of full size ``w`` x ``h`` centred on ``c``."""
    d = min(w, h)
    dx, dy = (w - d) // 2, (h - d) // 2
    return Shape((c[0] - dx, c[1] - dy), (c[0] + dx, c[1] + dy), d // 2, False)


def _bbox(s: Shape) -> tuple[int, int, int, int]:
    (ax, ay), (bx, by) = s.a, s.b
    return (min(ax, bx) - s.r, min(ay, by) - s.r, max(ax, bx) + s.r, max(ay, by) + s.r)


def _edges(s: Shape) -> tuple[tuple[Point, Point], ...]:
    if not s.box:
        return ((s.a, s.b),)
    (x0, y0), (x1, y1) = s.a, s.b
    c = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return tuple((c[i - 1], c[i]) for i in range(4))


def _inside(p: Point, s: Shape) -> bool:
    return s.a[0] <= p[0] <= s.b[0] and s.a[1] <= p[1] <= s.b[1]


def _cross(o: Point, a: Point, b: Point) -> int:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _dot(o: Point, a: Point, b: Point) -> int:
    return (a[0] - o[0]) * (b[0] - o[0]) + (a[1] - o[1]) * (b[1] - o[1])


def _point_near(p: Point, a: Point, b: Point, d: int) -> bool:
    """True if ``p`` is strictly closer than ``d`` to segment ``a``-``b``."""
    t, length2 = _dot(a, p, b), _dot(a, b, b)
    if t <= 0:
        return _dot(a, p, p) < d * d
    if t >= length2:
        return _dot(b, p, p) < d * d
    return _cross(a, b, p) ** 2 < d * d * length2


def _near(s: Shape, t: Shape, d: int) -> bool:
    """True if the cores of ``s`` and ``t`` (radii ignored) are strictly closer than ``d``."""
    for axis in (0, 1):
        if (min(s.a[axis], s.b[axis]) - max(t.a[axis], t.b[axis]) >= d
                or min(t.a[axis], t.b[axis]) - max(s.a[axis], s.b[axis]) >= d):
            return False
    if (s.box and _inside(t.a, s)) or (t.box and _inside(s.a, t)):
        return d > 0
    return any(
        (_cross(a, b, c) * _cross(a, b, e) < 0 and _cross(c, e, a) * _cross(c, e, b) < 0)
        or _point_near(a, c, e, d) or _point_near(b, c, e, d)
        or _point_near(c, a, b, d) or _point_near(e, a, b, d)
        for a, b in _edges(s)
        for c, e in _edges(t)
    )


def _closer(s: Shape, t: Shape, gap: int) -> bool:
    """True if the copper edges of ``s`` and ``t`` are strictly closer than ``gap``."""
    return _near(s, t, s.r + t.r + gap)


def _contains(s: Shape, p: Point) -> bool:
    """True if ``p`` lies in the copper of ``s``, within 1 nm."""
    return _near(s, _dot_at(p), s.r + 3)


def _same(p: Point, q: Point) -> bool:
    return abs(p[0] - q[0]) <= 2 and abs(p[1] - q[1]) <= 2


def _close_pairs(shapes: list[Shape], gap: int) -> Iterator[tuple[int, int]]:
    """Yield index pairs closer than ``gap``, using a 1 mm spatial bucket grid."""
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)

    def cells(x0: int, y0: int, x1: int, y1: int) -> Iterator[tuple[int, int]]:
        return product(range(x0 // _MM, x1 // _MM + 1), range(y0 // _MM, y1 // _MM + 1))

    for j, shape in enumerate(shapes):
        x0, y0, x1, y1 = _bbox(shape)
        near = {i for c in cells(x0 - gap, y0 - gap, x1 + gap, y1 + gap) for i in grid.get(c, ())}
        yield from ((i, j) for i in sorted(near) if _closer(shapes[i], shape, gap))
        for c in cells(x0, y0, x1, y1):
            grid[c].append(j)


def _xy_mm(p: Point) -> str:
    return f"({p[0] / _MM:g}, {p[1] / _MM:g})"


# -- Board model ---------------------------------------------------------------------------


class Pad(NamedTuple):
    ref: str
    number: str
    kind: str
    center: Point
    size: Point  # board-frame (w, h)
    shape: Shape
    layers: tuple[str, ...]  # copper layers only; empty for NPTH and paste-only pads
    net: str
    hole: Shape | None

    @property
    def label(self) -> str:
        return f"{self.ref}.{self.number}@{_xy_mm(self.center)}"


class Part(NamedTuple):
    ref: str
    name: str
    layer: str
    at: Point
    rot: float
    courtyards: tuple[Shape, ...]
    pads: tuple[Pad, ...]


class Track(NamedTuple):
    a: Point
    b: Point
    width: int
    layer: str
    net: str

    @property
    def shape(self) -> Shape:
        return Shape(self.a, self.b, self.width // 2, False)

    @property
    def label(self) -> str:
        return f"track {self.net} {_xy_mm(self.a)}-{_xy_mm(self.b)}"


class Via(NamedTuple):
    at: Point
    size: int
    drill: int
    layers: tuple[str, ...]
    net: str

    @property
    def shape(self) -> Shape:
        return _dot_at(self.at, self.size // 2)

    @property
    def label(self) -> str:
        return f"via {self.net} {_xy_mm(self.at)}"


class Board(NamedTuple):
    root: SexprTree
    copper: tuple[str, ...]  # copper layer names from the layer table
    stackup: dict[str, float]  # layer -> thickness in mm
    outline: tuple[tuple[str, tuple[Point, ...]], ...]  # Edge.Cuts (tag, (start, [mid,] end))
    nets: tuple[tuple[int, str], ...]
    net_refs: tuple[tuple[str, int, str | None], ...]  # (where, id, name written next to it)
    parts: tuple[Part, ...]
    tracks: tuple[Track, ...]
    vias: tuple[Via, ...]
    zones: tuple[tuple[str, str, tuple[Point, ...]], ...]  # (layer, net, polygon)
    gnd_zone_filled: bool
    stray: tuple[str, ...]  # copper this checker cannot model

    def pads(self) -> list[Pad]:
        return [pad for part in self.parts for pad in part.pads]


def _value(node: SexprTree, tag: str, default: str = "") -> str:
    child = find_child(node, tag)
    return default if child is None else str(child[1])


def _point(node: SexprTree, tag: str) -> Point:
    child = find_child(node, tag)
    return (_u(child[1]), _u(child[2]))


def _angle(node: SexprTree) -> float:
    at = find_child(node, "at")
    return float(at[3]) % 360 if len(at) > 3 else 0.0


def _placed(origin: Point, rot: float, x: int, y: int) -> Point:
    """KiCad's CCW-on-screen rotation (y down) for quarter turns."""
    c, s = _ROT[round(rot / 90) * 90 % 360]
    return (origin[0] + x * c + y * s, origin[1] - x * s + y * c)


def _load_pad(node: SexprTree, ref: str, origin: Point, rot: float) -> Pad:
    number, kind, form = str(node[1]), node[2], node[3]
    if kind not in ("smd", "thru_hole", "np_thru_hole"):
        raise ValueError(f"{ref}.{number}: unsupported pad kind {kind!r}")
    if form not in ("rect", "roundrect", "circle", "oval"):
        raise ValueError(f"{ref}.{number}: unsupported pad shape {form!r}")
    angle = _angle(node)  # absolute: already includes the footprint rotation
    if angle % 90:
        raise ValueError(f"{ref}.{number}: pad angle {angle:g} is not a quarter turn")
    swap = angle % 180 == 90
    center = _placed(origin, rot, *_point(node, "at"))
    w, h = _point(node, "size")
    w, h = (h, w) if swap else (w, h)
    if form in ("rect", "roundrect"):
        shape = _box((center[0] - w // 2, center[1] - h // 2),
                     (center[0] + w // 2, center[1] + h // 2))
    else:
        shape = _oblong(center, w, h)
    hole = None
    if (drill := find_child(node, "drill")) is not None:
        if find_child(drill, "offset") is not None:
            raise ValueError(f"{ref}.{number}: drill offsets are unsupported")
        dw, dh = (drill[2], drill[3]) if drill[1] == "oval" else (drill[1], drill[1])
        dw, dh = (dh, dw) if swap else (dw, dh)
        hole = _oblong(center, _u(dw), _u(dh))
    names = find_child(node, "layers")[1:]
    if kind == "np_thru_hole":
        layers: tuple[str, ...] = ()
    elif kind == "thru_hole" or "*.Cu" in names:
        layers = _CU
    else:
        both = ("F.Cu", "B.Cu") if "F&B.Cu" in names else ()
        layers = tuple(x for x in _CU if x in names or x in both)
    net = find_child(node, "net")
    return Pad(ref, number, kind, center, (w, h), shape, layers,
               "" if net is None else str(net[2]), hole)


def _load_part(node: SexprTree) -> Part:
    props = {str(p[1]): str(p[2]) for p in find_children(node, "property")}
    ref = props["Reference"]
    at, rot = _point(node, "at"), _angle(node)
    courts = tuple(
        _box(_placed(at, rot, *_point(r, "start")), _placed(at, rot, *_point(r, "end")))
        for r in find_children(node, "fp_rect")
        if _value(r, "layer") == "F.CrtYd"
    )
    pads = tuple(_load_pad(p, ref, at, rot) for p in find_children(node, "pad"))
    return Part(ref, str(node[1]), _value(node, "layer"), at, rot, courts, pads)


def _edge_cuts(root: SexprTree) -> Iterator[tuple[str, tuple[Point, ...]]]:
    for node in root:
        if isinstance(node, list) and node and _value(node, "layer") == "Edge.Cuts":
            tags = {"gr_line": ("start", "end"), "gr_arc": ("start", "mid", "end")}.get(node[0])
            yield str(node[0]), tuple(_point(node, t) for t in tags or ())


def _load(path: str | Path) -> Board:
    root = parse_sexpr(Path(path).read_text(encoding="utf-8"))
    if root[0] != "kicad_pcb":
        raise ValueError(f"Root is {root[0]!r}, not kicad_pcb")
    nets = tuple((int(n[1]), str(n[2])) for n in find_children(root, "net"))
    names = dict(nets)
    net_refs: list[tuple[str, int, str | None]] = []

    def net_of(node: SexprTree, where: str) -> str:
        net_id = int(_value(node, "net", "0"))
        net_refs.append((where, net_id, None))
        return names.get(net_id, f"?{net_id}")

    tracks = tuple(
        Track(_point(s, "start"), _point(s, "end"), _u(_value(s, "width")), _value(s, "layer"),
              net_of(s, "segment"))
        for s in find_children(root, "segment")
    )
    vias = tuple(
        Via(_point(v, "at"), _u(_value(v, "size")), _u(_value(v, "drill")),
            tuple(map(str, find_child(v, "layers")[1:])), net_of(v, "via"))
        for v in find_children(root, "via")
    )
    if any(t.width <= 0 for t in tracks):
        raise ValueError("segment width must be positive")
    table = find_child(root, "layers") or []
    copper = tuple(str(e[1]) for e in table[1:] if str(e[1]).endswith(".Cu"))
    stack = find_child(find_child(root, "setup") or [], "stackup") or []
    stackup = {
        str(e[1]): float(_value(e, "thickness", "0")) for e in find_children(stack, "layer")
    }
    zone_rows = [(_value(z, "layer"), net_of(z, "zone"), z) for z in find_children(root, "zone")]
    zones = tuple(
        (
            layer,
            net,
            tuple(
                (_u(p[1]), _u(p[2]))
                for p in find_children(find_child(find_child(z, "polygon"), "pts"), "xy")
            ),
        )
        for layer, net, z in zone_rows
    )
    gnd_zones = [z for layer, net, z in zone_rows if layer == "In1.Cu" and net == "GND"]
    gnd_zone_filled = bool(gnd_zones) and all(
        bool(find_children(z, "filled_polygon")) for z in gnd_zones
    )
    footprints = find_children(root, "footprint")
    parts = tuple(_load_part(f) for f in footprints)
    for part, node in zip(parts, footprints, strict=True):
        for pad in find_children(node, "pad"):
            if (net := find_child(pad, "net")) is not None:
                net_refs.append((f"{part.ref}.{pad[1]}", int(net[1]), str(net[2])))
    graphics = [c for n in (root, *footprints) for c in n if isinstance(c, list) and c]
    stray = tuple(
        f"{c[0]} on {_value(c, 'layer')}"
        for c in graphics
        if c[0] == "arc"
        or (str(c[0]).startswith(("gr_", "fp_")) and _value(c, "layer").endswith(".Cu"))
        or (str(c[0]).startswith("fp_") and _value(c, "layer") == "Edge.Cuts")
    )
    return Board(root, copper, stackup, tuple(_edge_cuts(root)), nets, tuple(net_refs), parts,
                 tracks, vias, zones, gnd_zone_filled, stray)


# -- DRC rules -----------------------------------------------------------------------------


def _rule_parse(board: Board) -> Iterator[Violation]:
    if (version := _value(board.root, "version")) != "20240108":
        yield Violation("parse", "version", f"expected 20240108, got {version!r}")
    if board.copper != _CU:
        yield Violation("parse", "layers", f"copper layers must be {_CU}, got {board.copper}")
    thickness = board.stackup
    for layer, want in CU_THICKNESS_MM.items():
        if thickness.get(layer) != want:
            yield Violation("parse", layer, f"stackup needs {want} mm, got {thickness.get(layer)}")
    total = sum(thickness.values())
    if round(abs(total - BOARD_THICKNESS_MM), 6) > 0.001:
        yield Violation("parse", "stackup", f"total {total:g} mm, expected {BOARD_THICKNESS_MM}")


def _outline_elements() -> list[tuple[str, tuple[Point, ...]]]:
    """The canonical 60 x 88 mm, r = 2 mm outline as ``(tag, (start, [mid,] end))``."""
    w, h, r = CARRIER_PCB_X_MM, CARRIER_PCB_Y_MM, CARRIER_PCB_CORNER_R_MM
    k = r * (1 - math.sqrt(0.5))
    elements = [
        ("gr_line", ((r, 0), (w - r, 0))),
        ("gr_line", ((w, r), (w, h - r))),
        ("gr_line", ((w - r, h), (r, h))),
        ("gr_line", ((0, h - r), (0, r))),
        ("gr_arc", ((0, r), (k, k), (r, 0))),
        ("gr_arc", ((w - r, 0), (w - k, k), (w, r))),
        ("gr_arc", ((w, h - r), (w - k, h - k), (w - r, h))),
        ("gr_arc", ((r, h), (k, h - k), (0, h - r))),
    ]
    return [(tag, tuple((_u(x), _u(y)) for x, y in pts)) for tag, pts in elements]


def _same_element(tag: str, pts: tuple[Point, ...], want: tuple[Point, ...]) -> bool:
    """Endpoints match to 1 nm in either direction; an arc midpoint to 1 um (rounded atoms)."""
    ends = (pts[0], pts[-1])
    if not any(_same(ends[0], a) and _same(ends[1], b)
               for a, b in ((want[0], want[-1]), (want[-1], want[0]))):
        return False
    return tag != "gr_arc" or all(abs(p - q) <= _u(0.001) for p, q in zip(pts[1], want[1],
                                                                          strict=True))


def _rule_outline(board: Board) -> Iterator[Violation]:
    left = list(board.outline)
    for tag, want in _outline_elements():
        match = next((i for i, (t, pts) in enumerate(left)
                      if t == tag and _same_element(tag, pts, want)), None)
        if match is None:
            where = f"{_xy_mm(want[0])}-{_xy_mm(want[-1])}"
            yield Violation("outline", where, f"missing {tag} of the closed r=2 outline")
        else:
            del left[match]
    for tag, pts in left:
        yield Violation("outline", " ".join(map(_xy_mm, pts)), f"unexpected {tag} on Edge.Cuts")


def _rule_nets(board: Board) -> Iterator[Violation]:
    ids, names = [i for i, _ in board.nets], [n for _, n in board.nets]
    want = {"", *BOARD_NETS}
    for name in sorted(want - set(names)):
        yield Violation("nets", name or '""', "net missing from the net table")
    for name in sorted(set(names) - want):
        yield Violation("nets", name, "net is not in BOARD_NETS")
    for label, values in (("id", ids), ("name", names)):
        for value, count in sorted(Counter(values).items()):
            if count > 1:
                yield Violation("nets", str(value), f"duplicate net {label}")
    table = dict(board.nets)
    if table.get(0) != "":
        yield Violation("nets", "0", 'net 0 must be ""')
    for where, net_id, name in board.net_refs:
        if net_id not in table or (name is not None and table[net_id] != name):
            yield Violation("nets", where, f"net {net_id} {name or ''} disagrees with the table")


def _rule_parity(board: Board) -> Iterator[Violation]:
    refs = Counter(p.ref for p in board.parts)
    for ref, count in sorted(refs.items()):
        if count > 1:
            yield Violation("parity", ref, f"placed {count} times")
    for ref in MOUNT_REFS:
        if ref not in refs:
            yield Violation("parity", ref, "mounting hole is missing")
    for part in board.parts:
        if part.ref not in BOARD_PARTS and part.ref not in MOUNT_REFS:
            yield Violation("parity", part.ref, "ref is not in BOARD_PARTS or the mounting holes")
            continue
        if part.layer != "F.Cu":
            yield Violation("parity", part.ref, f"must be on F.Cu, not {part.layer!r}")
        if part.rot not in _ROT:
            yield Violation("parity", part.ref, f"rotation {part.rot:g} is not a quarter turn")
        if part.ref in MOUNT_REFS:
            x, y = CARRIER_PCB_HOLES_MM[MOUNT_REFS.index(part.ref)]
            if max(abs(part.at[0] - _u(x)), abs(part.at[1] - _u(y))) > 2:
                yield Violation("parity", part.ref, f"must sit at ({x:g}, {y:g})")
            hole = _dot_at(part.at, _u(M25_HOLE_DIA_MM) // 2)
            if not any(p.kind == "np_thru_hole" and p.hole == hole for p in part.pads):
                yield Violation("parity", part.ref, f"needs a {M25_HOLE_DIA_MM} mm NPTH at origin")
        elif part.name != BOARD_PARTS[part.ref].footprint:
            want = BOARD_PARTS[part.ref].footprint
            yield Violation("parity", part.ref, f"footprint {part.name!r}, expected {want!r}")
        nets = {k.split(".", 1)[1]: v for k, v in PAD_NETS.items() if k.startswith(part.ref + ".")}
        present = {p.number for p in part.pads if p.layers}
        for number in sorted(set(nets) - present):
            yield Violation("parity", f"{part.ref}.{number}", "copper pad is missing")
        for pad in part.pads:
            if pad.net != nets.get(pad.number, ""):
                want = nets.get(pad.number, "")
                yield Violation("parity", pad.label, f"net {pad.net!r}, expected {want!r}")


def _overlap(s: Shape, t: Shape) -> bool:
    """Positive-area intersection of two boxes (touching is allowed)."""
    return all(s.a[i] < t.b[i] and t.a[i] < s.b[i] for i in (0, 1))


def _rule_courtyard(board: Board) -> Iterator[Violation]:
    edge = _box((0, 0), (_u(CARRIER_PCB_X_MM), _u(CARRIER_PCB_Y_MM)))
    for part in board.parts:
        if not part.courtyards:
            yield Violation("courtyard", part.ref, "no F.CrtYd fp_rect")
        for court in part.courtyards:
            if not (_inside(court.a, edge) and _inside(court.b, edge)):
                yield Violation("courtyard", part.ref, "courtyard leaves the board")
    for a, b in combinations(board.parts, 2):
        if any(_overlap(s, t) for s, t in product(a.courtyards, b.courtyards)):
            yield Violation("courtyard", f"{a.ref}/{b.ref}", "courtyards overlap")


def _copper(board: Board) -> list[tuple[Shape, tuple[str, ...], str, str]]:
    """Every conductor as ``(shape, layers, net, label)``."""
    return [
        *((p.shape, p.layers, p.net, p.label) for p in board.pads() if p.layers),
        *((t.shape, (t.layer,), t.net, t.label) for t in board.tracks),
        *((v.shape, _CU, v.net, v.label) for v in board.vias),
    ]


def _rule_hole_keepout(board: Board) -> Iterator[Violation]:
    radius = _u(HOLE_KEEPOUT_R_MM)
    for x, y in CARRIER_PCB_HOLES_MM:
        hole, at = _dot_at((_u(x), _u(y))), f"hole ({x:g}, {y:g})"
        for part in board.parts:
            if part.ref not in MOUNT_REFS and any(_near(c, hole, radius) for c in part.courtyards):
                yield Violation("hole_keepout", part.ref, f"courtyard enters {at}")
        for shape, _, _, label in _copper(board):
            if _closer(shape, hole, radius):
                yield Violation("hole_keepout", label, f"copper enters {at}")


def _rule_zone(board: Board) -> Iterator[Violation]:
    for name, zone in CARRIER_ZONES.items():
        x0, y0, x1, y1 = (_u(v) for v in zone_pcb_rect(name))
        rect = _box((x0, y0), (x1, y1))
        for part in board.parts:
            if part.ref in zone.refs:
                for pad in part.pads:
                    if not _inside(pad.center, rect):
                        yield Violation("zone", pad.label, f"pad centre is outside zone {name}")
            elif part.ref not in MOUNT_REFS and (
                name in _TALL_ZONES
                or (name in _MODULE_ZONES and part.name not in UNDER_MODULE_OK)
            ) and any(_overlap(c, rect) for c in part.courtyards):
                yield Violation("zone", part.ref, f"courtyard intrudes into zone {name}")


def _rule_clearance(board: Board) -> Iterator[Violation]:
    copper = _copper(board)
    seen: set[tuple[int, int]] = set()
    for layer in _CU:
        on_layer = [i for i, item in enumerate(copper) if layer in item[1]]
        for a, b in _close_pairs([copper[i][0] for i in on_layer], _u(CLEARANCE_MM)):
            pair = (on_layer[a], on_layer[b])
            (_, _, net_a, label_a), (_, _, net_b, label_b) = copper[pair[0]], copper[pair[1]]
            if pair not in seen and (net_a != net_b or not net_a):
                seen.add(pair)
                yield Violation("clearance", f"{label_a} / {label_b}",
                                f"closer than {CLEARANCE_MM} mm on {layer}")
    hole_gap = _u(HOLE_CLEARANCE_MM)
    for pad in board.pads():
        if pad.kind == "np_thru_hole" and pad.hole is not None:
            for shape, _, _, label in copper:
                if _closer(shape, pad.hole, hole_gap):
                    yield Violation("clearance", f"{label} / {pad.label}",
                                    f"closer than {HOLE_CLEARANCE_MM} mm to NPTH")


def _extremes(s: Shape) -> list[tuple[Point, int]]:
    """Discs whose convex hull is the shape."""
    return [(a, 0) for a, _ in _edges(s)] if s.box else [(s.a, s.r), (s.b, s.r)]


def _within_edge(p: Point, r: int) -> bool:
    """Is the disc at ``p`` at least EDGE_CLEARANCE_MM inside the rounded outline?"""
    corner = _u(CARRIER_PCB_CORNER_R_MM)
    inner = _box((corner, corner),
                 (_u(CARRIER_PCB_X_MM) - corner, _u(CARRIER_PCB_Y_MM) - corner))
    need = r + _u(EDGE_CLEARANCE_MM)
    if _inside(p, inner):
        depth = min(p[0] - inner.a[0], inner.b[0] - p[0], p[1] - inner.a[1], inner.b[1] - p[1])
        return depth + corner >= need
    d2 = sum(max(inner.a[i] - p[i], 0, p[i] - inner.b[i]) ** 2 for i in (0, 1))
    return need <= corner and d2 <= (corner - need) ** 2


def _rule_edge(board: Board) -> Iterator[Violation]:
    for shape, _, _, label in _copper(board):
        if not all(_within_edge(p, r) for p, r in _extremes(shape)):
            yield Violation("edge", label, f"copper within {EDGE_CLEARANCE_MM} mm of the edge")
    for pad in board.pads():
        if pad.kind == "np_thru_hole" and pad.hole is not None:
            if not all(_within_edge(p, r) for p, r in _extremes(pad.hole)):
                yield Violation(
                    "edge", pad.label, f"hole within {EDGE_CLEARANCE_MM} mm of the edge"
                )


def _rule_drill(board: Board) -> Iterator[Violation]:
    ring = _u(MIN_ANNULAR_MM)
    for via in board.vias:
        if via.drill < _u(MIN_VIA_DRILL_MM):
            yield Violation("drill", via.label, f"via drill below {MIN_VIA_DRILL_MM} mm")
        if via.size < _u(MIN_VIA_DIA_MM):
            yield Violation("drill", via.label, f"via diameter below {MIN_VIA_DIA_MM} mm")
        if via.size - via.drill < 2 * ring:
            yield Violation("drill", via.label, f"annular ring below {MIN_ANNULAR_MM} mm")
        if set(via.layers) != {"F.Cu", "B.Cu"}:
            yield Violation("drill", via.label, "only F.Cu-B.Cu through vias are supported")
    for pad in board.pads():
        if pad.kind != "smd" and pad.hole is None:
            yield Violation("drill", pad.label, "through-hole pad has no drill")
        elif pad.kind == "thru_hole":
            x0, y0, x1, y1 = _bbox(pad.hole)
            if min(pad.size[0] - (x1 - x0), pad.size[1] - (y1 - y0)) < 2 * ring:
                yield Violation("drill", pad.label, f"annular ring below {MIN_ANNULAR_MM} mm")
    holes = [(p.hole, p.label) for p in board.pads() if p.hole is not None]
    holes += [(_dot_at(v.at, v.drill // 2), v.label) for v in board.vias]
    for a, b in _close_pairs([h for h, _ in holes], _u(HOLE_TO_HOLE_MM)):
        yield Violation("drill", f"{holes[a][1]} / {holes[b][1]}",
                        f"hole walls closer than {HOLE_TO_HOLE_MM} mm")


def _rule_track(board: Board) -> Iterator[Violation]:
    for track in board.tracks:
        if track.width < _u(MIN_TRACK_MM):
            yield Violation("track", track.label, f"narrower than {MIN_TRACK_MM} mm")
        if track.layer not in _CU or track.layer == "In1.Cu":
            yield Violation("track", track.label, f"tracks are not allowed on {track.layer!r}")
        if _same(track.a, track.b):
            yield Violation("track", track.label, "zero-length segment")
    for layer, net, _ in board.zones:
        if layer != "In1.Cu" or net != "GND":
            yield Violation("track", f"zone {net} {layer!r}", "only an In1.Cu GND zone is allowed")
    for what in board.stray:
        yield Violation("track", what, "unsupported copper geometry")
    lengths = {
        net: sum(math.dist(t.a, t.b) for t in board.tracks if t.net == net) / _MM
        for net in ("USB_DP", "USB_DM")
    }
    if all(lengths.values()):
        for net, length in lengths.items():
            if length >= USB_MAX_LEN_MM:
                yield Violation("track", net, f"{length:.2f} mm, must be < {USB_MAX_LEN_MM}")
        if (skew := abs(lengths["USB_DP"] - lengths["USB_DM"])) >= USB_MAX_SKEW_MM:
            yield Violation("track", "USB_DP/USB_DM", f"skew {skew:.2f} mm >= {USB_MAX_SKEW_MM}")


# -- Connectivity and ampacity -------------------------------------------------------------

Node = tuple


def _graph(board: Board, net: str) -> list[tuple[Node, Node, float]]:
    """Undirected ``(node, node, amps)`` edges for one net; pads are ``("pad", index)``."""
    pads = [(i, p) for i, p in enumerate(board.pads()) if p.net == net and p.layers]
    vias = [(k, v) for k, v in enumerate(board.vias) if v.net == net]
    edges: list[tuple[Node, Node, float]] = []
    ends: dict[str, list[Point]] = defaultdict(list)
    radius: dict[Node, int] = defaultdict(int)  # widest track half-width at each end node

    def end(layer: str, p: Point, half: int) -> Node:
        found = next((q for q in ends[layer] if _same(p, q)), None)
        if found is None:
            ends[layer].append(found := p)
        node = ("end", layer, found)
        radius[node] = max(radius[node], half)
        return node

    for t in board.tracks:
        if t.net == net and t.layer in _CU:
            half = t.width // 2
            amps = ipc_amps(t.width / _MM, t.layer)
            edges.append((end(t.layer, t.a, half), end(t.layer, t.b, half), amps))
    for node, half in radius.items():
        _, layer, p = node
        edges += [(node, ("pad", i), _INF) for i, pad in pads
                  if layer in pad.layers and _contains(pad.shape, p)]
        # A via inside the track's end disc (or under the end point) is stitched to it.
        edges += [(node, ("via", k, layer), _INF) for k, via in vias
                  if _near(_dot_at(via.at), _dot_at(p), max(half, via.size // 2) + 3)]
    for k, via in vias:
        for layer in _CU:
            edges.append((("via", k, layer), ("hub", k), VIA_AMPS))
            edges += [(("via", k, layer), ("pad", i), _INF) for i, pad in pads
                      if layer in pad.layers and _contains(pad.shape, via.at)]
    edges += [
        (("pad", i), ("pad", j), _INF)
        for (i, a), (j, b) in combinations(pads, 2)
        if set(a.layers) & set(b.layers) and _closer(a.shape, b.shape, 1)
    ]
    return edges


def _max_flow(
    edges: list[tuple[Node, Node, float]], sources: list[Node], sinks: list[Node]
) -> float:
    """Edmonds-Karp from a super-source over ``sources`` to a super-sink over ``sinks``."""
    cap: dict[Node, dict[Node, float]] = defaultdict(dict)

    def add(u: Node, v: Node, forward: float, back: float) -> None:
        cap[u][v] = cap[u].get(v, 0.0) + forward
        cap[v][u] = cap[v].get(u, 0.0) + back

    src, dst = ("src",), ("dst",)
    for u, v, amps in edges:
        add(u, v, amps, amps)
    for node in sources:
        add(src, node, _INF, 0.0)
    for node in sinks:
        add(node, dst, _INF, 0.0)
    flow = 0.0
    while True:
        prev: dict[Node, Node] = {src: src}
        queue = deque([src])
        while queue and dst not in prev:
            u = queue.popleft()
            for v, amps in cap[u].items():
                if v not in prev and amps > 1e-9:
                    prev[v] = u
                    queue.append(v)
        if dst not in prev:
            return flow
        path, node = [], dst
        while node != src:
            path.append((prev[node], node))
            node = prev[node]
        push = min(cap[u][v] for u, v in path)
        if push == _INF:
            return _INF
        for u, v in path:
            cap[u][v] -= push
            cap[v][u] += push
        flow += push


def _rule_ampacity(board: Board) -> Iterator[Violation]:
    index: dict[str, list[Node]] = defaultdict(list)
    for i, pad in enumerate(board.pads()):
        index[f"{pad.ref}.{pad.number}"].append(("pad", i))
    plane_on = _plane(board)[0]
    has_gnd_copper = bool(plane_on) or any(
        x.net == "GND" for x in (*board.tracks, *board.vias)
    )
    for net, sources, sinks, rail in POWER_PATHS:
        src_nodes = [n for s in sources for n in index[s]]
        sink_nodes = [n for s in sinks for n in index[s]]
        if net == "GND":
            if not src_nodes or not sink_nodes or not has_gnd_copper:
                continue
            edges = _graph(board, net) + [(u, ("plane",), GND_PLANE_AMPS) for u in plane_on]
        else:
            if not any(t.net == net for t in board.tracks):
                continue  # unrouted nets are completeness() findings
            edges = _graph(board, net)
        need = _max_fuse(rail)
        flow = _max_flow(edges, src_nodes, sink_nodes)
        if flow < need - 1e-6:
            yield Violation("ampacity", net, f"carries {flow:.2f} A, needs {need:g} A")


def _is_bend(a: Track, b: Track) -> bool:
    """Segments sharing exactly one endpoint and leaving it at 90 degrees or wider."""
    shared = [(p, q, r, s) for p, q in ((a.a, a.b), (a.b, a.a))
              for r, s in ((b.a, b.b), (b.b, b.a)) if _same(p, r)]
    return len(shared) == 1 and _dot(shared[0][0], shared[0][1], shared[0][3]) <= 0


def _rule_ampacity_stack(board: Board) -> Iterator[Violation]:
    """Stacked narrow copper over-credits IPC current, so power tracks must stay apart."""
    for net in dict.fromkeys(p[0] for p in POWER_PATHS):
        for layer in _CU:
            tracks = [t for t in board.tracks if t.net == net and t.layer == layer]
            for a, b in _close_pairs([t.shape for t in tracks], _u(CLEARANCE_MM)):
                if not _is_bend(tracks[a], tracks[b]):
                    yield Violation("ampacity_stack", f"{tracks[a].label} / {tracks[b].label}",
                                    f"stacked or closer than {CLEARANCE_MM} mm on {layer}")


_RULES = (
    _rule_parse, _rule_outline, _rule_nets, _rule_parity, _rule_courtyard, _rule_hole_keepout,
    _rule_zone, _rule_clearance, _rule_edge, _rule_drill, _rule_track, _rule_ampacity,
    _rule_ampacity_stack,
)
_LOAD_ERRORS = (ValueError, TypeError, IndexError, KeyError)


def drc(pcb_path: str | Path) -> list[Violation]:
    """Run every design rule; an unreadable board is a single ``parse`` violation."""
    path = Path(pcb_path)
    try:
        board = _load(path)
    except _LOAD_ERRORS as exc:
        return [Violation("parse", str(path), f"{type(exc).__name__}: {exc}")]
    return [violation for rule in _RULES for violation in rule(board)]


# -- Completeness --------------------------------------------------------------------------


def _plane_cells(shape: Shape, grow: int, step: int, size: Point) -> Iterator[Point]:
    """Raster cells whose centre lies within ``grow`` of the shape's copper."""
    x0, y0, x1, y1 = _bbox(shape)
    columns = range(max(0, (x0 - grow) // step), min(size[0], (x1 + grow) // step + 1))
    rows = range(max(0, (y0 - grow) // step), min(size[1], (y1 + grow) // step + 1))
    for i, j in product(columns, rows):
        if _near(shape, _dot_at((i * step + step // 2, j * step + step // 2)), shape.r + grow + 1):
            yield (i, j)


def _plane(board: Board) -> tuple[list[Node], list[int]]:
    """Flood the In1.Cu GND zone on a 0.1 mm raster.

    Returns ``(nodes, off)`` with every GND barrel node on the main island plus pad indices
    (or ``-1 - via_index``) stranded off it.
    """
    polygons = [poly for layer, net, poly in board.zones if layer == "In1.Cu" and net == "GND"]
    if not polygons:
        return [], []
    step = _u(0.1)
    size = (_u(CARRIER_PCB_X_MM) // step, _u(CARRIER_PCB_Y_MM) // step)
    free: set[Point] = set()
    for poly in polygons:
        for j in range(size[1]):
            y = j * step + step // 2
            xs = sorted(
                a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1])
                for a, b in zip(poly, poly[1:] + poly[:1], strict=True)
                if (a[1] > y) != (b[1] > y)
            )
            for x0, x1 in zip(xs[::2], xs[1::2], strict=True):
                first = math.ceil((x0 - step // 2) / step)
                free.update((i, j) for i in range(first, int((x1 - step // 2) // step) + 1))
    cu_gap = _u(CLEARANCE_MM)
    hole_gap = _u(HOLE_CLEARANCE_MM)
    for shape in [p.shape for p in board.pads() if "In1.Cu" in p.layers and p.net != "GND"] + [
        v.shape for v in board.vias if v.net != "GND"
    ]:
        free.difference_update(_plane_cells(shape, cu_gap, step, size))
    for pad in board.pads():
        if pad.kind == "np_thru_hole" and pad.hole is not None:
            free.difference_update(_plane_cells(pad.hole, hole_gap, step, size))

    island: dict[Point, int] = {}
    for start in sorted(free):
        if start in island:
            continue
        island[start] = label = len(island)
        stack = [start]
        while stack:
            i, j = stack.pop()
            for cell in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if cell in free and cell not in island:
                    island[cell] = label
                    stack.append(cell)

    barrels = [(i, ("pad", i), p.shape) for i, p in enumerate(board.pads())
               if p.net == "GND" and "In1.Cu" in p.layers]
    barrels += [(-1 - k, ("via", k, "In1.Cu"), v.shape)
                for k, v in enumerate(board.vias) if v.net == "GND"]
    touched = [
        (key, node, {island[c] for c in _plane_cells(shape, 0, step, size) if c in island})
        for key, node, shape in barrels
    ]
    counts = Counter(label for _, _, labels in touched for label in labels)
    main = max(counts, key=counts.__getitem__, default=None)
    on = [node for _, node, labels in touched if main in labels]
    return on, [key for key, _, labels in touched if main not in labels]


def _root(parent: dict[Node, Node], node: Node) -> Node:
    while parent.setdefault(node, node) != node:
        parent[node] = node = parent[parent[node]]
    return node


def completeness(pcb_path: str | Path) -> list[Violation]:
    """Report unplaced ``BOARD_PARTS``, unrouted nets, and unfilled ``In1.Cu`` GND zone."""
    path = Path(pcb_path)
    try:
        board = _load(path)
    except _LOAD_ERRORS as exc:
        return [Violation("parse", str(path), f"{type(exc).__name__}: {exc}")]
    placed = {p.ref for p in board.parts}
    found = [Violation("unplaced", ref, f"{part.footprint} is not on the board")
             for ref, part in BOARD_PARTS.items() if ref not in placed]
    if not board.gnd_zone_filled:
        found.append(
            Violation("unfilled", "In1.Cu", "GND zone has no filled_polygon (refill in KiCad 8)")
        )
    pads = board.pads()
    nets: dict[str, list[int]] = defaultdict(list)
    for i, pad in enumerate(pads):
        if pad.net and pad.layers:
            nets[pad.net].append(i)
    plane, stranded = _plane(board)
    for key in stranded:
        label = pads[key].label if key >= 0 else board.vias[-1 - key].label
        found.append(Violation("unrouted", "GND", f"{label} is off the main In1.Cu plane island"))
    plane_links = [(node, ("plane",)) for node in plane]
    for net, members in sorted(nets.items()):
        if len(members) < 2:
            continue
        parent: dict[Node, Node] = {}
        links = [(u, v) for u, v, _ in _graph(board, net)] + (plane_links if net == "GND" else [])
        for u, v in links:
            parent[_root(parent, u)] = _root(parent, v)
        islands = Counter(_root(parent, ("pad", i)) for i in members)
        if len(islands) > 1:
            main = islands.most_common(1)[0][0]
            loose = [pads[i].label for i in members if _root(parent, ("pad", i)) != main]
            more = f" +{len(loose) - 3} more" if len(loose) > 3 else ""
            found.append(Violation(
                "unrouted", net,
                f"{len(members)} pads in {len(islands)} islands: {', '.join(loose[:3])}{more}",
            ))
    return found


# -- SVG -----------------------------------------------------------------------------------

_COLORS = {"F.Cu": "#d64545", "In1.Cu": "#5fae5f", "In2.Cu": "#d98a2b", "B.Cu": "#3f74c4"}
_LEGEND = (
    ("#d64545", "F.Cu"), ("#d98a2b", "In2.Cu"), ("#3f74c4", "B.Cu"), ("#d9b44a", "pad"),
    ("#b0b0b0", "via"), ("#ff4fd8", "courtyard"), ("#4fc3f7", "CAD zone (dashed)"),
    ("#ffffff", "hole + 3.4 mm keep-out"),
)


def _px(u: float) -> str:
    return f"{u / _MM:.3f}"


def _svg_line(a: Point, b: Point, width: int, color: str, extra: str = "") -> str:
    return (f'<line x1="{_px(a[0])}" y1="{_px(a[1])}" x2="{_px(b[0])}" y2="{_px(b[1])}" '
            f'stroke="{color}" stroke-width="{_px(width)}" stroke-linecap="round"{extra}/>')


def _svg_shape(s: Shape, fill: str, extra: str = "") -> str:
    if not s.box:
        return _svg_line(s.a, s.b, 2 * s.r, fill, extra)
    return (f'<rect x="{_px(s.a[0])}" y="{_px(s.a[1])}" width="{_px(s.b[0] - s.a[0])}" '
            f'height="{_px(s.b[1] - s.a[1])}" fill="{fill}"{extra}/>')


def _svg_text(x: float, y: float, size: float, text: str, color: str, anchor: str) -> str:
    return (f'<text x="{x:.3f}" y="{y:.3f}" font-size="{size:.3f}" fill="{color}" '
            f'text-anchor="{anchor}" paint-order="stroke" stroke="#14181c" '
            f'stroke-width="{size / 4:.3f}">{escape(text)}</text>')


def _svg_outline(board: Board) -> Iterator[str]:
    for tag, pts in board.outline:
        if tag == "gr_line":
            yield _svg_line(pts[0], pts[1], _u(0.2), "#ffd54f")
        elif tag == "gr_arc" and (turn := _cross(*pts)):
            a, m, b = pts
            radius = math.dist(a, m) * math.dist(m, b) * math.dist(a, b) / (2 * abs(turn))
            yield (f'<path d="M {_px(a[0])} {_px(a[1])} A {_px(radius)} {_px(radius)} 0 0 '
                   f'{int(turn > 0)} {_px(b[0])} {_px(b[1])}" fill="none" stroke="#ffd54f" '
                   'stroke-width="0.2"/>')


def render_svg(pcb_path: str | Path, svg_path: str | Path) -> Path:
    """Write a deterministic top-view SVG of the board and its CAD zones."""
    board = _load(pcb_path)
    width, height = CARRIER_PCB_X_MM + 34, CARRIER_PCB_Y_MM + 8
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-3 -6 {width:g} {height:g}" '
        f'width="{width * 10:g}" height="{height * 10:g}" font-family="monospace">',
        f'<rect x="-3" y="-6" width="{width:g}" height="{height:g}" fill="#14181c"/>',
        *_svg_outline(board),
    ]
    text = [_svg_text(0, -2.2, 2.4, Path(pcb_path).name, "#ffffff", "start")]  # drawn on top
    for name in CARRIER_ZONES:
        x0, y0, x1, y1 = zone_pcb_rect(name)
        out.append(
            f'<rect x="{x0:.3f}" y="{y0:.3f}" width="{x1 - x0:.3f}" height="{y1 - y0:.3f}" '
            'fill="none" stroke="#4fc3f7" stroke-width="0.15" stroke-dasharray="1 0.6"/>')
        text.append(_svg_text(x0 + 0.3, y0 + 1.2, 1.0, name, "#4fc3f7", "start"))
    for x, y in CARRIER_PCB_HOLES_MM:
        out.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{M25_HOLE_DIA_MM / 2:.3f}" '
                   'fill="#000000" stroke="#ffffff" stroke-width="0.15"/>')
        out.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{HOLE_KEEPOUT_R_MM:.3f}" fill="none" '
                   'stroke="#ffffff" stroke-width="0.12" stroke-dasharray="0.6 0.4"/>')
    for layer in reversed(_CU):
        out += [_svg_line(t.a, t.b, t.width, _COLORS[layer], ' opacity="0.7"')
                for t in board.tracks if t.layer == layer]
    out += [_svg_shape(p.shape, "#d9b44a") for p in board.pads() if p.layers]
    out += [_svg_shape(v.shape, "#b0b0b0") for v in board.vias]
    out += [_svg_shape(p.hole, "#000000") for p in board.pads() if p.hole is not None]
    out += [_svg_shape(_dot_at(v.at, v.drill // 2), "#000000") for v in board.vias]
    for part in board.parts:
        out += [_svg_shape(c, "none", ' stroke="#ff4fd8" stroke-width="0.08"')
                for c in part.courtyards]
        if part.courtyards and part.ref not in MOUNT_REFS:
            x0, y0, x1, y1 = _bbox(part.courtyards[0])
            size = max(0.6, min(1.6, (x1 - x0) / _MM * 1.5 / len(part.ref)))
            short = (y1 - y0) / _MM < 3 * size
            y = y0 / _MM - 0.3 if short else (y0 + y1) / 2 / _MM + size / 3
            text.append(_svg_text((x0 + x1) / 2 / _MM, y, size, part.ref, "#ffffff", "middle"))
    text += [_svg_silk(node) for node in _silk_nodes(board.root)]
    x = CARRIER_PCB_X_MM + 3
    for row, (color, label) in enumerate(_LEGEND):
        y = 4 + 3 * row
        out.append(f'<rect x="{x:g}" y="{y - 1.4:g}" width="2" height="1.6" fill="{color}"/>')
        text.append(_svg_text(x + 3, y, 1.6, label, "#ffffff", "start"))
    path = Path(svg_path)
    path.write_text("\n".join([*out, *text, "</svg>", ""]), encoding="utf-8")
    return path


def _silk_nodes(root: SexprTree) -> list[tuple[SexprTree, Point, float]]:
    """``(text node, footprint origin, footprint rot)`` for free silkscreen text."""
    silk = [(n, (0, 0), 0.0) for n in find_children(root, "gr_text")]
    silk += [(n, _point(f, "at"), _angle(f)) for f in find_children(root, "footprint")
             for n in find_children(f, "fp_text")]
    return [item for item in silk if _value(item[0], "layer") == "F.SilkS"]


def _svg_silk(item: tuple[SexprTree, Point, float]) -> str:
    node, origin, rot = item
    text = str(node[2] if node[0] == "fp_text" else node[1])
    x, y = _placed(origin, rot, *_point(node, "at"))
    return _svg_text(x / _MM, y / _MM, 1.0, text, "#e8e8e8", "middle")


# -- kicad-cli (optional) ------------------------------------------------------------------


def kicad_cli_drc(pcb_path: str | Path) -> list[Violation] | None:
    """Run ``kicad-cli pcb drc`` if installed; return None if kicad-cli is absent."""
    cli = shutil.which("kicad-cli")
    if cli is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "drc.json"
        cmd = [cli, "pcb", "drc", "--format", "json", "--severity-all",
               "--output", str(report), str(pcb_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if not report.exists():
            msg = proc.stderr.strip() or f"no report (exit {proc.returncode})"
            return [Violation("kicad_cli_drc", str(pcb_path), msg)]
        payload = json.loads(report.read_text(encoding="utf-8"))
    return [
        Violation(str(item.get("type", "kicad_cli_drc")), str(pcb_path),
                  str(item.get("description", "KiCad DRC error")))
        for key in ("violations", "unconnected_items", "schematic_parity")
        for item in payload.get(key, [])
    ]


def kicad_cli_gerbers(pcb_path: str | Path, out_dir: str | Path) -> list[Path] | None:
    """Export Gerber and drill files with ``kicad-cli``; return None if it is absent."""
    cli = shutil.which("kicad-cli")
    if cli is None:
        return None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ("gerbers", "drill"):
            cmd = [cli, "pcb", "export", kind, "--output", f"{tmp}/", str(pcb_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"kicad-cli {kind} export failed: {proc.stderr.strip()}")
        return [Path(shutil.move(f, out / f.name)) for f in sorted(Path(tmp).iterdir())]
