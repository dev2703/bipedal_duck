# SPDX-License-Identifier: Apache-2.0
"""Carrier PCB: footprint catalog, deterministic generator, JLCPCB CPL and the DRC oracle.

Oracle cases mutate the committed board (which has zero DRC violations), so any hit on the
rule under test comes from the mutation. Every non-``parse`` case also proves the board still
loads, because an unreadable board collapses to a single ``parse`` violation.
"""

import csv
import json
import math
import re
import uuid
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import pytest

from electronics import pcb_check, pcb_gen, spec
from electronics.footprints import FOOTPRINTS, Pad
from electronics.sexpr import (
    Quoted,
    SexprTree,
    find_child,
    find_children,
    format_sexpr,
    parse_sexpr,
)

ROOT = Path(__file__).resolve().parent.parent
KICAD_DIR = ROOT / "electronics" / "kicad"
COMMITTED = KICAD_DIR / "duck_carrier.kicad_pcb"
BASE = COMMITTED.read_text(encoding="utf-8")
NET = {str(n[2]): int(n[1]) for n in find_children(parse_sexpr(BASE), "net")}
CPL_HEADER = ["Designator", "Mid X", "Mid Y", "Layer", "Rotation"]
UNROUTED = {"2S_BATT", "2S_FUSED", "3V3_PICO", "I2C_SCL", "I2C_SDA"}


# -- board builders ------------------------------------------------------------------
def _seg(a: tuple, b: tuple, net: str = "", w: float = 0.2, layer: str = "F.Cu") -> str:
    return (f'(segment (start {a[0]} {a[1]}) (end {b[0]} {b[1]}) (width {w}) '
            f'(layer "{layer}") (net {NET[net]}))')


def _route(points: tuple, net: str, w: float, layer: str = "F.Cu") -> list[str]:
    return [_seg(a, b, net, w, layer) for a, b in zip(points, points[1:], strict=False)]


def _via(x: float, y: float, net: str = "GND", size: float = 0.6, drill: float = 0.3) -> str:
    return (f'(via (at {x} {y}) (size {size}) (drill {drill}) (layers "F.Cu" "B.Cu") '
            f'(net {NET[net]}))')


def _pad(num: str, x: float, y: float, w: float, h: float, net: str = "", rot: int = 0,
         drill: float = 0.0, shape: str = "rect") -> str:
    kind, layers = ("thru_hole", '"*.Cu" "*.Mask"') if drill else ("smd", '"F.Cu" "F.Mask"')
    hole = f" (drill {drill})" if drill else ""
    tag = f' (net {NET[net]} "{net}")' if net else ""
    return (f'(pad "{num}" {kind} {shape} (at {x} {y} {rot}) (size {w} {h}){hole} '
            f'(layers {layers}){tag})')


def _fp(ref: str, x: float, y: float, *pads: str, rot: int = 0, name: str = "") -> str:
    name = name or spec.BOARD_PARTS[ref].footprint
    return (f'(footprint "{name}" (layer "F.Cu") (at {x} {y} {rot}) '
            f'(property "Reference" "{ref}") '
            f'(fp_rect (start -1 -1) (end 1 1) (layer "F.CrtYd")) {" ".join(pads)})')


def _zone(net: str, layer: str) -> str:
    return (f'(zone (net {NET[net]}) (net_name "{net}") (layer "{layer}") '
            '(polygon (pts (xy 20 26) (xy 22 26) (xy 22 28))))')


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "board.kicad_pcb"
    path.write_text(text, encoding="utf-8")
    return path


def _append_text(path: Path, text: str, *nodes: str) -> Path:
    body = text.rstrip()
    assert body.endswith(")")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body[:-1] + "\n".join(nodes) + "\n)\n", encoding="utf-8")
    return path


def _append(tmp_path: Path, *nodes: str) -> Path:
    return _append_text(tmp_path / "board.kicad_pcb", BASE, *nodes)


def _replace(tmp_path: Path, old: str, new: str) -> Path:
    assert BASE.count(old) == 1, old
    return _write(tmp_path, BASE.replace(old, new))


def _edit(tmp_path: Path, fn: Callable[[SexprTree], object]) -> Path:
    tree = parse_sexpr(BASE)
    fn(tree)
    return _write(tmp_path, format_sexpr(tree) + "\n")


def _placed(tmp_path: Path, **moves: tuple[float, float, int]) -> Path:
    return pcb_gen.generate(tmp_path, {**pcb_gen.PLACEMENT, **moves})["pcb"]


def _part(tree: SexprTree, ref: str) -> SexprTree:
    return next(f for f in find_children(tree, "footprint")
                if any(p[1] == "Reference" and p[2] == ref for p in find_children(f, "property")))


def _pad_node(tree: SexprTree, ref: str, number: str) -> SexprTree:
    return next(p for p in find_children(_part(tree, ref), "pad") if p[1] == number)


def _drc(path: Path, rule: str) -> list[spec.Violation]:
    found = pcb_check.drc(path)
    if rule != "parse":
        assert not [v for v in found if v.rule == "parse"], found
    return [v for v in found if v.rule == rule]


def _where(path: Path, rule: str) -> set[str]:
    return {v.where for v in _drc(path, rule)}


# -- electronics/footprints.py -------------------------------------------------------
def _core(p: Pad) -> tuple[float, float, float, float, float]:
    """Pad copper as an axis-aligned core box plus rounding radius (roundrect taken as rect)."""
    d = 0.0 if p.shape in ("rect", "roundrect") else min(p.w, p.h)
    hx, hy = (p.w - d) / 2, (p.h - d) / 2
    return (p.x - hx, p.y - hy, p.x + hx, p.y + hy, d / 2)


def _gap(a: Pad, b: Pad) -> float:
    (ax0, ay0, ax1, ay1, ar), (bx0, by0, bx1, by1, br) = _core(a), _core(b)
    dx, dy = max(0.0, bx0 - ax1, ax0 - bx1), max(0.0, by0 - ay1, ay0 - by1)
    return math.hypot(dx, dy) - ar - br


def _min_inter_net_gap(ref: str) -> float:
    pads = FOOTPRINTS[spec.BOARD_PARTS[ref].footprint].pads
    nets = [spec.PAD_NETS.get(f"{ref}.{p.number}") or f"<nc {i}>" for i, p in enumerate(pads)]
    return min(_gap(pads[i], pads[j])
               for i, j in combinations(range(len(pads)), 2) if nets[i] != nets[j])


def test_footprint_catalog_covers_every_board_part() -> None:
    names = {part.footprint for part in spec.BOARD_PARTS.values()}
    assert names == set(FOOTPRINTS) and len(FOOTPRINTS) == 27
    for ref, part in spec.BOARD_PARTS.items():
        numbers = {p.number for p in FOOTPRINTS[part.footprint].pads}
        assert {pad for pin in part.pins for pad in pin.pads} <= numbers, ref


def test_courtyards_enclose_pad_copper_and_rings_hold_annulus() -> None:
    for fp in FOOTPRINTS.values():
        cx0, cy0, cx1, cy1 = fp.courtyard
        for p in fp.pads:
            x0, y0, x1, y1 = p.x - p.w / 2, p.y - p.h / 2, p.x + p.w / 2, p.y + p.h / 2
            assert cx0 <= x0 + 1e-9 and cy0 <= y0 + 1e-9, (fp.name, p)
            assert x1 <= cx1 + 1e-9 and y1 <= cy1 + 1e-9, (fp.name, p)
            if p.kind == "thru_hole":
                slot = p.drill_h or p.drill
                assert min(p.w - p.drill, p.h - slot) / 2 >= 0.15 - 1e-9, (fp.name, p)
            if p.kind == "np_thru_hole":
                assert p.drill == p.w == p.h and not p.number, (fp.name, p)


def test_min_intra_footprint_inter_net_gap() -> None:
    gaps = {ref: _min_inter_net_gap(ref) for ref in spec.BOARD_PARTS}
    assert min(gaps.values()) >= 0.20 - 1e-9, sorted(gaps.items(), key=lambda kv: kv[1])[:3]
    assert gaps["J_USB"] == pytest.approx(0.220, abs=1e-9)  # A6/A7 USB_DP vs USB_DM
    assert gaps["U_USBTTL"] == pytest.approx(0.247, abs=0.002)  # pin 1 / pin 16 corner
    assert gaps["U_SBC_BUCK"] == pytest.approx(0.220, abs=1e-9)  # 0.28 pads at 0.5 pitch


# -- electronics/pcb_gen.py ----------------------------------------------------------
def test_generate_is_deterministic_and_matches_committed(tmp_path: Path) -> None:
    first = pcb_gen.generate(tmp_path / "a")
    second = pcb_gen.generate(tmp_path / "b")
    assert set(first) == {"pcb", "pro", "cpl_base", "cpl_edge"}
    for key, path in first.items():
        assert path.read_bytes() == second[key].read_bytes(), key
        assert path.read_bytes() == (KICAD_DIR / path.name).read_bytes(), path.name


def test_generated_board_round_trips_and_is_labelled(tmp_path: Path) -> None:
    text = pcb_gen.generate(tmp_path)["pcb"].read_text(encoding="utf-8")
    tree = parse_sexpr(text)
    assert format_sexpr(tree) + "\n" == text
    stackup = find_child(find_child(tree, "setup"), "stackup")
    total = sum(float(find_child(layer, "thickness")[1])
                for layer in find_children(stackup, "layer"))
    assert total == pytest.approx(1.600, abs=1e-9)
    assert "CERN-OHL-P-2.0" in text and '"2S 8.4V MAX"' in text
    uuids = re.findall(r'\(uuid "([^"]+)"\)', text)
    assert uuids and len(set(uuids)) == len(uuids)
    assert {uuid.UUID(u).version for u in uuids} == {5}


def test_pico_rotation_pin(tmp_path: Path) -> None:
    pcb = pcb_gen.generate(tmp_path)["pcb"]
    fp = _part(parse_sexpr(pcb.read_text(encoding="utf-8")), "U_PICO2")
    _, fx, fy, rot = find_child(fp, "at")
    c, s = round(math.cos(math.radians(float(rot)))), round(math.sin(math.radians(float(rot))))
    oracle = {(p.number): p.center for p in pcb_check._load(pcb).pads() if p.ref == "U_PICO2"}
    for number, want in (("21", (57.63, 35.11)), ("1", (9.37, 52.89))):
        pad = next(p for p in find_children(fp, "pad") if p[1] == number)
        px, py = float(find_child(pad, "at")[1]), float(find_child(pad, "at")[2])
        board = (float(fx) + px * c + py * s, float(fy) - px * s + py * c)
        assert board == pytest.approx(want, abs=1e-9), number
        assert tuple(v / pcb_check._MM for v in oracle[number]) == pytest.approx(want, abs=1e-9)


def test_committed_board_drc_and_completeness(tmp_path: Path) -> None:
    assert pcb_check.drc(COMMITTED) == []
    found = pcb_check.completeness(COMMITTED)
    unplaced = {v.where for v in found if v.rule == "unplaced"}
    assert unplaced == set(spec.BOARD_PARTS) - set(pcb_gen.PLACEMENT) and len(unplaced) == 79
    # No GND entry: the In1.Cu plane joins K_ESTOP, J_BATT, U_PICO2 and U_BNO085 GND pads.
    assert sorted(v.where for v in found if v.rule == "unrouted") == sorted(UNROUTED)
    assert {v.rule for v in found} == {"unplaced", "unrouted", "unfilled"}
    assert any("U_PICO2.36@(19.53, 35.11)" in v.msg for v in found)  # oracle rotation
    poly = "(polygon (pts (xy 0.5 0.5) (xy 59.5 0.5) (xy 59.5 87.5) (xy 0.5 87.5)))"
    fill = '(filled_polygon (layer "In1.Cu") (pts (xy 0.5 0.5) (xy 59.5 0.5) (xy 59.5 87.5)))'
    filled = _replace(tmp_path, poly, f"{poly}\n    {fill}")
    assert [v for v in pcb_check.completeness(filled) if v.rule == "unfilled"] == []


def _cpl(path: Path) -> list[list[str]]:
    return list(csv.reader(path.read_text(encoding="utf-8").splitlines()))


def test_write_jlcpcb_cpl_rows(tmp_path: Path) -> None:
    placement = {"U_SBC_BUCK": (12.5, 30.25, 90), "C_HOLD_1": (20.0, 65.0, 270),
                 "J_BATT": (14.75, 83.6, 0)}
    buck = ["U_SBC_BUCK", "12.5000", "57.7500", "Top",
            str((90 + spec.BOARD_PARTS["U_SBC_BUCK"].jlc_rot) % 360)]
    hold = ["C_HOLD_1", "20.0000", "23.0000", "Top", "90"]  # (270 + 180) % 360, Y-up 88 - 65
    assert spec.BOARD_PARTS["C_HOLD_1"].jlc_rot == 180 and "C_HOLD_1" in spec.DNP["base"]
    base = pcb_gen.write_jlcpcb_cpl(tmp_path / "base.csv", "base", placement)
    edge = pcb_gen.write_jlcpcb_cpl(tmp_path / "edge.csv", "edge", placement)
    assert _cpl(base) == [CPL_HEADER, buck]  # THT J_BATT never; DNP C_HOLD_1 not on base
    assert _cpl(edge) == [CPL_HEADER, hold, buck]
    for sku, bad in (("pro", placement), ("base", {"U_SBC_BUCK": (1.0, 1.0, 45)}),
                     ("base", {"R_BOGUS": (1.0, 1.0, 0)}),
                     ("base", {"U_SBC_BUCK": (float("nan"), 1.0, 0)}),
                     ("base", {"U_SBC_BUCK": (1.0, float("inf"), 0)})):
        with pytest.raises(ValueError):
            pcb_gen.write_jlcpcb_cpl(tmp_path / "bad.csv", sku, bad)


# -- electronics/pcb_check.py: drc rules -----------------------------------------------
@pytest.mark.parametrize(("old", "new", "where"), [
    ("(version 20240108)", "(version 20231120)", "version"),
    ('(2 "In2.Cu" signal) ', "", "layers"),
    ("(thickness 1.005)", "(thickness 1.0)", "stackup"),
])
def test_parse_rule(tmp_path: Path, old: str, new: str, where: str) -> None:
    assert _where(_replace(tmp_path, old, new), "parse") == {where}


def test_parse_rule_reports_unreadable_board(tmp_path: Path) -> None:
    found = pcb_check.drc(_write(tmp_path, BASE.rstrip()[:-1]))
    assert [v.rule for v in found] == ["parse"] and "Unclosed" in found[0].msg


def test_outline_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def drop_left_edge(tree: SexprTree) -> None:
        tree.remove(next(n for n in find_children(tree, "gr_line")
                         if find_child(n, "start")[1:] == ["0", "86"]))

    assert _where(_edit(tmp_path, drop_left_edge), "outline") == {"(0, 86)-(0, 2)"}
    for name, value in (("CARRIER_PCB_X_MM", 59.0), ("CARRIER_PCB_CORNER_R_MM", 1.0)):
        with monkeypatch.context() as m:
            m.setattr(pcb_gen, name, value)
            pcb = pcb_gen.generate(tmp_path / name)["pcb"]
        msgs = [v.msg for v in _drc(pcb, "outline")]
        assert any(m.startswith("missing") for m in msgs), name
        assert any(m.startswith("unexpected") for m in msgs), name


@pytest.mark.parametrize(("old", "new", "where"), [
    ('\n  (net 34 "I2C_SDA")\n', "\n", {"I2C_SDA", "U_PICO2.6", "U_BNO085.5"}),
    ('\n  (net 34 "I2C_SDA")\n', '\n  (net 34 "I2C_SDAX")\n',
     {"I2C_SDA", "I2C_SDAX", "U_PICO2.6", "U_BNO085.5"}),
    ('\n  (net 34 "I2C_SDA")\n', '\n  (net 33 "I2C_SDA")\n', {"33", "U_PICO2.6", "U_BNO085.5"}),
])
def test_nets_rule(tmp_path: Path, old: str, new: str, where: set[str]) -> None:
    assert NET["I2C_SDA"] == 34 and NET["I2C_SCL"] != 33
    assert where <= _where(_replace(tmp_path, old, new), "nets")


def _set_net(ref: str, number: str, net: str) -> Callable[[SexprTree], None]:
    def edit(tree: SexprTree) -> None:
        pad = _pad_node(tree, ref, number)
        for old in find_children(pad, "net"):
            pad.remove(old)
        pad.insert(-1, ["net", NET[net], Quoted(net)])
    return edit


def _shift_h1(tree: SexprTree) -> None:
    find_child(_part(tree, "H1"), "at")[1] = "5.501"


@pytest.mark.parametrize(("edit", "where", "msg"), [
    (lambda t: t.append(parse_sexpr(_fp("R_BOGUS", 20, 28, name=FOOTPRINTS[
        "Resistor_SMD:R_0603_1608Metric"].name))), "R_BOGUS", "not in BOARD_PARTS"),
    (lambda t: _part(t, "U_PICO2").__setitem__(1, Quoted("Module:Wrong")), "U_PICO2",
     "footprint 'Module:Wrong'"),
    (lambda t: find_child(_part(t, "K_ESTOP"), "at").append("45"), "K_ESTOP",
     "rotation 45 is not a quarter turn"),
    (lambda t: _part(t, "U_BNO085").remove(_pad_node(t, "U_BNO085", "5")), "U_BNO085.5",
     "copper pad is missing"),
    (_set_net("U_BNO085", "5", "I2C_SCL"), "U_BNO085.5@(50.06, 18.5)",
     "net 'I2C_SCL', expected 'I2C_SDA'"),
    (_set_net("U_PICO2", "12", "GND"), "U_PICO2.12@(", "net 'GND', expected ''"),
    (lambda t: t.remove(_part(t, "H1")), "H1", "mounting hole is missing"),
    (_shift_h1, "H1", "must sit at (5.5, 83)"),
])
def test_parity_rule(tmp_path: Path, edit: Callable, where: str, msg: str) -> None:
    found = _drc(_edit(tmp_path, edit), "parity")
    assert any(v.where.startswith(where) and msg in v.msg for v in found), found


def test_courtyard_rule(tmp_path: Path) -> None:
    # R_0603 courtyards are +-1.48 mm wide: 2.96 mm apart touches edge-to-edge (allowed).
    touching = _placed(tmp_path / "touch", R1_SDA=(20.0, 26.0, 0), R2_SCL=(22.96, 26.0, 0))
    assert pcb_check.drc(touching) == []
    overlap = _placed(tmp_path / "overlap", R1_SDA=(20.0, 26.0, 0), R2_SCL=(22.95, 26.0, 0))
    assert _where(overlap, "courtyard") == {"R1_SDA/R2_SCL"}
    off_board = _placed(tmp_path / "off", R1_SDA=(1.2, 45.0, 0))
    assert [v.msg for v in _drc(off_board, "courtyard")] == ["courtyard leaves the board"]


def test_hole_keepout_rule(tmp_path: Path) -> None:
    # H2 sits at (5.5, 25); the keep-out radius is STANDOFF_OD / 2 = 3.4 mm.
    assert pcb_check.HOLE_KEEPOUT_R_MM == 3.4
    assert pcb_check.drc(_append(tmp_path, _via(9.2, 25))) == []  # copper exactly 3.4 away
    assert _where(_append(tmp_path, _via(9.199, 25)), "hole_keepout") == {"via GND (9.199, 25)"}
    assert pcb_check.drc(_placed(tmp_path / "ok", R1_SDA=(10.38, 25.0, 0))) == []
    near = _placed(tmp_path / "near", R1_SDA=(10.37, 25.0, 0))
    assert [v.where for v in _drc(near, "hole_keepout")] == ["R1_SDA"]


def test_zone_rule(tmp_path: Path) -> None:
    moved = _placed(tmp_path / "bno", U_BNO085=(39.9, 22.0, 90))
    assert {v.msg for v in _drc(moved, "zone")} == {"pad centre is outside zone bno085"}
    tall = _placed(tmp_path / "tall", R1_SDA=(20.0, 10.0, 0))
    assert [(v.where, v.msg) for v in _drc(tall, "zone")] == [
        ("R1_SDA", "courtyard intrudes into zone k_estop_relay")]
    low = _placed(tmp_path / "low", R1_SDA=(30.0, 44.0, 0))  # 0603 may sit under the Pico
    assert _drc(low, "zone") == []
    diode = _placed(tmp_path / "diode", D_K=(30.0, 44.0, 0))  # D_SMA is too tall
    assert [(v.where, v.msg) for v in _drc(diode, "zone")] == [
        ("D_K", "courtyard intrudes into zone pico2")]


def test_clearance_rule_is_exact_to_one_nanometre(tmp_path: Path) -> None:
    sda = _seg((15, 28), (25, 28), "I2C_SDA")
    assert pcb_check.drc(_append(tmp_path, sda, _seg((15, 28.4), (25, 28.4), "I2C_SCL"))) == []
    close = _append(tmp_path, sda, _seg((15, 28.399999), (25, 28.399999), "I2C_SCL"))
    assert len(_drc(close, "clearance")) == 1
    # Unconnected copper (net 0) is never "the same net" as other net-0 copper.
    net0 = _append(tmp_path, _seg((15, 28), (25, 28)), _seg((15, 28.3), (25, 28.3)))
    assert len(_drc(net0, "clearance")) == 1
    same = _append(tmp_path, sda, _seg((15, 28.3), (25, 28.3), "I2C_SDA"))
    assert _drc(same, "clearance") == []


@pytest.mark.parametrize(("track", "fails"), [
    (((30.55, 27.5), (30.55, 30.5)), False),  # pad is 0.5 wide after the 90-degree swap
    (((30.549, 27.5), (30.549, 30.5)), True),
    (((29.5, 27.7), (30.5, 27.7)), False),  # and 2.0 tall
    (((29.5, 27.701), (30.5, 27.701)), True),
])
def test_clearance_rule_swaps_rotated_pad_size(tmp_path: Path, track: tuple, fails: bool) -> None:
    rotated = _fp("R1_SDA", 30, 29, _pad("2", 0, 0, 2, 0.5, "I2C_SDA", rot=90), rot=90)
    found = _drc(_append(tmp_path, rotated, _seg(*track, "I2C_SCL")), "clearance")
    assert bool(found) is fails, found


def test_clearance_rule_allows_same_net_coincident_pads(tmp_path: Path) -> None:
    pads = (_pad("A1", 0, 0, 0.56, 1.45, "GND"), _pad("B12", 0, 0, 0.56, 1.45, "GND"))
    assert _drc(_append(tmp_path, _fp("J_USB", 30, 29, *pads)), "clearance") == []
    short = (_pad("A1", 0, 0, 0.56, 1.45, "GND"), _pad("A4", 0, 0, 0.56, 1.45, "5V_USB"))
    assert len(_drc(_append(tmp_path, _fp("J_USB", 30, 29, *short)), "clearance")) == 1


def test_edge_rule_straight_and_rounded_corner(tmp_path: Path) -> None:
    assert pcb_check.drc(_append(tmp_path, _seg((10, 0.6), (20, 0.6), "I2C_SDA"))) == []
    assert len(_drc(_append(tmp_path, _seg((10, 0.599), (20, 0.599), "I2C_SDA")), "edge")) == 1
    # (1.0, 1.0) clears both straight edges by 0.7 mm but sits 1.41 mm from the r=2 arc centre.
    assert pcb_check.drc(_append(tmp_path, _via(1.2, 1.2))) == []
    assert _where(_append(tmp_path, _via(1.0, 1.0)), "edge") == {"via GND (1, 1)"}


@pytest.mark.parametrize(("nodes", "msgs"), [
    ((_via(20, 28, drill=0.29),), ("via drill below 0.3 mm",)),
    ((_via(20, 28, size=0.59),), ("via diameter below 0.6 mm", "annular ring below 0.15 mm")),
    ((_fp("R1_SDA", 20, 28, _pad("1", 0, 0, 1.2, 1.2, "3V3_PICO", drill=0.95, shape="circle")),),
     ("annular ring below 0.15 mm",)),
    ((_via(20, 28), _via(20.79, 28)), ("hole walls closer than 0.5 mm",)),
    ((_via(20, 28), _via(20.8, 28),
      _fp("R1_SDA", 25, 28, _pad("1", 0, 0, 1.2, 1.2, "3V3_PICO", drill=0.9, shape="circle"))),
     ()),
])
def test_drill_rule(tmp_path: Path, nodes: tuple[str, ...], msgs: tuple[str, ...]) -> None:
    found = [v.msg for v in _drc(_append(tmp_path, *nodes), "drill")]
    assert found == list(msgs), found


@pytest.mark.parametrize(("node", "msg"), [
    (_seg((15, 28), (25, 28), "I2C_SDA", w=0.199), "narrower than 0.2 mm"),
    (_seg((15, 28), (25, 28), "I2C_SDA", layer="In1.Cu"), "tracks are not allowed on 'In1.Cu'"),
    (_zone("I2C_SDA", "In1.Cu"), "only an In1.Cu GND zone is allowed"),
    (_zone("GND", "In2.Cu"), "only an In1.Cu GND zone is allowed"),
])
def test_track_rule(tmp_path: Path, node: str, msg: str) -> None:
    assert [v.msg for v in _drc(_append(tmp_path, node), "track")] == [msg]


@pytest.mark.parametrize(("dp", "dm", "where"), [
    (20.0, 20.5, set()),
    (20.0, 21.0, {"USB_DP/USB_DM"}),  # 1.0 mm skew is not < 1.0
    (25.0, 25.0, {"USB_DP", "USB_DM"}),  # 25 mm is not < 25
])
def test_track_rule_usb_pair(tmp_path: Path, dp: float, dm: float, where: set[str]) -> None:
    pair = (_seg((15, 27), (15 + dp, 27), "USB_DP"), _seg((15, 28), (15 + dm, 28), "USB_DM"))
    assert _where(_append(tmp_path, *pair), "track") == where


# J_BATT.1 (14.75, 83.6) -> F_MAIN.1 (30.3, 82.35), detouring above J_BATT.2 (GND).
PATH_2S = ((13.5, 82), (13.5, 70), (30.3, 70), (30.3, 81.5))


def test_ampacity_twin_tracks(tmp_path: Path) -> None:
    assert pcb_check.ipc_amps(3.30, "F.Cu") == pytest.approx(12.74, abs=0.01)
    twin = [*_route(PATH_2S, "2S_BATT", 3.3), *_route(PATH_2S, "2S_BATT", 3.3, "B.Cu")]
    assert pcb_check.drc(_append(tmp_path, *twin)) == []  # 2 x 12.74 = 25.48 A >= 25 A
    single = _drc(_append(tmp_path, *_route(PATH_2S, "2S_BATT", 3.3)), "ampacity")
    assert [(v.where, v.msg) for v in single] == [("2S_BATT", "carries 12.74 A, needs 25 A")]


@pytest.mark.parametrize(("count", "ok"), [(25, True), (24, False)])
def test_ampacity_counts_stitching_vias(tmp_path: Path, count: int, ok: bool) -> None:
    # 8.4 mm B.Cu from J_BATT.1 to a 5x5 via farm, then 8.4 mm F.Cu on to F_MAIN.1: every amp
    # crosses a 1 A via barrel.
    bottom = _route(PATH_2S[:2], "2S_BATT", 8.4, "B.Cu")
    top = _route(PATH_2S[1:], "2S_BATT", 8.4)
    farm = [_via(13.5 + 0.9 * (i % 5 - 2), 70 + 0.9 * (i // 5 - 2), "2S_BATT")
            for i in range(count)]
    found = pcb_check.drc(_append(tmp_path, *bottom, *top, *farm))
    want = [] if ok else [spec.Violation("ampacity", "2S_BATT", "carries 24.00 A, needs 25 A")]
    assert found == want


def test_ampacity_stack_rejects_stacked_narrow_copper(tmp_path: Path) -> None:
    # 42 x 0.20 mm would be credited 42 x 1.67 = 70.1 A, but one 8.36 mm track is only 25 A.
    stack = [s for _ in range(42) for s in _route(PATH_2S, "2S_BATT", 0.2)]
    path = _append(tmp_path, *stack)
    assert _drc(path, "ampacity") == []
    assert len(_drc(path, "ampacity_stack")) == 3 * 42 * 41 // 2


# -- completeness, IPC table, SVG and kicad-cli ------------------------------------------
def _unrouted(path: Path) -> set[str]:
    return {v.where for v in pcb_check.completeness(path) if v.rule == "unrouted"}


def test_completeness_routing_and_plane_islands(tmp_path: Path) -> None:
    routed = _append(tmp_path, _seg((22.07, 52.89), (50.06, 18.5), "I2C_SDA"))  # Pico 6 -> BNO 5
    assert _unrouted(routed) == UNROUTED - {"I2C_SDA"}
    shrunk = _replace(tmp_path, "(xy 59.5 87.5) (xy 0.5 87.5)", "(xy 59.5 75) (xy 0.5 75)")
    found = [v for v in pcb_check.completeness(shrunk) if v.where == "GND"]
    assert [v.msg for v in found] == [
        "J_BATT.2@(21.95, 83.6) is off the main In1.Cu plane island",
        "11 pads in 2 islands: J_BATT.2@(21.95, 83.6)",
    ]


def test_kicad_pro_rules_match_checker() -> None:
    pro = json.loads((KICAD_DIR / "duck_carrier.kicad_pro").read_text(encoding="utf-8"))
    rules = pro["board"]["design_settings"]["rules"]
    assert rules["min_clearance"] == pcb_check.CLEARANCE_MM
    assert rules["min_copper_edge_clearance"] == pcb_check.EDGE_CLEARANCE_MM
    assert rules["min_hole_to_hole"] == pcb_check.HOLE_TO_HOLE_MM
    assert rules["min_hole_clearance"] == pcb_check.HOLE_CLEARANCE_MM
    assert rules["min_through_hole_annular_width"] == pcb_check.MIN_ANNULAR_MM
    assert rules["min_track_width"] == pcb_check.MIN_TRACK_MM
    assert rules["min_via_annular_width"] == pcb_check.MIN_ANNULAR_MM
    assert rules["min_via_diameter"] == pcb_check.MIN_VIA_DIA_MM
    assert rules["min_via_drill"] == pcb_check.MIN_VIA_DRILL_MM
    under_1_5 = {fp.name for fp in FOOTPRINTS.values() if fp.height_mm <= 1.5}
    assert under_1_5 == pcb_check.UNDER_MODULE_OK


def test_clearance_rule_enforces_npth_hole_clearance(tmp_path: Path) -> None:
    npth = (
        '(pad "" np_thru_hole circle (at 0 0) (size 2.0 2.0) '
        '(drill 2.0) (layers "*.Cu" "*.Mask"))'
    )
    # Edge of drill is x=21.0; a 0.2 mm track at x=21.32 leaves 0.22 mm (< 0.25 mm).
    base = [_fp("R1_SDA", 20.0, 28.0, npth)]
    ok = _append(tmp_path, *base, _seg((21.35, 27), (21.35, 29), "I2C_SDA"))
    assert _where(ok, "clearance") == set()
    close = _append(tmp_path, *base, _seg((21.32, 27), (21.32, 29), "I2C_SDA"))
    assert _where(close, "clearance") == {
        "track I2C_SDA (21.32, 27)-(21.32, 29) / R1_SDA.@(20, 28)"
    }


def test_ampacity_rejects_uncredited_gnd_plane_and_checks_switch_nodes(tmp_path: Path) -> None:
    # Even an unbroken 59 mm 0.5 oz In1.Cu plane carries only 18.87 A (< 25 A) and is not credited.
    assert pcb_check.ipc_amps(59.0, "In1.Cu") == pytest.approx(18.87, abs=0.02)
    gnd_pts = ((21.95, 83.6), (21.95, 60.0), (14.45, 60.0), (14.45, 52.89))
    thin = _append(tmp_path, *_route(gnd_pts, "GND", 0.2))
    assert [(v.where, v.msg) for v in _drc(thin, "ampacity")] == [
        ("GND", "carries 1.67 A, needs 25 A")
    ]
    twin = _append(tmp_path, *_route(gnd_pts, "GND", 3.3), *_route(gnd_pts, "GND", 3.3, "B.Cu"))
    assert _drc(twin, "ampacity") == []

    # Switch node SW_SBC must also meet its 7 A rail budget.
    sw_board = _placed(tmp_path / "sw", U_SBC_BUCK=(24.0, 26.0, 0), L_SBC=(32.0, 26.0, 0))
    sw_text = sw_board.read_text(encoding="utf-8")
    sw_thin = _append_text(
        tmp_path / "sw_thin.kicad_pcb", sw_text, _seg((25.725, 26.0), (28.975, 26.0), "SW_SBC", 0.2)
    )
    assert [(v.where, v.msg) for v in _drc(sw_thin, "ampacity")] == [
        ("SW_SBC", "carries 1.67 A, needs 7 A")
    ]
    sw_wide = _append_text(
        tmp_path / "sw_wide.kicad_pcb", sw_text, _seg((25.725, 26.0), (28.975, 26.0), "SW_SBC", 1.5)
    )
    assert _drc(sw_wide, "ampacity") == []


def test_edge_rule_checks_npth_holes(tmp_path: Path) -> None:
    npth = (
        '(pad "" np_thru_hole circle (at -0.5 0) (size 2.7 2.7) '
        '(drill 2.7) (layers "*.Cu" "*.Mask"))'
    )
    bad = _append(tmp_path, _fp("R1_SDA", 2.0, 40.0, npth))
    assert _where(bad, "edge") == {"R1_SDA.@(1.5, 40)"}


def test_ipc_table() -> None:
    rows = {name: rest for name, *rest in pcb_check.ipc_table()}
    assert list(rows) == ["2S_BATT/FUSED/PROTECTED", "GND", "2S_SERVO", "5V_SBC path",
                          "5V_ANTENNA_BEC path"]
    amps, single, twin, vias = rows["GND"]
    assert (amps, vias) == (25.0, 25)
    assert single == pytest.approx(8.36, abs=0.01) and twin == pytest.approx(3.21, abs=0.01)
    for amps, single, twin, vias in rows.values():
        assert pcb_check.ipc_amps(single, "F.Cu") == pytest.approx(amps)
        assert 2 * pcb_check.ipc_amps(twin, "F.Cu") == pytest.approx(amps)
        assert vias == math.ceil(amps / pcb_check.VIA_AMPS)


def test_render_svg_is_deterministic_and_committed(tmp_path: Path) -> None:
    first = pcb_check.render_svg(COMMITTED, tmp_path / "a.svg").read_bytes()
    assert first == pcb_check.render_svg(COMMITTED, tmp_path / "b.svg").read_bytes()
    assert first == (KICAD_DIR / "duck_carrier.svg").read_bytes()


def test_kicad_cli_wrappers_return_none_without_kicad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    assert pcb_check.kicad_cli_drc(COMMITTED) is None
    assert pcb_check.kicad_cli_gerbers(COMMITTED, tmp_path / "gerbers") is None
    assert not (tmp_path / "gerbers").exists()
