# SPDX-License-Identifier: Apache-2.0
"""Deterministic KiCad 8 schematic, BOM, netlist generator and pure-Python ERC (Slice 4)."""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from . import spec
from .sexpr import SexprTree, det_uuid, find_child, find_children, format_sexpr, parse_sexpr
from .sexpr import quote_str as _q
from .spec import PartMeta, Pin, Violation

KICAD_SCH_VERSION = 20231120
SPDX_LICENSE = "CERN-OHL-P-2.0"
GENERATOR_NAME = "bipedal_duck.kicad_gen"
STATIC_DATE = "2026-01-01"
SCH_NAME = "duck_carrier.kicad_sch"  # One board for both SKUs: population differs, copper not.
POWER_RAIL_NETS: tuple[str, ...] = spec.POWER_NETS
_COLUMNS = 10


def _check_sku(sku: str) -> None:
    if sku not in spec.SKUS:
        raise ValueError(f"Unknown SKU {sku!r}; expected one of {spec.SKUS}")


def _lib_id(part: PartMeta) -> str:
    return "power:PWR_FLAG" if part.asm == "flag" else f"bipedal_duck:{part.ref}"


def _populated(sku: str) -> list[tuple[str, PartMeta]]:
    return [(ref, p) for ref, p in sorted(spec.PARTS[sku].items()) if ref not in spec.DNP[sku]]


def _pin_sites(part: PartMeta) -> list[tuple[Pin, float, float, int]]:
    """Return (pin, x, y, angle) per logical pin in lib_symbol space (Y-up)."""
    if part.asm == "flag":
        return [(part.pins[0], 0, 0, 180)]
    split = (len(part.pins) + 1) // 2
    return [
        (pin, -7.62 if i < split else 7.62, round(((split - 1) // 2 - i % split) * 2.54, 2),
         0 if i < split else 180)
        for i, pin in enumerate(part.pins)
    ]


def _half_height(part: PartMeta) -> float:
    return round((len(part.pins) + 1) // 2 * 2.54, 2)


def _effects(*extra: str | SexprTree) -> SexprTree:
    return ["effects", ["font", ["size", 1.27, 1.27]], *extra]


def _prop(name: str, value: str, x: float, y: float, *extra: str) -> SexprTree:
    return ["property", _q(name), _q(value), ["at", x, y, 0], _effects(*extra)]


def _lib_symbol(part: PartMeta, value: str) -> SexprTree:
    lib_id, flag = _lib_id(part), part.asm == "flag"
    short, yn = lib_id.split(":", 1)[1], "no" if flag else "yes"
    stroke = ["stroke", ["width", 0], ["type", "default"]]
    if flag:
        body = ["polyline", ["pts", ["xy", 0, 0], ["xy", 2.54, 0]], stroke,
                ["fill", ["type", "none"]]]
    else:
        h = _half_height(part)
        body = ["rectangle", ["start", -5.08, h], ["end", 5.08, -h], stroke,
                ["fill", ["type", "background"]]]
    # Pads sharing a logical pin are stacked at one point, so KiCad ties them together.
    pins = [
        ["pin", pin.etype, "line", ["at", px, py, 0 if flag else angle],
         ["length", 0 if flag else 2.54], ["name", _q(pin.name), _effects()],
         ["number", _q(pad), _effects()]]
        for pin, px, py, angle in _pin_sites(part)
        for pad in pin.pads
    ]
    return [
        "symbol", _q(lib_id), *([["power"]] if flag else []),
        ["pin_names", ["offset", 1.016]], ["exclude_from_sim", "no"],
        ["in_bom", yn], ["on_board", yn],
        _prop("Reference", "U", 0, 5.08), _prop("Value", value, 0, -5.08),
        _prop("Footprint", part.footprint, 0, 0, "hide"), _prop("Datasheet", "~", 0, 0, "hide"),
        ["symbol", _q(f"{short}_0_1"), body], ["symbol", _q(f"{short}_1_1"), *pins],
    ]


def _render_schematic() -> str:
    """Render the unified schematic; nothing in it depends on the SKU being generated."""
    sheet = det_uuid("sheet")
    pin_nets = {member: net for net, members in spec.BOARD_NETS.items() for member in members}
    catalog = {**spec.BOARD_PARTS, **spec.POWER_FLAGS}
    libs: dict[str, SexprTree] = {}
    symbols: list[SexprTree] = []
    wiring: list[SexprTree] = []
    for i, (ref, part) in enumerate(catalog.items()):
        flag = part.asm == "flag"
        x = round(38.1 + i % _COLUMNS * 50.8, 2)
        y = round(38.1 + i // _COLUMNS * 38.1, 2)
        h = 2.54 if flag else _half_height(part)
        yn = "no" if flag else "yes"
        libs.setdefault(_lib_id(part), _lib_symbol(part, part.value))
        symbols.append([
            "symbol", ["lib_id", _q(_lib_id(part))], ["at", x, y, 0], ["unit", 1],
            ["exclude_from_sim", "no"], ["in_bom", yn], ["on_board", yn],
            ["dnp", "yes" if part.dnp_skus >= set(spec.SKUS) else "no"],
            ["uuid", _q(det_uuid(f"sym.{ref}"))],
            _prop("Reference", ref, x, round(y - h - 2.54, 2)),
            _prop("Value", part.value, x, round(y + h + 2.54, 2)),
            _prop("Footprint", part.footprint, x, y, "hide"),
            _prop("Datasheet", "~", x, y, "hide"),
            *([_prop("DNP_SKUS", ",".join(sorted(part.dnp_skus)), x, y, "hide")]
              if part.dnp_skus else []),
            *(["pin", _q(pad), ["uuid", _q(det_uuid(f"sym.{ref}.pin.{pad}"))]]
              for pin in part.pins for pad in pin.pads),
            ["instances", ["project", _q("bipedal_duck"), [
                "path", _q(f"/{sheet}"), ["reference", _q(ref)], ["unit", 1]]]],
        ])
        for pin, px, py, angle in _pin_sites(part):
            key = f"{ref}.{pin.name}"
            net = pin_nets[key]
            wx, wy = round(x + px, 2), round(y - py, 2)  # Y-up -> Y-down
            lx = round(wx + (-5.08 if angle == 0 else 5.08), 2)
            justify = "right" if angle == 0 else "left"
            wiring.extend([
                ["wire", ["pts", ["xy", wx, wy], ["xy", lx, wy]],
                 ["stroke", ["width", 0], ["type", "default"]],
                 ["uuid", _q(det_uuid(f"wire.{key}"))]],
                ["label", _q(net), ["at", lx, wy, 180 if angle == 0 else 0],
                 ["fields_autoplaced", "yes"], _effects(["justify", justify, "bottom"]),
                 ["uuid", _q(det_uuid(f"label.{key}.{net}"))]],
            ])

    return format_sexpr([
        "kicad_sch", ["version", KICAD_SCH_VERSION], ["generator", _q(GENERATOR_NAME)],
        ["generator_version", _q("1.0")], ["uuid", _q(sheet)], ["paper", _q("A2")],
        ["title_block",
         ["title", _q("Bipedal Duck - Carrier Board (Base + Edge)")],
         ["date", _q(STATIC_DATE)], ["rev", _q("1.0")],
         ["company", _q(f"SPDX-License-Identifier: {SPDX_LICENSE}")],
         ["comment", 1, _q("Deterministic schematic generated from electronics/spec.py")],
         ["comment", 2, _q("Values marked est. pending bench measurement")],
         ["comment", 3, _q(f"License: {SPDX_LICENSE} (see electronics/kicad/LICENSE)")],
         ["comment", 4, _q("Fuse values read base/edge; see the per-SKU BOM for population")]],
        ["lib_symbols", *(libs[k] for k in sorted(libs))],
        *symbols, *wiring,
        ["sheet_instances", ["path", _q("/"), ["page", _q("1")]]],
    ]) + "\n"


def _render_netlist(sku: str) -> str:
    comps = [
        ["comp", ["ref", _q(ref)], ["value", _q(p.value)], ["footprint", _q(p.footprint)],
         ["datasheet", _q("~")], ["description", _q(p.description)],
         ["libsource", ["lib", _q("bipedal_duck")], ["part", _q(ref)],
          ["description", _q(p.description)]],
         ["sheetpath", ["names", _q("/")], ["tstamps", _q("/")]],
         ["tstamps", _q(det_uuid(f"sym.{ref}"))]]
        for ref, p in _populated(sku)
    ]
    nets = []
    for code, name in enumerate(sorted(spec.NETS[sku]), start=1):
        nodes = [
            ["node", ["ref", _q(ref)], ["pin", _q(pad)], ["pinfunction", _q(pin.name)],
             ["pintype", _q(pin.etype)]]
            for ref, pin in (spec.PIN_MAP[m] for m in sorted(spec.NETS[sku][name]))
            for pad in pin.pads
        ]
        nets.append(["net", ["code", _q(str(code))], ["name", _q(name)],
                     ["class", _q("Default")], *nodes])
    return format_sexpr([
        "export", ["version", _q("E")],
        ["design", ["source", _q(SCH_NAME)], ["date", _q(STATIC_DATE)],
         ["tool", _q(GENERATOR_NAME)],
         ["sheet", ["number", _q("1")], ["name", _q("/")], ["tstamps", _q("/")],
          ["title_block", ["title", _q(f"Bipedal Duck - {sku.upper()} SKU")],
           ["company", _q(f"SPDX-License-Identifier: {SPDX_LICENSE}")]]]],
        ["components", *comps], ["nets", *nets],
    ]) + "\n"


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _write_bom(path: Path, sku: str) -> None:
    _write_csv(
        path,
        ["Reference", "Value", "Quantity", "Description", "Footprint", "SKU", "MPN", "LCSC",
         "Assembly"],
        [[ref, p.value, 1, p.description, p.footprint, sku, p.mpn, p.lcsc, p.asm]
         for ref, p in _populated(sku)],
    )


def _write_jlcpcb_bom(path: Path, sku: str) -> None:
    """JLCPCB assembly BOM: populated SMT parts only; THT and kit parts are fitted by hand."""
    groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for ref, p in _populated(sku):
        if p.asm == "smt":
            groups[(p.value, p.footprint.split(":", 1)[1], p.lcsc)].append(ref)
    _write_csv(
        path,
        ["Comment", "Designator", "Footprint", "LCSC Part #"],
        [[value, ",".join(refs), footprint, lcsc]
         for (value, footprint, lcsc), refs in sorted(groups.items(), key=lambda kv: kv[1][0])],
    )


def generate(out_dir: str | Path, sku: str) -> dict[str, Path]:
    """Write the shared schematic plus the SKU's netlist, BOM and JLCPCB BOM."""
    _check_sku(sku)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    files = {
        "sch": out_path / SCH_NAME,
        "net": out_path / f"{sku}.net",
        "bom": out_path / f"{sku}_bom.csv",
        "jlcpcb_bom": out_path / f"jlcpcb_bom_{sku}.csv",
    }
    files["sch"].write_text(_render_schematic(), encoding="utf-8")
    files["net"].write_text(_render_netlist(sku), encoding="utf-8")
    _write_bom(files["bom"], sku)
    _write_jlcpcb_bom(files["jlcpcb_bom"], sku)
    return files


# ---------------------------------------------------------------------------
# Pure-Python schematic/netlist ERC
# ---------------------------------------------------------------------------
def _need_child(
    node: SexprTree, tag: str, min_len: int, violations: list[Violation], where: str, msg: str
) -> SexprTree | None:
    child = find_child(node, tag)
    if child is None or len(child) < min_len:
        violations.append(Violation("parse-error", where, msg))
        return None
    return child


def _xy(
    node: SexprTree, violations: list[Violation], where: str, msg: str
) -> tuple[float, float] | None:
    try:
        return float(node[1]), float(node[2])
    except ValueError:
        violations.append(Violation("parse-error", where, msg))
        return None


def _coord_key(x: float, y: float) -> tuple[int, int]:
    return (round(x * 100), round(y * 100))


def _infer_sku(path: Path, refs: set[str]) -> str:
    stem = path.stem.lower()
    for sku in spec.SKUS:
        if sku in stem:
            return sku
    return "edge" if "C_HOLD_1" in refs else "base"


def _validate_parsed_nets(
    parsed_nets: dict[str, tuple[list[str], list[str]]],
    expected_nets: dict[str, tuple[str, ...]],
    where: str,
) -> list[Violation]:
    """Check parsed "REF.pad" nets against logical spec nets and basic electrical rules."""
    v: list[Violation] = []
    for net, (pins, etypes) in sorted(parsed_nets.items()):
        refs = [pin.rsplit(".", 1)[0] for pin in pins]
        if len(set(refs)) < 2:
            v.append(Violation("erc_single_pin_net", net, f"Net {net!r} has < 2 parts: {pins}"))
        if etypes.count("power_out") > 1:
            v.append(Violation("erc_power_conflict", net, f"Net {net!r} has >1 power_out drivers"))
        if len({r for r, t in zip(refs, etypes, strict=True) if t == "output"}) > 1:
            v.append(Violation("erc_output_conflict", net, f"Net {net!r} has >1 output drivers"))

    for rail in POWER_RAIL_NETS:
        if rail not in parsed_nets:
            v.append(Violation("erc_missing_power_net", rail, f"Missing power rail {rail!r}"))
        elif "power_out" not in parsed_nets[rail][1]:
            v.append(
                Violation("erc_undriven_power_net", rail, f"Power net {rail!r} has no power_out")
            )

    expected = {
        net: sorted(
            f"{ref}.{pad}" for ref, pin in (spec.PIN_MAP[m] for m in members) for pad in pin.pads
        )
        for net, members in expected_nets.items()
    }
    actual = {net: sorted(pins) for net, (pins, _) in parsed_nets.items()}
    for net in sorted(set(expected) | set(actual)):
        if expected.get(net) != actual.get(net):
            v.append(Violation(
                "erc_netlist_mismatch", net,
                f"Net mismatch for {net!r} in {where}: "
                f"expected={expected.get(net)} got={actual.get(net)}",
            ))
    return v


def _erc_netlist_ast(root: SexprTree, path: Path, sku: str | None) -> list[Violation]:
    if not root or root[0] != "export":
        return [Violation("erc_parse", str(path), "Root S-expression is not (export ...)")]
    nets_node = find_child(root, "nets")
    if nets_node is None:
        return [Violation("erc_parse", str(path), "Missing (nets ...) block in netlist")]

    violations: list[Violation] = []
    refs: set[str] = set()
    if (comps_node := find_child(root, "components")) is not None:
        for comp in find_children(comps_node, "comp"):
            if ref := _need_child(comp, "ref", 2, violations, str(path), "Comp missing (ref ...)"):
                refs.add(str(ref[1]))

    parsed_nets: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for net_node in find_children(nets_node, "net"):
        name_node = _need_child(net_node, "name", 2, violations, str(path), "Missing (name ...)")
        if name_node is None:
            continue
        net_name = str(name_node[1])
        for n in find_children(net_node, "node"):
            ref_n, pin_n = find_child(n, "ref"), find_child(n, "pin")
            if not (ref_n and pin_n and len(ref_n) >= 2 and len(pin_n) >= 2):
                violations.append(
                    Violation("parse-error", net_name, "Net node missing (ref ...) or (pin ...)")
                )
                continue
            ptype_n = find_child(n, "pintype")
            pins, etypes = parsed_nets[net_name]
            pins.append(f"{ref_n[1]}.{pin_n[1]}")
            etypes.append(str(ptype_n[1]) if ptype_n and len(ptype_n) >= 2 else "passive")

    target_sku = sku if sku is not None else _infer_sku(path, refs)
    return [*violations, *_validate_parsed_nets(parsed_nets, spec.NETS[target_sku], path.name)]


def _collect_lib_pins(
    lib_sym: SexprTree, lib_id: str, violations: list[Violation]
) -> dict[str, tuple[float, float, str]]:
    """Return {pin_number: (px, py, etype)} from a lib_symbol and its unit sub-symbols."""
    pins: dict[str, tuple[float, float, str]] = {}

    def _walk(node: SexprTree) -> None:
        for p in find_children(node, "pin"):
            at_node, num_node = find_child(p, "at"), find_child(p, "number")
            if len(p) < 3 or not at_node or not num_node or len(at_node) < 3 or len(num_node) < 2:
                violations.append(Violation("parse-error", lib_id, "Malformed (pin ...)"))
                continue
            if xy := _xy(at_node, violations, lib_id, "Non-numeric (at ...) on lib_symbol pin"):
                pins[str(num_node[1])] = (*xy, str(p[1]))
        for sub in find_children(node, "symbol"):
            _walk(sub)

    _walk(lib_sym)
    return pins


def _erc_schematic_ast(root: SexprTree, path: Path) -> list[Violation]:
    if not root or root[0] != "kicad_sch":
        return [Violation("erc_parse", str(path), "Root S-expression is not (kicad_sch ...)")]
    lib_node = find_child(root, "lib_symbols")
    if lib_node is None:
        return [Violation("erc_parse", str(path), "Missing (lib_symbols ...) block")]

    violations: list[Violation] = []
    ver_node = find_child(root, "version")
    try:
        version = int(ver_node[1]) if ver_node and len(ver_node) >= 2 else None
    except (TypeError, ValueError):
        version = None
    if version != KICAD_SCH_VERSION:
        violations.append(
            Violation("erc_version", str(path), f"Expected version {KICAD_SCH_VERSION}")
        )

    lib_pins: dict[str, dict[str, tuple[float, float, str]]] = {}
    for sym in find_children(lib_node, "symbol"):
        if len(sym) < 2:
            violations.append(Violation("parse-error", str(path), "Malformed lib_symbol"))
            continue
        lib_pins[str(sym[1])] = _collect_lib_pins(sym, str(sym[1]), violations)

    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(pt: tuple[int, int]) -> tuple[int, int]:
        root_pt = parent.setdefault(pt, pt)
        while parent[root_pt] != root_pt:
            parent[root_pt] = parent[parent[root_pt]]
            root_pt = parent[root_pt]
        return root_pt

    for wire in find_children(root, "wire"):
        pts_node = _need_child(wire, "pts", 1, violations, str(path), "Wire missing (pts ...)")
        if pts_node is None:
            continue
        xys = find_children(pts_node, "xy")
        if len(xys) < 2 or any(len(xy) < 3 for xy in xys):
            violations.append(Violation("parse-error", str(path), "Wire has malformed (xy ...)"))
            continue
        pts = [_xy(xy, violations, str(path), "Wire has non-numeric (xy ...)") for xy in xys]
        if any(pt is None for pt in pts):
            continue
        coords = [_coord_key(*pt) for pt in pts if pt is not None]
        for a, b in zip(coords, coords[1:], strict=False):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

    labels_by_root: dict[tuple[int, int], set[str]] = defaultdict(set)
    for tag in ("label", "global_label", "hierarchical_label"):
        for lbl in find_children(root, tag):
            if len(lbl) < 2:
                violations.append(Violation("parse-error", str(path), f"Malformed ({tag} ...)"))
                continue
            net_name = str(lbl[1])
            at_n = _need_child(lbl, "at", 3, violations, net_name, f"({tag} ...) missing (at ...)")
            if at_n is not None and (
                pt := _xy(at_n, violations, net_name, f"({tag} ...) non-numeric (at ...)")
            ):
                labels_by_root[find(_coord_key(*pt))].add(net_name)

    parsed_nets: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for sym in find_children(root, "symbol"):
        lib_id_n, at_n = find_child(sym, "lib_id"), find_child(sym, "at")
        if not lib_id_n or not at_n or len(lib_id_n) < 2 or len(at_n) < 3:
            violations.append(
                Violation("parse-error", str(path), "Symbol missing (lib_id ...) or (at ...)")
            )
            continue
        lib_id = str(lib_id_n[1])
        sxy = _xy(at_n, violations, lib_id, "Symbol has non-numeric (at ...)")
        if sxy is None:
            continue
        try:
            rot = float(at_n[3]) if len(at_n) >= 4 else 0.0
        except ValueError:
            violations.append(Violation("parse-error", lib_id, "Symbol has non-numeric (at ...)"))
            continue

        ref = next(
            (str(p[2]) for p in find_children(sym, "property")
             if len(p) >= 3 and p[1] == "Reference"),
            "",
        )
        if not ref:
            violations.append(Violation("erc_missing_ref", lib_id, "Symbol missing Reference"))
            continue
        if lib_id not in lib_pins:
            violations.append(Violation("erc_missing_lib_symbol", ref, f"Missing {lib_id!r}"))
            continue

        placed = {str(p[1]) for p in find_children(sym, "pin") if len(p) >= 2}
        sx, sy = sxy
        for pin_num, (px, py, etype) in lib_pins[lib_id].items():
            pin_id = f"{ref}.{pin_num}"
            if pin_num not in placed:
                violations.append(Violation("erc_missing_pin_instance", pin_id, "Missing pin"))
                continue
            rad = math.radians(rot)
            wx = sx + (px * math.cos(rad) + py * math.sin(rad) if rot else px)
            wy = sy - (-px * math.sin(rad) + py * math.cos(rad) if rot else py)
            labels = labels_by_root.get(find(_coord_key(wx, wy)), set())
            if not labels:
                violations.append(Violation("erc_unconnected_pin", pin_id, "Pin is unconnected"))
            elif len(labels) > 1:
                violations.append(
                    Violation("erc_net_conflict", pin_id, f"Conflict {sorted(labels)}")
                )
            else:
                pins, etypes = parsed_nets[next(iter(labels))]
                pins.append(pin_id)
                etypes.append(etype)

    return [*violations, *_validate_parsed_nets(parsed_nets, spec.BOARD_NETS, path.name)]


def erc(sch_or_net_path: str | Path, sku: str | None = None) -> list[Violation]:
    """Run pure-Python ERC: schematics against BOARD_NETS, netlists against NETS[sku].

    Checks performed:
    1. Netlist parity with the spec (every net, every "REF.pad").
    2. No single-pin nets (each net joins at least two parts).
    3. No net with more than one power_out driver.
    4. No net with more than one output driver.
    5. Every power rail exists and is driven by a power_out.
    """
    if sku is not None:
        _check_sku(sku)
    path = Path(sch_or_net_path)
    root = parse_sexpr(path.read_text(encoding="utf-8"))
    if path.suffix == ".net" or (root and root[0] == "export"):
        return _erc_netlist_ast(root, path, sku)
    return _erc_schematic_ast(root, path)


def kicad_cli_erc(sch_path: str | Path) -> list[Violation] | None:
    """Run kicad-cli schematic ERC if installed; return None if kicad-cli is absent."""
    cli = shutil.which("kicad-cli")
    if cli is None:
        return None
    path = Path(sch_path)
    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "erc.json"
        cmd = [cli, "sch", "erc", "--format", "json", "--severity-error",
               "--output", str(out_json), str(path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if not out_json.exists():
            msg = proc.stderr.strip() or f"kicad-cli exited with {proc.returncode}"
            return [Violation("kicad_cli_erc", str(path), msg)] if proc.returncode != 0 else []
        payload = json.loads(out_json.read_text(encoding="utf-8"))

    return [
        Violation(str(item.get("type", "kicad_cli_error")), str(sheet.get("path", "/")),
                  str(item.get("description", "KiCad ERC error")))
        for sheet in payload.get("sheets", [])
        for item in sheet.get("violations", [])
        if str(item.get("severity", "")).lower() == "error"
    ]
