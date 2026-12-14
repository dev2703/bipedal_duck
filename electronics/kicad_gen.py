"""Deterministic KiCad 8 schematic, BOM, netlist generator and pure-Python ERC (Slice 4)."""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
import tempfile
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, NamedTuple

from . import spec
from .power_tree import EDGE_HOLDUP_CAP_VALUE, EDGE_HOLDUP_FOOTPRINT
from .spec import Violation

KICAD_SCH_VERSION = 20231120
SPDX_LICENSE = "CERN-OHL-P-2.0"
GENERATOR_NAME = "bipedal_duck.kicad_gen"
STATIC_DATE = "2026-01-01"
POWER_RAIL_NETS: tuple[str, ...] = (
    "2S_BATT", "2S_SERVO", "5V_ANTENNA_BEC", "5V_SBC", "3V3_PICO", "GND"
)


class _PinDef(NamedTuple):
    number: str
    etype: str  # power_in, power_out, input, output, bidirectional, passive
    side: str   # left, right
    offset_idx: int


class _PartSpec(NamedTuple):
    ref: str
    lib_id: str
    value: str
    footprint: str
    description: str
    x: float
    y: float
    pins: tuple[_PinDef, ...]
    in_bom: bool = True
    is_power_flag: bool = False


_P = _PinDef
_TWO_PIN = (_P("1", "passive", "left", 0), _P("2", "passive", "right", 0))
_DIODE_PIN = (_P("A", "passive", "left", 0), _P("K", "passive", "right", 0))
_REG3 = (_P("VIN", "power_in", "left", 0), _P("GND", "power_in", "left", 1),
         _P("VOUT", "passive", "right", 0))
_HDR_1X02 = "Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical"
_HDR_1X03 = "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical"
_R_0603 = "Resistor_SMD:R_0603_1608Metric"
_FUSE_FP = "Fuse:Fuse_Blade_Mini_10.9x3.6mm"
_PIN_MODE_TO_ETYPE = {
    "uart_tx": "output", "uart_rx": "input", "pwm_out": "output",
    "i2c_sda": "bidirectional", "i2c_scl": "output", "input": "input", "output": "output",
}


def _hdr3(sig: str, sig_type: str, vcc: str = "VCC") -> tuple[_PinDef, ...]:
    return (_P(vcc, "power_in", "left", 0), _P(sig, sig_type, "left", 1),
            _P("GND", "power_in", "left", 2))


def _det_uuid(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"bipedal_duck.kicad.{key}"))


def _q(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _half_height(pins_on_side: int) -> float:
    snapped = round(round((((pins_on_side - 1) * 2.54) / 2.0 + 2.54) / 2.54) * 2.54, 2)
    return max(2.54, snapped)


def _pin_local_xy(pin: _PinDef, total_on_side: int) -> tuple[float, float, int]:
    """Return (px, py, angle_deg) in KiCad lib_symbol space (Y-up)."""
    py = round(_half_height(total_on_side) - 2.54 - pin.offset_idx * 2.54, 2)
    return (-7.62, py, 0) if pin.side == "left" else (7.62, py, 180)


def _body_half_h(pins: tuple[_PinDef, ...]) -> float:
    return _half_height(max(1, *(sum(1 for p in pins if p.side == s) for s in ("left", "right"))))


def _fmt_ohms(ohms: int | None) -> str:
    if ohms is None or ohms <= 0:
        raise ValueError(f"Expected positive pull resistor value, got {ohms!r}")
    return f"{ohms / 1000:g}k" if ohms >= 1000 else str(ohms)


def _pico_gpio_pins() -> tuple[_PinDef, ...]:
    ordered = sorted(spec.PICO_PINS.values(), key=lambda p: p.gpio)
    return tuple(
        _P(f"GP{p.gpio}", _PIN_MODE_TO_ETYPE[p.mode], "left" if i < 4 else "right",
           3 + i if i < 4 else i - 4)
        for i, p in enumerate(ordered)
    )


def _build_parts(sku: str) -> list[_PartSpec]:
    if sku not in spec.SKUS:
        raise ValueError(f"Unknown SKU {sku!r}; expected one of {spec.SKUS}")
    is_edge, rails = sku == "edge", spec.RAILS[sku]
    rows: list[tuple[Any, ...]] = [
        ("J_BATT", "bipedal_duck:J_BATT", "XT60_2S_LIPO",
         "Connector_AMASS:AMASS_XT60-M_1x02_P7.20mm_Vertical",
         "2S LiPo XT60 Battery Input", 40.64, 45.72,
         (_P("1", "passive", "right", 0), _P("2", "passive", "right", 1))),
        ("F_MAIN", "bipedal_duck:F_MAIN", f"{rails['2S_BATT'].fuse_a:g}A_FUSE", _FUSE_FP,
         "Main Battery Protection Fuse", 76.20, 45.72, _TWO_PIN),
        ("SW_ESTOP", "bipedal_duck:SW_ESTOP", "ESTOP_LATCH_20A_DC",
         "Switch_Toggle:SW_SPST_PanelMount",
         "Hardware Latching E-Stop Switch (2S Servo Rail Only)", 114.30, 45.72, _TWO_PIN),
        ("U_SBC_BUCK", "bipedal_duck:U_SBC_BUCK", "5V_5A_BUCK" if is_edge else "5V_2.5A_BUCK",
         "Module:Buck_5V_Module", "Pre-E-Stop 5V SBC Buck Converter", 76.20, 81.28, _REG3),
        ("U_ANT_BEC", "bipedal_duck:U_ANT_BEC", "5V_3A_ANT_BEC", "Module:BEC_5V_3A",
         "Post-E-Stop 5V Antenna Servo BEC", 152.40, 45.72, _REG3),
        ("J_STS_BUS", "bipedal_duck:J_STS_BUS", "STS3215_BUS_14X", _HDR_1X03,
         "14x STS3215 Half-Duplex Serial Bus Header", 228.60, 45.72,
         _hdr3("DATA", "bidirectional")),
        ("J_ANT_L", "bipedal_duck:J_ANT_L", "MG90S_L", _HDR_1X03,
         "Left Antenna MG90S Servo Header", 228.60, 76.20, _hdr3("PWM", "input")),
        ("J_ANT_R", "bipedal_duck:J_ANT_R", "MG90S_R", _HDR_1X03,
         "Right Antenna MG90S Servo Header", 228.60, 106.68, _hdr3("PWM", "input")),
        ("J_SBC", "bipedal_duck:J_SBC", "RPi5_4GB_HEADER" if is_edge else "RPi_Zero_2W_HEADER",
         "Connector_PinHeader_2.54mm:PinHeader_2x20_P2.54mm_Vertical",
         "Host Single-Board Computer Interface Header", 292.10, 48.26,
         (_P("5V", "power_in", "left", 0), _P("GND", "power_in", "left", 1),
          _P("UART_RX", "input", "left", 2), _P("UART_TX", "output", "left", 3))),
        ("U_USBTTL", "bipedal_duck:U_USBTTL", "USB_TTL_STS3215", "Module:USB_TTL_HalfDuplex",
         "SBC USB-TTL Half-Duplex STS3215 Adapter (Never Pico 2)", 292.10, 86.36,
         _hdr3("DATA", "bidirectional", "5V")),
        ("U_PICO2", "bipedal_duck:U_PICO2", "RPi_Pico_2_RP2350", "Module:RPi_Pico_2",
         "Raspberry Pi Pico 2 (RP2350) Sensor & Antenna Coprocessor", 114.30, 152.40,
         (_P("VSYS", "power_in", "left", 0), _P("3V3", "passive", "left", 1),
          _P("GND", "power_in", "left", 2), *_pico_gpio_pins())),
        ("U_BNO085", "bipedal_duck:U_BNO085", "BNO085_IMU", "Module:BNO085_Breakout",
         "BNO085 9-DoF IMU Breakout", 190.50, 152.40,
         (_P("VCC", "power_in", "left", 0), _P("GND", "power_in", "left", 1),
          _P("SDA", "bidirectional", "right", 0), _P("SCL", "input", "right", 1))),
        ("J_FOOT_L", "bipedal_duck:J_FOOT_L", "FOOT_SW_L", _HDR_1X02,
         "Left Foot Contact Switch Header", 254.00, 142.24, _TWO_PIN),
        ("J_FOOT_R", "bipedal_duck:J_FOOT_R", "FOOT_SW_R", _HDR_1X02,
         "Right Foot Contact Switch Header", 254.00, 167.64, _TWO_PIN),
        ("SW_ESTOP_AUX", "bipedal_duck:SW_ESTOP_AUX", "ESTOP_AUX_SENSE", _HDR_1X02,
         "E-Stop Read-Only Auxiliary Contact to Pico 2", 254.00, 193.04, _TWO_PIN),
    ]
    pull_ups = (
        ("R1_SDA", "bno085_sda", "I2C SDA External Pull-Up to 3V3_PICO", 132.08),
        ("R2_SCL", "bno085_scl", "I2C SCL External Pull-Up to 3V3_PICO", 152.40),
        ("R3_FOOT_L", "left_foot_sw", "Left Foot Switch E9 External Pull-Up to 3V3_PICO", 172.72),
        ("R4_FOOT_R", "right_foot_sw", "Right Foot Switch E9 External Pull-Up to 3V3_PICO", 193.04),
        ("R5_ESTOP_PU", "estop_sense", "E-Stop Sense E9 External Pull-Up to 3V3_PICO", 213.36),
    )
    rows.extend(
        (ref, "bipedal_duck:R", _fmt_ohms(spec.PICO_PINS[k].pull_ohms), _R_0603, d, 317.5, y,
         _TWO_PIN)
        for ref, k, d, y in pull_ups
    )
    rows.extend([
        ("R6_LED", "bipedal_duck:R", "330", _R_0603,
         "Fault LED Current-Limiting Resistor", 254.00, 218.44, _TWO_PIN),
        ("D_FAULT", "bipedal_duck:D_LED", "RED_LED", "LED_SMD:LED_0603_1608Metric",
         "Fault Status Indicator LED", 284.48, 218.44, _DIODE_PIN),
    ])
    if is_edge:
        rows.extend([
            ("F_SBC", "Device:Fuse", f"{rails['5V_SBC'].fuse_a:g}A_FUSE", _FUSE_FP,
             "Edge Pre-E-Stop SBC Buck & Holdup Protection Fuse", 40.64, 127.00, _TWO_PIN),
            ("D_SBC_OR", "Device:D_Schottky", "SK84_SCHOTTKY_40V_8A", "Diode_SMD:D_SMC",
             "Edge SBC Holdup Reverse-Isolation ORing Schottky Diode", 76.20, 127.00, _DIODE_PIN),
            ("C_HOLDUP_1", "bipedal_duck:C_POL", EDGE_HOLDUP_CAP_VALUE, EDGE_HOLDUP_FOOTPRINT,
             "Edge 2S Buck Input Holdup Capacitor 1", 40.64, 81.28, _TWO_PIN),
            ("C_HOLDUP_2", "bipedal_duck:C_POL", EDGE_HOLDUP_CAP_VALUE, EDGE_HOLDUP_FOOTPRINT,
             "Edge 2S Buck Input Holdup Capacitor 2", 40.64, 104.14, _TWO_PIN),
        ])

    parts = [_PartSpec(*row) for row in rows]
    pwr_flags = [
        ("PWR_2S_BATT", 40.64, 226.06), ("PWR_2S_SERVO", 76.20, 226.06),
        ("PWR_5V_ANT", 111.76, 226.06), ("PWR_5V_SBC", 147.32, 226.06),
        ("PWR_3V3", 182.88, 226.06), ("PWR_GND", 218.44, 226.06),
        *( [("PWR_2S_SBC_HOLDUP", 40.64, 241.30)] if is_edge else [] ),
    ]
    for ref, px, py in pwr_flags:
        parts.append(_PartSpec(
            ref, "power:PWR_FLAG", "PWR_FLAG", "", "KiCad Power Flag", px, py,
            (_P("1", "power_out", "right", 0),), in_bom=False, is_power_flag=True,
        ))
    return parts


def _pin_to_net_map(sku: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for net_name, pins in spec.NETS[sku].items():
        for pin in pins:
            if pin in mapping:
                raise ValueError(f"Pin {pin} assigned to multiple nets in spec.NETS[{sku!r}]")
            mapping[pin] = net_name
    return mapping


def _effects(hide: bool = False, justify: str = "") -> str:
    extra = (f" ({justify})" if justify else "") + (" hide" if hide else "")
    return f"(effects (font (size 1.27 1.27)){extra})"


def _prop(
    indent: str, name: str, val: str, x: float, y: float, *,
    hide: bool = False, multiline: bool = False,
) -> str:
    eff = _effects(hide=hide)
    head = f"{indent}(property {_q(name)} {_q(val)} (at {x} {y} 0)"
    return f"{head}\n{indent}  {eff}\n{indent})" if multiline else f"{head} {eff})"


def _render_lib_symbol(part: _PartSpec) -> str:
    lib_id, short_name = part.lib_id, part.lib_id.split(":", 1)[1]
    yn = "yes" if part.in_bom else "no"
    lines = [
        f"    (symbol {_q(lib_id)}" + ("\n      (power)" if part.is_power_flag else ""),
        "      (pin_names (offset 1.016))",
        "      (exclude_from_sim no)",
        f"      (in_bom {yn})",
        f"      (on_board {yn})",
        _prop("      ", "Reference", "U", 0, 5.08),
        _prop("      ", "Value", part.value, 0, -5.08),
        _prop("      ", "Footprint", part.footprint, 0, 0, hide=True),
        _prop("      ", "Datasheet", "~", 0, 0, hide=True),
    ]
    if part.is_power_flag:
        return "\n".join([
            *lines,
            f'      (symbol {_q(short_name + "_0_1")}',
            "        (polyline (pts (xy 0 0) (xy 2.54 0)) "
            "(stroke (width 0) (type default)) (fill (type none)))",
            "      )",
            f'      (symbol {_q(short_name + "_1_1")}',
            "        (pin power_out line (at 0 0 0) (length 0)",
            f'          (name "PWR_FLAG" {_effects()})',
            f'          (number "1" {_effects()})',
            "        )",
            "      )",
            "    )",
        ])

    half_h = _body_half_h(part.pins)
    lines.extend([
        f'      (symbol {_q(short_name + "_0_1")}',
        f"        (rectangle (start -5.08 {half_h}) (end 5.08 {-half_h})",
        "          (stroke (width 0.254) (type default))",
        "          (fill (type background))",
        "        )",
        "      )",
        f'      (symbol {_q(short_name + "_1_1")}',
    ])
    side_counts = {s: sum(1 for p in part.pins if p.side == s) for s in ("left", "right")}
    for p in part.pins:
        px, py, angle = _pin_local_xy(p, side_counts[p.side])
        lines.extend([
            f"        (pin {p.etype} line (at {px} {py} {angle}) (length 2.54)",
            f"          (name {_q(p.number)} {_effects()})",
            f"          (number {_q(p.number)} {_effects()})",
            "        )",
        ])
    return "\n".join([*lines, "      )", "    )"])


def _render_schematic(sku: str, parts: list[_PartSpec], pin_to_net: dict[str, str]) -> str:
    sheet_uuid = _det_uuid(f"{sku}.sheet")
    seen_libs: dict[str, _PartSpec] = {}
    for p in parts:
        seen_libs.setdefault(p.lib_id, p)

    out = [
        "(kicad_sch",
        f"  (version {KICAD_SCH_VERSION})",
        f"  (generator {_q(GENERATOR_NAME)})",
        '  (generator_version "1.0")',
        f"  (uuid {_q(sheet_uuid)})",
        '  (paper "A3")',
        "  (title_block",
        f"    (title {_q(f'Bipedal Duck - {sku.upper()} SKU')})",
        f"    (date {_q(STATIC_DATE)})",
        '    (rev "1.0")',
        f"    (company {_q(f'SPDX-License-Identifier: {SPDX_LICENSE}')})",
        '    (comment 1 "Deterministic schematic generated from electronics/spec.py")',
        '    (comment 2 "Values marked est. pending bench measurement")',
        f'    (comment 3 {_q(f"License: {SPDX_LICENSE} (see electronics/kicad/LICENSE)")})',
        "  )",
        "  (lib_symbols",
        *(_render_lib_symbol(seen_libs[lib_id]) for lib_id in sorted(seen_libs)),
        "  )",
    ]
    wires_and_labels: list[str] = []
    for part in parts:
        yn = "yes" if part.in_bom else "no"
        half_h = 2.54 if part.is_power_flag else _body_half_h(part.pins)
        out.extend([
            f"  (symbol (lib_id {_q(part.lib_id)}) (at {part.x} {part.y} 0) (unit 1)",
            "    (exclude_from_sim no)",
            f"    (in_bom {yn})",
            f"    (on_board {yn})",
            "    (dnp no)",
            f"    (uuid {_q(_det_uuid(f'{sku}.sym.{part.ref}'))})",
            _prop("    ", "Reference", part.ref, part.x, round(part.y - half_h - 2.54, 2),
                  multiline=True),
            _prop("    ", "Value", part.value, part.x, round(part.y + half_h + 2.54, 2),
                  multiline=True),
            _prop("    ", "Footprint", part.footprint, part.x, part.y, hide=True, multiline=True),
            _prop("    ", "Datasheet", "~", part.x, part.y, hide=True, multiline=True),
        ])
        side_counts = {s: sum(1 for p in part.pins if p.side == s) for s in ("left", "right")}
        for p in part.pins:
            pin_uuid = _det_uuid(f"{sku}.sym.{part.ref}.pin.{p.number}")
            out.append(f"    (pin {_q(p.number)} (uuid {_q(pin_uuid)}))")
            if part.is_power_flag:
                wx, wy, lx, ly, lbl_angle = part.x, part.y, round(part.x + 5.08, 2), part.y, 0
            else:
                px, py, _ = _pin_local_xy(p, side_counts[p.side])
                wx, wy = round(part.x + px, 2), round(part.y - py, 2)  # Y-up -> Y-down
                lx = round(wx + (-5.08 if p.side == "left" else 5.08), 2)
                ly, lbl_angle = wy, (180 if p.side == "left" else 0)

            pin_key = f"{part.ref}.{p.number}"
            net_name = pin_to_net[pin_key]
            wires_and_labels.extend([
                f"  (wire (pts (xy {wx} {wy}) (xy {lx} {ly}))",
                "    (stroke (width 0) (type default))",
                f"    (uuid {_q(_det_uuid(f'{sku}.wire.{pin_key}'))})",
                "  )",
                f"  (label {_q(net_name)} (at {lx} {ly} {lbl_angle}) (fields_autoplaced yes)",
                f"    {_effects(justify='justify left bottom')}",
                f"    (uuid {_q(_det_uuid(f'{sku}.label.{pin_key}.{net_name}'))})",
                "  )",
            ])
        out.extend([
            "    (instances", '      (project "bipedal_duck"',
            f"        (path {_q('/' + sheet_uuid)}",
            f"          (reference {_q(part.ref)})", "          (unit 1)",
            "        )", "      )", "    )", "  )",
        ])

    return "\n".join([
        *out, *wires_and_labels,
        "  (sheet_instances", '    (path "/"', '      (page "1")', "    )", "  )", ")", "",
    ])


def _render_netlist(sku: str, parts: list[_PartSpec]) -> str:
    pin_etype = {f"{p.ref}.{pin.number}": pin.etype for p in parts for pin in p.pins}
    lines = [
        '(export (version "E")',
        "  (design",
        f"    (source {_q(f'{sku}.kicad_sch')})",
        f"    (date {_q(STATIC_DATE)})",
        f"    (tool {_q(GENERATOR_NAME)})",
        '    (sheet (number "1") (name "/") (tstamps "/")',
        "      (title_block",
        f"        (title {_q(f'Bipedal Duck - {sku.upper()} SKU')})",
        f"        (company {_q(f'SPDX-License-Identifier: {SPDX_LICENSE}')})",
        "      )",
        "    )",
        "  )",
        "  (components",
    ]
    for p in sorted(parts, key=lambda item: item.ref):
        if p.is_power_flag:
            continue
        lib_name, part_name = p.lib_id.split(":", 1)
        lines.extend([
            f"    (comp (ref {_q(p.ref)})",
            f"      (value {_q(p.value)})",
            f"      (footprint {_q(p.footprint)})",
            '      (datasheet "~")',
            f"      (description {_q(p.description)})",
            f"      (libsource (lib {_q(lib_name)}) (part {_q(part_name)}) "
            f"(description {_q(p.description)}))",
            '      (sheetpath (names "/") (tstamps "/"))',
            f"      (tstamps {_q(_det_uuid(f'{sku}.sym.{p.ref}'))})",
            "    )",
        ])
    lines.extend(["  )", "  (nets"])
    for idx, net_name in enumerate(sorted(spec.NETS[sku]), start=1):
        lines.extend([f'    (net (code "{idx}") (name {_q(net_name)})', '      (class "Default")'])
        for pin_ref in sorted(spec.NETS[sku][net_name]):
            ref, pin_num = pin_ref.split(".", 1)
            etype = pin_etype.get(pin_ref, "passive")
            lines.append(
                f"      (node (ref {_q(ref)}) (pin {_q(pin_num)}) "
                f"(pinfunction {_q(pin_num)}) (pintype {_q(etype)}))"
            )
        lines.append("    )")
    return "\n".join([*lines, "  )", ")", ""])


def _write_bom(bom_path: Path, sku: str, parts: list[_PartSpec]) -> None:
    with bom_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Reference", "Value", "Quantity", "Description", "Footprint", "SKU"])
        for p in sorted(parts, key=lambda item: item.ref):
            if p.in_bom:
                writer.writerow([p.ref, p.value, 1, p.description, p.footprint, sku])


def generate(out_dir: str | Path, sku: str) -> dict[str, Path]:
    """Deterministically generate .kicad_sch, _bom.csv, and .net for a SKU."""
    if sku not in spec.SKUS:
        raise ValueError(f"Unknown SKU {sku!r}; expected one of {spec.SKUS}")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    parts, pin_to_net = _build_parts(sku), _pin_to_net_map(sku)

    declared = {f"{p.ref}.{pin.number}" for p in parts for pin in p.pins}
    expected = set(pin_to_net)
    if declared != expected:
        raise ValueError(
            f"Schematic symbol pins mismatch NETS[{sku!r}]: "
            f"-{sorted(expected - declared)} +{sorted(declared - expected)}"
        )

    sch_file, bom_file, net_file = (
        out_path / f"{sku}.kicad_sch", out_path / f"{sku}_bom.csv", out_path / f"{sku}.net"
    )
    sch_file.write_text(_render_schematic(sku, parts, pin_to_net), encoding="utf-8")
    _write_bom(bom_file, sku, parts)
    net_file.write_text(_render_netlist(sku, parts), encoding="utf-8")
    return {"sch": sch_file, "bom": bom_file, "net": net_file}


# ---------------------------------------------------------------------------
# Pure-Python S-expression parser & schematic/netlist ERC
# ---------------------------------------------------------------------------
_SEXPR_RE = re.compile(r'\s+|([()])|("(?:\\.|[^"\\])*")|(")|([^\s()"]+)')


def _parse_sexpr(text: str) -> list[Any]:
    stack: list[list[Any]] = [[]]
    for m in _SEXPR_RE.finditer(text):
        paren, quoted, bad_quote, atom = m.groups()
        if paren == "(":
            node: list[Any] = []
            stack[-1].append(node)
            stack.append(node)
        elif paren == ")":
            if len(stack) == 1:
                raise ValueError("Unbalanced ')' in S-expression")
            stack.pop()
        elif quoted is not None:
            stack[-1].append(re.sub(r'\\(["\\])', r"\1", quoted[1:-1]))
        elif bad_quote is not None:
            raise ValueError("Unterminated string in S-expression")
        elif atom is not None:
            stack[-1].append(atom)
    if len(stack) != 1:
        raise ValueError("Unclosed '(' in S-expression")
    if len(stack[0]) != 1 or not isinstance(stack[0][0], list):
        raise ValueError("Expected single root S-expression")
    return stack[0][0]


def _find_children(node: list[Any], tag: str) -> list[list[Any]]:
    return [c for c in node if isinstance(c, list) and c and c[0] == tag]


def _find_child(node: list[Any], tag: str) -> list[Any] | None:
    return next((c for c in node if isinstance(c, list) and c and c[0] == tag), None)


def _need_child(
    node: list[Any], tag: str, min_len: int, violations: list[Violation], where: str, msg: str
) -> list[Any] | None:
    child = _find_child(node, tag)
    if child is None or len(child) < min_len:
        violations.append(Violation("parse-error", where, msg))
        return None
    return child


def _xy(
    node: list[Any], violations: list[Violation], where: str, msg: str
) -> tuple[float, float] | None:
    try:
        return float(node[1]), float(node[2])
    except ValueError:
        violations.append(Violation("parse-error", where, msg))
        return None


def _coord_key(x: float, y: float) -> tuple[int, int]:
    return (round(x * 100), round(y * 100))


def _infer_sku(path: Path, title_text: str, refs: set[str]) -> str:
    combined = f"{title_text} {path.stem}".lower()
    if "edge" in combined:
        return "edge"
    if "base" in combined:
        return "base"
    edge_refs = ("C_HOLDUP_1", "C_HOLDUP_2", "F_SBC", "D_SBC_OR")
    return "edge" if any(r in refs for r in edge_refs) else "base"


def _validate_parsed_nets(
    parsed_nets: dict[str, tuple[list[str], list[str]]], sku: str | None, where: str
) -> list[Violation]:
    v: list[Violation] = []
    for net, (pins, etypes) in sorted(parsed_nets.items()):
        if len(pins) < 2:
            v.append(Violation("erc_single_pin_net", net, f"Net {net!r} has < 2 pins: {pins}"))
        if etypes.count("power_out") > 1:
            v.append(Violation("erc_power_conflict", net, f"Net {net!r} has >1 power_out drivers"))
        if etypes.count("output") > 1:
            v.append(Violation("erc_output_conflict", net, f"Net {net!r} has >1 output drivers"))

    for rail in [*POWER_RAIL_NETS, *(["2S_SBC_HOLDUP"] if sku == "edge" else [])]:
        if rail not in parsed_nets:
            v.append(Violation("erc_missing_power_net", rail, f"Missing power rail {rail!r}"))
        elif "power_out" not in parsed_nets[rail][1]:
            v.append(
                Violation("erc_undriven_power_net", rail, f"Power net {rail!r} has no power_out")
            )

    if sku is not None:
        if sku not in spec.NETS:
            raise ValueError(f"Unknown SKU {sku!r}")
        expected = {k: sorted(val) for k, val in spec.NETS[sku].items()}
        actual = {k: sorted(pins) for k, (pins, _) in parsed_nets.items()}
        for net in sorted(set(expected) | set(actual)):
            if expected.get(net) != actual.get(net):
                v.append(Violation(
                    "erc_netlist_mismatch", net,
                    f"Net mismatch for {net!r} in {where}: "
                    f"expected={expected.get(net)} got={actual.get(net)}",
                ))
    return v


def _erc_netlist_ast(root: list[Any], path: Path, sku: str | None) -> list[Violation]:
    if not root or root[0] != "export":
        return [Violation("erc_parse", str(path), "Root S-expression is not (export ...)")]
    nets_node = _find_child(root, "nets")
    if nets_node is None:
        return [Violation("erc_parse", str(path), "Missing (nets ...) block in netlist")]

    violations: list[Violation] = []
    refs: set[str] = set()
    if (comps_node := _find_child(root, "components")) is not None:
        for comp in _find_children(comps_node, "comp"):
            if ref := _need_child(comp, "ref", 2, violations, str(path), "Comp missing (ref ...)"):
                refs.add(str(ref[1]))

    parsed_nets: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for net_node in _find_children(nets_node, "net"):
        name_node = _need_child(net_node, "name", 2, violations, str(path), "Missing (name ...)")
        if name_node is None:
            continue
        net_name = str(name_node[1])
        for n in _find_children(net_node, "node"):
            ref_n, pin_n = _find_child(n, "ref"), _find_child(n, "pin")
            if not (ref_n and pin_n and len(ref_n) >= 2 and len(pin_n) >= 2):
                violations.append(
                    Violation("parse-error", net_name, "Net node missing (ref ...) or (pin ...)")
                )
                continue
            ptype_n = _find_child(n, "pintype")
            pins, etypes = parsed_nets[net_name]
            pins.append(f"{ref_n[1]}.{pin_n[1]}")
            etypes.append(str(ptype_n[1]) if ptype_n and len(ptype_n) >= 2 else "passive")

    target_sku = sku if sku is not None else _infer_sku(path, "", refs)
    return [*violations, *_validate_parsed_nets(parsed_nets, target_sku, path.name)]


def _collect_lib_pins(
    lib_sym: list[Any], lib_id: str, violations: list[Violation]
) -> dict[str, tuple[float, float, str]]:
    """Return {pin_number: (px, py, etype)} from a lib_symbol and its unit sub-symbols."""
    pins: dict[str, tuple[float, float, str]] = {}

    def _walk(node: list[Any]) -> None:
        for p in _find_children(node, "pin"):
            at_node, num_node = _find_child(p, "at"), _find_child(p, "number")
            if len(p) < 3 or not at_node or not num_node or len(at_node) < 3 or len(num_node) < 2:
                violations.append(Violation("parse-error", lib_id, "Malformed (pin ...)"))
                continue
            if xy := _xy(at_node, violations, lib_id, "Non-numeric (at ...) on lib_symbol pin"):
                pins[str(num_node[1])] = (*xy, str(p[1]))
        for sub in _find_children(node, "symbol"):
            _walk(sub)

    _walk(lib_sym)
    return pins


def _erc_schematic_ast(root: list[Any], path: Path, sku: str | None) -> list[Violation]:
    if not root or root[0] != "kicad_sch":
        return [Violation("erc_parse", str(path), "Root S-expression is not (kicad_sch ...)")]
    lib_node = _find_child(root, "lib_symbols")
    if lib_node is None:
        return [Violation("erc_parse", str(path), "Missing (lib_symbols ...) block")]

    violations: list[Violation] = []
    ver_node = _find_child(root, "version")
    if not ver_node or len(ver_node) < 2 or int(ver_node[1]) != KICAD_SCH_VERSION:
        violations.append(
            Violation("erc_version", str(path), f"Expected version {KICAD_SCH_VERSION}")
        )

    tb = _find_child(root, "title_block")
    t_node = _find_child(tb, "title") if tb is not None else None
    title_text = str(t_node[1]) if t_node and len(t_node) >= 2 else ""

    lib_pins: dict[str, dict[str, tuple[float, float, str]]] = {}
    for sym in _find_children(lib_node, "symbol"):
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

    for wire in _find_children(root, "wire"):
        pts_node = _need_child(wire, "pts", 1, violations, str(path), "Wire missing (pts ...)")
        if pts_node is None:
            continue
        xys = _find_children(pts_node, "xy")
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
        for lbl in _find_children(root, tag):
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
    refs: set[str] = set()
    for sym in _find_children(root, "symbol"):
        lib_id_n, at_n = _find_child(sym, "lib_id"), _find_child(sym, "at")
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
            (str(p[2]) for p in _find_children(sym, "property")
             if len(p) >= 3 and p[1] == "Reference"),
            "",
        )
        if not ref:
            violations.append(Violation("erc_missing_ref", lib_id, "Symbol missing Reference"))
            continue
        refs.add(ref)
        if lib_id not in lib_pins:
            violations.append(Violation("erc_missing_lib_symbol", ref, f"Missing {lib_id!r}"))
            continue

        placed = {str(p[1]) for p in _find_children(sym, "pin") if len(p) >= 2}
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

    target_sku = sku if sku is not None else _infer_sku(path, title_text, refs)
    return [*violations, *_validate_parsed_nets(parsed_nets, target_sku, path.name)]


def erc(sch_or_net_path: str | Path, sku: str | None = None) -> list[Violation]:
    """Run pure-Python S-expression ERC on a .kicad_sch or .net file."""
    path = Path(sch_or_net_path)
    root = _parse_sexpr(path.read_text(encoding="utf-8"))
    if path.suffix == ".net" or (root and root[0] == "export"):
        return _erc_netlist_ast(root, path, sku)
    return _erc_schematic_ast(root, path, sku)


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
