"""Deterministic KiCad 8 schematic, BOM, netlist generator and pure-Python ERC (Slice 4)."""

from __future__ import annotations

import csv
import json
import math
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
    "2S_BATT",
    "2S_SERVO",
    "5V_ANTENNA_BEC",
    "5V_SBC",
    "3V3_PICO",
    "GND",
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


def _det_uuid(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"bipedal_duck.kicad.{key}"))


def _q(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _snap(val: float) -> float:
    return round(round(val / 2.54) * 2.54, 2)


def _pin_local_xy(pin: _PinDef, total_on_side: int) -> tuple[float, float, int]:
    """Return (px, py, angle_deg) in KiCad lib_symbol space (Y-up)."""
    half_h = max(2.54, _snap(((total_on_side - 1) * 2.54) / 2.0 + 2.54))
    y_top = half_h - 2.54
    py = round(y_top - pin.offset_idx * 2.54, 2)
    if pin.side == "left":
        return (-7.62, py, 0)
    return (7.62, py, 180)


def _symbol_body_half_height(pins: tuple[_PinDef, ...]) -> float:
    left_n = sum(1 for p in pins if p.side == "left")
    right_n = sum(1 for p in pins if p.side == "right")
    max_n = max(1, left_n, right_n)
    return round(max(2.54, _snap(((max_n - 1) * 2.54) / 2.0 + 2.54)), 2)


_PIN_MODE_TO_ETYPE: dict[str, str] = {
    "uart_tx": "output",
    "uart_rx": "input",
    "pwm_out": "output",
    "i2c_sda": "bidirectional",
    "i2c_scl": "output",
    "input": "input",
    "output": "output",
}


def _fmt_ohms(ohms: int | None) -> str:
    if ohms is None or ohms <= 0:
        raise ValueError(f"Expected positive pull resistor value, got {ohms!r}")
    return f"{ohms / 1000:g}k" if ohms >= 1000 else str(ohms)


def _pico_gpio_pins() -> tuple[_PinDef, ...]:
    ordered = sorted(spec.PICO_PINS.values(), key=lambda p: p.gpio)
    defs: list[_PinDef] = []
    for idx, pin in enumerate(ordered):
        side = "left" if idx < 4 else "right"
        offset = 3 + idx if idx < 4 else idx - 4
        defs.append(_PinDef(f"GP{pin.gpio}", _PIN_MODE_TO_ETYPE[pin.mode], side, offset))
    return tuple(defs)


def _build_parts(sku: str) -> list[_PartSpec]:
    if sku not in spec.SKUS:
        raise ValueError(f"Unknown SKU {sku!r}; expected one of {spec.SKUS}")

    is_edge = sku == "edge"
    rails = spec.RAILS[sku]
    fuse_val = f"{rails['2S_BATT'].fuse_a:g}A_FUSE"
    buck_val = "5V_5A_BUCK" if is_edge else "5V_2.5A_BUCK"
    sbc_val = "RPi5_4GB_HEADER" if is_edge else "RPi_Zero_2W_HEADER"

    parts: list[_PartSpec] = [
        _PartSpec(
            "J_BATT",
            "bipedal_duck:J_BATT",
            "XT60_2S_LIPO",
            "Connector_AMASS:AMASS_XT60-M_1x02_P7.20mm_Vertical",
            "2S LiPo XT60 Battery Input",
            40.64,
            45.72,
            (
                _PinDef("1", "passive", "right", 0),
                _PinDef("2", "passive", "right", 1),
            ),
        ),
        _PartSpec(
            "F_MAIN",
            "bipedal_duck:F_MAIN",
            fuse_val,
            "Fuse:Fuse_Blade_Mini_10.9x3.6mm",
            "Main Battery Protection Fuse",
            76.20,
            45.72,
            (
                _PinDef("1", "passive", "left", 0),
                _PinDef("2", "passive", "right", 0),
            ),
        ),
        _PartSpec(
            "SW_ESTOP",
            "bipedal_duck:SW_ESTOP",
            "ESTOP_LATCH_20A_DC",
            "Switch_Toggle:SW_SPST_PanelMount",
            "Hardware Latching E-Stop Switch (2S Servo Rail Only)",
            114.30,
            45.72,
            (
                _PinDef("1", "passive", "left", 0),
                _PinDef("2", "passive", "right", 0),
            ),
        ),
        _PartSpec(
            "U_SBC_BUCK",
            "bipedal_duck:U_SBC_BUCK",
            buck_val,
            "Module:Buck_5V_Module",
            "Pre-E-Stop 5V SBC Buck Converter",
            76.20,
            81.28,
            (
                _PinDef("VIN", "power_in", "left", 0),
                _PinDef("GND", "power_in", "left", 1),
                _PinDef("VOUT", "passive", "right", 0),
            ),
        ),
        _PartSpec(
            "U_ANT_BEC",
            "bipedal_duck:U_ANT_BEC",
            "5V_3A_ANT_BEC",
            "Module:BEC_5V_3A",
            "Post-E-Stop 5V Antenna Servo BEC",
            152.40,
            45.72,
            (
                _PinDef("VIN", "power_in", "left", 0),
                _PinDef("GND", "power_in", "left", 1),
                _PinDef("VOUT", "passive", "right", 0),
            ),
        ),
        _PartSpec(
            "J_STS_BUS",
            "bipedal_duck:J_STS_BUS",
            "STS3215_BUS_14X",
            "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",
            "14x STS3215 Half-Duplex Serial Bus Header",
            228.60,
            45.72,
            (
                _PinDef("VCC", "power_in", "left", 0),
                _PinDef("DATA", "bidirectional", "left", 1),
                _PinDef("GND", "power_in", "left", 2),
            ),
        ),
        _PartSpec(
            "J_ANT_L",
            "bipedal_duck:J_ANT_L",
            "MG90S_L",
            "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",
            "Left Antenna MG90S Servo Header",
            228.60,
            76.20,
            (
                _PinDef("VCC", "power_in", "left", 0),
                _PinDef("PWM", "input", "left", 1),
                _PinDef("GND", "power_in", "left", 2),
            ),
        ),
        _PartSpec(
            "J_ANT_R",
            "bipedal_duck:J_ANT_R",
            "MG90S_R",
            "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",
            "Right Antenna MG90S Servo Header",
            228.60,
            106.68,
            (
                _PinDef("VCC", "power_in", "left", 0),
                _PinDef("PWM", "input", "left", 1),
                _PinDef("GND", "power_in", "left", 2),
            ),
        ),
        _PartSpec(
            "J_SBC",
            "bipedal_duck:J_SBC",
            sbc_val,
            "Connector_PinHeader_2.54mm:PinHeader_2x20_P2.54mm_Vertical",
            "Host Single-Board Computer Interface Header",
            292.10,
            48.26,
            (
                _PinDef("5V", "power_in", "left", 0),
                _PinDef("GND", "power_in", "left", 1),
                _PinDef("UART_RX", "input", "left", 2),
                _PinDef("UART_TX", "output", "left", 3),
            ),
        ),
        _PartSpec(
            "U_USBTTL",
            "bipedal_duck:U_USBTTL",
            "USB_TTL_STS3215",
            "Module:USB_TTL_HalfDuplex",
            "SBC USB-TTL Half-Duplex STS3215 Adapter (Never Pico 2)",
            292.10,
            86.36,
            (
                _PinDef("5V", "power_in", "left", 0),
                _PinDef("DATA", "bidirectional", "left", 1),
                _PinDef("GND", "power_in", "left", 2),
            ),
        ),
        _PartSpec(
            "U_PICO2",
            "bipedal_duck:U_PICO2",
            "RPi_Pico_2_RP2350",
            "Module:RPi_Pico_2",
            "Raspberry Pi Pico 2 (RP2350) Sensor & Antenna Coprocessor",
            114.30,
            152.40,
            (
                _PinDef("VSYS", "power_in", "left", 0),
                _PinDef("3V3", "passive", "left", 1),
                _PinDef("GND", "power_in", "left", 2),
                *_pico_gpio_pins(),
            ),
        ),
        _PartSpec(
            "U_BNO085",
            "bipedal_duck:U_BNO085",
            "BNO085_IMU",
            "Module:BNO085_Breakout",
            "BNO085 9-DoF IMU Breakout",
            190.50,
            152.40,
            (
                _PinDef("VCC", "power_in", "left", 0),
                _PinDef("GND", "power_in", "left", 1),
                _PinDef("SDA", "bidirectional", "right", 0),
                _PinDef("SCL", "input", "right", 1),
            ),
        ),
        _PartSpec(
            "J_FOOT_L",
            "bipedal_duck:J_FOOT_L",
            "FOOT_SW_L",
            "Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
            "Left Foot Contact Switch Header",
            254.00,
            142.24,
            (
                _PinDef("1", "passive", "left", 0),
                _PinDef("2", "passive", "right", 0),
            ),
        ),
        _PartSpec(
            "J_FOOT_R",
            "bipedal_duck:J_FOOT_R",
            "FOOT_SW_R",
            "Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
            "Right Foot Contact Switch Header",
            254.00,
            167.64,
            (
                _PinDef("1", "passive", "left", 0),
                _PinDef("2", "passive", "right", 0),
            ),
        ),
        _PartSpec(
            "SW_ESTOP_AUX",
            "bipedal_duck:SW_ESTOP_AUX",
            "ESTOP_AUX_SENSE",
            "Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
            "E-Stop Read-Only Auxiliary Contact to Pico 2",
            254.00,
            193.04,
            (
                _PinDef("1", "passive", "left", 0),
                _PinDef("2", "passive", "right", 0),
            ),
        ),
        _PartSpec(
            "R1_SDA",
            "bipedal_duck:R",
            _fmt_ohms(spec.PICO_PINS["bno085_sda"].pull_ohms),
            "Resistor_SMD:R_0603_1608Metric",
            "I2C SDA External Pull-Up to 3V3_PICO",
            317.50,
            132.08,
            (_PinDef("1", "passive", "left", 0), _PinDef("2", "passive", "right", 0)),
        ),
        _PartSpec(
            "R2_SCL",
            "bipedal_duck:R",
            _fmt_ohms(spec.PICO_PINS["bno085_scl"].pull_ohms),
            "Resistor_SMD:R_0603_1608Metric",
            "I2C SCL External Pull-Up to 3V3_PICO",
            317.50,
            152.40,
            (_PinDef("1", "passive", "left", 0), _PinDef("2", "passive", "right", 0)),
        ),
        _PartSpec(
            "R3_FOOT_L",
            "bipedal_duck:R",
            _fmt_ohms(spec.PICO_PINS["left_foot_sw"].pull_ohms),
            "Resistor_SMD:R_0603_1608Metric",
            "Left Foot Switch E9 External Pull-Up to 3V3_PICO",
            317.50,
            172.72,
            (_PinDef("1", "passive", "left", 0), _PinDef("2", "passive", "right", 0)),
        ),
        _PartSpec(
            "R4_FOOT_R",
            "bipedal_duck:R",
            _fmt_ohms(spec.PICO_PINS["right_foot_sw"].pull_ohms),
            "Resistor_SMD:R_0603_1608Metric",
            "Right Foot Switch E9 External Pull-Up to 3V3_PICO",
            317.50,
            193.04,
            (_PinDef("1", "passive", "left", 0), _PinDef("2", "passive", "right", 0)),
        ),
        _PartSpec(
            "R5_ESTOP_PU",
            "bipedal_duck:R",
            _fmt_ohms(spec.PICO_PINS["estop_sense"].pull_ohms),
            "Resistor_SMD:R_0603_1608Metric",
            "E-Stop Sense E9 External Pull-Up to 3V3_PICO",
            317.50,
            213.36,
            (_PinDef("1", "passive", "left", 0), _PinDef("2", "passive", "right", 0)),
        ),
        _PartSpec(
            "R6_LED",
            "bipedal_duck:R",
            "330",
            "Resistor_SMD:R_0603_1608Metric",
            "Fault LED Current-Limiting Resistor",
            254.00,
            218.44,
            (_PinDef("1", "passive", "left", 0), _PinDef("2", "passive", "right", 0)),
        ),
        _PartSpec(
            "D_FAULT",
            "bipedal_duck:D_LED",
            "RED_LED",
            "LED_SMD:LED_0603_1608Metric",
            "Fault Status Indicator LED",
            284.48,
            218.44,
            (_PinDef("A", "passive", "left", 0), _PinDef("K", "passive", "right", 0)),
        ),
    ]

    if is_edge:
        parts.extend(
            [
                _PartSpec(
                    "F_SBC",
                    "Device:Fuse",
                    f"{rails['5V_SBC'].fuse_a:g}A_FUSE",
                    "Fuse:Fuse_Blade_Mini_10.9x3.6mm",
                    "Edge Pre-E-Stop SBC Buck & Holdup Protection Fuse",
                    40.64,
                    127.00,
                    (_PinDef("1", "passive", "left", 0), _PinDef("2", "passive", "right", 0)),
                ),
                _PartSpec(
                    "D_SBC_OR",
                    "Device:D_Schottky",
                    "SK84_SCHOTTKY_40V_8A",
                    "Diode_SMD:D_SMC",
                    "Edge SBC Holdup Reverse-Isolation ORing Schottky Diode",
                    76.20,
                    127.00,
                    (_PinDef("A", "passive", "left", 0), _PinDef("K", "passive", "right", 0)),
                ),
                _PartSpec(
                    "C_HOLDUP_1",
                    "bipedal_duck:C_POL",
                    EDGE_HOLDUP_CAP_VALUE,
                    EDGE_HOLDUP_FOOTPRINT,
                    "Edge 2S Buck Input Holdup Capacitor 1",
                    40.64,
                    81.28,
                    (_PinDef("1", "passive", "left", 0), _PinDef("2", "passive", "right", 0)),
                ),
                _PartSpec(
                    "C_HOLDUP_2",
                    "bipedal_duck:C_POL",
                    EDGE_HOLDUP_CAP_VALUE,
                    EDGE_HOLDUP_FOOTPRINT,
                    "Edge 2S Buck Input Holdup Capacitor 2",
                    40.64,
                    104.14,
                    (_PinDef("1", "passive", "left", 0), _PinDef("2", "passive", "right", 0)),
                ),
            ]
        )

    # Power flags matching spec.NETS[sku].
    pwr_flags = [
        ("PWR_2S_BATT", 40.64, 226.06),
        ("PWR_2S_SERVO", 76.20, 226.06),
        ("PWR_5V_ANT", 111.76, 226.06),
        ("PWR_5V_SBC", 147.32, 226.06),
        ("PWR_3V3", 182.88, 226.06),
        ("PWR_GND", 218.44, 226.06),
    ]
    if is_edge:
        pwr_flags.append(("PWR_2S_SBC_HOLDUP", 40.64, 241.30))
    for ref, px, py in pwr_flags:
        parts.append(
            _PartSpec(
                ref,
                "power:PWR_FLAG",
                "PWR_FLAG",
                "",
                "KiCad Power Flag",
                px,
                py,
                (_PinDef("1", "power_out", "right", 0),),
                in_bom=False,
                is_power_flag=True,
            )
        )

    return parts


def _pin_to_net_map(sku: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for net_name, pins in spec.NETS[sku].items():
        for pin in pins:
            if pin in mapping:
                raise ValueError(f"Pin {pin} assigned to multiple nets in spec.NETS[{sku!r}]")
            mapping[pin] = net_name
    return mapping


def _render_lib_symbol(part: _PartSpec) -> str:
    lib_id = part.lib_id
    short_name = lib_id.split(":", 1)[1]
    in_bom = "yes" if part.in_bom else "no"
    on_board = "yes" if part.in_bom else "no"
    power_tag = "\n      (power)" if part.is_power_flag else ""

    lines = [
        f'    (symbol {_q(lib_id)}{power_tag}',
        '      (pin_names (offset 1.016))',
        '      (exclude_from_sim no)',
        f'      (in_bom {in_bom})',
        f'      (on_board {on_board})',
        '      (property "Reference" "U" (at 0 5.08 0) (effects (font (size 1.27 1.27))))',
        f'      (property "Value" {_q(part.value)} (at 0 -5.08 0) '
        '(effects (font (size 1.27 1.27))))',
        f'      (property "Footprint" {_q(part.footprint)} (at 0 0 0) '
        '(effects (font (size 1.27 1.27)) hide))',
        '      (property "Datasheet" "~" (at 0 0 0) (effects (font (size 1.27 1.27)) hide))',
    ]

    if part.is_power_flag:
        lines.extend(
            [
                f'      (symbol {_q(short_name + "_0_1")}',
                '        (polyline (pts (xy 0 0) (xy 2.54 0)) '
                '(stroke (width 0) (type default)) (fill (type none)))',
                '      )',
                f'      (symbol {_q(short_name + "_1_1")}',
                '        (pin power_out line (at 0 0 0) (length 0)',
                '          (name "PWR_FLAG" (effects (font (size 1.27 1.27))))',
                '          (number "1" (effects (font (size 1.27 1.27))))',
                '        )',
                '      )',
                '    )',
            ]
        )
        return "\n".join(lines)

    half_h = _symbol_body_half_height(part.pins)
    lines.extend(
        [
            f'      (symbol {_q(short_name + "_0_1")}',
            f'        (rectangle (start -5.08 {half_h}) (end 5.08 {-half_h})',
            '          (stroke (width 0.254) (type default))',
            '          (fill (type background))',
            '        )',
            '      )',
            f'      (symbol {_q(short_name + "_1_1")}',
        ]
    )
    left_n = sum(1 for p in part.pins if p.side == "left")
    right_n = sum(1 for p in part.pins if p.side == "right")
    for p in part.pins:
        total_side = left_n if p.side == "left" else right_n
        px, py, angle = _pin_local_xy(p, total_side)
        lines.extend(
            [
                f'        (pin {p.etype} line (at {px} {py} {angle}) (length 2.54)',
                f'          (name {_q(p.number)} (effects (font (size 1.27 1.27))))',
                f'          (number {_q(p.number)} (effects (font (size 1.27 1.27))))',
                '        )',
            ]
        )
    lines.extend(["      )", "    )"])
    return "\n".join(lines)


def _render_schematic(sku: str, parts: list[_PartSpec], pin_to_net: dict[str, str]) -> str:
    sheet_uuid = _det_uuid(f"{sku}.sheet")
    seen_libs: dict[str, _PartSpec] = {}
    for p in parts:
        if p.lib_id not in seen_libs:
            seen_libs[p.lib_id] = p

    out: list[str] = [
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
    ]

    for lib_id in sorted(seen_libs):
        out.append(_render_lib_symbol(seen_libs[lib_id]))
    out.append("  )")

    wires_and_labels: list[str] = []

    for part in parts:
        sym_uuid = _det_uuid(f"{sku}.sym.{part.ref}")
        in_bom = "yes" if part.in_bom else "no"
        on_board = "yes" if part.in_bom else "no"
        half_h = 2.54 if part.is_power_flag else _symbol_body_half_height(part.pins)

        out.extend(
            [
                f"  (symbol (lib_id {_q(part.lib_id)}) (at {part.x} {part.y} 0) (unit 1)",
                "    (exclude_from_sim no)",
                f"    (in_bom {in_bom})",
                f"    (on_board {on_board})",
                "    (dnp no)",
                f"    (uuid {_q(sym_uuid)})",
                f'    (property "Reference" {_q(part.ref)} '
                f"(at {part.x} {round(part.y - half_h - 2.54, 2)} 0)",
                "      (effects (font (size 1.27 1.27)))",
                "    )",
                f'    (property "Value" {_q(part.value)} '
                f"(at {part.x} {round(part.y + half_h + 2.54, 2)} 0)",
                "      (effects (font (size 1.27 1.27)))",
                "    )",
                f'    (property "Footprint" {_q(part.footprint)} (at {part.x} {part.y} 0)',
                "      (effects (font (size 1.27 1.27)) hide)",
                "    )",
                f'    (property "Datasheet" "~" (at {part.x} {part.y} 0)',
                "      (effects (font (size 1.27 1.27)) hide)",
                "    )",
            ]
        )

        left_n = sum(1 for p in part.pins if p.side == "left")
        right_n = sum(1 for p in part.pins if p.side == "right")

        for p in part.pins:
            pin_uuid = _det_uuid(f"{sku}.sym.{part.ref}.pin.{p.number}")
            out.append(f"    (pin {_q(p.number)} (uuid {_q(pin_uuid)}))")

            if part.is_power_flag:
                wx, wy = part.x, part.y
                lx, ly = round(part.x + 5.08, 2), part.y
                lbl_angle = 0
            else:
                total_side = left_n if p.side == "left" else right_n
                px, py, _ = _pin_local_xy(p, total_side)
                wx = round(part.x + px, 2)
                wy = round(part.y - py, 2)  # lib_symbol Y-up -> sheet Y-down
                dx = -5.08 if p.side == "left" else 5.08
                lx = round(wx + dx, 2)
                ly = wy
                lbl_angle = 180 if p.side == "left" else 0

            pin_key = f"{part.ref}.{p.number}"
            net_name = pin_to_net[pin_key]
            wire_uuid = _det_uuid(f"{sku}.wire.{pin_key}")
            lbl_uuid = _det_uuid(f"{sku}.label.{pin_key}.{net_name}")
            wires_and_labels.extend(
                [
                    f"  (wire (pts (xy {wx} {wy}) (xy {lx} {ly}))",
                    "    (stroke (width 0) (type default))",
                    f"    (uuid {_q(wire_uuid)})",
                    "  )",
                    f"  (label {_q(net_name)} (at {lx} {ly} {lbl_angle}) "
                    "(fields_autoplaced yes)",
                    "    (effects (font (size 1.27 1.27)) (justify left bottom))",
                    f"    (uuid {_q(lbl_uuid)})",
                    "  )",
                ]
            )

        out.extend(
            [
                "    (instances",
                '      (project "bipedal_duck"',
                f"        (path {_q('/' + sheet_uuid)}",
                f"          (reference {_q(part.ref)})",
                "          (unit 1)",
                "        )",
                "      )",
                "    )",
                "  )",
            ]
        )

    out.extend(wires_and_labels)
    out.extend(
        [
            "  (sheet_instances",
            '    (path "/"',
            '      (page "1")',
            "    )",
            "  )",
            ")",
            "",
        ]
    )
    return "\n".join(out)


def _render_netlist(sku: str, parts: list[_PartSpec]) -> str:
    part_by_ref = {p.ref: p for p in parts}
    pin_etype: dict[str, str] = {}
    for p in parts:
        for pin in p.pins:
            pin_etype[f"{p.ref}.{pin.number}"] = pin.etype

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
        comp_uuid = _det_uuid(f"{sku}.sym.{p.ref}")
        lines.extend(
            [
                f"    (comp (ref {_q(p.ref)})",
                f"      (value {_q(p.value)})",
                f"      (footprint {_q(p.footprint)})",
                '      (datasheet "~")',
                f"      (description {_q(p.description)})",
                f"      (libsource (lib {_q(lib_name)}) (part {_q(part_name)}) "
                f"(description {_q(p.description)}))",
                '      (sheetpath (names "/") (tstamps "/"))',
                f"      (tstamps {_q(comp_uuid)})",
                "    )",
            ]
        )
    lines.append("  )")
    lines.append("  (nets")
    for idx, net_name in enumerate(sorted(spec.NETS[sku]), start=1):
        lines.extend(
            [
                f'    (net (code "{idx}") (name {_q(net_name)})',
                '      (class "Default")',
            ]
        )
        for pin_ref in sorted(spec.NETS[sku][net_name]):
            ref, pin_num = pin_ref.split(".", 1)
            etype = pin_etype.get(pin_ref, "passive")
            _ = part_by_ref.get(ref)
            lines.append(
                f"      (node (ref {_q(ref)}) (pin {_q(pin_num)}) "
                f"(pinfunction {_q(pin_num)}) (pintype {_q(etype)}))"
            )
        lines.append("    )")
    lines.extend(["  )", ")", ""])
    return "\n".join(lines)


def _write_bom(bom_path: Path, sku: str, parts: list[_PartSpec]) -> None:
    with bom_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Reference", "Value", "Quantity", "Description", "Footprint", "SKU"])
        for part in sorted(parts, key=lambda item: item.ref):
            if not part.in_bom:
                continue
            writer.writerow(
                [part.ref, part.value, 1, part.description, part.footprint, sku]
            )


def generate(out_dir: str | Path, sku: str) -> dict[str, Path]:
    """Deterministically generate .kicad_sch, _bom.csv, and .net for a SKU."""
    if sku not in spec.SKUS:
        raise ValueError(f"Unknown SKU {sku!r}; expected one of {spec.SKUS}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    parts = _build_parts(sku)
    pin_to_net = _pin_to_net_map(sku)

    # Verify parts cover every pin in spec.NETS[sku] cleanly.
    declared_pins = {f"{p.ref}.{pin.number}" for p in parts for pin in p.pins}
    spec_pins = set(pin_to_net.keys())
    if declared_pins != spec_pins:
        missing = sorted(spec_pins - declared_pins)
        extra = sorted(declared_pins - spec_pins)
        raise ValueError(f"Schematic symbol pins mismatch NETS[{sku!r}]: -{missing} +{extra}")

    sch_file = out_path / f"{sku}.kicad_sch"
    bom_file = out_path / f"{sku}_bom.csv"
    net_file = out_path / f"{sku}.net"

    sch_file.write_text(_render_schematic(sku, parts, pin_to_net), encoding="utf-8")
    _write_bom(bom_file, sku, parts)
    net_file.write_text(_render_netlist(sku, parts), encoding="utf-8")

    return {"sch": sch_file, "bom": bom_file, "net": net_file}


# ---------------------------------------------------------------------------
# Pure-Python S-expression parser & schematic/netlist ERC
# ---------------------------------------------------------------------------


def _tokenize_sexpr(text: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append(ch)
            i += 1
        elif ch == '"':
            buf: list[str] = ['"']
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    buf.append(c)
                    buf.append(text[i + 1])
                    i += 2
                elif c == '"':
                    buf.append('"')
                    i += 1
                    break
                else:
                    buf.append(c)
                    i += 1
            tokens.append("".join(buf))
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "()":
                j += 1
            tokens.append(text[i:j])
            i = j
    return tokens


def _unquote(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == '"' and tok[-1] == '"':
        inner = tok[1:-1]
        return inner.replace('\\"', '"').replace("\\\\", "\\")
    return tok


def _parse_sexpr(text: str) -> list[Any]:
    tokens = _tokenize_sexpr(text)
    stack: list[list[Any]] = [[]]
    for tok in tokens:
        if tok == "(":
            node: list[Any] = []
            stack[-1].append(node)
            stack.append(node)
        elif tok == ")":
            if len(stack) == 1:
                raise ValueError("Unbalanced ')' in S-expression")
            stack.pop()
        else:
            stack[-1].append(_unquote(tok))
    if len(stack) != 1:
        raise ValueError("Unclosed '(' in S-expression")
    if len(stack[0]) != 1 or not isinstance(stack[0][0], list):
        raise ValueError("Expected single root S-expression")
    return stack[0][0]


def _find_children(node: list[Any], tag: str) -> list[list[Any]]:
    return [c for c in node if isinstance(c, list) and c and c[0] == tag]


def _find_child(node: list[Any], tag: str) -> list[Any] | None:
    for c in node:
        if isinstance(c, list) and c and c[0] == tag:
            return c
    return None


def _coord_key(x: float, y: float) -> tuple[int, int]:
    return (round(x * 100), round(y * 100))


def _infer_sku(path: Path, title_text: str, refs: set[str]) -> str | None:
    lower_title = title_text.lower()
    lower_name = path.stem.lower()
    if "edge" in lower_title or "edge" in lower_name:
        return "edge"
    if "base" in lower_title or "base" in lower_name:
        return "base"
    if any(r in refs for r in ("C_HOLDUP_1", "C_HOLDUP_2", "F_SBC", "D_SBC_OR")):
        return "edge"
    return "base"


def _validate_parsed_nets(
    parsed_nets: dict[str, tuple[list[str], list[str]]],
    sku: str | None,
    where: str,
) -> list[Violation]:
    violations: list[Violation] = []
    for net_name, (pins, etypes) in sorted(parsed_nets.items()):
        if len(pins) < 2:
            violations.append(
                Violation("erc_single_pin_net", net_name, f"Net {net_name!r} has < 2 pins: {pins}")
            )
        if etypes.count("power_out") > 1:
            violations.append(
                Violation(
                    "erc_power_conflict",
                    net_name,
                    f"Net {net_name!r} has multiple power_out drivers",
                )
            )
        if etypes.count("output") > 1:
            violations.append(
                Violation(
                    "erc_output_conflict",
                    net_name,
                    f"Net {net_name!r} has multiple push-pull output drivers",
                )
            )

    required_power = list(POWER_RAIL_NETS)
    if sku == "edge":
        required_power.append("2S_SBC_HOLDUP")

    for rail_net in required_power:
        if rail_net not in parsed_nets:
            violations.append(
                Violation("erc_missing_power_net", rail_net, f"Missing power rail {rail_net!r}")
            )
        elif "power_out" not in parsed_nets[rail_net][1]:
            violations.append(
                Violation(
                    "erc_undriven_power_net",
                    rail_net,
                    f"Power net {rail_net!r} has no PWR_FLAG / power_out driver",
                )
            )

    if sku is not None:
        if sku not in spec.NETS:
            raise ValueError(f"Unknown SKU {sku!r}")
        expected = {k: sorted(v) for k, v in spec.NETS[sku].items()}
        actual = {k: sorted(pins) for k, (pins, _) in parsed_nets.items()}
        if actual != expected:
            for net_name in sorted(set(expected) | set(actual)):
                if expected.get(net_name) != actual.get(net_name):
                    violations.append(
                        Violation(
                            "erc_netlist_mismatch",
                            net_name,
                            f"Parsed net mismatch for {net_name!r} in {where}: "
                            f"expected {expected.get(net_name)}, got {actual.get(net_name)}",
                        )
                    )
    return violations


def _erc_netlist_ast(root: list[Any], path: Path, sku: str | None) -> list[Violation]:
    violations: list[Violation] = []
    if not root or root[0] != "export":
        return [Violation("erc_parse", str(path), "Root S-expression is not (export ...)")]

    refs: set[str] = set()
    comps_node = _find_child(root, "components")
    if comps_node is not None:
        for comp in _find_children(comps_node, "comp"):
            ref_node = _find_child(comp, "ref")
            if not ref_node or len(ref_node) < 2:
                violations.append(
                    Violation("parse-error", str(path), "Component missing (ref ...)")
                )
                continue
            refs.add(str(ref_node[1]))

    parsed_nets: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    nets_node = _find_child(root, "nets")
    if nets_node is None:
        return [Violation("erc_parse", str(path), "Missing (nets ...) block in netlist")]

    for net_node in _find_children(nets_node, "net"):
        name_node = _find_child(net_node, "name")
        if not name_node or len(name_node) < 2:
            violations.append(Violation("parse-error", str(path), "Net node missing (name ...)"))
            continue
        net_name = str(name_node[1])
        for n in _find_children(net_node, "node"):
            ref_n = _find_child(n, "ref")
            pin_n = _find_child(n, "pin")
            ptype_n = _find_child(n, "pintype")
            if not (ref_n and pin_n and len(ref_n) >= 2 and len(pin_n) >= 2):
                violations.append(
                    Violation("parse-error", net_name, "Net node missing (ref ...) or (pin ...)")
                )
                continue
            pins, etypes = parsed_nets[net_name]
            pins.append(f"{ref_n[1]}.{pin_n[1]}")
            etypes.append(str(ptype_n[1]) if ptype_n and len(ptype_n) >= 2 else "passive")

    target_sku = sku if sku is not None else _infer_sku(path, "", refs)
    violations.extend(_validate_parsed_nets(parsed_nets, target_sku, path.name))
    return violations


def _collect_lib_pins(
    lib_sym: list[Any], lib_id: str, violations: list[Violation]
) -> dict[str, tuple[float, float, str]]:
    """Return {pin_number: (px, py, etype)} from a lib_symbol and its unit sub-symbols."""
    pins: dict[str, tuple[float, float, str]] = {}

    def _walk(node: list[Any]) -> None:
        for p in _find_children(node, "pin"):
            at_node = _find_child(p, "at")
            num_node = _find_child(p, "number")
            if len(p) < 3 or not at_node or not num_node or len(at_node) < 3 or len(num_node) < 2:
                violations.append(
                    Violation("parse-error", lib_id, "Malformed (pin ...) in lib_symbol")
                )
                continue
            try:
                px = float(at_node[1])
                py = float(at_node[2])
            except ValueError:
                violations.append(
                    Violation("parse-error", lib_id, "Non-numeric (at ...) on lib_symbol pin")
                )
                continue
            pins[str(num_node[1])] = (px, py, str(p[1]))
        for sub in _find_children(node, "symbol"):
            _walk(sub)

    _walk(lib_sym)
    return pins


def _erc_schematic_ast(root: list[Any], path: Path, sku: str | None) -> list[Violation]:
    violations: list[Violation] = []
    if not root or root[0] != "kicad_sch":
        return [Violation("erc_parse", str(path), "Root S-expression is not (kicad_sch ...)")]

    ver_node = _find_child(root, "version")
    if not ver_node or len(ver_node) < 2 or int(ver_node[1]) != KICAD_SCH_VERSION:
        violations.append(
            Violation(
                "erc_version",
                str(path),
                f"Expected KiCad schematic version {KICAD_SCH_VERSION}",
            )
        )

    title_text = ""
    tb = _find_child(root, "title_block")
    if tb is not None:
        t_node = _find_child(tb, "title")
        if t_node and len(t_node) >= 2:
            title_text = str(t_node[1])

    # Parse lib_symbols.
    lib_pins: dict[str, dict[str, tuple[float, float, str]]] = {}
    lib_node = _find_child(root, "lib_symbols")
    if lib_node is None:
        return [Violation("erc_parse", str(path), "Missing (lib_symbols ...) block")]
    for sym in _find_children(lib_node, "symbol"):
        if len(sym) < 2:
            violations.append(
                Violation("parse-error", str(path), "Malformed (symbol ...) in lib_symbols")
            )
            continue
        lib_id = str(sym[1])
        lib_pins[lib_id] = _collect_lib_pins(sym, lib_id, violations)

    # Build wire connectivity Union-Find.
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(pt: tuple[int, int]) -> tuple[int, int]:
        if pt not in parent:
            parent[pt] = pt
        while parent[pt] != pt:
            parent[pt] = parent[parent[pt]]
            pt = parent[pt]
        return pt

    def union(a: tuple[int, int], b: tuple[int, int]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for wire in _find_children(root, "wire"):
        pts_node = _find_child(wire, "pts")
        if pts_node is None:
            violations.append(Violation("parse-error", str(path), "Wire missing (pts ...)"))
            continue
        xys = _find_children(pts_node, "xy")
        if len(xys) < 2 or any(len(xy) < 3 for xy in xys):
            violations.append(Violation("parse-error", str(path), "Wire has malformed (xy ...)"))
            continue
        try:
            coords = [_coord_key(float(xy[1]), float(xy[2])) for xy in xys]
        except ValueError:
            violations.append(Violation("parse-error", str(path), "Wire has non-numeric (xy ...)"))
            continue
        for a, b in zip(coords, coords[1:], strict=False):
            union(a, b)

    # Attach labels to wire graph roots.
    root_labels: dict[tuple[int, int], set[str]] = defaultdict(set)
    for lbl_tag in ("label", "global_label", "hierarchical_label"):
        for lbl in _find_children(root, lbl_tag):
            if len(lbl) < 2:
                violations.append(
                    Violation("parse-error", str(path), f"Malformed ({lbl_tag} ...)")
                )
                continue
            net_name = str(lbl[1])
            at_node = _find_child(lbl, "at")
            if not at_node or len(at_node) < 3:
                violations.append(
                    Violation("parse-error", net_name, f"Label ({lbl_tag} ...) missing (at ...)")
                )
                continue
            try:
                pt = _coord_key(float(at_node[1]), float(at_node[2]))
            except ValueError:
                violations.append(
                    Violation(
                        "parse-error", net_name, f"Label ({lbl_tag} ...) non-numeric (at ...)"
                    )
                )
                continue
            root_labels[find(pt)].add(net_name)

    # Resolve every placed symbol's pins.
    parsed_nets: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    refs: set[str] = set()

    for sym in _find_children(root, "symbol"):
        lib_id_node = _find_child(sym, "lib_id")
        at_node = _find_child(sym, "at")
        if not lib_id_node or not at_node or len(lib_id_node) < 2 or len(at_node) < 3:
            violations.append(
                Violation(
                    "parse-error", str(path), "Placed symbol missing (lib_id ...) or (at ...)"
                )
            )
            continue
        lib_id = str(lib_id_node[1])
        try:
            sx = float(at_node[1])
            sy = float(at_node[2])
            rot = float(at_node[3]) if len(at_node) >= 4 else 0.0
        except ValueError:
            violations.append(
                Violation("parse-error", lib_id, "Placed symbol has non-numeric (at ...)")
            )
            continue

        ref = ""
        for prop in _find_children(sym, "property"):
            if len(prop) >= 3 and prop[1] == "Reference":
                ref = str(prop[2])
                break
        if not ref:
            violations.append(
                Violation("erc_missing_ref", lib_id, "Placed symbol missing Reference")
            )
            continue
        refs.add(ref)

        if lib_id not in lib_pins:
            violations.append(
                Violation("erc_missing_lib_symbol", ref, f"Missing lib_symbol {lib_id!r}")
            )
            continue

        # Check all pins defined on the library symbol are placed and connected.
        placed_pin_nums = {
            str(p[1]) for p in _find_children(sym, "pin") if len(p) >= 2
        }
        for pin_num, (px, py, etype) in lib_pins[lib_id].items():
            pin_id = f"{ref}.{pin_num}"
            if pin_num not in placed_pin_nums:
                violations.append(
                    Violation("erc_missing_pin_instance", pin_id, "Pin missing on symbol instance")
                )
                continue

            if rot != 0.0:
                rad = math.radians(rot)
                rx = px * math.cos(rad) + py * math.sin(rad)
                ry = -px * math.sin(rad) + py * math.cos(rad)
                wx, wy = sx + rx, sy - ry
            else:
                wx, wy = sx + px, sy - py

            graph_root = find(_coord_key(wx, wy))
            labels: set[str] = set()
            for pt_key, pt_labels in root_labels.items():
                if find(pt_key) == graph_root:
                    labels.update(pt_labels)

            if not labels:
                violations.append(
                    Violation("erc_unconnected_pin", pin_id, "Pin is not connected to a named net")
                )
            elif len(labels) > 1:
                violations.append(
                    Violation(
                        "erc_net_conflict",
                        pin_id,
                        f"Pin connects conflicting nets: {sorted(labels)}",
                    )
                )
            else:
                net_name = next(iter(labels))
                pins, etypes = parsed_nets[net_name]
                pins.append(pin_id)
                etypes.append(etype)

    target_sku = sku if sku is not None else _infer_sku(path, title_text, refs)
    violations.extend(_validate_parsed_nets(parsed_nets, target_sku, path.name))
    return violations


def erc(sch_or_net_path: str | Path, sku: str | None = None) -> list[Violation]:
    """Run pure-Python S-expression ERC on a .kicad_sch or .net file."""
    path = Path(sch_or_net_path)
    text = path.read_text(encoding="utf-8")
    root = _parse_sexpr(text)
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
        cmd = [
            cli,
            "sch",
            "erc",
            "--format",
            "json",
            "--severity-error",
            "--output",
            str(out_json),
            str(path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if not out_json.exists():
            if proc.returncode != 0:
                return [
                    Violation(
                        "kicad_cli_erc",
                        str(path),
                        proc.stderr.strip() or f"kicad-cli exited with {proc.returncode}",
                    )
                ]
            return []

        payload = json.loads(out_json.read_text(encoding="utf-8"))

    violations: list[Violation] = []
    for sheet in payload.get("sheets", []):
        sheet_name = sheet.get("path", "/")
        for item in sheet.get("violations", []):
            severity = str(item.get("severity", "")).lower()
            if severity != "error":
                continue
            rule = str(item.get("type", "kicad_cli_error"))
            msg = str(item.get("description", "KiCad ERC error"))
            violations.append(Violation(rule, str(sheet_name), msg))
    return violations
