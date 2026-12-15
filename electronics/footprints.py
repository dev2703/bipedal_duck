# SPDX-License-Identifier: Apache-2.0
"""Pure-data KiCad footprint geometry catalog for the duck carrier PCB (ADR-0001 Slice 8).

All coordinates are local footprint mm with KiCad Y pointing down. Every pad is axis-aligned
in its local frame. Clean-room nominal pad geometry derived from vendor datasheets and IPC-7351B,
except ``Relay_THT:Relay_SPST_Hongfa_HF161F_30A`` and heights marked ``est.`` which must be
verified against vendor drawings before fabrication.
"""

from __future__ import annotations

from typing import NamedTuple

from . import spec

_MIN_ANNULAR_MM = 0.15


class Pad(NamedTuple):
    """Single footprint pad in local mm (Y down)."""

    number: str  # "" for NPTH; may repeat (e.g., F_MAIN "1" x2, J_USB "S1" x4)
    kind: str  # "smd" | "thru_hole" | "np_thru_hole"
    shape: str  # "roundrect" | "rect" | "circle" | "oval"
    x: float
    y: float
    w: float
    h: float
    drill: float = 0.0
    drill_h: float = 0.0
    roundrect_rratio: float = 0.25  # used when shape == "roundrect"


class Footprint(NamedTuple):
    """Footprint pad set, single ``F.CrtYd`` bounding rectangle, and component height."""

    name: str  # == PartMeta.footprint
    pads: tuple[Pad, ...]
    courtyard: tuple[float, float, float, float]  # single F.CrtYd rect (x0, y0, x1, y1)
    height_mm: float


def _two_pin_smd(x_offset: float, w: float, h: float, shape: str = "roundrect") -> tuple[Pad, ...]:
    return (
        Pad("1", "smd", shape, -x_offset, 0.0, w, h),
        Pad("2", "smd", shape, x_offset, 0.0, w, h),
    )


def _sot23_pads(pins: int) -> tuple[Pad, ...]:
    left = (
        Pad("1", "smd", "roundrect", -1.1375, -0.95, 1.325, 0.6),
        Pad("2", "smd", "roundrect", -1.1375, 0.0, 1.325, 0.6),
        Pad("3", "smd", "roundrect", -1.1375, 0.95, 1.325, 0.6),
    )
    if pins == 5:
        right = (
            Pad("4", "smd", "roundrect", 1.1375, 0.95, 1.325, 0.6),
            Pad("5", "smd", "roundrect", 1.1375, -0.95, 1.325, 0.6),
        )
    elif pins == 6:
        right = (
            Pad("4", "smd", "roundrect", 1.1375, 0.95, 1.325, 0.6),
            Pad("5", "smd", "roundrect", 1.1375, 0.0, 1.325, 0.6),
            Pad("6", "smd", "roundrect", 1.1375, -0.95, 1.325, 0.6),
        )
    else:
        raise ValueError(f"Unsupported SOT-23 pin count: {pins}")
    return (*left, *right)


def _tht_row(
    count: int,
    pitch: float,
    w: float,
    h: float,
    drill: float,
    *,
    vertical: bool = False,
    pad1_shape: str = "roundrect",
    rest_shape: str = "oval",
) -> tuple[Pad, ...]:
    return tuple(
        Pad(
            str(i + 1),
            "thru_hole",
            pad1_shape if i == 0 else rest_shape,
            0.0 if vertical else round(pitch * i, 4),
            round(pitch * i, 4) if vertical else 0.0,
            w,
            h,
            drill,
        )
        for i in range(count)
    )


def _qfn16_pads() -> tuple[Pad, ...]:
    # 0.5 mm pitch; 1.60 mm EP gives 0.250 mm EP-to-pin clearance (0.247 mm 1-to-16 corner).
    return (
        *(Pad(str(1 + i), "smd", "roundrect", -1.4625, round(-0.75 + 0.5 * i, 4), 0.825, 0.25)
          for i in range(4)),
        *(Pad(str(5 + i), "smd", "roundrect", round(-0.75 + 0.5 * i, 4), 1.4625, 0.25, 0.825)
          for i in range(4)),
        *(Pad(str(9 + i), "smd", "roundrect", 1.4625, round(0.75 - 0.5 * i, 4), 0.825, 0.25)
          for i in range(4)),
        *(Pad(str(13 + i), "smd", "roundrect", round(0.75 - 0.5 * i, 4), -1.4625, 0.25, 0.825)
          for i in range(4)),
        Pad("17", "smd", "rect", 0.0, 0.0, 1.60, 1.60),
    )


def _tps54620_pads() -> tuple[Pad, ...]:
    # Texas_S-PVQFN-N14 (1 + 5 + 2 + 5 + 1 at 0.50 mm pitch) with 2.05 x 2.05 mm EP.
    return (
        Pad("1", "smd", "roundrect", -0.75, -1.725, 0.28, 0.85),
        *(Pad(str(2 + i), "smd", "roundrect", -1.725, round(-1.0 + 0.5 * i, 4), 0.85, 0.28)
          for i in range(5)),
        Pad("7", "smd", "roundrect", -0.75, 1.725, 0.28, 0.85),
        Pad("8", "smd", "roundrect", 0.75, 1.725, 0.28, 0.85),
        *(Pad(str(9 + i), "smd", "roundrect", 1.725, round(1.0 - 0.5 * i, 4), 0.85, 0.28)
          for i in range(5)),
        Pad("14", "smd", "roundrect", 0.75, -1.725, 0.28, 0.85),
        Pad("15", "smd", "rect", 0.0, 0.0, 2.05, 2.05),
    )


def _usbc_pads() -> tuple[Pad, ...]:
    # 0.28/0.56 mm SMD widths keep A7-B6 and VBUS-GND clearances >= 0.22 mm.
    wide = (
        ("A1", -3.25), ("B12", -3.25),
        ("A4", -2.45), ("B9", -2.45),
        ("A9", 2.45), ("B4", 2.45),
        ("A12", 3.25), ("B1", 3.25),
    )
    narrow = (
        ("B8", -1.75), ("A5", -1.25), ("B7", -0.75), ("A6", -0.25),
        ("A7", 0.25), ("B6", 0.75), ("A8", 1.25), ("B5", 1.75),
    )
    return (
        *(Pad(num, "smd", "roundrect", x, -4.045, 0.56, 1.45) for num, x in wide),
        *(Pad(num, "smd", "roundrect", x, -4.045, 0.28, 1.45) for num, x in narrow),
        Pad("S1", "thru_hole", "oval", -4.32, -3.13, 1.0, 2.1, 0.6, 1.7),
        Pad("S1", "thru_hole", "oval", 4.32, -3.13, 1.0, 2.1, 0.6, 1.7),
        Pad("S1", "thru_hole", "oval", -4.32, 1.05, 1.0, 1.6, 0.6, 1.2),
        Pad("S1", "thru_hole", "oval", 4.32, 1.05, 1.0, 1.6, 0.6, 1.2),
        Pad("", "np_thru_hole", "circle", -2.89, -2.6, 0.65, 0.65, 0.65),
        Pad("", "np_thru_hole", "circle", 2.89, -2.6, 0.65, 0.65, 0.65),
    )


def _pico_pads() -> tuple[Pad, ...]:
    left = tuple(
        Pad(str(n), "thru_hole", "roundrect" if n == 1 else "circle",
            0.0, round(2.54 * (n - 1), 4), 1.6, 1.6, 1.0)
        for n in range(1, 21)
    )
    right = tuple(
        Pad(str(n), "thru_hole", "circle", 17.78, round(2.54 * (40 - n), 4), 1.6, 1.6, 1.0)
        for n in range(21, 41)
    )
    return (*left, *right)


_ENTRIES: tuple[Footprint, ...] = (
    Footprint(
        "Resistor_SMD:R_0603_1608Metric",
        _two_pin_smd(0.825, 0.8, 0.95),
        (-1.48, -0.73, 1.48, 0.73),
        0.55,
    ),
    Footprint(
        "Capacitor_SMD:C_0603_1608Metric",
        _two_pin_smd(0.775, 0.9, 0.95),
        (-1.48, -0.73, 1.48, 0.73),
        0.9,
    ),
    Footprint(
        "Capacitor_SMD:C_0805_2012Metric",
        _two_pin_smd(0.95, 1.0, 1.45),
        (-1.70, -0.98, 1.70, 0.98),
        1.35,
    ),
    Footprint(
        "Fuse:Fuse_1206_3216Metric",
        _two_pin_smd(1.4625, 1.125, 1.75),
        (-2.28, -1.12, 2.28, 1.12),
        1.0,
    ),
    Footprint(
        "Diode_SMD:D_SOD-123",
        _two_pin_smd(1.65, 0.9, 1.2),
        (-2.35, -1.15, 2.35, 1.15),
        1.35,
    ),
    Footprint(
        "Diode_SMD:D_SMA",
        _two_pin_smd(2.0, 2.5, 1.8),
        (-3.50, -1.65, 3.50, 1.65),
        2.3,
    ),
    Footprint(
        "Package_TO_SOT_SMD:SOT-23-5",
        _sot23_pads(5),
        (-2.05, -1.70, 2.05, 1.70),
        1.45,
    ),
    Footprint(
        "Package_TO_SOT_SMD:SOT-23-6",
        _sot23_pads(6),
        (-2.05, -1.70, 2.05, 1.70),
        1.45,
    ),
    Footprint(
        "Package_TO_SOT_SMD:TSOT-23-6",
        _sot23_pads(6),
        (-2.05, -1.70, 2.05, 1.70),
        1.0,
    ),
    Footprint(
        "Package_TO_SOT_SMD:TDSON-8-1",
        (
            *(Pad(str(i + 1), "smd", "roundrect", -2.9, round(-1.905 + 1.27 * i, 4), 0.85, 0.5)
              for i in range(4)),
            Pad("5", "smd", "rect", 1.05, 0.0, 4.55, 4.41),
        ),
        (-3.58, -2.83, 3.58, 2.83),
        1.1,
    ),
    Footprint(
        "Package_DFN_QFN:QFN-16-1EP_3x3mm_P0.5mm_EP1.7x1.7mm",
        _qfn16_pads(),
        (-2.13, -2.13, 2.13, 2.13),
        0.9,
    ),
    Footprint(
        "Package_DFN_QFN:Texas_S-PVQFN-N14_EP2.05x2.05mm",
        _tps54620_pads(),
        (-2.40, -2.40, 2.40, 2.40),
        1.0,
    ),
    Footprint(
        "Inductor_SMD:L_Changjiang_FXL0630",
        _two_pin_smd(3.025, 2.35, 3.5),
        (-4.45, -3.55, 4.45, 3.55),
        3.0,
    ),
    Footprint(
        "Fuse:Fuse_Littelfuse-NANO2-451_453",
        _two_pin_smd(2.455, 1.96, 3.15, shape="rect"),
        (-3.69, -1.83, 3.69, 1.83),
        2.69,
    ),
    Footprint(
        "Capacitor_SMD:CP_Elec_10x10.5",
        _two_pin_smd(4.2, 4.4, 2.5),
        (-6.65, -5.50, 6.65, 5.50),
        10.5,
    ),
    Footprint(
        "Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12",
        _usbc_pads(),
        (-5.32, -5.27, 5.32, 4.15),
        3.26,  # est.
    ),
    Footprint(
        "Connector_AMASS:AMASS_XT60-M_1x02_P7.20mm_Vertical",
        (
            Pad("1", "thru_hole", "roundrect", 0.0, 0.0, 6.0, 6.0, 4.5),
            Pad("2", "thru_hole", "circle", 7.2, 0.0, 6.0, 6.0, 4.5),
        ),
        (-4.65, -4.30, 11.85, 4.30),  # 8.1 mm XT60 body + 0.25 mm IPC courtyard margin (pads Ø6 mm)
        16.5,  # est.
    ),
    Footprint(
        "Fuse:Fuseholder_Blade_Mini_Keystone_3568",
        (
            Pad("1", "thru_hole", "circle", 0.0, 0.0, 2.78, 2.78, 1.78),
            Pad("1", "thru_hole", "circle", 0.0, 3.4, 2.78, 2.78, 1.78),
            Pad("2", "thru_hole", "circle", 9.92, 0.0, 2.78, 2.78, 1.78),
            Pad("2", "thru_hole", "circle", 9.92, 3.4, 2.78, 2.78, 1.78),
        ),
        (-3.29, -1.92, 13.21, 5.32),
        13.9,  # est.
    ),
    Footprint(
        "Connector_Molex:Molex_Micro-Fit_3.0_43650-0400_1x04_P3.00mm_Horizontal",
        (
            *_tht_row(4, 3.0, 1.5, 2.02, 1.02),
            Pad("", "np_thru_hole", "circle", 2.15, -4.32, 3.0, 3.0, 3.0),
            Pad("", "np_thru_hole", "circle", 6.85, -4.32, 3.0, 3.0, 3.0),
        ),
        (-3.83, -9.42, 12.83, 1.49),
        7.0,  # est.
    ),
    Footprint(
        "Connector_JST:JST_XH_S3B-XH-A_1x03_P2.50mm_Horizontal",
        _tht_row(3, 2.5, 1.7, 1.95, 0.95),
        (-2.95, -2.81, 7.95, 9.70),
        7.0,  # est.
    ),
    Footprint(
        "Connector_JST:JST_XH_B4B-XH-A_1x04_P2.50mm_Vertical",
        _tht_row(4, 2.5, 1.7, 1.95, 0.95),
        (-2.95, -2.85, 10.45, 3.90),
        7.0,  # est.
    ),
    Footprint(
        "Connector_JST:JST_PH_B3B-PH-K_1x03_P2.00mm_Vertical",
        _tht_row(3, 2.0, 1.2, 1.75, 0.75),
        (-2.45, -2.20, 6.45, 3.30),
        6.0,  # est.
    ),
    Footprint(
        "Connector_JST:JST_PH_B2B-PH-K_1x02_P2.00mm_Vertical",
        _tht_row(2, 2.0, 1.2, 1.75, 0.75),
        (-2.45, -2.20, 4.45, 3.30),
        6.0,  # est.
    ),
    Footprint(
        "Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",
        _tht_row(3, 2.54, 1.7, 1.7, 1.0, vertical=True, pad1_shape="rect"),
        (-1.80, -1.80, 1.80, 6.88),
        8.5,  # est.
    ),
    Footprint(
        "Connector_PinHeader_2.54mm:PinHeader_1x06_P2.54mm_Vertical",
        _tht_row(6, 2.54, 1.7, 1.7, 1.0, vertical=True, pad1_shape="rect"),
        (-1.80, -1.80, 1.80, 14.50),
        8.5,  # est.
    ),
    Footprint(
        "Module:RaspberryPi_Pico_Common_THT",
        _pico_pads(),
        (-1.86, -2.92, 19.64, 49.88),
        8.0,  # zone ceiling height (2.5 mm spacer + Pico PCB est.)
    ),
    Footprint(
        # est.: verify HF161F PCB layout drawing & pin drills before fabrication.
        # x1=29.85 encloses the Ø4.0 contact pads at x=27.6 (29.60) + 0.25 mm courtyard margin.
        "Relay_THT:Relay_SPST_Hongfa_HF161F_30A",
        (
            Pad("A1", "thru_hole", "circle", 0.0, 0.0, 2.2, 2.2, 1.2),
            Pad("A2", "thru_hole", "circle", 0.0, 12.0, 2.2, 2.2, 1.2),
            Pad("11", "thru_hole", "circle", 27.6, 0.0, 4.0, 4.0, 2.0),
            Pad("14", "thru_hole", "circle", 27.6, 12.0, 4.0, 4.0, 2.0),
        ),
        (-1.65, -2.20, 29.85, 14.20),
        23.3,  # est.
    ),
)

FOOTPRINTS: dict[str, Footprint] = {fp.name: fp for fp in _ENTRIES}


def _validate_catalog() -> None:
    if len(FOOTPRINTS) != len(_ENTRIES):
        raise ValueError("Duplicate footprint name in FOOTPRINTS")
    for fp in FOOTPRINTS.values():
        x0, y0, x1, y1 = fp.courtyard
        if not (x0 < x1 and y0 < y1):
            raise ValueError(f"{fp.name}: invalid courtyard {fp.courtyard}")
        for pad in fp.pads:
            if pad.kind not in {"smd", "thru_hole", "np_thru_hole"}:
                raise ValueError(f"{fp.name}: invalid pad kind {pad.kind!r}")
            if pad.shape not in {"roundrect", "rect", "circle", "oval"}:
                raise ValueError(f"{fp.name}: invalid pad shape {pad.shape!r}")
            if (
                pad.x - pad.w / 2.0 < x0 - 1e-6
                or pad.x + pad.w / 2.0 > x1 + 1e-6
                or pad.y - pad.h / 2.0 < y0 - 1e-6
                or pad.y + pad.h / 2.0 > y1 + 1e-6
            ):
                raise ValueError(f"{fp.name}: pad {pad.number!r} extends outside courtyard")
            if pad.kind == "thru_hole":
                ann_w = (pad.w - pad.drill) / 2.0
                ann_h = (pad.h - (pad.drill_h if pad.drill_h > 0.0 else pad.drill)) / 2.0
                if min(ann_w, ann_h) < _MIN_ANNULAR_MM - 1e-6:
                    raise ValueError(
                        f"{fp.name}: pad {pad.number!r} annular ring "
                        f"{min(ann_w, ann_h):.3f} mm < {_MIN_ANNULAR_MM} mm"
                    )
    missing = {p.footprint for p in spec.BOARD_PARTS.values()} - set(FOOTPRINTS)
    if missing:
        raise ValueError(f"Missing footprints for BOARD_PARTS: {sorted(missing)}")
    for ref, part in spec.BOARD_PARTS.items():
        fp_pads = {p.number for p in FOOTPRINTS[part.footprint].pads if p.number}
        spec_pads = {pad for pin in part.pins for pad in pin.pads}
        extra = spec_pads - fp_pads
        if extra:
            raise ValueError(f"{ref} ({part.footprint}): missing spec pads {sorted(extra)}")


_validate_catalog()
