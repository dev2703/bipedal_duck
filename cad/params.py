# SPDX-License-Identifier: Apache-2.0
"""Shared physical constants, mounting patterns, and ComponentSpec table for Slice 3 CAD.

Frame contract: world frame at the zero pose (qpos0), relative to the parent body origin
(``trunk_assembly`` for torso bays, ``head_assembly`` for the sensory head), authored in mm
and scaled by ``MM_TO_M = 0.001`` for STL/MJCF export.
"""

from dataclasses import dataclass, replace
from math import hypot
from typing import Literal, NamedTuple

PLA_DENSITY_G_CM3 = 1.24
PLA_DENSITY_KG_M3 = PLA_DENSITY_G_CM3 * 1000.0
MIN_WALL_MM = 1.6
MM_TO_M = 0.001

# Torso bay inside clear ODM trunk cavity: x in [-104, -40], y in [-45.7, 45.7], z in [-10.5, 40].
BAY_CENTER_X_MM = -72.0
BAY_PLATE_X_MM = 64.0
BAY_PLATE_Y_MM = 91.4
BAY_PLATE_Z_MM = 2.4
BAY_BASE_Z_MM = -10.5
STANDOFF_HEIGHT_MM = 4.1  # top of standoffs at z = -4.0 mm
STANDOFF_OD_MM = 6.8
M25_HOLE_DIA_MM = 2.7

# M2.5 mounting patterns (85/65 mm long PCB axis along Y, 56/30 mm short PCB axis along X).
ZERO2W_HOLE_SPAN_XY_MM = (23.0, 58.0)
PI5_HOLE_SPAN_XY_MM = (49.0, 58.0)
PI5_HOLE_OFFSET_Y_MM = -10.0


def hole_grid(
    cx: float, cy: float, span_xy: tuple[float, float]
) -> tuple[tuple[float, float], ...]:
    """Return the 4-corner ``(cx +- dx, cy +- dy)`` mounting hole pattern in mm."""
    dx, dy = span_xy[0] / 2.0, span_xy[1] / 2.0
    return tuple((cx + sx * dx, cy + sy * dy) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0))


PI5_HOLES_TRUNK_MM: tuple[tuple[float, float], ...] = hole_grid(
    BAY_CENTER_X_MM, PI5_HOLE_OFFSET_Y_MM, PI5_HOLE_SPAN_XY_MM
)
ZERO2W_HOLES_TRUNK_MM: tuple[tuple[float, float], ...] = hole_grid(
    BAY_CENTER_X_MM, 0.0, ZERO2W_HOLE_SPAN_XY_MM
)

# Carrier PCB (duck_carrier): mounts on M2.5 standoffs above compute stack (z_bottom = 30.0 mm).
CARRIER_PCB_X_MM = 60.0
CARRIER_PCB_Y_MM = 88.0
CARRIER_PCB_Z_MM = 1.6
CARRIER_PCB_CORNER_R_MM = 2.0
CARRIER_PCB_Z_BOTTOM_MM = 30.0
CARRIER_PCB_ORIGIN_TRUNK_MM = (-102.0, 44.0)


def trunk_to_pcb_mm(x: float, y: float) -> tuple[float, float]:
    """Convert trunk zero-pose ``(x, y)`` mm to ``duck_carrier`` PCB mm (``+X=+x, +Y=-y``)."""
    ox, oy = CARRIER_PCB_ORIGIN_TRUNK_MM
    return (x - ox, oy - y)


def pcb_to_trunk_mm(px: float, py: float) -> tuple[float, float]:
    """Convert ``duck_carrier`` PCB ``(px, py)`` mm to trunk zero-pose ``(x, y)`` mm."""
    ox, oy = CARRIER_PCB_ORIGIN_TRUNK_MM
    return (ox + px, oy - py)


CARRIER_PCB_HOLES_MM: tuple[tuple[float, float], ...] = tuple(
    trunk_to_pcb_mm(hx, hy) for hx, hy in PI5_HOLES_TRUNK_MM
)

_PCB_CORNER0_MM = pcb_to_trunk_mm(0.0, 0.0)
_PCB_CORNER1_MM = pcb_to_trunk_mm(CARRIER_PCB_X_MM, CARRIER_PCB_Y_MM)
_CARRIER_PCB_X_TRUNK_MM = (
    min(_PCB_CORNER0_MM[0], _PCB_CORNER1_MM[0]),
    max(_PCB_CORNER0_MM[0], _PCB_CORNER1_MM[0]),
)
_CARRIER_PCB_Y_TRUNK_MM = (
    min(_PCB_CORNER0_MM[1], _PCB_CORNER1_MM[1]),
    max(_PCB_CORNER0_MM[1], _PCB_CORNER1_MM[1]),
)


class CarrierZone(NamedTuple):
    """Canonical carrier PCB component/keep-out zone in trunk zero-pose mm."""

    x_mm: tuple[float, float]
    y_mm: tuple[float, float]
    z_mm: tuple[float, float]
    mass_g: float
    refs: tuple[str, ...]


# ODM-verified, zero-overlap carrier zones; masses/envelopes include fit margin (est.).
CARRIER_ZONES: dict[str, CarrierZone] = {
    "k_estop_relay": CarrierZone(
        (-101.0, -70.0), (27.0, 43.0), (31.6, 55.5), 22.0, ("K_ESTOP",)
    ),  # HF161F/05-HT 30 A 30.4x15.9x23.3 mm (est.)
    "bno085": CarrierZone(
        (-68.5, -43.0), (23.3, 43.8), (31.6, 39.6), 3.0, ("U_BNO085",)
    ),  # Adafruit 4754 25.5x20.5 mm (est.)
    "pico2": CarrierZone(
        (-94.0, -43.0), (-10.5, 10.5), (31.6, 39.6), 4.0, ("U_PICO2",)
    ),  # Raspberry Pi Pico 2 51x21 mm (est.)
    "holdup_caps_7x1000uF": CarrierZone(
        (-92.5, -48.5),
        (-35.2, -14.2),
        (31.6, 42.1),
        10.5,
        tuple(f"C_HOLD_{i}" for i in range(1, 8)),
    ),  # 7x 10x10.2 mm caps (est.)
    "j_batt_xt60": CarrierZone(
        (-91.5, -75.5), (-43.8, -35.6), (31.6, 48.6), 4.0, ("J_BATT",)
    ),  # vertical XT60-M 15.5x8.1x16.5 mm (est.)
    "f_main_clip": CarrierZone(
        (-75.0, -60.5), (-43.5, -36.0), (31.6, 45.5), 3.0, ("F_MAIN",)
    ),  # Keystone 3568 mini blade fuse (est.)
    "carrier_low_parts": CarrierZone(
        (-91.5, -52.5), (11.5, 22.5), (31.6, 39.6), 10.0, ()
    ),  # low SMT/connector corridor clear of holes >= 5 mm (est.)
}


def zone_pcb_rect(name: str) -> tuple[float, float, float, float]:
    """Convert ``CARRIER_ZONES[name]`` to clipped ``(x0, y0, x1, y1)`` in PCB mm."""
    zone = CARRIER_ZONES[name]
    p0 = trunk_to_pcb_mm(zone.x_mm[0], zone.y_mm[0])
    p1 = trunk_to_pcb_mm(zone.x_mm[1], zone.y_mm[1])
    return (
        max(0.0, min(p0[0], p1[0])),
        max(0.0, min(p0[1], p1[1])),
        min(CARRIER_PCB_X_MM, max(p0[0], p1[0])),
        min(CARRIER_PCB_Y_MM, max(p0[1], p1[1])),
    )


def _validate_carrier_layout() -> None:
    bx0, bx1 = _CARRIER_PCB_X_TRUNK_MM
    by0, by1 = _CARRIER_PCB_Y_TRUNK_MM
    min_hole_clear = STANDOFF_OD_MM / 2.0
    items = list(CARRIER_ZONES.items())
    for name, zone in items:
        x0, x1 = zone.x_mm
        y0, y1 = zone.y_mm
        if not (bx0 <= x0 < x1 <= bx1 and by0 <= y0 < y1 <= by1):
            raise ValueError(f"Carrier zone {name!r} outside PCB bounds: {zone.x_mm}, {zone.y_mm}")
        for hx, hy in PI5_HOLES_TRUNK_MM:
            dist = hypot(max(x0 - hx, 0.0, hx - x1), max(y0 - hy, 0.0, hy - y1))
            if dist < min_hole_clear:
                raise ValueError(
                    f"Carrier zone {name!r} clears hole ({hx}, {hy}) by {dist:.2f} mm "
                    f"(< {min_hole_clear:.2f} mm)"
                )
    for i, (name_a, a) in enumerate(items):
        for name_b, b in items[i + 1 :]:
            gap_x = max(a.x_mm[0] - b.x_mm[1], b.x_mm[0] - a.x_mm[1])
            gap_y = max(a.y_mm[0] - b.y_mm[1], b.y_mm[0] - a.y_mm[1])
            if max(gap_x, gap_y) <= 0.0:
                raise ValueError(f"Carrier zones {name_a!r} and {name_b!r} overlap/touch in XY")


_validate_carrier_layout()

# Sensory head forward of ODM head/head_roll_mount (max x = +59.05 mm) with >= 1.15 mm clearance.
HEAD_COWL_X0_MM = 60.2
HEAD_COWL_X1_MM = 101.5492
HEAD_COWL_WIDTH_Y_MM = 100.0
HEAD_COWL_HEIGHT_Z_MM = 64.84
HEAD_CENTER_X_MM = (HEAD_COWL_X0_MM + HEAD_COWL_X1_MM) / 2.0
HEAD_CENTER_Z_MM = 20.38
HEAD_SHELL_WALL_MM = 1.8
HEAD_CAM_ORIGIN_MM = (70.0, 0.0, 20.0)
HEAD_SPEAKER_CENTER_MM = (72.0, 0.0, 2.0)
HEAD_MICS_X_MM = 74.0
HEAD_MICS_Y_MM = 22.0
HEAD_MICS_Z_MM = 41.2
HEAD_ANTENNA_X_MM = 68.0
HEAD_ANTENNA_Z_MM = 31.5

ComponentGroup = Literal["structure", "compute", "electronics", "fastener", "sensor", "actuator"]


@dataclass(frozen=True)
class KeepoutBox:
    """Axis-aligned box (world metres) the printed PLA mesh must keep >= 0.5 mm clear of."""

    name: str
    center_m: tuple[float, float, float]
    size_m: tuple[float, float, float]

    def to_dict(self) -> dict:
        return {"name": self.name, "center_m": list(self.center_m), "size_m": list(self.size_m)}


@dataclass(frozen=True)
class ComponentSpec:
    """Single canonical component entry (BOM + optional keep-out) in world zero-pose metres."""

    name: str
    mass_g: float
    size_m: tuple[float, float, float]
    center_m: tuple[float, float, float]
    group: ComponentGroup
    est: bool = True
    printed: bool = False
    keepout: bool = True

    def to_dict(self) -> dict:
        """Serialize BOM fields for schema-1 ``mass_props.json``."""
        return {
            "name": self.name,
            "mass_g": round(self.mass_g, 4),
            "size_m": list(self.size_m),
            "center_m": list(self.center_m),
            "est": self.est,
            "printed": self.printed,
            "group": self.group,
        }

    def to_keepout(self) -> KeepoutBox:
        """Derive a keep-out box directly from this component's geometry."""
        return KeepoutBox(name=self.name, center_m=self.center_m, size_m=self.size_m)


def _m(x: float, y: float, z: float) -> tuple[float, float, float]:
    return (round(x * MM_TO_M, 6), round(y * MM_TO_M, 6), round(z * MM_TO_M, 6))


def _s(
    name: str,
    mass_g: float,
    size_m: tuple[float, float, float],
    center_mm: tuple[float, float, float],
    group: ComponentGroup = "electronics",
    *,
    printed: bool = False,
    keepout: bool = True,
) -> ComponentSpec:
    return ComponentSpec(name, mass_g, size_m, _m(*center_mm), group, True, printed, keepout)


def _box_spec(
    name: str,
    mass_g: float,
    x_mm: tuple[float, float],
    y_mm: tuple[float, float],
    z_mm: tuple[float, float],
    group: ComponentGroup = "electronics",
    *,
    keepout: bool = True,
) -> ComponentSpec:
    """Build a ComponentSpec from inclusive trunk zero-pose ``[min, max]`` mm spans."""
    return _s(
        name,
        mass_g,
        _m(x_mm[1] - x_mm[0], y_mm[1] - y_mm[0], z_mm[1] - z_mm[0]),
        ((x_mm[0] + x_mm[1]) / 2.0, (y_mm[0] + y_mm[1]) / 2.0, (z_mm[0] + z_mm[1]) / 2.0),
        group,
        keepout=keepout,
    )


_BX = BAY_CENTER_X_MM
_CRADLE_H_MM = BAY_PLATE_Z_MM + STANDOFF_HEIGHT_MM
_CRADLE_Z_MM = BAY_BASE_Z_MM + _CRADLE_H_MM / 2.0
_CRADLE_TOP_Z_MM = BAY_BASE_Z_MM + _CRADLE_H_MM  # -4.0 mm
_STANDOFF_R_MM = STANDOFF_OD_MM / 2.0
_LID_X_MM = (
    min(h[0] for h in PI5_HOLES_TRUNK_MM) - _STANDOFF_R_MM,
    max(h[0] for h in PI5_HOLES_TRUNK_MM) + _STANDOFF_R_MM,
)
_LID_Y_MM = (
    min(h[1] for h in PI5_HOLES_TRUNK_MM) - _STANDOFF_R_MM,
    max(h[1] for h in PI5_HOLES_TRUNK_MM) + _STANDOFF_R_MM,
)

_TORSO_CRADLE = _s(
    "cradle",
    0.0,
    _m(BAY_PLATE_X_MM, BAY_PLATE_Y_MM, _CRADLE_H_MM),
    (_BX, 0, _CRADLE_Z_MM),
    "structure",
    printed=True,
    keepout=False,
)


def _zone_spec(name: str, group: ComponentGroup = "electronics") -> ComponentSpec:
    """Build a ComponentSpec directly from ``CARRIER_ZONES[name]``."""
    zone = CARRIER_ZONES[name]
    return _box_spec(name, zone.mass_g, zone.x_mm, zone.y_mm, zone.z_mm, group)


def _lid_standoffs(z_bottom_mm: float) -> ComponentSpec:
    """Build SKU-specific M2.5 lid standoff spec spanning up to ``CARRIER_PCB_Z_BOTTOM_MM``."""
    return _box_spec(
        "lid_standoffs",
        6.0,
        _LID_X_MM,
        _LID_Y_MM,
        (z_bottom_mm, CARRIER_PCB_Z_BOTTOM_MM),
        "fastener",
        keepout=False,
    )


_CARRIER_COMMON: tuple[ComponentSpec, ...] = (
    _box_spec(
        "duck_carrier_pcb",
        27.0,  # 4-layer FR4 + connectors (est.)
        _CARRIER_PCB_X_TRUNK_MM,
        _CARRIER_PCB_Y_TRUNK_MM,
        (CARRIER_PCB_Z_BOTTOM_MM, CARRIER_PCB_Z_BOTTOM_MM + CARRIER_PCB_Z_MM),
    ),
    *(
        _zone_spec(name)
        for name in (
            "carrier_low_parts",
            "k_estop_relay",
            "bno085",
            "pico2",
            "j_batt_xt60",
            "f_main_clip",
        )
    ),
)

TORSO_SPECS: dict[Literal["base", "edge"], tuple[ComponentSpec, ...]] = {
    "base": (
        _TORSO_CRADLE,
        _s("pi_zero_2w", 10.0, (0.030, 0.065, 0.008), (_BX, 0.0, 0.8)),
        *_CARRIER_COMMON,
        _lid_standoffs(_CRADLE_TOP_Z_MM),
        _s("fasteners", 3.0, (0.023, 0.058, 0.006), (_BX, 0.0, -6.0), "fastener", keepout=False),
    ),
    "edge": (
        _TORSO_CRADLE,
        _s("pi5_4gb", 46.0, (0.056, 0.085, 0.012), (_BX, 0.0, 2.8)),
        _s("active_cooler", 14.0, (0.042, 0.064, 0.015), (_BX, 0.0, 16.3)),
        *_CARRIER_COMMON,
        _zone_spec("holdup_caps_7x1000uF"),
        _lid_standoffs(_CRADLE_TOP_Z_MM + 1.6),  # sits on 1.6 mm Pi 5 PCB above -4.0 mm cradle
        _s(
            "fasteners",
            3.0,
            (0.049, 0.058, 0.006),
            (_BX, PI5_HOLE_OFFSET_Y_MM, -6.0),
            "fastener",
            keepout=False,
        ),
    ),
}

HEAD_SPECS: tuple[ComponentSpec, ...] = (
    _s(
        "shell",
        0.0,
        _m(HEAD_COWL_X1_MM - HEAD_COWL_X0_MM, HEAD_COWL_WIDTH_Y_MM, HEAD_COWL_HEIGHT_Z_MM),
        (HEAD_CENTER_X_MM, 0.0, HEAD_CENTER_Z_MM),
        "structure",
        printed=True,
        keepout=False,
    ),
    _s("mg90s_left", 13.4, (0.023, 0.0285, 0.0125), (72.5, 31.0, HEAD_ANTENNA_Z_MM), "actuator"),
    _s("mg90s_right", 13.4, (0.023, 0.0285, 0.0125), (72.5, -31.0, HEAD_ANTENNA_Z_MM), "actuator"),
    _s("camera_module", 8.0, (0.010, 0.025, 0.020), (66.0, 0.0, 20.0), "sensor"),
    _s("mems_mic_x2", 2.0, (0.010, 0.050, 0.004), (HEAD_MICS_X_MM, 0.0, HEAD_MICS_Z_MM), "sensor"),
    _s("speaker_3w", 3.0, (0.020, 0.020, 0.008), HEAD_SPEAKER_CENTER_MM, "sensor"),
    _s("fasteners", 5.0, (0.016, 0.040, 0.016), (73.0, 0.0, 20.0), "fastener", keepout=False),
)


def _torso_specs(sku: Literal["base", "edge"]) -> tuple[ComponentSpec, ...]:
    if sku not in TORSO_SPECS:
        raise ValueError(f"Unsupported torso sku: {sku}")
    return TORSO_SPECS[sku]


def torso_bom(sku: Literal["base", "edge"], printed_g: float) -> list[ComponentSpec]:
    """Return BOM items for ``torso_base`` or ``torso_edge`` derived from ``TORSO_SPECS``."""
    return [replace(s, mass_g=printed_g) if s.printed else s for s in _torso_specs(sku)]


def torso_keepouts(sku: Literal["base", "edge"]) -> list[KeepoutBox]:
    """Return keep-out boxes derived from ``TORSO_SPECS``."""
    return [s.to_keepout() for s in _torso_specs(sku) if s.keepout]


def head_bom(printed_g: float) -> list[ComponentSpec]:
    """Return BOM items for the clean-room sensory head derived from ``HEAD_SPECS``."""
    return [replace(s, mass_g=printed_g) if s.printed else s for s in HEAD_SPECS]


def head_keepouts() -> list[KeepoutBox]:
    """Return keep-out boxes derived from ``HEAD_SPECS``."""
    return [s.to_keepout() for s in HEAD_SPECS if s.keepout]
