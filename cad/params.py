# SPDX-License-Identifier: Apache-2.0
"""Shared physical constants, mounting patterns, and ComponentSpec table for Slice 3 CAD.

Frame contract: world frame at the zero pose (qpos0), relative to the parent body origin
(``trunk_assembly`` for torso bays, ``head_assembly`` for the sensory head), authored in mm
and scaled by ``MM_TO_M = 0.001`` for STL/MJCF export.
"""

from dataclasses import dataclass, replace
from typing import Literal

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
WALL_THICK_MM = 2.2

# M2.5 mounting patterns (85/65 mm long PCB axis along Y, 56/30 mm short PCB axis along X).
ZERO2W_HOLE_SPAN_XY_MM = (23.0, 58.0)
PI5_HOLE_SPAN_XY_MM = (49.0, 58.0)
PI5_HOLE_OFFSET_Y_MM = -10.0

# Upper accessory pocket trays above the Pi 5 + cooler envelope (top z = +23.8 mm -> +25.0 mm tray).
TRAY_Z_BOTTOM_MM = 25.0
TRAY_X_SPAN_MM = 38.0
TRAY_Y_INWARD_MM = 18.0
TRAY_LIP_Z_MM = 4.8

# Sensory head forward of ODM head/head_roll_mount (max x = +59.05 mm) with >= 1.15 mm clearance.
HEAD_COWL_X0_MM = 60.2
HEAD_COWL_X1_MM = 87.0
HEAD_COWL_WIDTH_Y_MM = 96.0
HEAD_COWL_HEIGHT_Z_MM = 52.0
HEAD_COWL_RADIUS_MM = 6.0
HEAD_CENTER_X_MM = (HEAD_COWL_X0_MM + HEAD_COWL_X1_MM) / 2.0
HEAD_CENTER_Z_MM = 20.0
HEAD_SHELL_WALL_MM = 1.8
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


_BX = BAY_CENTER_X_MM
_CRADLE_H_MM = TRAY_Z_BOTTOM_MM + WALL_THICK_MM + TRAY_LIP_Z_MM - BAY_BASE_Z_MM
_CRADLE_Z_MM = BAY_BASE_Z_MM + _CRADLE_H_MM / 2.0
_TY = (TRAY_Y_INWARD_MM + WALL_THICK_MM + BAY_PLATE_Y_MM / 2.0 - WALL_THICK_MM) / 2.0
_TZ = TRAY_Z_BOTTOM_MM + WALL_THICK_MM + 0.8

_TORSO_CRADLE = _s(
    "cradle",
    0.0,
    _m(BAY_PLATE_X_MM, BAY_PLATE_Y_MM, _CRADLE_H_MM),
    (_BX, 0, _CRADLE_Z_MM),
    "structure",
    printed=True,
    keepout=False,
)

TORSO_SPECS: dict[Literal["base", "edge"], tuple[ComponentSpec, ...]] = {
    "base": (
        _TORSO_CRADLE,
        _s("pi_zero_2w", 10.0, (0.030, 0.065, 0.008), (_BX, 0.0, 0.8)),
        _s("5v_buck", 8.0, (0.028, 0.018, 0.010), (_BX, -_TY, _TZ + 5.0)),
        _s("fasteners", 3.0, (0.023, 0.058, 0.006), (_BX, 0.0, -6.0), "fastener", keepout=False),
    ),
    "edge": (
        _TORSO_CRADLE,
        _s("pi5_4gb", 46.0, (0.056, 0.085, 0.012), (_BX, 0.0, 2.8)),
        _s("active_cooler", 14.0, (0.042, 0.064, 0.015), (_BX, 0.0, 16.3)),
        _s("5v_5a_buck", 12.0, (0.030, 0.020, 0.010), (_BX, -_TY, _TZ + 5.0)),
        _s("holdup_caps_2x3300uF", 4.0, (0.026, 0.020, 0.012), (_BX, _TY, _TZ + 6.0)),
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
