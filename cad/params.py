# SPDX-License-Identifier: Apache-2.0
"""Shared physical constants, mounting patterns, and single ComponentSpec table for Slice 3 CAD.

Frame contract: all coordinates are in the WORLD frame at the zero pose (qpos0), relative to the
parent body origin (``trunk_assembly`` for torso bays, ``head_assembly`` for the sensory head).
CAD geometry is authored in millimetres and scaled by ``MM_TO_M = 0.001`` for STL/MJCF export.
"""

from dataclasses import dataclass, replace
from typing import Literal

PLA_DENSITY_G_CM3 = 1.24
PLA_DENSITY_KG_M3 = PLA_DENSITY_G_CM3 * 1000.0
MIN_WALL_MM = 1.6
MM_TO_M = 0.001

# Trunk interior AABB from scripts/cad_check.py (mm, world zero-pose relative to trunk).
TRUNK_INTERIOR_LO_MM = (-114.0, -50.0, -35.0)
TRUNK_INTERIOR_HI_MM = (36.0, 50.0, 108.0)

# Torso bay placement inside the true clear ODM trunk cavity:
#   x in [-104.0, -40.0] (>= 10 mm clear of battery_pack_lid at -114, >= 2 mm of trunk_bottom -38)
#   y in [-45.7, +45.7] (>= 1.0 mm clear of curved body_middle_bottom side walls at z >= -10.5)
#   z in [-10.5, +40.0] (clears rising belly floor <= -15.2 mm and stays below bno055 at +41.8)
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
# Pi Zero 2W is centered at y = 0; Pi 5 (85 x 56 mm) holes sit 3.5 mm from -Y edge (-39.0 mm)
# and 23.5 mm from +Y edge (+19.0 mm), giving hole_centroid_y = pcb_center_y - 10.0 mm.
ZERO2W_HOLE_SPAN_XY_MM = (23.0, 58.0)
PI5_HOLE_SPAN_XY_MM = (49.0, 58.0)
PI5_HOLE_OFFSET_Y_MM = -10.0

# Upper accessory pocket trays above the Pi 5 + cooler envelope (top z = +23.8 mm -> +25.0 mm tray).
TRAY_Z_BOTTOM_MM = 25.0
TRAY_X_SPAN_MM = 38.0  # x in [-92.0, -54.0], leaving >= 2.0 mm wall around 30 mm components
TRAY_Y_INWARD_MM = 18.0  # pockets span |y| in [18.0, 45.7], leaving central 36 mm open for airflow
TRAY_LIP_Z_MM = 4.8

# Sensory head placement relative to head_assembly origin (world zero-pose frame).
# Positioned forward of ODM head/head_roll_mount (max x = +59.05 mm) with >= 1.15 mm clearance.
# head_cam in sim/head_ai.py is at world offset (+70.0, 0.0, +20.0) mm looking along +X.
HEAD_COWL_X0_MM = 60.2
HEAD_COWL_X1_MM = 87.0
HEAD_COWL_WIDTH_Y_MM = 96.0
HEAD_COWL_HEIGHT_Z_MM = 52.0
HEAD_COWL_RADIUS_MM = 6.0
HEAD_CENTER_X_MM = (HEAD_COWL_X0_MM + HEAD_COWL_X1_MM) / 2.0
HEAD_CENTER_Z_MM = 20.0
HEAD_SHELL_WALL_MM = 1.8
HEAD_CAM_WORLD_MM = (70.0, 0.0, 20.0)
HEAD_SPEAKER_CENTER_MM = (72.0, 0.0, 2.0)
HEAD_MICS_X_MM = 74.0
HEAD_MICS_Y_MM = 22.0
HEAD_MICS_Z_MM = 41.2
HEAD_ANTENNA_X_MM = 68.0
HEAD_ANTENNA_Y_MM = 48.0
HEAD_ANTENNA_Z_MM = 31.5

ComponentGroup = Literal[
    "structure",
    "compute",
    "electronics",
    "fastener",
    "sensor",
    "actuator",
]


@dataclass(frozen=True)
class ComponentSpec:
    """Single canonical component entry (BOM + optional keep-out) in world zero-pose metres."""

    name: str
    mass_g: float
    size_m: tuple[float, float, float]
    center_m: tuple[float, float, float]
    est: bool
    printed: bool
    group: ComponentGroup
    keepout: bool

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

    def to_keepout(self) -> "KeepoutBox":
        """Derive a keep-out box directly from this component's geometry."""
        return KeepoutBox(name=self.name, center_m=self.center_m, size_m=self.size_m)


@dataclass(frozen=True)
class KeepoutBox:
    """Axis-aligned box (world metres) the printed PLA mesh must keep >= 0.5 mm clear of."""

    name: str
    center_m: tuple[float, float, float]
    size_m: tuple[float, float, float]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "center_m": list(self.center_m),
            "size_m": list(self.size_m),
        }


BomItem = ComponentSpec


def _m(mm: tuple[float, float, float]) -> tuple[float, float, float]:
    return (round(mm[0] * MM_TO_M, 6), round(mm[1] * MM_TO_M, 6), round(mm[2] * MM_TO_M, 6))


_CRADLE_HEIGHT_MM = TRAY_Z_BOTTOM_MM + WALL_THICK_MM + TRAY_LIP_Z_MM - BAY_BASE_Z_MM
_CRADLE_CENTER_Z_MM = BAY_BASE_Z_MM + _CRADLE_HEIGHT_MM / 2.0
_TRAY_MID_Y_MM = (TRAY_Y_INWARD_MM + WALL_THICK_MM + BAY_PLATE_Y_MM / 2.0 - WALL_THICK_MM) / 2.0
_TRAY_FLOOR_TOP_MM = TRAY_Z_BOTTOM_MM + WALL_THICK_MM

_TORSO_COMMON_SPECS: tuple[ComponentSpec, ...] = (
    ComponentSpec(
        name="cradle",
        mass_g=0.0,
        size_m=_m((BAY_PLATE_X_MM, BAY_PLATE_Y_MM, _CRADLE_HEIGHT_MM)),
        center_m=_m((BAY_CENTER_X_MM, 0.0, _CRADLE_CENTER_Z_MM)),
        est=True,
        printed=True,
        group="structure",
        keepout=False,
    ),
)

TORSO_SPECS: dict[Literal["base", "edge"], tuple[ComponentSpec, ...]] = {
    "base": (
        *_TORSO_COMMON_SPECS,
        ComponentSpec(
            name="pi_zero_2w",
            mass_g=10.0,
            size_m=(0.030, 0.065, 0.008),
            center_m=_m((BAY_CENTER_X_MM, 0.0, 0.8)),
            est=True,
            printed=False,
            group="electronics",
            keepout=True,
        ),
        ComponentSpec(
            name="5v_buck",
            mass_g=8.0,
            size_m=(0.028, 0.018, 0.010),
            center_m=_m((BAY_CENTER_X_MM, -_TRAY_MID_Y_MM, _TRAY_FLOOR_TOP_MM + 0.8 + 5.0)),
            est=True,
            printed=False,
            group="electronics",
            keepout=True,
        ),
        ComponentSpec(
            name="fasteners",
            mass_g=3.0,
            size_m=(0.023, 0.058, 0.006),
            center_m=_m((BAY_CENTER_X_MM, 0.0, -6.0)),
            est=True,
            printed=False,
            group="fastener",
            keepout=False,
        ),
    ),
    "edge": (
        *_TORSO_COMMON_SPECS,
        ComponentSpec(
            name="pi5_4gb",
            mass_g=46.0,
            size_m=(0.056, 0.085, 0.012),
            center_m=_m((BAY_CENTER_X_MM, 0.0, 2.8)),
            est=True,
            printed=False,
            group="electronics",
            keepout=True,
        ),
        ComponentSpec(
            name="active_cooler",
            mass_g=14.0,
            size_m=(0.042, 0.064, 0.015),
            center_m=_m((BAY_CENTER_X_MM, 0.0, 16.3)),
            est=True,
            printed=False,
            group="electronics",
            keepout=True,
        ),
        ComponentSpec(
            name="5v_5a_buck",
            mass_g=12.0,
            size_m=(0.030, 0.020, 0.010),
            center_m=_m((BAY_CENTER_X_MM, -_TRAY_MID_Y_MM, _TRAY_FLOOR_TOP_MM + 0.8 + 5.0)),
            est=True,
            printed=False,
            group="electronics",
            keepout=True,
        ),
        ComponentSpec(
            name="holdup_caps_2x3300uF",
            mass_g=4.0,
            size_m=(0.026, 0.020, 0.012),
            center_m=_m((BAY_CENTER_X_MM, _TRAY_MID_Y_MM, _TRAY_FLOOR_TOP_MM + 0.8 + 6.0)),
            est=True,
            printed=False,
            group="electronics",
            keepout=True,
        ),
        ComponentSpec(
            name="fasteners",
            mass_g=3.0,
            size_m=(0.049, 0.058, 0.006),
            center_m=_m((BAY_CENTER_X_MM, PI5_HOLE_OFFSET_Y_MM, -6.0)),
            est=True,
            printed=False,
            group="fastener",
            keepout=False,
        ),
    ),
}

HEAD_SPECS: tuple[ComponentSpec, ...] = (
    ComponentSpec(
        name="shell",
        mass_g=0.0,
        size_m=_m((HEAD_COWL_X1_MM - HEAD_COWL_X0_MM, HEAD_COWL_WIDTH_Y_MM, HEAD_COWL_HEIGHT_Z_MM)),
        center_m=_m((HEAD_CENTER_X_MM, 0.0, HEAD_CENTER_Z_MM)),
        est=True,
        printed=True,
        group="structure",
        keepout=False,
    ),
    ComponentSpec(
        name="mg90s_left",
        mass_g=13.4,
        size_m=(0.023, 0.0285, 0.0125),
        center_m=_m((72.5, 31.0, HEAD_ANTENNA_Z_MM)),
        est=True,
        printed=False,
        group="actuator",
        keepout=True,
    ),
    ComponentSpec(
        name="mg90s_right",
        mass_g=13.4,
        size_m=(0.023, 0.0285, 0.0125),
        center_m=_m((72.5, -31.0, HEAD_ANTENNA_Z_MM)),
        est=True,
        printed=False,
        group="actuator",
        keepout=True,
    ),
    ComponentSpec(
        name="camera_module",
        mass_g=8.0,
        size_m=(0.010, 0.025, 0.020),
        center_m=_m((66.0, 0.0, 20.0)),
        est=True,
        printed=False,
        group="sensor",
        keepout=True,
    ),
    ComponentSpec(
        name="mems_mic_x2",
        mass_g=2.0,
        size_m=(0.010, 0.050, 0.004),
        center_m=_m((HEAD_MICS_X_MM, 0.0, HEAD_MICS_Z_MM)),
        est=True,
        printed=False,
        group="sensor",
        keepout=True,
    ),
    ComponentSpec(
        name="speaker_3w",
        mass_g=3.0,
        size_m=(0.020, 0.020, 0.008),
        center_m=_m(HEAD_SPEAKER_CENTER_MM),
        est=True,
        printed=False,
        group="sensor",
        keepout=True,
    ),
    ComponentSpec(
        name="fasteners",
        mass_g=5.0,
        size_m=(0.016, 0.040, 0.016),
        center_m=_m((73.0, 0.0, 20.0)),
        est=True,
        printed=False,
        group="fastener",
        keepout=False,
    ),
)


def _with_printed_mass(specs: tuple[ComponentSpec, ...], printed_g: float) -> list[ComponentSpec]:
    return [replace(s, mass_g=printed_g) if s.printed else s for s in specs]


def torso_bom(sku: Literal["base", "edge"], printed_g: float) -> list[ComponentSpec]:
    """Return BOM items for ``torso_base`` or ``torso_edge`` derived from ``TORSO_SPECS``."""
    if sku not in TORSO_SPECS:
        raise ValueError(f"Unsupported torso sku: {sku}")
    return _with_printed_mass(TORSO_SPECS[sku], printed_g)


def torso_keepouts(sku: Literal["base", "edge"]) -> list[KeepoutBox]:
    """Return keep-out boxes derived from ``TORSO_SPECS``."""
    if sku not in TORSO_SPECS:
        raise ValueError(f"Unsupported torso sku: {sku}")
    return [s.to_keepout() for s in TORSO_SPECS[sku] if s.keepout]


def head_bom(printed_g: float) -> list[ComponentSpec]:
    """Return BOM items for the clean-room sensory head derived from ``HEAD_SPECS``."""
    return _with_printed_mass(HEAD_SPECS, printed_g)


def head_keepouts() -> list[KeepoutBox]:
    """Return keep-out boxes derived from ``HEAD_SPECS``."""
    return [s.to_keepout() for s in HEAD_SPECS if s.keepout]
