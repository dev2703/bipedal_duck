# SPDX-License-Identifier: Apache-2.0
"""Parametric torso electronics cradle supporting Pi Zero 2W (Base) and Pi 5 (Edge).

One clean-room ``build123d`` cradle accommodates both M2.5 mounting patterns (centered
``58 x 23 mm`` for Pi Zero 2W and asymmetric ``58 x 49 mm`` for Pi 5 + active cooler), plus
raised end-pockets for the 5 V buck converter and 2 x 3300 uF holdup capacitors. Authored in
millimetres in the ``trunk_assembly`` world zero-pose frame.
"""

from typing import Literal

import build123d as bd

from cad.params import (
    BAY_BASE_Z_MM,
    BAY_CENTER_X_MM,
    BAY_PLATE_X_MM,
    BAY_PLATE_Y_MM,
    BAY_PLATE_Z_MM,
    M25_HOLE_DIA_MM,
    PI5_HOLE_OFFSET_Y_MM,
    PI5_HOLE_SPAN_XY_MM,
    STANDOFF_HEIGHT_MM,
    STANDOFF_OD_MM,
    TRAY_LIP_Z_MM,
    TRAY_X_SPAN_MM,
    TRAY_Y_INWARD_MM,
    TRAY_Z_BOTTOM_MM,
    WALL_THICK_MM,
    ZERO2W_HOLE_SPAN_XY_MM,
    KeepoutBox,
    torso_keepouts,
)

PARENT_BODY = "trunk_assembly"

HOLE_PATTERNS_MM: dict[str, tuple[tuple[float, float], ...]] = {
    "zero2w_58x23": tuple(
        (
            BAY_CENTER_X_MM + sx * ZERO2W_HOLE_SPAN_XY_MM[0] / 2.0,
            sy * ZERO2W_HOLE_SPAN_XY_MM[1] / 2.0,
        )
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
    ),
    "pi5_58x49": tuple(
        (
            BAY_CENTER_X_MM + sx * PI5_HOLE_SPAN_XY_MM[0] / 2.0,
            PI5_HOLE_OFFSET_Y_MM + sy * PI5_HOLE_SPAN_XY_MM[1] / 2.0,
        )
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
    ),
}


def _box_at(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> bd.Part:
    """Create an axis-aligned box spanning [x0, x1] x [y0, y1] x [z0, z1] in mm."""
    return bd.Pos((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0) * bd.Box(
        x1 - x0, y1 - y0, z1 - z0
    )


def _build_cradle() -> bd.Part:
    """Construct the shared dual-pattern torso bay solid once."""
    cx = BAY_CENTER_X_MM
    x0, x1 = cx - BAY_PLATE_X_MM / 2.0, cx + BAY_PLATE_X_MM / 2.0
    y0, y1 = -BAY_PLATE_Y_MM / 2.0, BAY_PLATE_Y_MM / 2.0
    z0 = BAY_BASE_Z_MM
    z_plate_top = z0 + BAY_PLATE_Z_MM
    z_standoff_top = z_plate_top + STANDOFF_HEIGHT_MM

    # Main mounting plate with central weight-relief slot clear of all standoffs.
    part = _box_at(x0, x1, y0, y1, z0, z_plate_top)
    part -= _box_at(cx - 5.0, cx + 5.0, -24.0, 24.0, z0 - 0.5, z_plate_top + 0.5)

    # Dual M2.5 standoff patterns (centered Pi Zero 2W 58x23 mm and asymmetric Pi 5 58x49 mm).
    all_holes = HOLE_PATTERNS_MM["zero2w_58x23"] + HOLE_PATTERNS_MM["pi5_58x49"]
    for hx, hy in all_holes:
        part += bd.Pos(hx, hy, z_plate_top + STANDOFF_HEIGHT_MM / 2.0) * bd.Cylinder(
            STANDOFF_OD_MM / 2.0, STANDOFF_HEIGHT_MM
        )

    # Twin end-walls and raised pocket trays for the 5 V buck (-Y) and holdup caps (+Y).
    tx0, tx1 = cx - TRAY_X_SPAN_MM / 2.0, cx + TRAY_X_SPAN_MM / 2.0
    z_tray_top = TRAY_Z_BOTTOM_MM + WALL_THICK_MM
    z_lip_top = z_tray_top + TRAY_LIP_Z_MM
    for sign in (-1.0, 1.0):
        ey0, ey1 = (y0, y0 + WALL_THICK_MM) if sign < 0 else (y1 - WALL_THICK_MM, y1)
        part += _box_at(tx0, tx1, ey0, ey1, z_plate_top, TRAY_Z_BOTTOM_MM)
        py0, py1 = (y0, -TRAY_Y_INWARD_MM) if sign < 0 else (TRAY_Y_INWARD_MM, y1)
        part += _box_at(tx0, tx1, py0, py1, TRAY_Z_BOTTOM_MM, z_tray_top)
        # Perimeter retaining lips leaving >= 1.6 mm lateral clearance around pocket keep-outs.
        part += _box_at(tx0, tx1, ey0, ey1, z_tray_top, z_lip_top)
        iy0, iy1 = (
            (-TRAY_Y_INWARD_MM - WALL_THICK_MM, -TRAY_Y_INWARD_MM)
            if sign < 0
            else (TRAY_Y_INWARD_MM, TRAY_Y_INWARD_MM + WALL_THICK_MM)
        )
        part += _box_at(tx0, tx1, iy0, iy1, z_tray_top, z_lip_top)
        part += _box_at(tx0, tx0 + WALL_THICK_MM, py0, py1, z_tray_top, z_lip_top)
        part += _box_at(tx1 - WALL_THICK_MM, tx1, py0, py1, z_tray_top, z_lip_top)

    # Drill all 8 M2.5 mounting holes last so cylindrical faces remain crisp for inspection.
    total_h = z_standoff_top - z0 + 1.0
    z_mid = (z0 + z_standoff_top) / 2.0
    for hx, hy in all_holes:
        part -= bd.Pos(hx, hy, z_mid) * bd.Cylinder(M25_HOLE_DIA_MM / 2.0, total_h)

    return part


def build_torso_bay(sku: Literal["base", "edge"] = "edge") -> bd.Part:
    """Build the universal torso bay cradle (Base and Edge share the dual-pattern frame)."""
    if sku not in ("base", "edge"):
        raise ValueError(f"Unsupported torso sku: {sku}")
    return _build_cradle()


def keepouts_for(sku: Literal["base", "edge"]) -> list[KeepoutBox]:
    """Return keep-out boxes for the requested torso SKU."""
    return torso_keepouts(sku)
