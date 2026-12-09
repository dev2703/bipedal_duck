# SPDX-License-Identifier: Apache-2.0
"""Clean-room sensory head shell with camera shroud, mic/speaker bosses, and MG90S mounts.

Authored in millimetres in the ``head_assembly`` world zero-pose frame, positioned cleanly forward
of all ODM ``head_assembly`` meshes (``x >= 60.2 mm`` vs ODM max ``x = 59.05 mm``) for <= 35 g
printed PLA mass, >= 1.6 mm uniform wall thickness, and unobstructed ``head_cam`` ``+-30 deg`` FOV.
"""

import build123d as bd

from cad.params import (
    HEAD_ANTENNA_X_MM,
    HEAD_ANTENNA_Z_MM,
    HEAD_CENTER_Z_MM,
    HEAD_COWL_HEIGHT_Z_MM,
    HEAD_COWL_RADIUS_MM,
    HEAD_COWL_WIDTH_Y_MM,
    HEAD_COWL_X0_MM,
    HEAD_COWL_X1_MM,
    HEAD_MICS_X_MM,
    HEAD_MICS_Y_MM,
    HEAD_SHELL_WALL_MM,
    HEAD_SPEAKER_CENTER_MM,
    KeepoutBox,
    head_keepouts,
)

PARENT_BODY = "head_assembly"

APERTURE_HALF_Y_MM = 13.5
APERTURE_Z0_MM = 7.5
APERTURE_Z1_MM = 32.5
CAM_FLANGE_X0_MM = 71.8
CAM_FLANGE_WIDTH_Y_MM = 6.0  # >= 2.0 mm radial wall around r = 1.0 mm M2 pilot bore
CAM_M2_BORE_RAD_MM = 1.0


def _extrude_rounded_tube_x(
    x0: float,
    x1: float,
    yc: float,
    zc: float,
    width_y: float,
    height_z: float,
    wall: float,
    radius: float,
) -> bd.Part:
    """Create a uniform-wall rounded-rectangle shell tube extruded along +X."""
    plane = bd.Plane.YZ.offset(x0)
    with bd.BuildPart() as builder:
        with bd.BuildSketch(plane):
            with bd.Locations((yc, zc)):
                bd.RectangleRounded(width_y, height_z, radius)
                bd.RectangleRounded(
                    width_y - 2.0 * wall,
                    height_z - 2.0 * wall,
                    max(1.0, radius - wall),
                    mode=bd.Mode.SUBTRACT,
                )
        bd.extrude(amount=x1 - x0)
    return builder.part


def _box_at(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> bd.Part:
    return bd.Pos((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0) * bd.Box(
        x1 - x0, y1 - y0, z1 - z0
    )


def build_sensory_head() -> bd.Part:
    """Build the clean-room sensory head shell in head_assembly world zero-pose mm."""
    w = HEAD_SHELL_WALL_MM
    zc = HEAD_CENTER_Z_MM
    x0, x1 = HEAD_COWL_X0_MM, HEAD_COWL_X1_MM
    wy, hz = HEAD_COWL_WIDTH_Y_MM, HEAD_COWL_HEIGHT_Z_MM

    # Main rounded-rect outer cowl (open back at x = 60.2 mm, >= 1.15 mm clear of ODM head).
    part = _extrude_rounded_tube_x(x0, x1, 0.0, zc, wy, hz, w, HEAD_COWL_RADIUS_MM)

    # Front bulkhead face with wide central aperture clearing head_cam +-30 deg cone.
    x_bulk = x1 - w
    with bd.BuildPart() as front_builder:
        with bd.BuildSketch(bd.Plane.YZ.offset(x_bulk)):
            with bd.Locations((0.0, zc)):
                bd.RectangleRounded(wy, hz, HEAD_COWL_RADIUS_MM)
        bd.extrude(amount=w)
    part += front_builder.part
    part -= _box_at(
        x_bulk - 0.5,
        x1 + 0.5,
        -APERTURE_HALF_Y_MM,
        APERTURE_HALF_Y_MM,
        APERTURE_Z0_MM,
        APERTURE_Z1_MM,
    )

    # Thickened camera M2 mounting flange rails (6 mm wide -> 2.0 mm radial wall around r=1.0 bore).
    for sy in (-1.0, 1.0):
        fy0 = -APERTURE_HALF_Y_MM - CAM_FLANGE_WIDTH_Y_MM if sy < 0 else APERTURE_HALF_Y_MM
        fy1 = -APERTURE_HALF_Y_MM if sy < 0 else APERTURE_HALF_Y_MM + CAM_FLANGE_WIDTH_Y_MM
        part += _box_at(CAM_FLANGE_X0_MM, x_bulk + 0.5, fy0, fy1, 16.0, 24.0)
        y_bore = sy * (APERTURE_HALF_Y_MM + CAM_FLANGE_WIDTH_Y_MM / 2.0)
        bore_len = x1 - CAM_FLANGE_X0_MM + 1.0
        part -= (
            bd.Pos((CAM_FLANGE_X0_MM + x1) / 2.0, y_bore, 20.0)
            * bd.Rotation(0, 90, 0)
            * bd.Cylinder(CAM_M2_BORE_RAD_MM, bore_len)
        )

    # Lower speaker acoustic collar & grille port, clearing speaker_3w (z >= -2.0 mm) by 0.8 mm.
    sx, sy, _ = HEAD_SPEAKER_CENTER_MM
    z_bot_inner = zc - hz / 2.0 + w
    part += bd.Pos(sx, sy, z_bot_inner + 0.3) * bd.Cylinder(11.0, 2.2)
    part -= bd.Pos(sx, sy, z_bot_inner) * bd.Cylinder(7.0, 6.0)

    # Twin top-brow MEMS microphone bosses (exterior only, clearing mems_mic_x2 by 1.0 mm).
    z_top_outer = zc + hz / 2.0
    for sign in (-1.0, 1.0):
        part += bd.Pos(HEAD_MICS_X_MM, sign * HEAD_MICS_Y_MM, z_top_outer + 0.6) * bd.Cylinder(
            3.5, 2.8
        )
        part -= bd.Pos(HEAD_MICS_X_MM, sign * HEAD_MICS_Y_MM, z_top_outer) * bd.Cylinder(1.0, 8.0)

    # Twin symmetric MG90S antenna horn bosses on outer cheeks (0.95 mm clear of internal servos).
    y_cheek = wy / 2.0
    for sign in (-1.0, 1.0):
        by0, by1 = (
            (-y_cheek - 1.8, -y_cheek + w) if sign < 0 else (y_cheek - w, y_cheek + 1.8)
        )
        part += _box_at(
            HEAD_ANTENNA_X_MM - 6.0,
            HEAD_ANTENNA_X_MM + 6.0,
            by0,
            by1,
            HEAD_ANTENNA_Z_MM - 6.0,
            HEAD_ANTENNA_Z_MM + 6.0,
        )
        part -= (
            bd.Pos(HEAD_ANTENNA_X_MM, sign * y_cheek, HEAD_ANTENNA_Z_MM)
            * bd.Rotation(90, 0, 0)
            * bd.Cylinder(2.4, 8.0)
        )

    return part


def keepouts() -> list[KeepoutBox]:
    """Return keep-out boxes for the sensory head shell."""
    return head_keepouts()
