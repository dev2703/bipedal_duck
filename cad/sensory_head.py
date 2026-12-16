# SPDX-License-Identifier: Apache-2.0
"""Clean-room sculpted sensory head shell with rounded dome, hollow bill, and sensor mounts.

Authored in millimetres in the ``head_assembly`` world zero-pose frame, positioned cleanly forward
of all ODM ``head_assembly`` meshes (``x >= 60.2 mm`` vs ODM max ``x = 59.05 mm``) for <= 35 g
printed PLA mass, >= 1.6 mm uniform wall thickness, and unobstructed ``head_cam`` ``+-30 deg`` FOV.
"""

import build123d as bd

from cad.params import (
    HEAD_ANTENNA_X_MM,
    HEAD_ANTENNA_Z_MM,
    HEAD_CAM_ORIGIN_MM,
    HEAD_COWL_X0_MM,
    HEAD_MICS_X_MM,
    HEAD_MICS_Y_MM,
    HEAD_SHELL_WALL_MM,
    HEAD_SPEAKER_CENTER_MM,
)

PARENT_BODY = "head_assembly"

DOME_WIDTH_Y_MM = 96.4  # +0.20 mm per cheek for >= 0.85 mm MG90S keepout clearance
DOME_Z0_MM = -6.0
DOME_Z1_MM = 50.8  # +4.8 mm curved crown over baseline cowl to clear MG90S >= 0.80 mm
DOME_R_TOP_MM = 12.6
DOME_R_BOT_MM = 17.0
DOME_CONST_X1_MM = 84.8
DOME_FRONT_X_MM = 87.2

APERTURE_HALF_Y_MM = 11.8
APERTURE_Z0_MM = 6.6
APERTURE_Z1_MM = 33.4
CAM_FLANGE_X0_MM = 71.8
CAM_FLANGE_X1_MM = 86.2
CAM_FLANGE_WIDTH_Y_MM = 6.0  # >= 2.0 mm radial wall around r = 1.0 mm M2 pilot bore
CAM_M2_BORE_RAD_MM = 1.0


def _section_face(
    x: float, wy: float, z0: float, z1: float, r_top: float, r_bot: float
) -> bd.Face:
    """Create a YZ cross-section with independent top and bottom corner radii."""
    zc, hz = (z0 + z1) / 2.0, z1 - z0
    with bd.BuildSketch(bd.Plane.YZ.offset(x)) as sk:
        with bd.Locations((0.0, zc)):
            bd.Rectangle(wy, hz)
        verts = sk.vertices().sort_by(bd.Axis.Z)
        max_r = min(wy / 2.0 - 0.2, hz / 2.0 - 0.2)
        bd.fillet(verts[-2:], radius=min(r_top, max_r))
        bd.fillet(verts[:2], radius=min(r_bot, max_r))
    return sk.sketch.faces()[0]


def _box_at(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> bd.Part:
    return bd.Pos((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0) * bd.Box(
        x1 - x0, y1 - y0, z1 - z0
    )


def _outer_beak() -> bd.Part:
    """Build a down-pitched rounded duck bill strictly below the head_cam +-30 deg cone."""
    with bd.BuildSketch(bd.Plane.XY) as sk:
        pts = [(0.0, -26.0), (12.0, -21.0), (18.6, -13.0), (18.6, 13.0), (12.0, 21.0), (0.0, 26.0)]
        bd.Polygon(*pts, align=None)
        bd.fillet(sk.vertices().sort_by(bd.Axis.X)[-2:], radius=12.0)
        bd.fillet(sk.vertices().sort_by(bd.Axis.X)[2:4], radius=10.0)
    beak = bd.extrude(sk.sketch, amount=9.0)
    beak = bd.chamfer(beak.edges().filter_by(lambda e: e.bounding_box().max.X > 1.0), length=1.4)
    return bd.Pos(81.5, 0.0, -4.5) * bd.Rotation(0, 26, 0) * beak


def _cam_margin_pyramid() -> bd.Part:
    """Margin pyramid clearing ``head_cam`` +-30 deg cone from ``HEAD_CAM_ORIGIN_MM``."""
    cx, cy, cz = HEAD_CAM_ORIGIN_MM
    span_x = 65.0
    with bd.BuildSketch(bd.Plane.YZ.offset(cx)) as sk0:
        with bd.Locations((cy, cz)):
            bd.Rectangle(0.2, 0.2)
    with bd.BuildSketch(bd.Plane.YZ.offset(cx + span_x)) as sk1:
        with bd.Locations((cy, cz)):
            bd.Rectangle(2.0 * 0.65 * span_x, 2.0 * 0.75 * span_x)
    return bd.Part() + bd.loft([sk0.sketch.faces()[0], sk1.sketch.faces()[0]])


def _add_camera_mount(part: bd.Part) -> bd.Part:
    """Add camera aperture bezel, straight tunnel, and M2 mounting flange rails."""
    # Internal camera aperture bezel + straight tunnel clearing the +-30 deg margin cone.
    part += _box_at(83.6, DOME_FRONT_X_MM - 0.1, -14.8, 14.8, 4.2, 36.2)
    part -= _box_at(
        83.0,
        DOME_FRONT_X_MM + 0.8,
        -APERTURE_HALF_Y_MM,
        APERTURE_HALF_Y_MM,
        APERTURE_Z0_MM,
        APERTURE_Z1_MM,
    )

    # Thickened camera M2 mounting flange rails (6 mm wide -> 2.0 mm radial wall around r=1.0 bore).
    z_cam = HEAD_CAM_ORIGIN_MM[2]
    for sy in (-1.0, 1.0):
        fy = APERTURE_HALF_Y_MM if sy > 0 else -APERTURE_HALF_Y_MM - CAM_FLANGE_WIDTH_Y_MM
        part += _box_at(
            CAM_FLANGE_X0_MM, CAM_FLANGE_X1_MM, fy, fy + CAM_FLANGE_WIDTH_Y_MM, 16.0, 24.0
        )
        y_bore = sy * (APERTURE_HALF_Y_MM + CAM_FLANGE_WIDTH_Y_MM / 2.0)
        part -= (
            bd.Pos(77.75, y_bore, z_cam)
            * bd.Rotation(0, 90, 0)
            * bd.Cylinder(CAM_M2_BORE_RAD_MM, 13.5)
        )
    return part


def _add_sensor_bosses(part: bd.Part) -> bd.Part:
    """Add speaker collar, top-brow MEMS mic bosses, and cheek MG90S horn bosses."""
    w = HEAD_SHELL_WALL_MM
    # Lower speaker acoustic collar & grille port, clearing speaker_3w (z >= -2.0 mm) by 0.8 mm.
    sx, sy, _ = HEAD_SPEAKER_CENTER_MM
    z_bot_inner = DOME_Z0_MM + w
    part += bd.Pos(sx, sy, z_bot_inner + 0.3) * bd.Cylinder(11.0, 2.2)
    part -= bd.Pos(sx, sy, z_bot_inner) * bd.Cylinder(7.0, 6.0)

    # Twin top-brow MEMS microphone bosses (exterior only, clearing mems_mic_x2 by > 5 mm).
    for sign in (-1.0, 1.0):
        part += bd.Pos(HEAD_MICS_X_MM, sign * HEAD_MICS_Y_MM, DOME_Z1_MM + 0.6) * bd.Cylinder(
            3.5, 2.8
        )
        part -= bd.Pos(HEAD_MICS_X_MM, sign * HEAD_MICS_Y_MM, DOME_Z1_MM) * bd.Cylinder(1.0, 8.0)

    # Twin symmetric MG90S antenna horn bosses on outer cheeks (>= 0.85 mm clear of servos).
    y_cheek = DOME_WIDTH_Y_MM / 2.0
    for sign in (-1.0, 1.0):
        by0, by1 = (-y_cheek - 1.8, -y_cheek + w) if sign < 0 else (y_cheek - w, y_cheek + 1.8)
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



def build_sensory_head() -> bd.Part:
    """Build the clean-room sculpted sensory head shell in head_assembly world zero-pose mm."""
    w, x0 = HEAD_SHELL_WALL_MM, HEAD_COWL_X0_MM
    # Open back at x = 60.2 mm gives >= 1.15 mm clearance from ODM head/head_roll_mount (max 59.05).
    outer_dome = bd.extrude(
        _section_face(x0, DOME_WIDTH_Y_MM, DOME_Z0_MM, DOME_Z1_MM, DOME_R_TOP_MM, DOME_R_BOT_MM),
        amount=DOME_CONST_X1_MM - x0,
    )
    outer_dome += bd.Part() + bd.loft(
        [
            _section_face(
                DOME_CONST_X1_MM,
                DOME_WIDTH_Y_MM,
                DOME_Z0_MM,
                DOME_Z1_MM,
                DOME_R_TOP_MM,
                DOME_R_BOT_MM,
            ),
            _section_face(
                DOME_FRONT_X_MM,
                DOME_WIDTH_Y_MM - 4.5,
                DOME_Z0_MM + 2.0,
                DOME_Z1_MM - 2.5,
                DOME_R_TOP_MM - 1.0,
                DOME_R_BOT_MM - 1.0,
            ),
        ],
        ruled=True,
    )

    outer = outer_dome + _outer_beak()
    back_faces = outer.faces().filter_by(lambda f: abs(f.center().X - x0) < 0.05)
    if not back_faces:
        raise RuntimeError("No back faces found at HEAD_COWL_X0_MM for bd.offset")
    part = bd.offset(outer, -w, openings=back_faces)
    part = _add_camera_mount(part)
    part = _add_sensor_bosses(part)

    # Final boolean cut guaranteeing 0/169 +-30 deg head_cam sightline rays blocked.
    return part - _cam_margin_pyramid()

