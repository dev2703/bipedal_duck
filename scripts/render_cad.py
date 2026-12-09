# SPDX-License-Identifier: Apache-2.0
"""Render the CAD-integrated duck (with visual shells) to a hero PNG.

    python -m scripts.render_cad [--mass-props cad/out/mass_props.json] [--sku edge] [--out ...]

Uses ``mujoco.Renderer`` (OpenGL) and writes ``--out``. If no GL context is available it falls
back, loudly on stderr, to a pure-numpy orthographic point splat written next to it as
``<stem>_fallback.png``, so the fallback never overwrites a real GL render.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

from sim.cad_payload import MASS_PROPS_PATH, build_cad_model
from sim.png import encode_png

HERO_PATH = Path("blender/out/hero.png")
WIDTH, HEIGHT = 960, 720
AZIMUTH_DEG, ELEVATION_DEG, DISTANCE_M = 135.0, -20.0, 0.9


def _splat(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Orthographic depth-sorted point splat of all mesh geoms (no GL needed)."""
    pts, cols = [], []
    for g in np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH):
        mid = model.geom_dataid[g]
        adr = model.mesh_vertadr[mid]
        verts = model.mesh_vert[adr : adr + model.mesh_vertnum[mid]]
        fadr = model.mesh_faceadr[mid]
        tri = verts[model.mesh_face[fadr : fadr + model.mesh_facenum[mid]]]  # (F, 3, 3)
        # vertices + triangle centroids + edge midpoints: dense enough to read as a surface
        mids = (tri + np.roll(tri, 1, axis=1)).reshape(-1, 3) / 2
        verts = np.concatenate([verts, tri.mean(1), mids])
        pts.append(verts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
        cols.append(np.tile(model.geom_rgba[g, :3], (len(verts), 1)))
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    az, el = np.radians(AZIMUTH_DEG), np.radians(ELEVATION_DEG)
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross(view, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, view)
    center = pts.mean(axis=0)
    rel = pts - center
    x, y, depth = rel @ right, rel @ up, rel @ view
    scale = 0.42 * HEIGHT / np.abs(np.concatenate([x, y])).max()
    px = (WIDTH / 2 + x * scale).astype(int)
    py = (HEIGHT / 2 - y * scale).astype(int)
    shade = 0.55 + 0.45 * (depth.max() - depth) / max(float(np.ptp(depth)), 1e-9)
    order = np.argsort(-depth)  # far first, near last (last write wins)
    img = np.full((HEIGHT, WIDTH, 3), 245, dtype=np.uint8)
    for dx in (0, 1):
        for dy in (0, 1):
            ix, iy = np.clip(px[order] + dx, 0, WIDTH - 1), np.clip(py[order] + dy, 0, HEIGHT - 1)
            img[iy, ix] = (255 * cols[order] * shade[order, None]).astype(np.uint8)
    return img


def render(model: mujoco.MjModel) -> tuple[np.ndarray, str]:
    """Return ``((HEIGHT, WIDTH, 3) uint8 image, renderer)``: ``"opengl"`` or ``"numpy-splat"``."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = data.xpos[model.body("trunk_assembly").id]
    cam.azimuth, cam.elevation, cam.distance = AZIMUTH_DEG, ELEVATION_DEG, DISTANCE_M
    try:
        with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
            renderer.update_scene(data, camera=cam)
            return renderer.render(), "opengl"
    except (mujoco.FatalError, RuntimeError, OSError) as exc:  # headless / no GL context
        print(f"warning: GL render unavailable ({exc!r}); using numpy fallback", file=sys.stderr)
        return _splat(model, data), "numpy-splat"


def main(argv: list[str] | None = None) -> int:
    """Build the CAD model with shells and write the hero PNG (or ``<stem>_fallback.png``)."""
    parser = argparse.ArgumentParser(prog="python -m scripts.render_cad")
    parser.add_argument("--mass-props", type=Path, default=MASS_PROPS_PATH)
    parser.add_argument("--sku", choices=("base", "edge"), default="edge")
    parser.add_argument("--out", type=Path, default=HERO_PATH)
    args = parser.parse_args(argv)
    model = build_cad_model("position", args.sku, mass_props_path=args.mass_props, shells=True)
    img, renderer = render(model)
    out = args.out if renderer == "opengl" else args.out.with_name(f"{args.out.stem}_fallback.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(encode_png(img))
    print(f"wrote {out} (renderer: {renderer})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
