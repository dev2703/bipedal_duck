# SPDX-License-Identifier: Apache-2.0
"""Blender shells: remesh + smooth + solidify the CAD STLs into visual-only shells.

Run inside Blender (needs ``bpy``; metres, same world-zero-pose frame as the CAD STLs):

    blender -b --python blender/shells.py -- --in-dir cad/out --out-dir blender/out

Writes ``<out-dir>/{torso_base,torso_edge,head}_shell.stl``. The shells are visual-only
(``contype=0 conaffinity=0`` in MJCF, see ``sim/cad_payload.py``); their mass comes from the CAD
``mass_props.json``, never from these meshes. Without Blender the module still imports, and
running it exits 2. Hero images come from ``scripts/render_cad.py``.
"""

import argparse
import sys
from pathlib import Path

try:
    import bpy
except ImportError:  # plain Python (ruff, tests, CI): no Blender
    bpy = None

PARTS = ("torso_base", "torso_edge", "head")
VOXEL_M = 0.0008
WALL_M = 0.0012
SMOOTH_FACTOR = 0.5
SMOOTH_ITERATIONS = 3
# STL import/export use the same axes, so the round trip is the identity (frame is preserved).
AXES = {"forward_axis": "Y", "up_axis": "Z"}


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the arguments after Blender's ``--`` separator (or all of argv outside Blender)."""
    args = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    parser = argparse.ArgumentParser(prog="blender -b --python blender/shells.py --")
    parser.add_argument("--in-dir", type=Path, default=Path("cad/out"))
    parser.add_argument("--out-dir", type=Path, default=Path("blender/out"))
    return parser.parse_args(args)


def _apply(obj: "bpy.types.Object", modifier: "bpy.types.Modifier") -> None:
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=modifier.name)


def make_shell(src: Path, dst: Path) -> "bpy.types.Object":
    """Import ``src`` STL; voxel-remesh, smooth and solidify it inward; export to ``dst``."""
    bpy.ops.wm.stl_import(filepath=str(src), global_scale=1.0, **AXES)
    obj = bpy.context.selected_objects[0]
    obj.name = dst.stem
    bpy.context.view_layer.objects.active = obj
    remesh = obj.modifiers.new("remesh", "REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = VOXEL_M
    _apply(obj, remesh)
    smooth = obj.modifiers.new("smooth", "SMOOTH")
    smooth.factor = SMOOTH_FACTOR
    smooth.iterations = SMOOTH_ITERATIONS
    _apply(obj, smooth)
    solid = obj.modifiers.new("solidify", "SOLIDIFY")
    solid.thickness = WALL_M
    solid.offset = -1.0  # grow inward so the outer silhouette matches the CAD
    _apply(obj, solid)
    bpy.ops.object.shade_smooth()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.wm.stl_export(filepath=str(dst), export_selected_objects=True, global_scale=1.0, **AXES)
    return obj


def main(argv: list[str]) -> int:
    """Build every available shell; return the process exit code."""
    if bpy is None:
        print("blender/shells.py needs Blender's bpy: use `blender -b --python`.", file=sys.stderr)
        return 2
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    wrote = 0
    for part in PARTS:
        src = args.in_dir / f"{part}.stl"
        if not src.is_file():
            print(f"skip {part}: {src} not found", file=sys.stderr)
            continue
        make_shell(src, args.out_dir / f"{part}_shell.stl")
        wrote += 1
        print(f"wrote {args.out_dir / f'{part}_shell.stl'}")
    if not wrote:
        print(f"no CAD STLs found in {args.in_dir}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
