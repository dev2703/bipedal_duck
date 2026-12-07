"""Verify Slice 0 toolchain and MuJoCo scene loading."""

from pathlib import Path
import shutil
import sys
import mujoco

ROOT = Path(__file__).resolve().parent.parent
ASSET_DIR = ROOT / "third_party" / "open_duck_mini_v2"
SCENES = (("Mode A (motors)", "scene.xml"), ("Mode B (position)", "scene_position.xml"))


def find_bin(name: str) -> str | None:
    """Return executable path on PATH or inside active Python bin dir."""
    venv_bin = Path(sys.executable).parent / name
    return str(venv_bin) if venv_bin.exists() else shutil.which(name)


def main() -> int:
    """Run required/optional tool checks and verify both MuJoCo scenes."""
    ok = True
    for cmd in ("git", "uv", "mjpython"):
        path = find_bin(cmd)
        print(f"[req] {cmd:10s}: {path or 'MISSING'}")
        ok = ok and bool(path)
    for cmd in ("blender", "kicad-cli"):
        print(f"[opt] {cmd:10s}: {find_bin(cmd) or 'not installed (Slice 3/4)'}")

    for label, name in SCENES:
        scene = ASSET_DIR / name
        if not scene.exists():
            print(f"[sim] {label}: MISSING {scene} (run `make assets`)")
            ok = False
            continue
        model = mujoco.MjModel.from_xml_path(str(scene))
        print(
            f"[sim] {label}: nq={model.nq} nv={model.nv} nu={model.nu} "
            f"mass={float(model.body_mass.sum()):.3f}kg"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
