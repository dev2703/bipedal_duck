"""Verify Slice 0/1 toolchain and compiled Mode A/B MuJoCo models."""

import shutil
import sys
from pathlib import Path

from sim.duck import SCENE_PATH, build_model
from sim.hal import JOINTS


def find_bin(name: str) -> str | None:
    """Return executable path on PATH or inside active Python bin dir."""
    venv_bin = Path(sys.executable).parent / name
    return str(venv_bin) if venv_bin.exists() else shutil.which(name)


def main() -> int:
    """Verify required/optional binaries and compile actual Mode A and Mode B models."""
    ok = True
    req_cmds = ("git", "uv", "mjpython") if sys.platform == "darwin" else ("git", "uv")
    for cmd in req_cmds:
        path = find_bin(cmd)
        print(f"[req] {cmd:10s}: {path or 'MISSING'}")
        ok = ok and bool(path)
    for cmd in ("blender", "kicad-cli"):
        print(f"[opt] {cmd:10s}: {find_bin(cmd) or 'not installed (Slice 3/4)'}")

    if not SCENE_PATH.exists():
        print(f"[sim] MISSING {SCENE_PATH} (run `make assets`)")
        return 1

    for label, mode in (("Mode A (motor)", "motor"), ("Mode B (position)", "position")):
        model = build_model(mode)
        dims_ok = model.nq == 23 and model.nv == 22 and model.nu == len(JOINTS)
        status = "[OK]" if dims_ok else f"[FAIL (expected nq=23 nv=22 nu={len(JOINTS)})]"
        print(
            f"[sim] {label}: nq={model.nq} nv={model.nv} nu={model.nu} "
            f"mass={model.body_mass.sum():.3f}kg {status}"
        )
        ok = ok and dims_ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
