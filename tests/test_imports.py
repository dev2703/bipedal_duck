"""Every first-party module must import; a missing sibling (e.g. rl.spec) fails CI."""

import importlib
import pkgutil

import pytest

PACKAGES = ["sim", "scripts", "electronics", "firmware", "studio", "cad", "blender", "rl"]
# Only third-party names from optional groups or MicroPython-only builtins may be absent.
OPTIONAL = {"build123d", "trimesh", "onnx", "onnxruntime", "bpy"}
MICROPYTHON = {"machine", "utime", "micropython", "ustruct", "uos", "rp2", "network"}
# firmware/pico2/main.py uses the flat on-device layout (`import bno085`), not package imports.
ON_DEVICE_FLAT = {"firmware.pico2.main": {"bno085", "controller", "protocol", "pins"}}


def _modules() -> list[str]:
    names: list[str] = []
    for pkg in PACKAGES:
        names.append(pkg)
        try:
            path = importlib.import_module(pkg).__path__
        except AttributeError:  # single-file module such as blender/shells.py has no package
            continue
        names += [m.name for m in pkgutil.walk_packages(path, f"{pkg}.")]
    return names


@pytest.mark.parametrize("name", _modules())
def test_module_imports(name: str) -> None:
    """Import `name`; tolerate only optional third-party or MicroPython-only dependencies."""
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as err:
        missing = (err.name or "").split(".")[0]
        if missing not in OPTIONAL | MICROPYTHON | ON_DEVICE_FLAT.get(name, set()):
            raise
        pytest.skip(f"optional dependency {missing!r} not installed")
