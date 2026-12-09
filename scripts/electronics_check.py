"""Slice 4 electronics + Pico 2 firmware gate: exits 0 iff there are zero violations.

Checks, in order:
  1. ``firmware.pico2.pins.PICO_PINS`` == ``electronics.spec.PICO_PINS`` (every field).
  2. AST scan: controller/protocol/bno085/pins import no dataclasses/typing/numpy/machine.
  3. Firmware smoke scenarios: heartbeat watchdog, PWM clamp, 4x5 ms debounce, protocol CRC,
     BNO085 Q14 rotation vector.
  4. Per SKU: ``power_tree.validate``/``budget``, ``kicad_gen.generate`` + ``erc`` (+ kicad-cli
     ERC when installed), then a per-rail margin table.
"""

import argparse
import ast
import tempfile
from pathlib import Path

from electronics import kicad_gen, power_tree, spec
from electronics.spec import Violation
from firmware.pico2 import bno085, controller, protocol
from firmware.pico2 import pins as pico_pins

ROOT = Path(__file__).resolve().parent.parent

PICO_DIR = ROOT / "firmware" / "pico2"
PURE_MODULES = ("controller.py", "protocol.py", "bno085.py", "pins.py")
FORBIDDEN_IMPORTS = frozenset({"dataclasses", "typing", "numpy", "machine"})


# -- 1. pin map ----------------------------------------------------------------------
def check_pin_map() -> list[Violation]:
    out: list[Violation] = []
    want, got = spec.PICO_PINS, pico_pins.PICO_PINS
    for name in sorted(set(want) | set(got)):
        if name not in got:
            out.append(Violation("pin-map", name, "missing from firmware/pico2/pins.py"))
            continue
        if name not in want:
            out.append(Violation("pin-map", name, "not in electronics.spec.PICO_PINS"))
            continue
        for field in want[name]._fields:
            a, b = getattr(want[name], field), got[name].get(field, "<absent>")
            if a != b:
                out.append(Violation("pin-map", f"{name}.{field}", f"spec={a!r} firmware={b!r}"))
        extra = set(got[name]) - set(want[name]._fields)
        if extra:
            out.append(Violation("pin-map", name, f"unexpected firmware keys {sorted(extra)}"))
    return out


# -- 2. forbidden imports ------------------------------------------------------------
def check_forbidden_imports() -> list[Violation]:
    out: list[Violation] = []
    for fname in PURE_MODULES:
        path = PICO_DIR / fname
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            roots: list[str] = []
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                roots = [node.module.split(".")[0]]
            for root in roots:
                if root in FORBIDDEN_IMPORTS:
                    out.append(
                        Violation("forbidden-import", f"{fname}:{node.lineno}", f"imports {root}")
                    )
    return out


# -- 3. firmware smoke ---------------------------------------------------------------
def check_firmware_smoke() -> list[Violation]:
    out: list[Violation] = []

    def expect(cond: bool, where: str, msg: str) -> None:
        if not cond:
            out.append(Violation("firmware-smoke", where, msg))

    # PWM clamp
    ctl = controller.PicoController(0)
    ctl.command_antennas(500, 2500)
    expect(ctl.antenna_us == (1000, 2000), "pwm-clamp", f"got {ctl.antenna_us}")
    ctl.command_antennas(1700, 1300)
    expect(ctl.antenna_us == (1700, 1300), "pwm-clamp", "in-range command altered")

    # Watchdog: 200 ms boundary, neutral + LED, 3-beat re-arm
    ctl = controller.PicoController(0)
    ctl.on_heartbeat(100)
    ctl.command_antennas(1800, 1200)
    ctl.update(300)
    expect(not ctl.fault, "watchdog", "faulted at exactly 200 ms")
    ctl.update(301)
    expect(ctl.fault and ctl.fault_led, "watchdog", "no fault/LED after >200 ms")
    expect(ctl.antenna_us == (1500, 1500), "watchdog", f"antennas not neutral: {ctl.antenna_us}")
    ctl.command_antennas(1900, 1900)
    expect(ctl.antenna_us == (1500, 1500), "watchdog", "command honoured during fault")
    ctl.on_heartbeat(400)
    ctl.on_heartbeat(450)
    expect(ctl.fault, "rearm", "re-armed after only 2 heartbeats")
    ctl.on_heartbeat(500)
    expect(not ctl.fault and not ctl.fault_led, "rearm", "not re-armed after 3 heartbeats")
    ctl.command_antennas(1800, 1200)
    expect(ctl.antenna_us == (1800, 1200), "rearm", "antennas not re-armed")
    # counter wraparound
    near_wrap = controller.TICKS_PERIOD - 50
    ctl = controller.PicoController(near_wrap)
    ctl.update((near_wrap + 150) % controller.TICKS_PERIOD)
    expect(not ctl.fault, "wraparound", "false fault across tick wrap")
    ctl.update((near_wrap + 201) % controller.TICKS_PERIOD)
    expect(ctl.fault, "wraparound", "missed fault across tick wrap")

    # Debounce: 4 samples >= 5 ms apart; faster samples ignored; bounce restarts
    ctl = controller.PicoController(0)
    for t in (0, 5, 10):
        ctl.sample_inputs(t, 0, 1, 1)
    expect(not ctl.left_foot, "debounce", "asserted after 3 samples")
    ctl.sample_inputs(15, 0, 1, 1)
    expect(ctl.left_foot and not ctl.right_foot, "debounce", "not asserted after 4 samples")
    ctl = controller.PicoController(0)
    for t in (0, 1, 2, 3, 4):
        ctl.sample_inputs(t, 0, 0, 0)
    expect(not ctl.left_foot, "debounce", "samples <5 ms apart were counted")
    ctl = controller.PicoController(0)
    for t, v in ((0, 0), (5, 0), (10, 1), (15, 0), (20, 0)):
        ctl.sample_inputs(t, v, 1, 1)
    expect(not ctl.left_foot, "debounce", "bounce did not restart the count")
    ctl.sample_inputs(25, 0, 1, 1)
    ctl.sample_inputs(30, 0, 1, 1)
    expect(ctl.left_foot, "debounce", "stable after bounce not accepted")
    expect(not hasattr(ctl, "estop_out"), "estop", "controller must have no E-stop output")

    # Protocol
    for msg_type, fields in (("HB", ("7",)), ("ANT", ("1500", "1500")), ("FOOT", ("1", "0", "0")),
                             ("IMU", ("0.0", "0.0", "0.0", "1.0", "3")), ("FAULT", ("1", "x"))):
        try:
            got = protocol.decode(protocol.encode(msg_type, *fields))
            expect(got == (msg_type, fields), f"protocol-{msg_type}", f"round-trip {got}")
        except ValueError as exc:
            out.append(Violation("firmware-smoke", f"protocol-{msg_type}", str(exc)))
    frame = bytearray(protocol.encode("ANT", 1500, 1500))
    frame[4] ^= 0x01
    try:
        protocol.decode(bytes(frame))
        expect(False, "protocol-crc", "corrupted frame decoded")
    except ValueError:
        pass
    expect(protocol.crc8(b"123456789") == 0xF4, "protocol-crc", "CRC-8 check value != 0xF4")

    # BNO085 Q14
    report = bno085.build_rotation_vector_report(0.0, 0.0, 0.7071, 0.7071, accuracy_rad=0.1)
    pkt = bno085.build_shtp_packet(3, 1, report)
    try:
        qx, qy, qz, qw = bno085.parse_rotation_vector(pkt)
        norm = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
        expect(abs(norm - 1.0) < 1e-6, "bno085", f"not unit norm: {norm}")
        expect(abs(qz - 0.7071) < 1e-3 and abs(qw - 0.7071) < 1e-3, "bno085", "Q14 mismatch")
    except ValueError as exc:
        out.append(Violation("firmware-smoke", "bno085", str(exc)))
    try:
        bno085.parse_shtp_packet(b"\x04\x00\x03")
        expect(False, "bno085", "3-byte packet accepted")
    except ValueError:
        pass
    expect(bno085.is_stale(None, 0), "bno085-stale", "None must be stale")
    expect(not bno085.is_stale(1000, 1100), "bno085-stale", "100 ms is not stale")
    expect(bno085.is_stale(1000, 1101), "bno085-stale", "101 ms is stale")
    return out


# -- 4. electronics ------------------------------------------------------------------
def check_electronics(skus: tuple[str, ...]) -> tuple[list[Violation], list[str]]:
    out: list[Violation] = []
    header = f"{'sku':5s} {'rail':15s} {'Vmin loaded':>11s} {'peak A':>7s} {'fuse A':>7s}"
    rows = [header, "-" * len(header)]
    for sku in skus:
        budget = power_tree.budget(sku)
        with tempfile.TemporaryDirectory(prefix=f"electronics_check_{sku}_") as tmp:
            files = kicad_gen.generate(Path(tmp), sku)
            sch = files["sch"]
            stale = [
                Violation("kicad-stale", f"electronics/kicad/{f.name}",
                          "differs from kicad_gen.generate output; regenerate and commit")
                for f in files.values()
                if not (c := ROOT / "electronics" / "kicad" / f.name).is_file()
                or c.read_bytes() != f.read_bytes()
            ]
            erc_viols = list(kicad_gen.erc(sch))
            cli = kicad_gen.kicad_cli_erc(sch)
        sku_viols = stale + list(power_tree.validate(sku)) + erc_viols + list(cli or [])
        out.extend(sku_viols)

        for rail, r in spec.RAILS[sku].items():
            vmin = budget["rails"][rail]["v_min_loaded"]
            rows.append(f"{sku:5s} {rail:15s} {vmin:11.2f} {r.load_peak_a:7.2f} {r.fuse_a:7.1f}")
        cli_state = "skipped" if cli is None else "ok" if not cli else "FAIL"
        rows.append(
            f"{sku:5s} holdup bank {budget['holdup_bank_uF']:.0f} uF | "
            f"violations {len(sku_viols)} | kicad-cli {cli_state}"
        )
    return out, rows


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)

    violations: list[Violation] = []
    for label, fn in (("pin map", check_pin_map), ("forbidden imports", check_forbidden_imports),
                      ("firmware smoke", check_firmware_smoke)):
        found = fn()
        print(f"[{'ok' if not found else 'FAIL'}] {label}")
        violations.extend(found)

    found, rows = check_electronics(spec.SKUS)
    print(f"[{'ok' if not found else 'FAIL'}] electronics (validate/budget/generate/erc)")
    violations.extend(found)
    print()
    print("\n".join(rows))
    print()

    for v in violations:
        print(f"VIOLATION [{v.rule}] {v.where}: {v.msg}")
    print(f"{len(violations)} violation(s)")
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
