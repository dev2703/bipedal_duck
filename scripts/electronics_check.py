# SPDX-License-Identifier: Apache-2.0
"""Slice 4/8 electronics, PCBA DRC & Pico 2 firmware gate: exits 0 iff zero violations.

Checks, in order:
  1. ``firmware.pico2.pins.PICO_PINS`` == ``electronics.spec.PICO_PINS`` (every field).
  2. AST scan: controller/protocol/bno085/pins import no dataclasses/typing/numpy/machine.
  3. Firmware wiring smoke: watchdog, no E-stop output, protocol CRC, BNO085 report round trip
     (behaviour scenarios live in ``tests/test_pico2.py``).
  4. Per SKU: ``power_tree.validate``/``budget``, ``kicad_gen.generate`` + ``erc`` (+ kicad-cli
     ERC when installed), then a per-rail margin table.
  5. PCBA (`check_pcba`): ``pcb_gen.generate`` + ``pcb_check.render_svg``, staleness, independent
     DRC + completeness (`unplaced`, `unrouted`, `unfilled`), optional ``kicad-cli pcb drc``,
     IPC-2221 table, and loud ``NOT ORDERABLE`` status while any check remains open.
"""

import argparse
import ast
import tempfile
from pathlib import Path
from typing import NamedTuple

from electronics import kicad_gen, pcb_check, pcb_gen, power_tree, spec
from electronics.spec import Violation
from firmware.pico2 import bno085, controller, protocol
from firmware.pico2 import pins as pico_pins

ROOT = Path(__file__).resolve().parent.parent

PICO_DIR = ROOT / "firmware" / "pico2"
PURE_MODULES = ("controller.py", "protocol.py", "bno085.py", "pins.py")
FORBIDDEN_IMPORTS = frozenset({"dataclasses", "typing", "numpy", "machine"})


def check_pin_map() -> list[Violation]:
    out: list[Violation] = []
    want, got = spec.PICO_PINS, pico_pins.PICO_PINS
    for name in sorted(set(want) | set(got)):
        if name not in got:
            out.append(Violation("pin-map", name, "missing from firmware/pico2/pins.py"))
        elif name not in want:
            out.append(Violation("pin-map", name, "not in electronics.spec.PICO_PINS"))
        else:
            for field, a in want[name]._asdict().items():
                if a != (b := got[name].get(field, "<absent>")):
                    out.append(
                        Violation("pin-map", f"{name}.{field}", f"spec={a!r} firmware={b!r}")
                    )
            if extra := set(got[name]) - set(want[name]._fields):
                out.append(Violation("pin-map", name, f"unexpected firmware keys {sorted(extra)}"))
    return out


def check_forbidden_imports() -> list[Violation]:
    out: list[Violation] = []
    for fname in PURE_MODULES:
        path = PICO_DIR / fname
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module]
            for root in (m.split(".")[0] for m in modules):
                if root in FORBIDDEN_IMPORTS:
                    where = f"{fname}:{node.lineno}"
                    out.append(Violation("forbidden-import", where, f"imports {root}"))
    return out


def check_firmware_smoke() -> list[Violation]:
    ctl = controller.PicoController(0)
    ctl.command_antennas(1800, 1200)
    ctl.update(201)
    report = bno085.build_rotation_vector_report(0.0, 0.0, 0.0, 1.0)
    try:
        frame = protocol.decode(protocol.encode("HB", 7))
        quat = bno085.parse_rotation_vector(bno085.build_shtp_packet(3, 1, report))
    except ValueError as exc:
        return [Violation("firmware-smoke", "codec", str(exc))]
    checks = {
        "watchdog": ctl.fault and ctl.fault_led and ctl.antenna_us == (1500, 1500),
        "estop": controller.PicoController.estop_active.fset is None,
        "protocol": frame == ("HB", ("7",)),
        "protocol-crc": protocol.crc8(b"123456789") == 0xF4,
        "bno085": quat == (0.0, 0.0, 0.0, 1.0),
    }
    return [Violation("firmware-smoke", k, "contract broken") for k, ok in checks.items() if not ok]


def _check_stale(files: dict[str, Path], source_label: str) -> list[Violation]:
    return [
        Violation("kicad-stale", f"electronics/kicad/{f.name}",
                  f"differs from {source_label} output; regenerate and commit")
        for f in files.values()
        if not (c := ROOT / "electronics" / "kicad" / f.name).is_file()
        or c.read_bytes() != f.read_bytes()
    ]


def check_electronics(skus: tuple[str, ...]) -> tuple[list[Violation], list[str]]:
    out: list[Violation] = []
    header = f"{'sku':5s} {'rail':15s} {'Vmin loaded':>11s} {'peak A':>7s} {'fuse A':>7s}"
    rows = [header, "-" * len(header)]
    for sku in skus:
        budget = power_tree.budget(sku)
        with tempfile.TemporaryDirectory(prefix=f"electronics_check_{sku}_") as tmp:
            files = kicad_gen.generate(Path(tmp), sku)
            stale = _check_stale(files, "kicad_gen.generate")
            erc_viols = list(kicad_gen.erc(files["sch"]))
            cli = kicad_gen.kicad_cli_erc(files["sch"])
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


class PcbaReport(NamedTuple):
    """Structured PCBA check output separating hard violations from order-readiness state."""

    violations: list[Violation]
    orderable: bool
    rows: list[str]


def check_pcba() -> PcbaReport:
    """Regenerate carrier PCB + SVG into temp, check staleness/DRC/completeness and IPC table."""
    with tempfile.TemporaryDirectory(prefix="pcba_check_") as tmp:
        tmp_dir = Path(tmp)
        files = pcb_gen.generate(tmp_dir)
        files["svg"] = pcb_check.render_svg(files["pcb"], tmp_dir / "duck_carrier.svg")
        stale = _check_stale(files, "pcb_gen.generate/render_svg")
        drc_viols = list(pcb_check.drc(files["pcb"]))
        comp = pcb_check.completeness(files["pcb"])
        cli = pcb_check.kicad_cli_drc(files["pcb"])
    viols = stale + drc_viols + list(cli or [])
    orderable = cli is not None and not comp and not viols

    ipc_hdr = f"{'ipc net group':23s} {'I (A)':>6s} {'1x 2oz':>8s} {'F+B ea':>8s} {'vias':>5s}"
    rows = [ipc_hdr, "-" * len(ipc_hdr)]
    for net, amps, single_mm, twin_mm, vias in pcb_check.ipc_table():
        rows.append(f"{net:23s} {amps:6.1f} {single_mm:7.2f}  {twin_mm:7.2f}  {vias:5d}")
    n_unplaced = sum(v.rule == "unplaced" for v in comp)
    n_unrouted = sum(v.rule == "unrouted" for v in comp)
    n_unfilled = sum(v.rule == "unfilled" for v in comp)
    cli_state = "skipped" if cli is None else "ok" if not cli else "FAIL"
    stale_note = f"stale {len(stale)} | " if stale else ""
    order_note = (
        " | ORDER-CHECK READY"
        if orderable
        else " — NOT ORDERABLE (complete placement/routing + KiCad 8 zone refill/DRC/Gerbers first)"
    )
    rows.append(
        f"pcba: {stale_note}DRC {len(drc_viols) + len(cli or ())} violation(s) | "
        f"completeness {n_unplaced} unplaced, {n_unrouted} unrouted, {n_unfilled} unfilled | "
        f"kicad-cli {cli_state}{order_note}"
    )
    return PcbaReport(viols, orderable, rows)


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

    pcb = check_pcba()
    pcb_tag = "FAIL" if pcb.violations else "ok" if pcb.orderable else "warn - NOT ORDERABLE"
    print(f"[{pcb_tag}] pcba (pcb_gen/drc/svg/cpl)")
    violations.extend(pcb.violations)
    print("", *rows, "", *pcb.rows, "", sep="\n")

    for v in violations:
        print(f"VIOLATION [{v.rule}] {v.where}: {v.msg}")
    print(f"{len(violations)} violation(s)")
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
