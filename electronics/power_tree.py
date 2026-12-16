# SPDX-License-Identifier: Apache-2.0
"""Power budget, wire-drop, fuse sizing, Edge holdup, and safety/E9 validation (Slice 4)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from . import spec
from .spec import PinSpec, Rail, Violation

# Round-trip (positive + return conductor) copper resistance in ohm/m at ~25 C (ASTM B258).
AWG_ROUNDTRIP_OHM_PER_M: dict[int, float] = {
    14: 0.01657,
    16: 0.02634,
    18: 0.04190,
    20: 0.06662,
    22: 0.10592,
    24: 0.16844,
}

# Safety / derating thresholds (documented est. design rules).
MAX_WIRE_DROP_FRAC = 0.05
MIN_FUSE_CONT_HEADROOM = 1.25  # 80% continuous fuse derating rule.
EDGE_HOLDUP_V1 = 6.6  # Low 2S LiPo pack floor before inrush sag (est.).
EDGE_HOLDUP_V2 = 5.5  # Min buck input above TPS54620RGYR dropout (est.).
EDGE_ORING_DROP_V = 0.02  # LM74700QDBVRQ1 + AON6354 ideal diode drop @ 4.7 A (est.).
EDGE_BUCK_DROPOUT_V = 5.37  # TPS54620RGYR min Vin @ 5.1 V, 4.68 A, 98% duty (est.).
EDGE_HOLDUP_TARGET_MS = 1.5  # Servo-inrush sag holdup window (est.).
EDGE_HOLDUP_TARGET_S = EDGE_HOLDUP_TARGET_MS / 1000.0
EDGE_BUCK_EFFICIENCY = 0.90  # TPS54620RGYR datasheet est. at 7.4 V -> 5.1 V, 4.7 A.
EDGE_HOLDUP_INSTALLED_UF = spec.HOLDUP_CAP_COUNT * spec.HOLDUP_CAP_UF

_ESTOP_SWITCHED_RAILS = frozenset({"2S_SERVO", "5V_ANTENNA_BEC"})
_PRE_ESTOP_RAILS = frozenset({"2S_BATT", "5V_SBC", "3V3_PICO"})
# Fuse part that protects each rail on its upstream path (3V3_PICO hangs off 5V_SBC, so F_SBC).
_RAIL_FUSE_REF = {
    "2S_BATT": "F_MAIN",
    "2S_SERVO": "F_MAIN",
    "5V_ANTENNA_BEC": "F_ANT",
    "5V_SBC": "F_SBC",
    "3V3_PICO": "F_SBC",
}
_INPUT_E9_MODES = frozenset({"input", "i2c_sda", "i2c_scl"})


def _check_sku(sku: str) -> None:
    if sku not in spec.RAILS:
        raise ValueError(f"Unknown SKU {sku!r}; expected one of {tuple(spec.RAILS.keys())}")


def copper_roundtrip_ohm_per_m(awg: int) -> float:
    """Return round-trip copper resistance (ohm/m) for a supported AWG wire gauge."""
    if awg not in AWG_ROUNDTRIP_OHM_PER_M:
        supported = sorted(AWG_ROUNDTRIP_OHM_PER_M)
        raise ValueError(f"Unsupported wire gauge {awg} AWG; supported: {supported}")
    return AWG_ROUNDTRIP_OHM_PER_M[awg]


def wire_drop_v(rail: Rail) -> float:
    """Return round-trip peak wire voltage drop (V) for the given rail."""
    return rail.load_peak_a * (copper_roundtrip_ohm_per_m(rail.wire_awg) * rail.wire_len_m)


def _holdup_dv2(v_start: float, v_end: float) -> float:
    if v_start <= v_end or v_end < 0.0:
        raise ValueError(f"Invalid holdup voltage window: {v_start} V -> {v_end} V")
    return v_start**2 - v_end**2


def holdup_capacitance_uf(
    power_w: float,
    hold_time_s: float,
    v_start: float = EDGE_HOLDUP_V1,
    v_end: float = EDGE_HOLDUP_V2,
) -> float:
    """Compute required holdup capacitance in uF: C = 2 * P * t / (V1^2 - V2^2)."""
    if power_w <= 0.0 or hold_time_s <= 0.0:
        raise ValueError("power_w and hold_time_s must be positive")
    return (2.0 * power_w * hold_time_s) / _holdup_dv2(v_start, v_end) * 1e6


def holdup_time_s(
    capacitance_uf: float,
    power_w: float,
    v_start: float = EDGE_HOLDUP_V1,
    v_end: float = EDGE_HOLDUP_V2,
) -> float:
    """Compute holdup time (s) provided by capacitance_uf at power_w from v_start to v_end."""
    if capacitance_uf < 0.0 or power_w <= 0.0:
        raise ValueError("capacitance_uf must be >= 0 and power_w > 0")
    return 0.5 * (capacitance_uf * 1e-6) * _holdup_dv2(v_start, v_end) / power_w


def _edge_holdup_metrics(rails: dict[str, Rail]) -> dict[str, float]:
    sbc = rails["5V_SBC"]
    p_buck_in_peak_w = sbc.nominal_v * sbc.load_peak_a / EDGE_BUCK_EFFICIENCY
    v_start = EDGE_HOLDUP_V1 - EDGE_ORING_DROP_V
    req_uf = holdup_capacitance_uf(p_buck_in_peak_w, EDGE_HOLDUP_TARGET_S, v_start=v_start)
    achieved_s = holdup_time_s(EDGE_HOLDUP_INSTALLED_UF, p_buck_in_peak_w, v_start=v_start)
    return {
        "holdup_uF": round(req_uf, 1),
        "holdup_bank_uF": EDGE_HOLDUP_INSTALLED_UF,
        "holdup_ms_at_peak": round(achieved_s * 1000.0, 2),
        "holdup_input_power_peak_w": round(p_buck_in_peak_w, 3),
    }


def budget(sku: str) -> dict[str, Any]:
    """Compute parametric DC rail budget, wire drops, fuse margins, and Edge holdup sizing."""
    _check_sku(sku)
    rails = spec.RAILS[sku]
    summaries: dict[str, dict[str, Any]] = {}

    for name, rail in rails.items():
        v_drop = wire_drop_v(rail)
        source_min_v = rail.min_v if rail.upstream is None else rails[rail.upstream].min_v
        summaries[name] = {
            **rail._asdict(),
            "power_cont_w": round(rail.nominal_v * rail.load_cont_a, 3),
            "power_peak_w": round(rail.nominal_v * rail.load_peak_a, 3),
            "wire_ohm_roundtrip": round(
                copper_roundtrip_ohm_per_m(rail.wire_awg) * rail.wire_len_m, 6
            ),
            "wire_drop_v": round(v_drop, 4),
            "v_min_loaded": round(rail.min_v - v_drop, 4),
            "source_min_v": source_min_v,
            "v_at_source_min_loaded": round(source_min_v - v_drop, 4),
            "fuse_margin_cont": round(rail.fuse_a / rail.load_cont_a, 3),
            "fuse_margin_peak": round(rail.fuse_a / rail.load_peak_a, 3),
        }

    batt = summaries["2S_BATT"]
    holdup = (
        _edge_holdup_metrics(rails)
        if sku == "edge"
        else dict.fromkeys(
            ("holdup_uF", "holdup_bank_uF", "holdup_ms_at_peak", "holdup_input_power_peak_w"), 0.0
        )
    )
    return {
        "sku": sku,
        "rails": summaries,
        "total_power_cont_w": batt["power_cont_w"],
        "total_power_peak_w": batt["power_peak_w"],
        **holdup,
        "est_note": (
            "All rail currents, powers, wire drops, and holdup sizing are est. "
            "pending bench measurement."
        ),
    }


def check_pull_resistor(
    pin: str | PinSpec,
    *,
    mode: str | None = None,
    pull_to: str | None = None,
    pull_ohms: int | float | None = None,
    pulldown_ohms: int | float | None = None,
    divider_r_top_ohms: float | None = None,
    divider_r_bot_ohms: float | None = None,
    divider_thevenin_ohms: float | None = None,
) -> list[Violation]:
    """Validate RP2350 erratum E9 pull-up/pull-down and divider Thevenin constraints on a pin."""
    violations: list[Violation] = []
    max_pd = spec.RP2350_E9_MAX_PULLDOWN_OHMS
    is_spec = isinstance(pin, PinSpec)
    where = f"GP{pin.gpio} ({pin.net})" if is_spec else str(pin)

    def _err(msg: str) -> None:
        violations.append(Violation("rp2350_e9", where, msg))

    def _check_pd(ohms: float, label: str, fmt: str = "") -> None:
        if ohms <= 0:
            _err(f"{label} resistance must be > 0, got {ohms}")
        elif ohms > max_pd:
            _err(f"{label} {ohms:{fmt}} ohm exceeds RP2350 E9 limit of {max_pd} ohm")

    # Explicit pull-down or divider checks replace the pin-mode check below.
    r_top, r_bot = divider_r_top_ohms, divider_r_bot_ohms
    if pulldown_ohms is not None:
        _check_pd(pulldown_ohms, "Pull-down")
    if divider_thevenin_ohms is not None:
        _check_pd(divider_thevenin_ohms, "Divider Thevenin")
    if r_top is not None or r_bot is not None:
        if r_top is None or r_bot is None:
            _err("Both divider_r_top_ohms and divider_r_bot_ohms must be provided together")
        elif r_top <= 0 or r_bot <= 0:
            _err("Divider resistor values must be > 0 ohm")
        else:
            _check_pd((r_top * r_bot) / (r_top + r_bot), "Divider Thevenin", ".1f")
    if any(v is not None for v in (pulldown_ohms, divider_thevenin_ohms, r_top, r_bot)):
        return violations

    known = pin if is_spec else spec.PICO_PINS.get(pin)
    if known is not None:
        mode = known.mode if mode is None else mode
        pull_to = known.pull_to if pull_to is None else pull_to
        pull_ohms = known.pull_ohms if pull_ohms is None else pull_ohms
    elif mode is None:
        mode = "input"

    if mode not in _INPUT_E9_MODES:
        return violations
    if pull_ohms is None or pull_to is None:
        _err(f"RP2350 E9 requires external pull resistor on {mode} pin")
    elif pull_ohms <= 0:
        _err(f"Pull resistor must be > 0 ohm, got {pull_ohms}")
    elif pull_to == "GND":
        if pull_ohms > max_pd:
            _err(f"Pull-down {pull_ohms} ohm to GND exceeds RP2350 E9 limit of {max_pd} ohm")
    elif pull_to != "3V3_PICO":
        _err(f"External pull target must be '3V3_PICO' or 'GND', got {pull_to!r}")
    return violations


def _validate_estop_rails(rails: dict[str, Rail]) -> list[Violation]:
    violations: list[Violation] = []
    for switched, names, missing, wrong in (
        (True, _ESTOP_SWITCHED_RAILS, "Missing E-stop switched rail",
         "{} must have switched_by_estop=True"),
        (False, _PRE_ESTOP_RAILS, "Missing pre-E-stop rail",
         "{} must stay pre-E-stop (switched_by_estop=False)"),
    ):
        for name in sorted(names):
            if name not in rails:
                violations.append(Violation("estop_rail", name, missing))
            elif bool(rails[name].switched_by_estop) is not switched:
                violations.append(Violation("estop_rail", name, wrong.format(name)))
    return violations


_STS_BRIDGES = frozenset({"U_USBTTL", "U_TXDRV", "U_RXGATE", "U_ESD"})
_USB_DATA_REFS = frozenset({"J_USB", "U_ESD", "U_USBTTL"})
_USB_POWER_REFS = frozenset({"J_USB", "U_ESD", "U_USBTTL", "U_TXDRV", "U_RXGATE", "PWR_5V_USB"})
# Parts with no DC path between their own pins (PWR_* flags and C_* capacitors likewise).
_OPEN_REFS = _STS_BRIDGES | {
    "J_BATT", "J_STS_L", "J_STS_R", "J_STS_H", "J_STS_L2", "J_STS_R2", "J_ANT_L", "J_ANT_R",
    "J_SBC_PWR", "J_SBC_UART", "J_FOOT_L", "J_FOOT_R", "J_USB", "U_PICO2", "U_BNO085", "U_OR",
}
# Switches, regulators and the E-stop tether conduct between these pin pairs only.
_DC_PAIRS: dict[str, tuple[set[str], ...]] = {
    "K_ESTOP": ({"COM", "NO"},),
    "Q_RP": ({"D", "S"},),
    "Q_OR": ({"S", "D"},),
    "U_SBC_BUCK": ({"VIN", "PH"},),
    "U_ANT_BEC": ({"VIN", "SW"},),
    "J_ESTOP": ({"NC_IN", "NC_OUT"}, {"AUX_NO", "AUX_GND"}),
}
# Pins that may appear on one net only: pin -> (rule, home net).
_STS_HOMES = {
    "VCC": ("estop_netlist", "2S_SERVO"),
    "DATA": ("sts_bus_isolation", "STS_DATA"),
    "GND": ("estop_netlist", "GND"),
}
_HOME_PINS = {
    "K_ESTOP.COM": ("estop_netlist", "2S_PROTECTED"),
    "K_ESTOP.NO": ("estop_netlist", "2S_SERVO"),
    "K_ESTOP.COIL+": ("estop_coil", "ESTOP_COIL"),
    "K_ESTOP.COIL-": ("estop_coil", "GND"),
    "J_ESTOP.NC_IN": ("estop_coil", "ESTOP_LOOP_5V"),
    "J_ESTOP.NC_OUT": ("estop_coil", "ESTOP_COIL"),
    "J_ESTOP.AUX_NO": ("estop_coil", "ESTOP_SENSE"),
    "J_ESTOP.AUX_GND": ("estop_coil", "GND"),
    "J_ANT_L.VCC": ("estop_netlist", "5V_ANTENNA_BEC"),
    "J_ANT_R.VCC": ("estop_netlist", "5V_ANTENNA_BEC"),
}
# Polarity and pinout straps: rule -> {net: pins that must be on it}.
_STRAPS: dict[str, dict[str, tuple[str, ...]]] = {
    "pico_pinout": {
        "5V_SBC": ("D_VSYS.A",),
        "VSYS": ("D_VSYS.K", "U_PICO2.VSYS"),
        "3V3_PICO": ("U_BNO085.VCC",),
        "GND": ("U_BNO085.GND", "J_SBC_UART.GND"),
        "I2C_SDA": ("U_BNO085.SDA",),
        "I2C_SCL": ("U_BNO085.SCL",),
        "PICO_UART_TX": ("J_SBC_UART.UART_RX",),
        "PICO_UART_RX": ("J_SBC_UART.UART_TX",),
    },
    "reverse_polarity": {"5V_SBC": ("J_SBC_PWR.5V",), "GND": ("J_SBC_PWR.GND",)},
    "sts_bus_isolation": {
        "TNOW": ("U_USBTTL.TNOW", "U_TXDRV.OE", "U_RXGATE.OE_N"),
        "USB_TXD": ("U_USBTTL.TXD", "U_TXDRV.A"),
        "USB_RXD": ("U_USBTTL.RXD", "U_RXGATE.Y"),
    },
}


def _ref(pin: str) -> str:
    return pin.split(".", 1)[0]


def _series(a: str, b: str) -> bool:
    """True if DC can pass between two pins of one part; unknown refs count as jumpers."""
    ref = _ref(a)
    if ref in _DC_PAIRS:
        return {a.split(".", 1)[1], b.split(".", 1)[1]} in _DC_PAIRS[ref]
    return ref not in _OPEN_REFS and not ref.startswith(("PWR_", "C_"))


def _bridge(a: str, b: str) -> bool:
    """True if a signal can cross a part: USB-TTL bridge chips and any passive."""
    return _ref(a) in _STS_BRIDGES or _ref(a)[0] in "RCLDF"


def _reach(
    nets: dict[str, tuple[str, ...]],
    start: str,
    conducts: Callable[[str, str], bool],
    stop: frozenset[str] = frozenset({"GND"}),
    cut: str = "",
) -> set[str]:
    """Return nets reachable from ``start`` through parts, never crossing ``stop`` or ``cut``."""
    seen, todo = {start}, [start]
    while todo:
        for pin in nets.get(todo.pop(), ()):
            if _ref(pin) == cut:
                continue
            for name, pins in nets.items():
                if name in seen or name in stop:
                    continue
                # The same pin listed in two nets is a short between them.
                if any(q == pin or (_ref(q) == _ref(pin) and conducts(pin, q)) for q in pins):
                    seen.add(name)
                    todo.append(name)
    return seen


def _on(nets: dict[str, tuple[str, ...]], predicate: Callable[[str], bool]) -> set[str]:
    return {net for net, pins in nets.items() if any(predicate(p) for p in pins)}


def _require(
    nets: dict[str, tuple[str, ...]], rule: str, table: dict[str, tuple[str, ...]]
) -> list[Violation]:
    return [
        Violation(rule, net, f"{net} missing {missing}")
        for net, pins in table.items()
        if (missing := sorted(set(pins) - set(nets.get(net, ()))))
    ]


def _only(
    nets: dict[str, tuple[str, ...]], rule: str, net: str, allowed: set[str]
) -> list[Violation]:
    if (actual := set(nets.get(net, ()))) == allowed:
        return []
    msg = f"{net} must connect only {sorted(allowed)}, got {sorted(actual)}"
    return [Violation(rule, net, msg)]


def _joins(nets: dict[str, tuple[str, ...]], rule: str, ref: str, net: str) -> list[Violation]:
    """Check that the two-pin part ``ref`` sits between ``net`` and GND."""
    found = sorted(_on(nets, lambda p: _ref(p) == ref))
    if found == sorted((net, "GND")):
        return []
    return [Violation(rule, net, f"{ref} must join {net} to GND, got {found}")]


def _check_home_pins(nets: dict[str, tuple[str, ...]]) -> list[Violation]:
    violations: list[Violation] = []
    for net, pins in nets.items():
        for pin in pins:
            ref, name = pin.split(".", 1)
            home = _STS_HOMES.get(name) if ref.startswith("J_STS_") else _HOME_PINS.get(pin)
            if home and net != home[1]:
                msg = f"{pin} appears on forbidden net {net!r}"
                violations.append(Violation(home[0], net, msg))
    return violations


def _check_spare_headers() -> list[Violation]:
    """Unpopulated spare STS headers are still copper on the shared board: check BOARD_NETS."""
    violations: list[Violation] = []
    for ref in ("J_STS_L2", "J_STS_R2"):
        for name, (rule, home) in _STS_HOMES.items():
            pin = f"{ref}.{name}"
            found = sorted(n for n, pins in spec.BOARD_NETS.items() if pin in pins)
            if found != [home]:
                msg = f"{pin} must be wired to {home!r} only, got {found}"
                violations.append(Violation(rule, home, msg))
    return violations


def _check_estop_path(nets: dict[str, tuple[str, ...]]) -> list[Violation]:
    """(a) Servo power reaches the battery only through F_MAIN, Q_RP and the K_ESTOP contact."""
    violations = _require(nets, "estop_netlist", {
        "2S_BATT": ("J_BATT.1", "F_MAIN.1"),
        "2S_FUSED": ("F_MAIN.2",),
        "2S_PROTECTED": ("K_ESTOP.COM",),
        "2S_SERVO": ("K_ESTOP.NO", "F_ANT.1", "J_STS_L.VCC", "J_STS_R.VCC", "J_STS_H.VCC"),
        "2S_ANT_FUSED": ("F_ANT.2", "U_ANT_BEC.VIN"),
    })
    for ref in ("F_MAIN", "Q_RP", "K_ESTOP"):
        if "2S_BATT" in _reach(nets, "2S_SERVO", _series, cut=ref):
            msg = f"2S_SERVO reaches 2S_BATT around {ref}"
            violations.append(Violation("estop_netlist", "2S_SERVO", msg))
    return violations


def _check_antenna(nets: dict[str, tuple[str, ...]]) -> list[Violation]:
    """Antenna power comes only from its own BEC, downstream of the K_ESTOP contact."""
    rail = "5V_ANTENNA_BEC"
    violations = _require(nets, "estop_netlist", {rail: ("L_ANT.2", "J_ANT_L.VCC", "J_ANT_R.VCC")})
    # Cutting the BEC for the 5V_SBC check keeps its legitimate 2S input path out of the walk.
    for source, cut in (("2S_BATT", "K_ESTOP"), ("5V_SBC", "U_ANT_BEC")):
        if source in _reach(nets, rail, _series, cut=cut):
            msg = f"{rail} reaches {source} around {cut}"
            violations.append(Violation("estop_netlist", rail, msg))
    return violations


def _check_estop_coil(nets: dict[str, tuple[str, ...]]) -> list[Violation]:
    """(b) The coil is fed only by 5V_SBC -> F_COIL -> J_ESTOP, with D_K reverse-biased."""
    return [
        *_require(nets, "estop_coil", {
            "5V_SBC": ("F_COIL.1",),
            "GND": ("K_ESTOP.COIL-", "D_K.A", "J_ESTOP.AUX_GND"),
            "ESTOP_SENSE": ("J_ESTOP.AUX_NO",),
        }),
        *_only(nets, "estop_coil", "ESTOP_LOOP_5V", {"F_COIL.2", "J_ESTOP.NC_IN"}),
        *_only(nets, "estop_coil", "ESTOP_COIL", {"J_ESTOP.NC_OUT", "K_ESTOP.COIL+", "D_K.K"}),
    ]


def _check_pico_isolation(nets: dict[str, tuple[str, ...]]) -> list[Violation]:
    """(c) No Pico pin on any 2S, coil, relay, ORing or reverse-polarity net."""
    hot = _on(nets, lambda p: _ref(p) in ("K_ESTOP", "Q_RP", "Q_OR", "U_OR")) - {"GND"}
    hot |= {n for n in nets if n.startswith("2S_") or n in ("ESTOP_COIL", "ESTOP_LOOP_5V")}
    return [
        Violation("estop_pico_isolation", net, f"U_PICO2 pin on E-stop/2S power net {net!r}")
        for net in sorted(_on(nets, lambda p: _ref(p) == "U_PICO2") & hot)
    ]


def _check_sts_bus(nets: dict[str, tuple[str, ...]]) -> list[Violation]:
    """(d) The STS bus stays on the SBC's USB bridge: nothing leads to the Pico 2 or SBC UART."""
    rule = "sts_bus_isolation"
    violations = _joins(nets, rule, "R_TNOW", "TNOW")
    if "STS_DATA" not in nets:
        violations.append(Violation(rule, "STS_DATA", "Missing STS_DATA net"))
    else:
        violations += _require(nets, rule, {
            "STS_DATA": ("U_TXDRV.Y", "U_RXGATE.A", "J_STS_L.DATA", "J_STS_R.DATA",
                         "J_STS_H.DATA"),
        })
        stop = frozenset(spec.POWER_NETS)
        for net in sorted(_reach(nets, "STS_DATA", _bridge, stop=stop)):
            if any(_ref(p) in ("U_PICO2", "J_SBC_UART") for p in nets[net]):
                msg = f"STS_DATA reaches U_PICO2/J_SBC_UART via {net!r}"
                violations.append(Violation(rule, net, msg))
    for net in ("USB_DP", "USB_DM"):
        refs = {_ref(p) for p in nets.get(net, ())}
        if refs != _USB_DATA_REFS:
            msg = f"{net} must reach only {sorted(_USB_DATA_REFS)}, got {sorted(refs)}"
            violations.append(Violation(rule, net, msg))
    return violations


def _check_usb_power(nets: dict[str, tuple[str, ...]]) -> list[Violation]:
    """(e) USB power never touches a robot power rail."""
    robot = {n for n in nets if n.startswith("2S_")}
    robot |= {"5V_SBC", "5V_ANTENNA_BEC", "3V3_PICO", "VSYS"}
    return [
        *(
            Violation("usb_isolation", net, f"5V_USB has a conductive path to {net!r}")
            for net in sorted(_reach(nets, "5V_USB", _series) & robot)
        ),
        *(
            Violation("usb_isolation", "5V_USB", f"Non-USB pin {pin} on 5V_USB")
            for pin in nets.get("5V_USB", ())
            if _ref(pin) not in _USB_POWER_REFS and not _ref(pin).startswith("C_")
        ),
    ]


def _check_sbc_feed(sku: str, nets: dict[str, tuple[str, ...]]) -> list[Violation]:
    """(f) Both SKUs feed the SBC buck via F_SBC + ideal diode; only Edge fits the holdup bank."""
    rule = "edge_holdup"
    violations = _require(nets, rule, {
        "2S_BATT": ("F_SBC.1",),
        "2S_SBC_FUSED": ("F_SBC.2", "Q_OR.S", "U_OR.ANODE", "U_OR.EN"),
        "2S_SBC_HOLDUP": ("Q_OR.D", "U_OR.CATHODE", "U_SBC_BUCK.VIN"),
        "OR_GATE": ("U_OR.GATE", "Q_OR.G"),
        "GND": ("U_OR.GND",),
    })
    for net in sorted(_on(nets, lambda p: p == "U_SBC_BUCK.VIN")):
        for ref in ("F_SBC", "Q_OR"):
            if "2S_BATT" in _reach(nets, net, _series, cut=ref):
                msg = f"U_SBC_BUCK.VIN reaches 2S_BATT around {ref}"
                violations.append(Violation(rule, net, msg))
    if sku == "edge":
        return violations + _require(nets, rule, {
            "2S_SBC_HOLDUP": tuple(f"{ref}.1" for ref in spec.HOLDUP_REFS),
            "GND": tuple(f"{ref}.2" for ref in spec.HOLDUP_REFS),
        })
    return violations + [
        Violation(rule, net, f"Base must not populate holdup caps (found on {net!r})")
        for net in sorted(_on(nets, lambda p: _ref(p) in spec.HOLDUP_REFS))
    ]


def _check_reverse_polarity(nets: dict[str, tuple[str, ...]]) -> list[Violation]:
    """(g) Reverse-polarity FET orientation and gate network."""
    return [
        *_require(nets, "reverse_polarity", {
            "2S_FUSED": ("Q_RP.D",),
            "2S_PROTECTED": ("Q_RP.S", "D_ZRP.K"),
            "RP_GATE": ("Q_RP.G", "D_ZRP.A"),
        }),
        *_joins(nets, "reverse_polarity", "R_RPG", "RP_GATE"),
    ]


def _check_pico_pinout(
    nets: dict[str, tuple[str, ...]], pico_pins: dict[str, PinSpec]
) -> list[Violation]:
    """Pico 2 GPIOs land on their nets, and each E9 pull-up is a real resistor to 3V3_PICO."""
    violations: list[Violation] = []
    pulled = {_ref(p) for p in nets.get("3V3_PICO", ()) if p.startswith("R")}
    for key, pin in pico_pins.items():
        if pin.net in spec.ONBOARD_NETS:  # On-board-only nets never reach the carrier.
            continue
        gp = f"U_PICO2.GP{pin.gpio}"
        if gp not in nets.get(pin.net, ()):
            msg = f"{key} ({gp}) missing from net {pin.net!r}"
            violations.append(Violation("pico_pinout", pin.net, msg))
        needs_pull = pin.pull_ohms is not None and pin.pull_to == "3V3_PICO"
        if needs_pull and not pulled & {_ref(p) for p in nets.get(pin.net, ())}:
            msg = f"{key} ({gp}) has no pull-up resistor from {pin.net!r} to 3V3_PICO"
            violations.append(Violation("pico_pinout", pin.net, msg))
    return violations


def _validate_netlist_safety(
    sku: str,
    nets: dict[str, tuple[str, ...]],
    pico_pins: dict[str, PinSpec],
) -> list[Violation]:
    return [
        *_check_home_pins(nets),
        *_check_estop_path(nets),
        *_check_antenna(nets),
        *_check_estop_coil(nets),
        *_check_pico_isolation(nets),
        *_check_sts_bus(nets),
        *_check_usb_power(nets),
        *_check_sbc_feed(sku, nets),
        *_check_reverse_polarity(nets),
        *(v for rule, table in _STRAPS.items() for v in _require(nets, rule, table)),
        *_check_pico_pinout(nets, pico_pins),
    ]


def _check_rail_fuses(
    rails: dict[str, Rail], nets: dict[str, tuple[str, ...]]
) -> list[Violation]:
    """Every rail with fuse_a > 0 maps to an F_* part that is actually wired into the netlist."""
    placed = {_ref(p) for pins in nets.values() for p in pins}
    violations: list[Violation] = []
    for name, rail in rails.items():
        if rail.fuse_a <= 0:
            continue
        ref = _RAIL_FUSE_REF.get(name)
        if ref is None:
            msg = f"fuse_a={rail.fuse_a} A but no F_* part is mapped to this rail"
        elif ref not in placed:
            msg = f"fuse_a={rail.fuse_a} A but {ref} is not in the netlist"
        else:
            continue
        violations.append(Violation("fuse_part", name, msg))
    return violations


def _validate_rail_margins(sku: str, rails: dict[str, Rail]) -> list[Violation]:
    violations: list[Violation] = []

    def err(rule: str, where: str, msg: str) -> None:
        violations.append(Violation(rule, where, msg))

    for name, rail in rails.items():
        if rail.wire_awg not in AWG_ROUNDTRIP_OHM_PER_M:
            err("wire_awg", name, f"Unsupported wire gauge {rail.wire_awg} AWG")
            continue

        drop = wire_drop_v(rail)
        loaded_min = rail.min_v - drop
        nominal_loaded = rail.nominal_v - drop
        if loaded_min <= 0.0:
            err("wire_drop", name, f"Loaded min voltage {loaded_min:.3f} V <= 0 V "
                f"(drop {drop:.3f} V)")
        elif drop > MAX_WIRE_DROP_FRAC * rail.nominal_v or nominal_loaded < rail.min_v:
            err("wire_drop", name, f"Peak wire drop {drop:.3f} V pushes nominal loaded "
                f"{nominal_loaded:.3f} V below {rail.min_v:.2f} V min")

        if rail.upstream is not None:
            up = rails.get(rail.upstream)
            if up is None:
                err("rail_upstream", name, f"Unknown upstream rail {rail.upstream!r}")
            elif up.min_v < rail.min_v:
                err("rail_headroom", name, f"Upstream {up.name} min_v ({up.min_v} V) < "
                    f"{name} min_v ({rail.min_v} V)")
            elif (up.min_v - drop) < rail.min_v:
                err("rail_headroom", name, f"Upstream {up.name} min_v ({up.min_v} V) minus drop "
                    f"({drop:.3f} V) < {name} min_v ({rail.min_v} V)")
            elif (
                rail.nominal_v == up.nominal_v
                and up.wire_awg in AWG_ROUNDTRIP_OHM_PER_M
                and (up.min_v - wire_drop_v(up)) < rail.min_v
            ):
                err("rail_headroom", name,
                    f"Upstream {up.name} loaded min < {name} min_v ({rail.min_v} V)")

        if rail.load_cont_a >= rail.fuse_a:
            err("fuse_sizing", name,
                f"Continuous current {rail.load_cont_a} A >= fuse {rail.fuse_a} A")
        elif rail.fuse_a < MIN_FUSE_CONT_HEADROOM * rail.load_cont_a:
            err("fuse_sizing", name,
                f"Fuse {rail.fuse_a} A lacks 1.25x continuous margin over {rail.load_cont_a} A")
        if rail.load_peak_a > rail.fuse_a:
            err("fuse_sizing", name,
                f"Peak current {rail.load_peak_a} A exceeds fuse rating {rail.fuse_a} A")

    for parent_name, parent in rails.items():
        children = [r for r in rails.values() if r.upstream == parent_name]
        if not children:
            continue
        required_peak_a = sum(
            c.load_peak_a
            if c.nominal_v == parent.nominal_v
            else (c.nominal_v * c.load_peak_a) / (parent.min_v * EDGE_BUCK_EFFICIENCY)
            for c in children
        )
        if parent.load_peak_a < required_peak_a:
            err("rail_power_budget", parent_name,
                f"{parent_name} load_peak_a ({parent.load_peak_a:.2f} A) < downstream peak "
                f"demand ({required_peak_a:.2f} A) at {parent.min_v:.2f} V min")

    servo = rails.get("2S_SERVO")
    if servo is not None and servo.load_peak_a > spec.ESTOP_RELAY_MAX_A:
        err("estop_relay", "2S_SERVO", f"Peak current {servo.load_peak_a} A exceeds K_ESTOP "
            f"{spec.ESTOP_RELAY_MAX_A:g} A contact rating")

    if sku == "edge":
        if EDGE_HOLDUP_V2 < EDGE_BUCK_DROPOUT_V:
            err("edge_holdup", "2S_SBC_HOLDUP", f"Holdup floor {EDGE_HOLDUP_V2} V is below the "
                f"{EDGE_BUCK_DROPOUT_V} V buck dropout")
        hold_ms = _edge_holdup_metrics(rails)["holdup_ms_at_peak"]
        if hold_ms < EDGE_HOLDUP_TARGET_MS:
            err("edge_holdup", "2S_SBC_HOLDUP",
                f"Edge holdup time {hold_ms} ms < {EDGE_HOLDUP_TARGET_MS:.1f} ms target")
    return violations


def validate(
    sku: str,
    *,
    rails: dict[str, Rail] | None = None,
    nets: dict[str, tuple[str, ...]] | None = None,
    pico_pins: dict[str, PinSpec] | None = None,
) -> list[Violation]:
    """Run electrical, E-stop, STS isolation, RP2350 E9, and margin checks for a SKU."""
    _check_sku(sku)
    rails = spec.RAILS[sku] if rails is None else rails
    spare = _check_spare_headers() if nets is None else []
    nets = spec.NETS[sku] if nets is None else nets
    pico_pins = spec.PICO_PINS if pico_pins is None else pico_pins
    return [
        *_validate_estop_rails(rails),
        *spare,
        *_validate_netlist_safety(sku, nets, pico_pins),
        *(
            Violation(v.rule, f"{key}: {v.where}", v.msg)
            for key, pin in pico_pins.items()
            for v in check_pull_resistor(pin)
        ),
        *_check_rail_fuses(rails, nets),
        *_validate_rail_margins(sku, rails),
    ]
