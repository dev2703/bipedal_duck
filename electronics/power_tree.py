"""Power budget, wire-drop, fuse sizing, Edge holdup, and safety/E9 validation (Slice 4)."""

from __future__ import annotations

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
EDGE_HOLDUP_V1 = 6.6
EDGE_HOLDUP_V2 = 5.5
EDGE_HOLDUP_TARGET_MS = 1.5  # Servo-inrush sag holdup window (est.).
EDGE_HOLDUP_TARGET_S = EDGE_HOLDUP_TARGET_MS / 1000.0
EDGE_BUCK_EFFICIENCY = 0.90
EDGE_HOLDUP_CAP_UF = 3_300.0  # Single 3300 uF 16V low-ESR radial electrolytic cap (est.).
EDGE_HOLDUP_CAP_COUNT = 2  # C_HOLDUP_1 + C_HOLDUP_2 in parallel.
EDGE_HOLDUP_INSTALLED_UF = EDGE_HOLDUP_CAP_COUNT * EDGE_HOLDUP_CAP_UF
EDGE_HOLDUP_CAP_VALUE = f"{int(EDGE_HOLDUP_CAP_UF)}uF_16V"
EDGE_HOLDUP_FOOTPRINT = "Capacitor_THT:CP_Radial_D12.5mm_P5.00mm"

_ESTOP_SWITCHED_RAILS = frozenset({"2S_SERVO", "5V_ANTENNA_BEC"})
_PRE_ESTOP_RAILS = frozenset({"2S_BATT", "5V_SBC", "3V3_PICO"})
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
    req_uf = holdup_capacitance_uf(p_buck_in_peak_w, EDGE_HOLDUP_TARGET_S)
    achieved_s = holdup_time_s(EDGE_HOLDUP_INSTALLED_UF, p_buck_in_peak_w)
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


def _validate_netlist_safety(
    sku: str,
    nets: dict[str, tuple[str, ...]],
    pico_pins: dict[str, PinSpec],
) -> list[Violation]:
    violations: list[Violation] = []

    def err(rule: str, where: str, msg: str) -> None:
        violations.append(Violation(rule, where, msg))

    # 1. SW_ESTOP placement: strictly on 2S_PROTECTED and 2S_SERVO.
    allowed_sw_nets = {"2S_PROTECTED", "2S_SERVO"}
    sw_nets = [n for n, pins in nets.items() if any(p.startswith("SW_ESTOP.") for p in pins)]
    for net in sw_nets:
        if net not in allowed_sw_nets:
            err("estop_netlist", net, f"SW_ESTOP appears on forbidden net {net!r}")
    for net in sorted(allowed_sw_nets - set(sw_nets)):
        err("estop_netlist", net, f"SW_ESTOP missing from required 2S E-stop net {net!r}")

    # 2. No Pico GPIO net connects to SW_ESTOP, 2S_SERVO, or 2S_PROTECTED.
    pico_gpio_nets = {p.net for p in pico_pins.values()}
    servo_power_pins = {"SW_ESTOP.1", "SW_ESTOP.2", "J_STS_BUS.VCC", "U_ANT_BEC.VIN"}
    for net, pins in nets.items():
        if net in pico_gpio_nets or any(p.startswith("U_PICO2.GP") for p in pins):
            forbidden = set(pins) & servo_power_pins
            if forbidden or net in allowed_sw_nets:
                err(
                    "estop_pico_isolation",
                    net,
                    f"Pico GPIO net {net!r} touches E-stop/2S servo power: "
                    f"{sorted(forbidden) or net}",
                )

    # 3. STS_DATA isolation: strictly U_USBTTL.DATA and J_STS_BUS.DATA, never U_PICO2.
    sts_expected = {"U_USBTTL.DATA", "J_STS_BUS.DATA"}
    if "STS_DATA" not in nets:
        err("sts_bus_isolation", "STS_DATA", "Missing STS_DATA net")
    elif (actual := set(nets["STS_DATA"])) != sts_expected:
        err(
            "sts_bus_isolation",
            "STS_DATA",
            f"STS_DATA must connect only {sorted(sts_expected)}, got {sorted(actual)}",
        )
    for net, pins in nets.items():
        if any(p.startswith("U_PICO2.") for p in pins) and sts_expected & set(pins):
            msg = f"U_PICO2 shares net {net!r} with STS3215 half-duplex DATA"
            err("sts_bus_isolation", net, msg)

    # 4. Edge SKU holdup caps isolated behind F_SBC + D_SBC_OR on 2S_SBC_HOLDUP / GND.
    if sku == "edge":
        isolated = ("C_HOLDUP_1.1", "C_HOLDUP_2.1", "U_SBC_BUCK.VIN")
        for net in ("2S_BATT", "2S_SERVO"):
            if direct := [p for p in isolated if p in nets.get(net, ())]:
                err(
                    "edge_holdup",
                    net,
                    f"Holdup/SBC feed pins {direct} must not connect directly to {net}; "
                    "route through F_SBC and D_SBC_OR",
                )
        for net, required, msg in (
            ("2S_BATT", {"F_SBC.1"}, "F_SBC.1 missing from Edge 2S_BATT net"),
            ("2S_SBC_FUSED", {"F_SBC.2", "D_SBC_OR.A"},
             "Edge 2S_SBC_FUSED must connect F_SBC.2 and D_SBC_OR.A"),
            ("2S_SBC_HOLDUP", {"D_SBC_OR.K", *isolated}, "Edge 2S_SBC_HOLDUP missing {}"),
            ("GND", {"C_HOLDUP_1.2"}, "C_HOLDUP_1.2 missing from Edge GND net"),
            ("GND", {"C_HOLDUP_2.2"}, "C_HOLDUP_2.2 missing from Edge GND net"),
        ):
            if missing := sorted(required - set(nets.get(net, ()))):
                err("edge_holdup", net, msg.format(missing))

    # 5. Pico 2 pinout-to-netlist consistency.
    for key, pin in pico_pins.items():
        gp = f"U_PICO2.GP{pin.gpio}"
        if gp not in nets.get(pin.net, ()):
            err("pico_pinout", pin.net, f"{key} ({gp}) missing from net {pin.net!r}")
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

    if sku == "edge":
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
    nets = spec.NETS[sku] if nets is None else nets
    pico_pins = spec.PICO_PINS if pico_pins is None else pico_pins
    return [
        *_validate_estop_rails(rails),
        *_validate_netlist_safety(sku, nets, pico_pins),
        *(
            Violation(v.rule, f"{key}: {v.where}", v.msg)
            for key, pin in pico_pins.items()
            for v in check_pull_resistor(pin)
        ),
        *_validate_rail_margins(sku, rails),
    ]
