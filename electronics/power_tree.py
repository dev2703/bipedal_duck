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
EDGE_HOLDUP_INSTALLED_UF = 2 * 3_300.0  # C_HOLDUP_1 + C_HOLDUP_2 (2x 3300 uF 16V low-ESR est.).
EDGE_HOLDUP_CAP_VALUE = "3300uF_16V"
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
    r_total = copper_roundtrip_ohm_per_m(rail.wire_awg) * rail.wire_len_m
    return rail.load_peak_a * r_total


def holdup_capacitance_uf(
    power_w: float,
    hold_time_s: float,
    v_start: float = EDGE_HOLDUP_V1,
    v_end: float = EDGE_HOLDUP_V2,
) -> float:
    """Compute required holdup capacitance in uF: C = 2 * P * t / (V1^2 - V2^2)."""
    if power_w <= 0.0 or hold_time_s <= 0.0:
        raise ValueError("power_w and hold_time_s must be positive")
    if v_start <= v_end or v_end < 0.0:
        raise ValueError(f"Invalid holdup voltage window: {v_start} V -> {v_end} V")
    c_farads = (2.0 * power_w * hold_time_s) / (v_start**2 - v_end**2)
    return c_farads * 1e6


def holdup_time_s(
    capacitance_uf: float,
    power_w: float,
    v_start: float = EDGE_HOLDUP_V1,
    v_end: float = EDGE_HOLDUP_V2,
) -> float:
    """Compute holdup time (s) provided by capacitance_uf at power_w from v_start to v_end."""
    if capacitance_uf < 0.0 or power_w <= 0.0:
        raise ValueError("capacitance_uf must be >= 0 and power_w > 0")
    if v_start <= v_end or v_end < 0.0:
        raise ValueError(f"Invalid holdup voltage window: {v_start} V -> {v_end} V")
    c_farads = capacitance_uf * 1e-6
    return 0.5 * c_farads * (v_start**2 - v_end**2) / power_w


def _edge_holdup_metrics(rails: dict[str, Rail]) -> dict[str, float]:
    sbc = rails["5V_SBC"]
    p_load_peak_w = sbc.nominal_v * sbc.load_peak_a
    p_buck_in_peak_w = p_load_peak_w / EDGE_BUCK_EFFICIENCY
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
    rail_summaries: dict[str, dict[str, Any]] = {}

    for name, rail in rails.items():
        r_per_m = copper_roundtrip_ohm_per_m(rail.wire_awg)
        r_total = r_per_m * rail.wire_len_m
        v_drop = rail.load_peak_a * r_total
        source_min_v = rail.min_v if rail.upstream is None else rails[rail.upstream].min_v
        v_min_loaded = rail.min_v - v_drop
        v_at_source_min_loaded = source_min_v - v_drop

        rail_summaries[name] = {
            "name": rail.name,
            "nominal_v": rail.nominal_v,
            "min_v": rail.min_v,
            "max_v": rail.max_v,
            "load_cont_a": rail.load_cont_a,
            "load_peak_a": rail.load_peak_a,
            "power_cont_w": round(rail.nominal_v * rail.load_cont_a, 3),
            "power_peak_w": round(rail.nominal_v * rail.load_peak_a, 3),
            "upstream": rail.upstream,
            "switched_by_estop": rail.switched_by_estop,
            "wire_awg": rail.wire_awg,
            "wire_len_m": rail.wire_len_m,
            "wire_ohm_roundtrip": round(r_total, 6),
            "wire_drop_v": round(v_drop, 4),
            "v_min_loaded": round(v_min_loaded, 4),
            "source_min_v": source_min_v,
            "v_at_source_min_loaded": round(v_at_source_min_loaded, 4),
            "fuse_a": rail.fuse_a,
            "fuse_margin_cont": round(rail.fuse_a / rail.load_cont_a, 3),
            "fuse_margin_peak": round(rail.fuse_a / rail.load_peak_a, 3),
            "notes": rail.notes,
        }

    batt = rail_summaries["2S_BATT"]
    if sku == "edge":
        holdup = _edge_holdup_metrics(rails)
    else:
        holdup = {
            "holdup_uF": 0.0,
            "holdup_bank_uF": 0.0,
            "holdup_ms_at_peak": 0.0,
            "holdup_input_power_peak_w": 0.0,
        }

    return {
        "sku": sku,
        "rails": rail_summaries,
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

    if isinstance(pin, PinSpec):
        where = f"GP{pin.gpio} ({pin.net})"
        eff_mode = pin.mode if mode is None else mode
        eff_pull_to = pin.pull_to if pull_to is None else pull_to
        eff_pull_ohms = pin.pull_ohms if pull_ohms is None else pull_ohms
    else:
        where = str(pin)
        spec_pin = spec.PICO_PINS.get(pin)
        if spec_pin is not None:
            eff_mode = spec_pin.mode if mode is None else mode
            eff_pull_to = spec_pin.pull_to if pull_to is None else pull_to
            eff_pull_ohms = spec_pin.pull_ohms if pull_ohms is None else pull_ohms
        else:
            eff_mode = "input" if mode is None else mode
            eff_pull_to = pull_to
            eff_pull_ohms = pull_ohms

    # Explicit pull-down or divider checks (used both directly and by unit tests).
    has_explicit_pd = False
    if pulldown_ohms is not None:
        has_explicit_pd = True
        if pulldown_ohms <= 0:
            violations.append(
                Violation(
                    "rp2350_e9",
                    where,
                    f"Pull-down resistance must be > 0, got {pulldown_ohms}",
                )
            )
        elif pulldown_ohms > max_pd:
            violations.append(
                Violation(
                    "rp2350_e9",
                    where,
                    f"Pull-down {pulldown_ohms} ohm exceeds RP2350 E9 limit of {max_pd} ohm",
                )
            )

    if divider_thevenin_ohms is not None:
        has_explicit_pd = True
        if divider_thevenin_ohms <= 0:
            violations.append(
                Violation(
                    "rp2350_e9",
                    where,
                    f"Divider Thevenin resistance must be > 0, got {divider_thevenin_ohms}",
                )
            )
        elif divider_thevenin_ohms > max_pd:
            violations.append(
                Violation(
                    "rp2350_e9",
                    where,
                    f"Divider Thevenin {divider_thevenin_ohms} ohm exceeds RP2350 E9 limit "
                    f"of {max_pd} ohm",
                )
            )

    if divider_r_top_ohms is not None or divider_r_bot_ohms is not None:
        has_explicit_pd = True
        if divider_r_top_ohms is None or divider_r_bot_ohms is None:
            violations.append(
                Violation(
                    "rp2350_e9",
                    where,
                    "Both divider_r_top_ohms and divider_r_bot_ohms must be provided together",
                )
            )
        elif divider_r_top_ohms <= 0 or divider_r_bot_ohms <= 0:
            violations.append(
                Violation("rp2350_e9", where, "Divider resistor values must be > 0 ohm")
            )
        else:
            r_th = (divider_r_top_ohms * divider_r_bot_ohms) / (
                divider_r_top_ohms + divider_r_bot_ohms
            )
            if r_th > max_pd:
                violations.append(
                    Violation(
                        "rp2350_e9",
                        where,
                        f"Divider Thevenin {r_th:.1f} ohm exceeds RP2350 E9 limit of {max_pd} ohm",
                    )
                )

    if has_explicit_pd:
        return violations

    if eff_mode in _INPUT_E9_MODES:
        if eff_pull_ohms is None or eff_pull_to is None:
            violations.append(
                Violation(
                    "rp2350_e9",
                    where,
                    f"RP2350 E9 requires external pull resistor on {eff_mode} pin",
                )
            )
            return violations

        if eff_pull_ohms <= 0:
            violations.append(
                Violation("rp2350_e9", where, f"Pull resistor must be > 0 ohm, got {eff_pull_ohms}")
            )
            return violations

        if eff_pull_to == "GND":
            if eff_pull_ohms > max_pd:
                violations.append(
                    Violation(
                        "rp2350_e9",
                        where,
                        f"Pull-down {eff_pull_ohms} ohm to GND exceeds RP2350 E9 limit "
                        f"of {max_pd} ohm",
                    )
                )
        elif eff_pull_to != "3V3_PICO":
            violations.append(
                Violation(
                    "rp2350_e9",
                    where,
                    f"External pull target must be '3V3_PICO' or 'GND', got {eff_pull_to!r}",
                )
            )

    return violations


def _validate_estop_rails(rails: dict[str, Rail]) -> list[Violation]:
    violations: list[Violation] = []
    for rail_name in sorted(_ESTOP_SWITCHED_RAILS):
        if rail_name not in rails:
            violations.append(Violation("estop_rail", rail_name, "Missing E-stop switched rail"))
        elif not rails[rail_name].switched_by_estop:
            violations.append(
                Violation(
                    "estop_rail",
                    rail_name,
                    f"{rail_name} must have switched_by_estop=True",
                )
            )

    for rail_name in sorted(_PRE_ESTOP_RAILS):
        if rail_name not in rails:
            violations.append(Violation("estop_rail", rail_name, "Missing pre-E-stop rail"))
        elif rails[rail_name].switched_by_estop:
            violations.append(
                Violation(
                    "estop_rail",
                    rail_name,
                    f"{rail_name} must stay pre-E-stop (switched_by_estop=False)",
                )
            )
    return violations


def _validate_netlist_safety(
    sku: str,
    nets: dict[str, tuple[str, ...]],
    pico_pins: dict[str, PinSpec],
) -> list[Violation]:
    violations: list[Violation] = []
    pico_gpio_nets = {p.net for p in pico_pins.values()}

    # 1. SW_ESTOP placement: strictly on 2S_PROTECTED and 2S_SERVO.
    allowed_sw_nets = {"2S_PROTECTED", "2S_SERVO"}
    sw_estop_nets_seen: set[str] = set()
    for net_name, pins in nets.items():
        pin_set = set(pins)
        has_sw_estop = any(p.startswith("SW_ESTOP.") for p in pin_set)
        if has_sw_estop:
            sw_estop_nets_seen.add(net_name)
            if net_name not in allowed_sw_nets:
                violations.append(
                    Violation(
                        "estop_netlist",
                        net_name,
                        f"SW_ESTOP appears on forbidden net {net_name!r}",
                    )
                )

    for required_net in sorted(allowed_sw_nets):
        if required_net not in sw_estop_nets_seen:
            violations.append(
                Violation(
                    "estop_netlist",
                    required_net,
                    f"SW_ESTOP missing from required 2S E-stop net {required_net!r}",
                )
            )

    # 2. No Pico GPIO net connects to SW_ESTOP, 2S_SERVO, or 2S_PROTECTED.
    servo_power_pins = {"SW_ESTOP.1", "SW_ESTOP.2", "J_STS_BUS.VCC", "U_ANT_BEC.VIN"}
    for net_name, pins in nets.items():
        pin_set = set(pins)
        has_pico_gpio = any(p.startswith("U_PICO2.GP") for p in pin_set)
        if net_name in pico_gpio_nets or has_pico_gpio:
            forbidden = pin_set & servo_power_pins
            if forbidden or net_name in allowed_sw_nets:
                violations.append(
                    Violation(
                        "estop_pico_isolation",
                        net_name,
                        f"Pico GPIO net {net_name!r} touches E-stop/2S servo power: "
                        f"{sorted(forbidden) or net_name}",
                    )
                )

    # 3. STS_DATA isolation: strictly U_USBTTL.DATA and J_STS_BUS.DATA, never U_PICO2.
    sts_expected = {"U_USBTTL.DATA", "J_STS_BUS.DATA"}
    if "STS_DATA" not in nets:
        violations.append(Violation("sts_bus_isolation", "STS_DATA", "Missing STS_DATA net"))
    else:
        sts_actual = set(nets["STS_DATA"])
        if sts_actual != sts_expected:
            violations.append(
                Violation(
                    "sts_bus_isolation",
                    "STS_DATA",
                    f"STS_DATA must connect only {sorted(sts_expected)}, got {sorted(sts_actual)}",
                )
            )
    for net_name, pins in nets.items():
        pin_set = set(pins)
        if any(p.startswith("U_PICO2.") for p in pin_set) and (
            "J_STS_BUS.DATA" in pin_set or "U_USBTTL.DATA" in pin_set
        ):
            violations.append(
                Violation(
                    "sts_bus_isolation",
                    net_name,
                    f"U_PICO2 shares net {net_name!r} with STS3215 half-duplex DATA",
                )
            )

    # 4. Edge SKU holdup caps isolated behind F_SBC + D_SBC_OR on 2S_SBC_HOLDUP / GND.
    if sku == "edge":
        isolated_pins = ("C_HOLDUP_1.1", "C_HOLDUP_2.1", "U_SBC_BUCK.VIN")
        for forbidden_net in ("2S_BATT", "2S_SERVO"):
            direct = [p for p in isolated_pins if p in nets.get(forbidden_net, ())]
            if direct:
                violations.append(
                    Violation(
                        "edge_holdup",
                        forbidden_net,
                        f"Holdup/SBC feed pins {direct} must not connect directly to "
                        f"{forbidden_net}; route through F_SBC and D_SBC_OR",
                    )
                )
        if "F_SBC.1" not in nets.get("2S_BATT", ()):
            violations.append(
                Violation("edge_holdup", "2S_BATT", "F_SBC.1 missing from Edge 2S_BATT net")
            )
        fused_pins = set(nets.get("2S_SBC_FUSED", ()))
        if not {"F_SBC.2", "D_SBC_OR.A"} <= fused_pins:
            violations.append(
                Violation(
                    "edge_holdup",
                    "2S_SBC_FUSED",
                    "Edge 2S_SBC_FUSED must connect F_SBC.2 and D_SBC_OR.A",
                )
            )
        holdup_pins = set(nets.get("2S_SBC_HOLDUP", ()))
        required_holdup = {"D_SBC_OR.K", *isolated_pins}
        missing_holdup = sorted(required_holdup - holdup_pins)
        if missing_holdup:
            violations.append(
                Violation(
                    "edge_holdup",
                    "2S_SBC_HOLDUP",
                    f"Edge 2S_SBC_HOLDUP missing {missing_holdup}",
                )
            )
        for cap in ("C_HOLDUP_1", "C_HOLDUP_2"):
            if f"{cap}.2" not in nets.get("GND", ()):
                violations.append(
                    Violation("edge_holdup", "GND", f"{cap}.2 missing from Edge GND net")
                )

    # 5. Pico 2 pinout-to-netlist consistency.
    for pin_key, pin in pico_pins.items():
        expected_pin = f"U_PICO2.GP{pin.gpio}"
        if pin.net not in nets or expected_pin not in nets[pin.net]:
            violations.append(
                Violation(
                    "pico_pinout",
                    pin.net,
                    f"{pin_key} ({expected_pin}) missing from net {pin.net!r}",
                )
            )

    return violations


def _validate_rail_margins(sku: str, rails: dict[str, Rail]) -> list[Violation]:
    violations: list[Violation] = []
    for name, rail in rails.items():
        if rail.wire_awg not in AWG_ROUNDTRIP_OHM_PER_M:
            violations.append(
                Violation("wire_awg", name, f"Unsupported wire gauge {rail.wire_awg} AWG")
            )
            continue

        drop = wire_drop_v(rail)
        loaded_min = rail.min_v - drop
        nominal_loaded = rail.nominal_v - drop
        if loaded_min <= 0.0:
            violations.append(
                Violation(
                    "wire_drop",
                    name,
                    f"Loaded min voltage {loaded_min:.3f} V <= 0 V (drop {drop:.3f} V)",
                )
            )
        elif drop > MAX_WIRE_DROP_FRAC * rail.nominal_v or nominal_loaded < rail.min_v:
            violations.append(
                Violation(
                    "wire_drop",
                    name,
                    f"Peak wire drop {drop:.3f} V pushes nominal loaded {nominal_loaded:.3f} V "
                    f"below {rail.min_v:.2f} V min",
                )
            )

        if rail.upstream is not None:
            if rail.upstream not in rails:
                violations.append(
                    Violation("rail_upstream", name, f"Unknown upstream rail {rail.upstream!r}")
                )
            else:
                up = rails[rail.upstream]
                if up.min_v < rail.min_v:
                    violations.append(
                        Violation(
                            "rail_headroom",
                            name,
                            f"Upstream {up.name} min_v ({up.min_v} V) < "
                            f"{name} min_v ({rail.min_v} V)",
                        )
                    )
                elif (up.min_v - drop) < rail.min_v:
                    violations.append(
                        Violation(
                            "rail_headroom",
                            name,
                            f"Upstream {up.name} min_v ({up.min_v} V) minus drop ({drop:.3f} V) "
                            f"< {name} min_v ({rail.min_v} V)",
                        )
                    )
                elif (
                    rail.nominal_v == up.nominal_v
                    and up.wire_awg in AWG_ROUNDTRIP_OHM_PER_M
                    and (up.min_v - wire_drop_v(up)) < rail.min_v
                ):
                    violations.append(
                        Violation(
                            "rail_headroom",
                            name,
                            f"Upstream {up.name} loaded min < {name} min_v ({rail.min_v} V)",
                        )
                    )

        if rail.load_cont_a >= rail.fuse_a:
            violations.append(
                Violation(
                    "fuse_sizing",
                    name,
                    f"Continuous current {rail.load_cont_a} A >= fuse {rail.fuse_a} A",
                )
            )
        elif rail.fuse_a < MIN_FUSE_CONT_HEADROOM * rail.load_cont_a:
            violations.append(
                Violation(
                    "fuse_sizing",
                    name,
                    f"Fuse {rail.fuse_a} A lacks 1.25x continuous margin over {rail.load_cont_a} A",
                )
            )

        if rail.load_peak_a > rail.fuse_a:
            violations.append(
                Violation(
                    "fuse_sizing",
                    name,
                    f"Peak current {rail.load_peak_a} A exceeds fuse rating {rail.fuse_a} A",
                )
            )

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
            violations.append(
                Violation(
                    "rail_power_budget",
                    parent_name,
                    f"{parent_name} load_peak_a ({parent.load_peak_a:.2f} A) < "
                    f"downstream peak demand ({required_peak_a:.2f} A) at {parent.min_v:.2f} V min",
                )
            )

    if sku == "edge":
        metrics = _edge_holdup_metrics(rails)
        if metrics["holdup_ms_at_peak"] < EDGE_HOLDUP_TARGET_MS:
            violations.append(
                Violation(
                    "edge_holdup",
                    "2S_SBC_HOLDUP",
                    f"Edge holdup time {metrics['holdup_ms_at_peak']} ms < "
                    f"{EDGE_HOLDUP_TARGET_MS:.1f} ms target",
                )
            )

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
    eff_rails = spec.RAILS[sku] if rails is None else rails
    eff_nets = spec.NETS[sku] if nets is None else nets
    eff_pins = spec.PICO_PINS if pico_pins is None else pico_pins

    violations: list[Violation] = []
    violations.extend(_validate_estop_rails(eff_rails))
    violations.extend(_validate_netlist_safety(sku, eff_nets, eff_pins))
    for pin_key, pin_spec in eff_pins.items():
        for v in check_pull_resistor(pin_spec):
            violations.append(Violation(v.rule, f"{pin_key}: {v.where}", v.msg))
    violations.extend(_validate_rail_margins(sku, eff_rails))
    return violations
