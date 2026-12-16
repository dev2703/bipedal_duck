# SPDX-License-Identifier: Apache-2.0
"""Electronics suite: S-expressions, spec, power tree, KiCad/JLCPCB outputs, ERC, SysID, CLI."""

import csv
import io
import re
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from electronics import kicad_gen, power_tree, spec, sysid_fit
from electronics.sexpr import (
    Quoted,
    det_uuid,
    find_child,
    find_children,
    format_sexpr,
    parse_sexpr,
    quote_str,
)
from electronics.spec import SYSID_CSV_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
KICAD_DIR = ROOT / "electronics" / "kicad"
SKUS = spec.SKUS
SPDX = "SPDX-License-Identifier: CERN-OHL-P-2.0"
HOLD_REFS = tuple(f"C_HOLD_{i}" for i in range(1, 8))
SPARE_STS = frozenset({"J_STS_L2", "J_STS_R2"})
JLCPCB_HEADER = ["Comment", "Designator", "Footprint", "LCSC Part #"]


def _rules(violations) -> set[tuple[str, str]]:
    return {(v.rule, v.where) for v in violations}


def _with_rail(sku: str, name: str, **changes) -> dict:
    return {**spec.RAILS[sku], name: spec.RAILS[sku][name]._replace(**changes)}


def _with_net(sku: str, name: str, pins: tuple[str, ...]) -> dict:
    return {**spec.NETS[sku], name: pins}


def _rewire(sku: str, *, drop=(), add=()) -> dict[str, tuple[str, ...]]:
    """``NETS[sku]`` with ``(net, pin)`` pairs removed (must exist) and then added."""
    nets = {name: list(pins) for name, pins in spec.NETS[sku].items()}
    for net, pin in drop:
        nets[net].remove(pin)
    for net, pin in add:
        nets[net].append(pin)
    return {name: tuple(pins) for name, pins in nets.items()}


def _populated_smt(sku: str) -> dict[str, spec.PartMeta]:
    return {
        ref: p for ref, p in spec.PARTS[sku].items() if ref not in spec.DNP[sku] and p.asm == "smt"
    }


# -- electronics.sexpr ---------------------------------------------------------------
def test_quote_str_escapes_backslash_then_quote() -> None:
    assert quote_str('a"b\\c') == '"a\\"b\\\\c"'
    assert quote_str("") == '""'


def test_sexpr_round_trip_with_escapes_and_wrapping() -> None:
    tricky = 'say "hi" \\ C:\\dir (x)'
    pins = [["pin", quote_str(f"P {i}"), ["uuid", quote_str("u" * 36)]] for i in range(4)]
    tree = ["kicad_sch", ["version", 20231120], ["title", quote_str(tricky)],
            ["at", 1.27, -2.54, 0], ["empty", quote_str("")], *pins]
    text = format_sexpr(tree)
    assert "\n  (pin" in text  # over-long children wrap onto indented lines
    assert parse_sexpr(text) == [
        "kicad_sch", ["version", "20231120"], ["title", tricky], ["at", "1.27", "-2.54", "0"],
        ["empty", ""], *(["pin", f"P {i}", ["uuid", "u" * 36]] for i in range(4)),
    ]
    assert format_sexpr(["a", ["b", 1]]) == "(a (b 1))"  # short trees stay on one line


def test_parse_sexpr_reads_committed_schematic() -> None:
    root = parse_sexpr((KICAD_DIR / kicad_gen.SCH_NAME).read_text())
    assert root[0] == "kicad_sch"
    assert ["version", str(kicad_gen.KICAD_SCH_VERSION)] in root


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "single root"),
        (" \n\t", "single root"),
        ("atom", "single root"),
        ("(a) (b)", "single root"),
        ("(a (b)", "Unclosed"),
        ("((a)", "Unclosed"),
        ("(a))", "Unbalanced"),
        (")(a", "Unbalanced"),
        ('(a "b)', "Unterminated"),
    ],
)
def test_parse_sexpr_rejects_malformed(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_sexpr(text)


@pytest.mark.parametrize("atom", ["two words", 'a"b', "", "(x)"])
def test_format_sexpr_rejects_unquoted_strings(atom: str) -> None:
    with pytest.raises(ValueError, match="missing quote_str"):
        format_sexpr(["prop", atom])


def test_quoted_atoms_round_trip_losslessly() -> None:
    text = '(a "" "x y" "1" "F.Cu" 1 F.Cu "q\\"b\\\\")'
    tree = parse_sexpr(text)
    assert tree == ["a", "", "x y", "1", "F.Cu", "1", "F.Cu", 'q"b\\']
    assert [isinstance(x, Quoted) for x in tree] == [False, *[True] * 4, False, False, True]
    assert all(type(x) is str for x in (tree[0], tree[5], tree[6]))  # bare atoms stay bare
    assert format_sexpr(tree) == text  # "1" and 1, "F.Cu" and F.Cu keep their quoting


@pytest.mark.parametrize("name", [kicad_gen.SCH_NAME, "base.net", "edge.net"])
def test_committed_kicad_files_round_trip_byte_identically(name: str) -> None:
    text = (KICAD_DIR / name).read_text()
    assert format_sexpr(parse_sexpr(text)) + "\n" == text


def test_find_child_and_children_match_direct_tagged_nodes_only() -> None:
    tree = ["a", "b", [], ["b", 1], ["c", ["b", 3]], ["b", 2]]
    assert find_children(tree, "b") == [["b", 1], ["b", 2]]  # skips the bare atom and nested
    assert find_child(tree, "b") == ["b", 1]
    assert find_child(tree, "c") == ["c", ["b", 3]]
    assert find_child(tree, "z") is None
    assert find_children(tree, "z") == []


def test_det_uuid_is_stable_uuid5_and_used_in_schematic() -> None:
    key = "sheet"
    expected = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"bipedal_duck.kicad.{key}"))
    assert det_uuid(key) == expected
    assert uuid.UUID(det_uuid(key)).version == 5
    assert det_uuid("sym.J_BATT") != det_uuid("sym.J_USB")
    text = (KICAD_DIR / kicad_gen.SCH_NAME).read_text()
    assert f'(uuid "{expected}")' in text
    assert f'(uuid "{det_uuid("sym.K_ESTOP")}")' in text


# -- electronics.spec ----------------------------------------------------------------
def test_board_nets_cover_every_catalog_pin_exactly_once() -> None:
    members = [p for pins in spec.BOARD_NETS.values() for p in pins]
    assert len(members) == len(set(members))
    for sku in SKUS:
        catalog = {f"{ref}.{pin.name}" for ref, p in spec.PARTS[sku].items() for pin in p.pins}
        assert catalog == {m for m in members if not m.startswith("PWR_")}, sku
    assert spec.PARTS["base"].keys() == spec.PARTS["edge"].keys()  # one board, two populations
    assert spec.POWER_NETS == tuple(
        n for n, pins in spec.BOARD_NETS.items() if any(p.startswith("PWR_") for p in pins)
    )


def test_onboard_nets_stay_off_the_carrier() -> None:
    assert frozenset({"FAULT_LED"}) == spec.ONBOARD_NETS
    assert spec.PICO_PINS["fault_led"].net in spec.ONBOARD_NETS
    assert not spec.ONBOARD_NETS & spec.BOARD_NETS.keys()
    assert not any("GP25" in p for pins in spec.BOARD_NETS.values() for p in pins)


def test_dnp_sets() -> None:
    assert spec.DNP == {"base": frozenset(HOLD_REFS) | SPARE_STS, "edge": SPARE_STS}
    for sku in SKUS:
        assert spec.DNP[sku] == {r for r, p in spec.PARTS[sku].items() if sku in p.dnp_skus}


@pytest.mark.parametrize("sku", SKUS)
def test_nets_are_board_nets_minus_dnp(sku: str) -> None:
    assert spec.NETS[sku] == {
        net: tuple(p for p in pins if p.split(".")[0] not in spec.DNP[sku])
        for net, pins in spec.BOARD_NETS.items()
    }
    refs = {p.split(".")[0] for pins in spec.NETS[sku].values() for p in pins}
    assert not refs & spec.DNP[sku]
    holdup = {p for p in spec.NETS[sku]["2S_SBC_HOLDUP"] if p.startswith("C_HOLD_")}
    assert holdup == ({f"{r}.1" for r in HOLD_REFS} if sku == "edge" else set())


def test_rails_fuses_and_relay_coil_draw() -> None:
    assert (spec.ESTOP_COIL_A, spec.ESTOP_RELAY_MAX_A) == (0.180, 30.0)  # HF161F/05-HT
    base, edge = spec.RAILS["base"]["5V_SBC"], spec.RAILS["edge"]["5V_SBC"]
    assert (base.fuse_a, edge.fuse_a) == (3.0, 7.0)
    # SBC load + the K_ESTOP coil hanging off the same buck.
    assert (base.load_cont_a, base.load_peak_a) == pytest.approx((0.60 + 0.180, 1.20 + 0.180))
    assert (edge.load_cont_a, edge.load_peak_a) == pytest.approx((2.20 + 0.180, 4.50 + 0.180))
    for sku in SKUS:
        servo, ant = spec.RAILS[sku]["2S_SERVO"], spec.RAILS[sku]["5V_ANTENNA_BEC"]
        assert (servo.load_cont_a, servo.load_peak_a) == (9.60, 16.70)
        assert servo.load_peak_a <= spec.ESTOP_RELAY_MAX_A
        assert (ant.upstream, ant.switched_by_estop) == ("2S_SERVO", True)
        rails, parts = spec.RAILS[sku], spec.PARTS[sku]
        assert rails["5V_ANTENNA_BEC"].fuse_a == 3.0
        assert parts["F_ANT"].value == "3A"
        assert parts["F_SBC"].value == f"{rails['5V_SBC'].fuse_a:g}A"
        assert parts["F_SBC"].mpn == f"0451{int(rails['5V_SBC'].fuse_a):03d}.MRL"
        assert parts["F_MAIN"].value == f"{rails['2S_BATT'].fuse_a:g}A"


def test_holdup_bank_is_7x1000uF_on_edge_only() -> None:
    assert (spec.HOLDUP_CAP_COUNT, spec.HOLDUP_CAP_UF) == (7, 1000.0)
    assert spec.HOLDUP_REFS == HOLD_REFS
    assert power_tree.EDGE_HOLDUP_INSTALLED_UF == 7000.0
    for ref in HOLD_REFS:
        part = spec.PARTS["edge"][ref]
        assert (part.value, part.dnp_skus) == ("1000uF_16V", frozenset({"base"}))
    edge, base = power_tree.budget("edge"), power_tree.budget("base")
    assert edge["holdup_bank_uF"] == 7000.0
    assert edge["holdup_ms_at_peak"] >= power_tree.EDGE_HOLDUP_TARGET_MS == 1.5
    assert base["holdup_bank_uF"] == base["holdup_ms_at_peak"] == 0.0


@pytest.mark.parametrize("sku", SKUS)
def test_populated_smt_parts_have_lcsc_c_numbers(sku: str) -> None:
    smt = _populated_smt(sku)
    assert len(smt) > 40
    bad = {ref: p.lcsc for ref, p in smt.items() if not re.fullmatch(r"C\d+", p.lcsc)}
    assert not bad
    assert {p.asm for p in spec.PARTS[sku].values()} == {"smt", "tht", "kit"}


@pytest.mark.parametrize("lcsc", ["", "123", "C12a", "c123", " C123", "C"])
def test_smt_part_without_lcsc_c_number_fails_loudly(lcsc: str) -> None:
    with pytest.raises(ValueError, match="U_FAKE: SMT part needs an LCSC C-number"):
        spec._part("U_FAKE", "X", "", lcsc, "Pkg:X", "synthetic", spec._TWO_PIN)
    # Hand-fitted THT/kit parts are not assembled by JLCPCB and may omit the code.
    assert spec._part("J_FAKE", "X", "", lcsc, "Pkg:X", "synthetic", spec._TWO_PIN, "tht")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"asm": "bga"}, "asm must be smt, tht or kit"),
        ({"asm": "flag"}, "asm must be smt, tht or kit"),  # only POWER_FLAGS bypass _part
        ({"pins": spec._pins(passive="1=1 1=2")}, "duplicate pin name"),
        ({"pins": spec._pins(passive="1=1 2=1")}, "duplicate pad"),
        ({"pins": spec._pins(passive="1=1,2 2=2")}, "duplicate pad"),
    ],
)
def test_part_rejects_bad_asm_and_duplicate_pins(kwargs: dict, match: str) -> None:
    args = {"pins": spec._TWO_PIN, "asm": "smt", **kwargs}
    with pytest.raises(ValueError, match=f"U_FAKE: {match}"):
        spec._part("U_FAKE", "X", "", "C1", "Pkg:X", "synthetic", **args)


def test_board_parts_merge_sku_values_on_one_footprint() -> None:
    assert spec.BOARD_PARTS.keys() == spec.PARTS["base"].keys()
    assert not {"D_SBC_OR", "J_ESTOP_AUX"} & spec.BOARD_PARTS.keys()  # replaced, not kept
    assert spec.BOARD_PARTS["F_SBC"].value == "3A/7A"
    assert spec.BOARD_PARTS["F_MAIN"].value == "20A/25A"
    assert spec.BOARD_PARTS["C_HOLD_1"].value == "1000uF_16V"  # identical values collapse
    copper = ("footprint", "pins", "asm", "jlc_rot", "dnp_skus")
    for ref, part in spec.BOARD_PARTS.items():
        values = dict.fromkeys(spec.PARTS[sku][ref].value for sku in SKUS)
        assert part.value == "/".join(values), ref
        for sku in SKUS:
            sku_part = spec.PARTS[sku][ref]
            assert [getattr(part, f) for f in copper] == [getattr(sku_part, f) for f in copper]


def test_power_flags_drive_each_power_net_once() -> None:
    flags = {p.split(".")[0] for pins in spec.BOARD_NETS.values() for p in pins
             if p.startswith("PWR_")}
    assert spec.POWER_FLAGS.keys() == flags
    assert not flags & spec.BOARD_PARTS.keys()
    for flag in spec.POWER_FLAGS.values():
        assert (flag.asm, flag.value, flag.lcsc) == ("flag", "PWR_FLAG", "")
        assert flag.pins == (spec.Pin("1", ("1",), "power_out"),)
    homes = [net for net, pins in spec.BOARD_NETS.items() for p in pins if p.startswith("PWR_")]
    assert sorted(homes) == sorted(spec.POWER_NETS)  # one flag per power net
    assert spec.PIN_MAP["PWR_GND.1"] == ("PWR_GND", spec.POWER_FLAGS["PWR_GND"].pins[0])


def test_pad_nets_cover_every_physical_pad_once() -> None:
    pads = {f"{ref}.{pad}" for ref, p in spec.BOARD_PARTS.items() for pin in p.pins
            for pad in pin.pads}
    assert spec.PAD_NETS.keys() == pads
    assert not any(k.startswith("PWR_") for k in spec.PAD_NETS)
    assert [spec.PAD_NETS[f"J_ESTOP.{i}"] for i in range(1, 5)] == [
        "ESTOP_LOOP_5V", "ESTOP_COIL", "ESTOP_SENSE", "GND",
    ]
    assert {spec.PAD_NETS[f"J_SBC_PWR.{i}"] for i in (1, 2)} == {"5V_SBC"}
    assert {spec.PAD_NETS[f"J_SBC_PWR.{i}"] for i in (3, 4)} == {"GND"}
    assert {spec.PAD_NETS[f"U_SBC_BUCK.{i}"] for i in (2, 3, 15)} == {"GND"}
    assert {spec.PAD_NETS[f"U_SBC_BUCK.{i}"] for i in (4, 5, 6)} == {"2S_SBC_HOLDUP"}


def test_estop_tether_is_one_keyed_four_pin_connector() -> None:
    j = spec.BOARD_PARTS["J_ESTOP"]
    assert [(p.name, p.pads) for p in j.pins] == [
        ("NC_IN", ("1",)), ("NC_OUT", ("2",)), ("AUX_NO", ("3",)), ("AUX_GND", ("4",)),
    ]


# Harnesses with different functions must not be able to mate with each other's headers.
KEYED_CONNECTORS = {
    "estop": ("J_ESTOP",),
    "foot": ("J_FOOT_L", "J_FOOT_R"),
    "sbc_uart": ("J_SBC_UART",),
    "sbc_pwr": ("J_SBC_PWR",),
    "antenna": ("J_ANT_L", "J_ANT_R"),
    "sts": ("J_STS_L", "J_STS_R", "J_STS_H", "J_STS_L2", "J_STS_R2"),
}


def test_keyed_connectors_use_distinct_footprints_per_function() -> None:
    by_function = {}
    for function, refs in KEYED_CONNECTORS.items():
        footprints = {spec.BOARD_PARTS[ref].footprint for ref in refs}
        assert len(footprints) == 1, function
        assert {spec.BOARD_PARTS[ref].asm for ref in refs} == {"tht"}, function
        by_function[function] = footprints.pop()
    assert len(set(by_function.values())) == len(by_function), by_function
    assert "Micro-Fit" in by_function["sbc_pwr"]
    assert "JST_XH" in by_function["estop"] and "1x04" in by_function["estop"]
    assert "JST_PH" in by_function["foot"] and "1x02" in by_function["foot"]
    assert "JST_PH" in by_function["sbc_uart"] and "1x03" in by_function["sbc_uart"]


VERIFIED_LCSC = {
    "U_OR": "C2941042", "Q_OR": "C404363", "U_SBC_BUCK": "C29438", "U_ANT_BEC": "C78989",
    "L_SBC": "C167219", "L_ANT": "C167219", "D_ZRP": "C173429", "U_RXGATE": "C12046",
    "F_COIL": "C106264", "R_FB_SBC_T": "C2930115", "R_FB_ANT_T": "C23242",
    "C_SBC_SS": "C57112", "C_SBC_COMP": "C57112", "R_SBC_RT": "C25803", "R_SBC_PG": "C25803",
}


@pytest.mark.parametrize(("ref", "lcsc"), VERIFIED_LCSC.items())
def test_upgraded_silicon_lcsc_numbers(ref: str, lcsc: str) -> None:
    part = spec.BOARD_PARTS[ref]
    assert (part.lcsc, part.asm) == (lcsc, "smt")


def _ohms(value: str) -> float:
    return float(value.removesuffix("k")) * (1000 if value.endswith("k") else 1)


@pytest.mark.parametrize(
    ("rail", "vin_net", "vref", "v_en"),
    [("SBC", "2S_SBC_HOLDUP", 0.800, 2.686), ("ANT", "2S_ANT_FUSED", 0.600, 4.200)],
)
def test_buck_dividers_set_output_and_keep_enable_below_6v(
    rail: str, vin_net: str, vref: float, v_en: float
) -> None:
    parts, nets = spec.BOARD_PARTS, spec.BOARD_NETS
    top, bot = _ohms(parts[f"R_{rail}_EN"].value), _ohms(parts[f"R_{rail}_EN_B"].value)
    vmax = spec.RAILS["edge"]["2S_BATT"].max_v
    assert vmax * bot / (top + bot) == pytest.approx(v_en, abs=1e-3)
    assert vmax * bot / (top + bot) <= 6.0
    assert f"R_{rail}_EN.1" in nets[vin_net]
    assert {f"R_{rail}_EN.2", f"R_{rail}_EN_B.1"} <= set(nets[f"EN_{rail}"])
    assert f"R_{rail}_EN_B.2" in nets["GND"]
    fb_t, fb_b = _ohms(parts[f"R_FB_{rail}_T"].value), _ohms(parts[f"R_FB_{rail}_B"].value)
    out = spec.RAILS["edge"]["5V_SBC" if rail == "SBC" else "5V_ANTENNA_BEC"]
    assert out.min_v <= vref * (1 + fb_t / fb_b) <= out.max_v


# -- power_tree.budget ---------------------------------------------------------------
@pytest.mark.parametrize("sku", SKUS)
def test_budget_rail_summaries_match_hand_math(sku: str) -> None:
    b = power_tree.budget(sku)
    assert b["sku"] == sku
    assert set(b["rails"]) == set(spec.RAILS[sku])
    assert "est." in b["est_note"]
    for name, rail in spec.RAILS[sku].items():
        r = b["rails"][name]
        ohm = power_tree.AWG_ROUNDTRIP_OHM_PER_M[rail.wire_awg] * rail.wire_len_m
        drop = rail.load_peak_a * ohm
        assert r["wire_drop_v"] == pytest.approx(drop, abs=1e-4)
        assert r["v_min_loaded"] == pytest.approx(rail.min_v - drop, abs=1e-4)
        assert r["power_peak_w"] == pytest.approx(rail.nominal_v * rail.load_peak_a, abs=1e-3)
        assert r["fuse_margin_cont"] == pytest.approx(rail.fuse_a / rail.load_cont_a, abs=1e-3)
        assert r["fuse_margin_peak"] == pytest.approx(rail.fuse_a / rail.load_peak_a, abs=1e-3)
        assert r["fuse_margin_cont"] >= power_tree.MIN_FUSE_CONT_HEADROOM
        assert r["fuse_margin_peak"] >= 1.0
        # Loaded margin: the rules _validate_rail_margins enforces on peak wire drop.
        assert rail.nominal_v - drop >= rail.min_v
        assert drop <= power_tree.MAX_WIRE_DROP_FRAC * rail.nominal_v
        if rail.upstream is not None:
            assert r["source_min_v"] == spec.RAILS[sku][rail.upstream].min_v
            assert r["v_at_source_min_loaded"] > rail.min_v
    batt = b["rails"]["2S_BATT"]
    assert batt["source_min_v"] == 6.6
    # 6.6 V battery min minus 2S_BATT peak drop still clears the 2S_SERVO 6.4 V floor.
    assert batt["v_min_loaded"] >= spec.RAILS[sku]["2S_SERVO"].min_v
    assert b["total_power_cont_w"] == batt["power_cont_w"]
    assert b["total_power_peak_w"] == batt["power_peak_w"]


@pytest.mark.parametrize("sku", SKUS)
def test_battery_rail_covers_downstream_loads_at_nominal(sku: str) -> None:
    # 2S_SERVO already carries 5V_ANTENNA_BEC (post-E-stop), so only 5V_SBC is added here.
    rails, eff, v_batt = spec.RAILS[sku], 0.90, spec.RAILS[sku]["2S_BATT"].nominal_v
    assert {n for n, r in rails.items() if r.upstream == "2S_BATT"} == {"2S_SERVO", "5V_SBC"}
    for field in ("load_cont_a", "load_peak_a"):
        direct = getattr(rails["2S_SERVO"], field)
        sbc = rails["5V_SBC"]
        converted = getattr(sbc, field) * sbc.nominal_v / (eff * v_batt)
        assert direct + converted <= getattr(rails["2S_BATT"], field)


def test_budget_base_has_no_holdup() -> None:
    b = power_tree.budget("base")
    assert b["holdup_uF"] == b["holdup_bank_uF"] == b["holdup_ms_at_peak"] == 0.0
    assert b["total_power_cont_w"] == pytest.approx(7.4 * 10.5)


def test_budget_edge_holdup_math() -> None:
    b = power_tree.budget("edge")
    p_in = 5.1 * (4.50 + 0.180) / 0.90  # Pi 5 + relay coil 5V_SBC peak through 90% buck
    assert power_tree.EDGE_ORING_DROP_V == 0.02
    dv2 = (6.6 - 0.02) ** 2 - 5.5**2  # the ideal diode drop comes off the pack floor
    assert b["holdup_input_power_peak_w"] == pytest.approx(26.52, abs=1e-3)
    assert power_tree.EDGE_HOLDUP_TARGET_S == pytest.approx(0.0015)
    assert b["holdup_uF"] == pytest.approx(2 * p_in * 0.0015 / dv2 * 1e6, abs=0.1)
    assert b["holdup_uF"] == pytest.approx(6098.2, abs=0.1)
    assert b["holdup_bank_uF"] == power_tree.EDGE_HOLDUP_INSTALLED_UF == 7000.0
    assert b["holdup_ms_at_peak"] == pytest.approx(0.5 * 0.007 * dv2 / p_in * 1000, abs=0.01)
    assert b["holdup_ms_at_peak"] == pytest.approx(1.72, abs=0.005)
    assert b["holdup_ms_at_peak"] >= power_tree.EDGE_HOLDUP_TARGET_MS
    assert power_tree.EDGE_HOLDUP_V2 >= power_tree.EDGE_BUCK_DROPOUT_V == 5.37


def test_holdup_helpers_round_trip_and_reject_bad_inputs() -> None:
    c = power_tree.holdup_capacitance_uf(25.5, 0.015)
    assert power_tree.holdup_time_s(c, 25.5) == pytest.approx(0.015, rel=1e-9)
    for kwargs in (
        {"power_w": 0.0, "hold_time_s": 0.01},
        {"power_w": 10.0, "hold_time_s": -0.01},
        {"power_w": 10.0, "hold_time_s": 0.01, "v_start": 5.0, "v_end": 6.0},
    ):
        with pytest.raises(ValueError):
            power_tree.holdup_capacitance_uf(**kwargs)
    with pytest.raises(ValueError):
        power_tree.holdup_time_s(-1.0, 10.0)
    with pytest.raises(ValueError):
        power_tree.copper_roundtrip_ohm_per_m(12)


@pytest.mark.parametrize("fn", [power_tree.budget, power_tree.validate])
def test_unknown_sku_raises(fn) -> None:
    with pytest.raises(ValueError, match="Unknown SKU"):
        fn("pro")


# -- power_tree.validate -------------------------------------------------------------
@pytest.mark.parametrize("sku", SKUS)
def test_validate_clean(sku: str) -> None:
    assert power_tree.validate(sku) == []


def test_validate_catches_pico_gpio_on_estop_coil() -> None:
    nets = _rewire("base", add=[("ESTOP_COIL", "U_PICO2.GP8")])
    found = _rules(power_tree.validate("base", nets=nets))
    assert found == {("estop_pico_isolation", "ESTOP_COIL"), ("estop_coil", "ESTOP_COIL")}


def test_validate_catches_pico_gpio_on_servo_rail() -> None:
    nets = _with_net("base", "2S_SERVO", (*spec.NETS["base"]["2S_SERVO"], "U_PICO2.GP9"))
    assert ("estop_pico_isolation", "2S_SERVO") in _rules(power_tree.validate("base", nets=nets))


def test_validate_catches_sw_estop_off_servo_path() -> None:
    nets = _with_net("base", "2S_SERVO", ("J_STS_L.VCC", "U_ANT_BEC.VIN", "PWR_2S_SERVO.1"))
    assert ("estop_netlist", "2S_SERVO") in _rules(power_tree.validate("base", nets=nets))


@pytest.mark.parametrize("sku", SKUS)
def test_validate_catches_sts_data_on_pico(sku: str) -> None:
    nets = _with_net(sku, "STS_DATA", (*spec.NETS[sku]["STS_DATA"], "U_PICO2.GP9"))
    found = power_tree.validate(sku, nets=nets)
    assert {v.rule for v in found} == {"sts_bus_isolation"}
    assert all(v.where == "STS_DATA" for v in found)


def test_validate_catches_sts_data_bridged_to_pico_uart() -> None:
    nets = _rewire("base", add=[("PICO_UART_TX", "J_STS_L.DATA")])  # shared pin = short
    found = _rules(power_tree.validate("base", nets=nets))
    assert found == {("sts_bus_isolation", "PICO_UART_TX")}


def test_validate_catches_missing_sts_data_net() -> None:
    nets = {k: v for k, v in spec.NETS["base"].items() if k != "STS_DATA"}
    assert ("sts_bus_isolation", "STS_DATA") in _rules(power_tree.validate("base", nets=nets))


@pytest.mark.parametrize("rail", ["2S_SERVO", "5V_ANTENNA_BEC"])
def test_validate_catches_actuator_rail_not_estop_switched(rail: str) -> None:
    rails = _with_rail("edge", rail, switched_by_estop=False)
    assert _rules(power_tree.validate("edge", rails=rails)) == {("estop_rail", rail)}


@pytest.mark.parametrize("rail", ["5V_SBC", "3V3_PICO", "2S_BATT"])
def test_validate_catches_logic_rail_behind_estop(rail: str) -> None:
    rails = _with_rail("base", rail, switched_by_estop=True)
    assert ("estop_rail", rail) in _rules(power_tree.validate("base", rails=rails))


def test_validate_catches_missing_estop_rail() -> None:
    rails = {k: v for k, v in spec.RAILS["base"].items() if k != "5V_ANTENNA_BEC"}
    assert ("estop_rail", "5V_ANTENNA_BEC") in _rules(power_tree.validate("base", rails=rails))


def test_validate_catches_insufficient_fuse_margin() -> None:
    # 11 A > 9.60 A continuous but < 1.25x derating (12.0 A); peak cut so only margin trips.
    rails = _with_rail("base", "2S_SERVO", fuse_a=11.0, load_peak_a=11.0)
    found = power_tree.validate("base", rails=rails)
    assert [(v.rule, v.where) for v in found] == [("fuse_sizing", "2S_SERVO")]
    assert "1.25x" in found[0].msg


@pytest.mark.parametrize("sku", ["base", "edge"])
def test_every_fused_rail_maps_to_a_real_fuse_part(sku: str) -> None:
    for name, rail in spec.RAILS[sku].items():
        ref = power_tree._RAIL_FUSE_REF[name]
        assert rail.fuse_a > 0 and ref.startswith("F_")
        assert ref in spec.BOARD_PARTS and any(
            p.startswith(f"{ref}.") for pins in spec.NETS[sku].values() for p in pins
        )


@pytest.mark.parametrize("sku", ["base", "edge"])
def test_validate_catches_rail_fuse_part_missing_from_netlist(sku: str) -> None:
    nets = {n: tuple(p for p in pins if not p.startswith("F_SBC.")) for n, pins in
            spec.NETS[sku].items()}
    found = {(v.rule, v.where) for v in power_tree.validate(sku, nets=nets)}
    assert {("fuse_part", "5V_SBC"), ("fuse_part", "3V3_PICO")} <= found


def test_validate_catches_fused_rail_without_mapped_part() -> None:
    rails = {**spec.RAILS["base"], "X": spec.RAILS["base"]["3V3_PICO"]._replace(name="X")}
    assert ("fuse_part", "X") in _rules(power_tree.validate("base", rails=rails))


def test_validate_catches_undersized_and_peak_blown_fuse() -> None:
    rails = _with_rail("base", "2S_SERVO", fuse_a=9.0)
    msgs = [v.msg for v in power_tree.validate("base", rails=rails) if v.rule == "fuse_sizing"]
    assert any("Continuous current" in m for m in msgs)
    assert any("Peak current" in m for m in msgs)


def test_validate_catches_thin_wire_and_unknown_gauge() -> None:
    thin = power_tree.validate("base", rails=_with_rail("base", "2S_SERVO", wire_awg=24))
    assert ("wire_drop", "2S_SERVO") in _rules(thin)
    bad = power_tree.validate("base", rails=_with_rail("base", "2S_SERVO", wire_awg=12))
    assert ("wire_awg", "2S_SERVO") in _rules(bad)


def test_validate_catches_upstream_headroom_and_unknown_upstream() -> None:
    low = power_tree.validate("base", rails=_with_rail("base", "3V3_PICO", upstream="2S_X"))
    assert ("rail_upstream", "3V3_PICO") in _rules(low)
    hi = _with_rail("base", "5V_SBC", min_v=6.7, max_v=6.9, nominal_v=6.8)
    assert ("rail_headroom", "5V_SBC") in _rules(power_tree.validate("base", rails=hi))


def test_validate_edge_catches_undersized_holdup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(power_tree, "EDGE_HOLDUP_INSTALLED_UF", 4_000.0)  # < 6098.2 uF required
    assert _rules(power_tree.validate("edge")) == {("edge_holdup", "2S_SBC_HOLDUP")}
    assert power_tree.validate("base") == []


def test_validate_edge_catches_holdup_floor_below_buck_dropout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(power_tree, "EDGE_BUCK_DROPOUT_V", power_tree.EDGE_HOLDUP_V2 + 0.1)
    found = power_tree.validate("edge")
    assert _rules(found) == {("edge_holdup", "2S_SBC_HOLDUP")}
    assert "buck dropout" in found[0].msg
    assert power_tree.validate("base") == []


def test_validate_edge_catches_high_oring_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(power_tree, "EDGE_ORING_DROP_V", 0.5)  # a plain Schottky, not FET ORing
    found = power_tree.validate("edge")
    assert _rules(found) == {("edge_holdup", "2S_SBC_HOLDUP")}
    assert "Edge holdup time 0.92 ms" in found[0].msg
    assert power_tree.budget("edge")["holdup_ms_at_peak"] == pytest.approx(0.92, abs=0.005)
    assert power_tree.validate("base") == []


@pytest.mark.parametrize("sku", SKUS)
def test_validate_catches_servo_peak_over_relay_contact_rating(sku: str) -> None:
    over = spec.ESTOP_RELAY_MAX_A + 1.0
    found = power_tree.validate(sku, rails=_with_rail(sku, "2S_SERVO", load_peak_a=over))
    relay = [v for v in found if v.rule == "estop_relay"]
    assert [v.where for v in relay] == ["2S_SERVO"]
    assert "30 A contact rating" in relay[0].msg


@pytest.mark.parametrize("sku", SKUS)
def test_validate_relay_rating_is_strict_upper_bound(
    monkeypatch: pytest.MonkeyPatch, sku: str
) -> None:
    peak = spec.RAILS[sku]["2S_SERVO"].load_peak_a
    monkeypatch.setattr(spec, "ESTOP_RELAY_MAX_A", peak)  # exactly at rating: allowed
    assert power_tree.validate(sku) == []
    monkeypatch.setattr(spec, "ESTOP_RELAY_MAX_A", peak - 0.7)
    assert _rules(power_tree.validate(sku)) == {("estop_relay", "2S_SERVO")}


def test_validate_edge_catches_missing_holdup_caps() -> None:
    nets = {**spec.NETS["edge"], **{n: spec.NETS["base"][n] for n in ("2S_SBC_HOLDUP", "GND")}}
    found = power_tree.validate("edge", nets=nets)
    assert _rules(found) == {("edge_holdup", "2S_SBC_HOLDUP"), ("edge_holdup", "GND")}
    assert all(f"{r}.1" in found[0].msg for r in HOLD_REFS)


@pytest.mark.parametrize(
    ("pin", "dst", "expected"),
    [
        ("C_HOLD_1.1", "2S_BATT", {"2S_SBC_HOLDUP"}),
        ("C_HOLD_1.1", "2S_SERVO", {"2S_SBC_HOLDUP"}),
        ("U_SBC_BUCK.VIN", "2S_BATT", {"2S_SBC_HOLDUP", "2S_BATT"}),
        ("U_SBC_BUCK.VIN", "2S_SERVO", {"2S_SBC_HOLDUP", "2S_SERVO"}),
    ],
)
def test_validate_edge_catches_holdup_bypassing_isolation(pin: str, dst: str, expected) -> None:
    nets = _rewire("edge", drop=[("2S_SBC_HOLDUP", pin)], add=[(dst, pin)])
    assert _rules(power_tree.validate("edge", nets=nets)) == {("edge_holdup", n) for n in expected}


@pytest.mark.parametrize(
    ("net", "pin"),
    [
        ("2S_BATT", "F_SBC.1"),
        ("2S_SBC_FUSED", "Q_OR.S"),
        ("2S_SBC_FUSED", "U_OR.ANODE"),
        ("2S_SBC_FUSED", "U_OR.EN"),
        ("2S_SBC_HOLDUP", "Q_OR.D"),
        ("2S_SBC_HOLDUP", "U_OR.CATHODE"),
        ("OR_GATE", "U_OR.GATE"),
        ("OR_GATE", "Q_OR.G"),
        ("GND", "U_OR.GND"),
    ],
)
def test_validate_edge_catches_dropped_holdup_feed(net: str, pin: str) -> None:
    nets = _with_net("edge", net, tuple(p for p in spec.NETS["edge"][net] if p != pin))
    assert _rules(power_tree.validate("edge", nets=nets)) == {("edge_holdup", net)}


@pytest.mark.parametrize("sku", SKUS)
def test_validate_catches_battery_peak_below_child_demand(sku: str) -> None:
    peak = spec.RAILS[sku]["2S_SERVO"].load_peak_a + 1.0  # servo alone + 1 A < total demand
    rails = _with_rail(sku, "2S_BATT", load_peak_a=peak)
    found = power_tree.validate(sku, rails=rails)
    assert _rules(found) == {("rail_power_budget", "2S_BATT")}
    assert "downstream peak demand" in found[0].msg


@pytest.mark.parametrize("sku", SKUS)
def test_validate_catches_pico_pin_missing_from_net(sku: str) -> None:
    pin = spec.PICO_PINS["estop_sense"]
    gp = f"U_PICO2.GP{pin.gpio}"
    nets = _with_net(sku, pin.net, tuple(p for p in spec.NETS[sku][pin.net] if p != gp))
    assert _rules(power_tree.validate(sku, nets=nets)) == {("pico_pinout", pin.net)}


# -- power_tree graph rules (a)-(g): each broken netlist trips the named rule -------------------
def _swap(a: tuple[str, str], b: tuple[str, str]) -> dict:
    """Swap pins ``a = (net_a, pin_a)`` and ``b = (net_b, pin_b)`` between their nets."""
    return {"drop": [a, b], "add": [(a[0], b[1]), (b[0], a[1])]}


JUMPER = ("R_X.1", "R_X.2")  # 0-ohm link: conducts like any resistor


def _jumper(net_a: str, net_b: str) -> dict:
    return {"add": [(net_a, JUMPER[0]), (net_b, JUMPER[1])]}


SERVO_BYPASS = {("estop_netlist", "2S_SERVO"), ("estop_netlist", "5V_ANTENNA_BEC")}
# Bucks conduct VIN<->switch node, so 5V_USB tied to 5V_SBC reaches every 2S rail upstream.
USB_REACH = {("usb_isolation", n) for n in spec.BOARD_NETS if n.startswith("2S_")} | {
    ("usb_isolation", n) for n in ("5V_SBC", "5V_ANTENNA_BEC", "VSYS")
}

MUTATIONS = [
    pytest.param("base", _jumper("2S_FUSED", "2S_PROTECTED"),
                 {("estop_netlist", "2S_SERVO")}, "around Q_RP", id="a-bypass-q_rp"),
    pytest.param("edge", _jumper("2S_PROTECTED", "2S_SERVO"),
                 SERVO_BYPASS, "around K_ESTOP", id="a-bypass-k_estop"),
    pytest.param("base", {"drop": [("2S_SERVO", "K_ESTOP.NO")],
                          "add": [("2S_PROTECTED", "SW_ESTOP.1"), ("2S_SERVO", "SW_ESTOP.2")]},
                 SERVO_BYPASS, "missing ['K_ESTOP.NO']",
                 id="a-sw_estop-replaces-relay-contact"),
    pytest.param("base", {"drop": [("ESTOP_LOOP_5V", "J_ESTOP.NC_IN"),
                                   ("ESTOP_COIL", "J_ESTOP.NC_OUT")],
                          "add": [("2S_PROTECTED", "J_ESTOP.NC_IN"),
                                  ("2S_SERVO", "J_ESTOP.NC_OUT")]},
                 SERVO_BYPASS | {("estop_coil", n) for n in
                                 ("ESTOP_LOOP_5V", "ESTOP_COIL", "2S_PROTECTED", "2S_SERVO")},
                 "must connect only", id="b-estop-loop-wired-into-2s_servo"),
    pytest.param("base", _swap(("ESTOP_COIL", "D_K.K"), ("GND", "D_K.A")),
                 {("estop_coil", "ESTOP_COIL"), ("estop_coil", "GND")}, "GND missing ['D_K.A']",
                 id="b-d_k-reversed"),
    pytest.param("edge", _jumper("STS_DATA", "PICO_UART_TX"),
                 {("sts_bus_isolation", "PICO_UART_TX")}, "STS_DATA reaches U_PICO2/J_SBC_UART",
                 id="d-sts_data-resistor-to-pico-uart"),
    pytest.param("edge", {"add": [("USB_DP", "U_PICO2.GP9")]},
                 {("sts_bus_isolation", "USB_DP")}, "must reach only", id="d-usb_dp-on-pico"),
    pytest.param("edge", _jumper("USB_DP", "USB_DM"),
                 {("sts_bus_isolation", "USB_DP"), ("sts_bus_isolation", "USB_DM")},
                 "must reach only", id="d-usb_dp-dm-bridged-outside-bridge"),
    pytest.param("edge", {"add": [("5V_SBC", "J_USB.VBUS")]},
                 USB_REACH, "5V_USB has a conductive path to '5V_SBC'",
                 id="e-5v_usb-tied-to-5v_sbc"),
    pytest.param("base", _jumper("5V_USB", "5V_SBC"),
                 USB_REACH | {("usb_isolation", "5V_USB")},
                 "Non-USB pin R_X.1 on 5V_USB", id="e-5v_usb-resistor-to-5v_sbc"),
    pytest.param("base", {"drop": [("2S_SBC_FUSED", "Q_OR.S"), ("2S_SBC_FUSED", "F_SBC.2"),
                                   ("2S_SBC_HOLDUP", "Q_OR.D")],
                          "add": [("2S_SBC_HOLDUP", "F_SBC.2")]},
                 {("edge_holdup", "2S_SBC_FUSED"), ("edge_holdup", "2S_SBC_HOLDUP")},
                 "U_SBC_BUCK.VIN reaches 2S_BATT around Q_OR", id="f-base-q_or-removed"),
    pytest.param("base", _jumper("2S_SBC_FUSED", "2S_SBC_HOLDUP"),
                 {("edge_holdup", "2S_SBC_HOLDUP")}, "around Q_OR", id="f-base-q_or-bypassed"),
    pytest.param("edge", _jumper("2S_SBC_FUSED", "2S_SBC_HOLDUP"),
                 {("edge_holdup", "2S_SBC_HOLDUP")}, "around Q_OR", id="f-edge-q_or-bypassed"),
    pytest.param("edge", _swap(("2S_SBC_FUSED", "Q_OR.S"), ("2S_SBC_HOLDUP", "Q_OR.D")),
                 {("edge_holdup", "2S_SBC_FUSED"), ("edge_holdup", "2S_SBC_HOLDUP")},
                 "missing ['Q_OR.S']", id="f-edge-q_or-reversed"),
    pytest.param("edge", _jumper("2S_BATT", "2S_SBC_FUSED"),
                 {("edge_holdup", "2S_SBC_HOLDUP")}, "around F_SBC", id="f-edge-f_sbc-bypassed"),
    pytest.param("base", {"add": [("2S_SBC_HOLDUP", "C_HOLD_1.1")]},
                 {("edge_holdup", "2S_SBC_HOLDUP")}, "Base must not populate holdup caps",
                 id="f-c_hold_1-in-base-nets"),
    pytest.param("base", _swap(("2S_FUSED", "Q_RP.D"), ("2S_PROTECTED", "Q_RP.S")),
                 {("reverse_polarity", "2S_FUSED"), ("reverse_polarity", "2S_PROTECTED")},
                 "missing ['Q_RP.D']", id="g-q_rp-reversed"),
    pytest.param("base", _swap(("RP_GATE", "D_ZRP.A"), ("2S_PROTECTED", "D_ZRP.K")),
                 {("reverse_polarity", "RP_GATE"), ("reverse_polarity", "2S_PROTECTED")},
                 "missing ['D_ZRP.A']", id="g-d_zrp-reversed"),
    pytest.param("base", {"drop": [("GND", "R_RPG.2")], "add": [("2S_FUSED", "R_RPG.2")]},
                 {("reverse_polarity", "RP_GATE"), ("estop_netlist", "2S_SERVO")},
                 "R_RPG must join RP_GATE to GND", id="g-r_rpg-to-2s_fused"),
    # Antenna power stays downstream of K_ESTOP and its own BEC.
    pytest.param("base", _jumper("5V_ANTENNA_BEC", "2S_BATT"),
                 SERVO_BYPASS, "5V_ANTENNA_BEC reaches 2S_BATT around K_ESTOP",
                 id="ant-bec-to-2s_batt"),
    pytest.param("base", _jumper("5V_ANTENNA_BEC", "5V_SBC"),
                 SERVO_BYPASS | {("edge_holdup", "2S_SBC_HOLDUP")},
                 "5V_ANTENNA_BEC reaches 5V_SBC around U_ANT_BEC", id="ant-bec-to-5v_sbc"),
    pytest.param("base", {"drop": [("5V_ANTENNA_BEC", "J_ANT_L.VCC")],
                          "add": [("5V_SBC", "J_ANT_L.VCC")]},
                 {("estop_netlist", "5V_ANTENNA_BEC"), ("estop_netlist", "5V_SBC")},
                 "J_ANT_L.VCC appears on forbidden net '5V_SBC'", id="ant-header-on-5v_sbc"),
    # E9: each Pico input pull-up must be a real resistor to 3V3_PICO in the netlist.
    pytest.param("base", {"drop": [("3V3_PICO", "R1_SDA.1"), ("I2C_SDA", "R1_SDA.2")]},
                 {("pico_pinout", "I2C_SDA")}, "has no pull-up resistor", id="e9-r1_sda-deleted"),
    pytest.param("base", {"drop": [("3V3_PICO", "R5_ESTOP_PU.1"),
                                   ("ESTOP_SENSE", "R5_ESTOP_PU.2")]},
                 {("pico_pinout", "ESTOP_SENSE")}, "has no pull-up resistor",
                 id="e9-r5_estop_pu-deleted"),
    pytest.param("base", {"drop": [("3V3_PICO", "R5_ESTOP_PU.1")],
                          "add": [("GND", "R5_ESTOP_PU.1")]},
                 {("pico_pinout", "ESTOP_SENSE")}, "has no pull-up resistor",
                 id="e9-r5_estop_pu-to-gnd"),
    # Polarity and pinout straps.
    pytest.param("base", _swap(("5V_SBC", "D_VSYS.A"), ("VSYS", "D_VSYS.K")),
                 {("pico_pinout", "5V_SBC"), ("pico_pinout", "VSYS")},
                 "5V_SBC missing ['D_VSYS.A']", id="strap-d_vsys-reversed"),
    pytest.param("edge", _swap(("5V_SBC", "J_SBC_PWR.5V"), ("GND", "J_SBC_PWR.GND")),
                 {("reverse_polarity", "5V_SBC"), ("reverse_polarity", "GND")},
                 "5V_SBC missing ['J_SBC_PWR.5V']", id="strap-j_sbc_pwr-swapped"),
    pytest.param("base", _swap(("3V3_PICO", "U_BNO085.VCC"), ("GND", "U_BNO085.GND")),
                 {("pico_pinout", "3V3_PICO"), ("pico_pinout", "GND")},
                 "3V3_PICO missing ['U_BNO085.VCC']", id="strap-bno085-power-swapped"),
    pytest.param("base", _swap(("I2C_SDA", "U_BNO085.SDA"), ("I2C_SCL", "U_BNO085.SCL")),
                 {("pico_pinout", "I2C_SDA"), ("pico_pinout", "I2C_SCL")},
                 "I2C_SDA missing ['U_BNO085.SDA']", id="strap-bno085-i2c-swapped"),
    pytest.param("base", _swap(("PICO_UART_TX", "J_SBC_UART.UART_RX"),
                               ("PICO_UART_RX", "J_SBC_UART.UART_TX")),
                 {("pico_pinout", "PICO_UART_TX"), ("pico_pinout", "PICO_UART_RX")},
                 "PICO_UART_TX missing ['J_SBC_UART.UART_RX']", id="strap-j_sbc_uart-swapped"),
    pytest.param("edge", _swap(("TNOW", "U_TXDRV.OE"), ("USB_TXD", "U_TXDRV.A")),
                 {("sts_bus_isolation", "TNOW"), ("sts_bus_isolation", "USB_TXD")},
                 "TNOW missing ['U_TXDRV.OE']", id="strap-u_txdrv-oe-a-swapped"),
    pytest.param("edge", _swap(("TNOW", "U_RXGATE.OE_N"), ("USB_RXD", "U_RXGATE.Y")),
                 {("sts_bus_isolation", "TNOW"), ("sts_bus_isolation", "USB_RXD")},
                 "TNOW missing ['U_RXGATE.OE_N']", id="strap-u_rxgate-oe-y-swapped"),
    pytest.param("base", {"drop": [("GND", "R_TNOW.2")], "add": [("3V3_USB", "R_TNOW.2")]},
                 {("sts_bus_isolation", "TNOW")}, "R_TNOW must join TNOW to GND",
                 id="strap-r_tnow-to-3v3_usb"),
]


@pytest.mark.parametrize(("sku", "edit", "expected", "fragment"), MUTATIONS)
def test_validate_graph_rule_catches_broken_netlist(
    sku: str, edit: dict, expected: set, fragment: str
) -> None:
    found = power_tree.validate(sku, nets=_rewire(sku, **edit))
    assert _rules(found) == expected
    assert any(fragment in v.msg for v in found), found


PICO_FORBIDDEN_NETS = sorted(
    {n for n in spec.BOARD_NETS if n.startswith("2S_")}
    | {n for n, pins in spec.BOARD_NETS.items()
       if n != "GND"
       and any(p.split(".")[0] in ("K_ESTOP", "Q_RP", "Q_OR", "U_OR") for p in pins)}
    | {"ESTOP_COIL", "ESTOP_LOOP_5V"}
)


def test_pico_forbidden_nets_cover_power_relay_and_fet() -> None:
    assert {"2S_BATT", "2S_FUSED", "RP_GATE", "2S_PROTECTED", "2S_SERVO", "ESTOP_COIL",
            "ESTOP_LOOP_5V", "2S_SBC_HOLDUP", "2S_SBC_FUSED", "OR_GATE",
            "OR_VCAP"} <= set(PICO_FORBIDDEN_NETS)


@pytest.mark.parametrize("sku", SKUS)
@pytest.mark.parametrize("net", PICO_FORBIDDEN_NETS)
def test_validate_rule_c_catches_pico_on_hot_net(sku: str, net: str) -> None:
    found = power_tree.validate(sku, nets=_rewire(sku, add=[(net, "U_PICO2.GP9")]))
    assert ("estop_pico_isolation", net) in _rules(found)
    assert {v.rule for v in found} <= {"estop_pico_isolation", "estop_coil"}


# Former gaps: an unknown switch conducts like a jumper, and relay-coil / E-stop-loop pins
# are pinned to their home nets, so each bypass now trips the servo E-stop rule.
ESTOP_BYPASSES = [
    pytest.param({"add": [("2S_BATT", "SW_ESTOP.1"), ("2S_SERVO", "SW_ESTOP.2")]}, set(),
                 id="sw_estop-battery-straight-to-servo"),
    pytest.param({"add": [("2S_PROTECTED", "SW_ESTOP.1"), ("2S_SERVO", "SW_ESTOP.2")]}, set(),
                 id="sw_estop-across-k_estop-contact"),
    pytest.param({"add": [("2S_SERVO", "J_ESTOP.NC_IN")]}, {("estop_coil", "2S_SERVO")},
                 id="j_estop-loop-shorted-to-2s_servo"),
    pytest.param({"add": [("2S_SERVO", "K_ESTOP.COIL+")]}, {("estop_coil", "2S_SERVO")},
                 id="k_estop-coil-shorted-to-2s_servo"),
]


@pytest.mark.parametrize(("edit", "extra"), ESTOP_BYPASSES)
def test_validate_gap_estop_bypass_through_switch_or_connector(edit: dict, extra: set) -> None:
    found = _rules(power_tree.validate("base", nets=_rewire("base", **edit)))
    assert found
    assert {("estop_netlist", "2S_SERVO"), *extra} <= found


@pytest.mark.parametrize(
    ("pin", "src", "dst", "rule", "home"),
    [
        ("J_STS_L2.VCC", "2S_SERVO", "2S_BATT", "estop_netlist", "2S_SERVO"),
        ("J_STS_R2.DATA", "STS_DATA", "PICO_UART_TX", "sts_bus_isolation", "STS_DATA"),
        ("J_STS_R2.GND", "GND", "2S_SERVO", "estop_netlist", "GND"),
    ],
)
@pytest.mark.parametrize("sku", SKUS)
def test_validate_checks_unpopulated_spare_sts_copper(
    monkeypatch: pytest.MonkeyPatch, sku: str, pin: str, src: str, dst: str, rule: str, home: str
) -> None:
    """DNP spare headers drop out of NETS[sku] but are still copper on the shared board."""
    board = {net: tuple(p for p in pins if p != pin) for net, pins in spec.BOARD_NETS.items()}
    assert pin in spec.BOARD_NETS[src]
    board[dst] += (pin,)
    monkeypatch.setattr(spec, "BOARD_NETS", board)
    found = power_tree.validate(sku)
    assert _rules(found) == {(rule, home)}
    assert f"{pin} must be wired to {home!r} only, got [{dst!r}]" in found[0].msg
    # Explicit nets describe a populated board, so the shared-copper check is skipped.
    assert power_tree.validate(sku, nets=spec.NETS[sku]) == []


# -- RP2350 erratum E9 ---------------------------------------------------------------
@pytest.mark.parametrize("ohms", [4700, 10_000])
def test_e9_accepts_external_pullup(ohms: int) -> None:
    assert power_tree.check_pull_resistor("GPX", pull_to="3V3_PICO", pull_ohms=ohms) == []


@pytest.mark.parametrize("ohms", [1000, 4700, 8200])
def test_e9_accepts_strong_pulldown(ohms: int) -> None:
    assert power_tree.check_pull_resistor("GPX", pull_to="GND", pull_ohms=ohms) == []
    assert power_tree.check_pull_resistor("GPX", pulldown_ohms=ohms) == []


@pytest.mark.parametrize("ohms", [8201, 10_000, 47_000])
def test_e9_rejects_weak_pulldown(ohms: int) -> None:
    for found in (
        power_tree.check_pull_resistor("GPX", pull_to="GND", pull_ohms=ohms),
        power_tree.check_pull_resistor("GPX", pulldown_ohms=ohms),
    ):
        assert [v.rule for v in found] == ["rp2350_e9"]


@pytest.mark.parametrize(
    ("top", "bot", "ok"),
    [
        (10_000, 10_000, True),  # Rth = 5 k
        (16_400, 16_400, True),  # Rth = 8.2 k exactly
        (20_000, 20_000, False),  # Rth = 10 k
        (100_000, 10_000, False),  # Rth = 9.09 k: bottom leg alone would pass
    ],
)
def test_e9_divider_thevenin(top: int, bot: int, ok: bool) -> None:
    found = power_tree.check_pull_resistor(
        "GPX", divider_r_top_ohms=top, divider_r_bot_ohms=bot
    )
    assert (found == []) is ok


def test_e9_explicit_thevenin_and_malformed_inputs() -> None:
    check = power_tree.check_pull_resistor
    assert check("GPX", divider_thevenin_ohms=8200) == []
    assert len(check("GPX", divider_thevenin_ohms=8200.1)) == 1
    assert len(check("GPX", divider_r_top_ohms=10_000)) == 1
    assert len(check("GPX", divider_r_top_ohms=0, divider_r_bot_ohms=1000)) == 1
    assert len(check("GPX", pulldown_ohms=0)) == 1
    assert len(check("GPX", pull_to="GND", pull_ohms=0)) == 1


@pytest.mark.parametrize("mode", ["input", "i2c_sda", "i2c_scl"])
def test_e9_rejects_floating_input_and_bad_target(mode: str) -> None:
    assert len(power_tree.check_pull_resistor("GPX", mode=mode)) == 1
    bad = power_tree.check_pull_resistor("GPX", mode=mode, pull_to="5V_SBC", pull_ohms=4700)
    assert "3V3_PICO" in bad[0].msg


def test_e9_spec_pins_pass_and_overrides_fail() -> None:
    for key, pin in spec.PICO_PINS.items():
        assert power_tree.check_pull_resistor(pin) == []
        assert power_tree.check_pull_resistor(key) == []
    foot = spec.PICO_PINS["left_foot_sw"]
    assert len(power_tree.check_pull_resistor(foot, pull_to="GND")) == 1  # 10 k pull-down
    assert power_tree.check_pull_resistor("fault_led") == []  # output: E9 not applicable


def test_validate_reports_e9_violation_on_pin_map() -> None:
    pins = {
        **spec.PICO_PINS,
        "estop_sense": spec.PICO_PINS["estop_sense"]._replace(pull_to="GND"),
    }
    found = power_tree.validate("base", pico_pins=pins)
    assert [v.rule for v in found] == ["rp2350_e9"]
    assert found[0].where.startswith("estop_sense: GP8")


# -- kicad_gen ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Path]]:
    """One output dir per SKU, so the shared schematic is written twice and can be compared."""
    return {sku: kicad_gen.generate(tmp_path_factory.mktemp(f"kicad_{sku}"), sku) for sku in SKUS}


def test_generate_writes_unified_schematic_and_per_sku_outputs(generated) -> None:
    names = set()
    for sku in SKUS:
        files = {kind: path.name for kind, path in generated[sku].items()}
        assert files == {
            "sch": "duck_carrier.kicad_sch", "net": f"{sku}.net", "bom": f"{sku}_bom.csv",
            "jlcpcb_bom": f"jlcpcb_bom_{sku}.csv",
        }
        names |= set(files.values())
    assert generated["base"]["sch"].read_bytes() == generated["edge"]["sch"].read_bytes()
    # No stale per-SKU schematics left in the committed tree.
    assert sorted(KICAD_DIR.glob("*.kicad_sch")) == [KICAD_DIR / kicad_gen.SCH_NAME]
    assert all((KICAD_DIR / name).is_file() for name in names)


@pytest.mark.parametrize("sku", SKUS)
@pytest.mark.parametrize("kind", ["sch", "bom", "net", "jlcpcb_bom"])
def test_generate_matches_committed_and_is_deterministic(
    generated, tmp_path: Path, sku: str, kind: str
) -> None:
    path = generated[sku][kind]
    assert path.read_bytes() == (KICAD_DIR / path.name).read_bytes()
    assert kicad_gen.generate(tmp_path, sku)[kind].read_bytes() == path.read_bytes()


@pytest.mark.parametrize("sku", SKUS)
def test_generated_files_have_spdx_and_no_wallclock(generated, sku: str) -> None:
    uuid_re = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-([0-9a-f])[0-9a-f]{3}-[0-9a-f]{4}-[0-9a-f]{12}")
    for kind in ("sch", "net"):
        text = generated[sku][kind].read_text()
        assert SPDX in text
        assert re.findall(r'\(date "([^"]*)"\)', text) == [kicad_gen.STATIC_DATE]
        assert not re.search(r"\d{2}:\d{2}:\d{2}", text)
        versions = set(uuid_re.findall(text))
        assert versions == {"5"}  # deterministic uuid5 only, never random uuid4


def test_schematic_marks_per_sku_population(generated) -> None:
    text = generated["edge"]["sch"].read_text()
    assert text.count('(property "DNP_SKUS" "base"') == len(HOLD_REFS)
    assert text.count('(property "DNP_SKUS" "base,edge"') == len(SPARE_STS)
    assert text.count("(dnp yes)") == len(SPARE_STS)  # fitted on neither SKU
    assert '(property "Value" "3A/7A"' in text  # F_SBC differs per SKU on one footprint


@pytest.mark.parametrize("sku", SKUS)
def test_bom_contents(generated, sku: str) -> None:
    rows = list(csv.DictReader(generated[sku]["bom"].open()))
    refs = [r["Reference"] for r in rows]
    assert refs == sorted(refs)
    assert {r["SKU"] for r in rows} == {sku}
    assert not any(ref.startswith("PWR_") for ref in refs)  # PWR_FLAGs are not BOM items
    assert set(HOLD_REFS) & set(refs) == (set(HOLD_REFS) if sku == "edge" else set())
    assert not SPARE_STS & set(refs)
    net_refs = {p.split(".")[0] for pins in spec.NETS[sku].values() for p in pins}
    assert set(refs) == {r for r in net_refs if not r.startswith("PWR_")}


@pytest.mark.parametrize("sku", SKUS)
def test_jlcpcb_bom_lists_populated_smt_parts_only(generated, sku: str) -> None:
    header, *rows = list(csv.reader(generated[sku]["jlcpcb_bom"].open()))
    assert header == JLCPCB_HEADER
    designators = [ref for row in rows for ref in row[1].split(",")]
    assert len(designators) == len(set(designators))
    assert set(designators) == set(_populated_smt(sku))
    for comment, refs, footprint, lcsc in rows:
        assert re.fullmatch(r"C\d+", lcsc) and ":" not in footprint
        group = {(p.value, p.footprint.split(":", 1)[1], p.lcsc)
                 for p in map(spec.PARTS[sku].get, refs.split(","))}
        assert group == {(comment, footprint, lcsc)}
    hold_rows = [row for row in rows if row[1].startswith("C_HOLD_")]
    if sku == "edge":
        assert hold_rows == [["1000uF_16V", ",".join(HOLD_REFS), "CP_Elec_10x10.5", "C3359"]]
    else:
        assert hold_rows == []


def test_generate_rejects_unknown_sku(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown SKU"):
        kicad_gen.generate(tmp_path, "pro")


def test_erc_committed_outputs_have_zero_violations() -> None:
    assert kicad_gen.erc(KICAD_DIR / kicad_gen.SCH_NAME) == []
    for sku in SKUS:
        assert kicad_gen.erc(KICAD_DIR / f"{sku}.net") == []  # SKU inferred from the file name
        assert kicad_gen.erc(KICAD_DIR / f"{sku}.net", sku=sku) == []


@pytest.mark.parametrize("sku", SKUS)
@pytest.mark.parametrize("kind", ["sch", "net"])
def test_erc_clean(generated, sku: str, kind: str) -> None:
    assert kicad_gen.erc(generated[sku][kind]) == []


def _mutate(src: Path, dst_dir: Path, old: str, new: str) -> Path:
    text = src.read_text()
    assert text.count(old) == 1, f"injection anchor {old!r} not unique in {src.name}"
    dst = dst_dir / src.name
    dst.write_text(text.replace(old, new))
    return dst


def _label_at(sch: Path, net: str) -> str:
    match = re.search(rf'\(label "{re.escape(net)}" \(at [-\d.]+ [-\d.]+ ', sch.read_text())
    assert match is not None
    return match.group(0)


def test_erc_sch_catches_missing_pwr_flag(generated, tmp_path: Path) -> None:
    bad = _mutate(
        generated["base"]["sch"], tmp_path,
        "(pin power_out line (at 0 0 0)", "(pin passive line (at 0 0 0)",
    )
    found = _rules(kicad_gen.erc(bad))
    assert {("erc_undriven_power_net", n) for n in kicad_gen.POWER_RAIL_NETS} <= found


def test_erc_sch_catches_disconnected_pin(generated, tmp_path: Path) -> None:
    sch = generated["base"]["sch"]
    anchor = _label_at(sch, "STS_DATA")
    bad = _mutate(sch, tmp_path, anchor, '(label "STS_DATA" (at 999.0 999.0 ')
    rules = {v.rule for v in kicad_gen.erc(bad)}
    assert "erc_unconnected_pin" in rules
    assert "erc_netlist_mismatch" in rules


def test_erc_sch_catches_broken_net(generated, tmp_path: Path) -> None:
    sch = generated["edge"]["sch"]
    anchor = _label_at(sch, "USB_CC1")
    bad = _mutate(sch, tmp_path, anchor, anchor.replace("USB_CC1", "USB_CC1_B"))
    found = _rules(kicad_gen.erc(bad))
    assert ("erc_single_pin_net", "USB_CC1") in found
    assert ("erc_netlist_mismatch", "USB_CC1_B") in found


def test_erc_sch_catches_wrong_version(generated, tmp_path: Path) -> None:
    ver = f"(version {kicad_gen.KICAD_SCH_VERSION})"
    bad = _mutate(generated["base"]["sch"], tmp_path, ver, "(version 20211123)")
    assert {v.rule for v in kicad_gen.erc(bad)} == {"erc_version"}


@pytest.mark.parametrize("version", ["abc", '"x"', "20231120.5"])
def test_erc_sch_reports_non_numeric_version_without_raising(
    generated, tmp_path: Path, version: str
) -> None:
    ver = f"(version {kicad_gen.KICAD_SCH_VERSION})"
    bad = _mutate(generated["base"]["sch"], tmp_path, ver, f"(version {version})")
    assert _rules(kicad_gen.erc(bad)) == {("erc_version", str(bad))}


def test_erc_net_catches_missing_pwr_flag(generated, tmp_path: Path) -> None:
    old = '(node (ref "PWR_3V3") (pin "1") (pinfunction "1") (pintype "power_out"))'
    bad = _mutate(generated["base"]["net"], tmp_path, old, old.replace("power_out", "passive"))
    assert _rules(kicad_gen.erc(bad)) == {("erc_undriven_power_net", "3V3_PICO")}


def test_erc_net_catches_sts_bus_rerouted_to_pico(generated, tmp_path: Path) -> None:
    old = '(node (ref "J_STS_H") (pin "3")'
    bad = _mutate(generated["edge"]["net"], tmp_path, old, '(node (ref "U_PICO2") (pin "12")')
    assert _rules(kicad_gen.erc(bad)) == {("erc_netlist_mismatch", "STS_DATA")}


def test_erc_net_catches_single_pin_net(generated, tmp_path: Path) -> None:
    src = generated["base"]["net"]
    line = next(ln for ln in src.read_text().splitlines() if '(ref "J_USB") (pin "A5")' in ln)
    found = _rules(kicad_gen.erc(_mutate(src, tmp_path, line + "\n", "")))
    assert found == {("erc_single_pin_net", "USB_CC1"), ("erc_netlist_mismatch", "USB_CC1")}


def test_erc_net_catches_sku_mismatch(generated) -> None:
    found = kicad_gen.erc(generated["base"]["net"], sku="edge")
    # Same copper on both SKUs: only the unpopulated Edge holdup bank differs.
    assert _rules(found) == {("erc_netlist_mismatch", n) for n in ("2S_SBC_HOLDUP", "GND")}
    assert all("C_HOLD_1.1" in v.msg or "C_HOLD_1.2" in v.msg for v in found)


def test_erc_rejects_malformed_sexpr(tmp_path: Path) -> None:
    for text in ("(kicad_sch (version 1)", "(export))", "(a) (b)"):
        bad = tmp_path / kicad_gen.SCH_NAME
        bad.write_text(text)
        with pytest.raises(ValueError):
            kicad_gen.erc(bad)


def test_erc_net_flags_malformed_node_as_parse_error(generated, tmp_path: Path) -> None:
    old = '(node (ref "J_STS_H") (pin "3")'
    bad = _mutate(generated["base"]["net"], tmp_path, old, '(node (ref "J_STS_H")')
    assert ("parse-error", "STS_DATA") in _rules(kicad_gen.erc(bad))


def test_erc_sch_flags_malformed_label_as_parse_error(generated, tmp_path: Path) -> None:
    sch = generated["base"]["sch"]
    bad = _mutate(sch, tmp_path, _label_at(sch, "STS_DATA"), '(label "STS_DATA" (at x y ')
    assert ("parse-error", "STS_DATA") in _rules(kicad_gen.erc(bad))


def test_kicad_cli_erc_absent_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kicad_gen.shutil, "which", lambda _name: None)
    assert kicad_gen.kicad_cli_erc(KICAD_DIR / kicad_gen.SCH_NAME) is None


def test_kicad_license_is_cern_ohl_p() -> None:
    text = (KICAD_DIR / "LICENSE").read_text()
    assert text.startswith("CERN Open Hardware Licence Version 2 - Permissive")
    assert "CERN-OHL-P" in text


# -- sysid_fit ----------------------------------------------------------------------
SYSID_SETS = [
    {"tau_stall_nm": 2.9, "no_load_rad_s": 5.5, "backlash_rad": 0.02, "latency_ms": 16.0},
    {"tau_stall_nm": 1.86, "no_load_rad_s": 5.2, "backlash_rad": 0.03, "latency_ms": 10.0},
    {"tau_stall_nm": 2.5, "no_load_rad_s": 6.0, "backlash_rad": 0.01, "latency_ms": 20.0},
    {"tau_stall_nm": 1.2, "no_load_rad_s": 4.0, "backlash_rad": 0.04, "latency_ms": 6.0},
    {"tau_stall_nm": 1.86, "no_load_rad_s": 5.2, "backlash_rad": 0.0, "latency_ms": 0.0},
]


@pytest.mark.parametrize("seed", [0, 1, 7])
@pytest.mark.parametrize("params", SYSID_SETS)
def test_sysid_round_trip(params: dict, seed: int) -> None:
    res = sysid_fit.fit(sysid_fit.synth(params, seed=seed))
    assert res["tau_stall_nm"] == pytest.approx(params["tau_stall_nm"], rel=0.01)
    assert res["no_load_rad_s"] == pytest.approx(params["no_load_rad_s"], rel=0.02)
    assert res["latency_ms"] == pytest.approx(params["latency_ms"], abs=0.05)
    # Fitter under-reads backlash by up to ~3.5 mrad on this synth (see report).
    assert res["backlash_rad"] == pytest.approx(params["backlash_rad"], abs=0.005)
    assert res["backlash_rad"] <= params["backlash_rad"] + 1e-6
    assert res["n_samples"] == 3000
    mode_b = res["suggested_mode_b"]
    assert mode_b["forcerange_nm"] == res["tau_stall_nm"]
    assert mode_b["delay_steps"] == round(params["latency_ms"] / 2.0)
    assert mode_b["sim_dt_s"] == sysid_fit.SIM_DT_S
    # synth kp = 15 Nm/rad; low-stall servos saturate more, biasing kp_est low (~11.4).
    assert 0.7 * 15.0 <= mode_b["kp_est"] <= 1.1 * 15.0
    assert "est." in res["est_note"]


def test_sysid_synth_deterministic_and_well_formed() -> None:
    a = sysid_fit.synth({}, seed=3)
    assert a == sysid_fit.synth({}, seed=3)
    assert a != sysid_fit.synth({}, seed=4)
    rows = list(csv.reader(io.StringIO(a)))
    assert tuple(rows[0]) == SYSID_CSV_COLUMNS
    assert len(rows) == 3001


@pytest.mark.parametrize(
    "bad", [{"tau_stall_nm": 0.0}, {"no_load_rad_s": -1.0}, {"backlash_rad": -0.01},
            {"latency_ms": -1.0}]
)
def test_sysid_synth_rejects_invalid_params(bad: dict) -> None:
    with pytest.raises(ValueError):
        sysid_fit.synth(bad)


def test_sysid_fit_accepts_path_and_str_path(tmp_path: Path) -> None:
    text = sysid_fit.synth(SYSID_SETS[1], seed=0)
    path = tmp_path / "capture.csv"
    path.write_text(text)
    expected = sysid_fit.fit(text)
    assert sysid_fit.fit(path) == expected
    assert sysid_fit.fit(str(path)) == expected


def test_sysid_fit_rejects_malformed_input(tmp_path: Path) -> None:
    text = sysid_fit.synth({}, seed=0)
    header, *body = text.splitlines()
    cols = header.split(",")
    cases = {
        "missing column": "\n".join(
            [",".join(cols[:-1]), *(",".join(r.split(",")[:-1]) for r in body)]
        ),
        "renamed column": text.replace("current_a", "current_ma", 1),
        "reordered": text.replace("pos_rad,vel_rad_s", "vel_rad_s,pos_rad", 1),
        "too few rows": "\n".join([header, *body[:10]]),
        "non-numeric": "\n".join([header, body[0].replace(body[0].split(",")[3], "nan?"), *body]),
        "header only": header + "\n",
        "comment row": "\n".join([header, "# junk", *body]),
        "inline comment": "\n".join([header, f"{body[0]}#junk", *body[1:]]),
        "blank row": "\n".join([header, *body[:10], "", *body[10:]]),
    }
    for name, bad in cases.items():
        with pytest.raises(ValueError):
            sysid_fit.fit(bad)
            pytest.fail(f"accepted malformed CSV: {name}")
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(ValueError, match="Empty"):
        sysid_fit.fit(empty)
    with pytest.raises(TypeError):
        sysid_fit.fit(42)  # type: ignore[arg-type]


def test_sysid_fit_rejects_nonfinite_bad_bus_and_idle() -> None:
    header, *body = sysid_fit.synth({}, seed=0).splitlines()

    def edit(col: int, value: str, rows: range | None = None) -> str:
        out = list(body)
        for i in rows or [500]:
            cells = out[i].split(",")
            cells[col] = value
            out[i] = ",".join(cells)
        return "\n".join([header, *out])

    for bad in ("nan", "inf"):
        with pytest.raises(ValueError, match="non-finite"):
            sysid_fit.fit(edit(6, bad))
    for bus in ("0", "-7.4"):
        with pytest.raises(ValueError, match="bus_v"):
            sysid_fit.fit(edit(7, bus))
    idle = "\n".join(
        [header, *(f"{i * 0.002},1,0,0,0,0,0.08,7.4,{i * 0.002},{i * 0.002 + 0.016}"
                   for i in range(100))]
    )
    with pytest.raises(ValueError, match="does not excite"):
        sysid_fit.fit(idle)


# -- scripts.electronics_check ------------------------------------------------------
def test_electronics_check_cli_passes() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.electronics_check"],
        cwd=ROOT, capture_output=True, text=True, check=False, timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    assert out.rstrip().endswith("0 violation(s)")
    assert "[ok] electronics (validate/budget/generate/erc)" in out
    assert "[warn - NOT ORDERABLE] pcba (pcb_gen/drc/svg/cpl)" in out
    assert "ipc net group" in out
    assert re.search(
        r"^pcba: DRC 0 violation\(s\) \| completeness 79 unplaced, 5 unrouted, 1 unfilled \| "
        r"kicad-cli (skipped|ok)",
        out,
        re.M,
    )
    assert "VIOLATION" not in out
    for sku in SKUS:
        for rail in spec.RAILS[sku]:
            assert re.search(rf"^{sku}\s+{re.escape(rail)}\s+\d+\.\d\d\s", out, re.M), (sku, rail)
    for sku, bank in (("base", 0), ("edge", 7000)):
        pattern = rf"^{sku}\s+holdup bank {bank} uF \| violations 0 \| kicad-cli (skipped|ok)$"
        assert re.search(pattern, out, re.M), sku


def test_electronics_check_pcba_reports_drc_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import electronics_check

    monkeypatch.setattr(
        electronics_check.pcb_check,
        "drc",
        lambda _p: [spec.Violation("clearance", "X/Y", "synthetic DRC bug")],
    )
    report = electronics_check.check_pcba()
    assert not report.orderable
    assert ("clearance", "X/Y") in _rules(report.violations)
    assert any("pcba: DRC 1 violation(s)" in r and "NOT ORDERABLE" in r for r in report.rows)


def test_electronics_check_fails_loudly_on_bad_rail(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import electronics_check

    monkeypatch.setitem(spec.RAILS, "base", _with_rail("base", "2S_SERVO", switched_by_estop=False))
    found, rows = electronics_check.check_electronics(("base",))
    assert ("estop_rail", "2S_SERVO") in _rules(found)
    assert any(re.match(r"base\s+2S_SERVO\s+\d+\.\d\d\s", r) for r in rows)
    assert any(
        re.match(r"base\s+holdup bank 0 uF \| violations 1 \| kicad-cli (skipped|ok)$", r)
        for r in rows
    )
