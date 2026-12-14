"""Pytest suite for Slice 4 electronics: power tree, KiCad generation/ERC, SysID fit, gate CLI."""

import csv
import io
import re
import subprocess
import sys
from pathlib import Path

import pytest

from electronics import kicad_gen, power_tree, spec, sysid_fit
from electronics.spec import SYSID_CSV_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
KICAD_DIR = ROOT / "electronics" / "kicad"
SKUS = spec.SKUS
SPDX = "SPDX-License-Identifier: CERN-OHL-P-2.0"


def _rules(violations) -> set[tuple[str, str]]:
    return {(v.rule, v.where) for v in violations}


def _with_rail(sku: str, name: str, **changes) -> dict:
    return {**spec.RAILS[sku], name: spec.RAILS[sku][name]._replace(**changes)}


def _with_net(sku: str, name: str, pins: tuple[str, ...]) -> dict:
    return {**spec.NETS[sku], name: pins}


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
    rails, eff, v_batt = spec.RAILS[sku], 0.90, spec.RAILS[sku]["2S_BATT"].nominal_v
    for field in ("load_cont_a", "load_peak_a"):
        direct = getattr(rails["2S_SERVO"], field)
        converted = sum(
            getattr(rails[n], field) * rails[n].nominal_v / (eff * v_batt)
            for n in ("5V_ANTENNA_BEC", "5V_SBC")
        )
        assert direct + converted <= getattr(rails["2S_BATT"], field)


def test_budget_base_has_no_holdup() -> None:
    b = power_tree.budget("base")
    assert b["holdup_uF"] == b["holdup_bank_uF"] == b["holdup_ms_at_peak"] == 0.0
    assert b["total_power_cont_w"] == pytest.approx(7.4 * 10.5)


def test_budget_edge_holdup_math() -> None:
    b = power_tree.budget("edge")
    p_in = 5.1 * 4.5 / 0.90  # Pi 5 5V_SBC peak through 90% buck = 25.5 W
    dv2 = 6.6**2 - 5.5**2
    assert b["holdup_input_power_peak_w"] == pytest.approx(25.5, abs=1e-3)
    assert power_tree.EDGE_HOLDUP_TARGET_S == pytest.approx(0.0015)
    assert b["holdup_uF"] == pytest.approx(2 * p_in * 0.0015 / dv2 * 1e6, abs=0.1)
    assert b["holdup_uF"] == pytest.approx(5747.6, abs=0.1)
    assert power_tree.EDGE_HOLDUP_INSTALLED_UF == 6600.0  # 2 x 3300 uF 16V
    assert b["holdup_bank_uF"] == power_tree.EDGE_HOLDUP_INSTALLED_UF
    assert b["holdup_ms_at_peak"] == pytest.approx(0.5 * 0.0066 * dv2 / p_in * 1000, abs=0.01)
    assert b["holdup_ms_at_peak"] == pytest.approx(1.72, abs=0.005)
    assert b["holdup_ms_at_peak"] >= power_tree.EDGE_HOLDUP_TARGET_MS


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


def test_validate_catches_pico_gpio_on_estop_switch() -> None:
    nets = _with_net("base", "ESTOP_SENSE", ("U_PICO2.GP8", "SW_ESTOP.1", "R5_ESTOP_PU.2"))
    found = _rules(power_tree.validate("base", nets=nets))
    assert ("estop_pico_isolation", "ESTOP_SENSE") in found
    assert ("estop_netlist", "ESTOP_SENSE") in found


def test_validate_catches_pico_gpio_on_servo_rail() -> None:
    nets = _with_net("base", "2S_SERVO", (*spec.NETS["base"]["2S_SERVO"], "U_PICO2.GP9"))
    assert ("estop_pico_isolation", "2S_SERVO") in _rules(power_tree.validate("base", nets=nets))


def test_validate_catches_sw_estop_off_servo_path() -> None:
    nets = _with_net("base", "2S_SERVO", ("J_STS_BUS.VCC", "U_ANT_BEC.VIN", "PWR_2S_SERVO.1"))
    assert ("estop_netlist", "2S_SERVO") in _rules(power_tree.validate("base", nets=nets))


@pytest.mark.parametrize("sku", SKUS)
def test_validate_catches_sts_data_on_pico(sku: str) -> None:
    nets = _with_net(sku, "STS_DATA", (*spec.NETS[sku]["STS_DATA"], "U_PICO2.GP9"))
    found = power_tree.validate(sku, nets=nets)
    assert {v.rule for v in found} == {"sts_bus_isolation"}
    assert all(v.where == "STS_DATA" for v in found)


def test_validate_catches_sts_data_bridged_to_pico_uart() -> None:
    nets = _with_net("base", "PICO_UART_TX", ("U_PICO2.GP0", "J_SBC.UART_RX", "J_STS_BUS.DATA"))
    assert ("sts_bus_isolation", "PICO_UART_TX") in _rules(power_tree.validate("base", nets=nets))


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
    # 11 A > 9.24 A continuous but < 1.25x derating (11.55 A); peak cut so only margin trips.
    rails = _with_rail("base", "2S_SERVO", fuse_a=11.0, load_peak_a=11.0)
    found = power_tree.validate("base", rails=rails)
    assert [(v.rule, v.where) for v in found] == [("fuse_sizing", "2S_SERVO")]
    assert "1.25x" in found[0].msg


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
    monkeypatch.setattr(power_tree, "EDGE_HOLDUP_INSTALLED_UF", 4_000.0)  # < 5747.6 uF required
    assert _rules(power_tree.validate("edge")) == {("edge_holdup", "2S_SBC_HOLDUP")}
    assert power_tree.validate("base") == []


def test_validate_edge_catches_missing_holdup_caps() -> None:
    nets = _with_net("edge", "2S_BATT", spec.NETS["base"]["2S_BATT"])
    found = power_tree.validate("edge", nets=nets)
    assert {(v.rule, v.where) for v in found} == {("edge_holdup", "2S_BATT")}
    assert len(found) == 2


def _move_pin(sku: str, pin: str, src: str, dst: str) -> dict:
    nets = _with_net(sku, src, tuple(p for p in spec.NETS[sku][src] if p != pin))
    return {**nets, dst: (*spec.NETS[sku][dst], pin)}


@pytest.mark.parametrize("pin", ["C_HOLDUP_1.1", "U_SBC_BUCK.VIN"])
@pytest.mark.parametrize("dst", ["2S_BATT", "2S_SERVO"])
def test_validate_edge_catches_holdup_bypassing_isolation(pin: str, dst: str) -> None:
    nets = _move_pin("edge", pin, "2S_SBC_HOLDUP", dst)
    found = _rules(power_tree.validate("edge", nets=nets))
    assert found == {("edge_holdup", dst), ("edge_holdup", "2S_SBC_HOLDUP")}


@pytest.mark.parametrize(
    ("net", "pin"),
    [("2S_BATT", "F_SBC.1"), ("2S_SBC_FUSED", "D_SBC_OR.A"), ("2S_SBC_HOLDUP", "D_SBC_OR.K")],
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
    out = tmp_path_factory.mktemp("kicad")
    return {sku: kicad_gen.generate(out, sku) for sku in SKUS}


@pytest.mark.parametrize("sku", SKUS)
@pytest.mark.parametrize("kind", ["sch", "bom", "net"])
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


@pytest.mark.parametrize("sku", SKUS)
def test_bom_contents(generated, sku: str) -> None:
    rows = list(csv.DictReader(generated[sku]["bom"].open()))
    refs = [r["Reference"] for r in rows]
    assert refs == sorted(refs)
    assert {r["SKU"] for r in rows} == {sku}
    assert not any(ref.startswith("PWR_") for ref in refs)  # PWR_FLAGs are not BOM items
    assert ("C_HOLDUP_1" in refs) is (sku == "edge")
    net_refs = {p.split(".")[0] for pins in spec.NETS[sku].values() for p in pins}
    assert set(refs) == {r for r in net_refs if not r.startswith("PWR_")}


def test_generate_rejects_unknown_sku(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown SKU"):
        kicad_gen.generate(tmp_path, "pro")


@pytest.mark.parametrize("sku", SKUS)
@pytest.mark.parametrize("kind", ["sch", "net"])
def test_erc_clean(generated, sku: str, kind: str) -> None:
    assert kicad_gen.erc(generated[sku][kind]) == []
    assert kicad_gen.erc(KICAD_DIR / generated[sku][kind].name, sku=sku) == []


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
    anchor = _label_at(sch, "FAULT_LED_A")
    bad = _mutate(sch, tmp_path, anchor, anchor.replace("FAULT_LED_A", "FAULT_LED_B"))
    found = _rules(kicad_gen.erc(bad))
    assert ("erc_single_pin_net", "FAULT_LED_A") in found
    assert ("erc_netlist_mismatch", "FAULT_LED_B") in found


def test_erc_sch_catches_wrong_version(generated, tmp_path: Path) -> None:
    ver = f"(version {kicad_gen.KICAD_SCH_VERSION})"
    bad = _mutate(generated["base"]["sch"], tmp_path, ver, "(version 20211123)")
    assert {v.rule for v in kicad_gen.erc(bad)} == {"erc_version"}


def test_erc_net_catches_missing_pwr_flag(generated, tmp_path: Path) -> None:
    old = '(node (ref "PWR_3V3") (pin "1") (pinfunction "1") (pintype "power_out"))'
    bad = _mutate(generated["base"]["net"], tmp_path, old, old.replace("power_out", "passive"))
    assert _rules(kicad_gen.erc(bad)) == {("erc_undriven_power_net", "3V3_PICO")}


def test_erc_net_catches_sts_bus_rerouted_to_pico(generated, tmp_path: Path) -> None:
    old = '(node (ref "U_USBTTL") (pin "DATA")'
    bad = _mutate(generated["edge"]["net"], tmp_path, old, '(node (ref "U_PICO2") (pin "GP9")')
    assert _rules(kicad_gen.erc(bad)) == {("erc_netlist_mismatch", "STS_DATA")}


def test_erc_net_catches_single_pin_net(generated, tmp_path: Path) -> None:
    src = generated["base"]["net"]
    line = next(ln for ln in src.read_text().splitlines() if '(ref "J_STS_BUS") (pin "DATA")' in ln)
    found = _rules(kicad_gen.erc(_mutate(src, tmp_path, line + "\n", "")))
    assert ("erc_single_pin_net", "STS_DATA") in found
    assert ("erc_netlist_mismatch", "STS_DATA") in found


def test_erc_net_catches_sku_mismatch(generated) -> None:
    found = kicad_gen.erc(generated["base"]["net"], sku="edge")
    # Edge requires the isolated 2S_SBC_HOLDUP power net, which Base lacks.
    assert {v.rule for v in found} == {"erc_netlist_mismatch", "erc_missing_power_net"}
    assert ("erc_missing_power_net", "2S_SBC_HOLDUP") in _rules(found)
    assert {v.where for v in found} == {"2S_BATT", "GND", "2S_SBC_FUSED", "2S_SBC_HOLDUP"}


def test_erc_rejects_malformed_sexpr(tmp_path: Path) -> None:
    for text in ("(kicad_sch (version 1)", "(export))", "(a) (b)"):
        bad = tmp_path / "base.kicad_sch"
        bad.write_text(text)
        with pytest.raises(ValueError):
            kicad_gen.erc(bad)


def test_erc_net_flags_malformed_node_as_parse_error(generated, tmp_path: Path) -> None:
    old = '(node (ref "U_USBTTL") (pin "DATA")'
    bad = _mutate(generated["base"]["net"], tmp_path, old, '(node (ref "U_USBTTL")')
    assert ("parse-error", "STS_DATA") in _rules(kicad_gen.erc(bad))


def test_erc_sch_flags_malformed_label_as_parse_error(generated, tmp_path: Path) -> None:
    sch = generated["base"]["sch"]
    bad = _mutate(sch, tmp_path, _label_at(sch, "STS_DATA"), '(label "STS_DATA" (at x y ')
    assert ("parse-error", "STS_DATA") in _rules(kicad_gen.erc(bad))


def test_kicad_cli_erc_absent_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kicad_gen.shutil, "which", lambda _name: None)
    assert kicad_gen.kicad_cli_erc(KICAD_DIR / "base.kicad_sch") is None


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
    assert "VIOLATION" not in out
    for sku in SKUS:
        for rail in spec.RAILS[sku]:
            assert re.search(rf"^{sku}\s+{re.escape(rail)}\s+\d+\.\d\d\s", out, re.M), (sku, rail)
    for sku, bank in (("base", 0), ("edge", 6600)):
        pattern = rf"^{sku}\s+holdup bank {bank} uF \| violations 0 \| kicad-cli (skipped|ok)$"
        assert re.search(pattern, out, re.M), sku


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
