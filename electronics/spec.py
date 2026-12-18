# SPDX-License-Identifier: Apache-2.0
"""Shared hardware electrical, pinout, and schematic netlist contracts (ADR-0001 Slice 4)."""

import re
from typing import NamedTuple

SKUS: tuple[str, ...] = ("base", "edge")
RP2350_E9_MAX_PULLDOWN_OHMS = 8200
SYSID_CSV_COLUMNS: tuple[str, ...] = (
    "t_s",
    "servo_id",
    "cmd_pos_rad",
    "pos_rad",
    "vel_rad_s",
    "load_raw",
    "current_a",
    "bus_v",
    "tx_t_s",
    "rx_t_s",
)
ESTOP_COIL_A = 0.180  # HF161F/05-HT 5 V 27.8 ohm coil, drawn from 5V_SBC (est.).
ESTOP_RELAY_MAX_A = 30.0  # HF161F/05-HT DC contact rating (datasheet).
HOLDUP_CAP_UF = 1000.0  # One Edge holdup can, 16 V SMD 10 x 10.2 mm.
HOLDUP_CAP_COUNT = 7
HOLDUP_REFS: tuple[str, ...] = tuple(f"C_HOLD_{i}" for i in range(1, HOLDUP_CAP_COUNT + 1))


class Violation(NamedTuple):
    """Single electrical safety, E9 erratum, or schematic ERC violation."""

    rule: str
    where: str
    msg: str


class Rail(NamedTuple):
    """Parametric DC power rail specification (`est.` pending bench measurement)."""

    name: str
    nominal_v: float
    min_v: float
    max_v: float
    load_cont_a: float
    load_peak_a: float
    upstream: str | None
    switched_by_estop: bool
    wire_awg: int
    wire_len_m: float
    fuse_a: float
    notes: str


class PinSpec(NamedTuple):
    """Pi Pico 2 (RP2350) GPIO assignment and external pull resistor requirement."""

    gpio: int
    mode: str
    net: str
    pull_ohms: int | None
    pull_to: str | None


class Pin(NamedTuple):
    """Logical component pin and the footprint pads that carry it."""

    name: str
    pads: tuple[str, ...]
    etype: str  # power_in, input, output, bidirectional, passive


class PartMeta(NamedTuple):
    """Catalog entry for one refdes on the carrier board."""

    ref: str
    value: str
    mpn: str
    lcsc: str
    footprint: str
    description: str
    asm: str  # "smt" (JLCPCB assembly), "tht" (hand soldered), "kit" (plug-in module)
    jlc_rot: int  # JLCPCB placement rotation offset in degrees (est.: check the preview).
    dnp_skus: frozenset[str]
    pins: tuple[Pin, ...]


PICO_PINS: dict[str, PinSpec] = {
    "host_uart_tx": PinSpec(0, "uart_tx", "PICO_UART_TX", None, None),
    "host_uart_rx": PinSpec(1, "uart_rx", "PICO_UART_RX", None, None),
    "left_antenna_pwm": PinSpec(2, "pwm_out", "ANT_L_PWM", None, None),
    "right_antenna_pwm": PinSpec(3, "pwm_out", "ANT_R_PWM", None, None),
    "bno085_sda": PinSpec(4, "i2c_sda", "I2C_SDA", 4700, "3V3_PICO"),
    "bno085_scl": PinSpec(5, "i2c_scl", "I2C_SCL", 4700, "3V3_PICO"),
    "left_foot_sw": PinSpec(6, "input", "FOOT_SW_L", 10000, "3V3_PICO"),
    "right_foot_sw": PinSpec(7, "input", "FOOT_SW_R", 10000, "3V3_PICO"),
    "estop_sense": PinSpec(8, "input", "ESTOP_SENSE", 10000, "3V3_PICO"),
    "fault_led": PinSpec(25, "output", "FAULT_LED", None, None),
}
# DEV-2: GP25 drives the LED on the Pico module and never reaches the carrier board.
ONBOARD_NETS = frozenset({"FAULT_LED"})


_SHARED_RAILS: dict[str, Rail] = {
    "2S_SERVO": Rail(
        "2S_SERVO", 7.4, 6.4, 8.4, 9.60, 16.70, "2S_BATT", True, 16, 0.30, 20.0,
        "14x STS3215 + 5V_ANTENNA_BEC post-E-stop: 30% cont / 50% peak est.; K_ESTOP 30 A.",
    ),
    "5V_ANTENNA_BEC": Rail(
        "5V_ANTENNA_BEC", 5.0, 4.8, 5.25, 0.40, 1.50, "2S_SERVO", True, 20, 0.20, 3.0,
        "Dedicated 5-6V BEC for 2x MG90S post-E-stop (est.)",
    ),
    "3V3_PICO": Rail(
        "3V3_PICO", 3.3, 3.15, 3.45, 0.08, 0.15, "5V_SBC", False, 22, 0.08, 0.5,
        "Pico 2 onboard buck + BNO085 + E9 pull-ups (est.)",
    ),
}


def _sku_rails(batt: Rail, sbc: Rail) -> dict[str, Rail]:
    return {
        "2S_BATT": batt,
        "2S_SERVO": _SHARED_RAILS["2S_SERVO"],
        "5V_ANTENNA_BEC": _SHARED_RAILS["5V_ANTENNA_BEC"],
        "5V_SBC": sbc,
        "3V3_PICO": _SHARED_RAILS["3V3_PICO"],
    }


def _sbc_rail(
    min_v: float, cont_a: float, peak_a: float, awg: int, len_m: float, fuse_a: float, notes: str
) -> Rail:
    """5V_SBC rail: the SBC load plus the E-stop relay coil that hangs off the same buck."""
    return Rail(
        "5V_SBC", 5.1, min_v, 5.25, round(cont_a + ESTOP_COIL_A, 3),
        round(peak_a + ESTOP_COIL_A, 3), "2S_BATT", False, awg, len_m, fuse_a, notes,
    )


RAILS: dict[str, dict[str, Rail]] = {
    "base": _sku_rails(
        Rail(
            "2S_BATT", 7.4, 6.6, 8.4, 10.5, 18.5, None, False, 16, 0.25, 20.0,
            "2S LiPo XT60 main feed (est.)",
        ),
        _sbc_rail(
            4.9, 0.60, 1.20, 22, 0.25, 3.0,
            "Pi Zero 2W + K_ESTOP coil, 5V pre-E-stop rail for continuous logging (est.)",
        ),
    ),
    "edge": _sku_rails(
        Rail(
            "2S_BATT", 7.4, 6.6, 8.4, 13.0, 22.0, None, False, 14, 0.25, 25.0,
            "2S LiPo XT60 main feed + F_SBC/ORing holdup feed (est.)",
        ),
        _sbc_rail(
            4.95, 2.20, 4.50, 18, 0.20, 7.0,
            "Pi 5 4GB + cooler + K_ESTOP coil on a 5V 5A buck with bulk holdup caps (est.)",
        ),
    ),
}

# LCSC C-numbers below are catalog-verified est.; confirm live JLCPCB stock and 3D orientation
# before ordering.
_R_LCSC = {
    "4.7k": "C23162", "5.1k": "C23186", "10k": "C25804", "53.6k": "C2930115",
    "75k": "C23242", "100k": "C25803",
}
_C_PARTS = {
    "10nF": ("C57112", "Capacitor_SMD:C_0603_1608Metric"),
    "100nF": ("C14663", "Capacitor_SMD:C_0603_1608Metric"),
    "1uF": ("C15849", "Capacitor_SMD:C_0603_1608Metric"),
    "22uF": ("C45783", "Capacitor_SMD:C_0805_2012Metric"),
}
_HEADER = "Connector_PinHeader_2.54mm:PinHeader_1x0{n}_P2.54mm_Vertical"


def _pins(**by_etype: str) -> tuple[Pin, ...]:
    """Parse ``etype="NAME=pad,pad NAME=pad"`` groups into pins."""
    return tuple(
        Pin(name, tuple(pads.split(",")), etype)
        for etype, group in by_etype.items()
        for name, pads in (item.split("=") for item in group.split())
    )


def _part(
    ref: str, value: str, mpn: str, lcsc: str, footprint: str, description: str,
    pins: tuple[Pin, ...], asm: str = "smt", rot: int = 0, dnp: tuple[str, ...] = (),
) -> PartMeta:
    if asm not in {"smt", "tht", "kit"}:
        raise ValueError(f"{ref}: asm must be smt, tht or kit, got {asm!r}")
    if len({p.name for p in pins}) != len(pins):
        raise ValueError(f"{ref}: duplicate pin name")
    pads = [pad for p in pins for pad in p.pads]
    if len(set(pads)) != len(pads):
        raise ValueError(f"{ref}: duplicate pad")
    if asm == "smt" and not re.fullmatch(r"C\d+", lcsc):
        raise ValueError(f"{ref}: SMT part needs an LCSC C-number, got {lcsc!r}")
    return PartMeta(ref, value, mpn, lcsc, footprint, description, asm, rot, frozenset(dnp), pins)


_TWO_PIN = _pins(passive="1=1 2=2")
_DIODE = _pins(passive="K=1 A=2")


def _res(ref: str, value: str, description: str) -> PartMeta:
    return _part(ref, value, "", _R_LCSC[value], "Resistor_SMD:R_0603_1608Metric", description,
                 _TWO_PIN)


def _cap(ref: str, value: str, description: str) -> PartMeta:
    lcsc, footprint = _C_PARTS[value]
    return _part(ref, value, "", lcsc, footprint, description, _TWO_PIN)


def _inductor(ref: str) -> PartMeta:
    return _part(ref, "3.3uH", "FXL0630-3R3-M", "C167219", "Inductor_SMD:L_Changjiang_FXL0630",
                 "3.3 uH 8.5 A / 9.5 A sat buck inductor", _TWO_PIN)


def _buck_input(rail: str, en_bot: str) -> list[PartMeta]:
    return [
        _cap(f"C_{rail}_IN", "22uF", f"{rail} buck input capacitor"),
        _cap(f"C_{rail}_HF", "100nF", f"{rail} buck input HF bypass"),
        _res(f"R_{rail}_EN", "10k", f"{rail} buck enable divider top to VIN"),
        _res(f"R_{rail}_EN_B", en_bot, f"{rail} buck enable divider bottom to GND"),
    ]


def _buck_output(rail: str, caps: int, top: str) -> list[PartMeta]:
    """Bootstrap cap, inductor, output bank and feedback divider shared by both bucks."""
    return [
        _cap(f"C_{rail}_BST", "100nF", f"{rail} buck bootstrap capacitor"),
        _inductor(f"L_{rail}"),
        *(_cap(f"C_{rail}_OUT{i}", "22uF", f"{rail} buck output capacitor")
          for i in range(1, caps + 1)),
        _res(f"R_FB_{rail}_T", top, f"{rail} feedback divider top"),
        _res(f"R_FB_{rail}_B", "10k", f"{rail} feedback divider bottom"),
    ]


def _sbc_buck() -> list[PartMeta]:
    """TPS54620: 0.800 V x (1 + 53.6k/10k) = 5.088 V; 10k/4.7k EN divider keeps V_EN <= 2.69 V."""
    return [
        *_buck_input("SBC", "4.7k"),
        _part("U_SBC_BUCK", "TPS54620", "TPS54620RGYR", "C29438",
              "Package_DFN_QFN:Texas_S-PVQFN-N14_EP2.05x2.05mm",
              "4.5-17 V to 5.09 V 6 A 98%-duty synchronous buck",
              _pins(power_in="GND=2,3,15 VIN=4,5,6", input="EN=10", output="PWRGD=14",
                    passive="RT=1 VSENSE=7 COMP=8 SS=9 PH=11,12 BOOT=13")),
        _res("R_SBC_RT", "100k", "SBC buck switching frequency resistor"),
        _cap("C_SBC_SS", "10nF", "SBC buck soft-start capacitor"),
        _res("R_SBC_COMP", "10k", "SBC buck compensation resistor"),
        _cap("C_SBC_COMP", "10nF", "SBC buck compensation capacitor"),
        _res("R_SBC_PG", "100k", "SBC buck power-good pull-up to 5V_SBC"),
        *_buck_output("SBC", 3, "53.6k"),
    ]


def _ant_buck() -> list[PartMeta]:
    """SY8113B: 0.600 V x (1 + 75k/10k) = 5.10 V; 10k/10k EN divider keeps V_EN <= 4.20 V."""
    return [
        *_buck_input("ANT", "10k"),
        _part("U_ANT_BEC", "SY8113B", "SY8113BADC", "C78989", "Package_TO_SOT_SMD:TSOT-23-6",
              "4.5-18 V to 5.10 V 3 A >90%-duty synchronous buck",
              _pins(power_in="GND=2 VIN=5", input="EN=4", passive="BS=1 FB=3 SW=6"), rot=180),
        *_buck_output("ANT", 2, "75k"),
    ]


def _sts(ref: str, description: str, dnp: tuple[str, ...] = ()) -> PartMeta:
    return _part(ref, "STS3215_BUS", "", "",
                 "Connector_JST:JST_XH_S3B-XH-A_1x03_P2.50mm_Horizontal", description,
                 _pins(power_in="VCC=2 GND=1", bidirectional="DATA=3"), "tht", dnp=dnp)


def _header(ref: str, value: str, description: str, pins: tuple[Pin, ...]) -> PartMeta:
    count = sum(len(p.pads) for p in pins)
    return _part(ref, value, "", "", _HEADER.format(n=count), description, pins, "tht")


def _conn(
    ref: str, value: str, footprint: str, description: str, pins: tuple[Pin, ...]
) -> PartMeta:
    """Hand-soldered keyed connector, so tethers and harnesses cannot be cross-plugged."""
    return _part(ref, value, "", "", footprint, description, pins, "tht")


def _catalog(sku: str) -> dict[str, PartMeta]:
    rails = RAILS[sku]
    sbc_fuse = {"base": ("0451003.MRL", "C13982"), "edge": ("0451007.MRL", "C99548")}[sku]
    fuse_2410 = "Fuse:Fuse_Littelfuse-NANO2-451_453"
    parts = [
        # Battery input, reverse-polarity FET and latching E-stop relay.
        _part("J_BATT", "XT60_2S_LIPO", "XT60-M", "",
              "Connector_AMASS:AMASS_XT60-M_1x02_P7.20mm_Vertical", "2S LiPo XT60 battery input",
              _TWO_PIN, "tht"),
        _part("F_MAIN", f"{rails['2S_BATT'].fuse_a:g}A", "", "",
              "Fuse:Fuseholder_Blade_Mini_Keystone_3568", "Main battery mini blade fuse",
              _TWO_PIN, "tht"),
        _part("Q_RP", "AON6407", "AON6407", "C7603355", "Package_TO_SOT_SMD:TDSON-8-1",
              "P-FET reverse-polarity protection, -30 V",
              _pins(passive="D=5 S=1,2,3 G=4")),
        _part("D_ZRP", "BZT52C12", "BZT52C12", "C173429", "Diode_SMD:D_SOD-123",
              "12 V gate clamp for Q_RP", _DIODE),
        _res("R_RPG", "10k", "Q_RP gate pull-down"),
        _part("K_ESTOP", "HF161F/05-HT", "HF161F/05-HT", "",
              "Relay_THT:Relay_SPST_Hongfa_HF161F_30A",
              "E-stop relay, 5 V 180 mA coil, 30 A DC contact (est.)",
              _pins(passive="COIL+=A1 COIL-=A2 COM=11 NO=14"), "tht"),
        _part("D_K", "M7", "M7", "C95872", "Diode_SMD:D_SMA", "Relay coil flyback diode", _DIODE),
        _part("F_COIL", "500mA_PTC", "SMD1206P050TF", "C106264", "Fuse:Fuse_1206_3216Metric",
              "E-stop loop PTC, 0.50 A hold / 1.00 A trip", _TWO_PIN),
        _conn("J_ESTOP", "ESTOP_TETHER_4P",
              "Connector_JST:JST_XH_B4B-XH-A_1x04_P2.50mm_Vertical",
              "Latching E-stop tether: NC coil loop plus NO aux sense",
              _pins(passive="NC_IN=1 NC_OUT=2 AUX_NO=3 AUX_GND=4")),
        # SBC supply: fuse, ideal-diode ORing, Edge holdup bank and 6 A buck.
        _part("F_SBC", f"{rails['5V_SBC'].fuse_a:g}A", sbc_fuse[0], sbc_fuse[1], fuse_2410,
              "SBC buck and holdup feed fuse", _TWO_PIN),
        _part("U_OR", "LM74700", "LM74700QDBVRQ1", "C2941042", "Package_TO_SOT_SMD:SOT-23-6",
              "Ideal diode controller for SBC holdup reverse isolation",
              _pins(passive="VCAP=1 CATHODE=4 ANODE=6", power_in="GND=2", input="EN=3",
                    output="GATE=5"), rot=180),
        _part("Q_OR", "AON6354", "AON6354", "C404363", "Package_TO_SOT_SMD:TDSON-8-1",
              "N-FET ideal diode pass element, 30 V", _pins(passive="S=1,2,3 G=4 D=5")),
        _cap("C_OR_VCAP", "100nF", "Ideal diode charge-pump capacitor"),
        *(
            _part(ref, f"{HOLDUP_CAP_UF:g}uF_16V", "RVT1C102M1010", "C3359",
                  "Capacitor_SMD:CP_Elec_10x10.5", "Edge 2S buck input holdup capacitor",
                  _TWO_PIN, rot=180, dnp=("base",))
            for ref in HOLDUP_REFS
        ),
        *_sbc_buck(),
        _conn("J_SBC_PWR", "SBC_5V",
              "Connector_Molex:Molex_Micro-Fit_3.0_43650-0400_1x04_P3.00mm_Horizontal",
              "SBC 5 V power connector", _pins(power_in="5V=1,2 GND=3,4")),
        _conn("J_SBC_UART", "SBC_UART", "Connector_JST:JST_PH_B3B-PH-K_1x03_P2.00mm_Vertical",
              "SBC UART connector to Pico 2",
              _pins(power_in="GND=1", input="UART_RX=2", output="UART_TX=3")),
        # Antenna BEC (post-E-stop) and MG90S headers.
        _part("F_ANT", "3A", "0451003.MRL", "C13982", fuse_2410, "Antenna BEC fuse", _TWO_PIN),
        *_ant_buck(),
        *(
            _header(f"J_ANT_{side}", f"MG90S_{side}", f"{name} antenna MG90S servo header",
                    _pins(input="PWM=1", power_in="VCC=2 GND=3"))
            for side, name in (("L", "Left"), ("R", "Right"))
        ),
        # Pico 2, IMU and foot switches.
        _part("D_VSYS", "B5819W", "B5819W", "C8598", "Diode_SMD:D_SOD-123",
              "DEV-1: Pico VSYS back-feed blocking Schottky", _DIODE),
        _part("U_PICO2", "RPi_Pico_2_RP2350", "", "", "Module:RaspberryPi_Pico_Common_THT",
              "Raspberry Pi Pico 2 sensor and antenna coprocessor",
              (
                  *_pins(power_in="VSYS=39 GND=3,8,13,18,23,28,33,38", passive="3V3=36"),
                  *_pins(output="GP0=1"),
                  *_pins(input="GP1=2"),
                  *_pins(output="GP2=4 GP3=5"),
                  *_pins(bidirectional="GP4=6"),
                  *_pins(output="GP5=7"),
                  *_pins(input="GP6=9 GP7=10 GP8=11"),
              ),
              "kit"),
        _part("U_BNO085", "BNO085_IMU", "Adafruit 4754", "", _HEADER.format(n=6),
              "BNO085 9-DoF IMU breakout",
              _pins(power_in="VCC=1 GND=3", input="SCL=4", bidirectional="SDA=5"), "kit"),
        _cap("C_IMU", "100nF", "IMU supply bypass"),
        *(
            _res(ref, f"{PICO_PINS[key].pull_ohms / 1000:g}k",
                 f"{PICO_PINS[key].net} external pull-up to 3V3_PICO")
            for ref, key in (
                ("R1_SDA", "bno085_sda"), ("R2_SCL", "bno085_scl"),
                ("R3_FOOT_L", "left_foot_sw"), ("R4_FOOT_R", "right_foot_sw"),
                ("R5_ESTOP_PU", "estop_sense"),
            )
        ),
        *(
            _conn(f"J_FOOT_{side}", f"FOOT_SW_{side}",
                  "Connector_JST:JST_PH_B2B-PH-K_1x02_P2.00mm_Vertical",
                  f"{name} foot contact switch connector", _pins(passive="1=1 2=2"))
            for side, name in (("L", "Left"), ("R", "Right"))
        ),
        # Echo-free half-duplex USB-TTL bridge for the STS bus (SBC only, never the Pico 2).
        _part("J_USB", "USB_C", "TYPE-C-31-M-12", "C5337088",
              "Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12", "USB-C 16P to the SBC",
              _pins(passive="VBUS=A4,A9,B4,B9 GND=A1,A12,B1,B12 CC1=A5 CC2=B5 "
                    "DP=A6,B6 DM=A7,B7 SHIELD=S1"), rot=180),
        _res("R_CC1", "5.1k", "USB-C CC1 device pull-down"),
        _res("R_CC2", "5.1k", "USB-C CC2 device pull-down"),
        _part("U_ESD", "USBLC6-2SC6", "USBLC6-2SC6", "C7519", "Package_TO_SOT_SMD:SOT-23-6",
              "USB data ESD protection",
              _pins(passive="IO1=1,6 IO2=3,4", power_in="GND=2 VBUS=5"), rot=180),
        _part("U_USBTTL", "CH343P", "CH343P", "C2846043",
              "Package_DFN_QFN:QFN-16-1EP_3x3mm_P0.5mm_EP1.7x1.7mm",
              "USB to UART bridge with TNOW direction output",
              _pins(power_in="VIO=1 GND=2,17 VDD5=3", output="TXD=4 TNOW=12", input="RXD=5 VBUS=9",
                    passive="V3=6", bidirectional="UD+=7 UD-=8"), rot=270),
        _cap("C_USB", "1uF", "5V_USB bulk capacitor"),
        _cap("C_VDD5", "100nF", "CH343P VDD5 bypass"),
        _cap("C_V3", "100nF", "CH343P V3 regulator capacitor"),
        _res("R_TNOW", "4.7k", "TNOW strap: half-duplex TX-active mode"),
        _part("U_TXDRV", "74AHCT1G126", "SN74AHCT1G126DBVR", "C163712",
              "Package_TO_SOT_SMD:SOT-23-5", "STS bus transmit buffer (OE = TNOW)",
              _pins(input="OE=1 A=2", power_in="GND=3 VCC=5", output="Y=4"), rot=180),
        _cap("C_TXDRV", "100nF", "Transmit buffer bypass"),
        _part("U_RXGATE", "74LVC1G125", "SN74LVC1G125DBVR", "C12046",
              "Package_TO_SOT_SMD:SOT-23-5", "STS bus receive gate (/OE = TNOW)",
              _pins(input="OE_N=1 A=2", power_in="GND=3 VCC=5", passive="Y=4"), rot=180),
        _cap("C_RXGATE", "100nF", "Receive gate bypass"),
        _res("R_RXD", "10k", "RXD idle-high pull-up while the gate is off"),
        _res("R_STS_PU", "10k", "STS_DATA idle-high pull-up"),
        _sts("J_STS_L", "STS3215 bus: left leg chain"),
        _sts("J_STS_R", "STS3215 bus: right leg chain"),
        _sts("J_STS_H", "STS3215 bus: neck and head chain"),
        _sts("J_STS_L2", "STS3215 bus: left leg spare chain (GAP-6)", SKUS),
        _sts("J_STS_R2", "STS3215 bus: right leg spare chain (GAP-6)", SKUS),
    ]
    catalog = {p.ref: p for p in parts}
    if len(catalog) != len(parts):
        raise ValueError("Duplicate refdes in the part catalog")
    return catalog


PARTS: dict[str, dict[str, PartMeta]] = {sku: _catalog(sku) for sku in SKUS}
DNP: dict[str, frozenset[str]] = {
    sku: frozenset(ref for ref, part in PARTS[sku].items() if sku in part.dnp_skus) for sku in SKUS
}

# Canonical dual-SKU carrier netlist. "PWR_*.1" entries are KiCad power flags, not parts.
BOARD_NETS: dict[str, tuple[str, ...]] = {
    net: tuple(pins.split())
    for net, pins in {
        "2S_BATT": "J_BATT.1 F_MAIN.1 F_SBC.1 PWR_2S_BATT.1",
        "2S_FUSED": "F_MAIN.2 Q_RP.D",
        "RP_GATE": "Q_RP.G D_ZRP.A R_RPG.1",
        "2S_PROTECTED": "Q_RP.S D_ZRP.K K_ESTOP.COM",
        "2S_SERVO": "K_ESTOP.NO J_STS_L.VCC J_STS_R.VCC J_STS_H.VCC J_STS_L2.VCC J_STS_R2.VCC "
        "F_ANT.1 PWR_2S_SERVO.1",
        "2S_ANT_FUSED": "F_ANT.2 U_ANT_BEC.VIN C_ANT_IN.1 C_ANT_HF.1 R_ANT_EN.1 PWR_2S_ANT.1",
        "EN_ANT": "R_ANT_EN.2 R_ANT_EN_B.1 U_ANT_BEC.EN",
        "BST_ANT": "U_ANT_BEC.BS C_ANT_BST.1",
        "SW_ANT": "U_ANT_BEC.SW C_ANT_BST.2 L_ANT.1",
        "FB_ANT": "U_ANT_BEC.FB R_FB_ANT_T.2 R_FB_ANT_B.1",
        "5V_ANTENNA_BEC": "L_ANT.2 C_ANT_OUT1.1 C_ANT_OUT2.1 R_FB_ANT_T.1 J_ANT_L.VCC J_ANT_R.VCC "
        "PWR_5V_ANT.1",
        "2S_SBC_FUSED": "F_SBC.2 Q_OR.S U_OR.ANODE U_OR.EN C_OR_VCAP.2",
        "OR_VCAP": "U_OR.VCAP C_OR_VCAP.1",
        "OR_GATE": "U_OR.GATE Q_OR.G",
        "2S_SBC_HOLDUP": "Q_OR.D U_OR.CATHODE "
        + " ".join(f"{r}.1" for r in HOLDUP_REFS)
        + " C_SBC_IN.1 C_SBC_HF.1 R_SBC_EN.1 U_SBC_BUCK.VIN PWR_2S_SBC_HOLDUP.1",
        "EN_SBC": "R_SBC_EN.2 R_SBC_EN_B.1 U_SBC_BUCK.EN",
        "RT_SBC": "U_SBC_BUCK.RT R_SBC_RT.1",
        "SS_SBC": "U_SBC_BUCK.SS C_SBC_SS.1",
        "COMP_SBC": "U_SBC_BUCK.COMP R_SBC_COMP.1",
        "COMP_RC_SBC": "R_SBC_COMP.2 C_SBC_COMP.1",
        "PG_SBC": "U_SBC_BUCK.PWRGD R_SBC_PG.1",
        "BST_SBC": "U_SBC_BUCK.BOOT C_SBC_BST.1",
        "SW_SBC": "U_SBC_BUCK.PH C_SBC_BST.2 L_SBC.1",
        "FB_SBC": "U_SBC_BUCK.VSENSE R_FB_SBC_T.2 R_FB_SBC_B.1",
        "5V_SBC": "L_SBC.2 C_SBC_OUT1.1 C_SBC_OUT2.1 C_SBC_OUT3.1 R_FB_SBC_T.1 R_SBC_PG.2 "
        "J_SBC_PWR.5V D_VSYS.A F_COIL.1 PWR_5V_SBC.1",
        "VSYS": "D_VSYS.K U_PICO2.VSYS PWR_VSYS.1",
        "ESTOP_LOOP_5V": "F_COIL.2 J_ESTOP.NC_IN",
        "ESTOP_COIL": "J_ESTOP.NC_OUT K_ESTOP.COIL+ D_K.K",
        "3V3_PICO": "U_PICO2.3V3 U_BNO085.VCC C_IMU.1 R1_SDA.1 R2_SCL.1 R3_FOOT_L.1 R4_FOOT_R.1 "
        "R5_ESTOP_PU.1 PWR_3V3.1",
        "PICO_UART_TX": "U_PICO2.GP0 J_SBC_UART.UART_RX",
        "PICO_UART_RX": "U_PICO2.GP1 J_SBC_UART.UART_TX",
        "ANT_L_PWM": "U_PICO2.GP2 J_ANT_L.PWM",
        "ANT_R_PWM": "U_PICO2.GP3 J_ANT_R.PWM",
        "I2C_SDA": "U_PICO2.GP4 U_BNO085.SDA R1_SDA.2",
        "I2C_SCL": "U_PICO2.GP5 U_BNO085.SCL R2_SCL.2",
        "FOOT_SW_L": "U_PICO2.GP6 J_FOOT_L.1 R3_FOOT_L.2",
        "FOOT_SW_R": "U_PICO2.GP7 J_FOOT_R.1 R4_FOOT_R.2",
        "ESTOP_SENSE": "U_PICO2.GP8 J_ESTOP.AUX_NO R5_ESTOP_PU.2",
        "5V_USB": "J_USB.VBUS U_ESD.VBUS U_USBTTL.VDD5 U_USBTTL.VBUS U_TXDRV.VCC C_USB.1 "
        "C_VDD5.1 C_TXDRV.1 PWR_5V_USB.1",
        "3V3_USB": "U_USBTTL.VIO U_USBTTL.V3 U_RXGATE.VCC C_V3.1 C_RXGATE.1 R_RXD.1 R_STS_PU.1 "
        "PWR_3V3_USB.1",
        "USB_CC1": "J_USB.CC1 R_CC1.1",
        "USB_CC2": "J_USB.CC2 R_CC2.1",
        "USB_DP": "J_USB.DP U_ESD.IO1 U_USBTTL.UD+",
        "USB_DM": "J_USB.DM U_ESD.IO2 U_USBTTL.UD-",
        "USB_TXD": "U_USBTTL.TXD U_TXDRV.A",
        "USB_RXD": "U_USBTTL.RXD U_RXGATE.Y R_RXD.2",
        "TNOW": "U_USBTTL.TNOW R_TNOW.1 U_TXDRV.OE U_RXGATE.OE_N",
        # STS3215 half-duplex TTL bus stays strictly on the SBC USB-TTL bridge (never Pico 2).
        "STS_DATA": "U_TXDRV.Y U_RXGATE.A R_STS_PU.2 J_STS_L.DATA J_STS_R.DATA J_STS_H.DATA "
        "J_STS_L2.DATA J_STS_R2.DATA",
        "GND": "J_BATT.2 R_RPG.2 K_ESTOP.COIL- D_K.A J_ESTOP.AUX_GND U_OR.GND "
        "R_SBC_EN_B.2 R_SBC_RT.2 C_SBC_SS.2 C_SBC_COMP.2 C_SBC_OUT3.2 R_ANT_EN_B.2 "
        "J_STS_L.GND J_STS_R.GND J_STS_H.GND J_STS_L2.GND J_STS_R2.GND "
        + " ".join(f"{r}.2" for r in HOLDUP_REFS)
        + " C_SBC_IN.2 C_SBC_HF.2 U_SBC_BUCK.GND C_SBC_OUT1.2 C_SBC_OUT2.2 R_FB_SBC_B.2 "
        "J_SBC_PWR.GND J_SBC_UART.GND C_ANT_IN.2 C_ANT_HF.2 U_ANT_BEC.GND C_ANT_OUT1.2 "
        "C_ANT_OUT2.2 R_FB_ANT_B.2 J_ANT_L.GND J_ANT_R.GND U_PICO2.GND U_BNO085.GND C_IMU.2 "
        "J_FOOT_L.2 J_FOOT_R.2 J_USB.GND J_USB.SHIELD R_CC1.2 R_CC2.2 U_ESD.GND U_USBTTL.GND "
        "C_USB.2 C_VDD5.2 C_V3.2 R_TNOW.2 U_TXDRV.GND C_TXDRV.2 U_RXGATE.GND C_RXGATE.2 PWR_GND.1",
    }.items()
}
POWER_NETS: tuple[str, ...] = tuple(
    net for net, pins in BOARD_NETS.items() if any(p.startswith("PWR_") for p in pins)
)
NETS: dict[str, dict[str, tuple[str, ...]]] = {
    sku: {
        net: tuple(p for p in pins if p.split(".")[0] not in DNP[sku])
        for net, pins in BOARD_NETS.items()
    }
    for sku in SKUS
}

# -- One-board views: the SKUs share copper; only population and fuse values differ. ------------
POWER_FLAGS: dict[str, PartMeta] = {
    ref: PartMeta(ref, "PWR_FLAG", "", "", "", "KiCad Power Flag", "flag", 0, frozenset(),
                  (Pin("1", ("1",), "power_out"),))
    for pins in BOARD_NETS.values()
    for ref in (p.split(".")[0] for p in pins)
    if ref.startswith("PWR_")
}


def _board_parts() -> dict[str, PartMeta]:
    """Merge the SKU catalogs into one part per refdes, joining differing values with "/"."""
    if any(PARTS[sku].keys() != PARTS[SKUS[0]].keys() for sku in SKUS):
        raise ValueError("SKU catalogs must list the same refdes")
    merged: dict[str, PartMeta] = {}
    for ref, part in PARTS[SKUS[0]].items():
        variants = [PARTS[sku][ref] for sku in SKUS]
        if len({(v.footprint, v.pins, v.asm, v.jlc_rot, v.dnp_skus) for v in variants}) != 1:
            raise ValueError(f"{ref}: footprint, pins, assembly and DNP must match across SKUs")
        merged[ref] = part._replace(value="/".join(dict.fromkeys(v.value for v in variants)))
    return merged


BOARD_PARTS: dict[str, PartMeta] = _board_parts()
# "REF.NAME" -> (ref, pin), power flags included.
PIN_MAP: dict[str, tuple[str, Pin]] = {
    f"{ref}.{pin.name}": (ref, pin)
    for ref, part in {**BOARD_PARTS, **POWER_FLAGS}.items()
    for pin in part.pins
}


def _pad_nets() -> dict[str, str]:
    """Return "REF.pad" -> net, failing unless BOARD_NETS covers every catalog pin once."""
    pin_nets: dict[str, str] = {}
    for net, members in BOARD_NETS.items():
        for member in members:
            if member in pin_nets:
                raise ValueError(f"Pin {member} assigned to multiple nets in BOARD_NETS")
            pin_nets[member] = net
    if set(pin_nets) != set(PIN_MAP):
        raise ValueError(
            "Catalog pins mismatch BOARD_NETS: "
            f"-{sorted(set(pin_nets) - set(PIN_MAP))} +{sorted(set(PIN_MAP) - set(pin_nets))}"
        )
    return {
        f"{ref}.{pad}": net
        for member, net in pin_nets.items()
        for ref, pin in [PIN_MAP[member]]
        if ref not in POWER_FLAGS
        for pad in pin.pads
    }


PAD_NETS: dict[str, str] = _pad_nets()
