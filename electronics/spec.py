"""Shared hardware electrical, pinout, and schematic netlist contracts (ADR-0001 Slice 4)."""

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


_SHARED_RAILS: dict[str, Rail] = {
    "2S_SERVO": Rail(
        "2S_SERVO", 7.4, 6.4, 8.4, 9.24, 15.4, "2S_BATT", True, 16, 0.30, 20.0,
        "14x STS3215 bus post-E-stop: 30% cont / 50% peak est.",
    ),
    "5V_ANTENNA_BEC": Rail(
        "5V_ANTENNA_BEC", 5.0, 4.8, 5.25, 0.40, 1.50, "2S_BATT", True, 20, 0.20, 3.0,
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


RAILS: dict[str, dict[str, Rail]] = {
    "base": _sku_rails(
        Rail(
            "2S_BATT", 7.4, 6.6, 8.4, 10.5, 18.5, None, False, 16, 0.25, 20.0,
            "2S LiPo XT60 main feed (est.)",
        ),
        Rail(
            "5V_SBC", 5.1, 4.9, 5.25, 0.60, 1.20, "2S_BATT", False, 22, 0.25, 2.5,
            "Pi Zero 2W 5V pre-E-stop rail for continuous logging (est.)",
        ),
    ),
    "edge": _sku_rails(
        Rail(
            "2S_BATT", 7.4, 6.6, 8.4, 13.0, 22.0, None, False, 14, 0.25, 25.0,
            "2S LiPo XT60 main feed + F_SBC/ORing holdup feed (est.)",
        ),
        Rail(
            "5V_SBC", 5.1, 4.95, 5.25, 2.20, 4.50, "2S_BATT", False, 18, 0.20, 6.0,
            "Pi 5 4GB + active cooler dedicated 5V 5A buck + bulk holdup caps (est.)",
        ),
    ),
}


def _common_nets() -> dict[str, tuple[str, ...]]:
    return {
        "2S_BATT": ("J_BATT.1", "F_MAIN.1", "U_SBC_BUCK.VIN", "PWR_2S_BATT.1"),
        "2S_PROTECTED": ("F_MAIN.2", "SW_ESTOP.1"),
        "2S_SERVO": ("SW_ESTOP.2", "J_STS_BUS.VCC", "U_ANT_BEC.VIN", "PWR_2S_SERVO.1"),
        "5V_ANTENNA_BEC": ("U_ANT_BEC.VOUT", "J_ANT_L.VCC", "J_ANT_R.VCC", "PWR_5V_ANT.1"),
        "5V_SBC": ("U_SBC_BUCK.VOUT", "J_SBC.5V", "U_USBTTL.5V", "U_PICO2.VSYS", "PWR_5V_SBC.1"),
        "3V3_PICO": (
            "U_PICO2.3V3",
            "U_BNO085.VCC",
            "R1_SDA.1",
            "R2_SCL.1",
            "R3_FOOT_L.1",
            "R4_FOOT_R.1",
            "R5_ESTOP_PU.1",
            "PWR_3V3.1",
        ),
        "GND": (
            "J_BATT.2",
            "U_SBC_BUCK.GND",
            "U_ANT_BEC.GND",
            "J_STS_BUS.GND",
            "J_ANT_L.GND",
            "J_ANT_R.GND",
            "J_SBC.GND",
            "U_USBTTL.GND",
            "U_PICO2.GND",
            "U_BNO085.GND",
            "J_FOOT_L.2",
            "J_FOOT_R.2",
            "SW_ESTOP_AUX.2",
            "D_FAULT.K",
            "PWR_GND.1",
        ),
        # STS3215 half-duplex TTL bus stays strictly on SBC USB-TTL adapter (never Pico 2).
        "STS_DATA": ("U_USBTTL.DATA", "J_STS_BUS.DATA"),
        "PICO_UART_TX": ("U_PICO2.GP0", "J_SBC.UART_RX"),
        "PICO_UART_RX": ("U_PICO2.GP1", "J_SBC.UART_TX"),
        "ANT_L_PWM": ("U_PICO2.GP2", "J_ANT_L.PWM"),
        "ANT_R_PWM": ("U_PICO2.GP3", "J_ANT_R.PWM"),
        "I2C_SDA": ("U_PICO2.GP4", "U_BNO085.SDA", "R1_SDA.2"),
        "I2C_SCL": ("U_PICO2.GP5", "U_BNO085.SCL", "R2_SCL.2"),
        "FOOT_SW_L": ("U_PICO2.GP6", "J_FOOT_L.1", "R3_FOOT_L.2"),
        "FOOT_SW_R": ("U_PICO2.GP7", "J_FOOT_R.1", "R4_FOOT_R.2"),
        "ESTOP_SENSE": ("U_PICO2.GP8", "SW_ESTOP_AUX.1", "R5_ESTOP_PU.2"),
        "FAULT_LED": ("U_PICO2.GP25", "R6_LED.1"),
        "FAULT_LED_A": ("R6_LED.2", "D_FAULT.A"),
    }


NETS: dict[str, dict[str, tuple[str, ...]]] = {
    "base": _common_nets(),
    "edge": {
        **_common_nets(),
        "2S_BATT": (
            "J_BATT.1",
            "F_MAIN.1",
            "F_SBC.1",
            "PWR_2S_BATT.1",
        ),
        "2S_SBC_FUSED": ("F_SBC.2", "D_SBC_OR.A"),
        "2S_SBC_HOLDUP": (
            "D_SBC_OR.K",
            "C_HOLDUP_1.1",
            "C_HOLDUP_2.1",
            "U_SBC_BUCK.VIN",
            "PWR_2S_SBC_HOLDUP.1",
        ),
        "GND": (
            *_common_nets()["GND"],
            "C_HOLDUP_1.2",
            "C_HOLDUP_2.2",
        ),
    },
}
