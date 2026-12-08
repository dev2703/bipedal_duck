"""MicroPython-compatible mirror of electronics.spec.PICO_PINS (verified by check)."""

# Keep strictly pure-Python (no typing/dataclasses/numpy) so RP2350 MicroPython imports directly.
PICO_PINS = {
    "host_uart_tx": {
        "gpio": 0, "mode": "uart_tx", "net": "PICO_UART_TX", "pull_ohms": None, "pull_to": None
    },
    "host_uart_rx": {
        "gpio": 1, "mode": "uart_rx", "net": "PICO_UART_RX", "pull_ohms": None, "pull_to": None
    },
    "left_antenna_pwm": {
        "gpio": 2, "mode": "pwm_out", "net": "ANT_L_PWM", "pull_ohms": None, "pull_to": None
    },
    "right_antenna_pwm": {
        "gpio": 3, "mode": "pwm_out", "net": "ANT_R_PWM", "pull_ohms": None, "pull_to": None
    },
    "bno085_sda": {
        "gpio": 4, "mode": "i2c_sda", "net": "I2C_SDA", "pull_ohms": 4700, "pull_to": "3V3_PICO"
    },
    "bno085_scl": {
        "gpio": 5, "mode": "i2c_scl", "net": "I2C_SCL", "pull_ohms": 4700, "pull_to": "3V3_PICO"
    },
    "left_foot_sw": {
        "gpio": 6, "mode": "input", "net": "FOOT_SW_L", "pull_ohms": 10000, "pull_to": "3V3_PICO"
    },
    "right_foot_sw": {
        "gpio": 7, "mode": "input", "net": "FOOT_SW_R", "pull_ohms": 10000, "pull_to": "3V3_PICO"
    },
    "estop_sense": {
        "gpio": 8, "mode": "input", "net": "ESTOP_SENSE", "pull_ohms": 10000, "pull_to": "3V3_PICO"
    },
    "fault_led": {
        "gpio": 25, "mode": "output", "net": "FAULT_LED", "pull_ohms": None, "pull_to": None
    },
}
