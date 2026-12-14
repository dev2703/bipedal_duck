"""RP2350 (Pi Pico 2) MicroPython entrypoint. Never imported by host tests.

Copy ``main.py``, ``controller.py``, ``protocol.py``, ``bno085.py`` and ``pins.py`` to the
board root. The Pico is OFF the safety-critical path: the E-stop is a hardware latching
switch on the 2S servo rail, ``estop_sense`` is read-only, and the STS3215 bus is never on
this MCU.
"""

import time

import bno085
import controller
import machine
import protocol
from pins import PICO_PINS

UART_BAUD = 115200
I2C_FREQ_HZ = 400000
BNO085_ADDR = 0x4A
WDT_TIMEOUT_MS = 1000  # hardware watchdog, fed once per loop iteration
LOOP_SLEEP_MS = 1
FOOT_PERIOD_MS = 20
IMU_PERIOD_MS = 20
IMU_REPORT_INTERVAL_US = 10000  # 100 Hz
FAULT_PERIOD_MS = 100


def fmt(value):
    return f"{value:.5f}"


def make_input(name):
    """Configure an active-low input.

    ``None`` pull is deliberate: RP2350 erratum E9 makes the internal pull-down unsafe, so
    the 10k pull-ups to 3V3_PICO (R3/R4/R5, see ``pins.py``) are external. Do not enable an
    internal pull here.
    """
    cfg = PICO_PINS[name]
    return machine.Pin(cfg["gpio"], machine.Pin.IN, None)


def make_pwm(name):
    pwm = machine.PWM(machine.Pin(PICO_PINS[name]["gpio"]))
    pwm.freq(controller.PWM_FREQ_HZ)
    pwm.duty_ns(controller.PWM_NEUTRAL_US * 1000)
    return pwm


def set_pulse_us(pwm, pulse_us):
    pwm.duty_ns(int(pulse_us) * 1000)


def read_imu_packet(i2c):
    """Best-effort SHTP read over I2C. Returns bytes or None. Full SH-2 init is bench-gated."""
    try:
        header = i2c.readfrom(BNO085_ADDR, bno085.SHTP_HEADER_LEN)
    except OSError:
        return None
    length = (header[0] | (header[1] << 8)) & 0x7FFF
    if length <= bno085.SHTP_HEADER_LEN:
        return None
    try:
        return i2c.readfrom(BNO085_ADDR, length)
    except OSError:
        return None


def main():
    uart = machine.UART(
        0,
        baudrate=UART_BAUD,
        tx=machine.Pin(PICO_PINS["host_uart_tx"]["gpio"]),
        rx=machine.Pin(PICO_PINS["host_uart_rx"]["gpio"]),
        timeout=0,
    )
    i2c = machine.I2C(
        0,
        scl=machine.Pin(PICO_PINS["bno085_scl"]["gpio"]),
        sda=machine.Pin(PICO_PINS["bno085_sda"]["gpio"]),
        freq=I2C_FREQ_HZ,
    )
    left_sw = make_input("left_foot_sw")
    right_sw = make_input("right_foot_sw")
    estop_sense = make_input("estop_sense")
    fault_led = machine.Pin(PICO_PINS["fault_led"]["gpio"], machine.Pin.OUT)
    pwm_left = make_pwm("left_antenna_pwm")
    pwm_right = make_pwm("right_antenna_pwm")

    for seq, report_id in enumerate((bno085.REPORT_ROTATION_VECTOR, bno085.REPORT_GYRO)):
        try:
            i2c.writeto(BNO085_ADDR, bno085.build_shtp_packet(
                bno085.SHTP_CHANNEL_CONTROL, seq,
                bno085.build_set_feature_command(report_id, IMU_REPORT_INTERVAL_US)))
        except OSError:
            pass  # sensor absent: IMU stays stale, antennas/watchdog unaffected

    wdt = machine.WDT(timeout=WDT_TIMEOUT_MS)
    ctl = controller.PicoController(time.ticks_ms())
    rx = b""
    last_imu = last_rot = last_gyro = None  # last_imu: the older of the two report times
    quat = gyro = None
    t_foot = t_imu = t_fault = time.ticks_ms()
    last_fault_sent = None

    while True:
        wdt.feed()
        now = time.ticks_ms()

        chunk = uart.read()
        if chunk:
            rx += chunk
            if len(rx) > 256 and b"\n" not in rx:
                rx = b""  # runaway garbage: resync
            while b"\n" in rx:
                line, rx = rx.split(b"\n", 1)
                try:
                    msg_type, fields = protocol.decode(line)
                    if msg_type == "HB":
                        ctl.on_heartbeat(now)
                    elif msg_type == "ANT" and len(fields) == 2:
                        ctl.command_antennas(int(fields[0]), int(fields[1]))
                except ValueError:
                    pass  # bad CRC / malformed: drop, watchdog still protects us

        ctl.sample_inputs(now, left_sw.value(), right_sw.value(), estop_sense.value())
        ctl.update(now)

        pkt = read_imu_packet(i2c)
        if pkt is not None:
            try:
                quat_new, gyro_new = bno085.parse_sensor_reports(pkt)
            except ValueError:
                quat_new = gyro_new = None
            if quat_new is not None:
                quat, last_rot = quat_new, now
            if gyro_new is not None:
                gyro, last_gyro = gyro_new, now
            if last_rot is not None and last_gyro is not None:
                rot_older = time.ticks_diff(last_gyro, last_rot) > 0
                last_imu = last_rot if rot_older else last_gyro

        set_pulse_us(pwm_left, ctl.left_us)
        set_pulse_us(pwm_right, ctl.right_us)
        fault_led.value(1 if ctl.fault_led else 0)

        if time.ticks_diff(now, t_foot) >= FOOT_PERIOD_MS:
            t_foot = now
            uart.write(protocol.encode(
                "FOOT", int(ctl.left_foot), int(ctl.right_foot), int(ctl.estop_active)))
        if time.ticks_diff(now, t_imu) >= IMU_PERIOD_MS and last_imu is not None:
            t_imu = now
            age = time.ticks_diff(now, last_imu)
            uart.write(protocol.encode(
                "IMU", fmt(quat[0]), fmt(quat[1]), fmt(quat[2]), fmt(quat[3]),
                fmt(gyro[0]), fmt(gyro[1]), fmt(gyro[2]), age))
        if ctl.fault != last_fault_sent or time.ticks_diff(now, t_fault) >= FAULT_PERIOD_MS:
            t_fault = now
            last_fault_sent = ctl.fault
            uart.write(protocol.encode("FAULT", int(ctl.fault), ctl.fault_reason or "ok"))

        time.sleep_ms(LOOP_SLEEP_MS)


if __name__ == "__main__":
    main()
