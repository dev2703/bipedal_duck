"""Pico 2 firmware: controller safety, UART protocol, BNO085 parsing, host bridge, E9 invariants."""

import ast
import struct
from pathlib import Path

import pytest

from electronics import spec
from firmware.pico2 import bno085, controller, pins, protocol
from firmware.pico2.controller import PicoController, clamp_us, ticks_diff
from firmware.pico2.host_bridge import PicoHostBridge

FIRMWARE_DIR = Path(__file__).resolve().parents[1] / "firmware"
PICO_DIR = FIRMWARE_DIR / "pico2"
WRAP = 1 << 30


def _tripped(t0: int = 0) -> PicoController:
    """Return a controller faulted by 201 ms of heartbeat silence (at ``t0 + 201``)."""
    ctl = PicoController(t0)
    assert ctl.update(t0 + 201)
    return ctl


# -- controller: antenna PWM --------------------------------------------------------------
def test_antenna_pwm_is_50hz_and_clamped() -> None:
    assert controller.PWM_FREQ_HZ == 50
    assert [clamp_us(v) for v in (999, 1000, 1500, 2000, 2001)] == [1000, 1000, 1500, 2000, 2000]
    ctl = PicoController(0)
    assert ctl.antenna_us == (1500, 1500)
    ctl.command_antennas(-5, 9000)
    assert (ctl.left_us, ctl.right_us) == (1000, 2000)
    ctl.command_antennas(1234, 1777)
    assert ctl.antenna_us == (1234, 1777)


# -- controller: debounce -----------------------------------------------------------------
def test_debounce_needs_four_samples_spaced_5ms() -> None:
    ctl = PicoController(0)
    for t in (0, 5, 10):
        ctl.sample_inputs(t, 0, 1, 1)
        assert not ctl.left_foot
    ctl.sample_inputs(15, 0, 1, 1)
    assert ctl.left_foot and not ctl.right_foot and not ctl.estop_active
    for t in (20, 25, 30):  # release also needs 4 agreeing samples
        ctl.sample_inputs(t, 1, 1, 1)
        assert ctl.left_foot
    ctl.sample_inputs(35, 1, 1, 1)
    assert not ctl.left_foot


def test_debounce_ignores_samples_closer_than_5ms() -> None:
    ctl = PicoController(0)
    for t in (0, 1, 2, 3, 4, 9):  # only t=0 and t=9 are accepted
        ctl.sample_inputs(t, 0, 0, 0)
    assert not (ctl.left_foot or ctl.right_foot or ctl.estop_active)
    for t in (14, 19):
        ctl.sample_inputs(t, 0, 0, 0)
    assert ctl.left_foot and ctl.right_foot and ctl.estop_active


def test_debounce_bounce_resets_run() -> None:
    ctl = PicoController(0)
    for t, raw in ((0, 0), (5, 0), (10, 1), (15, 0), (20, 0), (25, 0)):
        ctl.sample_inputs(t, raw, 1, 1)
    assert not ctl.left_foot
    ctl.sample_inputs(30, 0, 1, 1)
    assert ctl.left_foot


def test_debounce_channels_are_independent() -> None:
    ctl = PicoController(0)
    for i in range(4):
        ctl.sample_inputs(5 * i, 1, 0, 1)
    assert (ctl.left_foot, ctl.right_foot, ctl.estop_active) == (False, True, False)
    for i in range(4, 8):
        ctl.sample_inputs(5 * i, 1, 0, 0)
    assert (ctl.left_foot, ctl.right_foot, ctl.estop_active) == (False, True, True)


# -- controller: heartbeat watchdog ---------------------------------------------------------
def test_watchdog_boundary_200ms_armed_201ms_trips() -> None:
    ctl = PicoController(0)
    assert not ctl.update(200)
    assert not ctl.fault and not ctl.fault_led and ctl.fault_reason == ""
    assert ctl.update(201)
    assert ctl.fault and ctl.fault_led and ctl.fault_reason == "hb_timeout"


def test_watchdog_fault_forces_neutral_and_drops_pending_request() -> None:
    ctl = PicoController(0)
    ctl.command_antennas(1800, 1200)
    assert ctl.antenna_us == (1800, 1200)
    ctl.update(201)
    assert ctl.antenna_us == (1500, 1500)
    ctl.command_antennas(1900, 1100)  # ignored while faulted
    for t in (250, 300, 350):
        ctl.on_heartbeat(t)
    assert not ctl.fault and not ctl.fault_led and ctl.fault_reason == ""
    assert ctl.antenna_us == (1500, 1500)
    ctl.command_antennas(1600, 1400)
    assert ctl.antenna_us == (1600, 1400)


def test_watchdog_rearms_after_three_clean_heartbeats() -> None:
    ctl = _tripped()
    assert ctl.on_heartbeat(300)
    assert ctl.on_heartbeat(400)
    assert not ctl.on_heartbeat(500)
    assert not ctl.update(700)


def test_watchdog_late_beat_restarts_rearm_count() -> None:
    ctl = _tripped()
    assert ctl.on_heartbeat(300)
    assert ctl.on_heartbeat(400)
    assert ctl.on_heartbeat(601)  # 201 ms gap: would be the 3rd beat, must not clear
    assert ctl.on_heartbeat(700)
    assert not ctl.on_heartbeat(800)


def test_ticks_diff_and_watchdog_across_wraparound() -> None:
    assert ticks_diff(20, WRAP - 50) == 70
    assert ticks_diff(WRAP - 50, 20) == -70
    ctl = PicoController(WRAP - 50)
    assert not ctl.update(20)
    assert not ctl.update(150)  # 200 ms after the wrapped baseline
    assert ctl.update(151)
    assert ctl.antenna_us == (1500, 1500)


def test_controller_has_no_estop_output() -> None:
    assert PicoController.estop_active.fset is None
    ctl = PicoController(0)
    with pytest.raises(AttributeError):
        ctl.estop_active = True
    names = {n for n in dir(PicoController) if "estop" in n.lower() and not n.startswith("_")}
    assert names == {"estop_active"}


# -- protocol -------------------------------------------------------------------------------
def test_crc8_poly_07_check_value_and_golden_frame() -> None:
    assert protocol.CRC8_POLY == 0x07
    assert protocol.crc8(b"123456789") == 0xF4  # CRC-8/SMBUS check value
    assert protocol.encode("HB", 7) == b"HB,7*AC\n"


@pytest.mark.parametrize(
    ("msg_type", "fields"),
    [
        ("HB", ("42",)),
        ("ANT", ("1000", "2000")),
        ("FOOT", ("1", "0", "1")),
        ("IMU", ("0.00000", "0.00000", "0.70711", "0.70711", "12")),
        ("FAULT", ("1", "hb_timeout")),
    ],
)
def test_protocol_round_trip(msg_type: str, fields: tuple[str, ...]) -> None:
    frame = protocol.encode(msg_type, *fields)
    body, crc = frame.rstrip(b"\n").rsplit(b"*", 1)
    assert int(crc, 16) == protocol.crc8(body)
    assert protocol.decode(frame) == (msg_type, fields)
    assert protocol.decode(frame.decode().replace("\n", "\r\n")) == (msg_type, fields)


def _with_crc(body: bytes) -> bytes:
    return body + f"*{protocol.crc8(body):02X}\n".encode()


@pytest.mark.parametrize(
    ("line", "match"),
    [
        (b"HB,7*AD\n", "CRC mismatch"),
        (b"HB,8*AC\n", "CRC mismatch"),
        (b"HB,7\n", "missing CRC separator"),
        (b"HB,7*A\n", "bad CRC field length"),
        (b"HB,7*ZZ\n", "bad CRC field"),
        (b"HB,7* C\n", "bad CRC field"),
        (b"HB,7*+C\n", "bad CRC field"),
        (b"HB,7*ac\n", "bad CRC field"),
        (b"HB,7*\xc3\xa9\n", "bad CRC field"),
        (_with_crc(b"HB,\x017"), "non-printable"),
        (_with_crc(b"XYZ,1"), "unknown message type"),
    ],
)
def test_protocol_rejects_bad_frames(line: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        protocol.decode(line)


def test_protocol_encode_rejects_unknown_type_and_bad_fields() -> None:
    with pytest.raises(ValueError, match="unknown message type"):
        protocol.encode("XYZ", 1)
    for bad in ("a,b", "a*b", "a b"):
        with pytest.raises(ValueError, match="invalid character"):
            protocol.encode("FAULT", 1, bad)


# -- BNO085 ---------------------------------------------------------------------------------
def _rv_report(i: int, j: int, k: int, real: int, acc: int, report_id: int = 0x05) -> bytes:
    return struct.pack("<BBBBhhhhh", report_id, 0, 3, 0, i, j, k, real, acc)


def _shtp(channel: int, payload: bytes) -> bytes:
    n = 4 + len(payload)
    return bytes([n & 0xFF, n >> 8, channel, 9]) + payload


def test_rotation_vector_q14_and_q12_scaling() -> None:
    report = _rv_report(0, 0, 8192, 8192, 2048)  # Q14 0.5, 0.5; Q12 accuracy 0.5 rad
    assert bno085.parse_rotation_vector_report(report) == (0.0, 0.0, 0.5, 0.5, 0.5)
    timebase = bytes([0xFB, 1, 2, 3, 4])
    assert bno085.parse_rotation_vector_report(timebase + report)[2:] == (0.5, 0.5, 0.5)


def test_rotation_vector_full_path_is_unit_quaternion() -> None:
    quat = bno085.parse_rotation_vector(_shtp(3, _rv_report(0, 0, 8192, 8192, 0)))
    assert quat == pytest.approx((0.0, 0.0, 0.5**0.5, 0.5**0.5))
    assert sum(q * q for q in quat) == pytest.approx(1.0)
    quat = bno085.parse_rotation_vector(_shtp(3, _rv_report(16384, 0, 0, 0, 0)))
    assert quat == pytest.approx((1.0, 0.0, 0.0, 0.0))


def test_shtp_header_and_continuation() -> None:
    raw = bytes([6, 0x80, 3, 7, 0xAA, 0xBB, 0xCC])
    assert bno085.parse_shtp_packet(raw) == (3, 7, b"\xaa\xbb", True)
    built = bno085.build_shtp_packet(3, 9, b"\x01\x02")
    assert bno085.parse_shtp_packet(built) == (3, 9, b"\x01\x02", False)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (b"\x04\x00\x03", "shorter than 4-byte header"),
        (bytes([3, 0, 3, 0]), "below header size"),
        (bytes([30, 0, 3, 0]) + _rv_report(0, 0, 0, 16384, 0), "truncated"),
        (_shtp(2, _rv_report(0, 0, 0, 16384, 0)), "sensor-report channel"),
        (_shtp(3, _rv_report(0, 0, 0, 16384, 0, report_id=0x01)), "not a rotation vector"),
        (_shtp(3, _rv_report(0, 0, 0, 16384, 0)[:13]), "rotation vector report truncated"),
        (_shtp(3, _rv_report(0, 0, 0, 0, 0)), "zero-norm"),
    ],
)
def test_bno085_rejects_malformed_packets(raw: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        bno085.parse_rotation_vector(raw)


def test_imu_staleness_threshold() -> None:
    assert bno085.is_stale(None, 0)
    assert not bno085.is_stale(0, 100)
    assert bno085.is_stale(0, 101)
    assert not bno085.is_stale(WRAP - 50, 50)
    assert bno085.is_stale(WRAP - 50, 51)
    assert not bno085.is_stale(0, 30, max_age_ms=30)


# -- host bridge ----------------------------------------------------------------------------
class FakeSerial:
    """In-memory line stream: ``write`` records frames, ``readline`` pops queued lines."""

    def __init__(self, incoming: list[bytes]) -> None:
        self.incoming = list(incoming)
        self.written: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.written.append(data)

    def readline(self) -> bytes:
        return self.incoming.pop(0) if self.incoming else b""


def test_host_bridge_sends_hb_and_ant_frames() -> None:
    stream = FakeSerial([])
    bridge = PicoHostBridge(stream)
    assert [bridge.send_heartbeat() for _ in range(3)] == [0, 1, 2]
    bridge.send_antennas(1700.9, 1300)
    decoded = [protocol.decode(f) for f in stream.written]
    assert decoded == [("HB", ("0",)), ("HB", ("1",)), ("HB", ("2",)), ("ANT", ("1700", "1300"))]


def test_host_bridge_decodes_telemetry_and_counts_bad_frames() -> None:
    stream = FakeSerial([
        protocol.encode("FOOT", 1, 0, 1),
        b"FOOT,1,0,1*00\n",  # bad CRC
        b"IMU,0,0,0,1,5\n",  # missing '*'
        _with_crc(b"BOGUS,1"),  # unknown type
        protocol.encode("FOOT", 1, 0),  # valid CRC, wrong field count
        protocol.encode("IMU", "nan?", 0, 0, 1, 5),  # non-numeric field
        protocol.encode("IMU", "0.00000", "0.00000", "0.70711", "0.70711", 12),
        protocol.encode("FAULT", 1, "hb_timeout"),
    ])
    bridge = PicoHostBridge(stream)
    messages = bridge.poll()
    assert bridge.bad_frames == 5
    assert [m[0] for m in messages] == ["FOOT", "IMU", "FAULT"]
    assert bridge.foot == (True, False, True)
    assert bridge.imu == pytest.approx((0.0, 0.0, 0.70711, 0.70711, 12))
    assert isinstance(bridge.imu[4], int)
    assert bridge.fault == (True, "hb_timeout")
    assert bridge.poll() == []


def test_host_bridge_rejects_malformed_values() -> None:
    for frame in (
        protocol.encode("FOOT", 2, 0, 0),
        protocol.encode("FOOT", "", 0, 0),
        protocol.encode("IMU", "nan", 0, 0, 1, 5),
        protocol.encode("IMU", 0, "inf", 0, 1, 5),
    ):
        with pytest.raises(ValueError):
            PicoHostBridge.parse(frame)
    stream = FakeSerial([])
    bridge = PicoHostBridge(stream)
    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="finite"):
            bridge.send_antennas(bad, 1500)
        with pytest.raises(ValueError, match="finite"):
            bridge.send_antennas(1500, bad)
    assert stream.written == []


# -- MicroPython & RP2350 E9 invariants -----------------------------------------------------
@pytest.mark.parametrize("module", ["controller", "protocol", "bno085", "pins"])
def test_micropython_modules_avoid_cpython_only_imports(module: str) -> None:
    tree = ast.parse((PICO_DIR / f"{module}.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"dataclasses", "typing", "numpy", "machine"}


def test_firmware_pins_mirror_electronics_spec() -> None:
    assert pins.PICO_PINS == {k: v._asdict() for k, v in spec.PICO_PINS.items()}
    for name, cfg in pins.PICO_PINS.items():
        if cfg["mode"] == "input":  # E9: every input carries an external pull-up
            assert (cfg["pull_ohms"], cfg["pull_to"]) == (10000, "3V3_PICO"), name


def _pin_calls(tree: ast.AST, mode: str) -> list[ast.Call]:
    return [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute) and n.func.attr == "Pin"
        and len(n.args) >= 2
        and isinstance(n.args[1], ast.Attribute) and n.args[1].attr == mode
    ]


def test_main_inputs_use_pin_in_none_and_no_pull_none_anywhere() -> None:
    tree = ast.parse((PICO_DIR / "main.py").read_text())
    inputs = _pin_calls(tree, "IN")
    assert inputs
    for call in inputs:
        assert len(call.args) == 3 and isinstance(call.args[2], ast.Constant)
        assert call.args[2].value is None
    for path in FIRMWARE_DIR.rglob("*.py"):
        assert "PULL_NONE" not in path.read_text(), path


def test_main_only_drives_fault_led_as_gpio_output() -> None:
    tree = ast.parse((PICO_DIR / "main.py").read_text())
    outputs = _pin_calls(tree, "OUT")
    assert len(outputs) == 1
    assert "fault_led" in ast.unparse(outputs[0].args[0])
