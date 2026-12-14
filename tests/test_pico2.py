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
        ("IMU", ("0.00000", "0.00000", "0.70711", "0.70711", "0.10000", "-0.2", "3e-05", "12")),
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


def _gyro_report(x: int, y: int, z: int, report_id: int = 0x02) -> bytes:
    return struct.pack("<BBBBhhh", report_id, 0, 3, 0, x, y, z)


def test_gyro_report_constants_and_q9_scaling() -> None:
    assert (bno085.REPORT_GYRO, bno085.GYRO_LEN, bno085.GYRO_Q) == (0x02, 10, 9)
    report = _gyro_report(512, -256, 1)  # Q9: 512 raw = 1 rad/s
    assert len(report) == bno085.GYRO_LEN
    assert bno085.parse_gyro_report(report) == (1.0, -0.5, 1 / 512)
    timebase = bytes([0xFB, 1, 2, 3, 4])
    assert bno085.parse_gyro_report(timebase + report) == (1.0, -0.5, 1 / 512)
    for channel in (3, 4, 5):
        assert bno085.parse_gyro(_shtp(channel, report)) == (1.0, -0.5, 1 / 512)
    assert bno085.parse_gyro(_shtp(3, timebase + report)) == (1.0, -0.5, 1 / 512)


def test_build_gyro_report_layout_round_trip_and_clamp() -> None:
    report = bno085.build_gyro_report(1.0, -0.5, 0.25, seq=0x1FF, status=0x103)
    assert struct.unpack("<BBBBhhh", report) == (0x02, 0xFF, 0x03, 0, 512, -256, 128)
    assert bno085.parse_gyro_report(report) == (1.0, -0.5, 0.25)
    rounded = bno085.parse_gyro_report(bno085.build_gyro_report(0.4 / 512, 1.6 / 512, -1.6 / 512))
    assert rounded == (0.0, 2 / 512, -2 / 512)  # nearest Q9 LSB
    clamped = bno085.parse_gyro_report(bno085.build_gyro_report(100.0, -100.0, 0.0))
    assert clamped == (32767 / 512, -32768 / 512, 0.0)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (b"\x04\x00\x03", "shorter than 4-byte header"),
        (bytes([30, 0, 3, 0]) + _gyro_report(0, 0, 0), "SHTP truncated"),
        (_shtp(2, _gyro_report(0, 0, 0)), "sensor-report channel"),
        (_shtp(6, _gyro_report(0, 0, 0)), "sensor-report channel"),
        (_shtp(3, _gyro_report(0, 0, 0)[:9]), "gyroscope report truncated"),
        (_shtp(3, bytes([0xFB, 1, 2, 3, 4]) + _gyro_report(0, 0, 0)[:9]), "gyroscope report trunc"),
        (_shtp(3, _gyro_report(0, 0, 0, report_id=0x01)), "not a gyroscope report: 0x01"),
        (_shtp(3, _rv_report(0, 0, 0, 16384, 0)), "not a gyroscope report: 0x05"),
    ],
)
def test_gyro_rejects_malformed_packets(raw: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        bno085.parse_gyro(raw)


def test_rotation_vector_parser_rejects_gyro_packets() -> None:
    """The single-report parsers reject each other's reports (batches use parse_sensor_reports)."""
    with pytest.raises(ValueError, match="rotation vector report truncated"):
        bno085.parse_rotation_vector(_shtp(3, _gyro_report(512, 0, 0)))
    padded = _gyro_report(512, 0, 0) + bytes(4)  # long enough, but still the wrong report ID
    with pytest.raises(ValueError, match="not a rotation vector report: 0x02"):
        bno085.parse_rotation_vector(_shtp(3, padded))


TIMEBASE = bytes([0xFB, 1, 2, 3, 4])
UNIT_RV = _rv_report(0, 0, 8192, 8192, 0)  # normalises to (0, 0, sqrt(0.5), sqrt(0.5))
QUAT = (0.0, 0.0, 0.5**0.5, 0.5**0.5)
GYRO = _gyro_report(512, -256, 1)  # (1.0, -0.5, 1/512) rad/s
RATES = (1.0, -0.5, 1 / 512)


@pytest.mark.parametrize(
    ("payload", "want_quat", "want_gyro"),
    [
        pytest.param(UNIT_RV + GYRO, QUAT, RATES, id="rot_gyro"),
        pytest.param(GYRO + UNIT_RV, QUAT, RATES, id="gyro_rot"),
        pytest.param(TIMEBASE + UNIT_RV + GYRO, QUAT, RATES, id="timebase_first"),
        pytest.param(GYRO + TIMEBASE + UNIT_RV, QUAT, RATES, id="timebase_middle"),
        pytest.param(UNIT_RV, QUAT, None, id="rot_only"),
        pytest.param(GYRO, None, RATES, id="gyro_only"),
        pytest.param(UNIT_RV + bytes([0x01, 0, 0, 0]), QUAT, None, id="trailing_unknown"),
        pytest.param(
            _rv_report(16384, 0, 0, 0, 0) + UNIT_RV, QUAT, None, id="repeat_last_wins"
        ),
    ],
)
def test_parse_sensor_reports_walks_batched_reports(payload, want_quat, want_gyro) -> None:
    quat, gyro = bno085.parse_sensor_reports(_shtp(3, payload))
    assert quat == (None if want_quat is None else pytest.approx(want_quat))
    assert gyro == want_gyro


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        pytest.param(bytes([0x01, 0, 0, 0]) + UNIT_RV, "unknown sensor report: 0x01", id="lead"),
        pytest.param(UNIT_RV[:13], "sensor report 0x05 truncated", id="rot_truncated"),
        pytest.param(UNIT_RV + GYRO[:9], "sensor report 0x02 truncated", id="gyro_truncated"),
        pytest.param(TIMEBASE[:3], "sensor report 0xFB truncated", id="timebase_truncated"),
        pytest.param(_rv_report(0, 0, 0, 0, 0) + GYRO, "zero-norm", id="zero_quat"),
        pytest.param(TIMEBASE, "no rotation vector or gyroscope", id="timebase_only"),
        pytest.param(b"", "no rotation vector or gyroscope", id="empty"),
    ],
)
def test_parse_sensor_reports_rejects_malformed(payload: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        bno085.parse_sensor_reports(_shtp(3, payload))


def test_parse_sensor_reports_rejects_non_sensor_channel() -> None:
    with pytest.raises(ValueError, match="sensor-report channel"):
        bno085.parse_sensor_reports(_shtp(2, UNIT_RV + GYRO))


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


IMU_FIELDS = ("0.00000", "0.00000", "0.70711", "0.70711", "0.10000", "-0.20000", "0.30000", 12)


def test_host_bridge_decodes_telemetry_and_counts_bad_frames() -> None:
    stream = FakeSerial([
        protocol.encode("FOOT", 1, 0, 1),
        b"FOOT,1,0,1*00\n",  # bad CRC
        b"IMU,0,0,0,1,0,0,0,5\n",  # missing '*'
        _with_crc(b"BOGUS,1"),  # unknown type
        protocol.encode("FOOT", 1, 0),  # valid CRC, wrong field count
        protocol.encode("IMU", "nan?", 0, 0, 1, 0, 0, 0, 5),  # non-numeric field
        protocol.encode("IMU", "0.00000", "0.00000", "0.70711", "0.70711", 12),  # legacy 5-field
        protocol.encode("IMU", 0, 0, 0, 1, "inf", 0, 0, 5),  # non-finite gyro
        protocol.encode("IMU", 0, 0, 0, 1, 0, 0, 0, "5.5"),  # non-integer age_ms
        protocol.encode("IMU", *IMU_FIELDS),
        protocol.encode("FAULT", 1, "hb_timeout"),
    ])
    bridge = PicoHostBridge(stream)
    messages = bridge.poll()
    assert bridge.bad_frames == 8
    assert [m[0] for m in messages] == ["FOOT", "IMU", "FAULT"]
    assert bridge.foot == (True, False, True)
    assert bridge.imu == pytest.approx((0.0, 0.0, 0.70711, 0.70711, 0.1, -0.2, 0.3, 12))
    assert len(bridge.imu) == 8 and isinstance(bridge.imu[7], int)
    assert bridge.fault == (True, "hb_timeout")
    assert bridge.poll() == []


def test_host_bridge_keeps_last_good_imu_when_later_frames_are_rejected() -> None:
    stream = FakeSerial([
        protocol.encode("IMU", *IMU_FIELDS),
        protocol.encode("IMU", "0.00000", "0.00000", "0.70711", "0.70711", 3),  # legacy 5-field
        protocol.encode("IMU", 0, 0, 0, 1, 0, "nan", 0, 3),  # non-finite gyro
    ])
    bridge = PicoHostBridge(stream)
    assert [m[0] for m in bridge.poll()] == ["IMU"]
    assert bridge.bad_frames == 2
    assert bridge.imu == pytest.approx((0.0, 0.0, 0.70711, 0.70711, 0.1, -0.2, 0.3, 12))


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ((0, 0, 0, 1, 5), "IMU needs 8 fields"),  # legacy quaternion-only frame
        ((0, 0, 0, 1, 0, 0, 0, 0, 5), "IMU needs 8 fields"),
        (("nan", 0, 0, 1, 0, 0, 0, 5), "finite"),
        ((0, "inf", 0, 1, 0, 0, 0, 5), "finite"),
        ((0, 0, 0, 1, "nan", 0, 0, 5), "finite"),
        ((0, 0, 0, 1, 0, "-inf", 0, 5), "finite"),
        ((0, 0, 0, 1, 0, 0, "inf", 5), "finite"),
    ],
)
def test_host_bridge_rejects_bad_imu_frames(fields: tuple, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PicoHostBridge.parse(protocol.encode("IMU", *fields))
    bridge = PicoHostBridge(FakeSerial([protocol.encode("IMU", *fields)]))
    assert bridge.poll() == [] and bridge.imu is None and bridge.bad_frames == 1


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        pytest.param((0, 0, 0, 0, 0, 0, 0, 5), "not unit", id="zero_quat"),
        pytest.param((0, 0, 0, 0.98, 0, 0, 0, 5), "not unit", id="norm_0.98"),
        pytest.param((0, 0, 0, 2, 0, 0, 0, 5), "not unit", id="norm_2"),
        pytest.param((0, 0, 0, 1, 0, 0, 0, -1), "age_ms must be >= 0", id="negative_age"),
    ],
)
def test_host_bridge_rejects_non_unit_quat_and_negative_age(fields: tuple, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PicoHostBridge.parse(protocol.encode("IMU", *fields))
    stream = FakeSerial([protocol.encode("IMU", *IMU_FIELDS), protocol.encode("IMU", *fields)])
    bridge = PicoHostBridge(stream)
    assert [m[0] for m in bridge.poll()] == ["IMU"] and bridge.bad_frames == 1
    assert bridge.imu == pytest.approx((0.0, 0.0, 0.70711, 0.70711, 0.1, -0.2, 0.3, 12))


def test_host_bridge_accepts_near_unit_quaternion() -> None:
    _, imu = PicoHostBridge.parse(protocol.encode("IMU", 0, 0, 0, 1.009, 0, 0, 0, 0))
    assert imu == (0.0, 0.0, 0.0, 1.009, 0.0, 0.0, 0.0, 0)


def test_host_bridge_rejects_malformed_values() -> None:
    for frame in (
        protocol.encode("FOOT", 2, 0, 0),
        protocol.encode("FOOT", "", 0, 0),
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
PURE_MODULES = sorted(p.stem for p in PICO_DIR.glob("*.py") if p.stem != "main")


def test_pure_module_list_covers_firmware() -> None:
    assert {"bno085", "controller", "host_bridge", "pins", "protocol"} <= set(PURE_MODULES)


@pytest.mark.parametrize("module", PURE_MODULES)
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


def test_main_enables_both_reports_and_sends_8_field_imu_frames() -> None:
    tree = ast.parse((PICO_DIR / "main.py").read_text())
    encodes = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "protocol.encode"
        and isinstance(n.args[0], ast.Constant) and n.args[0].value == "IMU"
    ]
    assert len(encodes) == 1 and len(encodes[0].args) == 1 + 8
    src = ast.unparse(tree)
    assert "bno085.REPORT_ROTATION_VECTOR" in src and "bno085.REPORT_GYRO" in src
    calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert "bno085.parse_sensor_reports" in calls  # one parser for batched rot+gyro packets
    assert not calls & {"bno085.parse_rotation_vector", "bno085.parse_gyro"}
