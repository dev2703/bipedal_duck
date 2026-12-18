"""Clean-room, minimal BNO085 SHTP framing + Rotation Vector (0x05) and Gyro (0x02) parsers.

Apache-2.0, written from the public SHTP/SH-2 packet layout only: no CEVA or Adafruit
source was consulted or ported. Full SH-2 initialisation (reset handshake, product-ID
exchange, feature enable timing) is bench-gated and NOT claimed verified here; this module
only frames/parses bytes so the logic is host-testable.

SHTP header: ``length_lsb, length_msb, channel, seq`` (bit 15 of length = continuation).
Rotation Vector report (ID 0x05, 14 bytes): ``id, seq, status, delay, i, j, k, real,
accuracy`` with i/j/k/real signed Q14 and accuracy signed Q12 radians (little-endian).
Calibrated Gyroscope report (ID 0x02, 10 bytes): ``id, seq, status, delay, x, y, z`` with
x/y/z signed Q9 rad/s.
"""

import math
import struct

SHTP_HEADER_LEN = 4
SHTP_CHANNEL_CONTROL = 2
SHTP_CHANNEL_REPORTS = 3

REPORT_TIMEBASE = 0xFB
REPORT_SET_FEATURE = 0xFD
REPORT_ROTATION_VECTOR = 0x05
ROTATION_VECTOR_LEN = 14
REPORT_GYRO = 0x02
GYRO_LEN = 10
TIMEBASE_LEN = 5

Q14_SCALE = 1 << 14
ACCURACY_Q = 12  # SH-2 rotation-vector accuracy estimate is Q12 radians (bench-verify)
GYRO_Q = 9  # SH-2 calibrated gyroscope is Q9 rad/s  # verify Q-point on bench

DEFAULT_MAX_AGE_MS = 100
TICKS_PERIOD = 1 << 30  # MicroPython rp2 ticks_ms wrap


def _ticks_diff(a, b, period=TICKS_PERIOD):
    half = period // 2
    d = (a - b) % period
    if d >= half:
        d -= period
    return d


def parse_shtp_packet(raw):
    """Split one SHTP packet; return ``(channel, seq, payload, continuation)``.

    Raises ValueError on a short buffer, an impossible length, or a truncated packet.
    """
    if len(raw) < SHTP_HEADER_LEN:
        raise ValueError("SHTP packet shorter than 4-byte header")
    length = raw[0] | (raw[1] << 8)
    continuation = bool(length & 0x8000)
    length &= 0x7FFF
    if length < SHTP_HEADER_LEN:
        raise ValueError(f"SHTP length {length} below header size")
    if length > len(raw):
        raise ValueError(f"SHTP truncated: length {length} > {len(raw)} bytes")
    return raw[2], raw[3], bytes(raw[SHTP_HEADER_LEN:length]), continuation


def build_shtp_packet(channel, seq, payload):
    """Frame ``payload`` into one SHTP packet (used for tests and host-side tooling)."""
    length = SHTP_HEADER_LEN + len(payload)
    if length > 0x7FFF:
        raise ValueError("payload too long")
    return bytes([length & 0xFF, length >> 8, channel & 0xFF, seq & 0xFF]) + bytes(payload)


def build_set_feature_command(report_id=REPORT_ROTATION_VECTOR, interval_us=10000):
    """Payload for a Set Feature Command (channel 2). Layout unverified until bench bring-up."""
    return struct.pack("<BBBHIII", REPORT_SET_FEATURE, report_id, 0, 0, interval_us, 0, 0)


def _report_offset(payload, report_id, report_len, name):
    """Offset of the expected report, skipping an optional leading timebase report."""
    offset = 0
    if len(payload) >= TIMEBASE_LEN and payload[0] == REPORT_TIMEBASE:
        offset = TIMEBASE_LEN
    if len(payload) - offset < report_len:
        raise ValueError(f"{name} report truncated")
    if payload[offset] != report_id:
        raise ValueError(f"not a {name} report: 0x{payload[offset]:02X}")
    return offset


def _sensor_payload(raw):
    channel, _seq, payload, _cont = parse_shtp_packet(raw)
    if channel not in (SHTP_CHANNEL_REPORTS, 4, 5):
        raise ValueError(f"not a sensor-report channel: {channel}")
    return payload


def _to_q(value, q):
    return max(-32768, min(32767, int(round(value * (1 << q)))))


def parse_rotation_vector_report(payload):
    """Locate a Rotation Vector report in ``payload``.

    Accepts an optional leading timebase report (0xFB, 5 bytes). Returns
    ``(qx, qy, qz, qw, accuracy_rad)`` as floats, with the quaternion NOT yet normalised.
    """
    offset = _report_offset(
        payload, REPORT_ROTATION_VECTOR, ROTATION_VECTOR_LEN, "rotation vector")
    i, j, k, real, acc = struct.unpack_from("<hhhhh", payload, offset + 4)
    return (
        i / Q14_SCALE,
        j / Q14_SCALE,
        k / Q14_SCALE,
        real / Q14_SCALE,
        acc / (1 << ACCURACY_Q),
    )


def normalize_quaternion(qx, qy, qz, qw):
    """Return the unit quaternion ``(qx, qy, qz, qw)``; ValueError for a zero quaternion."""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-9:
        raise ValueError("zero-norm quaternion")
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def parse_rotation_vector(raw):
    """Full path: SHTP bytes -> normalised ``(qx, qy, qz, qw)``. Raises ValueError."""
    qx, qy, qz, qw, _acc = parse_rotation_vector_report(_sensor_payload(raw))
    return normalize_quaternion(qx, qy, qz, qw)


def build_rotation_vector_report(qx, qy, qz, qw, accuracy_rad=0.0, seq=0, status=0):
    """Encode a Rotation Vector report body (test/sim helper)."""
    return struct.pack(
        "<BBBBhhhhh", REPORT_ROTATION_VECTOR, seq & 0xFF, status & 0xFF, 0,
        _to_q(qx, 14), _to_q(qy, 14), _to_q(qz, 14), _to_q(qw, 14),
        _to_q(accuracy_rad, ACCURACY_Q),
    )


def parse_gyro_report(payload):
    """Locate a calibrated Gyroscope report in ``payload``; return ``(gx, gy, gz)`` rad/s.

    Accepts an optional leading timebase report (0xFB, 5 bytes).
    """
    offset = _report_offset(payload, REPORT_GYRO, GYRO_LEN, "gyroscope")
    x, y, z = struct.unpack_from("<hhh", payload, offset + 4)
    scale = 1 << GYRO_Q
    return (x / scale, y / scale, z / scale)


def parse_gyro(raw):
    """Full path: SHTP bytes -> ``(gx, gy, gz)`` rad/s. Raises ValueError."""
    return parse_gyro_report(_sensor_payload(raw))


def parse_sensor_reports(raw):
    """Full path for batched packets: SHTP bytes -> ``(quat, gyro)``; an absent one is None.

    Walks the rotation-vector, gyro and timebase reports in the payload (a repeated report
    replaces the earlier one). An unknown ID ends the walk once a sensor report is parsed.
    Raises ValueError on a truncated report, a zero quaternion or no sensor report.
    """
    payload = _sensor_payload(raw)
    quat = gyro = None
    offset = 0
    while offset < len(payload):
        rid = payload[offset]
        if rid == REPORT_ROTATION_VECTOR:
            report_len = ROTATION_VECTOR_LEN
        elif rid == REPORT_GYRO:
            report_len = GYRO_LEN
        elif rid == REPORT_TIMEBASE:
            report_len = TIMEBASE_LEN
        elif quat is not None or gyro is not None:
            break
        else:
            raise ValueError(f"unknown sensor report: 0x{rid:02X}")
        if len(payload) - offset < report_len:
            raise ValueError(f"sensor report 0x{rid:02X} truncated")
        report = payload[offset:offset + report_len]
        if rid == REPORT_ROTATION_VECTOR:
            quat = normalize_quaternion(*parse_rotation_vector_report(report)[:4])
        elif rid == REPORT_GYRO:
            gyro = parse_gyro_report(report)
        offset += report_len
    if quat is None and gyro is None:
        raise ValueError("no rotation vector or gyroscope report")
    return quat, gyro


def build_gyro_report(gx, gy, gz, seq=0, status=0):
    """Encode a calibrated Gyroscope report body (test/sim helper)."""
    return struct.pack(
        "<BBBBhhh", REPORT_GYRO, seq & 0xFF, status & 0xFF, 0,
        _to_q(gx, GYRO_Q), _to_q(gy, GYRO_Q), _to_q(gz, GYRO_Q),
    )


def is_stale(last_imu_ms, now_ms, max_age_ms=DEFAULT_MAX_AGE_MS):
    """True if no IMU report has arrived (None) or the last one is older than ``max_age_ms``."""
    if last_imu_ms is None:
        return True
    return _ticks_diff(now_ms, last_imu_ms) > max_age_ms
