"""Clean-room, minimal BNO085 SHTP framing + Rotation Vector (0x05) parser.

Apache-2.0, written from the public SHTP/SH-2 packet layout only: no CEVA or Adafruit
source was consulted or ported. Full SH-2 initialisation (reset handshake, product-ID
exchange, feature enable timing) is bench-gated and NOT claimed verified here; this module
only frames/parses bytes so the logic is host-testable.

SHTP header: ``length_lsb, length_msb, channel, seq`` (bit 15 of length = continuation).
Rotation Vector report (ID 0x05, 14 bytes): ``id, seq, status, delay, i, j, k, real,
accuracy`` with i/j/k/real signed Q14 and accuracy signed Q12 radians (little-endian).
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
TIMEBASE_LEN = 5

Q14_SCALE = 1 << 14
ACCURACY_Q = 12  # SH-2 rotation-vector accuracy estimate is Q12 radians (bench-verify)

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


def parse_rotation_vector_report(payload):
    """Locate a Rotation Vector report in ``payload``.

    Accepts an optional leading timebase report (0xFB, 5 bytes). Returns
    ``(qx, qy, qz, qw, accuracy_rad)`` as floats, with the quaternion NOT yet normalised.
    """
    offset = 0
    if len(payload) >= TIMEBASE_LEN and payload[0] == REPORT_TIMEBASE:
        offset = TIMEBASE_LEN
    if len(payload) - offset < ROTATION_VECTOR_LEN:
        raise ValueError("rotation vector report truncated")
    if payload[offset] != REPORT_ROTATION_VECTOR:
        raise ValueError(f"not a rotation vector report: 0x{payload[offset]:02X}")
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
    channel, _seq, payload, _cont = parse_shtp_packet(raw)
    if channel not in (SHTP_CHANNEL_REPORTS, 4, 5):
        raise ValueError(f"not a sensor-report channel: {channel}")
    qx, qy, qz, qw, _acc = parse_rotation_vector_report(payload)
    return normalize_quaternion(qx, qy, qz, qw)


def build_rotation_vector_report(qx, qy, qz, qw, accuracy_rad=0.0, seq=0, status=0):
    """Encode a Rotation Vector report body (test/sim helper)."""

    def q14(v):
        return max(-32768, min(32767, int(round(v * Q14_SCALE))))

    acc = max(-32768, min(32767, int(round(accuracy_rad * (1 << ACCURACY_Q)))))
    return struct.pack(
        "<BBBBhhhhh", REPORT_ROTATION_VECTOR, seq & 0xFF, status & 0xFF, 0,
        q14(qx), q14(qy), q14(qz), q14(qw), acc,
    )


def is_stale(last_imu_ms, now_ms, max_age_ms=DEFAULT_MAX_AGE_MS):
    """True if no IMU report has arrived (None) or the last one is older than ``max_age_ms``."""
    if last_imu_ms is None:
        return True
    return _ticks_diff(now_ms, last_imu_ms) > max_age_ms
