"""Newline-delimited ASCII frames with a CRC-8 trailer for the Pico 2 <-> host UART.

Wire format: ``TYPE[,field...]*HH\\n`` where ``HH`` is the upper-case hex CRC-8
(poly 0x07, init 0x00, no reflection, no xorout) of every byte before the ``*``.

Message types and field conventions:
    HB     seq                              host -> pico heartbeat
    ANT    left_us, right_us                host -> pico antenna pulse widths
    FOOT   left, right, estop               pico -> host debounced (1 = asserted)
    IMU    qx, qy, qz, qw, gx, gy, gz, age_ms
                                            pico -> host unit quaternion, gyro rad/s,
                                            age of the older of the two reports
    FAULT  active, reason                   pico -> host watchdog state (1/0, token)

Pure Python for both CPython and MicroPython: no typing, dataclasses or numpy.
"""

CRC8_POLY = 0x07
MSG_TYPES = ("HB", "ANT", "FOOT", "IMU", "FAULT")

_FIELD_SEP = ","
_CRC_SEP = "*"


def crc8(data, poly=CRC8_POLY):
    """CRC-8 (poly 0x07, init 0) over ``data`` (bytes/bytearray)."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ poly) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def _check_ascii_token(text, what):
    for ch in text:
        o = ord(ch)
        if o < 0x21 or o > 0x7E or ch == _FIELD_SEP or ch == _CRC_SEP:
            raise ValueError(f"invalid character in {what}: {ch!r}")


def encode(msg_type, *fields):
    """Build one frame as bytes, including the trailing newline."""
    if msg_type not in MSG_TYPES:
        raise ValueError(f"unknown message type: {msg_type!r}")
    parts = [msg_type]
    for field in fields:
        text = str(field)
        if text:
            _check_ascii_token(text, "field")
        parts.append(text)
    body = _FIELD_SEP.join(parts).encode()
    return body + (f"{_CRC_SEP}{crc8(body):02X}\n").encode()


def decode(line):
    """Parse one frame; return ``(msg_type, fields)``. Raise ValueError if malformed."""
    if isinstance(line, str):
        line = line.encode()
    line = bytes(line)
    if line.endswith(b"\n"):
        line = line[:-1]
    if line.endswith(b"\r"):
        line = line[:-1]
    idx = line.rfind(b"*")
    if idx < 0:
        raise ValueError("missing CRC separator")
    body = line[:idx]
    crc_txt = line[idx + 1 :]
    if len(crc_txt) != 2:
        raise ValueError("bad CRC field length")
    crc_txt = crc_txt.decode()
    for ch in crc_txt:
        if ch not in "0123456789ABCDEF":
            raise ValueError("bad CRC field")
    for byte in body:
        if byte < 0x20 or byte > 0x7E:
            raise ValueError("non-printable byte in frame")
    if int(crc_txt, 16) != crc8(body):
        raise ValueError("CRC mismatch")
    parts = body.decode().split(_FIELD_SEP)
    msg_type = parts[0]
    if msg_type not in MSG_TYPES:
        raise ValueError(f"unknown message type: {msg_type!r}")
    return msg_type, tuple(parts[1:])
