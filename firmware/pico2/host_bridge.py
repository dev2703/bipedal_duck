"""Host-side (CPython) bridge to the Pico 2 over any injected line-oriented stream.

No pyserial dependency: pass any object with ``write(bytes)`` and either ``readline()`` or
``read_line()`` (a ``serial.Serial``, ``io.BytesIO``, socket file, or a test double).
Reads must be non-blocking-ish: an empty/``None`` line means "nothing available".
"""

import math

from firmware.pico2 import protocol

HB_SEQ_MOD = 1 << 16


class PicoHostBridge:
    """Encodes HB/ANT frames and parses FOOT/IMU/FAULT frames."""

    def __init__(self, stream):
        self._stream = stream
        self._hb_seq = 0
        self.bad_frames = 0
        self.foot = None  # (left, right, estop) bools, or None before the first FOOT
        self.imu = None  # (qx, qy, qz, qw, gx, gy, gz, age_ms)
        self.fault = None  # (active: bool, reason: str)

    # -- host -> pico ----------------------------------------------------------------
    def _write(self, frame):
        self._stream.write(frame)
        flush = getattr(self._stream, "flush", None)
        if flush is not None:
            flush()

    def send_heartbeat(self):
        """Send an ``HB`` frame with an incrementing sequence number; return it."""
        seq = self._hb_seq
        self._hb_seq = (seq + 1) % HB_SEQ_MOD
        self._write(protocol.encode("HB", seq))
        return seq

    def send_antennas(self, left_us, right_us):
        """Send an ``ANT`` frame (pico clamps to 1000-2000 us)."""
        if not (math.isfinite(left_us) and math.isfinite(right_us)):
            raise ValueError("antenna pulse widths must be finite")
        self._write(protocol.encode("ANT", int(left_us), int(right_us)))

    # -- pico -> host ----------------------------------------------------------------
    def _read_line(self):
        reader = getattr(self._stream, "read_line", None) or self._stream.readline
        return reader()

    @staticmethod
    def parse(line):
        """Decode one frame into ``(msg_type, value)``; ValueError if malformed.

        FOOT -> ``(left, right, estop)`` bools; IMU -> ``(qx, qy, qz, qw, gx, gy, gz, age_ms)``;
        FAULT -> ``(active, reason)``; HB/ANT echoes -> raw field tuples.
        IMU also requires a unit quaternion (norm within 1e-2) and ``age_ms >= 0``.
        """
        msg_type, fields = protocol.decode(line)
        if msg_type == "FOOT":
            if len(fields) != 3:
                raise ValueError("FOOT needs 3 fields")
            if any(f not in ("0", "1") for f in fields):
                raise ValueError("FOOT fields must be 0 or 1")
            return msg_type, tuple(f == "1" for f in fields)
        if msg_type == "IMU":
            if len(fields) != 8:
                raise ValueError("IMU needs 8 fields")
            values = tuple(float(f) for f in fields[:7])
            if not all(math.isfinite(v) for v in values):
                raise ValueError("IMU quaternion and gyro must be finite")
            age_ms = int(fields[7])
            if age_ms < 0:
                raise ValueError("IMU age_ms must be >= 0")
            qx, qy, qz, qw = values[:4]
            norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            if abs(norm - 1.0) > 1e-2:
                raise ValueError(f"IMU quaternion not unit: norm={norm}")
            return msg_type, (*values, age_ms)
        if msg_type == "FAULT":
            if len(fields) != 2:
                raise ValueError("FAULT needs 2 fields")
            return msg_type, (fields[0] == "1", fields[1])
        return msg_type, fields

    def poll(self, max_frames=64):
        """Drain pending lines, update cached state, return the list of parsed messages.

        Malformed frames are counted in ``bad_frames`` and skipped.
        """
        messages = []
        for _ in range(max_frames):
            line = self._read_line()
            if not line:
                break
            try:
                msg_type, value = self.parse(line)
            except ValueError:
                self.bad_frames += 1
                continue
            if msg_type == "FOOT":
                self.foot = value
            elif msg_type == "IMU":
                self.imu = value
            elif msg_type == "FAULT":
                self.fault = value
            messages.append((msg_type, value))
        return messages
