# SPDX-License-Identifier: Apache-2.0
"""Clean-room Feetech STS3215 protocol codec, serial bus, and hardware HAL (no MuJoCo)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

import numpy as np

from electronics.spec import RAILS
from firmware.pico2.host_bridge import PicoHostBridge
from runtime.config import (
    DEFAULT_CENTRE_TICK,
    MAX_SERVO_ID,
    MAX_TICK,
    MIN_TICK,
    STS_JOINTS,
    RobotConfig,
)
from sim.hal import JOINTS, STS3215_STALL_NM, Obs, pack_joints, require_real

BROADCAST_ID = 0xFE
TICKS_PER_RAD = 4096.0 / (2.0 * math.pi)

INSTR_PING = 0x01
INSTR_READ = 0x02
INSTR_WRITE = 0x03
INSTR_SYNC_READ = 0x82
INSTR_SYNC_WRITE = 0x83

# Register map (docs/WIRING.md §8; unverified entries marked for bench check).
REG_ID = 5
REG_TORQUE_ENABLE = 40  # verify against Feetech STS table
REG_GOAL_POS = 42       # verify against Feetech STS table
REG_LOCK = 55
REG_POS = 56
REG_SPEED = 58          # est.; verify against Feetech STS table
REG_LOAD = 60           # est.; verify against Feetech STS table
REG_VOLT = 62
REG_TEMP = 63

_TELEM_START = REG_POS
_TELEM_LEN = 8  # pos_L/H, speed_L/H, load_L/H, volt (0.1 V est.), temp (C est.)
_MAX_RESYNC_BYTES = 64

_SPEED_SIGN_BIT = 15    # est.; verify sign-bit format against Feetech STS table
_LOAD_SIGN_BIT = 10     # est.; verify sign-bit format against Feetech STS table
_LOAD_SCALE = 1000.0    # est.; 0..1000 -> 0..100% of stall torque
_VOLT_SCALE = 0.1       # est.; register 62 is 0.1 V/LSB (docs/WIRING.md §8 T6)

_ANT_CENTER_US = 1500.0                 # est. MG90S neutral pulse (us)
_ANT_MIN_US = 1000                      # est. MG90S min pulse (us)
_ANT_MAX_US = 2000                      # est. MG90S max pulse (us)
_ANT_HALF_RANGE_RAD = math.pi / 2.0     # est. MG90S +/-90 deg half-travel


class ByteStream(Protocol):
    """Minimal byte-oriented transport seam (serial.Serial or in-memory test double)."""

    def write(self, data: bytes) -> object: ...
    def read(self, size: int) -> bytes: ...


def checksum(data: bytes | bytearray | memoryview) -> int:
    """Compute Feetech STS packet checksum: ``(~sum(data)) & 0xFF``."""
    return (~sum(data)) & 0xFF


def _require_u8(value: int, name: str, *, lo: int = 0, hi: int = 0xFF) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise ValueError(f"{name} must be an int in [{lo}, {hi}]: {value!r}")
    return value


def encode_packet(sid: int, instr: int, params: bytes = b"") -> bytes:
    """Encode one Feetech STS instruction frame ``0xFF 0xFF id len instr params... chk``."""
    sid_i = _require_u8(sid, "sid", hi=BROADCAST_ID)
    instr_i = _require_u8(instr, "instr")
    payload = bytes(params)
    length = len(payload) + 2
    if length > 0xFF:
        raise ValueError(f"Packet payload too long: {len(payload)} bytes")
    body = bytes((sid_i, length, instr_i)) + payload
    return b"\xff\xff" + body + bytes((checksum(body),))


def decode_packet(frame: bytes) -> tuple[int, int, bytes]:
    """Validate and decode one STS frame into ``(sid, err_or_instr, params)``."""
    if len(frame) < 6:
        raise ValueError(f"Frame too short: {len(frame)} bytes")
    if frame[0] != 0xFF or frame[1] != 0xFF:
        raise ValueError(f"Invalid STS header: {frame[:2]!r}")
    sid = frame[2]
    length = frame[3]
    if length < 2 or len(frame) != length + 4:
        raise ValueError(f"Length mismatch: header length={length}, frame={len(frame)} bytes")
    expected = checksum(frame[2:-1])
    if frame[-1] != expected:
        raise ValueError(f"Checksum mismatch: got 0x{frame[-1]:02X}, expected 0x{expected:02X}")
    return sid, frame[4], bytes(frame[5:-1])


def encode_goal_ticks(
    rad: float,
    centre_tick: int = DEFAULT_CENTRE_TICK,
    sign: float = 1.0,
) -> int:
    """Convert logical angle (rad) to clamped STS3215 goal ticks [0, 4095]."""
    angle = require_real(rad, "rad")
    ticks = round(centre_tick + sign * angle * TICKS_PER_RAD)
    return max(MIN_TICK, min(MAX_TICK, ticks))


def decode_pos_ticks(
    ticks: int,
    centre_tick: int = DEFAULT_CENTRE_TICK,
    sign: float = 1.0,
) -> float:
    """Convert raw STS3215 position ticks to logical angle (rad)."""
    return ((ticks - centre_tick) / TICKS_PER_RAD) * sign


def decode_signed_mag16(raw: int, sign_bit: int = _SPEED_SIGN_BIT) -> int:
    """Decode a 16-bit sign-magnitude integer (verify sign-bit format against Feetech STS table)."""
    mask = 1 << sign_bit
    return -(raw & (mask - 1)) if (raw & mask) else (raw & (mask - 1))


def encode_signed_mag16(val: int, sign_bit: int = _SPEED_SIGN_BIT) -> int:
    """Encode a signed integer into 16-bit sign-magnitude (verify sign-bit format against STS)."""
    limit = (1 << sign_bit) - 1
    mag = min(abs(int(val)), limit)
    return (mag | (1 << sign_bit)) if val < 0 else mag


def _quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert scalar-last unit quaternion (x, y, z, w) to 3x3 body->world rotation matrix."""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-2:
        raise ValueError(f"invalid quaternion norm: {norm!r}")
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class StsBus:
    """Half-duplex Feetech STS3215 packet bus over an injected byte stream."""

    def __init__(self, stream: ByteStream) -> None:
        self._stream = stream
        self.bad_packets = 0
        self.last_errors: dict[int, int] = {}

    def _write(self, frame: bytes, *, expect_reply: bool = False) -> None:
        if expect_reply:
            reset = getattr(self._stream, "reset_input_buffer", None)
            if callable(reset):
                reset()
        self._stream.write(frame)
        flush = getattr(self._stream, "flush", None)
        if flush is not None:
            flush()

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._stream.read(n - len(buf))
            if not chunk:
                raise TimeoutError(f"STS bus read timeout: got {len(buf)}/{n} bytes")
            buf.extend(chunk)
        return bytes(buf)

    def _read_packet(self) -> tuple[int, int, bytes]:
        stray = 0
        prev_ff = False
        while True:
            b = self._stream.read(1)
            if not b:
                self.bad_packets += 1
                raise TimeoutError("STS packet timeout")
            byte = b[0]
            if byte == 0xFF:
                if prev_ff:
                    break
                prev_ff = True
                continue
            stray += 1 + int(prev_ff)
            prev_ff = False
            if stray > _MAX_RESYNC_BYTES:
                self.bad_packets += 1
                raise ValueError("STS preamble resync failed")

        while True:
            b = self._stream.read(1)
            if not b:
                self.bad_packets += 1
                raise TimeoutError("STS packet timeout")
            sid = b[0]
            if sid != 0xFF:
                break
            stray += 1
            if stray > _MAX_RESYNC_BYTES:
                self.bad_packets += 1
                raise ValueError("STS preamble resync failed")

        try:
            length = self._read_exact(1)[0]
        except TimeoutError:
            self.bad_packets += 1
            raise
        if not (2 <= length <= 253):
            self.bad_packets += 1
            raise ValueError(f"Invalid STS packet header length: {length}")
        try:
            body = self._read_exact(length)
        except TimeoutError:
            self.bad_packets += 1
            raise
        try:
            pkt = decode_packet(bytes((0xFF, 0xFF, sid, length)) + body)
        except ValueError:
            self.bad_packets += 1
            raise
        if stray > 0:
            self.bad_packets += 1
        return pkt

    def ping(self, sid: int) -> bool:
        """Ping one servo ID; return True if a valid reply with matching ID arrives."""
        sid_i = _require_u8(sid, "sid", lo=0, hi=MAX_SERVO_ID)
        self._write(encode_packet(sid_i, INSTR_PING), expect_reply=True)
        try:
            rx_sid, err, _params = self._read_packet()
        except (TimeoutError, ValueError):
            return False
        if rx_sid != sid_i:
            self.bad_packets += 1
            return False
        self.last_errors[rx_sid] = err
        return True

    def read(self, sid: int, addr: int, length: int) -> bytes:
        """Read ``length`` register bytes starting at ``addr`` from one servo."""
        sid_i = _require_u8(sid, "sid", lo=0, hi=MAX_SERVO_ID)
        addr_i = _require_u8(addr, "addr")
        len_i = _require_u8(length, "length", lo=1)
        self._write(
            encode_packet(sid_i, INSTR_READ, bytes((addr_i, len_i))),
            expect_reply=True,
        )
        rx_sid, err, params = self._read_packet()
        if rx_sid != sid_i or len(params) != len_i:
            self.bad_packets += 1
            raise ValueError(
                f"Unexpected READ reply from {rx_sid} (expected {sid_i}, {len_i} bytes)"
            )
        self.last_errors[rx_sid] = err
        return params

    def write(self, sid: int, addr: int, data: bytes, *, ack: bool = True) -> None:
        """Write register bytes starting at ``addr``; reads status reply unless broadcast."""
        sid_i = _require_u8(sid, "sid", hi=BROADCAST_ID)
        addr_i = _require_u8(addr, "addr")
        payload = bytes(data)
        if not payload:
            raise ValueError("write data must be non-empty")
        expect_reply = ack and sid_i != BROADCAST_ID
        self._write(
            encode_packet(sid_i, INSTR_WRITE, bytes((addr_i,)) + payload),
            expect_reply=expect_reply,
        )
        if expect_reply:
            rx_sid, err, _params = self._read_packet()
            if rx_sid != sid_i:
                self.bad_packets += 1
                raise ValueError(f"Unexpected WRITE reply from {rx_sid} (expected {sid_i})")
            self.last_errors[rx_sid] = err

    def sync_write(self, addr: int, items: Sequence[tuple[int, bytes]]) -> None:
        """Broadcast uniform-length register writes to multiple servos in one frame."""
        if not items:
            return
        addr_i = _require_u8(addr, "addr")
        first_len = len(items[0][1])
        if first_len == 0:
            raise ValueError("sync_write item data must be non-empty")
        chunks = [bytes((addr_i, first_len))]
        for sid, data in items:
            sid_i = _require_u8(sid, "sid", lo=0, hi=MAX_SERVO_ID)
            d = bytes(data)
            if len(d) != first_len:
                raise ValueError("All sync_write items must have equal byte length")
            chunks.append(bytes((sid_i,)) + d)
        self._write(encode_packet(BROADCAST_ID, INSTR_SYNC_WRITE, b"".join(chunks)))

    def sync_read(self, sids: Sequence[int], addr: int, length: int) -> dict[int, bytes]:
        """Read ``length`` bytes at ``addr`` across ``sids``; omits missing or bad replies."""
        if not sids:
            return {}
        addr_i = _require_u8(addr, "addr")
        len_i = _require_u8(length, "length", lo=1)
        clean_sids = [_require_u8(s, "sid", lo=0, hi=MAX_SERVO_ID) for s in sids]
        expected = set(clean_sids)
        if len(expected) != len(clean_sids):
            raise ValueError("sync_read sids must not contain duplicates")
        self._write(
            encode_packet(BROADCAST_ID, INSTR_SYNC_READ, bytes((addr_i, len_i, *clean_sids))),
            expect_reply=True,
        )
        for sid in clean_sids:
            self.last_errors.pop(sid, None)

        replies: dict[int, bytes] = {}
        for _ in clean_sids:
            try:
                rx_sid, err, params = self._read_packet()
            except TimeoutError:
                break
            except ValueError:
                continue
            if rx_sid not in expected or rx_sid in replies or len(params) != len_i:
                self.bad_packets += 1
                continue
            self.last_errors[rx_sid] = err
            replies[rx_sid] = params
        return replies


class StsRobot:
    """Real-hardware HAL adapter combining ``StsBus`` (14 STS3215) and ``PicoHostBridge``."""

    def __init__(
        self,
        bus: StsBus,
        bridge: PicoHostBridge,
        cfg: RobotConfig,
        *,
        max_missed_reads: int = 3,      # est. transient bus misses tolerated post-init
        max_temp_c: float = 70.0,       # est. STS3215 thermal cutoff (C)
        max_imu_age_ms: int = 100,      # est. IMU staleness ceiling (ms)
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            not isinstance(max_missed_reads, int)
            or isinstance(max_missed_reads, bool)
            or max_missed_reads < 0
        ):
            raise ValueError(f"max_missed_reads must be a non-negative int: {max_missed_reads!r}")
        if (
            not isinstance(max_imu_age_ms, int)
            or isinstance(max_imu_age_ms, bool)
            or max_imu_age_ms < 0
        ):
            raise ValueError(f"max_imu_age_ms must be a non-negative int: {max_imu_age_ms!r}")
        self.bus = bus
        self.bridge = bridge
        self.cfg = cfg
        self.max_missed_reads = max_missed_reads
        self.max_temp_c = require_real(max_temp_c, "max_temp_c", gt=0.0)
        self.max_imu_age_ms = max_imu_age_ms
        self._clock = clock
        self._t0: float | None = None
        self._last_imu_rx_s: float | None = None

        # REG_VOLT (62) measures 2S_SERVO downstream of F_MAIN + K_ESTOP (6.4 V est.).
        self.min_servo_v = float(RAILS[cfg.sku]["2S_SERVO"].min_v)

        joint_idx = {j: i for i, j in enumerate(JOINTS)}
        self._sts_entries = tuple(
            (joint_idx[j], cfg.servos[j][0], cfg.servos[j][1], cfg.signs[j])
            for j in STS_JOINTS
        )
        self._sts_sids = tuple(sid for _, sid, _, _ in self._sts_entries)
        self._left_ant = (joint_idx["left_antenna"], cfg.signs["left_antenna"])
        self._right_ant = (joint_idx["right_antenna"], cfg.signs["right_antenna"])

        self.missed_reads = 0
        self._has_valid_read = False
        self.last_servo_errors: dict[int, int] = {}
        self.last_min_volts: float | None = None
        self.last_max_temp_c: float | None = None
        self._last_qpos = np.zeros(len(JOINTS), dtype=np.float64)
        self._last_qvel = np.zeros(len(JOINTS), dtype=np.float64)
        self._last_torque = np.zeros(len(JOINTS), dtype=np.float64)
        self._ant_rad = [0.0, 0.0]

    def _poll_bridge(self) -> float:
        msgs = self.bridge.poll()
        now = float(self._clock())
        if any(msg_type == "IMU" for msg_type, _ in msgs):
            self._last_imu_rx_s = now
        return now

    def read(self) -> Obs:
        """Heartbeat Pico, poll telemetry, sync-read STS3215 sensors, and return ``Obs``."""
        self.bridge.send_heartbeat()
        now = self._poll_bridge()
        replies = self.bus.sync_read(self._sts_sids, _TELEM_START, _TELEM_LEN)
        self.last_servo_errors = {
            sid: self.bus.last_errors[sid]
            for sid in self._sts_sids
            if sid in replies and sid in self.bus.last_errors
        }

        valid_servos = 0
        volts: list[float] = []
        temps: list[float] = []
        for idx, sid, centre, sign in self._sts_entries:
            blk = replies.get(sid)
            if blk is None:
                continue
            ticks = int.from_bytes(blk[0:2], "little")
            if not (MIN_TICK <= ticks <= MAX_TICK):
                self.bus.bad_packets += 1
                continue
            valid_servos += 1
            vel_raw = decode_signed_mag16(int.from_bytes(blk[2:4], "little"), _SPEED_SIGN_BIT)
            load_raw = decode_signed_mag16(int.from_bytes(blk[4:6], "little"), _LOAD_SIGN_BIT)
            self._last_qpos[idx] = decode_pos_ticks(ticks, centre, sign)
            self._last_qvel[idx] = (vel_raw / TICKS_PER_RAD) * sign
            self._last_torque[idx] = (load_raw / _LOAD_SCALE) * STS3215_STALL_NM * sign
            volts.append(blk[6] * _VOLT_SCALE)
            temps.append(float(blk[7]))

        if valid_servos < len(self._sts_entries):
            self.missed_reads += 1
        else:
            self.missed_reads = 0
            self._has_valid_read = True

        if volts:
            self.last_min_volts = min(volts)
            self.last_max_temp_c = max(temps)

        self._last_qpos[self._left_ant[0]] = self._ant_rad[0]
        self._last_qpos[self._right_ant[0]] = self._ant_rad[1]
        self._last_qvel[self._left_ant[0]] = 0.0
        self._last_qvel[self._right_ant[0]] = 0.0
        self._last_torque[self._left_ant[0]] = 0.0
        self._last_torque[self._right_ant[0]] = 0.0

        if self.bridge.imu is None:
            gravity: np.ndarray | None = None
            gyro: np.ndarray | None = None
            trunk_up_z = 0.0
        else:
            qx, qy, qz, qw, gx, gy, gz, _age_ms = self.bridge.imu
            rot_imu = _quat_to_rot(qx, qy, qz, qw)
            gravity = self.cfg.imu_to_robot @ (-rot_imu[2, :])
            gyro = self.cfg.imu_to_robot @ np.array([gx, gy, gz], dtype=np.float64)
            trunk_up_z = float(-gravity[2])

        if self._t0 is None:
            self._t0 = now
        return Obs(
            t=now - self._t0,
            qpos=self._last_qpos.copy(),
            qvel=self._last_qvel.copy(),
            torque=self._last_torque.copy(),
            root_z=None,
            trunk_up_z=trunk_up_z,
            gravity=gravity,
            gyro=gyro,
        )

    def _ant_us(self, logical_rad: float, sign: float) -> int:
        pulse = round(_ANT_CENTER_US + (logical_rad * sign / _ANT_HALF_RANGE_RAD) * 500.0)
        return max(_ANT_MIN_US, min(_ANT_MAX_US, pulse))

    def tick(self, targets: Mapping[str, float]) -> Obs:
        """Validate/clip 16-joint targets, command STS3215 + antennas, and return ``read()``."""
        if any(isinstance(v, bool | np.bool_) for v in targets.values()):
            raise ValueError("Targets values must be finite real numbers, not bool")
        vec = pack_joints(dict(targets), "Targets")
        clipped = np.array(
            [np.clip(vec[i], *self.cfg.limits[j]) for i, j in enumerate(JOINTS)],
            dtype=np.float64,
        )
        self._poll_bridge()
        if self.bridge.foot is not None and self.bridge.foot[2]:
            return self.read()

        items = [
            (sid, encode_goal_ticks(float(clipped[idx]), centre, sign).to_bytes(2, "little"))
            for idx, sid, centre, sign in self._sts_entries
        ]
        self.bus.sync_write(REG_GOAL_POS, items)

        left_rad = float(clipped[self._left_ant[0]])
        right_rad = float(clipped[self._right_ant[0]])
        self._ant_rad = [left_rad, right_rad]
        self.bridge.send_antennas(
            self._ant_us(left_rad, self._left_ant[1]),
            self._ant_us(right_rad, self._right_ant[1]),
        )
        return self.read()

    def torque(self, on: bool) -> None:
        """Preload present positions before enabling torque (docs/WIRING.md §8 T8)."""
        if not on:
            self.bus.sync_write(REG_TORQUE_ENABLE, [(sid, b"\x00") for sid in self._sts_sids])
            return
        present = self.bus.sync_read(self._sts_sids, REG_POS, 2)
        if len(present) != len(self._sts_sids):
            raise RuntimeError("cannot enable torque: missing or invalid present position reply")
        goal_items: list[tuple[int, bytes]] = []
        for sid in self._sts_sids:
            raw = present[sid]
            ticks = int.from_bytes(raw, "little")
            if not (MIN_TICK <= ticks <= MAX_TICK):
                raise RuntimeError(
                    "cannot enable torque: missing or invalid present position reply"
                )
            goal_items.append((sid, raw))
        self.bus.sync_write(REG_GOAL_POS, goal_items)
        self.bus.sync_write(REG_TORQUE_ENABLE, [(sid, b"\x01") for sid in self._sts_sids])

    def fault(self) -> str | None:
        """Return highest-priority active fault label, or None when healthy."""
        if self.bridge.foot is not None and self.bridge.foot[2]:
            return "estop"
        if self.bridge.fault is not None and self.bridge.fault[0]:
            return "pico"
        if self.bridge.imu is None or self._last_imu_rx_s is None:
            return "imu_stale"
        host_ms = max(0.0, float(self._clock()) - self._last_imu_rx_s) * 1000.0
        if self.bridge.imu[7] + host_ms > self.max_imu_age_ms:
            return "imu_stale"
        if self.missed_reads > self.max_missed_reads or (
            not self._has_valid_read and self.missed_reads > 0
        ):
            return "bus"
        if any(err != 0 for err in self.last_servo_errors.values()):
            return "servo"
        if self.last_min_volts is not None and self.last_min_volts < self.min_servo_v:
            return "low_volts"
        if self.last_max_temp_c is not None and self.last_max_temp_c > self.max_temp_c:
            return "hot"
        return None

    def close(self) -> None:
        """Disable servo torque on shutdown."""
        self.torque(False)
