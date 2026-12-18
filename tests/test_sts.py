"""runtime.config RobotConfig and runtime.sts codec, StsBus and StsRobot on pure-Python fakes."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from firmware.pico2 import protocol
from firmware.pico2.host_bridge import PicoHostBridge
from runtime.config import DEFAULT_CENTRE_TICK, DEFAULT_JOINT_LIMITS, STS_JOINTS, RobotConfig
from runtime.sts import (
    BROADCAST_ID,
    INSTR_PING,
    INSTR_READ,
    INSTR_SYNC_READ,
    INSTR_SYNC_WRITE,
    INSTR_WRITE,
    REG_GOAL_POS,
    REG_POS,
    REG_TORQUE_ENABLE,
    TICKS_PER_RAD,
    StsBus,
    StsRobot,
    _quat_to_rot,
    checksum,
    decode_packet,
    decode_pos_ticks,
    decode_signed_mag16,
    encode_goal_ticks,
    encode_packet,
    encode_signed_mag16,
)
from sim.hal import ANTENNA_JOINTS, DEFAULT_SIGNS, JOINTS, STS3215_STALL_NM

REPO_ROOT = Path(__file__).resolve().parents[1]
IDX = {j: i for i, j in enumerate(JOINTS)}
ROT_Z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
HALF_TICK_RAD = 0.5 / TICKS_PER_RAD
_DEFAULT = RobotConfig.default()
_SERVOS = dict(_DEFAULT.servos)
_LIMITS = dict(DEFAULT_JOINT_LIMITS)
WIRING_IDS = {  # docs/WIRING.md canonical STS3215 bus IDs
    "right_hip_yaw": 10,
    "right_hip_roll": 11,
    "right_hip_pitch": 12,
    "right_knee": 13,
    "right_ankle": 14,
    "left_hip_yaw": 20,
    "left_hip_roll": 21,
    "left_hip_pitch": 22,
    "left_knee": 23,
    "left_ankle": 24,
    "neck_pitch": 30,
    "head_pitch": 31,
    "head_yaw": 32,
    "head_roll": 33,
}


def _with(base: dict, **changes) -> dict:
    """Copy `base` with `changes` applied; a None value deletes that key."""
    return {k: v for k, v in {**base, **changes}.items() if v is not None}


def _kw(**over) -> dict:
    base = {
        "sku": "base",
        "servos": dict(_SERVOS),
        "signs": dict(_DEFAULT.signs),
        "imu_to_robot": np.eye(3),
        "limits": dict(_LIMITS),
    }
    return {**base, **over}


def _cfg(**over) -> RobotConfig:
    return RobotConfig(**_kw(**over))


# --- runtime.config --------------------------------------------------------------------------


@pytest.mark.parametrize("sku", ["base", "edge"])
def test_default_config(sku: str) -> None:
    cfg = RobotConfig.default(sku)
    assert cfg.sku == sku
    assert len(STS_JOINTS) == 14 and not set(STS_JOINTS) & ANTENNA_JOINTS
    assert list(cfg.servos) == list(STS_JOINTS)
    assert {j: sid for j, (sid, _) in cfg.servos.items()} == WIRING_IDS
    assert {tick for _, tick in cfg.servos.values()} == {DEFAULT_CENTRE_TICK} == {2048}
    assert cfg.signs == {j: DEFAULT_SIGNS.get(j, 1.0) for j in JOINTS}
    assert cfg.signs["right_hip_pitch"] == cfg.signs["right_antenna"] == -1.0
    np.testing.assert_array_equal(cfg.imu_to_robot, np.eye(3))
    assert cfg.imu_to_robot.dtype == np.float64 and not cfg.imu_to_robot.flags.writeable
    assert cfg.limits == DEFAULT_JOINT_LIMITS and list(cfg.limits) == list(JOINTS)
    assert cfg == RobotConfig.default(sku) and cfg != "not a config"


def test_config_accepts_boundaries_and_normalises() -> None:
    src = ROT_Z90.tolist()
    cfg = _cfg(
        servos=_with(_SERVOS, left_hip_yaw=(np.int64(253), 0), left_knee=(1, 4095)),
        signs={"head_yaw": -1},
        imu_to_robot=src,
    )
    assert cfg.servos["left_hip_yaw"] == (253, 0) and type(cfg.servos["left_hip_yaw"][0]) is int
    assert cfg.signs["head_yaw"] == -1.0 and type(cfg.signs["head_yaw"]) is float
    assert cfg.signs["right_hip_pitch"] == -1.0  # overrides merge onto DEFAULT_SIGNS
    src[0][0] = 9.0
    np.testing.assert_array_equal(cfg.imu_to_robot, ROT_Z90)  # stored as a copy
    assert _cfg(signs={}).signs == _DEFAULT.signs


def test_config_save_load_round_trip(tmp_path: Path) -> None:
    cfg = _cfg(
        sku="edge",
        servos=_with(_SERVOS, left_knee=(14, 1900), right_ankle=(4, 2200)),
        signs={"head_yaw": -1.0},
        imu_to_robot=ROT_Z90,
        limits=_with(_LIMITS, head_yaw=(-1.0, 1.0)),
    )
    path = tmp_path / "nested" / "robot.json"
    cfg.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"sku", "servos", "signs", "imu_to_robot", "limits"}
    assert data["servos"]["left_knee"] == [14, 1900] and data["imu_to_robot"] == ROT_Z90.tolist()
    back = RobotConfig.load(path)
    assert back == cfg and back != _DEFAULT
    assert back.servos == cfg.servos and back.limits["head_yaw"] == (-1.0, 1.0)
    np.testing.assert_array_equal(back.imu_to_robot, ROT_Z90)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("signs"),
        lambda d: d.update(extra=1),
        lambda d: d["servos"].update(left_knee=[4, 5000]),
        lambda d: d.update(sku="pro"),
    ],
    ids=["missing_key", "extra_key", "tick_out_of_range", "unknown_sku"],
)
def test_config_load_rejects_bad_json(tmp_path: Path, mutate) -> None:
    path = tmp_path / "robot.json"
    _DEFAULT.save(path)
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        RobotConfig.load(path)
    path.write_text("[]")
    with pytest.raises(ValueError, match="exact keys"):
        RobotConfig.load(path)


_KNEE_ID = _SERVOS["left_knee"][0]


def _knee(entry) -> dict:
    """Constructor overrides replacing (None: deleting) the left_knee servo entry."""
    return {"servos": _with(_SERVOS, left_knee=entry)}


@pytest.mark.parametrize(
    ("over", "match"),
    [
        pytest.param({"sku": "pro"}, "sku must be one of", id="sku_unknown"),
        pytest.param({"sku": None}, "sku must be one of", id="sku_none"),
        pytest.param({"servos": [1, 2]}, "mapping", id="servos_list"),
        pytest.param(_knee(None), r"missing=\['left_knee'\]", id="missing"),
        pytest.param(
            {"servos": _with(_SERVOS, left_antenna=(15, 2048))},
            r"extra=\['left_antenna'\]",
            id="extra_antenna_servo",
        ),
        pytest.param(
            {"servos": _with(_SERVOS, right_knee=(_KNEE_ID, 2048))},
            "Duplicate servo ID",
            id="dup_id",
        ),
        pytest.param(_knee((0, 2048)), r"\[1, 253\]", id="id_0"),
        pytest.param(_knee((254, 2048)), r"\[1, 253\]", id="id_254"),
        pytest.param(_knee((True, 2048)), r"\[1, 253\]", id="id_bool"),
        pytest.param(_knee((4.0, 2048)), r"\[1, 253\]", id="id_float"),
        pytest.param(_knee((4, -1)), r"\[0, 4095\]", id="tick_neg"),
        pytest.param(_knee((4, 4096)), r"\[0, 4095\]", id="tick_4096"),
        pytest.param(_knee((4, False)), r"\[0, 4095\]", id="tick_bool"),
        pytest.param(_knee((4, 2048.0)), r"\[0, 4095\]", id="tick_f"),
        pytest.param(_knee((4,)), "pair", id="pair_short"),
        pytest.param(_knee((4, 2048, 0)), "pair", id="pair_long"),
        pytest.param(_knee("ab"), "pair", id="pair_str"),
        pytest.param({"imu_to_robot": 2.0 * np.eye(3)}, "orthonormal", id="imu_scaled"),
        pytest.param(
            {"imu_to_robot": [[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
            "orthonormal",
            id="imu_shear",
        ),
        pytest.param({"imu_to_robot": np.diag([1.0, 1.0, -1.0])}, "right-handed", id="imu_det_neg"),
        pytest.param({"imu_to_robot": -np.eye(3)}, "right-handed", id="imu_inversion"),
        pytest.param({"imu_to_robot": np.eye(2)}, "3x3", id="imu_2x2"),
        pytest.param({"imu_to_robot": np.full((3, 3), np.nan)}, "finite", id="imu_nan"),
        pytest.param({"imu_to_robot": np.eye(3, dtype=bool)}, "3x3", id="imu_bool_array"),
        pytest.param(
            {"imu_to_robot": [[True, 0, 0], [0, 1, 0], [0, 0, 1]]}, "imu_to_robot", id="imu_bool"
        ),
        pytest.param({"signs": {"head_yaw": 0.5}}, "signs must be", id="sign_half"),
        pytest.param({"signs": {"head_yaw": True}}, "signs must be", id="sign_bool"),
        pytest.param({"signs": {"head_yaw": math.nan}}, "signs must be", id="sign_nan"),
        pytest.param({"signs": {"bogus": 1.0}}, "Unknown joint", id="sign_unknown"),
        pytest.param({"signs": [("head_yaw", 1.0)]}, "signs must be a mapping", id="signs_list"),
        pytest.param({"limits": [1, 2]}, "mapping", id="limits_list"),
        pytest.param({"limits": _with(_LIMITS, head_yaw=None)}, "missing=", id="limit_missing"),
        pytest.param({"limits": _with(_LIMITS, bogus=(0.0, 1.0))}, "extra=", id="limit_extra"),
        pytest.param({"limits": _with(_LIMITS, head_yaw=(0.5, 0.5))}, "lo < hi", id="limit_eq"),
        pytest.param({"limits": _with(_LIMITS, head_yaw=(0.6, 0.5))}, "lo < hi", id="limit_inv"),
        pytest.param({"limits": _with(_LIMITS, head_yaw=(math.nan, 1.0))}, "finite", id="lim_nan"),
        pytest.param({"limits": _with(_LIMITS, head_yaw=(-1.0, math.inf))}, "finite", id="lim_inf"),
        pytest.param({"limits": _with(_LIMITS, head_yaw=(True, 1.0))}, "finite", id="limit_bool"),
        pytest.param({"limits": _with(_LIMITS, head_yaw=(-1.0,))}, "pair", id="limit_short"),
    ],
)
def test_config_rejects_invalid(over: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RobotConfig(**_kw(**over))


# --- runtime.sts codec -----------------------------------------------------------------------


def test_checksum_and_golden_frames() -> None:
    assert checksum(b"") == 0xFF
    assert checksum(bytes([0x01, 0x02, 0x01])) == 0xFB
    assert checksum(bytes([0x80, 0x80, 0x01])) == 0xFE  # sum overflows a byte
    assert encode_packet(1, INSTR_PING) == bytes.fromhex("FFFF010201FB")
    # Read 2 bytes of present position (0x38) from ID 1.
    assert encode_packet(1, INSTR_READ, bytes((REG_POS, 2))) == bytes.fromhex("FFFF0104023802BE")


@pytest.mark.parametrize(
    ("sid", "instr", "params"),
    [(1, INSTR_PING, b""), (BROADCAST_ID, INSTR_SYNC_WRITE, bytes(range(40))), (0, 0, b"\xff")],
)
def test_packet_round_trip(sid: int, instr: int, params: bytes) -> None:
    frame = encode_packet(sid, instr, params)
    assert frame[:2] == b"\xff\xff" and frame[3] == len(params) + 2
    assert decode_packet(frame) == (sid, instr, params)


@pytest.mark.parametrize(
    ("frame", "match"),
    [
        (bytes.fromhex("FFFF0102"), "too short"),
        (bytes.fromhex("FEFF010201FB"), "header"),
        (bytes.fromhex("FFFF010201FB00"), "Length mismatch"),
        (bytes.fromhex("FFFF010101FC"), "Length mismatch"),  # length field < 2
        (bytes.fromhex("FFFF010201FA"), "Checksum mismatch"),
    ],
)
def test_decode_packet_rejects_malformed(frame: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        decode_packet(frame)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((0xFF, INSTR_PING), "sid"),
        ((-1, INSTR_PING), "sid"),
        ((True, INSTR_PING), "sid"),
        ((1, 0x100), "instr"),
        ((1, INSTR_WRITE, bytes(254)), "too long"),
    ],
)
def test_encode_packet_rejects_bad_fields(args: tuple, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        encode_packet(*args)


def test_goal_ticks_and_position_decode_with_sign_and_centre() -> None:
    assert TICKS_PER_RAD == pytest.approx(4096 / (2 * math.pi))
    assert encode_goal_ticks(0.0) == DEFAULT_CENTRE_TICK
    assert encode_goal_ticks(math.pi / 2) == 3072
    assert encode_goal_ticks(math.pi / 2, sign=-1.0) == 1024
    assert encode_goal_ticks(math.pi / 4, centre_tick=1000, sign=-1.0) == 488
    assert (encode_goal_ticks(10.0), encode_goal_ticks(-10.0)) == (4095, 0)
    assert decode_pos_ticks(3072) == pytest.approx(math.pi / 2)
    assert decode_pos_ticks(3072, sign=-1.0) == pytest.approx(-math.pi / 2)
    assert decode_pos_ticks(1000 + 512, centre_tick=1000) == pytest.approx(math.pi / 4)
    for rad in (-1.2, -0.3, 0.0, 0.7, 1.5):
        for centre, sign in ((2048, 1.0), (1900, -1.0)):
            ticks = encode_goal_ticks(rad, centre, sign)
            assert abs(decode_pos_ticks(ticks, centre, sign) - rad) <= HALF_TICK_RAD
    for bad in (math.nan, math.inf, True, "0.1"):
        with pytest.raises(ValueError, match="rad"):
            encode_goal_ticks(bad)


def test_sign_magnitude_speed_and_load_fields() -> None:
    assert decode_signed_mag16(0x8000 | 100) == -100 and decode_signed_mag16(100) == 100
    assert decode_signed_mag16((1 << 10) | 500, 10) == -500
    assert encode_signed_mag16(-100) == 0x8000 | 100
    assert encode_signed_mag16(-5000, 10) == (1 << 10) | 1023  # magnitude clamps
    for v in (-1000, -1, 0, 1, 1000):
        assert decode_signed_mag16(encode_signed_mag16(v)) == v
        assert decode_signed_mag16(encode_signed_mag16(v, 10), 10) == v


# --- in-memory fakes -------------------------------------------------------------------------


class Scripted:
    """Byte stream that serves preloaded reply bytes and records every written frame."""

    def __init__(self, rx: bytes = b"") -> None:
        self.rx = bytearray(rx)
        self.written: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.written.append(bytes(data))

    def read(self, size: int) -> bytes:
        out = bytes(self.rx[:size])
        del self.rx[:size]
        return out


def _regs(pos: int = 2048, speed: int = 0, load: int = 0, volt: int = 74, temp: int = 30):
    regs = bytearray(256)
    for addr, value in ((REG_POS, pos), (REG_POS + 2, speed), (REG_POS + 4, load)):
        regs[addr : addr + 2] = value.to_bytes(2, "little")
    regs[REG_POS + 6 : REG_POS + 8] = bytes((volt, temp))
    return regs


class FakeServos(Scripted):
    """STS3215 bus double: decodes each instruction, updates registers, queues status replies.

    Servos in `dead` never answer; servos in `corrupt` answer with a flipped checksum; `errors`
    sets a servo's status error byte. Goal writes are adopted as the present position (an ideal
    servo), so tick() can be read back.
    """

    def __init__(self, sids) -> None:
        super().__init__()
        self.regs = {sid: _regs() for sid in sids}
        self.dead: set[int] = set()
        self.corrupt: set[int] = set()
        self.errors: dict[int, int] = {}

    def write(self, data: bytes) -> None:
        super().write(data)
        sid, instr, params = decode_packet(bytes(data))
        if instr == INSTR_PING:
            self._reply(sid)
        elif instr == INSTR_READ:
            self._reply(sid, params[0], params[1])
        elif instr == INSTR_WRITE:
            for s in self.regs if sid == BROADCAST_ID else (sid,):
                self._set(s, params[0], params[1:])
            if sid != BROADCAST_ID:
                self._reply(sid)
        elif instr == INSTR_SYNC_WRITE:
            addr, n = params[0], params[1]
            for i in range(2, len(params), n + 1):
                self._set(params[i], addr, params[i + 1 : i + 1 + n])
        elif instr == INSTR_SYNC_READ:
            for s in params[2:]:
                self._reply(s, params[0], params[1])

    def _set(self, sid: int, addr: int, data: bytes) -> None:
        if sid in self.regs:
            self.regs[sid][addr : addr + len(data)] = data
            if addr == REG_GOAL_POS:
                self.regs[sid][REG_POS : REG_POS + 2] = data[:2]

    def _reply(self, sid: int, addr: int = 0, n: int = 0) -> None:
        if sid in self.dead or sid not in self.regs:
            return
        err = self.errors.get(sid, 0)
        frame = bytearray(encode_packet(sid, err, bytes(self.regs[sid][addr : addr + n])))
        if sid in self.corrupt:
            frame[-1] ^= 0xFF
        self.rx += frame


def _telem(servos: FakeServos, sid: int, **kw) -> None:
    servos.regs[sid][REG_POS : REG_POS + 8] = _regs(**kw)[REG_POS : REG_POS + 8]


def _telem_all(servos: FakeServos, **kw) -> None:
    for sid in servos.regs:
        _telem(servos, sid, **kw)


class FakeLines:
    """Pico UART double: `write` records frames, `readline` pops queued lines."""

    def __init__(self) -> None:
        self.incoming: list[bytes] = []
        self.written: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.written.append(data)

    def readline(self) -> bytes:
        return self.incoming.pop(0) if self.incoming else b""


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _imu(pico: FakeLines, quat=(0.0, 0.0, 0.0, 1.0), gyro=(0.0, 0.0, 0.0), age_ms=0) -> None:
    pico.incoming.append(protocol.encode("IMU", *quat, *gyro, age_ms))


def _rig(cfg: RobotConfig | None = None, **kw):
    cfg = cfg or RobotConfig.default()
    servos = FakeServos(sid for sid, _ in cfg.servos.values())
    pico, clock = FakeLines(), Clock()
    robot = StsRobot(StsBus(servos), PicoHostBridge(pico), cfg, clock=clock, **kw)
    return robot, servos, pico, clock


# --- runtime.sts.StsBus ----------------------------------------------------------------------


def test_bus_ping_read_write_against_fake_servos() -> None:
    servos = FakeServos([1, 2])
    bus = StsBus(servos)
    assert bus.ping(1) and not bus.ping(3)  # ID 3 is absent: timeout
    assert servos.written[0] == bytes.fromhex("FFFF010201FB")
    assert bus.bad_packets == 1

    _telem(servos, 2, pos=0x0123)
    assert bus.read(2, REG_POS, 2) == b"\x23\x01"
    assert servos.written[-1] == encode_packet(2, INSTR_READ, bytes((REG_POS, 2)))

    bus.write(1, REG_GOAL_POS, b"\x00\x08")
    assert servos.regs[1][REG_GOAL_POS : REG_GOAL_POS + 2] == b"\x00\x08"
    assert servos.rx == b""  # status reply consumed
    bus.write(BROADCAST_ID, REG_TORQUE_ENABLE, b"\x01")  # broadcast: no status reply
    assert [r[REG_TORQUE_ENABLE] for r in servos.regs.values()] == [1, 1] and servos.rx == b""
    bus.write(2, REG_TORQUE_ENABLE, b"\x00", ack=False)
    assert servos.regs[2][REG_TORQUE_ENABLE] == 0 and len(servos.rx) == 6  # reply left unread
    assert bus.bad_packets == 1
    with pytest.raises(ValueError, match="non-empty"):
        bus.write(1, REG_GOAL_POS, b"")


_OK = encode_packet(1, 0, b"\x34\x12")
_BAD_REPLIES = [
    pytest.param(b"", TimeoutError, "timeout", id="silent"),
    pytest.param(_OK[:3], TimeoutError, "timeout", id="short_header"),
    pytest.param(_OK[:6], TimeoutError, "timeout", id="short_body"),
    pytest.param(_OK[:-1] + bytes((_OK[-1] ^ 0xFF,)), ValueError, "Checksum", id="checksum"),
    pytest.param(b"\x00" + _OK[1:], TimeoutError, "timeout", id="bad_magic"),  # all stray
    pytest.param(bytes.fromhex("FFFF0101FD"), ValueError, "header", id="len_lt_2"),
]


@pytest.mark.parametrize(("reply", "exc", "match"), _BAD_REPLIES)
def test_bus_read_and_ping_count_bad_replies(reply: bytes, exc: type, match: str) -> None:
    bus = StsBus(Scripted(reply))
    with pytest.raises(exc, match=match):
        bus.read(1, REG_POS, 2)
    assert bus.bad_packets == 1
    bus = StsBus(Scripted(reply))
    assert bus.ping(1) is False and bus.bad_packets == 1


@pytest.mark.parametrize(
    "reply", [encode_packet(2, 0, b"\x34\x12"), encode_packet(1, 0, b"\x34")], ids=["sid", "len"]
)
def test_bus_read_rejects_unexpected_reply(reply: bytes) -> None:
    bus = StsBus(Scripted(reply))
    with pytest.raises(ValueError, match="Unexpected READ"):
        bus.read(1, REG_POS, 2)
    assert bus.bad_packets == 1


def test_bus_ping_and_write_reject_foreign_reply() -> None:
    bus = StsBus(Scripted(encode_packet(2, 0, b"")))
    assert bus.ping(1) is False and bus.bad_packets == 1
    bus = StsBus(Scripted(encode_packet(2, 0, b"")))
    with pytest.raises(ValueError, match="Unexpected WRITE"):
        bus.write(1, REG_GOAL_POS, b"\x00\x08")
    assert bus.bad_packets == 1


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda b: b.read(254, REG_POS, 2), "sid"),
        (lambda b: b.read(1, 256, 2), "addr"),
        (lambda b: b.read(1, REG_POS, 0), "length"),
        (lambda b: b.ping(True), "sid"),
        (lambda b: b.sync_read([1, 1], REG_POS, 2), "duplicates"),
        (lambda b: b.sync_read([1, 254], REG_POS, 2), "sid"),
        (lambda b: b.sync_write(REG_GOAL_POS, [(1, b"\x00\x08"), (2, b"\x00")]), "equal byte"),
        (lambda b: b.sync_write(REG_GOAL_POS, [(1, b"")]), "non-empty"),
        (lambda b: b.sync_write(REG_GOAL_POS, [(254, b"\x00")]), "sid"),
    ],
)
def test_bus_rejects_bad_arguments_before_writing(call, match: str) -> None:
    stream = Scripted()
    with pytest.raises(ValueError, match=match):
        call(StsBus(stream))
    assert stream.written == []


def test_bus_sync_write_frame_and_effect() -> None:
    servos = FakeServos([1, 2, 3])
    bus = StsBus(servos)
    bus.sync_write(REG_GOAL_POS, [(1, b"\x00\x08"), (3, b"\xff\x0f")])
    payload = bytes((REG_GOAL_POS, 2, 1, 0x00, 0x08, 3, 0xFF, 0x0F))
    assert servos.written == [encode_packet(BROADCAST_ID, INSTR_SYNC_WRITE, payload)]
    goals = {sid: bytes(r[REG_GOAL_POS : REG_GOAL_POS + 2]) for sid, r in servos.regs.items()}
    assert goals == {1: b"\x00\x08", 2: b"\x00\x00", 3: b"\xff\x0f"}
    assert servos.rx == b""  # broadcast: nothing to read back
    bus.sync_write(REG_GOAL_POS, [])
    assert len(servos.written) == 1


def test_bus_sync_read_collects_and_skips_bad_replies() -> None:
    servos = FakeServos([1, 2, 3, 4])
    bus = StsBus(servos)
    for sid in servos.regs:
        _telem(servos, sid, pos=sid * 100)
    want = {sid: (sid * 100).to_bytes(2, "little") for sid in (1, 2, 3, 4)}
    assert bus.sync_read([1, 2, 3, 4], REG_POS, 2) == want and bus.bad_packets == 0
    assert servos.written[0] == encode_packet(
        BROADCAST_ID, INSTR_SYNC_READ, bytes((REG_POS, 2, 1, 2, 3, 4))
    )

    servos.corrupt, servos.dead = {2}, {4}
    got = bus.sync_read([1, 2, 3, 4], REG_POS, 2)
    assert got == {1: want[1], 3: want[3]}
    assert bus.bad_packets == 2  # one bad checksum + one timeout
    assert servos.rx == b""

    n_written = len(servos.written)
    assert bus.sync_read([], REG_POS, 2) == {} and len(servos.written) == n_written


def test_bus_sync_read_rejects_foreign_short_and_repeated_replies() -> None:
    stream = Scripted(
        encode_packet(9, 0, b"\x00\x00")  # unexpected ID
        + encode_packet(1, 0, b"\x00")  # wrong length
        + encode_packet(2, 0, b"\x01\x00")
        + encode_packet(2, 0, b"\x02\x00")  # repeated ID
    )
    bus = StsBus(stream)
    assert bus.sync_read([1, 2, 3, 4], REG_POS, 2) == {2: b"\x01\x00"}
    assert bus.bad_packets == 3


class FlushingServos(FakeServos):
    """FakeServos with pyserial's `reset_input_buffer`: drops pending rx and logs the call."""

    def __init__(self, sids) -> None:
        super().__init__(sids)
        self.events: list[str] = []

    def reset_input_buffer(self) -> None:
        self.events.append("reset")
        self.rx.clear()

    def write(self, data: bytes) -> None:
        self.events.append("write")
        super().write(data)


def test_bus_flushes_stale_input_before_reply_transactions() -> None:
    servos = FlushingServos([1, 2])
    bus = StsBus(servos)
    _telem(servos, 1, pos=0x0123)
    servos.rx += encode_packet(1, 0, b"\x99\x09")  # stale reply from an earlier timeout
    assert bus.read(1, REG_POS, 2) == b"\x23\x01" and bus.bad_packets == 0
    assert servos.events == ["reset", "write"]

    for call in (
        lambda: bus.ping(1),
        lambda: bus.write(1, REG_GOAL_POS, b"\x00\x08"),
        lambda: bus.sync_read([1, 2], REG_POS, 2),
    ):
        servos.events.clear()
        servos.rx += b"\x55\xaa"
        call()
        assert servos.events == ["reset", "write"] and servos.rx == b""
    assert bus.bad_packets == 0

    for call in (  # no reply expected: nothing to flush
        lambda: bus.sync_write(REG_GOAL_POS, [(1, b"\x00\x08")]),
        lambda: bus.write(BROADCAST_ID, REG_TORQUE_ENABLE, b"\x01"),
        lambda: bus.write(2, REG_TORQUE_ENABLE, b"\x00", ack=False),
    ):
        servos.events.clear()
        call()
        assert servos.events == ["write"]


@pytest.mark.parametrize(
    "noise",
    [b"\x55\xaa\xff\x00", b"\xff", b"\xff\xff\xff", bytes(64)],
    ids=["stray", "ff_pad", "ff_pad3", "stray_64"],
)
def test_bus_resyncs_past_leading_noise_and_counts_it(noise: bytes) -> None:
    bus = StsBus(Scripted(noise + _OK))  # Scripted has no reset_input_buffer: noise survives
    assert bus.read(1, REG_POS, 2) == b"\x34\x12" and bus.bad_packets == 1
    bus = StsBus(Scripted(noise + _OK))
    assert bus.ping(1) is True and bus.bad_packets == 1


@pytest.mark.parametrize("noise", [bytes(65), b"\xff" * 67], ids=["stray_65", "ff_pad_65"])
def test_bus_resync_gives_up_after_64_stray_bytes(noise: bytes) -> None:
    bus = StsBus(Scripted(noise + _OK))
    with pytest.raises(ValueError, match="resync failed"):
        bus.read(1, REG_POS, 2)
    assert bus.bad_packets == 1
    bus = StsBus(Scripted(noise + _OK))
    assert bus.ping(1) is False and bus.bad_packets == 1


def test_bus_sync_read_resyncs_between_replies() -> None:
    stream = Scripted(
        encode_packet(1, 0, b"\x01\x00") + b"\x00\xff\x13" + encode_packet(2, 0, b"\x02\x00")
    )
    bus = StsBus(stream)
    assert bus.sync_read([1, 2], REG_POS, 2) == {1: b"\x01\x00", 2: b"\x02\x00"}
    assert bus.bad_packets == 1


# --- runtime.sts.StsRobot --------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw",
    [
        {"max_missed_reads": -1},
        {"max_missed_reads": True},
        {"max_missed_reads": 2.5},
        {"max_imu_age_ms": -1},
        {"max_imu_age_ms": False},
        {"max_imu_age_ms": 99.9},
        {"max_temp_c": 0.0},
        {"max_temp_c": math.nan},
        {"max_temp_c": True},
    ],
)
def test_robot_rejects_bad_thresholds(kw: dict) -> None:
    with pytest.raises(ValueError):
        _rig(**kw)


def test_read_decodes_telemetry_with_signs_and_centre_ticks() -> None:
    cfg = _cfg(servos=_with(_SERVOS, left_knee=(_KNEE_ID, 1900)), signs={"left_knee": -1.0})
    robot, servos, pico, clock = _rig(cfg)
    hip_id = cfg.servos["right_hip_pitch"][0]  # default sign -1
    _telem(servos, _KNEE_ID, pos=1900 + 512, speed=0x8000 | 100, load=(1 << 10) | 500, volt=71)
    _telem(servos, hip_id, pos=2048 - 1024, speed=200, load=250, temp=45)
    clock.t = 5.0
    obs = robot.read()

    k, h = IDX["left_knee"], IDX["right_hip_pitch"]
    assert obs.qpos[k] == pytest.approx(-math.pi / 4)  # +512 ticks, sign -1
    assert obs.qvel[k] == pytest.approx(100 / TICKS_PER_RAD)  # -100 ticks/s, sign -1
    assert obs.torque[k] == pytest.approx(0.5 * STS3215_STALL_NM)  # -50 % load, sign -1
    assert obs.qpos[h] == pytest.approx(math.pi / 2)
    assert obs.qvel[h] == pytest.approx(-200 / TICKS_PER_RAD)
    assert obs.torque[h] == pytest.approx(-0.25 * STS3215_STALL_NM)
    rest = [i for i in range(len(JOINTS)) if i not in (k, h)]
    assert not obs.qpos[rest].any() and not obs.qvel[rest].any() and not obs.torque[rest].any()
    assert robot.last_min_volts == pytest.approx(7.1) and robot.last_max_temp_c == 45.0

    assert obs.t == 0.0 and obs.root_z is None
    assert obs.qpos.shape == obs.qvel.shape == obs.torque.shape == (len(JOINTS),)
    obs.qpos[k] = 99.0  # returned arrays are copies of the cache
    clock.t = 5.25
    again = robot.read()
    assert again.t == 0.25 and again.qpos[k] == pytest.approx(-math.pi / 4)


def _ant_frame(robot: StsRobot, pico: FakeLines, left: float, right: float) -> tuple:
    targets = {**dict.fromkeys(JOINTS, 0.0), "left_antenna": left, "right_antenna": right}
    robot.tick(targets)
    return [protocol.decode(f)[1] for f in pico.written if f.startswith(b"ANT")][-1]


def test_tick_clips_to_limits_and_writes_goal_ticks() -> None:
    cfg = _cfg(limits=_with(_LIMITS, head_yaw=(-0.5, 0.5)))
    robot, servos, pico, _ = _rig(cfg)
    targets = {
        **dict.fromkeys(JOINTS, 0.0),
        "head_yaw": 2.0,
        "left_hip_pitch": -9.0,
        "right_hip_pitch": -0.35,
        "left_knee": 0.7,
        "left_antenna": math.pi / 4,
        "right_antenna": math.pi / 4,
    }
    obs = robot.tick(targets)
    clipped = {**targets, "head_yaw": 0.5, "left_hip_pitch": _LIMITS["left_hip_pitch"][0]}

    sid, instr, params = decode_packet(servos.written[0])
    assert (sid, instr, params[:2]) == (BROADCAST_ID, INSTR_SYNC_WRITE, bytes((REG_GOAL_POS, 2)))
    goals = {params[i]: int.from_bytes(params[i + 1 : i + 3], "little") for i in range(2, 44, 3)}
    assert len(params) == 2 + 3 * 14
    assert goals == {
        cfg.servos[j][0]: encode_goal_ticks(clipped[j], cfg.servos[j][1], cfg.signs[j])
        for j in STS_JOINTS
    }
    assert goals[cfg.servos["head_yaw"][0]] == round(2048 + 0.5 * TICKS_PER_RAD)
    assert goals[cfg.servos["right_hip_pitch"][0]] == round(2048 + 0.35 * TICKS_PER_RAD)

    sts_idx = [IDX[j] for j in STS_JOINTS]
    np.testing.assert_allclose(
        obs.qpos[sts_idx], [clipped[j] for j in STS_JOINTS], atol=HALF_TICK_RAD
    )
    assert obs.qpos[IDX["left_antenna"]] == obs.qpos[IDX["right_antenna"]] == math.pi / 4
    assert [protocol.decode(f) for f in pico.written] == [
        ("ANT", ("1750", "1250")),  # right antenna mirrored (sign -1)
        ("HB", ("0",)),
    ]


@pytest.mark.parametrize(
    ("left", "right", "pulses"),
    [
        (0.0, 0.0, ("1500", "1500")),
        (math.pi / 2, math.pi / 2, ("2000", "1000")),
        (-math.pi / 2, -math.pi / 2, ("1000", "2000")),
        (9.9, -9.9, ("2000", "2000")),  # clipped to the +-1.5708 rad joint limits
    ],
)
def test_tick_antenna_pwm_mapping(left: float, right: float, pulses: tuple) -> None:
    robot, _, pico, _ = _rig()
    assert _ant_frame(robot, pico, left, right) == pulses


def test_antenna_pwm_clamps_to_1000_2000_us_with_wide_limits() -> None:
    wide = _with(_LIMITS, left_antenna=(-3.0, 3.0), right_antenna=(-3.0, 3.0))
    robot, _, pico, _ = _rig(_cfg(limits=wide))
    assert _ant_frame(robot, pico, 3.0, 3.0) == ("2000", "1000")
    assert _ant_frame(robot, pico, -3.0, -3.0) == ("1000", "2000")


@pytest.mark.parametrize(
    "change",
    [{"head_yaw": True}, {"head_yaw": np.bool_(False)}, {"head_yaw": math.nan}, {"bogus": 0.0}],
)
def test_tick_rejects_bad_targets_without_bus_traffic(change: dict) -> None:
    robot, servos, pico, _ = _rig()
    with pytest.raises(ValueError):
        robot.tick({**dict.fromkeys(JOINTS, 0.0), **change})
    targets = dict.fromkeys(JOINTS, 0.0)
    del targets["left_knee"]
    with pytest.raises(ValueError, match="missing"):
        robot.tick(targets)
    assert servos.written == [] and pico.written == []


def _rodrigues(axis, angle: float) -> np.ndarray:
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def test_read_rotates_imu_gravity_and_gyro_into_robot_frame() -> None:
    robot, _, pico, _ = _rig(_cfg(imu_to_robot=ROT_Z90))
    obs = robot.read()  # no IMU frame yet: no fabricated upright attitude
    assert obs.gravity is None and obs.gyro is None and obs.trunk_up_z == 0.0

    # +90 deg about IMU x (scalar-last on the wire): IMU-frame gravity (0, -1, 0), as in SimHAL;
    # a 90 deg yaw mount maps it to robot +x, and IMU gyro (0.1, 0.2, 0.3) to (-0.2, 0.1, 0.3).
    s = math.sqrt(0.5)
    _imu(pico, (s, 0.0, 0.0, s), (0.1, 0.2, 0.3))
    obs = robot.read()
    np.testing.assert_allclose(obs.gravity, (1.0, 0.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(obs.gyro, (-0.2, 0.1, 0.3), atol=1e-12)
    assert obs.trunk_up_z == pytest.approx(0.0, abs=1e-12)

    axis, angle = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0), 0.6
    quat = (*(axis * math.sin(angle / 2)), math.cos(angle / 2))
    _imu(pico, tuple(1.005 * q for q in quat), (0.5, -0.25, 1.0))  # within 1e-2: normalised
    obs = robot.read()
    expected = ROT_Z90 @ _rodrigues(axis, angle).T @ np.array([0.0, 0.0, -1.0])
    np.testing.assert_allclose(obs.gravity, expected, atol=1e-12)
    np.testing.assert_allclose(obs.gyro, ROT_Z90 @ np.array([0.5, -0.25, 1.0]), atol=1e-12)
    assert obs.trunk_up_z == pytest.approx(-expected[2], abs=1e-12)
    assert obs.root_z is None

    _imu(pico, tuple(2.0 * q for q in quat))  # non-unit: the bridge drops it, last frame kept
    again = robot.read()
    assert robot.bridge.bad_frames == 1
    np.testing.assert_array_equal(again.gravity, obs.gravity)


@pytest.mark.parametrize(
    "quat",
    [(0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 2.0), (0.0, 0.0, 0.0, 0.98), (math.nan, 0.0, 0.0, 1.0)],
    ids=["zero", "double", "short", "nan"],
)
def test_quat_to_rot_rejects_non_unit_quaternions(quat: tuple) -> None:
    with pytest.raises(ValueError, match="invalid quaternion norm"):
        _quat_to_rot(*quat)


def test_quat_to_rot_normalises_near_unit_quaternion() -> None:
    np.testing.assert_allclose(_quat_to_rot(0.0, 0.0, 0.0, 1.009), np.eye(3), atol=1e-12)


@pytest.mark.parametrize("max_missed", [0, 3])
def test_missed_reads_reuse_cached_state_then_trip_bus(max_missed: int) -> None:
    robot, servos, pico, _ = _rig(max_missed_reads=max_missed)
    _telem(servos, _KNEE_ID, pos=2048 + 512, speed=100, load=300)
    _imu(pico)
    good = robot.read()
    assert robot.fault() is None and robot.missed_reads == 0

    servos.dead = set(servos.regs)
    _telem_all(servos, pos=0, speed=7, load=9)  # would change the state if it were read
    for miss in range(1, max_missed + 2):
        obs = robot.read()
        assert robot.missed_reads == miss
        np.testing.assert_array_equal(obs.qpos, good.qpos)
        np.testing.assert_array_equal(obs.qvel, good.qvel)
        np.testing.assert_array_equal(obs.torque, good.torque)
        assert robot.fault() == ("bus" if miss > max_missed else None)
    assert robot.bus.bad_packets == max_missed + 1  # one timeout per silent sync_read

    servos.dead.clear()
    obs = robot.read()
    assert robot.missed_reads == 0 and robot.fault() is None
    assert obs.qpos[IDX["left_knee"]] == pytest.approx(decode_pos_ticks(0))


def test_partial_miss_keeps_only_the_silent_servo_cached() -> None:
    robot, servos, pico, _ = _rig()
    _imu(pico)
    robot.read()
    servos.dead = {_KNEE_ID}
    _telem_all(servos, pos=2048 + 512)
    obs = robot.read()
    assert robot.missed_reads == 1 and robot.bus.bad_packets == 1
    assert obs.qpos[IDX["left_knee"]] == 0.0
    assert obs.qpos[IDX["left_hip_roll"]] == pytest.approx(math.pi / 4)


def test_fault_priority_estop_pico_imu_stale_bus_servo_low_volts_hot() -> None:
    robot, servos, pico, _ = _rig()
    _telem_all(servos, volt=63, temp=71)  # 6.3 V < 6.4 V 2S_SERVO minimum (est.); 71 C > 70 C
    servos.dead = {_KNEE_ID}
    servos.errors = {WIRING_IDS["head_yaw"]: 0x20}  # STS status error byte (overload bit)
    pico.incoming += [protocol.encode("FOOT", 0, 0, 1), protocol.encode("FAULT", 1, "hb_timeout")]
    for _ in range(robot.max_missed_reads + 1):
        robot.read()

    steps = [
        (lambda: None, "estop"),
        (lambda: pico.incoming.append(protocol.encode("FOOT", 1, 1, 0)), "pico"),
        (lambda: pico.incoming.append(protocol.encode("FAULT", 0, "ok")), "imu_stale"),
        (lambda: _imu(pico), "bus"),
        (servos.dead.clear, "servo"),
        (servos.errors.clear, "low_volts"),
        (lambda: _telem_all(servos, volt=74, temp=71), "hot"),
        (lambda: _telem_all(servos, volt=74, temp=70), None),
    ]
    for clear_one, expected in steps:
        clear_one()
        robot.read()
        assert robot.fault() == expected


@pytest.mark.parametrize(
    ("age_ms", "host_s", "stale"),
    [
        (100, 0.0, False),  # Pico-reported age alone, at the limit
        (101, 0.0, True),
        (0, 0.0625, False),  # host time since the last IMU frame alone (dead UART)
        (0, 0.125, True),
        (37, 0.0625, False),  # the two ages add: 99.5 ms
        (50, 0.0625, True),  # 112.5 ms although neither part exceeds 100 ms
    ],
)
def test_imu_stale_from_pico_age_and_host_rx_clock(age_ms: int, host_s: float, stale: bool) -> None:
    robot, _, pico, clock = _rig()
    _imu(pico, age_ms=age_ms)
    robot.read()
    clock.t = host_s
    assert robot.fault() == ("imu_stale" if stale else None)


def test_imu_stale_until_first_frame_and_after_uart_silence() -> None:
    robot, _, pico, clock = _rig()
    robot.read()
    assert robot.fault() == "imu_stale"  # no IMU frame yet
    _imu(pico)
    robot.read()
    assert robot.fault() is None

    clock.t = 0.5
    robot.read()  # UART silent: the cached frame still claims age 0
    assert robot.bridge.imu[7] == 0 and robot.fault() == "imu_stale"
    _imu(pico)
    robot.read()
    assert robot.fault() is None

    clock.t = 1.0
    pico.incoming.append(protocol.encode("IMU", 0, 0, 0, 1, 12))  # legacy frame: no refresh
    robot.read()
    assert robot.bridge.bad_frames == 1 and robot.fault() == "imu_stale"


@pytest.mark.parametrize(
    ("volt", "temp", "max_temp_c", "expected"),
    [
        (64, 70, 70.0, None),  # 64 * 0.1 V == 6.4 V: at the minimum, not below
        (63, 30, 70.0, "low_volts"),
        (74, 71, 70.0, "hot"),
        (74, 51, 50.0, "hot"),
        (74, 50, 50.0, None),
    ],
)
def test_low_volts_and_hot_thresholds(volt: int, temp: int, max_temp_c: float, expected) -> None:
    robot, servos, pico, _ = _rig(max_temp_c=max_temp_c)
    assert robot.min_servo_v == 6.4  # 2S_SERVO rail minimum (est.)
    _telem_all(servos, volt=volt, temp=temp)
    _imu(pico)
    robot.read()
    assert robot.fault() == expected


def test_edge_sku_uses_its_2s_servo_rail_minimum() -> None:
    robot, *_ = _rig(RobotConfig.default("edge"))
    assert robot.min_servo_v == 6.4


def test_torque_and_close_sync_write_torque_enable() -> None:
    robot, servos, _, _ = _rig()
    robot.torque(True)
    assert {r[REG_TORQUE_ENABLE] for r in servos.regs.values()} == {1}
    robot.close()
    assert {r[REG_TORQUE_ENABLE] for r in servos.regs.values()} == {0}
    sid, instr, params = decode_packet(servos.written[-1])
    assert (sid, instr) == (BROADCAST_ID, INSTR_SYNC_WRITE)
    assert params[:2] == bytes((REG_TORQUE_ENABLE, 1))
    assert sorted(params[2::2]) == sorted(WIRING_IDS.values()) and servos.rx == b""


def test_servo_status_error_faults_then_clears() -> None:
    robot, servos, pico, _ = _rig()
    sid = WIRING_IDS["left_ankle"]
    servos.errors = {sid: 0x01}  # nonzero STS status byte (input-voltage bit)
    _imu(pico)
    robot.read()
    assert robot.last_servo_errors[sid] == 0x01 and robot.fault() == "servo"
    servos.errors[sid] = 0
    robot.read()
    assert robot.fault() is None and not any(robot.last_servo_errors.values())


def _frames(servos: FakeServos) -> list[tuple[int, int, bytes]]:
    return [decode_packet(f) for f in servos.written]


def test_torque_on_preloads_present_positions_as_goals() -> None:
    robot, servos, _, _ = _rig()
    sids = list(robot._sts_sids)
    for i, sid in enumerate(sids):
        _telem(servos, sid, pos=1000 + 37 * i)
    robot.torque(True)

    read, goal, enable = _frames(servos)
    assert read == (BROADCAST_ID, INSTR_SYNC_READ, bytes((REG_POS, 2, *sids)))
    want = b"".join(bytes((sid,)) + servos.regs[sid][REG_POS : REG_POS + 2] for sid in sids)
    assert goal == (BROADCAST_ID, INSTR_SYNC_WRITE, bytes((REG_GOAL_POS, 2)) + want)
    assert enable[:2] == (BROADCAST_ID, INSTR_SYNC_WRITE)
    assert enable[2] == bytes((REG_TORQUE_ENABLE, 1)) + b"".join(bytes((s, 1)) for s in sids)
    for i, sid in enumerate(sids):
        goal_tick = int.from_bytes(servos.regs[sid][REG_GOAL_POS : REG_GOAL_POS + 2], "little")
        assert goal_tick == 1000 + 37 * i and servos.regs[sid][REG_TORQUE_ENABLE] == 1


@pytest.mark.parametrize("fault", ["dead", "corrupt", "tick_4096"])
def test_torque_on_refuses_without_valid_present_positions(fault: str) -> None:
    robot, servos, _, _ = _rig()
    if fault == "tick_4096":
        _telem(servos, _KNEE_ID, pos=4096)
    else:
        getattr(servos, fault).add(_KNEE_ID)
    with pytest.raises(RuntimeError, match="cannot enable torque"):
        robot.torque(True)
    assert [instr for _, instr, _ in _frames(servos)] == [INSTR_SYNC_READ]  # no goal/enable write
    assert {bytes(r[REG_GOAL_POS : REG_GOAL_POS + 2]) for r in servos.regs.values()} == {b"\0\0"}
    assert {r[REG_TORQUE_ENABLE] for r in servos.regs.values()} == {0}


def test_tick_sends_no_goals_or_antenna_pulses_while_estop_asserted() -> None:
    robot, servos, pico, _ = _rig()
    targets = {**dict.fromkeys(JOINTS, 0.3), "left_antenna": 1.0, "right_antenna": 1.0}
    pico.incoming.append(protocol.encode("FOOT", 0, 0, 1))
    obs = robot.tick(targets)
    assert robot.fault() == "estop"
    assert INSTR_SYNC_WRITE not in [instr for _, instr, _ in _frames(servos)]
    assert [protocol.decode(f)[0] for f in pico.written] == ["HB"]
    assert obs.qpos[IDX["left_antenna"]] == obs.qpos[IDX["right_antenna"]] == 0.0

    pico.incoming.append(protocol.encode("FOOT", 0, 0, 0))  # E-stop released: commands resume
    obs = robot.tick(targets)
    assert INSTR_SYNC_WRITE in [instr for _, instr, _ in _frames(servos)]
    assert [protocol.decode(f)[0] for f in pico.written] == ["HB", "ANT", "HB"]
    assert obs.qpos[IDX["left_antenna"]] == 1.0


@pytest.mark.parametrize("dead", ["all", "one"])
def test_bus_trips_on_first_read_without_any_valid_read(dead: str) -> None:
    robot, servos, pico, _ = _rig()  # max_missed_reads=3 grace applies only after a good read
    servos.dead = set(servos.regs) if dead == "all" else {_KNEE_ID}
    _imu(pico)
    robot.read()
    assert robot.missed_reads == 1 and robot._has_valid_read is False
    assert robot.fault() == "bus"
    servos.dead.clear()
    robot.read()
    assert robot._has_valid_read is True and robot.fault() is None


@pytest.mark.parametrize("bad_tick", [4096, 0x7FFF, 0xFFFF])
def test_read_rejects_out_of_range_position_ticks(bad_tick: int) -> None:
    robot, servos, pico, _ = _rig()
    _telem(servos, _KNEE_ID, pos=2048 + 512)
    _imu(pico)
    robot.read()
    assert robot.bus.bad_packets == 0

    _telem(servos, _KNEE_ID, pos=bad_tick, volt=10, temp=99)  # garbage block, not used
    obs = robot.read()
    assert robot.bus.bad_packets == 1 and robot.missed_reads == 1
    assert obs.qpos[IDX["left_knee"]] == pytest.approx(math.pi / 4)  # not ~47 rad
    assert robot.last_min_volts == pytest.approx(7.4) and robot.last_max_temp_c == 30.0
    assert robot.fault() is None  # one miss is within max_missed_reads after a valid read


_MUJOCO_FREE = """
import sys, tempfile
sys.modules["mujoco"] = None  # any `import mujoco` now raises ImportError
from firmware.pico2 import protocol
from firmware.pico2.host_bridge import PicoHostBridge
from runtime.config import RobotConfig
from runtime.sts import StsBus, StsRobot, decode_packet, encode_packet

class Lines:
    def __init__(self, lines):
        self.lines = list(lines)
    def write(self, data):
        pass
    def readline(self):
        return self.lines.pop(0) if self.lines else b""

class Silent:
    def write(self, data):
        pass
    def read(self, n):
        return b""

cfg = RobotConfig.default("edge")
with tempfile.TemporaryDirectory() as d:
    cfg.save(d + "/robot.json")
    assert RobotConfig.load(d + "/robot.json") == cfg
assert decode_packet(encode_packet(1, 1)) == (1, 1, b"")
pico = Lines([protocol.encode("IMU", 0, 0, 0, 1, 0.1, 0, 0, 0)])
robot = StsRobot(StsBus(Silent()), PicoHostBridge(pico), cfg, clock=lambda: 0.0)
obs = robot.read()
assert obs.root_z is None and obs.gravity.tolist() == [0.0, 0.0, -1.0]
assert obs.gyro.tolist() == [0.1, 0.0, 0.0]
assert robot.missed_reads == 1 and robot.bus.bad_packets == 1
assert robot.fault() == "bus"  # dead from the first read: no grace period
assert sys.modules["mujoco"] is None and "sim.duck" not in sys.modules
print("MUJOCO_FREE_OK")
"""


def test_runtime_imports_and_runs_without_mujoco() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _MUJOCO_FREE],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "MUJOCO_FREE_OK", proc.stdout + proc.stderr
