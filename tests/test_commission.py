"""runtime.commission (IMU axes, zero capture, wiggle, replay, CLI) and runtime.log bridges."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

import runtime.commission
from electronics.spec import SYSID_CSV_COLUMNS
from electronics.sysid_fit import fit
from rl.spec import COMMANDS
from runtime.commission import capture_zero, imu_axes, main, replay_log, wiggle_joint
from runtime.config import DEFAULT_SERVO_IDS, STS_JOINTS, RobotConfig
from runtime.log import TickLog, load_log, to_sysid_csv
from runtime.loop import HeadWave, HoldPose, run
from runtime.sim_robot import SimRobot
from runtime.sts import REG_GOAL_POS, REG_POS, REG_TORQUE_ENABLE, TICKS_PER_RAD, encode_goal_ticks
from sim.duck import build_model
from sim.hal import JOINTS, Obs
from sim.lqr import settle

TICK_RAD = 1.0 / TICKS_PER_RAD
G = 9.81

# --- imu_axes --------------------------------------------------------------------------------


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0.0 else -q


def _poses(
    rot: np.ndarray,
    *,
    g: float = G,
    beak_deg: float = 40.0,
    left_deg: float = 40.0,
    skew_deg: float = 0.0,
    side: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IMU-frame gravity for upright, beak-down (+X down) and left-side (+Y down) robot poses.

    `rot` maps IMU to robot frame; `skew_deg` rotates the side tilt toward -X (orthogonality
    error) and `side=-1` lies the robot on its right side instead.
    """
    a, b, s = (math.radians(v) for v in (beak_deg, left_deg, skew_deg))
    still = np.array([0.0, 0.0, -g])
    beak = g * np.array([math.sin(a), 0.0, -math.cos(a)])
    left = g * np.array([-math.sin(s) * math.sin(b), side * math.cos(s) * math.sin(b),
                         -math.cos(b)])
    return rot.T @ still, rot.T @ beak, rot.T @ left


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(("g", "tilt"), [(G, 40.0), (1.0, 90.0), (G, 16.0)])
def test_imu_axes_recovers_random_rotations(seed: int, g: float, tilt: float) -> None:
    rot = _rotation(seed)
    still, beak, left = _poses(rot, g=g, beak_deg=tilt, left_deg=tilt)
    got = imu_axes(still, beak, left)
    np.testing.assert_allclose(got, rot, atol=1e-9)
    np.testing.assert_allclose(got @ still, [0.0, 0.0, -np.linalg.norm(still)], atol=1e-6)
    assert np.abs(got.T @ got - np.eye(3)).max() < 1e-12
    assert np.linalg.det(got) == pytest.approx(1.0, abs=1e-12)


def test_imu_axes_projects_a_tolerated_orthogonality_error_onto_so3() -> None:
    rot = _rotation(11)
    still, beak, left = _poses(rot, skew_deg=20.0)
    got = imu_axes(still, beak, left)
    assert np.abs(got.T @ got - np.eye(3)).max() < 1e-12
    assert np.linalg.det(got) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(got @ still, [0.0, 0.0, -G], atol=1e-6)
    assert imu_axes(*_poses(rot, skew_deg=35.0), max_ortho_err_deg=40.0).shape == (3, 3)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"beak_deg": 10.0}, "beak_down_g must be tilted"),
        ({"left_deg": 14.0}, "left_side_g must be tilted"),
        ({"skew_deg": 35.0}, "orthogonality error"),
        ({"side": -1.0}, "chirality"),
    ],
)
def test_imu_axes_rejects_bad_poses(kw: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        imu_axes(*_poses(_rotation(2), **kw))


@pytest.mark.parametrize(
    ("idx", "bad", "match"),
    [
        (0, [0.0, 0.0, 0.0], "still_g norm"),
        (1, [0.0, 1e-4, 0.0], "beak_down_g norm"),
        (2, [math.nan, 0.0, -G], "left_side_g"),
        (0, [0.0, 0.0, math.inf], "still_g"),
        (1, [1.0, 2.0], "beak_down_g"),
        (2, [[0.0, 0.0, -G]], "left_side_g"),
        (0, [True, False, True], "still_g"),
    ],
)
def test_imu_axes_rejects_degenerate_inputs(idx: int, bad, match: str) -> None:
    vecs = list(_poses(np.eye(3)))
    vecs[idx] = bad
    with pytest.raises(ValueError, match=match):
        imu_axes(*vecs)


@pytest.mark.parametrize("limit", [0.0, 90.0, math.nan])
def test_imu_axes_rejects_bad_tolerance(limit: float) -> None:
    with pytest.raises(ValueError, match="max_ortho_err_deg"):
        imu_axes(*_poses(np.eye(3)), max_ortho_err_deg=limit)


# --- duck-typed StsBus double -----------------------------------------------------------------


class FakeBus:
    """`StsBus` double: ideal servos adopt each goal write; `bad_reads[i]` spoils read i.

    A `bad_reads` value is an exception to raise or a raw tick to return; `replies` overrides
    what `sync_read` answers. `bad_writes[(addr, data)]` is raised after that write lands (a lost
    ACK). Writes sent with `ack=False` are recorded with a trailing "no-ack".
    """

    def __init__(self, ticks: dict[int, int], bad_reads=None, replies=None, bad_writes=None):
        self.pos = dict(ticks)
        self.bad_reads = bad_reads or {}
        self.bad_writes = bad_writes or {}
        self.replies = replies
        self.torque: dict[int, int] = {}
        self.calls: list[tuple] = []

    def read(self, sid: int, addr: int, length: int) -> bytes:
        self.calls.append(("read", sid, addr, length))
        bad = self.bad_reads.get(sum(c[0] == "read" for c in self.calls))
        if isinstance(bad, Exception):
            raise bad
        return (self.pos[sid] if bad is None else bad).to_bytes(2, "little")

    def write(self, sid: int, addr: int, data: bytes, *, ack: bool = True) -> None:
        self.calls.append(("write", sid, addr, bytes(data), *(() if ack else ("no-ack",))))
        if addr == REG_GOAL_POS:
            self.pos[sid] = int.from_bytes(data, "little")
        elif addr == REG_TORQUE_ENABLE:
            self.torque[sid] = data[0]
        if (exc := self.bad_writes.get((addr, bytes(data)))) is not None:
            raise exc

    def sync_write(self, addr: int, items) -> None:
        self.calls.append(("sync_write", addr, [(s, bytes(d)) for s, d in items]))

    def sync_read(self, sids, addr: int, length: int) -> dict[int, bytes]:
        self.calls.append(("sync_read", list(sids), addr, length))
        if self.replies is not None:
            return self.replies
        return {s: self.pos[s].to_bytes(2, "little") for s in sids}


CFG = RobotConfig.default()
SIDS = [CFG.servos[j][0] for j in STS_JOINTS]


def _ticks(seed: int = 0, spread: int = 200) -> dict[int, int]:
    rng = np.random.default_rng(seed)
    return {sid: 2048 + int(rng.integers(-spread, spread + 1)) for sid in SIDS}


# --- capture_zero ----------------------------------------------------------------------------


def test_capture_zero_disables_torque_then_reads_all_14_centres() -> None:
    ticks = _ticks()
    bus = FakeBus(ticks)
    new = capture_zero(bus, CFG)
    assert bus.calls == [
        ("sync_write", REG_TORQUE_ENABLE, [(sid, b"\x00") for sid in SIDS]),
        ("sync_read", SIDS, REG_POS, 2),
    ]
    assert new.servos == {j: (sid, ticks[sid]) for j, (sid, _) in CFG.servos.items()}
    assert (new.sku, new.signs, new.limits) == (CFG.sku, CFG.signs, CFG.limits)
    np.testing.assert_array_equal(new.imu_to_robot, CFG.imu_to_robot)


def test_capture_zero_guards_large_jumps_unless_forced() -> None:
    ticks = {sid: 2048 for sid in SIDS}
    ticks[DEFAULT_SERVO_IDS["left_knee"]] = 2048 + 300  # 0.46 rad > 0.35 rad default
    with pytest.raises(ValueError, match="left_knee exceeds max_jump_rad"):
        capture_zero(FakeBus(ticks), CFG)
    knee = DEFAULT_SERVO_IDS["left_knee"]
    assert capture_zero(FakeBus(ticks), CFG, force=True).servos["left_knee"] == (knee, 2348)
    assert capture_zero(FakeBus(ticks), CFG, max_jump_rad=0.5).servos["left_knee"][1] == 2348


@pytest.mark.parametrize(
    ("raw", "exc", "match"),
    [
        (None, RuntimeError, "failed to answer"),
        (b"\x00", RuntimeError, "failed to answer"),
        ((4096).to_bytes(2, "little"), RuntimeError, "out-of-range tick 4096"),
    ],
)
def test_capture_zero_fails_loudly_on_bad_replies(raw, exc: type, match: str) -> None:
    replies = {sid: (2048).to_bytes(2, "little") for sid in SIDS}
    knee = DEFAULT_SERVO_IDS["right_knee"]
    if raw is None:
        del replies[knee]
    else:
        replies[knee] = raw
    with pytest.raises(exc, match=match):
        capture_zero(FakeBus({}, replies=replies), CFG)


@pytest.mark.parametrize("limit", [0.0, -1.0, math.nan])
def test_capture_zero_rejects_bad_jump_limit_before_bus_io(limit: float) -> None:
    bus = FakeBus(_ticks())
    with pytest.raises(ValueError, match="max_jump_rad"):
        capture_zero(bus, CFG, max_jump_rad=limit)
    assert bus.calls == []


# --- wiggle_joint ----------------------------------------------------------------------------


@pytest.mark.parametrize("joint", ["left_knee", "right_hip_pitch"])  # sign +1 and sign -1
def test_wiggle_preloads_goal_before_torque_and_restores_pose(joint: str) -> None:
    sid = CFG.servos[joint][0]
    init = 2048 + 100
    bus = FakeBus({sid: init})
    lo, hi = wiggle_joint(bus, CFG, joint, amp_rad=0.1, steps=10, sleep_s=0.0)
    assert lo == pytest.approx(-0.1, abs=TICK_RAD) and hi == pytest.approx(0.1, abs=TICK_RAD)
    init_raw = init.to_bytes(2, "little")
    assert bus.calls[:3] == [
        ("read", sid, REG_POS, 2),
        ("write", sid, REG_GOAL_POS, init_raw),
        ("write", sid, REG_TORQUE_ENABLE, b"\x01"),
    ]
    first_goal = int.from_bytes(bus.calls[3][3], "little")
    assert 0 < abs(first_goal - init) < abs(0.1 * TICKS_PER_RAD)  # raised-cosine, not a +amp jump
    assert bus.calls[-2:] == [
        ("write", sid, REG_GOAL_POS, init_raw),
        ("write", sid, REG_TORQUE_ENABLE, b"\x00"),
    ]
    assert bus.pos[sid] == init and bus.torque[sid] == 0
    assert {c[1] for c in bus.calls} == {sid}  # single servo only
    assert sum(c[0] == "read" for c in bus.calls) == 1 + 10


@pytest.mark.parametrize(
    ("bad", "exc", "match"),
    [(TimeoutError("STS bus read timeout"), TimeoutError, "timeout"),
     (4096, RuntimeError, "out-of-range tick 4096")],
)
def test_wiggle_always_disables_torque_when_a_mid_wiggle_read_fails(bad, exc, match) -> None:
    sid = CFG.servos["left_ankle"][0]
    bus = FakeBus({sid: 2048}, bad_reads={4: bad})
    with pytest.raises(exc, match=match):
        wiggle_joint(bus, CFG, "left_ankle", sleep_s=0.0)
    assert bus.calls[-1] == ("write", sid, REG_TORQUE_ENABLE, b"\x00", "no-ack")
    assert bus.torque[sid] == 0


def test_wiggle_disables_torque_without_ack_when_the_torque_on_ack_is_lost() -> None:
    sid = CFG.servos["left_ankle"][0]
    raw = (2048).to_bytes(2, "little")
    bus = FakeBus({sid: 2048}, bad_writes={(REG_TORQUE_ENABLE, b"\x01"): TimeoutError("no ACK")})
    with pytest.raises(TimeoutError, match="no ACK"):
        wiggle_joint(bus, CFG, "left_ankle", sleep_s=0.0)
    assert bus.calls == [
        ("read", sid, REG_POS, 2),
        ("write", sid, REG_GOAL_POS, raw),
        ("write", sid, REG_TORQUE_ENABLE, b"\x01"),
        ("write", sid, REG_TORQUE_ENABLE, b"\x00", "no-ack"),
    ]
    assert bus.torque[sid] == 0


@pytest.mark.parametrize("cleanup", [OSError("port closed"), TimeoutError("cleanup timeout")])
def test_wiggle_cleanup_failure_never_masks_the_mid_wiggle_error(cleanup: Exception) -> None:
    sid = CFG.servos["left_ankle"][0]
    bus = FakeBus({sid: 2048}, bad_reads={4: 4096},
                  bad_writes={(REG_TORQUE_ENABLE, b"\x00"): cleanup})
    with pytest.raises(RuntimeError, match="out-of-range tick 4096"):
        wiggle_joint(bus, CFG, "left_ankle", sleep_s=0.0)
    assert bus.calls[-1] == ("write", sid, REG_TORQUE_ENABLE, b"\x00", "no-ack")


@pytest.mark.parametrize("side", [0, 1])
def test_wiggle_refuses_torque_when_initial_pose_is_outside_limits(side: int) -> None:
    joint = "right_hip_pitch"  # sign -1, asymmetric limits
    sid, centre = CFG.servos[joint]
    rad = CFG.limits[joint][side] + (0.05 if side else -0.05)
    bus = FakeBus({sid: encode_goal_ticks(rad, centre, CFG.signs[joint])})
    with pytest.raises(ValueError, match="outside limits"):
        wiggle_joint(bus, CFG, joint, sleep_s=0.0)
    assert bus.calls == [("read", sid, REG_POS, 2)]


def test_wiggle_refuses_torque_on_out_of_range_initial_tick() -> None:
    sid = CFG.servos["left_ankle"][0]
    bus = FakeBus({sid: 2048}, bad_reads={1: 4096})
    with pytest.raises(RuntimeError, match="out-of-range"):
        wiggle_joint(bus, CFG, "left_ankle", sleep_s=0.0)
    assert bus.calls == [("read", sid, REG_POS, 2)]


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"joint": "left_antenna"}, "STS joint"),
        ({"joint": "tail"}, "STS joint"),
        ({"amp_rad": 0.26}, "amp_rad"),
        ({"amp_rad": 0.0}, "amp_rad"),
        ({"amp_rad": math.nan}, "amp_rad"),
        ({"steps": 1}, "steps"),
        ({"steps": 2}, "steps"),
        ({"steps": 3}, "steps"),
        ({"steps": True}, "steps"),
        ({"steps": 2.5}, "steps"),
        ({"sleep_s": -0.1}, "sleep_s"),
    ],
)
def test_wiggle_rejects_bad_arguments_before_bus_io(kw: dict, match: str) -> None:
    bus = FakeBus(_ticks())
    with pytest.raises(ValueError, match=match):
        wiggle_joint(bus, CFG, **{"joint": "left_knee", "sleep_s": 0.0, **kw})
    assert bus.calls == []


# --- TickLog / load_log / to_sysid_csv -------------------------------------------------------


def _obs(**over) -> Obs:
    z = np.zeros(len(JOINTS))
    base = dict(t=0.0, qpos=z, qvel=z, torque=z, root_z=None, trunk_up_z=1.0,
                gravity=np.array([0.0, 0.0, -1.0]), gyro=np.zeros(3))
    return Obs(**{**base, **over})


def test_tick_log_round_trips_and_packs_targets_in_joint_order(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    targets = {j: 0.01 * i for i, j in reversed(list(enumerate(JOINTS)))}
    with TickLog(path) as log:
        log.record(_obs(t=0.5), action=[0.1] * 10, targets=targets, volts=7.2, temp_c=41.0,
                   tx_t=0.501, rx_t=0.5042, current_a=0.42)
        log.record(_obs(t=0.52, gravity=None, gyro=None), why="imu_stale")
    rows = load_log(path)
    assert rows[0]["targets"] == [0.01 * i for i in range(len(JOINTS))]
    keys = ("t", "volts", "temp", "tx_t", "rx_t", "current_a", "why")
    assert [rows[0][k] for k in keys] == [0.5, 7.2, 41.0, 0.501, 0.5042, 0.42, None]
    keys = ("gravity", "targets", "tx_t", "rx_t", "current_a", "why")
    assert [rows[1][k] for k in keys] == [None, None, None, None, None, "imu_stale"]
    assert " " not in path.read_text(encoding="utf-8")  # compact separators


def test_tick_log_rejects_writes_after_close(tmp_path: Path) -> None:
    log = TickLog(tmp_path / "log.jsonl")
    log.close()
    log.close()  # idempotent
    with pytest.raises(ValueError, match="closed"):
        log.record(_obs())
    with pytest.raises(ValueError, match="closed"), log:
        pass


@pytest.mark.parametrize(
    ("obs_kw", "rec_kw", "match"),
    [
        ({"qpos": np.full(len(JOINTS), math.nan)}, {}, "obs.qpos"),
        ({"t": math.inf}, {}, "obs.t"),
        ({"gravity": np.zeros(2)}, {}, "obs.gravity"),
        ({}, {"volts": math.nan}, "volts"),
        ({}, {"temp_c": math.inf}, "temp_c"),
        ({}, {"tx_t": math.nan}, "tx_t"),
        ({}, {"rx_t": math.inf}, "rx_t"),
        ({}, {"current_a": math.nan}, "current_a"),
        ({}, {"tx_t": 1.0, "rx_t": 0.999}, "rx_t must be >= tx_t"),
        ({}, {"why": 3}, "why"),
        ({}, {"action": [[0.0]]}, "action"),
        ({}, {"action": [math.nan]}, "action"),
        ({}, {"targets": {"left_knee": 0.1}}, "targets"),
        ({}, {"targets": dict.fromkeys(JOINTS, True)}, "bool"),
        ({}, {"targets": [0.0] * 15}, "targets"),
    ],
)
def test_tick_log_rejects_invalid_ticks_without_writing(obs_kw, rec_kw, match, tmp_path) -> None:
    path = tmp_path / "log.jsonl"
    with TickLog(path) as log:
        with pytest.raises(ValueError, match=match):
            log.record(_obs(**obs_kw), **rec_kw)
    assert path.read_text(encoding="utf-8") == ""


_ROW = {"t": 0.0, "q": [0.0] * 16, "qd": [0.0] * 16, "load": [0.0] * 16, "targets": [0.0] * 16}


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "empty"),
        (json.dumps(_ROW) + "\n\n" + json.dumps(_ROW), "Blank line 2"),
        ("{not json", "Invalid JSON at line 1"),
        ("[1, 2]", "must be a dict"),
        (json.dumps({k: v for k, v in _ROW.items() if k != "load"}), "must be a dict"),
        (json.dumps({**_ROW, "q": [0.0] * 15}), "line 1 q"),
        (json.dumps({**_ROW, "targets": [0.0] * 15}), "line 1 targets"),
        (json.dumps({**_ROW, "gyro": [0.0, 0.0]}), "line 1 gyro"),
        (json.dumps({**_ROW, "t": "now"}), "line 1 t"),
        (json.dumps({**_ROW, "volts": "x"}), "line 1 volts"),
        (json.dumps({**_ROW, "tx_t": math.nan}), "line 1 tx_t"),
        (json.dumps({**_ROW, "current_a": math.inf}), "line 1 current_a"),
        (json.dumps({**_ROW, "tx_t": 1.0, "rx_t": 0.5}), "line 1 rx_t must be >= tx_t"),
        ('{"t": NaN, "q": [], "qd": [], "load": []}', "line 1 t"),
    ],
)
def test_load_log_rejects_malformed_logs(text: str, match: str, tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_log(path)


@pytest.fixture(scope="module")
def sim_logs(tmp_path_factory) -> dict[str, Path]:
    """3 s Mode B logs: HoldPose, HeadWave, and HeadWave seen through 3 ticks of sensing delay."""
    model = build_model("position")
    out = tmp_path_factory.mktemp("logs")
    logs: dict[str, Path] = {}
    for name, policy, delay in (("hold", HoldPose(), 0), ("wave", HeadWave(), 0),
                                ("wave_delayed", HeadWave(), 3)):
        head_fn = getattr(policy, "head_targets", None)
        with TickLog(out / f"{name}.jsonl") as log:
            robot = SimRobot(settle(model, "position"), delay_ticks=delay)
            assert run(robot, policy, COMMANDS["stand"], seconds=3.0, log=log,
                       head_fn=head_fn)[0] == "ok"
        logs[name] = out / f"{name}.jsonl"
    return logs


def test_to_sysid_csv_feeds_sysid_fit(sim_logs, tmp_path: Path) -> None:
    csv = to_sysid_csv(sim_logs["wave"], "head_yaw", tmp_path / "head_yaw.csv",
                       allow_estimated=True)
    lines = csv.read_text(encoding="utf-8").splitlines()
    assert tuple(lines[0].split(",")) == SYSID_CSV_COLUMNS and len(lines) == 1 + 150
    table = np.loadtxt(lines[1:], delimiter=",")
    col = {c: table[:, i] for i, c in enumerate(SYSID_CSV_COLUMNS)}
    rows = load_log(sim_logs["wave"])
    yaw = JOINTS.index("head_yaw")
    assert set(col["servo_id"]) == {DEFAULT_SERVO_IDS["head_yaw"]} and set(col["bus_v"]) == {7.4}
    np.testing.assert_allclose(col["cmd_pos_rad"], [r["targets"][yaw] for r in rows], atol=1e-6)
    np.testing.assert_allclose(col["pos_rad"], [r["q"][yaw] for r in rows], atol=1e-6)
    assert np.abs(col["load_raw"]).max() <= 1000.0
    res = fit(csv)
    assert res["n_samples"] == 150
    assert all(math.isfinite(res[k]) for k in ("tau_stall_nm", "no_load_rad_s", "latency_ms"))


def test_to_sysid_csv_servo_id_and_bus_voltage_options(sim_logs, tmp_path: Path) -> None:
    out = to_sysid_csv(sim_logs["hold"], "left_antenna", tmp_path / "a.csv", default_bus_v=8.0,
                       allow_estimated=True)
    first = out.read_text(encoding="utf-8").splitlines()[1].split(",")
    assert (first[1], first[7]) == ("0", "8.0000")  # MG90S antennas have no bus ID
    out = to_sysid_csv(sim_logs["hold"], "left_knee", tmp_path / "k.csv", servo_id=7,
                       allow_estimated=True)
    assert out.read_text(encoding="utf-8").splitlines()[1].split(",")[1] == "7"


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"joint": "tail"}, "Unknown joint"),
        ({"servo_id": True}, "servo_id"),
        ({"servo_id": 254}, "servo_id"),
        ({"servo_id": 1.0}, "servo_id"),
        ({"default_bus_v": 0.0}, "default_bus_v"),
    ],
)
def test_to_sysid_csv_rejects_bad_arguments(sim_logs, kw, match, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=match):
        to_sysid_csv(sim_logs["hold"], **{"joint": "left_knee", "out_csv": tmp_path / "x",
                                          "allow_estimated": True, **kw})
    assert not (tmp_path / "x").exists()


def test_to_sysid_csv_refuses_estimated_fields_by_default(sim_logs, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"tick 0 is missing measured field\(s\) volts, "
                                         r"current_a, tx_t, rx_t; pass allow_estimated=True"):
        to_sysid_csv(sim_logs["hold"], "left_knee", tmp_path / "x.csv")
    assert not (tmp_path / "x.csv").exists()


def test_to_sysid_csv_preserves_measured_bench_telemetry(tmp_path: Path) -> None:
    log, knee = tmp_path / "bench.jsonl", JOINTS.index("left_knee")
    with TickLog(log) as tl:
        for k in range(4):
            t = 0.02 * k
            tl.record(_obs(t=t), targets=[0.01 * k] * len(JOINTS), volts=7.35 - 0.05 * k,
                      current_a=0.125 * (k + 1), tx_t=t + 0.001, rx_t=t + 0.001 + 0.0005 * (k + 1))
    out = to_sysid_csv(log, "left_knee", tmp_path / "k.csv")
    table = np.loadtxt(out.read_text(encoding="utf-8").splitlines()[1:], delimiter=",")
    col = {c: table[:, i] for i, c in enumerate(SYSID_CSV_COLUMNS)}
    np.testing.assert_allclose(col["rx_t_s"] - col["tx_t_s"], 0.0005 * np.arange(1, 5), atol=1e-9)
    np.testing.assert_allclose(col["tx_t_s"], 0.02 * np.arange(4) + 0.001, atol=1e-9)
    np.testing.assert_allclose(col["current_a"], 0.125 * np.arange(1, 5), atol=1e-9)
    np.testing.assert_allclose(col["bus_v"], 7.35 - 0.05 * np.arange(4), atol=1e-9)
    np.testing.assert_allclose(col["cmd_pos_rad"], [r["targets"][knee] for r in load_log(log)])
    late = {**json.loads(log.read_text(encoding="utf-8").splitlines()[0]), "rx_t": 0.0}
    log.write_text(json.dumps(late) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rx_t must be >= tx_t"):
        to_sysid_csv(log, "left_knee", tmp_path / "late.csv")


@pytest.mark.parametrize(
    ("row", "match"),
    [
        ({"targets": None}, "missing targets"),
        ({"volts": 0.0}, "volts"),
        ({"tx_t": 0.5, "rx_t": 0.4}, "rx_t must be >= tx_t"),
    ],
)
def test_to_sysid_csv_rejects_unusable_ticks(row: dict, match: str, tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({**_ROW, **row}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        to_sysid_csv(log, "left_knee", tmp_path / "x.csv", allow_estimated=True)


# --- replay_log + CLI ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["hold", "wave"])
def test_replay_of_a_sim_log_tracks_it_exactly(sim_logs, name: str) -> None:
    res = replay_log(sim_logs[name])
    assert res["ticks"] == 150 and set(res["per_joint"]) == set(JOINTS)
    assert res["max_q_rmse_rad"] < 1e-3 and res["max_load_rmse_nm"] < 1e-2


def test_replay_flags_a_log_with_sensing_delay(sim_logs) -> None:
    res = replay_log(sim_logs["wave_delayed"])
    assert res["per_joint"]["head_yaw"]["q_rmse_rad"] > 1e-2


def test_replay_rejects_logs_without_targets(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({**_ROW, "targets": None}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing targets at tick 0"):
        replay_log(log)


def _argv(flag: str, vec: np.ndarray) -> list[str]:
    return [flag, *(f"{v:.12f}" for v in vec)]  # fixed-point: argparse reads "-1e-05" as a flag


def test_cli_imu_prints_and_saves_rotation(tmp_path: Path, capsys) -> None:
    rot = _rotation(5)
    still, beak, left = _poses(rot)
    out = tmp_path / "robot.json"
    argv = ["imu", *_argv("--still", still), *_argv("--beak-down", beak),
            *_argv("--left-side", left), "--out", str(out), "--sku", "edge"]
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "imu_to_robot (det=1.000000):" in text and f"Saved IMU calibration to {out}" in text
    assert len([ln for ln in text.splitlines() if ln.startswith("  [")]) == 3
    saved = RobotConfig.load(out)
    np.testing.assert_allclose(saved.imu_to_robot, rot, atol=1e-9)
    assert saved.sku == "edge" and saved.servos == RobotConfig.default("edge").servos


def test_cli_imu_without_out_only_prints(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    argv = ["imu", *_argv("--still", np.array([0.0, 0.0, -G])),
            *_argv("--beak-down", np.array([G, 0.0, 0.0])),
            *_argv("--left-side", np.array([0.0, G, 0.0]))]
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "[+1.000000, +0.000000, +0.000000]" in text and "Saved" not in text
    assert list(tmp_path.iterdir()) == []


def test_cli_replay_prints_summary_and_per_joint_table(sim_logs, capsys) -> None:
    assert main(["replay", str(sim_logs["wave"])]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "replay ticks=150 max_q_rmse=0.0000 rad max_load_rmse=0.0000 Nm"
    assert lines[1].split() == ["joint", "q_rmse_rad", "load_rmse_nm"]
    assert [ln.split()[0] for ln in lines[2:]] == list(JOINTS)


@pytest.mark.parametrize("cmd", ["zero", "imu", "wiggle"])
def test_cli_explicit_missing_config_fails_before_any_bus_io(cmd, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runtime.commission, "_open_bus", lambda *a: pytest.fail("bus opened"))
    extra = {
        "zero": [],
        "imu": [*_argv("--still", np.array([0.0, 0.0, -G])),
                *_argv("--beak-down", np.array([G, 0.0, 0.0])),
                *_argv("--left-side", np.array([0.0, G, 0.0]))],
        "wiggle": ["--joint", "left_knee"],
    }[cmd]
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        main([cmd, *extra, "--config", str(tmp_path / "missing.json")])
    assert list(tmp_path.iterdir()) == []
