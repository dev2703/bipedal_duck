"""runtime.loop, sim_robot and log: sim parity, delays, safety paths and the hardware path."""

import io
import json
import math
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import mujoco
import numpy as np
import pytest

import rl.eval_sim2sim
from firmware.pico2 import protocol
from firmware.pico2.host_bridge import PicoHostBridge
from rl.eval_sim2sim import eval_scenario
from rl.policy import NumpyPolicy
from rl.spec import (
    ACTION_DIM,
    COMMANDS,
    OBS_DIM,
    SUBSTEPS,
    GaitTable,
    ObsNoise,
    apply_residual,
    base_targets,
    build_obs,
    make_reference_gaits,
)
from runtime.config import STS_JOINTS, RobotConfig
from runtime.log import TickLog, load_log
from runtime.loop import (
    CROUCH_HOME,
    FATAL_FAULTS,
    SOFT_FAULTS,
    HeadWave,
    HoldPose,
    RampAbort,
    Stats,
    gaits_from_manifest,
    ramp_to,
    run,
)
from runtime.sim_robot import SimRobot
from runtime.sts import (
    INSTR_SYNC_READ,
    INSTR_SYNC_WRITE,
    REG_GOAL_POS,
    REG_POS,
    REG_TORQUE_ENABLE,
    TICKS_PER_RAD,
    StsBus,
    StsRobot,
    decode_packet,
    decode_pos_ticks,
    encode_packet,
)
from sim.duck import build_model
from sim.hal import JOINTS, MIN_UP_Z, RAMP_S, Obs, pack_joints
from sim.lqr import settle
from sim.rollout import DEFAULT_PUSHES, Push, StallMeter, has_fallen, push_at

REPO_ROOT = Path(__file__).resolve().parents[1]
STAND, WALK = COMMANDS["stand"], COMMANDS["walk"]
UP = np.array([0.0, 0.0, -1.0])
TILTED = np.array([0.8, 0.0, -0.6])  # -g_z = 0.6 < MIN_UP_Z (0.7): ~53 deg of trunk tilt
HOME = pack_joints(CROUCH_HOME)
EASE_TICKS = 75  # ease_down default 1.5 s at 50 Hz


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_model("position")


@pytest.fixture(scope="module")
def gaits(model: mujoco.MjModel) -> dict:
    return make_reference_gaits(model)


def _random_policy(seed: int) -> NumpyPolicy:
    """Seeded 41->64->10 MLP: wide enough residuals to topple the duck within ~1.5 s."""
    rng = np.random.default_rng(seed)
    hidden = (rng.normal(0.0, OBS_DIM**-0.5, (64, OBS_DIM)), rng.normal(0.0, 0.1, 64), "tanh")
    head = (rng.normal(0.0, 0.25, (ACTION_DIM, 64)), rng.normal(0.0, 0.1, ACTION_DIM), "linear")
    return NumpyPolicy.from_arrays([hidden, head], np.zeros(OBS_DIM), np.ones(OBS_DIM), 10.0)


class Rows:
    """In-memory `TickSink`."""

    def __init__(self) -> None:
        self.rows: list[tuple[Obs, dict]] = []

    def record(self, obs: Obs, **kw) -> None:
        self.rows.append((obs, kw))


# --- SimRobot + run parity with the pre-Slice-5 eval_sim2sim loop ---------------------------


def _legacy_eval(policy, cmd, pushes, duration_s: float) -> dict:
    """Independent oracle: the inline substep loop `rl/eval_sim2sim.py` used before Slice 5."""
    model = build_model("position")
    hal = settle(model, "position")
    gaits = make_reference_gaits(model)
    obs = hal.read_obs()
    t0 = obs.t
    base_adr = int(model.jnt_qposadr[model.body_jntadr[hal.base_id]])
    start_x = float(hal.data.qpos[base_adr])
    measure_start = int(RAMP_S / hal.dt)
    meter = StallMeter()
    prev_a = np.zeros(ACTION_DIM, dtype=np.float32)
    fell = self_col = False
    upright_s = duration_s
    for k in range(int(duration_s / hal.dt)):
        t_rel = hal.data.time - t0
        if k % SUBSTEPS == 0:
            prev_a = policy.act(build_obs(obs, prev_a, t_rel, cmd))
            hal.apply_targets(apply_residual(base_targets(t_rel, cmd, gaits), prev_a))
        hal.data.xfrc_applied[hal.trunk_id, :2] = push_at(t_rel, pushes)
        mujoco.mj_step(model, hal.data)
        self_col = self_col or hal.has_self_collision()
        obs = hal.read_obs()
        if k >= measure_start:
            meter.add(obs.torque)
        if has_fallen(obs):
            fell, upright_s = True, hal.data.time - t0
            break
    return {
        "upright_s": upright_s,
        "dist_x_m": float(hal.data.qpos[base_adr]) - start_x,
        "peak_pct": meter.peak_pct()[0],
        "rms_pct": meter.rms_pct()[0],
        "fell": fell,
        "self_col": self_col,
        "warned": bool(hal.sim_warnings()),
    }


@pytest.mark.parametrize(
    ("policy", "cmd", "pushes", "duration_s", "falls"),
    [
        (HoldPose(), STAND, (), 3.0, False),
        (HoldPose(), WALK, DEFAULT_PUSHES, 4.0, False),  # X push at 3.0 s
        (_random_policy(0), WALK, (), 3.0, True),
        (_random_policy(1), WALK, (), 3.0, True),  # also self-collides before falling
    ],
    ids=["hold-stand", "hold-walk-push", "random0", "random1"],
)
def test_sim_robot_run_matches_legacy_eval_loop(policy, cmd, pushes, duration_s, falls) -> None:
    got = eval_scenario(policy, name="parity", cmd=cmd, pushes=pushes, duration_s=duration_s)
    want = _legacy_eval(policy, cmd, pushes, duration_s)
    for key, value in want.items():
        assert getattr(got, key) == pytest.approx(value, abs=1e-12), key
    assert got.fell is falls and (got.upright_s < duration_s) is falls


def test_dist_x_m_tracks_trunk_root_travel(model, gaits) -> None:
    hal = settle(model, "position")
    x0 = float(hal.data.qpos[0])  # freejoint x
    robot = SimRobot(hal)
    assert robot.dist_x_m() == 0.0
    assert run(robot, HoldPose(), WALK, seconds=2.0, gaits=gaits)[0] == "ok"
    assert robot.dist_x_m() == float(hal.data.qpos[0]) - x0
    assert abs(robot.dist_x_m()) > 1e-3


@pytest.mark.parametrize("measure_after_s", [0.0, RAMP_S, 0.31, 5.0])
def test_stall_meter_accumulates_only_after_measure_after_s(model, gaits, measure_after_s) -> None:
    meter = StallMeter()
    robot = SimRobot(settle(model, "position"), meter=meter, measure_after_s=measure_after_s)
    assert run(robot, HoldPose(), STAND, seconds=1.0, gaits=gaits)[0] == "ok"
    assert robot.substeps == 50 * SUBSTEPS
    assert meter.n_samples == max(0, robot.substeps - robot.measure_start)
    assert (meter.peak_pct()[0] > 0.0) is (meter.n_samples > 0)


def test_sim_fall_fault_stops_run_and_freezes_sim(model, gaits) -> None:
    shove = (Push(0.2, 0.3, (40.0, 0.0)),)
    robot = SimRobot(settle(model, "position"), pushes=shove)
    assert robot.fault() is None
    reason, stats = run(robot, HoldPose(), STAND, seconds=3.0, gaits=gaits, check_tilt=False)
    assert reason == "sim_fall" and robot.fault() == "sim_fall" and robot.sim_fell
    assert 0.2 < robot.upright_s < 1.0 and stats.ticks < 50
    frozen_t = robot.hal.data.time
    assert robot.tick(CROUCH_HOME) is robot.read() and robot.hal.data.time == frozen_t
    assert not robot.hal.data.xfrc_applied.any()  # push force cleared on exit


def test_without_sim_fall_check_the_loop_tilt_check_still_stops(model, gaits) -> None:
    shove = (Push(0.2, 0.3, (40.0, 0.0)),)
    robot = SimRobot(settle(model, "position"), pushes=shove, check_sim_fall=False)
    assert run(robot, HoldPose(), STAND, seconds=3.0, gaits=gaits)[0] == "fall"
    assert robot.fault() is None and not robot.sim_fell and robot.upright_s is None


def test_self_collision_is_metered_not_a_fault(model) -> None:
    robot = SimRobot(settle(model, "position"))
    crossed = {
        **CROUCH_HOME,
        "left_hip_roll": -0.43,
        "right_hip_roll": 0.43,
        "left_hip_yaw": 0.5,
        "right_hip_yaw": -0.5,
    }
    for _ in range(50):
        robot.tick(crossed)
    assert robot.self_collided and not robot.sim_fell and robot.fault() is None


# --- delayed observations --------------------------------------------------------------------


def _assert_obs_equal(a: Obs, b: Obs) -> None:
    assert a.t == b.t and a.root_z == b.root_z and a.trunk_up_z == b.trunk_up_z
    for field in ("qpos", "qvel", "torque", "gravity", "gyro"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)


def _open_loop_pose(i: int) -> dict[str, float]:
    return {**CROUCH_HOME, "head_yaw": 0.3 * math.sin(0.4 * i)}


@pytest.mark.parametrize("k", [0, 1, 3])
def test_delay_ticks_shift_observations_by_k_ticks(model, k: int) -> None:
    ref = SimRobot(settle(model, "position"))
    live = [ref.read()] + [ref.tick(_open_loop_pose(i)) for i in range(12)]
    robot = SimRobot(settle(model, "position"), delay_ticks=k)
    first = robot.read()
    _assert_obs_equal(first, live[0])
    for i in range(12):
        got = robot.tick(_open_loop_pose(i))
        if i < k:
            assert got is first  # cached initial Obs for the first k ticks
        _assert_obs_equal(got, live[max(0, i + 1 - k)])
        assert robot.read() is got


@pytest.mark.parametrize("bad", [-1, True, False, 1.0, "2"])
def test_delay_ticks_rejects_negative_bool_and_non_int(model, bad) -> None:
    with pytest.raises(ValueError, match="delay_ticks"):
        SimRobot(settle(model, "position"), delay_ticks=bad)


# --- sim-to-real knobs: IMU lag, actuator lag, sensor noise ----------------------------------

_SHOVE = (Push(0.2, 0.3, (40.0, 0.0)),)  # topples the duck well inside 50 ticks
_NOISE = ObsNoise(gravity=0.05, gyro=0.1, qpos=0.03, qvel=0.1)


def _live_trace(model, n: int = 12) -> list[Obs]:
    ref = SimRobot(settle(model, "position"))
    return [ref.read()] + [ref.tick(_open_loop_pose(i)) for i in range(n)]


def _assert_lagged(got: Obs, clock: Obs, imu: Obs) -> None:
    """`t`/joints/torque/height from `clock`; only `gravity`/`gyro` from `imu`."""
    assert (got.t, got.root_z, got.trunk_up_z) == (clock.t, clock.root_z, clock.trunk_up_z)
    for field in ("qpos", "qvel", "torque"):
        np.testing.assert_array_equal(getattr(got, field), getattr(clock, field), err_msg=field)
    np.testing.assert_array_equal(got.gravity, imu.gravity)
    np.testing.assert_array_equal(got.gyro, imu.gyro)


def test_imu_delay_ticks_lags_only_gravity_and_gyro(model) -> None:
    live = _live_trace(model)
    assert all(not np.array_equal(a.gyro, b.gyro) for a, b in pairwise(live))
    robot = SimRobot(settle(model, "position"), imu_delay_ticks=1)
    _assert_lagged(robot.read(), live[0], live[0])
    for i in range(12):
        got = robot.tick(_open_loop_pose(i))
        _assert_lagged(got, live[i + 1], live[i])
        assert robot.read() is got


@pytest.mark.parametrize(("d", "k"), [(1, 1), (2, 1), (1, 2)])
def test_delay_ticks_stacks_on_imu_delay_ticks(model, d: int, k: int) -> None:
    live = _live_trace(model)
    robot = SimRobot(settle(model, "position"), delay_ticks=d, imu_delay_ticks=k)
    for i in range(12):
        got = robot.tick(_open_loop_pose(i))
        _assert_lagged(got, live[max(0, i + 1 - d)], live[max(0, i + 1 - d - k)])


def test_action_delay_ticks_holds_settled_ctrl_then_lags_one_tick(model) -> None:
    pose = {**CROUCH_HOME, "head_yaw": 0.3}
    ref = SimRobot(settle(model, "position"))
    robot = SimRobot(settle(model, "position"), action_delay_ticks=1)
    settled = robot.hal.data.ctrl.copy()
    ref.tick(pose)
    ref_t0 = ref.hal.data.ctrl.copy()
    assert not np.array_equal(ref_t0, settled)  # the tick-0 command really moves ctrl
    robot.tick(pose)
    np.testing.assert_array_equal(robot.hal.data.ctrl, settled)  # zero jump on tick 0
    robot.tick(CROUCH_HOME)
    np.testing.assert_array_equal(robot.hal.data.ctrl, ref_t0)


def _noisy_run(model, seed: int, n: int = 50, **kw) -> tuple[SimRobot, list[Obs]]:
    robot = SimRobot(settle(model, "position"), pushes=_SHOVE, meter=StallMeter(), seed=seed, **kw)
    obs = [robot.read()]
    for i in range(n):
        obs.append(robot.tick(_open_loop_pose(i)))
        assert robot.read() is obs[-1] and robot.read() is robot.read()  # read() never redraws
    return robot, obs


def test_obs_noise_is_seeded_and_never_reaches_fall_or_meter(model) -> None:
    clean, clean_obs = _noisy_run(model, 0)
    a, a_obs = _noisy_run(model, 0, obs_noise=_NOISE)
    b, b_obs = _noisy_run(model, 0, obs_noise=_NOISE)
    c, c_obs = _noisy_run(model, 1, obs_noise=_NOISE)
    for x, y in zip(a_obs, b_obs, strict=True):
        _assert_obs_equal(x, y)
    assert not np.array_equal(a_obs[0].gyro, c_obs[0].gyro)
    assert not np.array_equal(a_obs[0].qpos, clean_obs[0].qpos)
    for x, y in zip(a_obs, clean_obs, strict=True):
        assert x.t == y.t
        np.testing.assert_array_equal(x.torque, y.torque)
    assert clean.sim_fell and clean.upright_s is not None
    for r in (a, c):
        assert r.sim_fell and r.upright_s == clean.upright_s
        assert r.meter.n_samples == clean.meter.n_samples
        assert r.meter.peak_pct() == clean.meter.peak_pct()
        assert r.meter.rms_pct() == clean.meter.rms_pct()


def test_sim_robot_tilt_safety_reads_perturbed_gravity(model) -> None:
    # `gravity` noise pushes `-g[2] < MIN_UP_Z` while `trunk_up_z` stays ground truth:
    # `runtime.loop` tilt safety must still trip via perturbed `obs.gravity`.
    hal = settle(model, "position")
    settled_obs = hal.read_obs()
    noise = ObsNoise(gravity=2.0)
    seed = next(
        s
        for s in range(64)
        if float(-noise.apply(settled_obs, np.random.default_rng(s)).gravity[2]) < MIN_UP_Z
    )
    robot = SimRobot(hal, obs_noise=noise, seed=seed)
    obs = robot.read()
    assert obs.trunk_up_z >= MIN_UP_Z and not robot.sim_fell
    assert float(-obs.gravity[2]) < MIN_UP_Z
    reason, _ = run(
        robot, HoldPose(), (0.0, 0.0, 0.0),
        seconds=0.1, ramp_s=0.0, realtime=False, check_tilt=True,
    )
    assert reason == "fall" and not robot.sim_fell


_BAD_KNOBS = [
    *(
        ({arg: bad}, ValueError, arg)
        for arg in ("imu_delay_ticks", "action_delay_ticks", "seed")
        for bad in (-1, True, 1.0, "2")
    ),
    ({"obs_noise": {"gyro": 0.1}}, TypeError, "obs_noise"),
]


@pytest.mark.parametrize(("kw", "exc", "match"), _BAD_KNOBS)
def test_sim_to_real_knobs_reject_bad_values(model, kw: dict, exc: type, match: str) -> None:
    with pytest.raises(exc, match=match):
        SimRobot(settle(model, "position"), **kw)


# --- scripted fake robot for ramp/run safety paths -------------------------------------------


class FakeRobot:
    """Scripted `Robot`: tick echoes targets as qpos; `script(n)` patches the state after tick n.

    The patch may set "fault" (label), "gravity" or "gyro"; n == 0 is the state before any tick.
    """

    def __init__(self, script=None, q0=None, fail_tick: int | None = None) -> None:
        self.script = script or (lambda n: {})
        self.fail_tick = fail_tick
        self.n = 0
        self.calls: list = []
        self.q = np.zeros(len(JOINTS)) if q0 is None else np.array(q0, dtype=float)
        self._update()

    def _update(self) -> None:
        patch = self.script(self.n)
        self._fault = patch.get("fault")
        zeros = np.zeros(len(JOINTS))
        self._obs = Obs(
            t=0.02 * self.n,
            qpos=self.q.copy(),
            qvel=zeros,
            torque=zeros,
            root_z=None,
            trunk_up_z=1.0,
            gravity=patch.get("gravity", UP),
            gyro=patch.get("gyro", np.zeros(3)),
        )

    def read(self) -> Obs:
        self.calls.append("read")
        return self._obs

    def tick(self, targets) -> Obs:
        self.n += 1
        if self.n == self.fail_tick:
            raise OSError("bus vanished")
        self.calls.append(("tick", dict(targets)))
        self.q = pack_joints(dict(targets))
        self._update()
        return self._obs

    def torque(self, on: bool) -> None:
        self.calls.append(("torque", on))

    def fault(self) -> str | None:
        return self._fault

    def close(self) -> None:
        self.calls.append("close")

    @property
    def ticks(self) -> np.ndarray:
        return np.array([pack_joints(c[1]) for c in self.calls if c[0] == "tick"])


def _from(n0: int, **patch):
    return lambda n: patch if n >= n0 else {}


def test_ramp_to_reads_pose_before_torque_and_smoothsteps_monotonically() -> None:
    q0 = np.random.default_rng(3).uniform(-0.3, 0.3, len(JOINTS))
    robot = FakeRobot(q0=q0)
    ramp_to(robot, CROUCH_HOME, 0.2)
    assert robot.calls[:2] == ["read", ("torque", True)]
    assert ("torque", False) not in robot.calls
    path = robot.ticks
    s = np.arange(1, 11)[:, None] / 10.0
    np.testing.assert_allclose(path, q0 + s * s * (3.0 - 2.0 * s) * (HOME - q0), atol=1e-15)
    np.testing.assert_allclose(path[-1], HOME, atol=1e-15)
    steps = np.diff(np.vstack([q0, path]), axis=0) * np.sign(HOME - q0)
    assert (steps >= 0.0).all()


@pytest.mark.parametrize(
    ("patch", "reason"),
    [
        *(({"fault": f}, f) for f in sorted(FATAL_FAULTS | SOFT_FAULTS)),
        ({"gravity": TILTED}, "fall"),
        ({"gravity": None}, "imu_stale"),
    ],
)
def test_ramp_to_refuses_torque_on_any_initial_fault_tilt_or_missing_imu(patch, reason) -> None:
    robot = FakeRobot(_from(0, **patch))
    with pytest.raises(RampAbort) as exc:
        ramp_to(robot, CROUCH_HOME, 0.2)
    assert exc.value.reason == reason and exc.value.torque_on is False
    assert robot.calls == ["read"]


def test_ramp_to_without_tilt_check_ramps_a_healthy_robot_lacking_gravity() -> None:
    robot = FakeRobot(_from(0, gravity=None))
    ramp_to(robot, CROUCH_HOME, 0.2, check_tilt=False)
    assert robot.calls[:2] == ["read", ("torque", True)] and len(robot.ticks) == 10


@pytest.mark.parametrize(
    ("patch", "reason"),
    [({"fault": "servo"}, "servo"), ({"fault": "estop"}, "estop"), ({"gravity": TILTED}, "fall")],
)
def test_ramp_to_aborts_mid_ramp_without_touching_torque(patch: dict, reason: str) -> None:
    robot = FakeRobot(_from(4, **patch))
    with pytest.raises(RampAbort) as exc:
        ramp_to(robot, CROUCH_HOME, 0.2)
    assert exc.value.reason == reason and len(robot.ticks) == 4
    assert [c for c in robot.calls if c[0] == "torque"] == [("torque", True)]


def test_ramp_to_rejects_bad_pose_or_duration_before_any_io() -> None:
    robot = FakeRobot()
    with pytest.raises(ValueError, match="target_pose"):
        ramp_to(robot, {"left_knee": 0.7}, 0.2)
    with pytest.raises(ValueError, match="seconds"):
        ramp_to(robot, CROUCH_HOME, 0.0)
    assert robot.calls == []


class Lean(HoldPose):
    """Constant 0.4 residual: every leg target sits ACTION_SCALE * 0.4 = 0.1 rad off crouch."""

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.full(ACTION_DIM, 0.4, dtype=np.float32)


@pytest.mark.parametrize("label", sorted(SOFT_FAULTS))
@pytest.mark.parametrize("ease", [True, False])
def test_soft_fault_eases_to_crouch_then_cuts_torque(label: str, ease: bool) -> None:
    robot = FakeRobot(_from(5, fault=label), q0=HOME)
    reason, stats = run(robot, Lean(), STAND, seconds=1.0, ease_on_soft_fault=ease)
    assert reason == label and stats.ticks == 5
    path = robot.ticks
    stopped = path[4]  # leaning 0.1 rad off crouch on every leg joint
    assert np.abs(stopped - HOME).max() == pytest.approx(0.1)
    if ease:  # smoothstep from the present (leaning) pose back to the home crouch
        s = np.arange(1, EASE_TICKS + 1)[:, None] / EASE_TICKS
        want = stopped + s * s * (3.0 - 2.0 * s) * (HOME - stopped)
        np.testing.assert_allclose(path[5:], want, atol=1e-12)
    else:
        assert len(path) == 5
    assert robot.calls[-1] == ("torque", False) and robot.calls.count(("torque", False)) == 1


@pytest.mark.parametrize(
    ("patch", "reason"),
    [*(({"fault": f}, f) for f in sorted(FATAL_FAULTS - {"fall"})), ({"gravity": TILTED}, "fall")],
)
def test_fatal_fault_stops_immediately_without_easing(patch: dict, reason: str) -> None:
    robot = FakeRobot(_from(5, **patch))
    out, stats = run(robot, HoldPose(), STAND, seconds=1.0, ease_on_soft_fault=True)
    assert out == reason and stats.ticks == 5 and len(robot.ticks) == 5
    assert robot.calls[-1] == ("torque", False)


@pytest.mark.parametrize(
    ("fault", "reason"), [("low_volts", "fall"), ("estop", "estop")]
)
def test_soft_fault_never_hides_a_fall_and_fatal_fault_beats_tilt(fault: str, reason: str) -> None:
    robot = FakeRobot(_from(5, fault=fault, gravity=TILTED), q0=HOME)
    out, stats = run(robot, Lean(), STAND, seconds=1.0, ease_on_soft_fault=True)
    assert out == reason and stats.ticks == 5 and len(robot.ticks) == 5  # no ease_down ticks
    assert robot.calls[-1] == ("torque", False)


def test_tilt_during_ease_down_aborts_it_while_the_soft_fault_persists() -> None:
    def script(n: int) -> dict:
        return {"fault": "low_volts", "gravity": TILTED if n >= 8 else UP} if n >= 5 else {}

    robot = FakeRobot(script, q0=HOME)
    reason, stats = run(robot, Lean(), STAND, seconds=1.0, ease_on_soft_fault=True)
    assert reason == "low_volts" and stats.ticks == 5
    assert len(robot.ticks) == 5 + 3  # ease ticks 6..8, then the tilt seen after tick 8 stops it
    assert robot.calls[-1] == ("torque", False)


def test_ramp_abort_before_torque_on_skips_ease_down_but_still_cuts_torque() -> None:
    robot = FakeRobot(_from(0, fault="low_volts"))
    reason, stats = run(robot, HoldPose(), STAND, seconds=1.0, ramp_s=0.2, ease_on_soft_fault=True)
    assert (reason, stats.ticks) == ("low_volts", 0)
    assert robot.calls == ["read", ("torque", False)]


class CountActs(HoldPose):
    def __init__(self) -> None:
        self.n = 0

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.n += 1
        return super().act(obs)


@pytest.mark.parametrize(
    "patch", [{"fault": "bus"}, {"fault": "estop"}, {"gravity": TILTED}],
    ids=["bus", "estop", "tilt"],
)
def test_run_without_ramp_exits_before_acting_on_a_fault_present_at_tick_0(patch: dict) -> None:
    robot, policy = FakeRobot(_from(0, **patch)), CountActs()
    reason, stats = run(robot, policy, STAND, seconds=1.0)
    assert reason == patch.get("fault", "fall") and stats.ticks == 0 and policy.n == 0
    assert robot.calls == ["read", ("torque", False)]


class TorqueOffFails(FakeRobot):
    def torque(self, on: bool) -> None:
        super().torque(on)
        if not on:
            raise OSError("port closed")


def test_torque_off_error_never_masks_the_body_exception_but_surfaces_on_clean_exit() -> None:
    robot = TorqueOffFails(fail_tick=3)
    with pytest.raises(OSError, match="bus vanished"):
        run(robot, HoldPose(), STAND, seconds=1.0)
    assert robot.calls[-1] == ("torque", False)
    robot = TorqueOffFails()
    with pytest.raises(OSError, match="port closed"):
        run(robot, HoldPose(), STAND, seconds=0.1)
    assert len(robot.ticks) == 5 and robot.calls[-1] == ("torque", False)


def test_run_falls_back_to_the_policy_manifest_walk_gait(monkeypatch) -> None:
    assert gaits_from_manifest(None) == {} and gaits_from_manifest({}) == {}
    table = GaitTable(period=0.5, qpos=HOME + np.linspace(0.0, 0.3, 8)[:, None])
    policy = HoldPose()
    policy.manifest = {"walk_gait": table.to_dict()}
    for fn in ("mj_step", "mj_forward"):  # the manifest path must never touch MuJoCo
        monkeypatch.setattr(mujoco, fn, lambda *a: pytest.fail("MuJoCo called"))
    robot = FakeRobot(q0=HOME)
    reason, stats = run(robot, policy, WALK, seconds=0.1)
    assert reason == "ok" and stats.ticks == 5
    zeros = np.zeros(ACTION_DIM)
    want = [pack_joints(apply_residual(base_targets(0.02 * k, WALK, {"walk": table}), zeros))
            for k in range(5)]
    np.testing.assert_allclose(robot.ticks, want, atol=1e-15)
    assert np.abs(robot.ticks[-1] - HOME).max() > 1e-3  # the gait, not the stand crouch


def test_eval_scenario_refuses_to_score_an_unexpected_stop(monkeypatch) -> None:
    stopped = ("imu_stale", Stats(0, 0, 0.0, 0.0))
    monkeypatch.setattr(rl.eval_sim2sim, "run", lambda *a, **k: stopped)
    with pytest.raises(RuntimeError, match="stopped unexpectedly: reason='imu_stale'"):
        eval_scenario(HoldPose(), name="guard", cmd=STAND, duration_s=0.1)


class InterruptAt(HoldPose):
    def __init__(self, at: int) -> None:
        self.at, self.n = at, 0

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.n += 1
        if self.n == self.at:
            raise KeyboardInterrupt
        return super().act(obs)


def test_keyboard_interrupt_stops_without_easing_and_cuts_torque() -> None:
    robot = FakeRobot()
    reason, stats = run(robot, InterruptAt(4), STAND, seconds=1.0, ease_on_soft_fault=True)
    assert reason == "interrupt" and stats.ticks == 3 and len(robot.ticks) == 3
    assert robot.calls[-1] == ("torque", False)


def test_unexpected_exception_propagates_after_torque_off() -> None:
    robot = FakeRobot(fail_tick=3)
    with pytest.raises(OSError, match="vanished"):
        run(robot, HoldPose(), STAND, seconds=1.0, ease_on_soft_fault=True)
    assert robot.calls[-1] == ("torque", False) and len(robot.ticks) == 2


@pytest.mark.parametrize(
    ("cmd", "gaits", "match"),
    [
        ((0.3, 0.0, 0.0), {}, "Unknown command"),
        ((0.0, 0.0), {}, "cmd"),
        ((math.nan, 0.0, 0.0), {}, "cmd"),
        (WALK, {}, "Missing 'walk'"),
    ],
)
def test_bad_cmd_or_missing_gait_raises_before_any_torque(cmd, gaits, match: str) -> None:
    robot = FakeRobot()
    with pytest.raises(ValueError, match=match):
        run(robot, HoldPose(), cmd, seconds=1.0, gaits=gaits, ramp_s=0.5)
    assert robot.calls == []


@pytest.mark.parametrize(("seconds", "ramp_s"), [(0.0, 0.0), (math.inf, 0.0), (1.0, -0.1)])
def test_bad_durations_raise_before_any_io(seconds: float, ramp_s: float) -> None:
    robot = FakeRobot()
    with pytest.raises(ValueError, match="seconds|ramp_s"):
        run(robot, HoldPose(), STAND, seconds=seconds, ramp_s=ramp_s)
    assert robot.calls == []


def test_missing_imu_at_start_stops_with_imu_stale_before_any_tick() -> None:
    robot, rows = FakeRobot(_from(0, gravity=None)), Rows()
    reason, stats = run(robot, HoldPose(), STAND, seconds=1.0, log=rows)
    assert (reason, stats.ticks, rows.rows) == ("imu_stale", 0, [])
    assert robot.calls == ["read", ("torque", False)]


@pytest.mark.parametrize(
    ("field", "check_tilt"), [("gravity", True), ("gravity", False), ("gyro", True)]
)
def test_imu_dropout_mid_run_stops_with_imu_stale(field: str, check_tilt: bool) -> None:
    robot = FakeRobot(_from(3, **{field: None}))
    reason, stats = run(robot, HoldPose(), STAND, seconds=1.0, check_tilt=check_tilt)
    assert reason == "imu_stale" and stats.ticks == 3 and len(robot.ticks) == 3
    assert robot.calls[-1] == ("torque", False)


# --- stand-in policies in the simulator ------------------------------------------------------


@pytest.mark.parametrize("cmd", [STAND, WALK], ids=["stand", "walk"])
@pytest.mark.parametrize("wave", [False, True], ids=["hold", "head_wave"])
def test_stand_in_policies_survive_3s_cleanly(model, gaits, cmd, wave: bool) -> None:
    policy = HeadWave() if wave else HoldPose()
    robot, rows = SimRobot(settle(model, "position")), Rows()
    head_fn = policy.head_targets if wave else None
    reason, stats = run(robot, policy, cmd, seconds=3.0, gaits=gaits, log=rows, head_fn=head_fn)
    assert reason == "ok" and stats.ticks == 150 and len(rows.rows) == 150
    assert not robot.sim_fell and not robot.self_collided and robot.hal.sim_warnings() == {}
    yaw = np.array([obs.qpos[JOINTS.index("head_yaw")] for obs, _ in rows.rows])
    cmd_yaw = np.array([kw["targets"]["head_yaw"] for _, kw in rows.rows])
    if wave:
        assert cmd_yaw.max() == pytest.approx(0.2, abs=1e-3) and np.abs(yaw).max() > 0.15
    else:
        assert not cmd_yaw.any() and np.abs(yaw).max() < 1e-3


@pytest.mark.parametrize(("kw", "match"), [({"amp": 0.0}, "amp"), ({"amp": 0.8}, "amp"),
                                           ({"freq_hz": math.nan}, "freq_hz")])
def test_head_wave_rejects_bad_parameters(kw: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        HeadWave(**kw)


# --- TickLog + run ---------------------------------------------------------------------------


def test_tick_log_records_every_sim_tick(model, gaits, tmp_path: Path) -> None:
    path = tmp_path / "sim.jsonl"
    with TickLog(path) as log:
        reason, stats = run(SimRobot(settle(model, "position")), HoldPose(), STAND, seconds=1.0,
                            gaits=gaits, log=log)
    rows = load_log(path)
    assert reason == "ok" and stats.ticks == len(rows) == 50
    assert all(r["why"] is None and r["volts"] is None for r in rows)
    assert all(len(r["targets"]) == 16 and len(r["action"]) == ACTION_DIM for r in rows)
    np.testing.assert_allclose(np.diff([r["t"] for r in rows]), 0.02, atol=1e-9)


@pytest.mark.parametrize(
    ("patch", "why"), [({"fault": "bus"}, "bus"), ({"gravity": None}, "imu_stale")]
)
def test_tick_log_marks_the_stopping_tick_with_why(patch: dict, why: str, tmp_path: Path) -> None:
    path = tmp_path / "fault.jsonl"
    with TickLog(path) as log:
        reason, stats = run(FakeRobot(_from(7, **patch)), HoldPose(), STAND, seconds=1.0, log=log)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert reason == why and stats.ticks == len(lines) == 7
    assert [json.loads(line)["why"] for line in lines] == [None] * 6 + [why]


# --- hardware path: StsRobot over fake STS bytes + PicoHostBridge over BytesIO ---------------


class FakeServos:
    """Byte-level STS3215 bus double for SYNC READ/WRITE; goal writes become present position."""

    def __init__(self, sids) -> None:
        self.regs = {sid: bytearray(256) for sid in sids}
        for regs in self.regs.values():
            regs[REG_POS : REG_POS + 2] = (2048).to_bytes(2, "little")
            regs[REG_POS + 6 : REG_POS + 8] = bytes((74, 30))  # 7.4 V (est. 0.1 V/LSB), 30 C
        self.rx = bytearray()
        self.written: list[tuple[int, int, bytes]] = []
        self.dead: set[int] = set()
        self.errors: dict[int, int] = {}

    def write(self, data: bytes) -> None:
        sid, instr, p = decode_packet(bytes(data))
        self.written.append((sid, instr, p))
        if instr == INSTR_SYNC_WRITE:
            addr, n = p[0], p[1]
            for i in range(2, len(p), n + 1):
                self.regs[p[i]][addr : addr + n] = p[i + 1 : i + 1 + n]
                if addr == REG_GOAL_POS:
                    self.regs[p[i]][REG_POS : REG_POS + 2] = p[i + 1 : i + 3]
        elif instr == INSTR_SYNC_READ:
            for s in p[2:]:
                if s not in self.dead:
                    body = bytes(self.regs[s][p[0] : p[0] + p[1]])
                    self.rx += encode_packet(s, self.errors.get(s, 0), body)

    def read(self, size: int) -> bytes:
        out = bytes(self.rx[:size])
        del self.rx[:size]
        return out

    def goal_writes(self) -> int:
        return sum(i == INSTR_SYNC_WRITE and p[0] == REG_GOAL_POS for _, i, p in self.written)


class PicoWire:
    """Duplex Pico UART double: host frames go to `tx`; the bridge reads lines from `rx`."""

    def __init__(self) -> None:
        self.rx, self.tx = io.BytesIO(), io.BytesIO()

    def write(self, data: bytes) -> None:
        self.tx.write(data)

    def readline(self) -> bytes:
        return self.rx.readline()

    def send(self, msg_type: str, *fields) -> None:
        pos = self.rx.tell()
        self.rx.seek(0, io.SEEK_END)
        self.rx.write(protocol.encode(msg_type, *fields))
        self.rx.seek(pos)


class HwRig:
    def __init__(self) -> None:
        self.cfg = RobotConfig.default()
        self.servos = FakeServos(sid for sid, _ in self.cfg.servos.values())
        self.wire, self.now = PicoWire(), 0.0
        self.wire.send("IMU", 0, 0, 0, 1, 0, 0, 0, 0)  # upright, fresh; the clock stands still
        bridge = PicoHostBridge(self.wire)
        self.robot = StsRobot(StsBus(self.servos), bridge, self.cfg, clock=lambda: self.now)

    def inject(self, label: str) -> None:
        if label == "estop":
            self.wire.send("FOOT", 0, 0, 1)
        elif label == "imu_stale":
            self.now += 0.2  # 200 ms without an IMU frame > 100 ms ceiling (est.)
        elif label == "bus":
            self.servos.dead.update(self.servos.regs)
        elif label == "servo":
            self.servos.errors[self.cfg.servos["head_yaw"][0]] = 0x20  # overload status bit
        elif label == "low_volts":
            for regs in self.servos.regs.values():
                regs[REG_POS + 6] = 63  # 6.3 V < 6.4 V 2S_SERVO minimum (est.)

    def torque_off(self) -> bool:
        return all(regs[REG_TORQUE_ENABLE] == 0 for regs in self.servos.regs.values())


class InjectAt(HoldPose):
    """HoldPose that calls `inject()` just before control tick `at` (1-based)."""

    def __init__(self, at: int, inject) -> None:
        self.at, self.inject, self.n = at, inject, 0

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.n += 1
        if self.n == self.at:
            self.inject()
        return super().act(obs)


def test_hardware_path_healthy_run_ramps_holds_crouch_and_logs(tmp_path: Path) -> None:
    rig = HwRig()
    with TickLog(tmp_path / "hw.jsonl") as log:
        reason, stats = run(rig.robot, HoldPose(), STAND, seconds=1.0, ramp_s=0.1, log=log)
    assert reason == "ok" and stats.ticks == 50
    assert rig.servos.goal_writes() == 1 + 5 + 50  # torque-on preload, ramp, control ticks
    for joint in STS_JOINTS:
        sid, centre = rig.cfg.servos[joint]
        tick = int.from_bytes(rig.servos.regs[sid][REG_POS : REG_POS + 2], "little")
        got = decode_pos_ticks(tick, centre, rig.cfg.signs[joint])
        assert got == pytest.approx(CROUCH_HOME[joint], abs=0.5 / TICKS_PER_RAD), joint
    assert rig.torque_off() and rig.robot.fault() is None
    rows = load_log(tmp_path / "hw.jsonl")
    assert len(rows) == 50 and {(r["volts"], r["temp"], r["why"]) for r in rows} == {
        (7.4, 30.0, None)
    }
    assert rig.wire.tx.getvalue().count(b"HB,") >= 56 and b"ANT," in rig.wire.tx.getvalue()


@pytest.mark.parametrize(
    ("label", "stop_tick"),
    [("estop", 5), ("imu_stale", 5), ("bus", 5 + 3), ("servo", 5), ("low_volts", 5)],
)
def test_hardware_path_faults_stop_the_loop_and_cut_torque(label: str, stop_tick: int) -> None:
    rig = HwRig()
    policy = InjectAt(5, lambda: rig.inject(label))
    reason, stats = run(rig.robot, policy, STAND, seconds=1.0, ramp_s=0.1, ease_on_soft_fault=True)
    assert reason == label and stats.ticks == stop_tick
    if label == "estop":  # tick() sends no goals once the E-stop is seen, and nothing eases
        assert rig.servos.goal_writes() == 1 + 5 + 4
    else:
        assert rig.servos.goal_writes() == 1 + 5 + stop_tick + EASE_TICKS
    last = rig.servos.written[-1]
    assert last[1] == INSTR_SYNC_WRITE and last[2][:2] == bytes((REG_TORQUE_ENABLE, 1))
    assert rig.torque_off()


def test_hardware_ramp_refuses_torque_while_estop_latched() -> None:
    rig = HwRig()
    rig.wire.send("FOOT", 0, 0, 1)
    reason, stats = run(rig.robot, HoldPose(), STAND, seconds=1.0, ramp_s=0.1)
    assert reason == "estop" and stats.ticks == 0
    assert rig.servos.goal_writes() == 0 and rig.torque_off()
    assert not any(i == INSTR_SYNC_READ and p[0] == REG_POS and p[1] == 2
                   for _, i, p in rig.servos.written)  # no torque-on preload read


# --- zero-MuJoCo import check ----------------------------------------------------------------

_NO_MUJOCO = """
import sys
sys.modules["mujoco"] = None  # any `import mujoco` now raises ImportError
import numpy as np
import runtime.commission, runtime.config, runtime.log, runtime.sts
from runtime.loop import HeadWave, run
from sim.hal import JOINTS, Obs

class Still:
    def read(self):
        z = np.zeros(len(JOINTS))
        return Obs(0.0, z, z, z, None, 1.0, np.array([0.0, 0.0, -1.0]), np.zeros(3))
    def tick(self, targets):
        return self.read()
    def torque(self, on):
        pass
    def fault(self):
        return None
    def close(self):
        pass

wave = HeadWave()
assert run(Still(), wave, (0.0, 0.0, 0.0), seconds=0.1, head_fn=wave.head_targets)[0] == "ok"
assert sys.modules["mujoco"] is None
assert not {"runtime.sim_robot", "sim.duck", "sim.lqr", "rl.eval_sim2sim"} & sys.modules.keys()
print("NO_MUJOCO_OK")
"""


def test_runtime_modules_import_and_loop_runs_without_mujoco() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _NO_MUJOCO], cwd=REPO_ROOT, capture_output=True, text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "NO_MUJOCO_OK", proc.stdout + proc.stderr
