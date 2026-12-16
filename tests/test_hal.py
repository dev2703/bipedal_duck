"""Pytest suite for SimHAL safety guards, HeadTeleop, payloads, and standing targets."""

import math
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim.duck import SCENE_PATH, build_model, standing_targets
from sim.hal import (
    HEAD_JOINTS,
    JOINTS,
    MG90S_STALL_NM,
    RAMP_S,
    STS3215_STALL_NM,
    SimHAL,
    ramp_factor,
    require_real,
    require_vec,
)
from sim.teleop import KEY_CENTER, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_TOGGLE, KEY_UP, HeadTeleop


@pytest.fixture(scope="module")
def pos_model() -> mujoco.MjModel:
    """Compile the baseline Mode B position-controlled model once per module."""
    return build_model("position")


@pytest.fixture
def teleop(pos_model: mujoco.MjModel) -> HeadTeleop:
    """Create a HeadTeleop instance bound to Mode B head joint limits."""
    hal = SimHAL(pos_model)
    return HeadTeleop({j: hal.joint_limits(j) for j in HEAD_JOINTS})


def test_rejects_invalid_models_and_mode_mismatch(pos_model: mujoco.MjModel) -> None:
    """Verify SimHAL rejects invalid models and cross-mode commands."""
    bolted = mujoco.MjModel.from_xml_path(str(SCENE_PATH.with_name("scene_position.xml")))
    with pytest.raises(ValueError, match="freejoint"):
        SimHAL(bolted)
    raw_motor = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    with pytest.raises(ValueError, match="ctrl-limited"):
        SimHAL(raw_motor)
    spec = mujoco.MjSpec.from_file(str(SCENE_PATH))
    spec.actuators[0].biastype = mujoco.mjtBias.mjBIAS_AFFINE
    with pytest.raises(ValueError, match="uniform"):
        SimHAL(spec.compile())

    full = dict.fromkeys(JOINTS, 0.0)
    with pytest.raises(ValueError, match="Mode B"):
        SimHAL(build_model("motor")).apply_targets(full)
    with pytest.raises(ValueError, match="Mode A"):
        SimHAL(pos_model).apply_torques(full)


def test_rejects_bad_calibration_and_targets(pos_model: mujoco.MjModel) -> None:
    """Verify calibration validation and strict complete/finite target checks."""
    with pytest.raises(ValueError, match="Unknown"):
        SimHAL(pos_model, offsets={"rigth_hip_pitch": 0.1})
    for bad_sign in (0.5, True):
        with pytest.raises(ValueError, match="signs"):
            SimHAL(pos_model, signs={"head_yaw": bad_sign})

    hal = SimHAL(pos_model)
    with pytest.raises(ValueError, match="missing="):
        hal.apply_targets({"head_yaw": 0.2})

    full = dict.fromkeys(JOINTS, 0.0)
    with pytest.raises(ValueError, match="extra="):
        hal.apply_targets({**full, "bad_joint": 0.1})
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            hal.apply_targets({**full, "head_yaw": bad})


def test_sign_offset_limits_obs_and_self_collision(pos_model: mujoco.MjModel) -> None:
    """Verify sign/offset mapping, per-actuator limits, obs fields, and collision check."""
    hal = SimHAL(pos_model, offsets={"head_yaw": 0.1})
    full = dict.fromkeys(JOINTS, 0.0)
    hal.apply_targets({**full, "right_hip_pitch": -0.35, "right_antenna": 0.25, "head_yaw": 9.9})

    r_idx = hal.index["right_hip_pitch"]
    a_idx = hal.index["right_antenna"]
    y_idx = hal.index["head_yaw"]
    assert hal.data.ctrl[hal.act_ids[r_idx]] == pytest.approx(0.35)
    assert hal.data.ctrl[hal.act_ids[a_idx]] == pytest.approx(-0.25)
    assert hal.data.ctrl[hal.act_ids[y_idx]] == pytest.approx(
        float(hal.model.actuator_ctrlrange[hal.act_ids[y_idx], 1])
    )
    assert hal.model.actuator_forcerange[hal.act_ids[a_idx]].tolist() == [
        -MG90S_STALL_NM,
        MG90S_STALL_NM,
    ]
    assert hal.model.actuator_forcerange[hal.act_ids[hal.index["left_knee"]]].tolist() == [
        -STS3215_STALL_NM,
        STS3215_STALL_NM,
    ]

    hal.data.xfrc_applied[hal.trunk_id, :2] = (1.25, -0.75)
    hal.step(full)
    assert hal.data.xfrc_applied[hal.trunk_id, :2].tolist() == pytest.approx([1.25, -0.75])
    hal.step(full, (0.0, 0.0))
    assert hal.data.xfrc_applied[hal.trunk_id, :2].tolist() == [0.0, 0.0]

    targets = standing_targets(0.5, head_override={"head_yaw": 0.2})
    for _ in range(250):
        obs = hal.step(targets)
    assert obs.t > 0.0
    assert obs.qpos[r_idx] < -0.25
    assert obs.qpos[y_idx] == pytest.approx(0.2, abs=0.05)
    assert obs.qvel.shape == (len(JOINTS),)
    assert obs.torque.shape == (len(JOINTS),)
    assert obs.root_z > 0.12 and obs.trunk_up_z > 0.7
    assert not hal.has_self_collision()

    collide_targets = {**full, "neck_pitch": 0.45, "head_pitch": 0.45}
    for _ in range(300):
        hal.step(collide_targets)
    assert hal.has_self_collision()


def test_offset_payload_mass_and_com(pos_model: mujoco.MjModel) -> None:
    """Verify invalid payload rejection, added mass, and forward head CoM shift."""
    invalid_cases = (
        ({"trunk_delta_kg": -0.01}, ">= 0"),
        ({"head_delta_kg": -0.01}, ">= 0"),
        ({"trunk_delta_kg": float("nan")}, "finite"),
        ({"head_delta_kg": float("inf")}, "finite"),
    )
    for kwargs, match in invalid_cases:
        with pytest.raises(ValueError, match=match):
            build_model("position", **kwargs)

    loaded = build_model("position", trunk_delta_kg=0.06, head_delta_kg=0.10)
    assert loaded.body_mass.sum() == pytest.approx(pos_model.body_mass.sum() + 0.16)

    d0, d1 = mujoco.MjData(pos_model), mujoco.MjData(loaded)
    mujoco.mj_forward(pos_model, d0)
    mujoco.mj_forward(loaded, d1)
    h0 = pos_model.body("head_assembly").id
    h1 = loaded.body("head_assembly").id
    assert d1.subtree_com[h1, 0] > d0.subtree_com[h0, 0] + 0.005


def test_motor_mode_torque_limits() -> None:
    """Verify Mode A motor actuators enforce per-actuator ctrlrange and forcerange limits."""
    motor = build_model("motor")
    knee_id = motor.actuator("left_knee").id
    ant_id = motor.actuator("left_antenna").id
    for aid, stall in ((knee_id, STS3215_STALL_NM), (ant_id, MG90S_STALL_NM)):
        assert motor.actuator_forcelimited[aid]
        assert motor.actuator_ctrllimited[aid]
        assert motor.actuator_forcerange[aid].tolist() == [-stall, stall]
        assert motor.actuator_ctrlrange[aid].tolist() == [-stall, stall]


def test_mode_a_torque_signs_no_offset_and_limits(pos_model: mujoco.MjModel) -> None:
    """Verify Mode A applies signs without position offsets, clips stall, and reads jnt_range."""
    hal_a = SimHAL(build_model("motor"), offsets={"head_yaw": 0.1})
    hal_b = SimHAL(pos_model, offsets={"head_yaw": 0.1})
    for joint in HEAD_JOINTS:
        assert hal_a.joint_limits(joint) == pytest.approx(hal_b.joint_limits(joint))

    full = dict.fromkeys(JOINTS, 0.0)
    yaw_aid = hal_a.act_ids[hal_a.index["head_yaw"]]
    hal_a.apply_torques({**full, "right_hip_pitch": 0.4, "head_yaw": 0.5})
    assert hal_a.data.ctrl[hal_a.act_ids[hal_a.index["right_hip_pitch"]]] == pytest.approx(-0.4)
    assert hal_a.data.ctrl[yaw_aid] == pytest.approx(0.5)

    hal_a.apply_torques({**full, "head_yaw": 5.0})
    assert hal_a.data.ctrl[yaw_aid] == pytest.approx(STS3215_STALL_NM)
    obs = hal_a.step_torque(full)
    assert obs.t > 0.0
    assert obs.qpos.shape == (len(JOINTS),)
    assert hal_a.data.ctrl[yaw_aid] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "keycode,joint,sign",
    [
        (KEY_UP, "head_pitch", 1),
        (KEY_DOWN, "head_pitch", -1),
        (KEY_LEFT, "head_yaw", 1),
        (KEY_RIGHT, "head_yaw", -1),
        (ord("7"), "neck_pitch", 1),
        (ord("6"), "neck_pitch", -1),
        (ord("9"), "head_roll", 1),
        (ord("8"), "head_roll", -1),
    ],
)
def test_head_teleop_keys(teleop: HeadTeleop, keycode: int, joint: str, sign: int) -> None:
    """Verify every non-clashing teleop key moves its joint in the expected direction."""
    assert teleop.head_override() is None
    teleop.on_key(keycode)
    ov = teleop.head_override()
    assert ov is not None and ov[joint] * sign > 0.0


def test_head_teleop_clamp_center_toggle(teleop: HeadTeleop) -> None:
    """Verify teleop clamping, centering (','), and two-way toggle ('.')."""
    for _ in range(30):
        teleop.on_key(KEY_UP)
    assert teleop.head_override()["head_pitch"] == pytest.approx(teleop.limits["head_pitch"][1])

    teleop.on_key(KEY_CENTER)
    assert teleop.head_override() == dict.fromkeys(HEAD_JOINTS, 0.0)
    teleop.on_key(KEY_TOGGLE)
    assert teleop.head_override() is None
    teleop.on_key(KEY_TOGGLE)
    assert teleop.head_override() == dict.fromkeys(HEAD_JOINTS, 0.0)


def test_standing_targets_symmetry_and_override() -> None:
    """Verify full-dict return, logical symmetry, and head_override replacement."""
    targets = standing_targets(1.0, head_override={"head_yaw": 0.5})
    assert targets.keys() == set(JOINTS)
    assert targets["left_hip_pitch"] == pytest.approx(targets["right_hip_pitch"])
    assert targets["head_yaw"] == 0.5
    assert targets["neck_pitch"] == 0.0


def test_dt_matches_model_timestep_and_obs_t_advances(pos_model: mujoco.MjModel) -> None:
    """Verify `dt` is the positive model timestep and Obs.t advances by exactly dt per step."""
    hal = SimHAL(pos_model)
    assert hal.dt > 0.0
    assert hal.dt == pos_model.opt.timestep
    obs = hal.read_obs()
    for _ in range(5):
        prev = obs.t
        obs = hal.step(standing_targets(obs.t))
        assert obs.t - prev == pytest.approx(hal.dt, abs=1e-12)
    assert obs.t == pytest.approx(5 * hal.dt)


def test_sim_warnings_clean_then_badqpos(
    pos_model: mujoco.MjModel, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify sim_warnings is {} on a clean rollout and names BADQPOS after NaN qpos."""
    monkeypatch.chdir(tmp_path)  # MuJoCo writes MUJOCO_LOG.TXT to cwd on the first warning
    hal = SimHAL(pos_model)
    obs = hal.read_obs()
    for _ in range(100):
        obs = hal.step(standing_targets(obs.t))
    assert hal.sim_warnings() == {}

    hal.data.qpos[hal.qpos_adr[0]] = float("nan")
    hal.step(standing_targets(obs.t))
    assert hal.sim_warnings() == {"BADQPOS": 1}


@pytest.mark.parametrize("value", [0, -3, 2.5, np.int64(4), np.uint8(7), np.float32(0.25)])
def test_require_real_accepts_finite_reals(value: object) -> None:
    """Verify ints, floats and numpy scalars come back as the equal Python float."""
    out = require_real(value, "x")
    assert type(out) is float and out == float(value)


@pytest.mark.parametrize(
    "value",
    [True, np.bool_(False), float("nan"), float("inf"), -np.inf, np.float64("nan"), 10**400]
    + ["1.0", None, 1j],
)
def test_require_real_rejects_non_finite_and_non_real(value: object) -> None:
    """Verify bools, NaN/inf, overflowing ints, strings, None and complex are rejected by name."""
    with pytest.raises(ValueError, match="gain must be a finite real number"):
        require_real(value, "gain")


def test_require_real_bounds() -> None:
    """Verify lo/hi are inclusive, gt is exclusive, and the message names the bound."""
    assert require_real(0.0, "x", lo=0.0, hi=1.0) == 0.0
    assert require_real(1, "x", lo=0.0, hi=1.0) == 1.0
    assert require_real(1e-9, "x", gt=0.0) == 1e-9
    for value, kwargs, match in (
        (-0.1, {"lo": 0.0}, ">= 0.0"),
        (1.1, {"hi": 1.0}, "<= 1.0"),
        (0.0, {"gt": 0.0}, "> 0.0"),
    ):
        with pytest.raises(ValueError, match=match):
            require_real(value, "x", **kwargs)


@pytest.mark.parametrize(
    "values",
    [[1, 2, 3], [0.5, -1.0, 2.0], np.array([1, 2, 3], dtype=np.uint8), np.arange(3.0)],
)
def test_require_vec_accepts_1d_numeric(values: object) -> None:
    """Verify int/uint/float lists and arrays return a new float64 array of shape (n,)."""
    out = require_vec(values, 3, "v")
    assert out.dtype == np.float64 and out.shape == (3,)
    assert out.tolist() == pytest.approx(list(np.asarray(values, dtype=float)))
    assert out is not values


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 2.0],
        [[1.0, 2.0, 3.0]],
        np.zeros((3, 1)),
        [1.0, True, 2.0],
        [1.0, np.bool_(True), 2.0],
        np.array([True, False, True]),
        [1.0, None, 2.0],
        ["1", "2", "3"],
        [1.0, float("nan"), 2.0],
        np.array([0.0, np.inf, 1.0]),
        [-np.inf, 0.0, 1.0],
    ],
)
def test_require_vec_rejects(values: object) -> None:
    """Verify wrong length/shape, bools, object/str dtypes and NaN/inf are rejected by name."""
    with pytest.raises(ValueError, match="v must be 3 finite numbers"):
        require_vec(values, 3, "v")


def test_ramp_factor() -> None:
    """Verify 0 at/before t=0, linear t/RAMP_S inside the ramp, and 1 at/after RAMP_S."""
    for t in (-1.0, 0.0):
        assert ramp_factor(t) == 0.0
    for frac in (0.1, 0.5, 0.9):
        assert ramp_factor(frac * RAMP_S) == pytest.approx(frac)
    for t in (RAMP_S, 2 * RAMP_S):
        assert ramp_factor(t) == 1.0


def _quat_wxyz(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    """MuJoCo scalar-first unit quaternion for a rotation of `angle` rad about `axis`."""
    u = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return np.array([math.cos(angle / 2), *(math.sin(angle / 2) * u)])


def _rodrigues(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    """Body-to-world rotation matrix from axis-angle (independent of MuJoCo's quat2Mat)."""
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def test_read_obs_gravity_upright_and_gyro_at_rest(pos_model: mujoco.MjModel) -> None:
    """Verify the keyframe-free initial pose reads gravity (0, 0, -1) and zero gyro."""
    obs = SimHAL(pos_model).read_obs()
    assert obs.gravity.shape == obs.gyro.shape == (3,)
    assert obs.gravity.dtype == obs.gyro.dtype == np.float64
    np.testing.assert_allclose(obs.gravity, (0.0, 0.0, -1.0), atol=1e-12)
    np.testing.assert_array_equal(obs.gyro, 0.0)
    assert abs(-obs.gravity[2] - obs.trunk_up_z) < 1e-12


@pytest.mark.parametrize(
    ("axis", "angle", "analytic"),
    [
        ((1.0, 0.0, 0.0), math.pi / 2, (0.0, -1.0, 0.0)),
        ((0.0, 1.0, 0.0), math.pi / 2, (1.0, 0.0, 0.0)),
        ((0.0, 0.0, 1.0), 1.1, (0.0, 0.0, -1.0)),  # pure yaw leaves body-frame gravity alone
        ((1.0, 0.0, 0.0), math.pi, (0.0, 0.0, 1.0)),  # upside down
        ((1.0, 2.0, 3.0), 0.6, None),
        ((-0.4, 0.9, 0.2), 2.3, None),
    ],
)
def test_read_obs_gravity_and_gyro_under_tilt(
    pos_model: mujoco.MjModel, axis: tuple[float, float, float], angle: float, analytic
) -> None:
    """Verify gravity == R(qpos[3:7]).T @ (0, 0, -1), -gravity[2] == trunk_up_z, gyro == qvel."""
    hal = SimHAL(pos_model)
    hal.data.qpos[3:7] = _quat_wxyz(axis, angle)
    hal.data.qvel[3:6] = (0.3, -1.2, 2.5)
    mujoco.mj_forward(hal.model, hal.data)  # trunk xmat is only current after kinematics
    obs = hal.read_obs()

    expected = _rodrigues(axis, angle).T @ np.array([0.0, 0.0, -1.0])
    np.testing.assert_allclose(obs.gravity, expected, atol=1e-12)
    if analytic is not None:
        np.testing.assert_allclose(obs.gravity, analytic, atol=1e-12)
    assert np.linalg.norm(obs.gravity) == pytest.approx(1.0, abs=1e-12)
    assert abs(-obs.gravity[2] - obs.trunk_up_z) < 1e-12
    np.testing.assert_array_equal(obs.gyro, hal.data.qvel[3:6])

    obs.gyro[:] = 99.0  # Obs must own its gyro array, not alias MjData
    assert hal.data.qvel[3:6].tolist() == [0.3, -1.2, 2.5]


def test_hal_imports_without_mujoco() -> None:
    """Verify `import sim.hal` and its portable contract load with mujoco blocked."""
    names = (
        "JOINTS CROUCH_POSE RAMP_S MIN_UP_Z ramp_factor Calibration Obs require_real require_vec "
        "pack_joints is_tilted"
    )
    code = (
        "import sys; sys.modules['mujoco'] = None; import sim.hal as h; "
        f"missing = [n for n in {names.split()!r} if not hasattr(h, n)]; "
        "assert not missing, missing; assert sys.modules['mujoco'] is None; "
        "h.pack_joints(dict.fromkeys(h.JOINTS, 0.0)); h.Calibration.from_overrides(); "
        "assert h.MIN_UP_Z == 0.7; "
        "assert not h.is_tilted([0.0, 0.0, -1.0]) and not h.is_tilted([0.0, 0.0, -0.7]); "
        "assert h.is_tilted([1.0, 0.0, 0.0]) and h.is_tilted([0.0, 0.0, 1.0]); "
        "assert sys.modules['mujoco'] is None"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
