"""Pytest suite for SimHAL safety guards, HeadTeleop, and standing targets."""

import mujoco
import pytest
from scripts.torque_sweep import HeadTeleop
from sim.duck import SCENE_PATH, build_model, standing_targets
from sim.hal import HEAD_JOINTS, JOINTS, MG90S_STALL_NM, STS3215_STALL_NM, SimHAL


@pytest.fixture
def teleop() -> HeadTeleop:
    """Create a HeadTeleop instance bound to Mode B head joint limits."""
    hal = SimHAL(build_model("position"))
    return HeadTeleop({j: hal.joint_limits(j) for j in HEAD_JOINTS})


def test_rejects_bolted_model_and_mode_a() -> None:
    """Verify SimHAL rejects fixed-base scenes and Mode A motor models."""
    bolted = mujoco.MjModel.from_xml_path(str(SCENE_PATH.with_name("scene_position.xml")))
    with pytest.raises(ValueError, match="freejoint"):
        SimHAL(bolted)
    with pytest.raises(ValueError, match="Mode B"):
        SimHAL(build_model("motor"))


def test_rejects_bad_calibration_and_targets() -> None:
    """Verify calibration validation and strict complete/finite target checks."""
    with pytest.raises(ValueError, match="Unknown"):
        SimHAL(build_model("position"), offsets={"rigth_hip_pitch": 0.1})
    with pytest.raises(ValueError, match="signs"):
        SimHAL(build_model("position"), signs={"head_yaw": 0.5})

    hal = SimHAL(build_model("position"))
    with pytest.raises(ValueError, match="missing="):
        hal.apply_targets({"head_yaw": 0.2})

    full = dict.fromkeys(JOINTS, 0.0)
    with pytest.raises(ValueError, match="extra="):
        hal.apply_targets({**full, "bad_joint": 0.1})
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            hal.apply_targets({**full, "head_yaw": bad})


def test_sign_offset_limits_obs_and_self_collision() -> None:
    """Verify sign/offset mapping, per-actuator limits, obs fields, and collision check."""
    hal = SimHAL(build_model("position"), offsets={"head_yaw": 0.1})
    full = dict.fromkeys(JOINTS, 0.0)
    hal.apply_targets({**full, "right_hip_pitch": -0.35, "right_antenna": 0.25, "head_yaw": 9.9})

    r_idx, a_idx, y_idx = hal.index["right_hip_pitch"], hal.index["right_antenna"], hal.index["head_yaw"]
    assert hal.data.ctrl[hal.act_ids[r_idx]] == pytest.approx(0.35)
    assert hal.data.ctrl[hal.act_ids[a_idx]] == pytest.approx(-0.25)
    assert hal.data.ctrl[hal.act_ids[y_idx]] == pytest.approx(
        float(hal.model.actuator_ctrlrange[hal.act_ids[y_idx], 1])
    )
    assert hal.model.actuator_forcerange[hal.act_ids[a_idx]].tolist() == [-MG90S_STALL_NM, MG90S_STALL_NM]
    assert hal.model.actuator_forcerange[hal.act_ids[hal.index["left_knee"]]].tolist() == [
        -STS3215_STALL_NM,
        STS3215_STALL_NM,
    ]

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


@pytest.mark.parametrize(
    "key,joint,sign",
    [
        ("W", "neck_pitch", 1),
        ("S", "neck_pitch", -1),
        ("I", "head_pitch", 1),
        ("K", "head_pitch", -1),
        ("J", "head_yaw", 1),
        ("L", "head_yaw", -1),
        ("U", "head_roll", 1),
        ("O", "head_roll", -1),
    ],
)
def test_head_teleop_keys(teleop: HeadTeleop, key: str, joint: str, sign: int) -> None:
    """Verify every head teleop key binding moves its joint in the expected direction."""
    assert teleop.head_override() is None
    teleop.on_key(ord(key))
    ov = teleop.head_override()
    assert ov is not None and ov[joint] * sign > 0.0


def test_head_teleop_clamp_center_toggle(teleop: HeadTeleop) -> None:
    """Verify teleop clamping, centering ('C'), and two-way toggle ('M')."""
    for _ in range(30):
        teleop.on_key(ord("I"))
    assert teleop.head_override()["head_pitch"] == pytest.approx(teleop._limits["head_pitch"][1])

    teleop.on_key(ord("C"))
    assert teleop.head_override() == dict.fromkeys(HEAD_JOINTS, 0.0)
    teleop.on_key(ord("M"))
    assert teleop.head_override() is None
    teleop.on_key(ord("M"))
    assert teleop.head_override() == dict.fromkeys(HEAD_JOINTS, 0.0)


def test_standing_targets_symmetry_and_override() -> None:
    """Verify full-dict return, logical symmetry, and head_override replacement."""
    targets = standing_targets(1.0, head_override={"head_yaw": 0.5})
    assert targets.keys() == set(JOINTS)
    assert targets["left_hip_pitch"] == pytest.approx(targets["right_hip_pitch"])
    assert targets["head_yaw"] == 0.5
    assert targets["neck_pitch"] == 0.0
