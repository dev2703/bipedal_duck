"""Pytest suite for SimHAL contract, HeadTeleop, and symmetric standing targets."""

import pytest
from scripts.torque_sweep import HeadTeleop
from sim.duck import build_model, standing_targets
from sim.hal import HEAD_JOINTS, JOINTS, SimHAL


@pytest.fixture
def pos_hal() -> SimHAL:
    """Create a fresh Mode B SimHAL instance."""
    return SimHAL(build_model("position"))


def test_sign_offset_clamp_and_obs() -> None:
    """Verify logical-to-raw sign/offset mapping, clamping, obs fields, and collisions."""
    hal = SimHAL(build_model("position"), offsets={"head_yaw": 0.1})
    hal.apply_targets({"right_hip_pitch": -0.35, "head_yaw": 9.9})
    r_idx, y_idx = hal.index["right_hip_pitch"], hal.index["head_yaw"]
    assert float(hal.data.ctrl[hal.act_ids[r_idx]]) == pytest.approx(0.35)
    assert float(hal.data.ctrl[hal.act_ids[y_idx]]) == pytest.approx(
        float(hal.model.actuator_ctrlrange[hal.act_ids[y_idx], 1])
    )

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
def test_head_teleop_keys(pos_hal: SimHAL, key: str, joint: str, sign: int) -> None:
    """Verify every head teleop key binding moves its joint in the expected direction."""
    teleop = HeadTeleop({j: pos_hal.joint_limits(j) for j in HEAD_JOINTS})
    assert teleop.head_override() is None
    teleop.on_key(ord(key))
    ov = teleop.head_override()
    assert ov is not None and ov[joint] * sign > 0.0


def test_head_teleop_clamp_center_toggle(pos_hal: SimHAL) -> None:
    """Verify teleop clamping, centering ('C'), and manual/auto toggle ('M')."""
    teleop = HeadTeleop({j: pos_hal.joint_limits(j) for j in HEAD_JOINTS})
    for _ in range(30):
        teleop.on_key(ord("I"))
    assert teleop.head_override()["head_pitch"] == pytest.approx(pos_hal.joint_limits("head_pitch")[1])

    teleop.on_key(ord("C"))
    assert teleop.head_override() == dict.fromkeys(HEAD_JOINTS, 0.0)
    teleop.on_key(ord("M"))
    assert teleop.head_override() is None


def test_standing_targets_symmetry_and_override() -> None:
    """Verify logical crouch symmetry and head_override replacement."""
    targets = standing_targets(1.0, head_override={"head_yaw": 0.5})
    assert targets["left_hip_pitch"] == pytest.approx(targets["right_hip_pitch"])
    assert targets["head_yaw"] == 0.5
    assert "neck_pitch" not in targets
