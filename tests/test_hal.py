"""Unit tests for SimHAL contract, HeadTeleop, and symmetric standing targets."""

import unittest
from scripts.torque_sweep import HeadTeleop
from sim.duck import build_model, standing_targets
from sim.hal import HEAD_JOINTS, SimHAL


class TestHALAndTeleop(unittest.TestCase):
    """Verify logical-to-raw mapping, clamping, offsets, and teleop controls."""

    def test_sign_offset_and_clamp(self) -> None:
        hal = SimHAL(build_model("position"), offsets={"head_yaw": 0.1})
        hal.apply_targets({"right_hip_pitch": -0.35, "head_yaw": 9.9})
        r_idx = hal.index["right_hip_pitch"]
        y_idx = hal.index["head_yaw"]
        self.assertAlmostEqual(float(hal.data.ctrl[hal.act_ids[r_idx]]), 0.35)
        hi_raw = float(hal.model.actuator_ctrlrange[hal.act_ids[y_idx], 1])
        self.assertAlmostEqual(float(hal.data.ctrl[hal.act_ids[y_idx]]), hi_raw)

        for _ in range(250):
            obs = hal.step({"right_hip_pitch": -0.35, "head_yaw": 0.2})
        self.assertLess(float(obs.qpos[r_idx]), -0.25)
        self.assertAlmostEqual(float(obs.qpos[y_idx]), 0.2, delta=0.05)

    def test_head_teleop_callbacks(self) -> None:
        hal = SimHAL(build_model("position"))
        teleop = HeadTeleop({j: hal.joint_limits(j) for j in HEAD_JOINTS})
        self.assertIsNone(teleop.head_override())

        for _ in range(30):
            teleop.on_key(ord("I"))
        ov = teleop.head_override()
        self.assertIsNotNone(ov)
        self.assertAlmostEqual(ov["head_pitch"], hal.joint_limits("head_pitch")[1])

        teleop.on_key(ord("J"))
        self.assertGreater(teleop.head_override()["head_yaw"], 0.0)
        teleop.on_key(ord("C"))
        self.assertEqual(teleop.head_override(), {j: 0.0 for j in HEAD_JOINTS})
        teleop.on_key(ord("M"))
        self.assertIsNone(teleop.head_override())

    def test_standing_targets_symmetry_and_override(self) -> None:
        t = standing_targets(1.0, head_override={"head_yaw": 0.5})
        self.assertAlmostEqual(t["left_hip_pitch"], t["right_hip_pitch"])
        self.assertEqual(t["head_yaw"], 0.5)
        self.assertNotIn("neck_pitch", t)


if __name__ == "__main__":
    unittest.main()
