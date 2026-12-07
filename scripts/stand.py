"""Interactive standing MuJoCo viewer with keyboard head teleoperation."""

import time

import mujoco.viewer

from sim.duck import build_model, standing_targets
from sim.hal import HEAD_JOINTS, SimHAL
from sim.teleop import KEY_LEGEND, HeadTeleop

FRAME_DT = 1.0 / 60.0


def main() -> None:
    """Run the standing simulation in a passive MuJoCo viewer."""
    hal = SimHAL(build_model("position"))
    teleop = HeadTeleop({j: hal.joint_limits(j) for j in HEAD_JOINTS})
    print(KEY_LEGEND)
    dt = hal.model.opt.timestep
    with mujoco.viewer.launch_passive(hal.model, hal.data, key_callback=teleop.on_key) as viewer:
        last = time.monotonic()
        acc = 0.0
        while viewer.is_running():
            now = time.monotonic()
            acc += min(now - last, 0.05)
            last = now
            with viewer.lock():
                while acc >= dt:
                    hal.step(standing_targets(hal.data.time, teleop.head_override()))
                    acc -= dt
            viewer.sync()
            if (rem := FRAME_DT - (time.monotonic() - now)) > 0:
                time.sleep(rem)


if __name__ == "__main__":
    main()
