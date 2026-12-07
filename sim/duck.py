"""Shared dual-mode MuJoCo loader and standing controller for Open Duck Mini v2."""

import math
from pathlib import Path
from typing import Literal
import mujoco
from sim.hal import JOINTS, STALL_NM

SCENE_PATH = Path(__file__).resolve().parents[1] / "third_party/open_duck_mini_v2/scene.xml"
INIT_Z = 0.195
RAMP_S = 0.5
# Symmetric logical pose in HAL space (SimHAL handles right_hip_pitch sign flip).
CROUCH_POSE: dict[str, float] = {
    "left_hip_pitch": -0.35,
    "right_hip_pitch": -0.35,
    "left_knee": 0.70,
    "right_knee": 0.70,
    "left_ankle": -0.35,
    "right_ankle": -0.35,
}


def build_model(
    mode: Literal["motor", "position"] = "position",
    trunk_delta_kg: float = 0.0,
    head_delta_kg: float = 0.0,
    kp: float = 15.0,
    kv: float = 0.6,
) -> mujoco.MjModel:
    """Compile a Mode A (motor) or Mode B (position) MjModel with optional payload deltas."""
    if mode not in ("motor", "position"):
        raise ValueError(f"Unsupported mode: {mode}")
    spec = mujoco.MjSpec.from_file(str(SCENE_PATH))
    deltas = {"trunk_assembly": trunk_delta_kg, "head_assembly": head_delta_kg}
    for body in spec.bodies:
        if body.name == "base":
            body.pos[2] = INIT_Z
        elif delta := deltas.get(body.name):
            body.inertia = body.inertia * ((body.mass + delta) / body.mass)
            body.mass += delta
    if mode == "position":
        for act in spec.actuators:
            stall = STALL_NM[act.name]
            act.inheritrange = 1.0
            act.forcelimited = True
            act.forcerange = [-stall, stall]
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp
            act.biasprm[:3] = [0.0, -kp, -kv]
    return spec.compile()


def standing_targets(t: float, head_override: dict[str, float] | None = None) -> dict[str, float]:
    """Return full 16-joint logical targets for crouched stance and head motion."""
    ramp = min(1.0, t / RAMP_S)
    targets = dict.fromkeys(JOINTS, 0.0)
    for joint, val in CROUCH_POSE.items():
        targets[joint] = val * ramp
    if head_override is not None:
        targets.update(head_override)
    else:
        s2 = math.sin(2.0 * t)
        targets.update({
            "neck_pitch": 0.30 * s2,
            "head_pitch": -0.30 * s2,
            "head_yaw": 0.45 * math.sin(1.5 * t),
            "head_roll": 0.20 * s2,
        })
    return targets
