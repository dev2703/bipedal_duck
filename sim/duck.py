"""Shared dual-mode MuJoCo loader and standing controller for Open Duck Mini v2."""

import math
from pathlib import Path
from typing import Literal

import mujoco

from sim.hal import JOINTS, STALL_NM

SCENE_PATH = Path(__file__).resolve().parents[1] / "third_party/open_duck_mini_v2/scene.xml"
INIT_Z = 0.195
RAMP_S = 0.5
TRUNK_PAYLOAD_POS = (-0.04, 0.0, 0.02)
TRUNK_PAYLOAD_DIMS = (0.06, 0.06, 0.02)
HEAD_PAYLOAD_POS = (0.02, 0.0, -0.04)
HEAD_PAYLOAD_DIMS = (0.05, 0.05, 0.03)
# Symmetric logical pose in HAL space (SimHAL handles right_hip_pitch sign flip).
CROUCH_POSE: dict[str, float] = {
    "left_hip_pitch": -0.35,
    "right_hip_pitch": -0.35,
    "left_knee": 0.70,
    "right_knee": 0.70,
    "left_ankle": -0.35,
    "right_ankle": -0.35,
}


def _add_payload(
    body: mujoco.MjsBody,
    name: str,
    mass_kg: float,
    pos: tuple[float, float, float],
    dims: tuple[float, float, float],
) -> None:
    """Attach an offset box-inertia payload body to an assembly body."""
    a, b, c = dims
    child = body.add_body(name=name, pos=list(pos))
    child.mass = mass_kg
    child.inertia = [
        mass_kg * (b * b + c * c) / 12.0,
        mass_kg * (a * a + c * c) / 12.0,
        mass_kg * (a * a + b * b) / 12.0,
    ]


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
    if (
        not (math.isfinite(trunk_delta_kg) and math.isfinite(head_delta_kg))
        or trunk_delta_kg < 0
        or head_delta_kg < 0
    ):
        raise ValueError("Payload deltas must be finite and >= 0")
    spec = mujoco.MjSpec.from_file(str(SCENE_PATH))
    payloads = {
        "trunk_assembly": ("trunk_payload", trunk_delta_kg, TRUNK_PAYLOAD_POS, TRUNK_PAYLOAD_DIMS),
        "head_assembly": ("head_payload", head_delta_kg, HEAD_PAYLOAD_POS, HEAD_PAYLOAD_DIMS),
    }
    for body in spec.bodies:
        if body.name == "base":
            body.pos[2] = INIT_Z
        elif cfg := payloads.get(body.name):
            name, mass_kg, pos, dims = cfg
            if mass_kg > 0:
                _add_payload(body, name, mass_kg, pos, dims)
    for act in spec.actuators:
        stall = STALL_NM[act.name]
        act.forcelimited = True
        act.forcerange = [-stall, stall]
        if mode == "position":
            act.inheritrange = 1.0
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp
            act.biasprm[:3] = [0.0, -kp, -kv]
        else:
            act.ctrllimited = True
            act.ctrlrange = [-stall, stall]
    return spec.compile()


def standing_targets(t: float, head_override: dict[str, float] | None = None) -> dict[str, float]:
    """Return full 16-joint logical targets for crouched stance and head motion."""
    ramp = min(1.0, t / RAMP_S)
    targets = {j: CROUCH_POSE.get(j, 0.0) * ramp for j in JOINTS}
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
