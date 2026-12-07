"""Shared dual-mode MuJoCo loader and standing controller for Open Duck Mini v2."""

import math
from pathlib import Path
from typing import Literal
import mujoco
import numpy as np

SCENE_PATH = Path(__file__).resolve().parents[1] / "third_party/open_duck_mini_v2/scene.xml"
STS3215_STALL_NM = 1.86
INIT_Z = 0.195
RAMP_S = 0.5
# Actuator order: left leg (0-4), neck/head (5-8), antennas (9-10), right leg (11-15).
# right_hip_pitch (13) has opposite world axis [+Y] relative to left_hip_pitch [-Y].
CROUCH_Q = np.array(
    [0, 0, -0.35, 0.70, -0.35, 0, 0, 0, 0, 0, 0, 0, 0, 0.35, 0.70, -0.35],
    dtype=float,
)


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
            act.inheritrange = 1.0
            act.forcelimited = True
            act.forcerange = [-STS3215_STALL_NM, STS3215_STALL_NM]
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp
            act.biasprm[:3] = [0.0, -kp, -kv]
    return spec.compile()


def reset_standing(model: mujoco.MjModel) -> mujoco.MjData:
    """Create and initialize floor-aligned standing simulation state."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


def standing_ctrl(t: float) -> np.ndarray:
    """Return target positions for crouched stance and collision-free head bob."""
    ctrl = CROUCH_Q * min(1.0, t / RAMP_S)
    ctrl[5] = 0.30 * math.sin(2.0 * t)
    ctrl[6] = -0.30 * math.sin(2.0 * t)
    ctrl[7] = 0.45 * math.sin(1.5 * t)
    ctrl[8] = 0.20 * math.sin(2.0 * t)
    return ctrl
