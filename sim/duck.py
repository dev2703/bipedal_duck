# SPDX-License-Identifier: Apache-2.0
"""Shared dual-mode MuJoCo loader and standing controller for Open Duck Mini v2."""

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from sim.hal import JOINTS, STALL_NM
from sim.inertia import box_inertia, validated_inertia

SCENE_PATH = Path(__file__).resolve().parents[1] / "third_party/open_duck_mini_v2/scene.xml"
INIT_Z = 0.195
RAMP_S = 0.5
# Payload frame convention: positions (offset from the parent body origin) and box extents are
# expressed in the WORLD frame at the zero pose (qpos0, all joints 0; +x forward, +z up), not in
# the parent body's local frame. head_assembly's local frame is rotated relative to world.
TRUNK_PAYLOAD_POS = (-0.04, 0.0, 0.02)
TRUNK_PAYLOAD_DIMS = (0.06, 0.06, 0.02)
HEAD_PAYLOAD_POS = (0.04, 0.0, 0.02)
HEAD_PAYLOAD_DIMS = (0.03, 0.05, 0.05)
# Symmetric logical pose in HAL space (SimHAL handles right_hip_pitch sign flip).
CROUCH_POSE: dict[str, float] = {
    "left_hip_pitch": -0.35,
    "right_hip_pitch": -0.35,
    "left_knee": 0.70,
    "right_knee": 0.70,
    "left_ankle": -0.35,
    "right_ankle": -0.35,
}


def _snap(rot: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Snap near-integer rotation entries (0, +-1) so axis-aligned frames convert exactly."""
    return np.where(np.abs(rot - np.round(rot)) < tol, np.round(rot), rot)


def _add_payload(
    body: mujoco.MjsBody,
    name: str,
    mass_kg: float,
    pos: tuple[float, float, float],
    dims: tuple[float, float, float],
    rot: np.ndarray,
    inertia: np.ndarray | None = None,
) -> None:
    """Attach an offset payload body (box inertia, or ``inertia`` if given) to an assembly body.

    ``pos`` (offset from the parent origin) and ``dims`` (box extents) are in the WORLD frame at
    the zero pose. ``rot`` is the parent's world rotation there (columns = local axes in world),
    so the local position is ``rot.T @ pos`` and the local inertia is ``rot.T @ I_world @ rot``.
    Near-integer entries of ``rot`` are snapped (see ``_snap``) to avoid float noise. ``inertia``
    is a validated world-frame 3x3 tensor about the payload CoM that replaces the box inertia.
    """
    inertia_world = box_inertia(mass_kg, dims) if inertia is None else inertia
    inertia_local = rot.T @ inertia_world @ rot
    child = body.add_body(name=name, pos=(rot.T @ np.asarray(pos, dtype=float)).tolist())
    child.ipos = [0.0, 0.0, 0.0]
    child.mass = mass_kg
    child.fullinertia = validated_inertia(inertia_local, name)


def _payload_inertia(name: str, inertia: object, delta_kg: float) -> np.ndarray:
    """Return ``inertia`` as a (3, 3) array if ``delta_kg > 0`` and it is a physical tensor."""
    if delta_kg <= 0:
        raise ValueError(f"{name} requires a payload delta > 0 kg")
    mat = np.asarray(inertia, dtype=float)
    validated_inertia(mat, name)
    return mat


def zero_pose_rotations(spec: mujoco.MjSpec, names: list[str]) -> dict[str, np.ndarray]:
    """World rotation matrices of the named bodies at qpos0 (compiles ``spec`` once)."""
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return {n: _snap(data.xmat[model.body(n).id].reshape(3, 3)) for n in names}


def build_model(
    mode: Literal["motor", "position"] = "position",
    trunk_delta_kg: float = 0.0,
    head_delta_kg: float = 0.0,
    kp: float = 15.0,
    kv: float = 0.6,
    *,
    trunk_payload_pos: tuple[float, float, float] = TRUNK_PAYLOAD_POS,
    head_payload_pos: tuple[float, float, float] = HEAD_PAYLOAD_POS,
    trunk_payload_inertia: np.ndarray | Sequence[Sequence[float]] | None = None,
    head_payload_inertia: np.ndarray | Sequence[Sequence[float]] | None = None,
    spec_hook: Callable[[mujoco.MjSpec], None] | None = None,
) -> mujoco.MjModel:
    """Compile a Mode A (motor) or Mode B (position) MjModel with optional payload deltas.

    ``trunk_payload_pos`` / ``head_payload_pos`` place each payload's CoM relative to its parent
    body origin, in the WORLD frame at the zero pose (qpos0). Box extents are world-axis too.
    ``trunk_payload_inertia`` / ``head_payload_inertia`` (world-frame 3x3 about the payload CoM)
    replace the box inertia; each needs its delta > 0 and must be a physical inertia tensor.
    """
    if mode not in ("motor", "position"):
        raise ValueError(f"Unsupported mode: {mode}")
    if (
        not (math.isfinite(trunk_delta_kg) and math.isfinite(head_delta_kg))
        or trunk_delta_kg < 0
        or head_delta_kg < 0
    ):
        raise ValueError("Payload deltas must be finite and >= 0")
    for pos in (trunk_payload_pos, head_payload_pos):
        if len(pos) != 3 or not all(math.isfinite(v) for v in pos):
            raise ValueError("Payload positions must be 3 finite values")
    inertias = {
        name: None if inertia is None else _payload_inertia(arg, inertia, delta)
        for name, arg, inertia, delta in (
            ("trunk_assembly", "trunk_payload_inertia", trunk_payload_inertia, trunk_delta_kg),
            ("head_assembly", "head_payload_inertia", head_payload_inertia, head_delta_kg),
        )
    }
    spec = mujoco.MjSpec.from_file(str(SCENE_PATH))
    payloads = {
        "trunk_assembly": ("trunk_payload", trunk_delta_kg, trunk_payload_pos, TRUNK_PAYLOAD_DIMS),
        "head_assembly": ("head_payload", head_delta_kg, head_payload_pos, HEAD_PAYLOAD_DIMS),
    }
    rots = zero_pose_rotations(spec, list(payloads)) if trunk_delta_kg or head_delta_kg else {}
    for body in spec.bodies:
        if body.name == "base":
            body.pos[2] = INIT_Z
        elif cfg := payloads.get(body.name):
            name, mass_kg, pos, dims = cfg
            if mass_kg > 0:
                _add_payload(body, name, mass_kg, pos, dims, rots[body.name], inertias[body.name])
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
    if spec_hook is not None:
        spec_hook(spec)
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
