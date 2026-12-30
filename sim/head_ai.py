# SPDX-License-Identifier: Apache-2.0
"""Sensory head model, camera/bearing perception, and antenna-safe expressions."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Mapping
from typing import NamedTuple

import mujoco
import numpy as np

from sim.duck import build_model, zero_pose_rotations
from sim.hal import HEAD_JOINTS, Obs, SimHAL, require_real, require_vec
from sim.rollout import Controller

CAM_NAME = "head_cam"
CAM_POS_WORLD = (0.07, 0.0, 0.02)
TARGET_BODY = "gaze_target"
DEFAULT_TARGET_XYZ = (0.6, 0.0, 0.25)

MG90S_ARMATURE_EST = 0.002
MG90S_FRICTIONLOSS_EST = 0.01
ANTENNA_ORDER: tuple[str, str] = ("left_antenna", "right_antenna")
HEAD_AND_ANTENNA_JOINTS: tuple[str, ...] = (*HEAD_JOINTS, *ANTENNA_ORDER)

_AUDIO_BIN_RAD = math.radians(10.0)
_AUDIO_NOISE_STD_RAD = math.radians(5.0)
_TAU = 2.0 * math.pi


def clamp(val: float, bounds: tuple[float, float]) -> float:
    return max(bounds[0], min(bounds[1], val))


def build_head_model(
    *,
    mg90s_est: bool = True,
    trunk_delta_kg: float = 0.0,
    head_delta_kg: float = 0.0,
    spec_hook: Callable[[mujoco.MjSpec], None] | None = None,
) -> mujoco.MjModel:
    """Build Mode B model with head_cam, gaze_target mocap sphere, and optional MG90S est.

    ``spec_hook`` runs on the spec after the head hook (e.g. to apply a visual scene).
    """

    def _hook(spec: mujoco.MjSpec) -> None:
        rot = zero_pose_rotations(spec, ["head_assembly"])["head_assembly"]
        head_body = next((b for b in spec.bodies if b.name == "head_assembly"), None)
        if head_body is None:
            raise ValueError("Missing head_assembly body in MJCF spec")

        cam = head_body.add_camera(name=CAM_NAME, pos=(rot.T @ np.array(CAM_POS_WORLD)).tolist())
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        # Image x = world -y, image y = world +z: the camera looks along world +x.
        x_axis, y_axis = rot.T @ [0.0, -1.0, 0.0], rot.T @ [0.0, 0.0, 1.0]
        cam.alt.xyaxes = np.concatenate([x_axis, y_axis]).tolist()

        target = spec.worldbody.add_body(
            name=TARGET_BODY, mocap=True, pos=list(DEFAULT_TARGET_XYZ)
        )
        target.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.04, 0.0, 0.0],
            rgba=[0.95, 0.15, 0.15, 1.0],
            contype=0,
            conaffinity=0,
        )

        if mg90s_est:
            for jnt in spec.joints:
                if jnt.name in ANTENNA_ORDER:
                    jnt.armature = MG90S_ARMATURE_EST
                    jnt.frictionloss = MG90S_FRICTIONLOSS_EST
        if spec_hook is not None:
            spec_hook(spec)

    return build_model("position", trunk_delta_kg, head_delta_kg, spec_hook=_hook)


def set_target(hal: SimHAL, pos_xyz: tuple[float, float, float]) -> None:
    """Move the non-colliding mocap gaze target sphere and refresh kinematics."""
    coords = require_vec(pos_xyz, 3, "Target position")
    body_id = hal.model.body(TARGET_BODY).id
    mocap_id = int(hal.model.body_mocapid[body_id])
    if mocap_id < 0:
        raise ValueError(f"Body {TARGET_BODY!r} is not a mocap body")
    hal.data.mocap_pos[mocap_id] = coords
    mujoco.mj_forward(hal.model, hal.data)


class Bearing(NamedTuple):
    """Camera-frame target bearing (az left, el up) and quantized trunk audio azimuth."""

    az: float
    el: float
    audio_az: float


def target_bearing(hal: SimHAL, rng: np.random.Generator | None = None) -> Bearing:
    """Compute camera-frame (az, el) and 10 deg quantized trunk audio_az to gaze_target."""
    cam_id = hal.model.camera(CAM_NAME).id
    tgt_id = hal.model.body(TARGET_BODY).id

    cam_xmat = hal.data.cam_xmat[cam_id].reshape(3, 3)
    d_cam = cam_xmat.T @ (hal.data.xpos[tgt_id] - hal.data.cam_xpos[cam_id])
    # MuJoCo camera axes: +x right, +y up, +z back (optical forward is -z).
    left = -float(d_cam[0])
    up = float(d_cam[1])
    fwd = -float(d_cam[2])
    az = math.atan2(left, fwd)
    # Behind the camera (fwd <= 0) use the lateral range so el stays bounded instead of flipping.
    el = math.atan2(up, fwd if fwd > 0.0 else math.hypot(fwd, left))

    trunk_xmat = hal.data.xmat[hal.trunk_id].reshape(3, 3)
    d_trunk = trunk_xmat.T @ (hal.data.xpos[tgt_id] - hal.data.xpos[hal.trunk_id])
    raw_audio_az = math.atan2(float(d_trunk[1]), float(d_trunk[0]))
    if rng is not None:
        raw_audio_az += float(rng.normal(0.0, _AUDIO_NOISE_STD_RAD))
    audio_az = round(raw_audio_az / _AUDIO_BIN_RAD) * _AUDIO_BIN_RAD
    return Bearing(az=az, el=el, audio_az=audio_az)


class FrameSource:
    """Offscreen MuJoCo RGB renderer on head_cam with graceful headless fallback."""

    def __init__(
        self,
        model: mujoco.MjModel,
        height: int = 120,
        width: int = 160,
        camera: str = CAM_NAME,
    ) -> None:
        if height <= 0 or width <= 0:
            raise ValueError(f"Frame dimensions must be > 0, got {height}x{width}")
        self.height = int(height)
        self.width = int(width)
        self.camera = camera
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
            raise ValueError(f"Camera {camera!r} not found in model")
        self._renderer: mujoco.Renderer | None = None
        with contextlib.suppress(Exception):
            self._renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self.available = self._renderer is not None

    def render(self, data: mujoco.MjData) -> np.ndarray | None:
        """Render RGB uint8 (H, W, 3) frame from head_cam, or None if GL is unavailable."""
        if self._renderer is None:
            return None
        try:
            self._renderer.update_scene(data, camera=self.camera)
            return np.asarray(self._renderer.render(), dtype=np.uint8).copy()
        except Exception:
            self.available = False
            return None

    def close(self) -> None:
        """Release the offscreen GL renderer."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.available = False


def detect_centroid(rgb: np.ndarray) -> tuple[float, float] | None:
    """Return normalized (u, v) in [-1, 1] (+u right, +v down) of red target pixels, or None."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}")
    height, width = arr.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("Image must have non-zero height and width")
    r, g, b = np.moveaxis(arr[:, :, :3].astype(np.float32), 2, 0)
    mask = (r >= 120.0) & (r > 1.8 * g) & (r > 1.8 * b)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    u = float(((xs.mean() + 0.5) / width) * 2.0 - 1.0)
    v = float(((ys.mean() + 0.5) / height) * 2.0 - 1.0)
    return (max(-1.0, min(1.0, u)), max(-1.0, min(1.0, v)))


def pixel_to_bearing(
    u: float, v: float, fovy_deg: float, width: int, height: int
) -> tuple[float, float]:
    """Convert normalized pixel (u right, v down) to pinhole (az left, el up) in radians."""
    u, v = require_real(u, "u"), require_real(v, "v")
    fovy = require_real(fovy_deg, "fovy_deg", gt=0.0)
    if fovy >= 180.0:
        raise ValueError(f"fovy_deg must be in (0, 180): {fovy_deg!r}")
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be > 0: {width}x{height}")
    tan_hy = math.tan(math.radians(fovy) * 0.5)
    tan_hx = tan_hy * (float(width) / float(height))
    return (math.atan2(-u * tan_hx, 1.0), math.atan2(-v * tan_hy, 1.0))


# One (offset rad, amplitude rad, frequency Hz) triple per joint, evaluated as
# offset + amplitude * sin(2*pi*f*t); bounded (<=0.5 rad, <=1.0 Hz). Joint order is
# HEAD_AND_ANTENNA_JOINTS: neck_pitch, head_pitch, head_yaw / head_roll, left, right antenna.
_EXPRESSION_TABLE: dict[str, tuple[tuple[float, float, float], ...]] = {
    "idle": (
        (0.0, 0.05, 0.25), (0.0, -0.05, 0.25), (0.0, 0.10, 0.20),
        (0.0, 0.0, 0.0), (0.0, 0.12, 0.30), (0.0, 0.12, 0.30),
    ),
    "curious": (
        (0.12, 0.0, 0.0), (0.0, 0.08, 0.40), (0.0, 0.25, 0.35),
        (0.22, 0.0, 0.0), (0.35, 0.10, 0.60), (-0.20, 0.10, 0.60),
    ),
    "happy": (
        (0.0, 0.15, 0.75), (0.0, 0.18, 0.75), (0.0, 0.15, 0.45),
        (0.0, 0.12, 0.75), (0.0, 0.40, 0.90), (0.0, -0.40, 0.90),
    ),
    "alert": (
        (0.25, 0.0, 0.0), (0.15, 0.0, 0.0), (0.0, 0.30, 0.50),
        (0.0, 0.0, 0.0), (0.35, 0.08, 0.80), (0.35, 0.08, 0.80),
    ),
    "listening": (
        (0.10, 0.0, 0.0), (0.10, 0.0, 0.0), (0.18, 0.0, 0.0),
        (-0.18, 0.0, 0.0), (0.20, 0.12, 0.50), (0.20, -0.12, 0.50),
    ),
}
EXPRESSIONS: tuple[str, ...] = tuple(_EXPRESSION_TABLE)


class ExpressionPlayer:
    """Smoothly blended expression generator clamped to HAL joint limits."""

    def __init__(
        self,
        limits: Mapping[str, tuple[float, float]],
        blend_s: float = 0.5,
    ) -> None:
        missing = [j for j in HEAD_AND_ANTENNA_JOINTS if j not in limits]
        if missing:
            raise ValueError(f"limits missing head/antenna joints: {missing}")
        self.blend_s = require_real(blend_s, "blend_s", lo=0.0)
        self.limits: dict[str, tuple[float, float]] = {
            j: (float(limits[j][0]), float(limits[j][1])) for j in HEAD_AND_ANTENNA_JOINTS
        }
        self._current = "idle"
        self._switch_t = 0.0
        self._from_pose: dict[str, float] = self._eval_clamped("idle", 0.0)

    @classmethod
    def for_hal(cls, hal: SimHAL, blend_s: float = 0.5) -> ExpressionPlayer:
        """Build a player clamped to `hal`'s head and antenna joint limits."""
        return cls({j: hal.joint_limits(j) for j in HEAD_AND_ANTENNA_JOINTS}, blend_s)

    def _eval_clamped(self, name: str, t: float) -> dict[str, float]:
        rows = zip(HEAD_AND_ANTENNA_JOINTS, _EXPRESSION_TABLE[name], strict=True)
        return {
            j: clamp(off + amp * math.sin(_TAU * freq * t), self.limits[j])
            for j, (off, amp, freq) in rows
        }

    @property
    def current(self) -> str:
        """Currently active expression name."""
        return self._current

    def set_expression(self, name: str, now_s: float = 0.0) -> None:
        """Switch to a named expression, starting a smoothstep blend from current pose."""
        if name not in _EXPRESSION_TABLE:
            raise ValueError(f"Unknown expression {name!r}; expected one of {EXPRESSIONS}")
        now_s = require_real(now_s, "now_s")
        if name == self._current:
            return
        self._from_pose = self.targets(now_s)
        self._current = name
        self._switch_t = now_s

    def targets(self, t: float) -> dict[str, float]:
        """Return clamped logical targets for HEAD_AND_ANTENNA_JOINTS at time t."""
        goal = self._eval_clamped(self._current, t)
        if self.blend_s == 0.0 or t >= self._switch_t + self.blend_s:
            return goal
        s = max(0.0, min(1.0, (t - self._switch_t) / self.blend_s))
        w = s * s * (3.0 - 2.0 * s)
        return {
            j: clamp((1.0 - w) * self._from_pose[j] + w * goal[j], self.limits[j])
            for j in HEAD_AND_ANTENNA_JOINTS
        }

    def controller(self) -> Controller:
        """Return a rollout Controller overriding head+antenna joints on standing targets."""

        def _ctrl(targets: dict[str, float], obs: Obs, _dt: float) -> dict[str, float]:
            return {**targets, **self.targets(obs.t)}

        return _ctrl
