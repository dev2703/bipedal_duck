"""Sensory head model, camera/bearing perception, and antenna-safe expressions."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import mujoco
import numpy as np

from sim.duck import build_model, zero_pose_rotations
from sim.hal import HEAD_JOINTS, Obs, SimHAL, is_real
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


def _validate_xyz(pos_xyz: Sequence[float]) -> list[float]:
    if len(pos_xyz) != 3 or not all(is_real(v) and math.isfinite(float(v)) for v in pos_xyz):
        raise ValueError(f"Target position must be 3 finite real numbers: {pos_xyz!r}")
    return [float(v) for v in pos_xyz]


def build_head_model(
    *,
    mg90s_est: bool = True,
    trunk_delta_kg: float = 0.0,
    head_delta_kg: float = 0.0,
) -> mujoco.MjModel:
    """Build Mode B model with head_cam, gaze_target mocap sphere, and optional MG90S est."""

    def _hook(spec: mujoco.MjSpec) -> None:
        rot = zero_pose_rotations(spec, ["head_assembly"])["head_assembly"]
        head_body = next((b for b in spec.bodies if b.name == "head_assembly"), None)
        if head_body is None:
            raise ValueError("Missing head_assembly body in MJCF spec")

        pos_local = (rot.T @ np.array(CAM_POS_WORLD, dtype=float)).tolist()
        x_cam_local = rot.T @ np.array([0.0, -1.0, 0.0], dtype=float)
        y_cam_local = rot.T @ np.array([0.0, 0.0, 1.0], dtype=float)
        cam = head_body.add_camera(name=CAM_NAME, pos=pos_local)
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        cam.alt.xyaxes = np.concatenate([x_cam_local, y_cam_local]).tolist()

        target = spec.worldbody.add_body(
            name=TARGET_BODY,
            mocap=True,
            pos=list(DEFAULT_TARGET_XYZ),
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

    return build_model("position", trunk_delta_kg, head_delta_kg, spec_hook=_hook)


def set_target(hal: SimHAL, pos_xyz: tuple[float, float, float]) -> None:
    """Move the non-colliding mocap gaze target sphere and refresh kinematics."""
    coords = _validate_xyz(pos_xyz)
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

    d_world = hal.data.xpos[tgt_id] - hal.data.cam_xpos[cam_id]
    cam_xmat = hal.data.cam_xmat[cam_id].reshape(3, 3)
    d_cam = cam_xmat.T @ d_world
    # MuJoCo camera axes: +x right, +y up, +z back (optical forward is -z).
    left = -float(d_cam[0])
    up = float(d_cam[1])
    fwd = -float(d_cam[2])
    az = math.atan2(left, fwd)
    # Behind the camera (fwd <= 0) use the lateral range so el stays bounded instead of flipping.
    el = math.atan2(up, fwd if fwd > 0.0 else math.hypot(fwd, left))

    d_trunk_world = hal.data.xpos[tgt_id] - hal.data.xpos[hal.trunk_id]
    trunk_xmat = hal.data.xmat[hal.trunk_id].reshape(3, 3)
    d_trunk = trunk_xmat.T @ d_trunk_world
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
        self.available = False
        try:
            self._renderer = mujoco.Renderer(model, height=self.height, width=self.width)
            self.available = True
        except Exception:
            self._renderer = None
            self.available = False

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
    r = arr[:, :, 0].astype(np.float32)
    g = arr[:, :, 1].astype(np.float32)
    b = arr[:, :, 2].astype(np.float32)
    mask = (r >= 120.0) & (r > 1.8 * g) & (r > 1.8 * b)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    u = float(((xs.mean() + 0.5) / width) * 2.0 - 1.0)
    v = float(((ys.mean() + 0.5) / height) * 2.0 - 1.0)
    return (max(-1.0, min(1.0, u)), max(-1.0, min(1.0, v)))


def pixel_to_bearing(
    u: float,
    v: float,
    fovy_deg: float,
    width: int,
    height: int,
) -> tuple[float, float]:
    """Convert normalized pixel (u right, v down) to pinhole (az left, el up) in radians."""
    if not (is_real(u) and is_real(v) and math.isfinite(u) and math.isfinite(v)):
        raise ValueError(f"Normalized coordinates must be finite reals: ({u!r}, {v!r})")
    if not (is_real(fovy_deg) and 0.0 < float(fovy_deg) < 180.0):
        raise ValueError(f"fovy_deg must be in (0, 180): {fovy_deg!r}")
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be > 0: {width}x{height}")
    tan_hy = math.tan(math.radians(float(fovy_deg)) * 0.5)
    tan_hx = tan_hy * (float(width) / float(height))
    az = math.atan2(-float(u) * tan_hx, 1.0)
    el = math.atan2(-float(v) * tan_hy, 1.0)
    return (az, el)


_EXPRESSION_FNS: dict[str, Callable[[float], dict[str, float]]] = {
    "idle": lambda t: {
        "neck_pitch": 0.05 * math.sin(_TAU * 0.25 * t),
        "head_pitch": -0.05 * math.sin(_TAU * 0.25 * t),
        "head_yaw": 0.10 * math.sin(_TAU * 0.20 * t),
        "head_roll": 0.0,
        "left_antenna": 0.12 * math.sin(_TAU * 0.30 * t),
        "right_antenna": 0.12 * math.sin(_TAU * 0.30 * t),
    },
    "curious": lambda t: {
        "neck_pitch": 0.12,
        "head_pitch": 0.08 * math.sin(_TAU * 0.40 * t),
        "head_yaw": 0.25 * math.sin(_TAU * 0.35 * t),
        "head_roll": 0.22,
        "left_antenna": 0.35 + 0.10 * math.sin(_TAU * 0.60 * t),
        "right_antenna": -0.20 + 0.10 * math.sin(_TAU * 0.60 * t),
    },
    "happy": lambda t: {
        "neck_pitch": 0.15 * math.sin(_TAU * 0.75 * t),
        "head_pitch": 0.18 * math.sin(_TAU * 0.75 * t),
        "head_yaw": 0.15 * math.sin(_TAU * 0.45 * t),
        "head_roll": 0.12 * math.sin(_TAU * 0.75 * t),
        "left_antenna": 0.40 * math.sin(_TAU * 0.90 * t),
        "right_antenna": -0.40 * math.sin(_TAU * 0.90 * t),
    },
    "alert": lambda t: {
        "neck_pitch": 0.25,
        "head_pitch": 0.15,
        "head_yaw": 0.30 * math.sin(_TAU * 0.50 * t),
        "head_roll": 0.0,
        "left_antenna": 0.35 + 0.08 * math.sin(_TAU * 0.80 * t),
        "right_antenna": 0.35 + 0.08 * math.sin(_TAU * 0.80 * t),
    },
    "listening": lambda t: {
        "neck_pitch": 0.10,
        "head_pitch": 0.10,
        "head_yaw": 0.18,
        "head_roll": -0.18,
        "left_antenna": 0.20 + 0.12 * math.sin(_TAU * 0.50 * t),
        "right_antenna": 0.20 - 0.12 * math.sin(_TAU * 0.50 * t),
    },
}
EXPRESSIONS: tuple[str, ...] = tuple(_EXPRESSION_FNS)  # bounded (<=0.5 rad, <=1.0 Hz) generators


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
        if not (is_real(blend_s) and math.isfinite(blend_s) and blend_s >= 0.0):
            raise ValueError(f"blend_s must be finite and >= 0: {blend_s!r}")
        self.limits: dict[str, tuple[float, float]] = {
            j: (float(limits[j][0]), float(limits[j][1])) for j in HEAD_AND_ANTENNA_JOINTS
        }
        self.blend_s = float(blend_s)
        self._current = "idle"
        self._switch_t = 0.0
        self._from_pose: dict[str, float] = self._eval_clamped("idle", 0.0)

    @classmethod
    def for_hal(cls, hal: SimHAL, blend_s: float = 0.5) -> ExpressionPlayer:
        """Build a player clamped to `hal`'s head and antenna joint limits."""
        return cls({j: hal.joint_limits(j) for j in HEAD_AND_ANTENNA_JOINTS}, blend_s)

    def _eval_clamped(self, name: str, t: float) -> dict[str, float]:
        raw = _EXPRESSION_FNS[name](t)
        return {j: clamp(raw[j], self.limits[j]) for j in HEAD_AND_ANTENNA_JOINTS}

    @property
    def current(self) -> str:
        """Currently active expression name."""
        return self._current

    def set_expression(self, name: str, now_s: float = 0.0) -> None:
        """Switch to a named expression, starting a smoothstep blend from current pose."""
        if name not in _EXPRESSION_FNS:
            raise ValueError(f"Unknown expression {name!r}; expected one of {EXPRESSIONS}")
        if not (is_real(now_s) and math.isfinite(now_s)):
            raise ValueError(f"now_s must be finite: {now_s!r}")
        if name == self._current:
            return
        self._from_pose = self.targets(float(now_s))
        self._current = name
        self._switch_t = float(now_s)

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
