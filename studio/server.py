# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only web studio: one sim owner (`StudioSim`) plus a tiny HTTP front end.

Threading model: all MuJoCo state (and the GL context inside `FrameSource`) is touched only
under `StudioSim._lock` on the thread that built the sim (`__init__`, `tick`, and owner-thread
`apply_command` may render; HTTP handler threads only read cached state/frames and validate/enqueue
commands). The 640x360 studio viewport is re-rendered at 10 Hz and after any visual command,
PNG-encoded lazily outside the lock; weights for the `policy` mode are loaded in pure NumPy
(no onnxruntime).
"""

import contextlib
import json
import math
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mujoco
import numpy as np

from rl.eval_sim2sim import STRESS_PUSH_S
from rl.policy import NumpyPolicy
from rl.spec import (
    ACTION_DIM,
    COMMANDS,
    apply_residual,
    base_targets,
    build_obs,
    make_reference_gaits,
)
from runtime.loop import gaits_from_manifest
from sim.duck import standing_targets
from sim.hal import HEAD_JOINTS, JOINTS, RAMP_S, SimHAL, require_real, require_vec
from sim.head_act import GazeAgent, decim_steps, head_cmd_dict
from sim.head_ai import (
    EXPRESSIONS,
    HEAD_AND_ANTENNA_JOINTS,
    ExpressionPlayer,
    FrameSource,
    build_head_model,
    clamp,
    set_target,
    target_bearing,
)
from sim.lqr import settle
from sim.png import encode_png
from sim.rollout import PUSH_N, Push, is_fallen, max_pct, push_at
from sim.scene_pbr import PRESETS, apply_pbr_scene, configure_scene_flags, set_lighting

MODES: tuple[str, ...] = ("expression", "manual", "gaze", "policy")
DEFAULT_POLICY_WEIGHTS = Path(__file__).resolve().parents[1] / "rl/artifacts/policy_weights.json"
# (azimuth deg, elevation deg, distance m); None keeps the orbit values and renders from head_cam.
CAMERA_PRESETS: dict[str, tuple[float, float, float] | None] = {
    "hero": (135.0, -18.0, 0.85),
    "side": (90.0, -12.0, 0.85),
    "front": (180.0, -12.0, 0.85),
    "top": (135.0, -80.0, 1.05),
    "head_cam": None,
}
CAMERA_KEYS = ("azimuth", "elevation", "distance")
OVERLAY_KEYS = ("shadows", "reflections", "contacts")
PUSH_DIRECTIONS: dict[str, tuple[float, float]] = {
    "+x": (PUSH_N, 0.0),
    "-x": (-PUSH_N, 0.0),
    "+y": (0.0, PUSH_N),
    "-y": (0.0, -PUSH_N),
}
VIEWPORT_WIDTH, VIEWPORT_HEIGHT = 640, 360
VIEWPORT_DECIM = 5  # viewport every 5 control ticks = 10 Hz at 50 Hz control
MAX_BODY_BYTES = 4096
GAZE_LIMIT_M = 3.0
TORQUE_WINDOW = 500  # post-ramp physics steps (1 s at dt = 2 ms) for live peak/RMS telemetry
_VISUAL_KEYS = frozenset({"mode", "camera", "camera_preset", "lighting", "overlays"})
INDEX_HTML = Path(__file__).with_name("index.html")
REQUEST_TIMEOUT_S = 5.0  # per-connection socket timeout (a truncated body must not pin a thread)
_LOCAL_HOST = re.compile(r"(localhost|127\.0\.0\.1|\[::1\])(:\d+)?", re.IGNORECASE)
_COMMAND_KEYS = frozenset(
    {
        *("mode", "expression", "paused", "estop", "reset_estop", "head_targets", "gaze_target"),
        *("walk", "push", "reset", "camera", "camera_preset", "lighting", "overlays"),
    }
)


class StudioSim:
    """Head-and-policy sim driven by expressions, sliders, gaze, or a residual RL policy."""

    def __init__(
        self,
        *,
        render: bool = True,
        preset: str = "omniverse",
        policy_path: Path | str | None = DEFAULT_POLICY_WEIGHTS,
    ) -> None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {tuple(PRESETS)}")
        model = build_head_model(mg90s_est=True, spec_hook=lambda s: apply_pbr_scene(s, preset))
        self.hal = SimHAL(model)
        self.source = FrameSource(model) if render else None
        self._lock = threading.RLock()
        self._owner = threading.get_ident()  # only this thread may touch GL
        self._head_id = self.hal.model.body("head_assembly").id
        self._limits = {j: self.hal.joint_limits(j) for j in HEAD_AND_ANTENNA_JOINTS}
        self.player = ExpressionPlayer.for_hal(self.hal)
        self._gaze = GazeAgent(self._limits)
        self.mode = "expression"
        self.expression = "idle"
        self.player.set_expression(self.expression, 0.0)
        self.paused = False
        self.estop_latched = False
        self.head_targets = dict.fromkeys(HEAD_JOINTS, 0.0)
        self.gaze_target = (0.5, 0.0, 0.25)
        set_target(self.hal, self.gaze_target)
        self.tick_steps = decim_steps(self.hal)  # one CONTROL_HZ period
        self._head_cmd: dict[str, float] = dict.fromkeys(HEAD_AND_ANTENNA_JOINTS, 0.0)
        self._obs = self.hal.read_obs()
        self._torque = np.zeros((TORQUE_WINDOW, len(JOINTS)))  # |N.m|, only once t >= RAMP_S
        self._k = 0
        self._n_torque = 0
        self._png: bytes | None = None
        self._bearing = target_bearing(self.hal)

        self.lighting = preset
        self.camera_preset = "hero"
        self.camera = dict(zip(CAMERA_KEYS, CAMERA_PRESETS["hero"], strict=True))
        self.overlays = {"shadows": True, "reflections": True, "contacts": False}
        self.walk = False
        self.fell = False
        self._pushes: list[Push] = []
        self._policy = None
        if policy_path is not None and Path(policy_path).is_file():
            self._policy = NumpyPolicy(policy_path)
            self._gaits = gaits_from_manifest(self._policy.manifest) or make_reference_gaits(model)
        crouch = settle(model, "position")  # cached crouch that `policy` mode starts from
        size = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION)
        self._settled_state = np.empty(size)
        mujoco.mj_getState(
            model, crouch.data, self._settled_state, mujoco.mjtState.mjSTATE_INTEGRATION
        )
        self._settled_ctrl = crouch.data.ctrl.copy()
        self._policy_t0 = 0.0
        self._from_crouch = False
        self._prev_a = np.zeros(ACTION_DIM)
        self._policy_targets: dict[str, float] | None = None

        self._viewport = None
        self._cam = mujoco.MjvCamera()
        self._opt = mujoco.MjvOption()
        self._viewport_rgb: np.ndarray | None = None
        self._viewport_seq = 0
        self._viewport_dirty = True
        self._viewport_png_seq = 0
        self._viewport_png_bytes: bytes | None = None
        if render:
            try:
                self._viewport = mujoco.Renderer(model, VIEWPORT_HEIGHT, VIEWPORT_WIDTH)
            except (mujoco.FatalError, RuntimeError, OSError) as exc:
                print(f"warning: studio viewport unavailable ({exc!r})", file=sys.stderr)
        self._refresh()
        self._render_viewport()

    @property
    def camera_available(self) -> bool:
        return self.source is not None and self.source.available

    @property
    def viewport_available(self) -> bool:
        return self._viewport is not None

    def close(self) -> None:
        with self._lock:
            if self.source is not None:
                self.source.close()
            if self._viewport is not None:
                self._viewport.close()
                self._viewport = None

    def _refresh(self) -> None:
        self._bearing = target_bearing(self.hal)
        if self.camera_available and (rgb := self.source.render(self.hal.data)) is not None:
            self._png = encode_png(rgb)

    def _render_viewport(self) -> None:
        """Render the studio viewport into the raw-RGB cache (GL: call from the owner thread)."""
        self._viewport_dirty = False
        if self._viewport is None:
            return
        data = self.hal.data
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._cam.lookat[:] = data.xpos[self.hal.trunk_id]
        for key, value in self.camera.items():
            setattr(self._cam, key, value)
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = self.overlays["contacts"]
        self._opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = self.overlays["contacts"]
        try:
            self._viewport.update_scene(
                data,
                camera="head_cam" if self.camera_preset == "head_cam" else self._cam,
                scene_option=self._opt,
            )
            configure_scene_flags(
                self._viewport.scene,
                shadows=self.overlays["shadows"],
                reflections=self.overlays["reflections"],
            )
            self._viewport_rgb = np.asarray(self._viewport.render(), dtype=np.uint8).copy()
        except (mujoco.FatalError, RuntimeError, OSError) as exc:  # GL lost: degrade to 503
            print(f"warning: studio viewport disabled ({exc!r})", file=sys.stderr)
            if threading.get_ident() == self._owner:
                with contextlib.suppress(Exception):
                    self._viewport.close()
            self._viewport = None
            return
        self._viewport_seq += 1

    def _head_command(self) -> dict[str, float]:
        if self.mode == "expression":
            full = self.player.targets(self._obs.t)
            return {j: full[j] for j in HEAD_AND_ANTENNA_JOINTS}
        if self.mode == "manual":
            return {**dict.fromkeys(HEAD_AND_ANTENNA_JOINTS, 0.0), **self.head_targets}
        current = np.array([self._obs.qpos[self.hal.index[j]] for j in HEAD_JOINTS])
        return head_cmd_dict(self._gaze(target_bearing(self.hal), current))

    def _policy_targets_now(self) -> dict[str, float]:
        """One 50 Hz policy decision: gait base targets plus the residual action (head at zero)."""
        cmd = COMMANDS["walk" if self.walk else "stand"]
        t_rel = max(0.0, self._obs.t - self._policy_t0)
        action = np.clip(self._policy.act(build_obs(self._obs, self._prev_a, t_rel, cmd)), -1, 1)
        self._prev_a[:] = action
        return apply_residual(base_targets(t_rel, cmd, self._gaits), action)

    def tick(self, n: int = 1) -> None:
        """Advance `n` physics steps synchronously, then refresh bearing and camera frames.

        No-op while paused or E-stop latched (physics is frozen, not driven to neutral). A fall
        latches `fell` but physics keeps running; `reset` or re-entering `policy` clears it.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("tick(n) requires a positive integer")
        with self._lock:
            if self.paused or self.estop_latched:
                self._refresh()
                if self._viewport_dirty:
                    self._render_viewport()
                return
            decim = self.tick_steps
            period = decim * VIEWPORT_DECIM
            k0 = self._k
            for _ in range(n):
                if self._k % decim == 0:
                    if self.mode == "policy":
                        self._policy_targets = self._policy_targets_now()
                    else:
                        self._head_cmd = self._head_command()
                targets = (
                    self._policy_targets
                    if self.mode == "policy"
                    else standing_targets(
                        RAMP_S if self._from_crouch else self._obs.t, self._head_cmd
                    )
                )
                self._obs = self.hal.step(targets, push_xy=push_at(self._obs.t, self._pushes))
                self.fell |= is_fallen(self._obs.root_z, self._obs.trunk_up_z)
                if self._from_crouch or self._obs.t >= RAMP_S:
                    self._torque[self._n_torque % TORQUE_WINDOW] = np.abs(self._obs.torque)
                    self._n_torque += 1
                self._k += 1
            self._refresh()
            if self._viewport_dirty or self._k // period > k0 // period:
                self._render_viewport()

    def snapshot(self) -> dict:
        """Return a JSON-ready copy of the live state."""
        with self._lock:
            window = self._torque[: min(self._n_torque, TORQUE_WINDOW)]
            peak = max_pct(window.max(axis=0))[0] if len(window) else 0.0
            rms = max_pct(np.sqrt((window**2).mean(axis=0)))[0] if len(window) else 0.0
            return {
                "t": float(self._obs.t),
                "mode": self.mode,
                "expression": self.expression,
                "paused": self.paused,
                "estop_latched": self.estop_latched,
                "root_z": float(self._obs.root_z),
                "peak_pct": peak,
                "rms_pct": rms,
                "qpos": {j: float(q) for j, q in zip(JOINTS, self._obs.qpos, strict=True)},
                "target_xyz": list(self.gaze_target),
                "bearing": {
                    k: float(v) for k, v in zip(self._bearing._fields, self._bearing, strict=True)
                },
                "camera_available": self.camera_available,
            }

    def frame_png(self) -> bytes | None:
        with self._lock:
            return self._png if self.camera_available else None

    def viewport_png(self) -> bytes | None:
        """Latest studio viewport as PNG; encoded outside the lock and cached per frame."""
        with self._lock:
            seq, rgb = self._viewport_seq, self._viewport_rgb
            if rgb is None or not self.viewport_available:
                return None
            if seq == self._viewport_png_seq:
                return self._viewport_png_bytes
        png = encode_png(rgb)
        with self._lock:
            if seq > self._viewport_png_seq:
                self._viewport_png_seq, self._viewport_png_bytes = seq, png
        return png

    def view_state(self) -> dict:
        """Viewer/policy settings (kept out of `snapshot`, whose key set is a stable contract)."""
        with self._lock:
            return {
                "camera": dict(self.camera),
                "camera_preset": self.camera_preset,
                "lighting": self.lighting,
                "overlays": dict(self.overlays),
                "walk": self.walk,
                "policy_loaded": self._policy is not None,
                "fell": self.fell,
                "viewport_available": self.viewport_available,
            }

    def _parse(self, payload: object) -> dict:
        """Validate a command completely before anything is applied (all-or-nothing)."""
        if not isinstance(payload, dict):
            raise ValueError("Command must be a JSON object")
        if unknown := payload.keys() - _COMMAND_KEYS:
            raise ValueError(f"Unknown command key(s): {sorted(unknown)}")
        out: dict = {}
        for key, allowed in (("mode", MODES), ("expression", EXPRESSIONS)):
            if key in payload:
                if payload[key] not in allowed:
                    raise ValueError(f"Unknown {key}; expected one of {allowed}")
                out[key] = payload[key]
        for key in ("paused", "estop", "reset_estop"):
            if key in payload:
                if not isinstance(payload[key], bool):
                    raise ValueError(f"{key} must be a boolean")
                out[key] = payload[key]
        if out.get("estop") and out.get("reset_estop"):
            raise ValueError("estop and reset_estop are mutually exclusive")
        if "head_targets" in payload:
            raw = payload["head_targets"]
            if not isinstance(raw, dict) or raw.keys() - set(HEAD_JOINTS):
                raise ValueError(f"head_targets must be an object keyed by {HEAD_JOINTS}")
            out["head_targets"] = {
                j: clamp(require_real(v, j), self._limits[j]) for j, v in raw.items()
            }
        if "gaze_target" in payload:
            xyz = tuple(require_vec(payload["gaze_target"], 3, "gaze_target").tolist())
            if any(abs(v) > GAZE_LIMIT_M for v in xyz):
                raise ValueError(f"gaze_target coordinates must lie within +-{GAZE_LIMIT_M} m")
            out["gaze_target"] = xyz
        for key in ("walk", "reset"):
            if key in payload:
                if not isinstance(payload[key], bool):
                    raise ValueError(f"{key} must be a boolean")
                out[key] = payload[key]
        for key, allowed in (
            ("push", PUSH_DIRECTIONS),
            ("camera_preset", CAMERA_PRESETS),
            ("lighting", PRESETS),
        ):
            if key in payload:
                if not isinstance(payload[key], str) or payload[key] not in allowed:
                    raise ValueError(f"Unknown {key}; expected one of {tuple(allowed)}")
                out[key] = payload[key]
        if "camera" in payload:
            raw = payload["camera"]
            if not isinstance(raw, dict) or raw.keys() - set(CAMERA_KEYS):
                raise ValueError(f"camera must be an object keyed by {CAMERA_KEYS}")
            bounds = {"azimuth": {}, "elevation": {"lo": -89.0, "hi": -1.0}}
            bounds["distance"] = {"lo": 0.2, "hi": 3.0}
            out["camera"] = {k: require_real(v, k, **bounds[k]) for k, v in raw.items()}
            if out.get("camera_preset") == "head_cam":
                raise ValueError("camera cannot be combined with camera_preset head_cam")
        if "overlays" in payload:
            raw = payload["overlays"]
            if not isinstance(raw, dict) or raw.keys() - set(OVERLAY_KEYS):
                raise ValueError(f"overlays must be an object keyed by {OVERLAY_KEYS}")
            if not all(isinstance(v, bool) for v in raw.values()):
                raise ValueError("overlay values must be booleans")
            out["overlays"] = dict(raw)
        if out.get("mode") == "policy" and self.mode != "policy" and self._policy is None:
            raise ValueError("policy weights not found; run make rl_train")
        return out

    def apply_command(self, payload: dict) -> dict:
        """Validate then apply one command; raises ValueError (HTTP 400) on any bad input."""
        cmd = self._parse(payload)
        with self._lock:
            if cmd.get("reset_estop"):
                self.estop_latched = False
            if cmd.get("estop"):
                self.estop_latched = True
            if "mode" in cmd:
                if cmd["mode"] == "gaze" and self.mode != "gaze":
                    self._gaze = GazeAgent(self._limits)  # drop stale prev_az history
                entering_policy = cmd["mode"] == "policy" and self.mode != "policy"
                self.mode = cmd["mode"]
                if entering_policy:
                    self._restore(policy=True, zero_time=False)
            if "expression" in cmd:
                self.expression = cmd["expression"]
                self.player.set_expression(self.expression, self._obs.t)
            if "head_targets" in cmd:
                self.head_targets.update(cmd["head_targets"])
            if "gaze_target" in cmd:
                self.gaze_target = cmd["gaze_target"]
                set_target(self.hal, self.gaze_target)
                self._bearing = target_bearing(self.hal)
            if "paused" in cmd:
                self.paused = cmd["paused"]
            if "walk" in cmd:
                if cmd["walk"] != self.walk:
                    self._policy_t0 = self._obs.t
                self.walk = cmd["walk"]
            if "push" in cmd:
                t = self._obs.t
                self._pushes = [p for p in self._pushes if t < p.start_s + p.duration_s]
                self._pushes.append(Push(t, STRESS_PUSH_S, PUSH_DIRECTIONS[cmd["push"]]))
            if cmd.get("reset"):
                self._restore(policy=self.mode == "policy", zero_time=True)
            if "lighting" in cmd:
                set_lighting(self.hal.model, cmd["lighting"])
                self.lighting = cmd["lighting"]
            if "camera_preset" in cmd:
                self.camera_preset = cmd["camera_preset"]
                if (values := CAMERA_PRESETS[self.camera_preset]) is not None:
                    self.camera = dict(zip(CAMERA_KEYS, values, strict=True))
            if "camera" in cmd:
                self.camera.update(cmd["camera"])
                if self.camera_preset == "head_cam":
                    self.camera_preset = "hero"  # dragging the orbit leaves the head camera
            if "overlays" in cmd:
                self.overlays.update(cmd["overlays"])
            if (cmd.keys() & _VISUAL_KEYS) or cmd.get("reset"):
                self._viewport_dirty = True
                if threading.get_ident() == self._owner:
                    self._render_viewport()
        return self.snapshot()

    def _restore(self, *, policy: bool, zero_time: bool) -> None:
        """Restart a run: the cached crouch (`policy`) or the initial pose, with fresh state."""
        hal, data = self.hal, self.hal.data
        if policy:
            mujoco.mj_setState(
                hal.model, data, self._settled_state, mujoco.mjtState.mjSTATE_INTEGRATION
            )
            data.ctrl[:] = self._settled_ctrl
            if zero_time:
                data.time = 0.0
        else:
            mujoco.mj_resetData(hal.model, data)
        mujoco.mj_forward(hal.model, data)
        self._k = self._n_torque = 0
        self._torque.fill(0.0)
        self._from_crouch = bool(policy)
        self._policy_t0 = float(data.time)
        self._prev_a.fill(0.0)
        self._policy_targets = None
        self._pushes.clear()
        self.fell = False
        self.player = ExpressionPlayer.for_hal(hal)
        self.player.set_expression(self.expression, float(data.time))
        self._gaze = GazeAgent(self._limits)
        set_target(hal, self.gaze_target)
        self._obs = hal.read_obs()
        self._bearing = target_bearing(hal)

    def render_svg(self) -> str:
        """Top and side diagram of head pose, gaze ray, target and telemetry (needs no GL)."""
        scale, ground = 120.0, 270.0
        with self._lock:
            head = self.hal.data.xpos[self._head_id].copy()
            fwd = -self.hal.data.xmat[self._head_id].reshape(3, 3)[:, 2]
            tgt = np.array(self.gaze_target)
            state = self.snapshot()
        q = state["qpos"]
        b = state["bearing"]

        def panel(ox: float, h0: float, title: str, proj) -> str:
            def px(p: np.ndarray) -> tuple[float, float]:
                h, v = proj(p)
                return ox + h0 + h * scale, ground - v * scale

            (hx, hy), (tx, ty), (fx, fy) = px(head), px(tgt), px(head + 0.4 * fwd)
            box = f'x="{ox}" y="20" width="300" height="270"'
            start = f'x1="{hx:.1f}" y1="{hy:.1f}"'
            return (
                f'<g><clipPath id="c{int(ox)}"><rect {box}/></clipPath>'
                f'<rect {box} fill="#ffffff" stroke="#cbd5e1"/>'
                f'<text x="{ox + 8}" y="36" font-size="12">{title}</text>'
                f'<g clip-path="url(#c{int(ox)})">'
                f'<line {start} x2="{tx:.1f}" y2="{ty:.1f}" stroke="#dc2626" '
                f'stroke-dasharray="4 3"/>'
                f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="6" fill="#dc2626"/>'
                f'<line {start} x2="{fx:.1f}" y2="{fy:.1f}" stroke="#2563eb" stroke-width="3"/>'
                f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="6" fill="#d97706"/></g></g>'
            )

        top = panel(10, 150, "Top view (forward = up, left = left)", lambda p: (-p[1], p[0]))
        side = panel(330, 40, "Side view (forward = right)", lambda p: (p[0], p[2]))
        stop = " | E-STOP LATCHED" if state["estop_latched"] else ""
        status = (
            f"mode={state['mode']} expr={state['expression']} t={state['t']:.2f}s "
            f"paused={state['paused']}{stop}"
        )
        telemetry = (
            f"peak {state['peak_pct']:.1f}% rms {state['rms_pct']:.1f}% | bearing az "
            f"{math.degrees(b['az']):+.1f} el {math.degrees(b['el']):+.1f} deg | "
            + " ".join(f"{j}={q[j]:+.2f}" for j in HEAD_JOINTS)
        )
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 340" width="640" '
            'height="340" font-family="sans-serif" fill="#0f172a">'
            '<rect width="640" height="340" fill="#f8fafc"/>'
            f"{top}{side}"
            f'<text x="10" y="312" font-size="12">{status}</text>'
            f'<text x="10" y="330" font-size="11">{telemetry}</text></svg>'
        )


def make_server(sim: StudioSim, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """Build (not start) the HTTP server; `port=0` picks a free port (see `server_address`)."""

    class Handler(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT_S

        def parse_request(self) -> bool:
            """Reject non-local Host headers (DNS rebinding) before any route runs."""
            if not super().parse_request():
                return False
            if not _LOCAL_HOST.fullmatch(self.headers.get("Host", "")):
                self.close_connection = True
                self._json(403, {"error": "Host must be localhost, 127.0.0.1 or [::1]"})
                return False
            return True

        def log_message(self, *_args) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj).encode())

        def _frame_png(self) -> None:
            if (png := sim.frame_png()) is None:
                self._json(503, {"error": "camera unavailable"})
            else:
                self._send(200, png, "image/png")

        def _viewport_png(self) -> None:
            if (png := sim.viewport_png()) is None:
                self._json(503, {"error": "viewport unavailable"})
            else:
                self._send(200, png, "image/png")

        def _svg(self) -> None:
            self._send(200, sim.render_svg().encode(), "image/svg+xml")

        def do_GET(self) -> None:
            routes = {
                "/": lambda: self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8"),
                "/api/state": lambda: self._json(200, sim.snapshot()),
                "/api/frame.png": self._frame_png,
                "/api/view": lambda: self._json(200, sim.view_state()),
                "/api/viewport.png": self._viewport_png,
                "/api/frame.svg": self._svg,
            }
            path = self.path.split("?", 1)[0]
            routes.get(path, lambda: self._json(404, {"error": "not found"}))()

        def do_POST(self) -> None:
            if self.path.split("?", 1)[0] != "/api/command":
                self._json(404, {"error": "not found"})
                return
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != (
                "application/json"
            ):
                self._json(415, {"error": "Content-Type must be application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = -1
            if length < 0:
                self._json(400, {"error": "Content-Length required"})
            elif length > MAX_BODY_BYTES:
                self.rfile.read(min(length, 1 << 20))  # drain so the client sees the 413
                self.close_connection = True
                self._json(413, {"error": f"body exceeds {MAX_BODY_BYTES} bytes"})
            else:
                try:
                    self._json(200, sim.apply_command(json.loads(self.rfile.read(length))))
                except ValueError as exc:  # includes JSONDecodeError / UnicodeDecodeError
                    self._json(400, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)
