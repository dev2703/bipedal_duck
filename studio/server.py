"""Stdlib-only web studio: one sim owner (`StudioSim`) plus a tiny HTTP front end.

Threading model: all MuJoCo state (and the GL context inside `FrameSource`) is touched only
under `StudioSim._lock`. Rendering happens only inside `tick`, so run `tick` on the thread that
built the sim; HTTP handler threads only read cached state/frames and validate/enqueue commands.
"""

import json
import math
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from sim.duck import RAMP_S, standing_targets
from sim.hal import HEAD_JOINTS, JOINTS, SimHAL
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
from sim.rollout import max_pct

MODES: tuple[str, ...] = ("expression", "manual", "gaze")
MAX_BODY_BYTES = 4096
GAZE_LIMIT_M = 3.0
TORQUE_WINDOW = 500  # post-ramp physics steps (1 s at dt = 2 ms) for live peak/RMS telemetry
INDEX_HTML = Path(__file__).with_name("index.html")
_COMMAND_KEYS = frozenset(
    {"mode", "expression", "paused", "estop", "reset_estop", "head_targets", "gaze_target"}
)


def encode_png(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array as a PNG with stdlib `zlib` + `struct` only."""
    img = np.asarray(rgb)
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("encode_png expects an (H, W, 3) uint8 array")
    h, w, _ = img.shape
    rows = np.zeros((h, 1 + 3 * w), dtype=np.uint8)  # filter byte 0 (None) per scanline
    rows[:, 1:] = img.reshape(h, 3 * w)

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + chunk(b"IEND", b"")
    )


def _finite(value: object, name: str) -> float:
    """Return `value` as a finite float; reject bools, strings, NaN/inf and overflow."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite number")
    try:
        out = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def _flag(payload: dict, key: str) -> bool:
    if not isinstance(payload[key], bool):
        raise ValueError(f"{key} must be a boolean")
    return payload[key]


class StudioSim:
    """Head-only sim (standing duck + sensory head) driven by expressions, sliders or gaze."""

    def __init__(self, *, render: bool = True) -> None:
        self.hal = SimHAL(build_head_model(mg90s_est=True))
        self.source = FrameSource(self.hal.model) if render else None
        self._lock = threading.RLock()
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
        self._refresh()

    @property
    def camera_available(self) -> bool:
        return self.source is not None and self.source.available

    def close(self) -> None:
        with self._lock:
            if self.source is not None:
                self.source.close()

    def _refresh(self) -> None:
        self._bearing = target_bearing(self.hal)
        if self.camera_available and (rgb := self.source.render(self.hal.data)) is not None:
            self._png = encode_png(rgb)

    def _head_command(self) -> dict[str, float]:
        if self.mode == "expression":
            full = self.player.targets(self._obs.t)
            return {j: full[j] for j in HEAD_AND_ANTENNA_JOINTS}
        if self.mode == "manual":
            return {**dict.fromkeys(HEAD_AND_ANTENNA_JOINTS, 0.0), **self.head_targets}
        current = np.array([self._obs.qpos[self.hal.index[j]] for j in HEAD_JOINTS])
        return head_cmd_dict(self._gaze(target_bearing(self.hal), current))

    def tick(self, n: int = 1) -> None:
        """Advance `n` physics steps synchronously, then refresh bearing and camera frame.

        No-op while paused or E-stop latched (physics is frozen, not driven to neutral).
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("tick(n) requires a positive integer")
        with self._lock:
            if self.paused or self.estop_latched:
                self._refresh()
                return
            decim = self.tick_steps
            for _ in range(n):
                if self._k % decim == 0:
                    self._head_cmd = self._head_command()
                self._obs = self.hal.step(standing_targets(self._obs.t, self._head_cmd))
                if self._obs.t >= RAMP_S:
                    self._torque[self._n_torque % TORQUE_WINDOW] = np.abs(self._obs.torque)
                    self._n_torque += 1
                self._k += 1
            self._refresh()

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

    def _parse(self, payload: object) -> dict:
        """Validate a command completely before anything is applied (all-or-nothing)."""
        if not isinstance(payload, dict):
            raise ValueError("Command must be a JSON object")
        if unknown := payload.keys() - _COMMAND_KEYS:
            raise ValueError(f"Unknown command key(s): {sorted(unknown)}")
        out: dict = {}
        if "mode" in payload:
            if payload["mode"] not in MODES:
                raise ValueError(f"Unknown mode; expected one of {MODES}")
            out["mode"] = payload["mode"]
        if "expression" in payload:
            if payload["expression"] not in EXPRESSIONS:
                raise ValueError(f"Unknown expression; expected one of {tuple(EXPRESSIONS)}")
            out["expression"] = payload["expression"]
        for key in ("paused", "estop", "reset_estop"):
            if key in payload:
                out[key] = _flag(payload, key)
        if out.get("estop") and out.get("reset_estop"):
            raise ValueError("estop and reset_estop are mutually exclusive")
        if "head_targets" in payload:
            raw = payload["head_targets"]
            if not isinstance(raw, dict) or raw.keys() - set(HEAD_JOINTS):
                raise ValueError(f"head_targets must be an object keyed by {HEAD_JOINTS}")
            out["head_targets"] = {
                j: clamp(_finite(v, j), self._limits[j]) for j, v in raw.items()
            }
        if "gaze_target" in payload:
            raw = payload["gaze_target"]
            if not isinstance(raw, list | tuple) or len(raw) != 3:
                raise ValueError("gaze_target must be [x, y, z]")
            xyz = tuple(_finite(v, "gaze_target") for v in raw)
            if any(abs(v) > GAZE_LIMIT_M for v in xyz):
                raise ValueError(f"gaze_target coordinates must lie within +-{GAZE_LIMIT_M} m")
            out["gaze_target"] = xyz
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
                self.mode = cmd["mode"]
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
        return self.snapshot()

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
            return (
                f'<g><clipPath id="c{int(ox)}"><rect x="{ox}" y="20" width="300" height="270"/>'
                f'</clipPath><rect x="{ox}" y="20" width="300" height="270" fill="#ffffff" '
                f'stroke="#cbd5e1"/><text x="{ox + 8}" y="36" font-size="12">{title}</text>'
                f'<g clip-path="url(#c{int(ox)})">'
                f'<line x1="{hx:.1f}" y1="{hy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#dc2626" '
                f'stroke-dasharray="4 3"/>'
                f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="6" fill="#dc2626"/>'
                f'<line x1="{hx:.1f}" y1="{hy:.1f}" x2="{fx:.1f}" y2="{fy:.1f}" stroke="#2563eb" '
                f'stroke-width="3"/><circle cx="{hx:.1f}" cy="{hy:.1f}" r="6" fill="#d97706"/>'
                f"</g></g>"
            )

        top = panel(10, 150, "Top view (forward = up, left = left)", lambda p: (-p[1], p[0]))
        side = panel(330, 40, "Side view (forward = right)", lambda p: (p[0], p[2]))
        stop = " | E-STOP LATCHED" if state["estop_latched"] else ""
        lines = (
            f"mode={state['mode']} expr={state['expression']} t={state['t']:.2f}s "
            f"paused={state['paused']}{stop}",
            f"peak {state['peak_pct']:.1f}% rms {state['rms_pct']:.1f}% | bearing az "
            f"{math.degrees(b['az']):+.1f} el {math.degrees(b['el']):+.1f} deg | "
            + " ".join(f"{j}={q[j]:+.2f}" for j in HEAD_JOINTS),
        )
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 340" width="640" '
            'height="340" font-family="sans-serif" fill="#0f172a">'
            '<rect width="640" height="340" fill="#f8fafc"/>'
            f"{top}{side}"
            f'<text x="10" y="312" font-size="12">{lines[0]}</text>'
            f'<text x="10" y="330" font-size="11">{lines[1]}</text></svg>'
        )


def make_server(sim: StudioSim, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """Build (not start) the HTTP server; `port=0` picks a free port (see `server_address`)."""

    class Handler(BaseHTTPRequestHandler):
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

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._json(200, sim.snapshot())
            elif path == "/api/frame.png":
                png = sim.frame_png()
                if png is None:
                    self._json(503, {"error": "camera unavailable"})
                else:
                    self._send(200, png, "image/png")
            elif path == "/api/frame.svg":
                self._send(200, sim.render_svg().encode(), "image/svg+xml")
            else:
                self._json(404, {"error": "not found"})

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
