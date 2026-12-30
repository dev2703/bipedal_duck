# SPDX-License-Identifier: Apache-2.0
"""Render a PBR studio hero still and a policy-walk showcase video of the CAD duck.

    python -m scripts.render_scene [--preset omniverse] [--sku edge] [--hero blender/out/hero.png]
        [--video blender/out/showcase.mp4] [--policy rl/artifacts/policy_weights.json]
        [--seconds 10] [--pushes none|default|stress] [--renderer auto|filament|classic]
        [--no-video]

The hero is the settled crouched robot. The video drives ``runtime.loop.run`` (pure-NumPy policy,
no onnxruntime) and renders one frame per 50 Hz control tick into ``ffmpeg``. ``auto`` tries
MuJoCo's Filament renderer in a child process first (a native crash cannot be caught in-process)
and falls back to classic OpenGL with a warning; an explicit ``--renderer`` never falls back. The
run exits 1 on any fall, self-collision, MuJoCo warning, renderer error, or missing ``ffmpeg``;
stall peak/RMS breaches on full CAD mass print an honesty note without failing the illustration
showcase (use ``make rl_eval`` for the gated ``+0 g`` check).
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple, Protocol, Self

import mujoco
import numpy as np

from rl.eval_sim2sim import STRESS_PUSH_S
from rl.policy import NumpyPolicy
from rl.spec import COMMANDS, CTRL_HZ, make_reference_gaits
from runtime.loop import gaits_from_manifest, run
from runtime.sim_robot import SimRobot
from sim.cad_payload import build_cad_model
from sim.hal import RAMP_S, Obs, SimHAL, require_real
from sim.lqr import settle
from sim.png import encode_png
from sim.rollout import DEFAULT_PUSHES, MAX_PEAK_PCT, MAX_RMS_PCT, PUSH_N, Push, StallMeter
from sim.scene_pbr import DEFAULT_SCENE_FLAGS, PRESETS, apply_pbr_scene, configure_scene_flags

WIDTH, HEIGHT = 1280, 720
AZIMUTH_DEG, ELEVATION_DEG, DISTANCE_M = 135.0, -18.0, 0.85
ORBIT_DEG_S = 6.0
LOOKAT_LIFT_M = 0.04  # aim above the trunk so the head and antennas stay in frame
LOOKAT_ALPHA = 0.1  # tracking-camera smoothing: lookat += alpha * (trunk - lookat)
WALK_CMD = COMMANDS["walk"]
STRESS_PUSHES = tuple(
    Push(t, STRESS_PUSH_S, force)
    for t, force in (
        (3.0, (PUSH_N, 0.0)),
        (4.5, (0.0, PUSH_N)),
        (6.0, (-PUSH_N, 0.0)),
        (7.5, (0.0, -PUSH_N)),
    )
)
PUSH_SCHEDULES = {"none": (), "default": DEFAULT_PUSHES, "stress": STRESS_PUSHES}
RENDERERS = ("auto", "filament", "classic")
PROBE_TIMEOUT_S = 30.0

_PROBE = """
import mujoco, numpy as np
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
m = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><light pos="0 0 2"/><geom type="box" size=".2 .2 .2" pos="0 0 .2"/>'
    '</worldbody></mujoco>')
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
ctx = mjrf.Context(mjrf.ContextConfig())
r = renderer.Renderer(ctx)
ms = model_scene.ModelScene(ctx, m, r.scene("scn"))
px = np.zeros((32, 32, 3), np.uint8)
r.target("out", px)
ms.update(d)
cam = mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.elevation = (0, 0, 0.2), 1.5, -20
r.render([renderer.View(scene="scn", target="out", camera=mujoco.mjv_camera2GLCamera(m, d, cam))])
assert px.max() > 0, "Filament rendered an all-black frame"
del ms, r, ctx
"""


class RenderError(RuntimeError):
    """A renderer could not be initialised or produced an unusable frame."""


def probe_filament(timeout_s: float = PROBE_TIMEOUT_S) -> str | None:
    """Render a tiny scene with Filament in a child process; return None on success, else why not.

    Filament can abort the interpreter on machines without a usable GPU/GL stack, so the in-process
    initialisation only happens after this probe has survived.
    """
    try:
        done = subprocess.run(
            [sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=timeout_s
        )
    except subprocess.TimeoutExpired:
        return f"probe timed out after {timeout_s:g} s"
    if done.returncode != 0:
        tail = (done.stderr.strip().splitlines() or [""])[-1]
        return f"probe exited {done.returncode}: {tail}"
    return None


class _Backend(Protocol):
    name: str

    def frame(self, data: mujoco.MjData, cam: mujoco.MjvCamera) -> np.ndarray: ...
    def close(self) -> None: ...


class _FilamentBackend:
    """Filament PBR renderer; `configure_scene_flags` supplies the shadow/reflection/haze flags."""

    name = "filament"

    def __init__(self, model: mujoco.MjModel) -> None:
        from mujoco import mjrf  # lazy: native Filament must not load at import time
        from mujoco.rendering.filament import model_scene, renderer

        self._model, self._view_cls = model, renderer.View
        self._flags = dict(DEFAULT_SCENE_FLAGS)
        self._ctx = mjrf.Context(mjrf.ContextConfig())
        self._renderer = renderer.Renderer(self._ctx)
        self._scene = model_scene.ModelScene(self._ctx, model, self._renderer.scene("scn"))
        self._pixels = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self._renderer.target("out", self._pixels)

    def frame(self, data: mujoco.MjData, cam: mujoco.MjvCamera) -> np.ndarray:
        self._scene.update(data)
        view = self._view_cls(
            scene="scn",
            target="out",
            camera=mujoco.mjv_camera2GLCamera(self._model, data, cam),
            **self._flags,
        )
        self._renderer.render([view])
        return self._pixels.copy()

    def close(self) -> None:
        # Filament objects must be released before the context that owns them.
        self._scene = self._renderer = self._ctx = None


class _ClassicBackend:
    """Classic OpenGL `mujoco.Renderer` with the same scene flags."""

    name = "classic"

    def __init__(self, model: mujoco.MjModel) -> None:
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
        model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
        self._renderer = mujoco.Renderer(model, HEIGHT, WIDTH)

    def frame(self, data: mujoco.MjData, cam: mujoco.MjvCamera) -> np.ndarray:
        self._renderer.update_scene(data, camera=cam)
        configure_scene_flags(self._renderer.scene)
        return self._renderer.render().copy()

    def close(self) -> None:
        self._renderer.close()


def open_backend(model: mujoco.MjModel, mode: str) -> _Backend:
    """Open the requested renderer; only ``auto`` may fall back (loudly) from Filament."""
    if mode not in RENDERERS:
        raise ValueError(f"unknown renderer {mode!r}; expected one of {RENDERERS}")
    if mode != "classic":
        reason = probe_filament()
        if reason is None:
            try:
                return _FilamentBackend(model)
            except Exception as exc:  # any init failure triggers the fallback rule
                reason = f"initialisation failed: {exc!r}"
        if mode == "filament":
            raise RenderError(f"Filament renderer unavailable ({reason})")
        print(f"warning: Filament unavailable ({reason}); using classic OpenGL", file=sys.stderr)
    try:
        return _ClassicBackend(model)
    except Exception as exc:
        raise RenderError(f"classic OpenGL renderer unavailable ({exc!r})") from exc


def _camera(lookat: np.ndarray, azimuth_deg: float = AZIMUTH_DEG) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat + (0.0, 0.0, LOOKAT_LIFT_M)
    cam.azimuth, cam.elevation, cam.distance = azimuth_deg, ELEVATION_DEG, DISTANCE_M
    return cam


class _Ffmpeg:
    """Raw RGB24 frames -> H.264 mp4 through an ``ffmpeg`` child process."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._proc: subprocess.Popen | None = None

    def __enter__(self) -> Self:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(CTRL_HZ),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(self._path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        return self

    def write(self, frame: np.ndarray) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            raise RenderError("ffmpeg exited early (see its error above)") from exc

    def __exit__(self, exc_type: object, *_: object) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.close()
        except BrokenPipeError:
            pass
        code = self._proc.wait()
        if exc_type is not None:
            self._path.unlink(missing_ok=True)
        elif code != 0:
            raise RenderError(f"ffmpeg failed with exit code {code}")


class FrameSink:
    """`runtime.loop.TickSink` that renders one tracking-camera frame per control tick."""

    def __init__(self, backend: _Backend, hal: SimHAL, ffmpeg: _Ffmpeg) -> None:
        self._backend, self._hal, self._ffmpeg = backend, hal, ffmpeg
        self._lookat = hal.data.xpos[hal.trunk_id].copy()
        self.frames = 0

    def record(self, obs: Obs, **_: Any) -> None:
        data = self._hal.data
        self._lookat += LOOKAT_ALPHA * (data.xpos[self._hal.trunk_id] - self._lookat)
        azimuth = AZIMUTH_DEG + ORBIT_DEG_S * self.frames / CTRL_HZ
        self._ffmpeg.write(self._backend.frame(data, _camera(self._lookat, azimuth)))
        self.frames += 1


class Summary(NamedTuple):
    """Outcome of `render_scene`; rollout fields are None when no video was requested."""

    renderer: str
    dist_x_m: float | None = None
    peak_pct: float | None = None
    rms_pct: float | None = None
    failures: tuple[str, ...] = ()


def _walk(
    backend: _Backend,
    hal: SimHAL,
    video: Path,
    policy_path: Path,
    seconds: float,
    pushes: tuple[Push, ...],
) -> Summary:
    policy = NumpyPolicy(policy_path)
    meter = StallMeter()
    robot = SimRobot(hal, pushes=pushes, meter=meter, measure_after_s=RAMP_S)
    with _Ffmpeg(video) as ffmpeg:
        reason, _ = run(
            robot,
            policy,
            WALK_CMD,
            seconds=seconds,
            gaits=gaits_from_manifest(policy.manifest) or make_reference_gaits(hal.model),
            ramp_s=0.0,
            realtime=False,
            ease_on_soft_fault=False,
            check_tilt=False,
            log=FrameSink(backend, hal, ffmpeg),
        )
    warnings = hal.sim_warnings()
    checks = {
        "the robot fell": robot.sim_fell,
        "self-collision": robot.self_collided,
        f"MuJoCo warnings {warnings}": bool(warnings),
        f"loop stopped on {reason!r}": reason != "ok" and not robot.sim_fell,
    }
    failures = [msg for msg, bad in checks.items() if bad]
    return Summary(
        backend.name,
        robot.dist_x_m(),
        meter.peak_pct()[0] if meter.n_samples else None,
        meter.rms_pct()[0] if meter.n_samples else None,
        tuple(failures),
    )


def render_scene(
    *,
    preset: str = "omniverse",
    sku: str = "edge",
    hero: Path = Path("blender/out/hero.png"),
    video: Path | None = Path("blender/out/showcase.mp4"),
    policy: Path = Path("rl/artifacts/policy_weights.json"),
    seconds: float = 10.0,
    pushes: str = "default",
    renderer: str = "auto",
) -> Summary:
    """Write the hero still (and the walk video unless ``video`` is None); return a `Summary`.

    Raises `RenderError` if no usable renderer exists, a frame is all black, or ffmpeg is missing
    or fails; a fall, self-collision or MuJoCo warning is reported in ``Summary.failures``.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}")
    if pushes not in PUSH_SCHEDULES:
        raise ValueError(f"unknown pushes {pushes!r}; expected one of {sorted(PUSH_SCHEDULES)}")
    if renderer not in RENDERERS:
        raise ValueError(f"unknown renderer {renderer!r}; expected one of {RENDERERS}")
    seconds = require_real(seconds, "seconds", gt=0.0)
    if video is not None and shutil.which("ffmpeg") is None:
        raise RenderError("ffmpeg not found on PATH (install it or pass --no-video)")
    model = build_cad_model(
        "position",
        sku,
        shells=True,
        require_shells=True,
        spec_hook=lambda spec: apply_pbr_scene(spec, preset=preset),
    )
    hal = settle(model, "position")
    backend = open_backend(model, renderer)
    try:
        still = backend.frame(hal.data, _camera(hal.data.xpos[hal.trunk_id]))
        if not still.any():
            raise RenderError(f"{backend.name} renderer produced an all-black hero frame")
        hero.parent.mkdir(parents=True, exist_ok=True)
        hero.write_bytes(encode_png(still))
        if video is None:
            return Summary(backend.name)
        return _walk(backend, hal, video, policy, seconds, PUSH_SCHEDULES[pushes])
    finally:
        backend.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; exit 1 on any renderer, ffmpeg, fall, collision or warning failure."""
    parser = argparse.ArgumentParser(prog="python -m scripts.render_scene")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="omniverse")
    parser.add_argument("--sku", choices=("base", "edge"), default="edge")
    parser.add_argument("--hero", type=Path, default=Path("blender/out/hero.png"))
    parser.add_argument("--video", type=Path, default=Path("blender/out/showcase.mp4"))
    parser.add_argument("--policy", type=Path, default=Path("rl/artifacts/policy_weights.json"))
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--pushes", choices=tuple(PUSH_SCHEDULES), default="default")
    parser.add_argument("--renderer", choices=RENDERERS, default="auto")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    try:
        require_real(args.seconds, "--seconds", gt=0.0)
    except ValueError as exc:
        parser.error(str(exc))
    if args.hero.suffix.lower() != ".png":
        parser.error(f"--hero must be a .png path: {args.hero}")
    if not args.no_video:
        if args.video.suffix.lower() != ".mp4":
            parser.error(f"--video must be an .mp4 path: {args.video}")
        if not args.policy.is_file():
            parser.error(f"--policy file not found: {args.policy}")
    try:
        out = render_scene(
            preset=args.preset,
            sku=args.sku,
            hero=args.hero,
            video=None if args.no_video else args.video,
            policy=args.policy,
            seconds=args.seconds,
            pushes=args.pushes,
            renderer=args.renderer,
        )
    except (RenderError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    line = f"renderer={out.renderer} preset={args.preset} sku={args.sku}"
    if out.dist_x_m is not None:
        peak = "n/a" if out.peak_pct is None else f"{out.peak_pct:.1f}"
        rms = "n/a" if out.rms_pct is None else f"{out.rms_pct:.1f}"
        line += f" dist_x_m={out.dist_x_m:.3f} peak_pct={peak} rms_pct={rms}"
    print(line)
    print(f"wrote {args.hero}" + ("" if args.no_video else f" and {args.video}"))
    if (
        out.peak_pct is not None
        and out.rms_pct is not None
        and (out.peak_pct >= MAX_PEAK_PCT or out.rms_pct >= MAX_RMS_PCT)
    ):
        print(
            f"note: stall peak {out.peak_pct:.1f} % / RMS {out.rms_pct:.1f} % reaches the "
            f"ADR-0001 gate ({MAX_PEAK_PCT:g} % / {MAX_RMS_PCT:g} %); this walk does not "
            "meet the Mode B budget, so treat the video as illustration only.",
            file=sys.stderr,
        )
    for failure in out.failures:
        print(f"error: {failure}", file=sys.stderr)
    return 1 if out.failures else 0


if __name__ == "__main__":
    sys.exit(main())
