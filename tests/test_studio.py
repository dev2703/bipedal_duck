# SPDX-License-Identifier: Apache-2.0
"""Tests for the Slice 6 web studio (HTTP routes, command validation) and the head ACT lab CLI."""

import contextlib
import http.client
import json
import math
import re
import socket
import struct
import threading
import urllib.error
import urllib.request
import zlib
from collections.abc import Iterator
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rl.eval_sim2sim import STRESS_PUSH_S
from rl.policy import NumpyPolicy
from rl.spec import ACTION_DIM, DEFAULT_OBS_CLIP, OBS_DIM
from scripts.head_act_lab import run_lab
from scripts.studio import main as studio_main
from sim.hal import RAMP_S
from sim.head_ai import (
    EXPRESSIONS,
    HEAD_AND_ANTENNA_JOINTS,
    set_target,
    target_bearing,
)
from sim.png import encode_png
from sim.rollout import PUSH_N, is_fallen
from sim.scene_pbr import PRESETS
from studio.server import (
    CAMERA_KEYS,
    CAMERA_PRESETS,
    DEFAULT_POLICY_WEIGHTS,
    MAX_BODY_BYTES,
    OVERLAY_KEYS,
    PUSH_DIRECTIONS,
    REQUEST_TIMEOUT_S,
    StudioSim,
    make_server,
)

PNG_SIG = b"\x89PNG\r\n\x1a\n"
BANNER = "Software stop only — hardware E-stop cuts the 2S servo rail."
STATE_KEYS = {
    "t",
    "mode",
    "expression",
    "paused",
    "estop_latched",
    "root_z",
    "peak_pct",
    "rms_pct",
    "qpos",
    "target_xyz",
    "bearing",
    "camera_available",
}


@pytest.fixture
def studio() -> Iterator[tuple[StudioSim, str]]:
    sim = StudioSim(render=False)
    server = make_server(sim, "127.0.0.1", port=0)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield sim, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        sim.close()


def _get(url: str) -> tuple[int, str, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.status, resp.headers["Content-Type"], resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers["Content-Type"], err.read()


def _post(base: str, body: bytes | object) -> tuple[int, dict]:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(
        f"{base}/api/command", data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def _raw_post(base: str, path: str, body: bytes, ctype: str | None) -> tuple[int, dict]:
    """POST via http.client, which (unlike urllib) sends no Content-Type unless given one."""
    host, port = base.removeprefix("http://").split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=10)
    try:
        conn.request("POST", path, body, {} if ctype is None else {"Content-Type": ctype})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


# --- GET routes -------------------------------------------------------------------------------


def test_index_has_banner_and_no_external_assets(studio: tuple[StudioSim, str]) -> None:
    _, base = studio
    code, ctype, body = _get(f"{base}/")
    html = body.decode()
    assert code == 200
    assert ctype.startswith("text/html")
    assert BANNER in html
    tags = re.findall(r"<(?:script|link)\b[^>]*>", html, flags=re.IGNORECASE)
    assert not [t for t in tags if re.search(r"https?://", t)]
    assert not re.search(r"(?:src|href)\s*=\s*[\"']?(?:https?:)?//", html, flags=re.IGNORECASE)


def test_state_has_exact_keys(studio: tuple[StudioSim, str]) -> None:
    _, base = studio
    code, ctype, body = _get(f"{base}/api/state")
    state = json.loads(body)
    assert code == 200
    assert ctype == "application/json"
    assert set(state) == STATE_KEYS
    assert state["mode"] == "expression"
    assert state["expression"] == "idle"
    assert state["paused"] is False and state["estop_latched"] is False
    assert state["camera_available"] is False
    assert len(state["target_xyz"]) == 3


def test_frame_png_unavailable_without_render(studio: tuple[StudioSim, str]) -> None:
    _, base = studio
    code, _, body = _get(f"{base}/api/frame.png")
    assert code == 503
    assert "error" in json.loads(body)


def test_frame_svg(studio: tuple[StudioSim, str]) -> None:
    _, base = studio
    code, ctype, body = _get(f"{base}/api/frame.svg")
    assert code == 200
    assert ctype == "image/svg+xml"
    assert "<svg" in body.decode()


def test_unknown_routes_404(studio: tuple[StudioSim, str]) -> None:
    _, base = studio
    assert _get(f"{base}/nope")[0] == 404
    # The 404 route check runs before the 415 Content-Type check.
    for ctype in (None, "text/plain", "application/json"):
        assert _raw_post(base, "/api/nope", b"{}", ctype)[0] == 404


# --- PNG encoding -----------------------------------------------------------------------------


def test_encode_png_header_and_payload() -> None:
    rgb = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    png = encode_png(rgb)
    assert png.startswith(PNG_SIG)
    assert png[12:16] == b"IHDR"
    assert struct.unpack(">II", png[16:24]) == (3, 2)  # width, height
    idat_len = struct.unpack(">I", png[33:37])[0]
    assert png[37:41] == b"IDAT"
    raw = np.frombuffer(zlib.decompress(png[41 : 41 + idat_len]), dtype=np.uint8).reshape(2, 10)
    assert (raw[:, 0] == 0).all()
    np.testing.assert_array_equal(raw[:, 1:].reshape(2, 3, 3), rgb)
    assert png.endswith(b"IEND\xaeB`\x82")


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((2, 2, 3), dtype=np.float32),
        np.zeros((2, 2), dtype=np.uint8),
        np.zeros((2, 2, 4), dtype=np.uint8),
    ],
)
def test_encode_png_rejects_bad_arrays(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        encode_png(bad)


def test_render_frame_png_when_camera_available() -> None:
    sim = StudioSim(render=True)
    try:
        if not sim.camera_available:
            pytest.skip("No GL camera available in this environment")
        sim.tick(sim.tick_steps)
        png = sim.frame_png()
        assert png is not None and png.startswith(PNG_SIG)
    finally:
        sim.close()


# --- POST /api/command: valid commands --------------------------------------------------------


def test_mode_and_expression_commands(studio: tuple[StudioSim, str]) -> None:
    sim, base = studio
    for mode in ("expression", "manual", "gaze"):
        code, state = _post(base, {"mode": mode})
        assert code == 200 and state["mode"] == mode == sim.mode
    for expr in EXPRESSIONS:
        code, state = _post(base, {"expression": expr})
        assert code == 200 and state["expression"] == expr == sim.expression
    assert set(state) == STATE_KEYS


def test_head_targets_clamped_to_joint_limits(studio: tuple[StudioSim, str]) -> None:
    sim, base = studio
    lo = sim.hal.joint_limits("neck_pitch")[0]
    hi = sim.hal.joint_limits("head_yaw")[1]
    code, _ = _post(base, {"mode": "manual", "head_targets": {"neck_pitch": -100, "head_yaw": 1e3}})
    assert code == 200
    assert sim.head_targets["neck_pitch"] == lo
    assert sim.head_targets["head_yaw"] == hi
    code, _ = _post(base, {"head_targets": {"head_roll": 0.05}})
    assert code == 200
    assert sim.head_targets["head_roll"] == pytest.approx(0.05)
    assert sim.head_targets["neck_pitch"] == lo  # partial update keeps the others


def test_gaze_target_and_pause(studio: tuple[StudioSim, str]) -> None:
    sim, base = studio
    code, state = _post(base, {"mode": "gaze", "gaze_target": [1.0, -0.5, 0.3]})
    assert code == 200
    assert state["target_xyz"] == [1.0, -0.5, 0.3]
    assert sim.gaze_target == (1.0, -0.5, 0.3)

    code, state = _post(base, {"paused": True})
    assert code == 200 and state["paused"] is True
    t0 = sim.snapshot()["t"]
    sim.tick(5)
    assert sim.snapshot()["t"] == t0
    code, state = _post(base, {"paused": False})
    assert code == 200 and state["paused"] is False
    sim.tick(5)
    assert sim.snapshot()["t"] > t0


def test_estop_latch_and_reset(studio: tuple[StudioSim, str]) -> None:
    sim, base = studio
    sim.tick(5)
    code, state = _post(base, {"estop": True})
    assert code == 200 and state["estop_latched"] is True
    t0 = sim.snapshot()["t"]
    sim.tick(5)
    assert sim.snapshot()["t"] == t0

    code, state = _post(base, {"paused": False})
    assert code == 200 and state["estop_latched"] is True
    sim.tick(5)
    assert sim.snapshot()["t"] == t0

    code, state = _post(base, {"reset_estop": True})
    assert code == 200 and state["estop_latched"] is False
    sim.tick(5)
    assert sim.snapshot()["t"] > t0


@pytest.mark.parametrize("freeze", [{"paused": True}, {"estop": True}])
def test_gaze_target_updates_bearing_while_frozen(
    studio: tuple[StudioSim, str], freeze: dict
) -> None:
    sim, base = studio
    sim.tick(5)
    assert _post(base, freeze)[0] == 200
    t0 = sim.snapshot()["t"]
    before = sim.snapshot()["bearing"]

    code, state = _post(base, {"gaze_target": [0.6, 0.4, 0.3]})
    assert code == 200
    assert state["bearing"] != before
    assert state["bearing"]["az"] > before["az"]  # target moved left
    assert state["bearing"] == dict(target_bearing(sim.hal)._asdict())

    set_target(sim.hal, (0.6, -0.4, 0.3))  # out-of-band move: only tick() can refresh it
    assert sim.snapshot()["bearing"] == state["bearing"]
    sim.tick(5)
    after = sim.snapshot()
    assert after["t"] == t0
    assert after["bearing"]["az"] < 0.0
    assert after["bearing"] == dict(target_bearing(sim.hal)._asdict())


def test_torque_window_zero_until_ramp_then_populates() -> None:
    sim = StudioSim(render=False)
    try:
        n_ramp = round(RAMP_S / sim.hal.dt)
        sim.tick(n_ramp - 2)
        state = sim.snapshot()
        assert state["t"] < RAMP_S
        assert state["peak_pct"] == 0.0 and state["rms_pct"] == 0.0
        sim.tick(n_ramp)
        state = sim.snapshot()
        assert state["t"] > RAMP_S
        assert math.isfinite(state["peak_pct"]) and math.isfinite(state["rms_pct"])
        assert 0.0 < state["rms_pct"] <= state["peak_pct"]
    finally:
        sim.close()


def test_tick_rejects_non_positive_int() -> None:
    sim = StudioSim(render=False)
    try:
        for bad in (0, -1, 1.5, True):
            with pytest.raises(ValueError):
                sim.tick(bad)
    finally:
        sim.close()


# --- POST /api/command: invalid commands ------------------------------------------------------


@pytest.mark.parametrize(
    "ctype", [None, "text/plain", "application/x-www-form-urlencoded", "multipart/form-data"]
)
def test_command_requires_json_content_type_415(
    studio: tuple[StudioSim, str], ctype: str | None
) -> None:
    sim, base = studio
    before = sim.snapshot()
    code, err = _raw_post(base, "/api/command", b'{"mode": "manual"}', ctype)
    assert code == 415 and "error" in err
    assert sim.snapshot() == before and sim.mode == "expression"


def test_command_accepts_json_with_charset(studio: tuple[StudioSim, str]) -> None:
    sim, base = studio
    ctype = "application/json; charset=utf-8"
    code, state = _raw_post(base, "/api/command", b'{"mode": "manual"}', ctype)
    assert code == 200
    assert state["mode"] == "manual" == sim.mode


def test_oversized_payload_413(studio: tuple[StudioSim, str]) -> None:
    sim, base = studio
    body = json.dumps({"mode": "manual", "pad": "x" * MAX_BODY_BYTES}).encode()
    assert len(body) > MAX_BODY_BYTES
    code, err = _post(base, body)
    assert code == 413 and "error" in err
    assert sim.mode == "expression"


def test_truncated_body_connection_closed_within_timeout(
    studio: tuple[StudioSim, str],
) -> None:
    _, base = studio
    host, port = base.removeprefix("http://").split(":")
    head = b"POST /api/command HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
    with socket.create_connection((host, int(port)), timeout=REQUEST_TIMEOUT_S + 5) as conn:
        conn.sendall(head + b"Content-Length: 50\r\n\r\n{}")
        assert conn.recv(1024) == b""  # server gave up and closed instead of hanging


@pytest.mark.parametrize(
    ("host", "code"),
    [
        ("evil.example", 403),
        ("127.0.0.1.evil.com", 403),
        ("localhost:abc", 403),
        ("localhost", 200),
        ("LOCALHOST:8000", 200),
        ("127.0.0.1:8000", 200),
        ("[::1]", 200),
        ("[::1]:8000", 200),
    ],
)
def test_host_header_allowlist(studio: tuple[StudioSim, str], host: str, code: int) -> None:
    _, base = studio
    for method, path, body in (("GET", "/api/state", None), ("POST", "/api/command", b"{}")):
        conn = http.client.HTTPConnection(*base.removeprefix("http://").split(":"), timeout=10)
        try:
            conn.putrequest(method, path, skip_host=True)
            conn.putheader("Host", host)
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(len(body or b"")))
            conn.endheaders(body)
            assert conn.getresponse().status == code
        finally:
            conn.close()


@pytest.mark.parametrize("port", ["70000", "-5", "65536"])
def test_studio_cli_rejects_bad_port_before_building_sim(
    port: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scripts.studio.StudioSim", lambda **_: pytest.fail("sim built"))
    with pytest.raises(SystemExit) as exc:
        studio_main(["--headless", "--port", port])
    assert exc.value.code == 2 and "--port must be in 0..65535" in capsys.readouterr().err


def test_studio_cli_closes_sim_when_bind_fails(
    studio: tuple[StudioSim, str], capsys: pytest.CaptureFixture[str]
) -> None:
    taken = int(studio[1].rsplit(":", 1)[1])
    with pytest.raises(SystemExit) as exc:
        studio_main(["--headless", "--port", str(taken)])
    assert exc.value.code == 2 and "cannot bind" in capsys.readouterr().err


@pytest.mark.parametrize(
    "body",
    [
        b"{not json",
        b"\xff\xfe",
        b"[1, 2, 3]",
        b'"mode"',
        b"null",
        {"bogus": 1},
        {"mode": "dance"},
        {"mode": None},
        {"expression": "angry"},
        {"paused": "yes"},
        {"paused": 1},
        {"estop": True, "reset_estop": True},
        {"gaze_target": [1.0, 0.0]},
        {"gaze_target": "1,0,0"},
        {"gaze_target": [1.0, 0.0, "z"]},
        {"gaze_target": [1.0, True, 0.0]},
        {"gaze_target": [float("nan"), 0.0, 0.0]},
        {"gaze_target": [float("inf"), 0.0, 0.0]},
        {"gaze_target": [5.0, 0.0, 0.0]},
        {"gaze_target": [0.0, 0.0, -3.5]},
        b'{"gaze_target": [1e400, 0, 0]}',
        b'{"gaze_target": [10' + b"0" * 400 + b", 0, 0]}",
        {"head_targets": {"left_knee": 0.1}},
        {"head_targets": [0.1, 0.2]},
        {"head_targets": {"head_yaw": float("nan")}},
        {"head_targets": {"head_yaw": "0.1"}},
    ],
)
def test_invalid_commands_400(studio: tuple[StudioSim, str], body: bytes | object) -> None:
    sim, base = studio
    before = sim.snapshot()
    code, err = _post(base, body)
    assert code == 400 and "error" in err
    assert sim.snapshot() == before


@pytest.mark.parametrize(
    "body",
    [
        {"mode": "manual", "expression": "bogus"},
        {"estop": True, "gaze_target": [9.0, 0.0, 0.0]},
        {"paused": True, "head_targets": {"head_yaw": 0.2}, "extra": 1},
        {"expression": "happy", "head_targets": {"head_yaw": 0.2}, "estop": "on"},
    ],
)
def test_rejected_command_is_all_or_nothing(studio: tuple[StudioSim, str], body: dict) -> None:
    sim, base = studio
    before = sim.snapshot()
    targets = dict(sim.head_targets)
    code, _ = _post(base, body)
    assert code == 400
    assert sim.snapshot() == before
    assert sim.head_targets == targets
    assert not sim.estop_latched and not sim.paused


# --- Head ACT lab CLI -------------------------------------------------------------------------


def test_head_act_lab_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_lab() == 0
    out = capsys.readouterr().out
    for name in (*EXPRESSIONS, "transition sweep"):
        assert re.search(rf"^{name}\s+\| PASS", out, flags=re.MULTILINE), name
        assert f"{name} (est. off)" in out
    assert re.search(r"Demos \+ fit: [\d.]+ s .*: PASS", out)
    for row in ("Teacher (scripted P control)", "ACT Ensembled (K=10)"):
        assert re.search(rf"^{re.escape(row)}\s+\| PASS", out, flags=re.MULTILINE), row
    assert "ACT No-Ensemble (K=10)" in out
    assert "ACT Chunk K=1" in out
    assert out.rstrip().endswith("Overall: PASS")


# --- Viewport upgrade: policy mode, view state, viewport route ------------------------------

VIEW_KEYS = {
    "camera",
    "camera_preset",
    "lighting",
    "overlays",
    "walk",
    "policy_loaded",
    "fell",
    "viewport_available",
}


@contextlib.contextmanager
def _serve(sim: StudioSim) -> Iterator[str]:
    """Serve an already-built sim on a free port; closes the server and the sim afterwards."""
    server = make_server(sim, "127.0.0.1", port=0)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        sim.close()


@pytest.fixture
def stub_policy_path(tmp_path: Path) -> Path:
    """Zero-residual linear policy (validated by `NumpyPolicy.from_arrays`) saved as JSON."""
    layers = [(np.zeros((ACTION_DIM, OBS_DIM)), np.zeros(ACTION_DIM), "linear")]
    mean, std = np.zeros(OBS_DIM), np.ones(OBS_DIM)
    NumpyPolicy.from_arrays(layers, mean, std)
    path = tmp_path / "stub_policy.json"
    spec = {
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "obs_clip": DEFAULT_OBS_CLIP,
        "obs_mean": mean.tolist(),
        "obs_std": std.tolist(),
        "layers": [
            {"weight": w.tolist(), "bias": b.tolist(), "activation": a} for w, b, a in layers
        ],
    }
    path.write_text(json.dumps(spec))
    return path


@pytest.fixture
def stub_sim(stub_policy_path: Path) -> Iterator[StudioSim]:
    sim = StudioSim(render=False, policy_path=stub_policy_path)
    try:
        yield sim
    finally:
        sim.close()


def _steps(sim: StudioSim, seconds: float) -> int:
    return round(seconds / sim.hal.dt)


def _trunk_force_xy(sim: StudioSim) -> tuple[float, float]:
    fx, fy = sim.hal.data.xfrc_applied[sim.hal.trunk_id, :2]
    return float(fx), float(fy)


def _flip_upside_down(sim: StudioSim) -> None:
    sim.hal.data.qpos[3:7] = (0.0, 1.0, 0.0, 0.0)  # 180 deg about x: trunk up-axis points down
    mujoco.mj_forward(sim.hal.model, sim.hal.data)


def test_stub_policy_stands_and_fall_latches_until_reset(stub_sim: StudioSim) -> None:
    sim = stub_sim
    assert sim.view_state()["policy_loaded"] is True
    state = sim.apply_command({"mode": "policy"})
    assert state["mode"] == "policy" == sim.mode
    assert state["t"] > 0.0  # entering policy restores the cached crouch without zeroing time
    sim.tick(_steps(sim, 1.0))
    assert not sim.fell and sim.view_state()["fell"] is False
    assert sim.snapshot()["root_z"] > 0.1

    upright_qpos = sim.hal.data.qpos.copy()
    _flip_upside_down(sim)
    sim.tick(5)
    assert sim.fell and sim.view_state()["fell"] is True

    sim.hal.data.qpos[:] = upright_qpos  # back on its feet: the latch must still hold
    sim.hal.data.qvel[:] = 0.0
    mujoco.mj_forward(sim.hal.model, sim.hal.data)
    sim.tick(5)
    obs = sim.hal.read_obs()
    assert not is_fallen(obs.root_z, obs.trunk_up_z)
    assert sim.fell

    state = sim.apply_command({"reset": True})
    assert state["t"] == 0.0 and state["mode"] == "policy"
    assert not sim.fell
    sim.tick(_steps(sim, 0.5))
    assert not sim.fell


def test_stub_policy_fall_clears_on_reentering_policy(stub_sim: StudioSim) -> None:
    sim = stub_sim
    sim.apply_command({"mode": "policy"})
    sim.tick(10)
    _flip_upside_down(sim)
    sim.tick(5)
    assert sim.fell
    sim.apply_command({"mode": "policy"})  # already in policy: no restore, latch holds
    assert sim.fell
    sim.apply_command({"mode": "expression"})
    assert sim.fell
    sim.apply_command({"mode": "policy"})
    assert not sim.fell and sim.view_state()["fell"] is False
    sim.tick(_steps(sim, 0.5))
    assert not sim.fell


@pytest.mark.parametrize("direction", sorted(PUSH_DIRECTIONS))
def test_stub_policy_push_applies_trunk_force_then_expires(
    stub_sim: StudioSim, direction: str
) -> None:
    sim = stub_sim
    sim.apply_command({"mode": "policy"})
    sim.tick(_steps(sim, 0.5))
    assert _trunk_force_xy(sim) == (0.0, 0.0)
    sim.apply_command({"push": direction})
    sim.tick(1)
    assert _trunk_force_xy(sim) == pytest.approx(PUSH_DIRECTIONS[direction])
    assert math.hypot(*_trunk_force_xy(sim)) == pytest.approx(PUSH_N)
    sim.tick(_steps(sim, STRESS_PUSH_S + 0.05))
    assert _trunk_force_xy(sim) == (0.0, 0.0)
    sim.tick(_steps(sim, 1.0))
    assert not sim.fell  # a single stress push does not topple the standing stub


def test_reset_clears_pending_push(stub_sim: StudioSim) -> None:
    sim = stub_sim
    sim.apply_command({"mode": "policy"})
    sim.apply_command({"push": "+y", "reset": True})  # push queued, then reset drops it
    sim.tick(1)
    assert _trunk_force_xy(sim) == (0.0, 0.0)


@pytest.mark.skipif(
    not DEFAULT_POLICY_WEIGHTS.is_file(), reason="rl/artifacts/policy_weights.json not trained"
)
def test_real_policy_walks_forward_from_mid_expression() -> None:
    sim = StudioSim(render=False)
    try:
        assert sim.view_state()["policy_loaded"] is True
        sim.apply_command({"expression": "curious"})
        sim.tick(_steps(sim, 1.5))
        assert sim.snapshot()["t"] == pytest.approx(1.5)
        state = sim.apply_command({"mode": "policy", "walk": True})
        assert state["mode"] == "policy" and sim.view_state()["walk"] is True
        x0 = float(sim.hal.data.qpos[0])  # after `_restore` rewrote qpos to the crouch
        sim.tick(_steps(sim, 8.0))
        dist_x = float(sim.hal.data.qpos[0]) - x0
        assert not sim.fell
        assert dist_x > 0.10, f"trunk only advanced {dist_x:.3f} m"
        assert set(sim.snapshot()) == STATE_KEYS
    finally:
        sim.close()


def _head_ptp(sim: StudioSim, samples: int = 40, every: int = 25) -> float:
    """Peak-to-peak head/antenna joint motion over `samples * every` physics steps."""
    rows = []
    for _ in range(samples):
        sim.tick(every)
        q = sim.snapshot()["qpos"]
        rows.append([q[j] for j in HEAD_AND_ANTENNA_JOINTS])
    arr = np.array(rows)
    return float((arr.max(axis=0) - arr.min(axis=0)).max())


def _walk_then_retarget(sim: StudioSim, expression: str) -> None:
    """Walk 2 s in policy mode, then pick an expression and a right-hand gaze target mid-run."""
    sim.apply_command({"mode": "policy", "walk": True})
    sim.tick(_steps(sim, 2.0))
    sim.apply_command({"expression": expression, "gaze_target": [0.8, -0.6, 0.3]})
    sim.tick(_steps(sim, 0.5))


def _assert_fresh_after_reset(sim: StudioSim, state: dict, expression: str) -> None:
    assert state["t"] == 0.0 and sim.snapshot()["t"] == 0.0
    assert not sim.fell and sim.view_state()["fell"] is False
    assert state["expression"] == expression
    bearing = sim.snapshot()["bearing"]
    assert bearing == dict(target_bearing(sim.hal)._asdict())
    assert bearing["az"] < 0.0  # target is to the right: kept across reset, not the default


def test_reset_in_policy_after_walking_restarts_crouch(stub_sim: StudioSim) -> None:
    sim = stub_sim
    _walk_then_retarget(sim, "curious")
    state = sim.apply_command({"reset": True})
    _assert_fresh_after_reset(sim, state, "curious")
    assert state["mode"] == "policy" and sim.view_state()["walk"] is True
    sim.tick(_steps(sim, 1.0))
    assert not sim.fell
    assert sim.snapshot()["bearing"] == dict(target_bearing(sim.hal)._asdict())


@pytest.mark.parametrize("expression", ["curious", "happy"])
def test_reset_to_expression_after_walking_animates_again(
    stub_sim: StudioSim, expression: str
) -> None:
    sim = stub_sim
    _walk_then_retarget(sim, expression)
    state = sim.apply_command({"mode": "expression", "reset": True})  # no expression re-send
    _assert_fresh_after_reset(sim, state, expression)
    assert state["mode"] == "expression"
    sim.tick(_steps(sim, RAMP_S))
    assert _head_ptp(sim) > 0.3  # idle sways ~0.24 rad; curious/happy must exceed it
    assert not sim.fell
    assert sim.snapshot()["bearing"] == dict(target_bearing(sim.hal)._asdict())


def test_leaving_policy_after_policy_reset_keeps_standing(stub_sim: StudioSim) -> None:
    sim = stub_sim
    _walk_then_retarget(sim, "curious")
    sim.apply_command({"reset": True})
    sim.apply_command({"mode": "expression"})
    sim.tick(_steps(sim, 2.0))
    assert not sim.fell


def test_missing_policy_path_rejects_policy_mode(tmp_path: Path) -> None:
    sim = StudioSim(render=False, policy_path=tmp_path / "missing.json")
    with _serve(sim) as base:
        code, _, body = _get(f"{base}/api/view")
        assert code == 200 and json.loads(body)["policy_loaded"] is False
        before = sim.snapshot()
        code, err = _post(base, {"mode": "policy"})
        assert code == 400 and "policy weights not found" in err["error"]
        assert sim.mode == "expression" and sim.snapshot() == before
        code, state = _post(base, {"mode": "manual", "walk": True, "push": "+x"})
        assert code == 200 and state["mode"] == "manual"  # other new keys still work


def test_policy_path_none_means_no_policy() -> None:
    sim = StudioSim(render=False, policy_path=None)
    try:
        assert sim.view_state()["policy_loaded"] is False
        with pytest.raises(ValueError, match="policy weights not found"):
            sim.apply_command({"mode": "policy"})
    finally:
        sim.close()


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ({"walk": 1}, "walk must be a boolean"),
        ({"walk": "true"}, "walk must be a boolean"),
        ({"walk": None}, "walk must be a boolean"),
        ({"reset": 1}, "reset must be a boolean"),
        ({"reset": "yes"}, "reset must be a boolean"),
        ({"push": "+z"}, "Unknown push"),
        ({"push": "x"}, "Unknown push"),
        ({"push": None}, "Unknown push"),
        ({"push": ["+x"]}, "Unknown push"),
        ({"camera": [135.0, -18.0, 0.85]}, "camera must be an object"),
        ({"camera": "hero"}, "camera must be an object"),
        ({"camera": {"zoom": 1.0}}, "camera must be an object"),
        ({"camera": {"azimuth": float("nan")}}, "azimuth"),
        ({"camera": {"azimuth": float("inf")}}, "azimuth"),
        ({"camera": {"azimuth": True}}, "azimuth"),
        ({"camera": {"azimuth": "90"}}, "azimuth"),
        ({"camera": {"distance": float("-inf")}}, "distance"),
        ({"camera": {"elevation": False}}, "elevation"),
        ({"camera": {"elevation": -0.5}}, "elevation"),
        ({"camera": {"elevation": 0.0}}, "elevation"),
        ({"camera": {"elevation": -89.5}}, "elevation"),
        ({"camera": {"elevation": -90.0}}, "elevation"),
        ({"camera": {"distance": 0.19}}, "distance"),
        ({"camera": {"distance": 3.01}}, "distance"),
        ({"camera": {"distance": 0.0}}, "distance"),
        (b'{"camera": {"distance": 1e400}}', "distance"),
        (
            {"camera": {"azimuth": 10.0}, "camera_preset": "head_cam"},
            "camera cannot be combined with camera_preset head_cam",
        ),
        ({"camera_preset": "fisheye"}, "Unknown camera_preset"),
        ({"camera_preset": None}, "Unknown camera_preset"),
        ({"camera_preset": 1}, "Unknown camera_preset"),
        ({"lighting": "disco"}, "Unknown lighting"),
        ({"lighting": None}, "Unknown lighting"),
        ({"overlays": ["shadows"]}, "overlays must be an object"),
        ({"overlays": True}, "overlays must be an object"),
        ({"overlays": {"fog": True}}, "overlays must be an object"),
        ({"overlays": {"shadows": 1}}, "overlay values must be booleans"),
        ({"overlays": {"contacts": "on"}}, "overlay values must be booleans"),
        ({"overlays": {"reflections": None}}, "overlay values must be booleans"),
    ],
)
def test_invalid_viewport_commands_400(
    studio: tuple[StudioSim, str], body: bytes | object, match: str
) -> None:
    sim, base = studio
    before, view = sim.snapshot(), sim.view_state()
    code, err = _post(base, body)
    assert code == 400 and match in err["error"]
    assert sim.snapshot() == before
    assert sim.view_state() == view


@pytest.mark.parametrize(
    "camera",
    [
        {"elevation": -89.0},
        {"elevation": -1.0},
        {"distance": 0.2},
        {"distance": 3.0},
        {"azimuth": -720.0, "elevation": -45, "distance": 1},
    ],
)
def test_camera_inclusive_bounds_accepted(studio: tuple[StudioSim, str], camera: dict) -> None:
    sim, base = studio
    code, _ = _post(base, {"camera": camera})
    assert code == 200
    view = sim.view_state()
    assert view["camera"] == {**view["camera"], **{k: float(v) for k, v in camera.items()}}


@pytest.mark.parametrize(
    "body",
    [
        {"mode": "manual", "walk": True, "camera_preset": "side", "push": "+q"},
        {"paused": True, "push": "+x", "reset": True, "lighting": "nope"},
        {"estop": True, "overlays": {"contacts": True}, "camera": {"elevation": 5.0}},
        {"expression": "happy", "reset": True, "push": "-y", "overlays": {"shadows": "no"}},
        {"walk": False, "camera": {"distance": 1.0}, "camera_preset": "head_cam"},
        {"gaze_target": [1.0, 0.0, 0.2], "reset": True, "walk": "yes"},
        {"mode": "gaze", "lighting": sorted(PRESETS)[-1], "reset": 0},
    ],
)
def test_rejected_viewport_command_is_all_or_nothing(
    studio: tuple[StudioSim, str], body: dict
) -> None:
    sim, base = studio
    sim.tick(_steps(sim, 0.1))  # t > 0 so a leaked reset would show
    before, view = sim.snapshot(), sim.view_state()
    targets, gaze = dict(sim.head_targets), sim.gaze_target
    code, err = _post(base, body)
    assert code == 400 and "error" in err
    assert sim.snapshot() == before
    assert sim.view_state() == view
    assert sim.head_targets == targets and sim.gaze_target == gaze
    assert not sim.estop_latched and not sim.paused
    sim.tick(1)
    assert _trunk_force_xy(sim) == (0.0, 0.0)  # no push leaked into the queue


def test_view_defaults_exact_schema(studio: tuple[StudioSim, str]) -> None:
    sim, base = studio
    code, ctype, body = _get(f"{base}/api/view")
    view = json.loads(body)
    assert code == 200 and ctype == "application/json"
    assert set(view) == VIEW_KEYS
    assert set(view["camera"]) == set(CAMERA_KEYS)
    assert set(view["overlays"]) == set(OVERLAY_KEYS)
    assert view["camera_preset"] == "hero"
    assert view["camera"] == dict(zip(CAMERA_KEYS, CAMERA_PRESETS["hero"], strict=True))
    assert view["lighting"] == "omniverse" and view["lighting"] in PRESETS
    assert view["overlays"] == {"shadows": True, "reflections": True, "contacts": False}
    assert view["walk"] is False and view["fell"] is False
    assert view["viewport_available"] is False
    assert isinstance(view["policy_loaded"], bool)
    assert view["policy_loaded"] is DEFAULT_POLICY_WEIGHTS.is_file()
    assert view == sim.view_state()


def test_view_reflects_valid_viewport_commands(studio: tuple[StudioSim, str]) -> None:
    sim, base = studio
    lighting = next(p for p in PRESETS if p != "omniverse")
    code, state = _post(
        base,
        {
            "camera_preset": "side",
            "lighting": lighting,
            "overlays": {"contacts": True},
            "walk": True,
        },
    )
    assert code == 200 and set(state) == STATE_KEYS
    view = json.loads(_get(f"{base}/api/view")[2])
    assert view["camera_preset"] == "side"
    assert view["camera"] == dict(zip(CAMERA_KEYS, CAMERA_PRESETS["side"], strict=True))
    assert view["lighting"] == lighting
    assert view["overlays"] == {"shadows": True, "reflections": True, "contacts": True}
    assert view["walk"] is True

    assert _post(base, {"camera_preset": "head_cam"})[0] == 200
    view = sim.view_state()
    assert view["camera_preset"] == "head_cam"
    assert view["camera"] == dict(zip(CAMERA_KEYS, CAMERA_PRESETS["side"], strict=True))

    assert _post(base, {"camera": {"azimuth": 45.0}})[0] == 200  # orbit drag leaves head_cam
    view = sim.view_state()
    assert view["camera_preset"] == "hero"
    assert view["camera"]["azimuth"] == 45.0
    assert view["camera"]["elevation"] == CAMERA_PRESETS["side"][1]

    code, _ = _post(base, {"camera_preset": "top", "camera": {"distance": 2.0}})
    assert code == 200  # preset first, then the explicit orbit override
    assert sim.view_state()["camera"] == {"azimuth": 135.0, "elevation": -80.0, "distance": 2.0}


def test_viewport_png_503_when_headless(studio: tuple[StudioSim, str]) -> None:
    sim, base = studio
    assert sim.viewport_png() is None
    code, ctype, body = _get(f"{base}/api/viewport.png")
    assert code == 503 and ctype == "application/json"
    assert json.loads(body) == {"error": "viewport unavailable"}


def test_state_keys_unchanged_after_viewport_and_policy_commands(
    stub_policy_path: Path,
) -> None:
    sim = StudioSim(render=False, policy_path=stub_policy_path)
    with _serve(sim) as base:
        for body in (
            {"mode": "policy", "walk": True},
            {"push": "+x", "camera_preset": "front", "overlays": {"shadows": False}},
            {"reset": True},
        ):
            code, state = _post(base, body)
            assert code == 200 and set(state) == STATE_KEYS
        sim.tick(10)
        code, _, body = _get(f"{base}/api/state")
        assert code == 200 and set(json.loads(body)) == STATE_KEYS
        assert set(json.loads(_get(f"{base}/api/view")[2])) == VIEW_KEYS


def test_index_file_has_banner_and_only_local_assets() -> None:
    html = (Path(__file__).resolve().parents[1] / "studio/index.html").read_text()
    assert BANNER in html
    tags = re.findall(r"<(?:script|link)\b[^>]*>", html, flags=re.IGNORECASE)
    assert not [t for t in tags if re.search(r"https?://", t, flags=re.IGNORECASE)]
