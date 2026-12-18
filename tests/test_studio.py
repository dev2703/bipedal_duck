"""Tests for the Slice 6 web studio (HTTP routes, command validation) and the head ACT lab CLI."""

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

import numpy as np
import pytest

from scripts.head_act_lab import run_lab
from scripts.studio import main as studio_main
from sim.duck import RAMP_S
from sim.head_ai import EXPRESSIONS, set_target, target_bearing
from studio.server import MAX_BODY_BYTES, REQUEST_TIMEOUT_S, StudioSim, encode_png, make_server
from sim.hal import RAMP_S
from sim.head_ai import EXPRESSIONS, set_target, target_bearing
from sim.png import encode_png
from studio.server import MAX_BODY_BYTES, StudioSim, make_server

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
