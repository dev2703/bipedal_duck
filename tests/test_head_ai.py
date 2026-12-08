"""Tests for sim.head_ai: spec hook fidelity, head camera, bearings, vision, and expressions."""

import math

import mujoco
import numpy as np
import pytest

from sim.duck import build_model
from sim.hal import ANTENNA_JOINTS, JOINTS, Obs, SimHAL
from sim.head_ai import (
    ANTENNA_ORDER,
    CAM_NAME,
    CAM_POS_WORLD,
    EXPRESSIONS,
    HEAD_AND_ANTENNA_JOINTS,
    MG90S_ARMATURE_EST,
    TARGET_BODY,
    ExpressionPlayer,
    FrameSource,
    build_head_model,
    detect_centroid,
    pixel_to_bearing,
    set_target,
    target_bearing,
)
from sim.rollout import MAX_PEAK_PCT, MAX_RMS_PCT, RolloutResult, run_standing_rollout

_ARRAYS = ("body_pos", "dof_armature", "actuator_gainprm")
_EXPR_S = 4.0
_TRANSITIONS = ((1.0, "happy"), (2.0, "alert"), (3.0, "listening"), (4.0, "curious"))


@pytest.fixture(scope="module")
def head_model() -> mujoco.MjModel:
    return build_head_model()


@pytest.fixture(scope="module")
def default_head_model() -> mujoco.MjModel:
    return build_head_model(mg90s_est=False)


def _ahead(hal: SimHAL, dx: float, dy: float, dz: float) -> tuple[float, float, float]:
    """World point offset from head_cam's world position."""
    x, y, z = hal.data.cam_xpos[hal.model.camera(CAM_NAME).id] + np.array([dx, dy, dz])
    return float(x), float(y), float(z)


def _limits(hal: SimHAL) -> dict[str, tuple[float, float]]:
    return {j: hal.joint_limits(j) for j in HEAD_AND_ANTENNA_JOINTS}


# --- build_model spec_hook fidelity ---


@pytest.mark.parametrize("mode", ["position", "motor"])
def test_spec_hook_none_and_noop_are_bitwise_identical(mode: str) -> None:
    seen: list[object] = []
    base = build_model(mode)
    none_hook = build_model(mode, spec_hook=None)
    noop_hook = build_model(mode, spec_hook=seen.append)
    assert len(seen) == 1 and isinstance(seen[0], mujoco.MjSpec)
    for name in _ARRAYS:
        assert np.array_equal(getattr(base, name), getattr(none_hook, name)), name
        assert np.array_equal(getattr(base, name), getattr(noop_hook, name)), name


def test_head_model_only_appends_target_and_antenna_est(
    head_model: mujoco.MjModel, default_head_model: mujoco.MjModel
) -> None:
    base = build_model("position")
    for m in (head_model, default_head_model):
        assert m.nbody == base.nbody + 1
        assert m.body_mocapid[m.body(TARGET_BODY).id] >= 0
        tgt_geom = m.body_geomadr[m.body(TARGET_BODY).id]
        assert m.geom_contype[tgt_geom] == 0 and m.geom_conaffinity[tgt_geom] == 0
        for i in range(base.nbody):
            name = base.body(i).name
            assert np.array_equal(m.body_pos[m.body(name).id], base.body_pos[i]), name
        assert np.array_equal(m.actuator_gainprm, base.actuator_gainprm)

    assert np.array_equal(default_head_model.dof_armature, base.dof_armature)
    antenna_dofs = {base.jnt_dofadr[base.joint(j).id] for j in ANTENNA_ORDER}
    changed = set(np.flatnonzero(head_model.dof_armature != base.dof_armature).tolist())
    assert changed == antenna_dofs
    for dof in antenna_dofs:
        assert head_model.dof_armature[dof] == MG90S_ARMATURE_EST


# --- camera placement & orientation ---


def test_head_cam_zero_pose_position_and_axes(head_model: mujoco.MjModel) -> None:
    hal = SimHAL(head_model)
    cam_id = head_model.camera(CAM_NAME).id
    head_id = head_model.body("head_assembly").id
    assert head_model.cam_bodyid[cam_id] == head_id
    offset = hal.data.cam_xpos[cam_id] - hal.data.xpos[head_id]
    assert np.allclose(offset, CAM_POS_WORLD, atol=1e-9)

    xmat = hal.data.cam_xmat[cam_id].reshape(3, 3)
    assert np.allclose(xmat[:, 0], (0.0, -1.0, 0.0), atol=1e-9)  # right +x_cam -> -y
    assert np.allclose(xmat[:, 1], (0.0, 0.0, 1.0), atol=1e-9)  # up +y_cam -> +z
    assert np.allclose(xmat[:, 2], (-1.0, 0.0, 0.0), atol=1e-9)  # back +z_cam -> -x
    assert np.allclose(-xmat[:, 2], (1.0, 0.0, 0.0), atol=1e-9)  # optical axis -> +x

    local = np.zeros(9)
    mujoco.mju_quat2Mat(local, head_model.cam_quat[cam_id])
    expected_local = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(local.reshape(3, 3), expected_local, atol=1e-9)  # xyaxes 0 -1 0 1 0 0


# --- set_target & target_bearing ---


@pytest.mark.parametrize(
    "bad",
    [(math.nan, 0.0, 0.3), (0.5, math.inf, 0.3), (0.5, 0.0, -math.inf), (0.5, 0.0)],
)
def test_set_target_rejects_invalid(head_model: mujoco.MjModel, bad: tuple) -> None:
    with pytest.raises(ValueError):
        set_target(SimHAL(head_model), bad)


def test_set_target_moves_mocap(head_model: mujoco.MjModel) -> None:
    hal = SimHAL(head_model)
    set_target(hal, (0.5, -0.1, 0.3))
    assert np.allclose(hal.data.xpos[head_model.body(TARGET_BODY).id], (0.5, -0.1, 0.3))


def test_target_bearing_sign_conventions(head_model: mujoco.MjModel) -> None:
    hal = SimHAL(head_model)
    set_target(hal, _ahead(hal, 0.5, 0.0, 0.0))
    straight = target_bearing(hal)
    assert straight.az == pytest.approx(0.0, abs=1e-6)
    assert straight.el == pytest.approx(0.0, abs=1e-6)

    set_target(hal, _ahead(hal, 0.5, 0.2, 0.0))
    left = target_bearing(hal)
    assert left.az == pytest.approx(math.atan2(0.2, 0.5), abs=1e-6)
    assert left.el == pytest.approx(0.0, abs=1e-6)
    assert left.audio_az > 0.0

    set_target(hal, _ahead(hal, 0.5, 0.0, 0.2))
    up = target_bearing(hal)
    assert up.el == pytest.approx(math.atan2(0.2, 0.5), abs=1e-6)
    assert up.az == pytest.approx(0.0, abs=1e-6)

    set_target(hal, _ahead(hal, 0.5, -0.2, -0.2))
    right_down = target_bearing(hal)
    assert right_down.az < 0.0 and right_down.el < 0.0 and right_down.audio_az < 0.0


def test_audio_az_quantized_and_seed_deterministic(head_model: mujoco.MjModel) -> None:
    hal = SimHAL(head_model)
    set_target(hal, _ahead(hal, 0.5, 0.17, 0.0))
    bin_rad = math.radians(10.0)
    for seed in range(20):
        a = target_bearing(hal, np.random.default_rng(seed))
        b = target_bearing(hal, np.random.default_rng(seed))
        assert a == b
        assert math.isclose(a.audio_az, round(a.audio_az / bin_rad) * bin_rad, abs_tol=1e-12)
    clean = target_bearing(hal).audio_az
    assert math.isclose(clean, round(clean / bin_rad) * bin_rad, abs_tol=1e-12)


# --- vision (synthetic, always runs) ---


def _canvas(h: int = 120, w: int = 160) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_detect_centroid_center() -> None:
    img = _canvas()
    img[50:70, 70:90] = (240, 30, 30)
    u, v = detect_centroid(img)
    assert u == pytest.approx(0.0, abs=1e-9)
    assert v == pytest.approx(0.0, abs=1e-9)


def test_detect_centroid_off_center_exact() -> None:
    img = _canvas()
    img[10:20, 20:40] = (200, 20, 20)
    u, v = detect_centroid(img)
    assert u == pytest.approx((29.5 + 0.5) / 160 * 2 - 1)
    assert v == pytest.approx((14.5 + 0.5) / 120 * 2 - 1)
    assert u < 0.0 and v < 0.0


def test_detect_centroid_no_red_returns_none() -> None:
    assert detect_centroid(_canvas()) is None
    img = _canvas()
    img[:] = (220, 220, 220)  # bright but not red-dominant
    img[0:10, 0:10] = (100, 10, 10)  # red-dominant but too dark
    assert detect_centroid(img) is None


def test_detect_centroid_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        detect_centroid(np.zeros((120, 160), dtype=np.uint8))


def test_pixel_to_bearing_signs_and_values() -> None:
    assert pixel_to_bearing(0.0, 0.0, 45.0, 160, 120) == pytest.approx((0.0, 0.0))
    tan_hy = math.tan(math.radians(22.5))
    az, el = pixel_to_bearing(0.5, 0.5, 45.0, 160, 120)
    assert az == pytest.approx(-math.atan(0.5 * tan_hy * 160 / 120))
    assert el == pytest.approx(-math.atan(0.5 * tan_hy))
    az, el = pixel_to_bearing(-0.5, -0.5, 45.0, 160, 120)
    assert az > 0.0 and el > 0.0
    for bad in ((math.nan, 0.0, 45.0), (0.0, math.inf, 45.0), (0.0, 0.0, 180.0)):
        with pytest.raises(ValueError):
            pixel_to_bearing(*bad, 160, 120)


def test_rendered_target_matches_bearing(head_model: mujoco.MjModel) -> None:
    hal = SimHAL(head_model)
    frames = FrameSource(head_model)
    try:
        if not frames.available:
            pytest.skip("Offscreen GL renderer unavailable")
        fovy = float(head_model.cam_fovy[head_model.camera(CAM_NAME).id])

        set_target(hal, _ahead(hal, 0.5, 0.0, 0.0))
        rgb = frames.render(hal.data)
        assert rgb is not None and rgb.shape == (frames.height, frames.width, 3)
        centre = detect_centroid(rgb)
        assert centre is not None
        assert abs(centre[0]) < 0.15 and abs(centre[1]) < 0.15

        set_target(hal, _ahead(hal, 0.5, 0.15, 0.0))
        rgb = frames.render(hal.data)
        assert rgb is not None
        left = detect_centroid(rgb)
        assert left is not None and left[0] < 0.0
        az, _ = pixel_to_bearing(*left, fovy, frames.width, frames.height)
        assert az == pytest.approx(target_bearing(hal).az, abs=0.03)
    finally:
        frames.close()


def test_frame_source_rejects_unknown_camera(head_model: mujoco.MjModel) -> None:
    with pytest.raises(ValueError):
        FrameSource(head_model, camera="no_such_cam")


def test_frame_source_render_failure_degrades_to_none(
    head_model: mujoco.MjModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _BrokenRenderer:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def update_scene(self, *_args, **_kwargs) -> None:
            raise RuntimeError("GL context lost")

        def close(self) -> None:
            pass

    monkeypatch.setattr(mujoco, "Renderer", _BrokenRenderer)
    frames = FrameSource(head_model)
    assert frames.available
    assert frames.render(SimHAL(head_model).data) is None
    assert not frames.available
    frames.close()


# --- expressions ---


def test_expression_player_for_hal_uses_hal_limits(head_model: mujoco.MjModel) -> None:
    hal = SimHAL(head_model)
    player = ExpressionPlayer.for_hal(hal, blend_s=0.25)
    assert player.limits == _limits(hal)
    assert player.blend_s == 0.25
    assert ExpressionPlayer.for_hal(hal).blend_s == 0.5
    reference = ExpressionPlayer(_limits(hal), blend_s=0.25)
    for p in (player, reference):
        p.set_expression("happy", now_s=0.1)
    for t in (0.0, 0.2, 0.4, 1.3):
        assert player.targets(t) == reference.targets(t)


def test_unknown_expression_raises(head_model: mujoco.MjModel) -> None:
    player = ExpressionPlayer(_limits(SimHAL(head_model)))
    with pytest.raises(ValueError):
        player.set_expression("angry")
    assert player.current == "idle"


def _play(
    model: mujoco.MjModel, schedule: tuple[tuple[float, str], ...], duration_s: float
) -> tuple[RolloutResult, float]:
    """Run an expression schedule; return the rollout and worst head/antenna limit overshoot."""
    hal = SimHAL(model)
    limits = _limits(hal)
    player = ExpressionPlayer(limits)
    base = player.controller()
    pending = list(schedule)
    overshoot = 0.0

    def _ctrl(targets: dict[str, float], obs: Obs, dt: float) -> dict[str, float]:
        nonlocal overshoot
        while pending and obs.t >= pending[0][0]:
            player.set_expression(pending.pop(0)[1], now_s=obs.t)
        out = base(targets, obs, dt)
        assert set(out) == set(JOINTS)
        for j in HEAD_AND_ANTENNA_JOINTS:
            lo, hi = limits[j]
            overshoot = max(overshoot, lo - out[j], out[j] - hi)
        return out

    return run_standing_rollout(hal, _ctrl, duration_s=duration_s, pushes=()), overshoot


def _assert_safe(res: RolloutResult, overshoot: float) -> None:
    assert overshoot <= 0.0
    assert res.peak_pct < MAX_PEAK_PCT, (res.peak_pct, res.peak_joint)
    assert res.rms_pct < MAX_RMS_PCT, (res.rms_pct, res.rms_joint)
    assert not res.fell and not res.self_col and not res.warned
    assert res.passed


@pytest.mark.parametrize("name", EXPRESSIONS)
def test_expression_passes_gates_with_mg90s_est(head_model: mujoco.MjModel, name: str) -> None:
    _assert_safe(*_play(head_model, ((0.0, name),), _EXPR_S))


def test_expression_transition_sweep_passes_gates(head_model: mujoco.MjModel) -> None:
    _assert_safe(*_play(head_model, _TRANSITIONS, _TRANSITIONS[-1][0] + 1.0))


@pytest.mark.parametrize("name", EXPRESSIONS)
def test_expression_default_antenna_params_fail_on_stall(
    default_head_model: mujoco.MjModel, name: str
) -> None:
    res, overshoot = _play(default_head_model, ((0.0, name),), _EXPR_S)
    assert overshoot <= 0.0
    assert not res.passed
    assert res.peak_pct >= MAX_PEAK_PCT
    assert res.peak_joint in ANTENNA_JOINTS
    assert not res.fell and not res.self_col and not res.warned


def test_expression_targets_saturate_at_narrow_limits() -> None:
    narrow = {j: (-0.01, 0.01) for j in HEAD_AND_ANTENNA_JOINTS}
    player = ExpressionPlayer(narrow, blend_s=0.5)
    seen: list[float] = []
    for t_switch, name in _TRANSITIONS:
        for t in np.linspace(t_switch - 1.0, t_switch, 26)[:-1]:
            seen.extend(player.targets(float(t)).values())
        player.set_expression(name, now_s=t_switch)
    for t in np.linspace(4.0, 9.0, 101):
        seen.extend(player.targets(float(t)).values())
    arr = np.asarray(seen)
    assert np.all(np.abs(arr) <= 0.01)
    assert np.any(np.isclose(np.abs(arr), 0.01))
