"""Tests for sim.gait: GaitSpec validation, periodic reference gait geometry, and gait lab gates."""

import math

import mujoco
import numpy as np
import pytest

from scripts.gait_lab import SUITE, run_lab
from sim.duck import build_model
from sim.gait import GaitSpec, ReferenceGait, generate_gait, inspect_gait
from sim.hal import ANTENNA_JOINTS, HEAD_JOINTS, JOINTS, STS3215_MAX_VEL_RAD_S, pack_joints
from sim.lqr import settle

_SIDES = ("left", "right")


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_model("position")


@pytest.fixture(scope="module")
def gait(model: mujoco.MjModel) -> ReferenceGait:
    return generate_gait(model, GaitSpec())


def _interior_stance(contacts: np.ndarray, side: int) -> np.ndarray:
    """Frame indices where the foot and both periodic neighbours are in stance."""
    c = contacts[:, side]
    return np.flatnonzero(c & np.roll(c, 1) & np.roll(c, -1))


def _foot_yaw(model: mujoco.MjModel, gait: ReferenceGait) -> np.ndarray:
    """Forward-kinematic foot yaw (n, 2) from the foot x-axis column, base at settled pose."""
    eq = settle(model)
    ids = [model.body(f"{side}_foot").id for side in _SIDES]
    yaw = np.zeros((gait.qpos.shape[0], len(ids)))
    for k, q in enumerate(gait.qpos):
        eq.data.qpos[eq.qpos_adr] = q * eq.signs + eq.offsets
        mujoco.mj_kinematics(model, eq.data)
        for s, fid in enumerate(ids):
            r = eq.data.xmat[fid].reshape(3, 3)
            yaw[k, s] = math.atan2(r[1, 0], r[0, 0])
    return yaw


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vx": float("nan")},
        {"vy": float("inf")},
        {"vyaw": -float("inf")},
        {"vx": True},
        {"vy": np.bool_(False)},
        {"vx": "0.1"},
        {"vyaw": None},
        {"period": float("nan")},
        {"period": 0.0},
        {"period": -0.8},
        {"step_height": -1e-6},
        {"step_height": float("inf")},
        {"double_support": -0.01},
        {"double_support": 1.0},
        {"double_support": float("nan")},
        {"sway_y": -1e-6},
        {"sway_y": True},
        {"fps": 50.0},
        {"fps": 1.5},
        {"fps": True},
        {"fps": np.bool_(True)},
        {"fps": 0},
        {"fps": -50},
        {"period": 0.14, "fps": 50},
        {"period": 0.8, "fps": 9},
    ],
)
def test_gait_spec_rejects_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        GaitSpec(**kwargs)


def test_gait_spec_accepts_boundaries_and_coerces_types() -> None:
    spec = GaitSpec(
        vx=np.float32(0.1),
        period=np.float64(0.16),
        step_height=0,
        double_support=0.0,
        sway_y=0,
        fps=np.int64(50),
    )
    assert round(spec.period * spec.fps) == 8
    assert type(spec.fps) is int and type(spec.vx) is float and type(spec.step_height) is float
    assert GaitSpec(period=0.8, fps=10).fps == 10
    defaults = GaitSpec()
    assert (defaults.period, defaults.step_height, defaults.double_support) == (0.8, 0.010, 0.2)
    assert (defaults.sway_y, defaults.fps) == (0.010, 50)


def test_shapes_and_read_only_arrays(model: mujoco.MjModel) -> None:
    spec = GaitSpec(period=0.8, fps=47)
    g = generate_gait(model, spec)
    n = round(spec.period * spec.fps)
    assert n == 38
    assert g.qpos.shape == (n, len(JOINTS)) and g.qvel.shape == (n, len(JOINTS))
    assert g.foot_pos.shape == (n, 2, 3)
    assert g.contacts.shape == (n, 2) and g.contacts.dtype == np.bool_
    for arr in (g.qpos, g.qvel, g.foot_pos, g.contacts):
        assert not arr.flags.writeable
        assert np.all(np.isfinite(arr))
    with pytest.raises(ValueError):
        g.qpos[0, 0] = 1.0
    with pytest.raises(ValueError):
        g.qvel[:] = 0.0
    with pytest.raises(ValueError):
        g.foot_pos[0, 0, 2] += 1.0
    with pytest.raises(ValueError):
        g.contacts[0, 0] = False


def test_reference_gait_copies_inputs(gait: ReferenceGait) -> None:
    src = np.array(gait.qpos)
    g = ReferenceGait(
        gait.spec, src, gait.qvel, gait.foot_pos, gait.contacts, 0.0, 0.0, 0.0, 0.0
    )
    src[:] = 99.0
    assert np.array_equal(g.qpos, gait.qpos)


def test_frame_periodic_interpolation_and_wrap(gait: ReferenceGait) -> None:
    period = gait.spec.period
    n = gait.qpos.shape[0]
    for k in (0, 1, n // 4, n // 2, n - 1):
        f = gait.frame(k * period / n)
        np.testing.assert_allclose(f.qpos, gait.qpos[k], atol=1e-9)
        np.testing.assert_allclose(f.qvel, gait.qvel[k], atol=1e-9)
        np.testing.assert_allclose(f.foot_pos, gait.foot_pos[k], atol=1e-12)
        assert np.array_equal(f.contacts, gait.contacts[k])

    for t in (0.0, 0.0137, 0.31, 0.5 * period, 0.79):
        f0 = gait.frame(t)
        for shift in (period, 3.0 * period, -period):
            f1 = gait.frame(t + shift)
            np.testing.assert_allclose(f1.qpos, f0.qpos, atol=1e-9)
            np.testing.assert_allclose(f1.foot_pos, f0.foot_pos, atol=1e-12)
            assert np.array_equal(f1.contacts, f0.contacts)
            assert abs(f1.phase - f0.phase) < 1e-9
        assert 0.0 <= f0.phase < 1.0

    mid = gait.frame((n - 0.5) * period / n)
    np.testing.assert_allclose(mid.qpos, 0.5 * (gait.qpos[-1] + gait.qpos[0]), atol=1e-9)
    end = gait.frame(period * (1.0 - 1e-12))
    np.testing.assert_allclose(end.qpos, gait.qpos[0], atol=1e-6)

    step = np.abs(np.diff(gait.qpos, axis=0)).max()
    seam = np.abs(gait.qpos[0] - gait.qpos[-1]).max()
    assert seam <= step + 1e-9

    frame_out = gait.frame(0.1)
    frame_out.contacts[:] = False
    assert np.array_equal(gait.frame(0.1).contacts, gait.contacts[round(0.1 / period * n)])

    for bad in (float("nan"), float("inf"), -float("inf"), True, np.bool_(False), "0.1", None):
        with pytest.raises(ValueError):
            gait.frame(bad)


def test_qvel_is_periodic_central_difference(model: mujoco.MjModel) -> None:
    spec = GaitSpec(vx=0.05, period=0.8, fps=47)
    g = generate_gait(model, spec)
    dt = spec.period / g.qpos.shape[0]
    assert abs(dt - 1.0 / spec.fps) > 1e-4
    expected = (np.roll(g.qpos, -1, axis=0) - np.roll(g.qpos, 1, axis=0)) / (2.0 * dt)
    np.testing.assert_allclose(g.qvel, expected, atol=1e-12)
    np.testing.assert_allclose(g.qvel[0], (g.qpos[1] - g.qpos[-1]) / (2.0 * dt), atol=1e-12)


@pytest.mark.parametrize(
    ("double_support", "fps"), [(0.0, 50), (0.2, 50), (0.2, 47), (0.4, 60)]
)
def test_contact_schedule(model: mujoco.MjModel, double_support: float, fps: int) -> None:
    g = generate_gait(model, GaitSpec(double_support=double_support, fps=fps))
    n = g.qpos.shape[0]
    c = g.contacts
    assert c.any(axis=1).all()
    stance_frac = c.mean(axis=0)
    np.testing.assert_allclose(stance_frac, 0.5 + 0.5 * double_support, atol=1.0 / n + 1e-12)
    # Two double-support windows per cycle: each may gain/lose one boundary frame.
    assert abs(c.all(axis=1).mean() - double_support) <= 2.0 / n + 1e-12
    assert np.array_equal(c[round(0.25 * n)], [False, True])
    assert np.array_equal(c[round(0.75 * n)], [True, False])
    assert c[0].all() == (double_support > 0.0)
    if n % 2 == 0:
        assert np.array_equal(c[:, 0], np.roll(c[:, 1], n // 2))


def test_sway_shifts_feet_toward_plus_y_at_quarter_phase(gait: ReferenceGait) -> None:
    n = gait.qpos.shape[0]
    assert n % 4 == 0
    mean_y = gait.foot_pos[:, :, 1].mean(axis=1)
    assert abs((mean_y[n // 4] - mean_y[0]) - gait.spec.sway_y) < 1e-4
    assert abs((mean_y[3 * n // 4] - mean_y[0]) + gait.spec.sway_y) < 1e-4
    assert gait.contacts[n // 4, 1] and not gait.contacts[n // 4, 0]


def test_zero_step_height_keeps_feet_world_fixed(model: mujoco.MjModel) -> None:
    spec = GaitSpec(step_height=0.0)
    g = generate_gait(model, spec)
    n = g.qpos.shape[0]
    phi = np.arange(n) / n
    world = np.array(g.foot_pos)
    world[:, :, 1] -= spec.sway_y * np.sin(2.0 * np.pi * phi)[:, None]
    assert np.abs(world - world[0]).max() < 1e-6

    il, ir = JOINTS.index("left_hip_roll"), JOINTS.index("right_hip_roll")
    for k in (n // 4, 3 * n // 4):
        d_left = g.qpos[k, il] - g.qpos[0, il]
        d_right = g.qpos[k, ir] - g.qpos[0, ir]
        assert abs(d_left) > 1e-2 and abs(d_right) > 1e-2
        assert np.sign(d_left) == np.sign(d_right)
    assert np.sign(g.qpos[n // 4, il] - g.qpos[0, il]) == -np.sign(
        g.qpos[3 * n // 4, il] - g.qpos[0, il]
    )


def test_null_spec_is_constant(model: mujoco.MjModel) -> None:
    g = generate_gait(model, GaitSpec(step_height=0.0, sway_y=0.0))
    assert np.abs(g.qpos - g.qpos[0]).max() < 1e-12
    assert np.abs(g.foot_pos - g.foot_pos[0]).max() < 1e-12
    assert np.abs(g.qvel).max() < 1e-12  # Linux libm leaves ~1e-14 IK noise


def test_no_slip_in_stance(model: mujoco.MjModel) -> None:
    walk = generate_gait(model, dict(SUITE)["walk_fwd"])
    dt = walk.spec.period / walk.qpos.shape[0]
    vx = (np.roll(walk.foot_pos[:, :, 0], -1, 0) - np.roll(walk.foot_pos[:, :, 0], 1, 0)) / (
        2.0 * dt
    )
    for s in range(2):
        idx = _interior_stance(walk.contacts, s)
        assert idx.size >= walk.qpos.shape[0] // 3
        np.testing.assert_allclose(vx[idx, s], -walk.spec.vx, atol=1e-6)

    turn = generate_gait(model, dict(SUITE)["turn"])
    dt = turn.spec.period / turn.qpos.shape[0]
    yaw = _foot_yaw(model, turn)
    d_yaw = np.roll(yaw, -1, axis=0) - yaw
    for s in range(2):
        c = turn.contacts[:, s]
        idx = np.flatnonzero(c & np.roll(c, -1))
        assert idx.size >= turn.qpos.shape[0] // 3
        np.testing.assert_allclose(d_yaw[idx, s], -turn.spec.vyaw * dt, atol=1e-5)


@pytest.mark.parametrize("name", [name for name, _ in SUITE])
def test_suite_row_passes_kinematic_gates(model: mujoco.MjModel, name: str) -> None:
    spec = dict(SUITE)[name]
    g = generate_gait(model, spec)
    r = inspect_gait(model, g, open_loop_s=0.0)
    assert r.kinematic_passed
    assert r.within_limits and r.min_limit_margin_rad >= 0.0 and not r.self_col
    assert r.max_joint_vel < STS3215_MAX_VEL_RAD_S
    assert r.ik_pos_err_m < 1e-4 and g.ik_pos_err_m < 1e-4
    assert r.ik_ori_err_rad < 1e-3 and g.ik_ori_err_rad < 1e-3
    assert r.closure_err_rad < 1e-4 and g.closure_err_rad < 1e-4
    assert 0.8 * spec.step_height <= r.clearance_m <= spec.step_height + 1e-6
    assert abs(r.clearance_m - spec.step_height) < 1e-6
    assert np.isfinite(r.max_foot_roll_rad) and r.max_foot_roll_rad >= 0.0
    swing_z = g.foot_pos[:, :, 2] - g.foot_pos[0, :, 2]
    for s in range(2):
        assert np.abs(swing_z[g.contacts[:, s], s]).max() < 1e-6


def test_brief_defaults_fail_on_knee_velocity_only(model: mujoco.MjModel) -> None:
    g = generate_gait(model, GaitSpec(period=0.6, step_height=0.03, sway_y=0.015))
    r = inspect_gait(model, g, open_loop_s=0.0)
    assert not r.kinematic_passed
    assert r.max_joint_vel >= STS3215_MAX_VEL_RAD_S
    assert "knee" in JOINTS[int(np.argmax(np.abs(g.qvel).max(axis=0)))]
    assert r.within_limits and not r.self_col
    assert r.closure_err_rad < 1e-4 and r.ik_pos_err_m < 1e-4 and r.ik_ori_err_rad < 1e-3
    assert r.clearance_m >= 0.8 * g.spec.step_height


def test_open_loop_probe_deterministic_and_mode_guarded(
    model: mujoco.MjModel, gait: ReferenceGait
) -> None:
    r1 = inspect_gait(model, gait, open_loop_s=1.0)
    r2 = inspect_gait(model, gait, open_loop_s=1.0)
    assert all(np.isfinite(float(v)) for v in r1)
    assert r1 == r2
    assert 0.0 <= r1.open_loop_survived_s <= 1.0
    assert 0.0 <= r1.open_loop_rms_pct <= r1.open_loop_peak_pct
    if not r1.open_loop_fell:
        assert r1.open_loop_survived_s == 1.0

    with pytest.raises(ValueError, match="Mode B"):
        inspect_gait(build_model("motor"), gait)
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            inspect_gait(model, gait, open_loop_s=bad)


def test_targets_pack_and_zero_head_antennas(gait: ReferenceGait) -> None:
    zeroed = [JOINTS.index(j) for j in (*HEAD_JOINTS, *sorted(ANTENNA_JOINTS))]
    assert np.all(gait.qpos[:, zeroed] == 0.0) and np.all(gait.qvel[:, zeroed] == 0.0)
    for t in (0.0, 0.123, 0.4, 0.799, 5.55, -0.3):
        tgt = gait.targets(t)
        vec = pack_joints(tgt)
        np.testing.assert_array_equal(vec, gait.frame(t).qpos)
        assert all(tgt[j] == 0.0 for j in (*HEAD_JOINTS, *ANTENNA_JOINTS))


def test_gait_lab_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_lab() == 0
    out = capsys.readouterr().out
    assert "Overall: PASS" in out
    for name, _ in SUITE:
        assert any(line.startswith(name) and "| PASS" in line for line in out.splitlines())
