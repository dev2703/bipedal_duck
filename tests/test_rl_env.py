# SPDX-License-Identifier: Apache-2.0
"""Tests for the frozen RL contract (rl.spec), VecDuckEnv (rl.env), and ONNX export."""

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rl.env import VecDuckEnv, _compute_reward
from rl.eval_sim2sim import CAD_HEAD_KG
from rl.policy import NumpyPolicy
from rl.spec import (
    ACTION_DIM,
    ACTION_SCALE,
    COMMANDS,
    CROUCH_LEG,
    GAIT_PERIOD_S,
    LEG_IDX,
    LEG_JOINTS,
    OBS_DIM,
    GaitTable,
    ObsNoise,
    Sim2Real,
    apply_residual,
    base_targets,
    build_obs,
    make_reference_gaits,
    ref_targets,
)
from rl.train_modal import ARTIFACTS_DIR, _compute_gae, _parse_args
from sim.duck import build_model
from sim.hal import ANTENNA_JOINTS, CROUCH_POSE, HEAD_JOINTS, JOINTS, RAMP_S, Obs, SimHAL
from sim.lqr import settle
from sim.rollout import PUSH_DUR_S

# 41-dim obs layout: proj_g | gyro | leg_q - crouch | leg_qd | prev_a | phase(sin, cos) | cmd.
Q, QD, PREV, PHASE, CMD = slice(6, 16), slice(16, 26), slice(26, 36), slice(36, 38), slice(38, 41)
FAST = {"payloads_kg": (0.0,)}
EP_KEYS = set("return length peak_pct rms_pct dist_x fell self_col cmd_vx".split())
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_model("position")


@pytest.fixture
def hal(model: mujoco.MjModel) -> SimHAL:
    return SimHAL(model)


def _obs(hal: SimHAL, t_rel: float = 0.0) -> np.ndarray:
    return build_obs(hal.read_obs(), np.zeros(ACTION_DIM), t_rel, (0, 0, 0))


# --- rl.spec ---------------------------------------------------------------------------------


def test_contract_dims_and_leg_index() -> None:
    assert (OBS_DIM, ACTION_DIM) == (41, 10)
    assert len(LEG_IDX) == len(set(LEG_IDX)) == ACTION_DIM
    assert LEG_JOINTS == tuple(JOINTS[i] for i in LEG_IDX)
    non_leg = set(HEAD_JOINTS) | ANTENNA_JOINTS
    assert not non_leg & set(LEG_JOINTS)
    assert set(LEG_JOINTS) | non_leg == set(JOINTS)
    assert all(j.startswith(("left_", "right_")) and "antenna" not in j for j in LEG_JOINTS)


def test_obs_imu_upright_at_rest_and_tilted(model: mujoco.MjModel) -> None:
    eq = settle(model, expected_mode="position")
    rest = eq.read_obs()
    np.testing.assert_allclose(rest.gravity, (0.0, 0.0, -1.0), atol=0.05)
    np.testing.assert_allclose(rest.gyro, 0.0, atol=1e-9)
    np.testing.assert_allclose(_obs(eq)[:6], np.concatenate([rest.gravity, rest.gyro]), atol=1e-7)

    eq.data.qpos[3:7] = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0)  # +90 deg about x
    np.testing.assert_allclose(eq.read_obs().gravity, (0.0, -1.0, 0.0), atol=1e-9)


def test_build_obs_layout_and_dtype(hal: SimHAL) -> None:
    prev_a = np.linspace(-1.0, 1.0, ACTION_DIM)
    obs = build_obs(hal.read_obs(), prev_a, 0.0, COMMANDS["walk"])
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    np.testing.assert_allclose(obs[PREV], prev_a, atol=1e-6)
    np.testing.assert_allclose(obs[CMD], COMMANDS["walk"], atol=1e-7)
    np.testing.assert_allclose(obs[PHASE], (0.0, 1.0), atol=1e-7)


def test_build_obs_matches_hal_logical_signs(hal: SimHAL) -> None:
    rng = np.random.default_rng(3)
    for name in JOINTS:
        i = hal.index[name]
        hal.data.qpos[hal.qpos_adr[i]] = rng.uniform(-0.3, 0.3)
        hal.data.qvel[hal.dof_adr[i]] = rng.uniform(-2.0, 2.0)
    mujoco.mj_forward(hal.model, hal.data)

    obs, ref = _obs(hal), hal.read_obs()
    np.testing.assert_allclose(obs[Q], ref.qpos[list(LEG_IDX)] - CROUCH_LEG, atol=1e-6)
    np.testing.assert_allclose(obs[QD], ref.qvel[list(LEG_IDX)], atol=1e-6)

    for name, sign in (("right_hip_pitch", -1.0), ("left_hip_pitch", 1.0)):
        k, i = LEG_JOINTS.index(name), hal.index[name]
        raw_q, raw_qd = hal.data.qpos[hal.qpos_adr[i]], hal.data.qvel[hal.dof_adr[i]]
        assert obs[Q][k] == pytest.approx(sign * raw_q - CROUCH_POSE[name], abs=1e-6)
        assert obs[QD][k] == pytest.approx(sign * raw_qd, abs=1e-6)
    assert LEG_JOINTS.index("right_hip_pitch") + Q.start == 13


def test_build_obs_phase_wraps_at_gait_period(hal: SimHAL) -> None:
    assert GAIT_PERIOD_S == 0.5
    np.testing.assert_allclose(_obs(hal, 0.125)[PHASE], (1.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(_obs(hal, 0.25)[PHASE], (0.0, -1.0), atol=1e-6)
    for t in (0.0, 0.125, 0.35):
        np.testing.assert_allclose(_obs(hal, t + 0.5)[PHASE], _obs(hal, t)[PHASE], atol=1e-6)
        np.testing.assert_allclose(_obs(hal, t + 5.0)[PHASE], _obs(hal, t)[PHASE], atol=1e-5)


@pytest.mark.parametrize(
    ("prev_a", "t_rel", "cmd", "period"),
    [
        (np.zeros(ACTION_DIM - 1), 0.0, (0, 0, 0), 0.8),
        (np.full(ACTION_DIM, np.nan), 0.0, (0, 0, 0), 0.8),
        (np.zeros(ACTION_DIM, dtype=bool), 0.0, (0, 0, 0), 0.8),
        (np.zeros(ACTION_DIM), 0.0, (0, 0), 0.8),
        (np.zeros(ACTION_DIM), 0.0, (0, math.inf, 0), 0.8),
        (np.zeros(ACTION_DIM), -0.01, (0, 0, 0), 0.8),
        (np.zeros(ACTION_DIM), math.nan, (0, 0, 0), 0.8),
        (np.zeros(ACTION_DIM), True, (0, 0, 0), 0.8),
        (np.zeros(ACTION_DIM), 0.0, (0, 0, 0), 0.0),
        (np.zeros(ACTION_DIM), 0.0, (0, 0, 0), -0.8),
    ],
)
def test_build_obs_rejects_bad_inputs(hal: SimHAL, prev_a, t_rel, cmd, period) -> None:
    with pytest.raises(ValueError):
        build_obs(hal.read_obs(), prev_a, t_rel, cmd, period)


_ZQ = np.zeros(len(JOINTS))
_HW_OBS = Obs(
    t=0.0,
    qpos=_ZQ,
    qvel=_ZQ,
    torque=_ZQ,
    root_z=None,
    trunk_up_z=0.9,
    gravity=np.array([0.1, -0.2, -0.9]),
    gyro=np.array([0.5, -0.25, 1.5]),
)


def test_build_obs_copies_obs_gravity_and_gyro() -> None:
    out = build_obs(_HW_OBS, np.zeros(ACTION_DIM), 0.0, COMMANDS["stand"])
    np.testing.assert_allclose(out[:3], _HW_OBS.gravity, atol=1e-7)
    np.testing.assert_allclose(out[3:6], _HW_OBS.gyro, atol=1e-7)
    np.testing.assert_allclose(out[Q], -CROUCH_LEG, atol=1e-7)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("gravity", None, "obs.gravity"),
        ("gyro", None, "obs.gyro"),
        ("gravity", np.zeros(2), "obs.gravity"),
        ("gravity", np.zeros((3, 1)), "obs.gravity"),
        ("gravity", np.array([0.0, np.nan, -1.0]), "obs.gravity"),
        ("gravity", np.array([True, False, True]), "obs.gravity"),
        ("gyro", np.zeros(4), "obs.gyro"),
        ("gyro", np.array([0.0, np.inf, 0.0]), "obs.gyro"),
        ("gyro", [0.0, True, 0.0], "obs.gyro"),
    ],
)
def test_build_obs_rejects_missing_or_bad_imu(field: str, value, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build_obs(replace(_HW_OBS, **{field: value}), np.zeros(ACTION_DIM), 0.0, (0, 0, 0))


def test_ref_targets_commands(model: mujoco.MjModel) -> None:
    gaits = make_reference_gaits(model)
    assert COMMANDS == {"stand": (0.0, 0.0, 0.0), "walk": (0.10, 0.0, 0.0)}

    stand = ref_targets(1.23, COMMANDS["stand"], gaits)
    assert stand == {j: CROUCH_POSE.get(j, 0.0) for j in JOINTS}

    walk_a, walk_b = (ref_targets(t, COMMANDS["walk"], gaits) for t in (0.1, 0.5))
    assert set(walk_a) >= set(LEG_JOINTS)
    assert all(math.isfinite(v) for v in walk_a.values())
    assert any(abs(walk_a[j] - walk_b[j]) > 1e-3 for j in LEG_JOINTS)

    for cmd in ((0.2, 0.0, 0.0), (0.0, 0.1, 0.0), (0.1, 0.0, 0.5)):
        with pytest.raises(ValueError, match="Unknown command"):
            ref_targets(0.0, cmd, gaits)
    with pytest.raises(ValueError, match="walk"):
        ref_targets(0.0, COMMANDS["walk"], {})
    with pytest.raises(ValueError):
        ref_targets(-1.0, COMMANDS["stand"], gaits)


def test_base_targets_ramps_crouch_to_reference(model: mujoco.MjModel) -> None:
    gaits, walk = make_reference_gaits(model), COMMANDS["walk"]
    crouch = {j: CROUCH_POSE.get(j, 0.0) for j in JOINTS}
    assert base_targets(0.0, walk, gaits) == pytest.approx(crouch, abs=1e-12)
    for t in (RAMP_S, 2.0 * RAMP_S):
        assert base_targets(t, walk, gaits) == pytest.approx(ref_targets(t, walk, gaits), abs=1e-12)
    half, ref = base_targets(0.5 * RAMP_S, walk, gaits), ref_targets(0.5 * RAMP_S, walk, gaits)
    assert half == pytest.approx({j: 0.5 * (crouch[j] + ref[j]) for j in JOINTS}, abs=1e-12)
    assert any(abs(ref[j] - crouch[j]) > 1e-3 for j in LEG_JOINTS)  # walk ref != crouch


def test_apply_residual_clips_scales_legs_and_zeroes_head() -> None:
    base = {j: 0.3 for j in JOINTS}
    action = np.array([2.0, -3.0, 0.5, -0.5, 1.0, 0.0, 0.1, -1.0, 7.0, -0.2])
    out = apply_residual(base, action)
    assert set(out) == set(JOINTS)
    for j, a in zip(LEG_JOINTS, np.clip(action, -1.0, 1.0), strict=True):
        assert out[j] == pytest.approx(0.3 + ACTION_SCALE * a)
    assert ACTION_SCALE == 0.25
    assert all(out[j] == 0.0 for j in (*HEAD_JOINTS, *ANTENNA_JOINTS))


def test_apply_residual_rejects_missing_and_non_finite() -> None:
    base = {j: 0.0 for j in LEG_JOINTS}
    with pytest.raises(ValueError, match="right_knee"):
        apply_residual({k: v for k, v in base.items() if k != "right_knee"}, np.zeros(ACTION_DIM))
    with pytest.raises(ValueError):
        apply_residual({**base, "left_knee": math.nan}, np.zeros(ACTION_DIM))
    for bad in (np.full(ACTION_DIM, np.nan), np.zeros(ACTION_DIM + 1), np.zeros((1, ACTION_DIM))):
        with pytest.raises(ValueError):
            apply_residual(base, bad)


# --- rl.spec.GaitTable (pure-NumPy deployable gait sidecar) ---------------------------------


@pytest.fixture(scope="module")
def ref_gait(model: mujoco.MjModel):
    return make_reference_gaits(model)["walk"]


def _table(n: int = 7, period: float = 0.4) -> GaitTable:
    return GaitTable(period, np.random.default_rng(2).uniform(-0.5, 0.5, (n, len(JOINTS))))


def _assert_targets_close(a: dict[str, float], b: dict[str, float], tol: float = 1e-12) -> None:
    assert list(a) == list(b) == list(JOINTS)
    assert max(abs(a[j] - b[j]) for j in JOINTS) < tol


def test_gait_table_from_reference_matches_reference_gait(ref_gait) -> None:
    table = GaitTable.from_reference(ref_gait)
    period = ref_gait.spec.period
    assert table.period == period == GAIT_PERIOD_S
    np.testing.assert_array_equal(table.qpos, ref_gait.qpos)
    for t in (0.0, 0.123, period, 3.7 * period, 0.5 * period, period - 1e-9, 17.0):
        _assert_targets_close(table.targets(t), ref_gait.targets(t))


def test_gait_table_interpolates_and_wraps() -> None:
    table = _table(n=4, period=0.4)
    q = table.qpos
    _assert_targets_close(table.targets(0.0), dict(zip(JOINTS, q[0], strict=True)))
    _assert_targets_close(table.targets(0.1), dict(zip(JOINTS, q[1], strict=True)))
    mid = 0.5 * (q[3] + q[0])  # last sample blends back into the first (periodic wrap)
    _assert_targets_close(table.targets(0.35), dict(zip(JOINTS, mid, strict=True)))
    for t in (0.05, 0.27):
        _assert_targets_close(table.targets(t + 0.4), table.targets(t), tol=1e-9)
        _assert_targets_close(table.targets(t + 4.0), table.targets(t), tol=1e-9)


def test_gait_table_dict_round_trip_is_exact_and_read_only() -> None:
    table = _table()
    data = json.loads(json.dumps(table.to_dict()))
    assert set(data) == {"period", "qpos"}
    back = GaitTable.from_dict(data)
    assert back.period == table.period
    assert back.qpos.dtype == np.float64 and not back.qpos.flags.writeable
    np.testing.assert_array_equal(back.qpos, table.qpos)
    for t in (0.0, 0.123, table.period, 3.7 * table.period):
        assert back.targets(t) == table.targets(t)
    with pytest.raises(ValueError):
        back.qpos[0, 0] = 1.0


def test_gait_table_copies_and_freezes_input() -> None:
    src = np.zeros((3, len(JOINTS)), dtype=np.float32)
    table = GaitTable(1, src)
    src[0, 0] = 9.0
    assert isinstance(table.period, float) and table.period == 1.0
    assert table.qpos.dtype == np.float64 and not table.qpos.flags.writeable
    assert table.qpos[0, 0] == 0.0


def test_ref_and_base_targets_accept_gait_table(ref_gait) -> None:
    walk = COMMANDS["walk"]
    tables, refs = {"walk": GaitTable.from_reference(ref_gait)}, {"walk": ref_gait}
    crouch = {j: CROUCH_POSE.get(j, 0.0) for j in JOINTS}
    assert base_targets(0.0, walk, tables) == pytest.approx(crouch, abs=1e-12)
    for t in (0.0, 0.123, 0.5 * RAMP_S, RAMP_S, 1.7):
        _assert_targets_close(ref_targets(t, walk, tables), ref_targets(t, walk, refs))
        _assert_targets_close(base_targets(t, walk, tables), base_targets(t, walk, refs))
    assert ref_targets(1.0, COMMANDS["stand"], tables) == crouch


_N = len(JOINTS)
_OK_Q = np.zeros((3, _N))


@pytest.mark.parametrize(
    ("period", "qpos"),
    [
        pytest.param(0.0, _OK_Q, id="period_zero"),
        pytest.param(-0.5, _OK_Q, id="period_neg"),
        pytest.param(True, _OK_Q, id="period_bool"),
        pytest.param(math.nan, _OK_Q, id="period_nan"),
        pytest.param(math.inf, _OK_Q, id="period_inf"),
        pytest.param("0.5", _OK_Q, id="period_str"),
        pytest.param(0.5, np.zeros((0, _N)), id="qpos_empty"),
        pytest.param(0.5, [], id="qpos_empty_list"),
        pytest.param(0.5, np.zeros((3, _N - 1)), id="qpos_width"),
        pytest.param(0.5, np.zeros(_N), id="qpos_1d"),
        pytest.param(0.5, np.zeros((2, 3, _N)), id="qpos_3d"),
        pytest.param(0.5, np.zeros((3, _N), dtype=bool), id="qpos_bool"),
        pytest.param(0.5, [[0.0] * (_N - 1) + [True]], id="qpos_mixed_bool"),
        pytest.param(0.5, np.full((3, _N), "x"), id="qpos_str"),
        pytest.param(0.5, np.zeros((3, _N), dtype=object), id="qpos_object"),
        pytest.param(0.5, np.where(np.eye(3, _N), np.nan, 0.0), id="qpos_nan"),
        pytest.param(0.5, np.where(np.eye(3, _N), np.inf, 0.0), id="qpos_inf"),
    ],
)
def test_gait_table_rejects_invalid(period, qpos) -> None:
    with pytest.raises(ValueError):
        GaitTable(period, qpos)


@pytest.mark.parametrize("t", [math.nan, math.inf, -math.inf, True, "0.1", None])
def test_gait_table_targets_rejects_invalid_t(t) -> None:
    with pytest.raises(ValueError):
        _table().targets(t)


@pytest.mark.parametrize(
    "data",
    [{"period": 0.5}, {"qpos": _OK_Q.tolist()}, {}, [0.5, _OK_Q.tolist()], None],
    ids=["no_qpos", "no_period", "empty", "list", "none"],
)
def test_gait_table_from_dict_rejects_missing_keys(data) -> None:
    with pytest.raises(ValueError, match="period"):
        GaitTable.from_dict(data)


_MUJOCO_FREE = """
import sys
sys.modules["mujoco"] = None  # any `import mujoco` now raises ImportError
import numpy as np
import rl.policy, rl.spec{extra}
from rl.spec import COMMANDS, JOINTS, LEG_JOINTS, GaitTable, apply_residual, base_targets
q = np.random.default_rng(0).uniform(-0.3, 0.3, (8, len(JOINTS)))
table = GaitTable(0.5, q)
assert table.targets(0.0) == dict(zip(JOINTS, q[0].tolist(), strict=True))
base = base_targets(0.25, COMMANDS["walk"], {{"walk": table}})
out = apply_residual(base, np.full(len(LEG_JOINTS), 2.0))
assert all(out[j] == base[j] + 0.25 for j in LEG_JOINTS)
from rl.spec import OBS_DIM, build_obs
from sim.hal import Obs
z = np.zeros(len(JOINTS))
obs = Obs(0.0, z, z, z, None, 1.0, np.array([0.0, 0.0, -1.0]), np.array([0.1, -0.2, 0.3]))
vec = build_obs(obs, np.zeros(len(LEG_JOINTS)), 0.25, COMMANDS["walk"])
assert vec.shape == (OBS_DIM,) and vec.dtype == np.float32
assert np.allclose(vec[:6], [0.0, 0.0, -1.0, 0.1, -0.2, 0.3])
from rl.spec import ObsNoise, Sim2Real
io = Sim2Real(imu_delay_ticks=1, noise=ObsNoise(gyro=0.1), rng=np.random.default_rng(0))
assert io.observe(obs).t == 0.0 and io.command("x") == "x"
assert "sim.gait" not in sys.modules and sys.modules["mujoco"] is None
print("MUJOCO_FREE_OK")
"""


def _run_mujoco_free(extra: str = "") -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _MUJOCO_FREE.format(extra=extra)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "MUJOCO_FREE_OK", proc.stdout + proc.stderr


def test_spec_and_policy_import_and_run_without_mujoco() -> None:
    _run_mujoco_free()


def test_export_onnx_imports_without_mujoco() -> None:
    pytest.importorskip("onnx")
    _run_mujoco_free(", rl.export_onnx")


# --- rl.spec.ObsNoise + Sim2Real (MuJoCo-free sim-to-real channel) ---------------------------

_NOISE_FIELDS = ("gravity", "gyro", "qpos", "qvel")


def _tick_obs(i: int) -> Obs:
    """Distinct synthetic Obs per tick so every output field's source tick is identifiable."""
    q = np.full(len(JOINTS), float(i))
    return Obs(
        t=0.02 * i,
        qpos=q,
        qvel=-q,
        torque=2.0 * q,
        root_z=0.2 + i,
        trunk_up_z=0.9,
        gravity=np.array([0.01 * i, 0.0, -1.0]),
        gyro=np.array([0.0, float(i), 0.0]),
    )


@pytest.mark.parametrize("field", _NOISE_FIELDS)
@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf, True])
def test_obs_noise_rejects_negative_non_finite_and_bool(field: str, bad) -> None:
    with pytest.raises(ValueError, match=f"ObsNoise.{field}"):
        ObsNoise(**{field: bad})


def test_obs_noise_zero_default_returns_obs_untouched() -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    assert ObsNoise().apply(_HW_OBS, rng) is _HW_OBS
    assert rng.bit_generator.state == state  # no draws


def test_obs_noise_apply_fixed_order_no_mutation_no_renormalise() -> None:
    noise = ObsNoise(gravity=0.05, gyro=0.1, qpos=0.03, qvel=0.2)
    obs = replace(_tick_obs(3), gravity=np.array([0.0, 0.0, -1.0]))
    before = {f: getattr(obs, f).copy() for f in _NOISE_FIELDS}
    out = noise.apply(obs, np.random.default_rng(42))
    again = noise.apply(obs, np.random.default_rng(42))
    for f in _NOISE_FIELDS:
        np.testing.assert_array_equal(getattr(obs, f), before[f], err_msg=f)  # input not mutated
        np.testing.assert_array_equal(getattr(out, f), getattr(again, f), err_msg=f)
    ref = np.random.default_rng(42)  # draw order: gravity(3), gyro(3), qpos(16), qvel(16)
    for f in _NOISE_FIELDS:
        sigma, clean = getattr(noise, f), getattr(obs, f)
        np.testing.assert_array_equal(getattr(out, f), clean + ref.normal(0.0, sigma, clean.shape))
    assert (out.t, out.root_z, out.trunk_up_z) == (obs.t, obs.root_z, obs.trunk_up_z)
    assert out.torque is obs.torque
    assert abs(float(np.linalg.norm(out.gravity)) - 1.0) > 1e-6  # gravity is NOT renormalised
    other = noise.apply(obs, np.random.default_rng(43))
    assert not np.array_equal(other.gyro, out.gyro)


@pytest.mark.parametrize("field", ["gravity", "gyro"])
def test_obs_noise_apply_requires_imu(field: str) -> None:
    with pytest.raises(ValueError, match=f"obs.{field}"):
        ObsNoise(qpos=0.1).apply(replace(_HW_OBS, **{field: None}), np.random.default_rng(0))


def test_sim2real_is_identity_when_off() -> None:
    for io in (Sim2Real(), Sim2Real(noise=ObsNoise(), rng=np.random.default_rng(0))):
        for i in range(4):
            x, targets = _tick_obs(i), {"left_knee": float(i)}
            assert io.observe(x) is x
            assert io.command(targets) is targets


@pytest.mark.parametrize("k", [1, 3])
def test_sim2real_imu_delay_lags_only_gravity_and_gyro(k: int) -> None:
    io = Sim2Real(imu_delay_ticks=k)
    for n in range(8):
        got, live, lag = io.observe(_tick_obs(n)), _tick_obs(n), _tick_obs(max(0, n - k))
        assert (got.t, got.root_z, got.trunk_up_z) == (live.t, live.root_z, live.trunk_up_z)
        for f in ("qpos", "qvel", "torque"):
            np.testing.assert_array_equal(getattr(got, f), getattr(live, f), err_msg=f)
        np.testing.assert_array_equal(got.gravity, lag.gravity)  # tick-0 pads the first k
        np.testing.assert_array_equal(got.gyro, lag.gyro)


@pytest.mark.parametrize("k", [1, 2])
def test_sim2real_action_delay_holds_k_ticks_then_fifo(k: int) -> None:
    io = Sim2Real(action_delay_ticks=k)
    assert [io.command(i) for i in range(6)] == [None] * k + list(range(6 - k))


@pytest.mark.parametrize("arg", ["imu_delay_ticks", "action_delay_ticks"])
@pytest.mark.parametrize("bad", [-1, True, 1.0, "1", None])
def test_sim2real_rejects_bad_ticks(arg: str, bad) -> None:
    with pytest.raises(ValueError, match=arg):
        Sim2Real(**{arg: bad})


def test_sim2real_rejects_noise_without_rng_and_non_obs_noise() -> None:
    with pytest.raises(ValueError, match="rng"):
        Sim2Real(noise=ObsNoise(gyro=0.1))
    with pytest.raises(TypeError, match="ObsNoise"):
        Sim2Real(noise={"gyro": 0.1}, rng=np.random.default_rng(0))


# --- rl.env.VecDuckEnv -------------------------------------------------------------------------


def _rollout(env: VecDuckEnv, steps: int, amp: float = 1.0) -> list:
    rng = np.random.default_rng(11)
    out = [env.reset(seed=0)]
    for _ in range(steps):
        obs, rew, term, trunc, info = env.step(rng.uniform(-amp, amp, (env.num_envs, ACTION_DIM)))
        out += [obs, rew, term, trunc, info["final_obs"]]
        out.append(json.dumps(info["episodes"], sort_keys=True))
    return out


def test_env_seeded_determinism() -> None:
    kw = {"max_episode_steps": 4, "randomize": True}
    # Different constructor seeds: reset(seed=0) must fully reseed every worker.
    with VecDuckEnv(3, seed=0, **kw) as a, VecDuckEnv(3, seed=7, **kw) as b:
        ra, rb = _rollout(a, 6), _rollout(b, 6)
        assert not np.array_equal(a.reset(seed=0), a.reset(seed=1))
    assert len(ra) == len(rb)
    for x, y in zip(ra, rb, strict=True):
        if isinstance(x, str):
            assert x == y
        else:
            np.testing.assert_array_equal(x, y)


def test_env_shapes_finiteness_and_truncation_schema() -> None:
    n, horizon = 2, 3
    with VecDuckEnv(n, seed=1, max_episode_steps=horizon, **FAST) as env:
        obs = env.reset(seed=1)
        assert obs.shape == (n, OBS_DIM) and obs.dtype == np.float32
        for step in range(1, horizon + 1):
            obs, rew, term, trunc, info = env.step(np.zeros((n, ACTION_DIM)))
            assert obs.shape == info["final_obs"].shape == (n, OBS_DIM)
            assert obs.dtype == rew.dtype == np.float32 and rew.shape == (n,)
            assert set(info) == {"final_obs", "episodes"}
            assert np.all(np.isfinite(info["final_obs"]))
            assert np.all(np.isfinite(rew)) and np.all(np.isfinite(obs))
            assert not term.any()
            if step < horizon:
                assert not trunc.any() and info["episodes"] == []

    assert trunc.all() and len(info["episodes"]) == n
    for ep in info["episodes"]:
        assert set(ep) == EP_KEYS
        assert ep["length"] == horizon and not ep["fell"] and not ep["self_col"]
        assert all(math.isfinite(ep[k]) for k in ("return", "peak_pct", "rms_pct", "dist_x"))
        assert ep["cmd_vx"] in (COMMANDS["stand"][0], COMMANDS["walk"][0])
    # Auto-reset: returned obs is a fresh episode (zero prev_a, phase 0); final_obs is terminal.
    np.testing.assert_array_equal(obs[:, PREV], 0.0)
    np.testing.assert_allclose(obs[:, PHASE], [[0.0, 1.0]] * n, atol=1e-6)
    assert not np.array_equal(obs, info["final_obs"])


def test_env_termination_on_fall() -> None:
    with VecDuckEnv(2, seed=0, randomize=False, **FAST) as env:
        env.reset()
        w = env._workers[0]
        w.slots[w.active_payload].hal.data.qpos[3:7] = (0.0, 1.0, 0.0, 0.0)  # upside down
        obs, _, term, trunc, info = env.step(np.zeros((2, ACTION_DIM)))
    assert term.tolist() == [True, False] and not trunc.any()
    (ep,) = info["episodes"]
    assert set(ep) == EP_KEYS
    assert ep["fell"] and ep["length"] == 1 and ep["return"] < 0.0
    np.testing.assert_allclose(obs[0, :3], (0.0, 0.0, -1.0), atol=0.05)  # auto-reset upright
    assert info["final_obs"][0, 2] > 0.5  # terminal obs saw gravity pointing body-up


def _dr_snapshot(env: VecDuckEnv) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = env._workers[0]
    slot = w.slots[w.active_payload]
    ids = slot.hal.act_ids
    m = slot.model
    return (
        m.geom_friction.copy(),
        m.actuator_gainprm[ids, 0].copy(),
        m.actuator_biasprm[ids, 1].copy(),
    )


def test_env_domain_randomization_toggles() -> None:
    with VecDuckEnv(1, seed=0, randomize=True, **FAST) as env:
        ctx = env._workers[0].slots[0.0].ctx
        snaps = []
        for _ in range(4):
            env.reset()
            snaps.append(_dr_snapshot(env))
    fric_scales = {round(float(f[0, 0] / ctx.base_friction[0, 0]), 9) for f, _, _ in snaps}
    kp_scales = {round(float(g[0] / ctx.base_gainprm0[0]), 9) for _, g, _ in snaps}
    assert len(fric_scales) == len(kp_scales) == 4
    assert all(0.8 <= s <= 1.2 for s in fric_scales) and all(0.9 <= s <= 1.1 for s in kp_scales)
    for _, gain, bias in snaps:  # kp and position bias scale together, so the PD stays consistent
        np.testing.assert_allclose(bias / gain, ctx.base_biasprm1 / ctx.base_gainprm0)

    with VecDuckEnv(1, seed=0, randomize=False, **FAST) as env:
        ctx = env._workers[0].slots[0.0].ctx
        for _ in range(3):
            env.reset()
            fric, gain, bias = _dr_snapshot(env)
            np.testing.assert_array_equal(fric, ctx.base_friction)
            np.testing.assert_array_equal(gain, ctx.base_gainprm0)
            np.testing.assert_array_equal(bias, ctx.base_biasprm1)


def test_env_rejects_bad_actions_and_args() -> None:
    with VecDuckEnv(2, seed=0, **FAST) as env:
        env.reset()
        for bad in (
            np.zeros((2, ACTION_DIM - 1)),
            np.zeros((3, ACTION_DIM)),
            np.zeros(ACTION_DIM),
            np.full((2, ACTION_DIM), np.nan),
            np.full((2, ACTION_DIM), np.inf),
        ):
            with pytest.raises(ValueError):
                env.step(bad)
    for kw in ({"num_envs": 0}, {"max_episode_steps": 0}, {"payloads_kg": ()}):
        with pytest.raises(ValueError):
            VecDuckEnv(**{"num_envs": 1, **kw})


def test_env_context_manager_closes_executor() -> None:
    with VecDuckEnv(2, seed=0, **FAST) as env:
        env.reset()
        assert env._executor is not None
    assert env._executor is None
    env.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        env.step(np.zeros((2, ACTION_DIM)))
    with pytest.raises(RuntimeError, match="closed"):
        env.reset()


def test_env_spawn_workers_match_threaded_env() -> None:
    kw = {"max_episode_steps": 3, "randomize": False, "payloads_kg": (0.0,)}
    act = np.zeros((2, ACTION_DIM))
    with VecDuckEnv(num_envs=2, use_mp=True, **kw) as mp_env, VecDuckEnv(2, **kw) as th_env:
        procs = list(mp_env._mp_procs)
        assert len(procs) == mp_env.num_workers and mp_env._executor is None
        assert all(p.is_alive() for p in procs)
        np.testing.assert_array_equal(mp_env.reset(), th_env.reset())
        for _ in range(3):
            got, want = mp_env.step(act), th_env.step(act)
            for x, y in zip(got[:4], want[:4], strict=True):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(got[4]["final_obs"], want[4]["final_obs"])
    assert got[3].all() and len(got[4]["episodes"]) == 2
    assert all(set(ep) == EP_KEYS for ep in got[4]["episodes"])
    assert all(p.exitcode == 0 for p in procs)  # workers returned cleanly on "close"


# --- VecDuckEnv sim-to-real knobs ------------------------------------------------------------

_NOISE = ObsNoise(gravity=0.05, gyro=0.1, qpos=0.03, qvel=0.1)


def _clean_signals(env: VecDuckEnv, steps: int, seed: int = 0) -> list:
    """Reward-side outputs only (obs legitimately differ under lag/noise)."""
    rng = np.random.default_rng(11)
    env.reset(seed=seed)
    out = []
    for _ in range(steps):
        _, rew, term, trunc, info = env.step(rng.uniform(-1.0, 1.0, (env.num_envs, ACTION_DIM)))
        out += [rew, term, trunc, json.dumps(info["episodes"], sort_keys=True)]
    return out


def _assert_same(xs: list, ys: list) -> None:
    assert len(xs) == len(ys)
    for x, y in zip(xs, ys, strict=True):
        if isinstance(x, str):
            assert x == y
        else:
            np.testing.assert_array_equal(x, y)


def test_env_degenerate_delay_range_draws_no_rng() -> None:
    kw = {"max_episode_steps": 4, "randomize": True, **FAST}
    with VecDuckEnv(2, **kw) as base, VecDuckEnv(2, imu_delay_range=(1, 1), **kw) as lagged:
        want, got = _clean_signals(base, 12), _clean_signals(lagged, 12)
        states = [[w.rng.bit_generator.state for w in e._workers] for e in (base, lagged)]
    assert sum(len(json.loads(ep)) for ep in want[3::4]) >= 4  # >= 2 resets per env
    _assert_same(got, want)
    assert states[0] == states[1]
    # Positive control: a (0, 1) range draws once per reset, so later episodes diverge.
    with VecDuckEnv(2, imu_delay_range=(0, 1), **kw) as drawn:
        diverged = _clean_signals(drawn, 12)
    assert any(not np.array_equal(x, y) for x, y in zip(diverged[0::4], want[0::4], strict=True))


def test_env_step_before_reset_uses_identity_channel() -> None:
    with VecDuckEnv(1, **FAST) as env:
        obs, rew, *_ = env.step(np.zeros((1, ACTION_DIM)))
    assert obs.shape == (1, OBS_DIM) and np.all(np.isfinite(obs)) and np.all(np.isfinite(rew))


def _open_loop(env: VecDuckEnv, steps: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    act = np.full((env.num_envs, ACTION_DIM), 0.3)
    obs, rews = [env.reset(seed=0)], []
    for _ in range(steps):
        o, r, term, trunc, _ = env.step(act)
        assert not term.any() and not trunc.any()  # no auto-reset inside the window
        obs.append(o)
        rews.append(r)
    return obs, rews


def test_env_imu_delay_lags_only_imu_features() -> None:
    kw = {"max_episode_steps": 50, "randomize": False, **FAST}
    with VecDuckEnv(1, **kw) as live_env, VecDuckEnv(1, imu_delay_range=(1, 1), **kw) as lag_env:
        (obs0, rew0), (obsd, rewd) = _open_loop(live_env, 10), _open_loop(lag_env, 10)
    np.testing.assert_array_equal(obsd[0], obs0[0])
    for n in range(1, 11):
        np.testing.assert_array_equal(obsd[n][:, :6], obs0[n - 1][:, :6])
        np.testing.assert_array_equal(obsd[n][:, 6:], obs0[n][:, 6:])
    assert any(not np.array_equal(obs0[n][:, :6], obs0[n - 1][:, :6]) for n in range(1, 11))
    _assert_same(rewd, rew0)


def _ctrl(env: VecDuckEnv) -> np.ndarray:
    w = env._workers[0]
    return w.slots[w.active_payload].hal.data.ctrl.copy()


def test_env_action_delay_holds_settled_ctrl_then_applies_previous_command() -> None:
    kw = {"max_episode_steps": 50, "randomize": False, **FAST}
    act = np.full((1, ACTION_DIM), 0.5)
    with VecDuckEnv(1, **kw) as ref, VecDuckEnv(1, action_delay_range=(1, 1), **kw) as env:
        ref.reset(seed=0)
        env.reset(seed=0)
        settled = _ctrl(env)
        ref.step(act)
        ref_t0 = _ctrl(ref)
        env.step(act)
        assert not np.array_equal(ref_t0, settled)  # tick-0 command really moves ctrl
        np.testing.assert_array_equal(_ctrl(env), settled)  # zero jump on tick 0
        env.step(np.zeros_like(act))  # a different command: ctrl must show the queued tick-0 one
        np.testing.assert_array_equal(_ctrl(env), ref_t0)


def test_env_obs_noise_is_seeded_and_reward_stays_clean() -> None:
    kw = {"max_episode_steps": 4, "randomize": False, **FAST}
    with (
        VecDuckEnv(2, **kw) as clean,
        VecDuckEnv(2, obs_noise=_NOISE, **kw) as a,
        VecDuckEnv(2, obs_noise=_NOISE, **kw) as b,
    ):
        ra, rb, rc = _rollout(a, 10), _rollout(b, 10), _rollout(clean, 10)
        _assert_same(ra, rb)
        assert not np.array_equal(a.reset(seed=0), a.reset(seed=1))
        _assert_same(_clean_signals(a, 10), _clean_signals(clean, 10))  # spans auto-resets
    assert not np.array_equal(ra[0], rc[0])  # noise really reaches the policy obs


def test_env_obs_noise_preserves_randomization_stream() -> None:
    kw = {"max_episode_steps": 4, "randomize": True, **FAST}
    with VecDuckEnv(2, **kw) as clean, VecDuckEnv(2, obs_noise=_NOISE, **kw) as noisy:
        want, got = _clean_signals(clean, 12), _clean_signals(noisy, 12)
        states = [[w.rng.bit_generator.state for w in e._workers] for e in (clean, noisy)]
        rc, rn = _rollout(clean, 12), _rollout(noisy, 12)
    assert sum(len(json.loads(ep)) for ep in want[3::4]) >= 4  # >= 2 resets per env
    _assert_same(got, want)
    assert states[0] == states[1]
    assert not np.array_equal(rn[0], rc[0])


_BAD_RANGES = ((-1, 0), (2, 1), (0.5, 1), (True, 1), (0, 1, 2), "01", 1)


@pytest.mark.parametrize("arg", ["imu_delay_range", "action_delay_range"])
@pytest.mark.parametrize("bad", _BAD_RANGES, ids=[repr(b) for b in _BAD_RANGES])
def test_env_rejects_bad_delay_ranges_before_workers(monkeypatch, arg: str, bad) -> None:
    def boom(*_a, **_k):
        raise AssertionError("workers built before validation")

    monkeypatch.setattr("rl.env._make_workers", boom)
    monkeypatch.setattr("rl.env.mp.get_context", boom)
    for use_mp in (True, False):
        with pytest.raises(ValueError, match=arg):
            VecDuckEnv(1, use_mp=use_mp, **{arg: bad})


def test_env_rejects_non_obs_noise_before_workers(monkeypatch) -> None:
    monkeypatch.setattr("rl.env._make_workers", lambda *a: pytest.fail("workers built"))
    with pytest.raises(TypeError, match="obs_noise"):
        VecDuckEnv(1, obs_noise={"gyro": 0.1})


def test_env_spawn_matches_thread_with_all_knobs() -> None:
    kw = {
        "max_episode_steps": 4,
        "randomize": True,
        "imu_delay_range": (0, 2),
        "action_delay_range": (0, 1),
        "obs_noise": _NOISE,
        **FAST,
    }
    with VecDuckEnv(2, use_mp=True, **kw) as mp_env, VecDuckEnv(2, **kw) as th_env:
        got, want = _rollout(mp_env, 6), _rollout(th_env, 6)
    _assert_same(got, want)


def test_env_cad_head_payload_constructs_and_steps() -> None:
    with VecDuckEnv(1, payloads_kg=(CAD_HEAD_KG,), max_episode_steps=3) as env:
        obs = env.reset(seed=0)
        for _ in range(3):
            obs, rew, term, _, _ = env.step(np.zeros((1, ACTION_DIM)))
    assert np.all(np.isfinite(obs)) and np.all(np.isfinite(rew)) and not term.any()


_REWARD_STAND = {
    "cmd_vx": 0.0,
    "upright": 1.0,
    "proj_g": np.array([0.0, 0.0, -1.0]),
    "vx_feet": 0.0,
    "vy_feet": 0.0,
    "yaw_rate": 0.0,
    "phase": 0.5,
    "t_rel_next": 2.0 * RAMP_S,
    "c_l": True,
    "c_r": True,
    "a_clipped": np.zeros(ACTION_DIM),
    "prev_a": np.zeros(ACTION_DIM),
    "peak_ratio": 0.0,
    "ep_rms_ratio": 0.0,
    "mean_tau_sq": 0.0,
    "new_peak_excess": 0.0,
    "terminated": False,
}
_REWARD_WALK = {**_REWARD_STAND, "cmd_vx": COMMANDS["walk"][0], "vx_feet": 0.030}
_HALF_ACTION = {"a_clipped": np.full(ACTION_DIM, 0.5), "prev_a": np.full(ACTION_DIM, 0.5)}


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        pytest.param(_REWARD_STAND, 1.5 + 3.0 + 0.5 + 0.8, id="stand"),
        pytest.param({**_REWARD_STAND, **_HALF_ACTION}, 5.8 - 0.30 * 10 * 0.25, id="stand_action"),
        pytest.param(_REWARD_WALK, 1.5 + (5.0 + 25.0 * 0.030) + 0.3 + 0.8, id="walk"),
        pytest.param({**_REWARD_WALK, **_HALF_ACTION}, 8.35, id="walk_action_free"),
        pytest.param({**_REWARD_WALK, "phase": 0.2, "c_r": False}, 9.55, id="walk_left_stance"),
        pytest.param(
            {**_REWARD_WALK, "phase": 0.2, "c_l": False, "c_r": False}, 7.55, id="walk_airborne"
        ),
        pytest.param({**_REWARD_STAND, "peak_ratio": 5.0, "mean_tau_sq": 99.0}, -12.0, id="floor"),
        pytest.param({**_REWARD_WALK, "terminated": True, "peak_ratio": 9.0}, -20.0, id="term"),
    ],
)
def test_compute_reward_pure_terms(kw: dict, expected: float) -> None:
    assert _compute_reward(**kw) == pytest.approx(expected, abs=1e-9)


# --- VecDuckEnv training-recipe knobs (push duration, noise scale, action-rate weight) ---------

_LONG = {"max_episode_steps": 400, "randomize": True, **FAST}  # 8 s horizon: all 3 push windows


def _push_draws(env: VecDuckEnv, resets: int) -> list[list]:
    """Every worker's sampled pushes across `resets` unseeded resets (no stepping)."""
    out = []
    for _ in range(resets):
        env.reset()
        out += [list(w.pushes) for w in env._workers]
    return out


def _rng_states(env: VecDuckEnv, attr: str = "rng") -> list:
    return [getattr(w, attr).bit_generator.state for w in env._workers]


def test_env_recipe_knob_defaults_are_bitwise_identity() -> None:
    kw = {**_LONG, "obs_noise": _NOISE}
    explicit = {
        "push_dur_range": (PUSH_DUR_S, PUSH_DUR_S),
        "noise_scale_range": (1.0, 1.0),
        "action_rate_w": 0.15,
    }
    with VecDuckEnv(2, **kw) as base, VecDuckEnv(2, **explicit, **kw) as env:
        _assert_same(_rollout(env, 12), _rollout(base, 12))
        _assert_same(_clean_signals(env, 12), _clean_signals(base, 12))
        draws = _push_draws(env, 3)
        assert draws == _push_draws(base, 3) and all(len(ps) == 3 for ps in draws)
        for attr in ("rng", "noise_rng"):
            assert _rng_states(env, attr) == _rng_states(base, attr)


def test_env_push_dur_range_spans_interval_and_degenerate_draws_nothing() -> None:
    with (
        VecDuckEnv(2, **_LONG) as base,
        VecDuckEnv(2, push_dur_range=(0.20, 0.20), **_LONG) as fixed,
        VecDuckEnv(2, push_dur_range=(0.15, 0.25), **_LONG) as wide,
    ):
        want, got, spread = (_push_draws(e, 8) for e in (base, fixed, wide))
        states = [_rng_states(e) for e in (base, fixed, wide)]
    assert all(len(ps) == 3 for ps in want + got + spread)
    # Degenerate: identical starts/forces and RNG stream, only the duration changes.
    assert [[(p.start_s, p.force_xy) for p in ps] for ps in got] == [
        [(p.start_s, p.force_xy) for p in ps] for ps in want
    ]
    assert {p.duration_s for ps in got for p in ps} == {0.20}
    assert {p.duration_s for ps in want for p in ps} == {PUSH_DUR_S}
    assert states[1] == states[0]
    durs = [p.duration_s for ps in spread for p in ps]
    assert len(durs) == 48 and all(0.15 < d < 0.25 for d in durs)
    assert min(durs) < 0.17 and max(durs) > 0.23
    assert states[2] != states[0]  # positive control: a real range draws per push


def test_env_noise_scale_range_draws_from_noise_rng_only() -> None:
    kw = {**_LONG, "obs_noise": _NOISE}
    with VecDuckEnv(2, **kw) as unit, VecDuckEnv(2, noise_scale_range=(0.0, 1.25), **kw) as env:
        _assert_same(_clean_signals(env, 12), _clean_signals(unit, 12))
        assert not np.array_equal(env.reset(seed=0), unit.reset(seed=0))
        scales = []
        for _ in range(6):
            env.reset()
            unit.reset()
            for w in env._workers:
                ratio = [getattr(w.io._noise, f) / getattr(_NOISE, f) for f in _NOISE_FIELDS]
                np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)
                scales.append(ratio[0])
        assert _rng_states(env) == _rng_states(unit)
        assert _rng_states(env, "noise_rng") != _rng_states(unit, "noise_rng")
    assert all(0.0 <= s <= 1.25 for s in scales) and max(scales) - min(scales) > 0.3

    zero = {**kw, "noise_scale_range": (0.0, 0.0)}
    with VecDuckEnv(2, **_LONG) as clean, VecDuckEnv(2, **zero) as env:
        _assert_same(_rollout(env, 12), _rollout(clean, 12))


def test_compute_reward_action_rate_weight_scales_only_action_changes() -> None:
    moved = {**_REWARD_STAND, "a_clipped": np.full(ACTION_DIM, 0.5)}
    held = {**_REWARD_STAND, **_HALF_ACTION}
    rate_sq = ACTION_DIM * 0.5**2
    low, high = _compute_reward(**moved), _compute_reward(**moved, action_rate_w=0.40)
    assert high < low and high == pytest.approx(low - 0.25 * rate_sq, abs=1e-9)
    assert _compute_reward(**held, action_rate_w=0.40) == _compute_reward(**held)


def test_env_action_rate_w_reaches_reward() -> None:
    kw = {"randomize": False, **FAST}
    act = np.full((1, ACTION_DIM), 0.5)
    with VecDuckEnv(1, **kw) as base, VecDuckEnv(1, action_rate_w=0.40, **kw) as env:
        base.reset(seed=0)
        env.reset(seed=0)
        obs0, rew0, *_ = base.step(act)
        obs1, rew1, *_ = env.step(act)
    np.testing.assert_array_equal(obs1, obs0)
    assert rew1[0] == pytest.approx(rew0[0] - 0.25 * ACTION_DIM * 0.5**2, abs=1e-5)


_BAD_REAL_RANGES = ((0.3, 0.2), (math.nan, 0.2), (0.1, math.inf), (True, 0.2), (0.1,), "ab", 0.2)
_BAD_KNOBS = [
    *(("push_dur_range", b) for b in ((0.0, 0.2), (-0.1, 0.2), *_BAD_REAL_RANGES)),
    *(("noise_scale_range", b) for b in ((-0.1, 1.0), (0.1, 0.2, 0.3), *_BAD_REAL_RANGES)),
    *(("action_rate_w", b) for b in (-0.1, math.nan, math.inf, True, "0.1", None)),
]


@pytest.mark.parametrize(("arg", "bad"), _BAD_KNOBS, ids=[f"{a}={b!r}" for a, b in _BAD_KNOBS])
def test_env_rejects_bad_recipe_knobs_before_workers(monkeypatch, arg: str, bad) -> None:
    def boom(*_a, **_k):
        raise AssertionError("workers built before validation")

    monkeypatch.setattr("rl.env._make_workers", boom)
    monkeypatch.setattr("rl.env.mp.get_context", boom)
    for use_mp in (True, False):
        with pytest.raises(ValueError, match=arg):
            VecDuckEnv(1, use_mp=use_mp, **{arg: bad})


def test_env_spawn_matches_thread_with_recipe_knobs() -> None:
    kw = {
        "max_episode_steps": 100,  # 110 steps cross the first push window and an auto-reset
        "randomize": True,
        "imu_delay_range": (0, 2),
        "action_delay_range": (0, 1),
        "obs_noise": _NOISE,
        "push_dur_range": (0.15, 0.25),
        "noise_scale_range": (0.0, 1.25),
        "action_rate_w": 0.40,
        **FAST,
    }
    with VecDuckEnv(2, use_mp=True, **kw) as mp_env, VecDuckEnv(2, **kw) as th_env:
        got, want = _rollout(mp_env, 110, amp=0.2), _rollout(th_env, 110, amp=0.2)
    eps = [e for x in want if isinstance(x, str) for e in json.loads(x)]
    assert any(e["length"] == 100 for e in eps)  # a full episode outlived every push window
    _assert_same(got, want)


# --- rl.train_modal (GAE + CLI are numpy-only; train_ppo needs torch) ------------------------


def test_compute_gae_truncation_bootstraps_final_obs_without_leaking() -> None:
    gamma, lam = 0.9, 0.95

    def gae(rewards, values, last_value, terminated=(0, 0, 0), truncated=(0, 1, 0)) -> np.ndarray:
        return _compute_gae(
            np.array(rewards, np.float32)[:, None],
            np.array(values, np.float32)[:, None],
            np.array(terminated, np.float32)[:, None],
            np.array(truncated, bool)[:, None],
            np.array([last_value], np.float32),
            {(1, 0): 3.0} if truncated[1] else {},  # V(final_obs) of the truncated episode
            gamma,
            lam,
        )[:, 0]

    adv = gae([1.0, 2.0, 100.0], [0.5, 0.7, 50.0], 7.0)
    # t=1 bootstraps V(final_obs)=3.0, not values[2]=50.0 from the auto-reset episode.
    np.testing.assert_allclose(adv[1], 2.0 + gamma * 3.0 - 0.7, rtol=1e-6)
    np.testing.assert_allclose(adv[0], (1.0 + gamma * 0.7 - 0.5) + gamma * lam * 4.0, rtol=1e-6)
    np.testing.assert_allclose(adv[2], 100.0 + gamma * 7.0 - 50.0, rtol=1e-6)
    leaked = gae([1.0, 2.0, -500.0], [0.5, 0.7, -80.0], -9.0)
    np.testing.assert_array_equal(leaked[:2], adv[:2])
    # A termination at the same step drops the bootstrap entirely.
    term = gae([1.0, 2.0, 100.0], [0.5, 0.7, 50.0], 7.0, terminated=(0, 1, 0), truncated=(0, 0, 0))
    np.testing.assert_allclose(term[1], 2.0 - 0.7, rtol=1e-6)


def test_train_cli_default_out_dir_is_smoke_subdir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train_modal"])
    out_dir = _parse_args().out_dir
    assert out_dir == ARTIFACTS_DIR / "smoke" and out_dir != ARTIFACTS_DIR


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"num_envs": 0}, "num_envs"),
        ({"rollout_steps": 0}, "rollout_steps"),
        ({"eval_every_updates": -1}, "eval_every_updates"),
    ],
)
def test_train_ppo_rejects_invalid_args(kw: dict, match: str) -> None:
    pytest.importorskip("torch")  # train_ppo imports torch + onnx before validating
    pytest.importorskip("onnx")
    from rl.train_modal import train_ppo

    with pytest.raises(ValueError, match=match):
        train_ppo(max_steps=1, **kw)


# --- rl.export_onnx (needs `--group rl`) -------------------------------------------------------


@pytest.fixture
def export_mod():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import rl.export_onnx as export_mod

    return export_mod


def _spec(acts: tuple[str, ...] = ("tanh", "linear")):
    """Seeded float32 MLP 41->32->...->10 with one layer per activation, plus norm stats."""
    rng = np.random.default_rng(5)
    widths = [OBS_DIM, *[32] * (len(acts) - 1), ACTION_DIM]
    layers = [
        (
            rng.normal(0, 0.3, (n_out, n_in)).astype(np.float32),
            rng.normal(0, 0.1, n_out).astype(np.float32),
            act,
        )
        for n_in, n_out, act in zip(widths[:-1], widths[1:], acts, strict=True)
    ]
    mean = rng.normal(0, 0.5, OBS_DIM).astype(np.float32)
    std = rng.uniform(0.5, 2.0, OBS_DIM).astype(np.float32)
    return layers, mean, std


@pytest.mark.parametrize("acts", [("tanh", "linear"), ("tanh", "tanh"), ("linear",)])
def test_export_onnx_graph_json_and_runtime_parity(export_mod, tmp_path, acts) -> None:
    import onnx

    from rl.policy import OnnxPolicy

    layers, mean, std = _spec(acts)
    onnx_p, json_p = tmp_path / "out" / "policy.onnx", tmp_path / "out" / "policy_weights.json"
    tol = export_mod.DEFAULT_PARITY_TOL
    err = export_mod.export_policy(layers, mean, std, onnx_p, json_p, obs_clip=4.0)
    assert 0.0 <= err < tol

    m = onnx.load(str(onnx_p))
    onnx.checker.check_model(m)
    assert [(o.domain, o.version) for o in m.opset_import] == [("", 17)]

    def dims(vi) -> list[int]:
        return [d.dim_value for d in vi.type.tensor_type.shape.dim]

    assert [(i.name, dims(i)) for i in m.graph.input] == [("obs", [1, OBS_DIM])]
    assert [(o.name, dims(o)) for o in m.graph.output] == [("action", [1, ACTION_DIM])]

    payload = json.loads(json_p.read_text())
    assert (payload["obs_dim"], payload["action_dim"], payload["obs_clip"]) == (41, 10, 4.0)
    assert [la["activation"] for la in payload["layers"]] == list(acts)

    onnx_pol, np_pol = OnnxPolicy(onnx_p), NumpyPolicy(json_p)
    obs = np.random.default_rng(9).normal(0, 1, (32, OBS_DIM)).astype(np.float32)
    ref = np_pol.forward(obs)
    # JSON round-trip: the exported weights reproduce the in-memory float32 arrays exactly.
    np.testing.assert_array_equal(NumpyPolicy.from_arrays(layers, mean, std, 4.0).forward(obs), ref)
    for o, r in zip(obs, ref, strict=True):
        a_onnx, a_np = onnx_pol.act(o), np_pol.act(o)
        assert a_onnx.shape == a_np.shape == (ACTION_DIM,)
        np.testing.assert_allclose(a_onnx, r, atol=tol, rtol=0)
        np.testing.assert_array_equal(a_np, r)

    assert export_mod.verify_onnx_parity(onnx_p, json_p, num_samples=16) < tol
    with pytest.raises(AssertionError, match="parity"):
        export_mod.verify_onnx_parity(onnx_p, json_p, tol=0.0)


class _Arr:
    """Torch-free stand-in for `tensor.detach().cpu().numpy()`."""

    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self.a


class Linear:
    def __init__(self, w: np.ndarray, b: np.ndarray) -> None:
        self.weight, self.bias = _Arr(w), _Arr(b)


class Tanh:
    pass


class ReLU:
    pass


class _Seq:
    def __init__(self, *mods) -> None:
        self.mods = mods

    def children(self):
        return iter(self.mods)


def test_extract_mlp_layers_without_torch(export_mod) -> None:
    (w0, b0, _), (w1, b1, _) = _spec()[0]
    layers = export_mod.extract_mlp_layers(_Seq(Linear(w0, b0), Tanh(), Linear(w1, b1)))
    assert [(w.shape, b.shape, a) for w, b, a in layers] == [
        ((32, OBS_DIM), (32,), "tanh"),
        ((ACTION_DIM, 32), (ACTION_DIM,), "linear"),
    ]
    with pytest.raises(ValueError, match="ReLU"):
        export_mod.extract_mlp_layers(_Seq(Linear(w0, b0), ReLU(), Linear(w1, b1)))
    with pytest.raises(ValueError, match="Linear"):
        export_mod.extract_mlp_layers(_Seq(Tanh(), Linear(w1, b1)))
    with pytest.raises(ValueError, match="no Linear"):
        export_mod.extract_mlp_layers(_Seq())


def test_export_torch_actor_parity(export_mod, tmp_path) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    actor = torch.nn.Sequential(
        torch.nn.Linear(OBS_DIM, 32), torch.nn.Tanh(), torch.nn.Linear(32, ACTION_DIM)
    )
    _, mean, std = _spec()
    err = export_mod.export_policy(
        export_mod.extract_mlp_layers(actor),
        mean,
        std,
        tmp_path / "p.onnx",
        tmp_path / "p.json",
        torch_actor=actor,
    )
    assert err < export_mod.DEFAULT_PARITY_TOL


def test_export_deletes_partial_files_on_parity_failure(export_mod, tmp_path) -> None:
    layers, mean, std = _spec()
    onnx_p, json_p = tmp_path / "p.onnx", tmp_path / "p.json"
    with pytest.raises(AssertionError, match="parity"):
        export_mod.export_policy(layers, mean, std, onnx_p, json_p, parity_tol=0.0)
    assert not onnx_p.exists() and not json_p.exists()


_LAYERS, _MEAN, _STD = _spec()
(_W0, _B0, _A0), (_W1, _B1, _A1) = _LAYERS


def _with(arr: np.ndarray, idx, value: float) -> np.ndarray:
    out = arr.copy()
    out[idx] = value
    return out


def _bad(id_: str, layers=_LAYERS, mean=_MEAN, std=_STD, clip: float = 10.0):
    return pytest.param(layers, mean, std, clip, id=id_)


@pytest.mark.parametrize(
    ("layers", "mean", "std", "clip"),
    [
        _bad("in_dim", layers=[(_W0[:, :-1], _B0, _A0), (_W1, _B1, _A1)]),
        _bad("bias", layers=[(_W0, _B0[:-1], _A0), (_W1, _B1, _A1)]),
        _bad("chain", layers=[(_W0, _B0, _A0), (_W1[:, :-1], _B1, _A1)]),
        _bad("out_dim", layers=[(_W0, _B0, _A0), (_W1[:-1], _B1[:-1], _A1)]),
        _bad("act", layers=[(_W0, _B0, "relu"), (_W1, _B1, _A1)]),
        _bad("nan_w", layers=[(_with(_W0, (0, 0), np.nan), _B0, _A0), (_W1, _B1, _A1)]),
        _bad("mean_shape", mean=_MEAN[:-1]),
        _bad("std_zero", std=_with(_STD, 3, 0.0)),
        _bad("std_neg", std=_with(_STD, 3, -1.0)),
        _bad("std_nan", std=_with(_STD, 3, np.nan)),
        _bad("clip_zero", clip=0.0),
        _bad("clip_neg", clip=-1.0),
        _bad("clip_nan", clip=math.nan),
        _bad("clip_inf", clip=math.inf),
    ],
)
def test_export_rejects_invalid_spec(export_mod, tmp_path, layers, mean, std, clip) -> None:
    onnx_p, json_p = tmp_path / "p.onnx", tmp_path / "p.json"
    with pytest.raises(ValueError):
        export_mod.export_policy(layers, mean, std, onnx_p, json_p, obs_clip=clip)
    assert not onnx_p.exists() and not json_p.exists()
