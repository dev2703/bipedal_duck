"""Pytest suite for SimHAL calibration merging and validation."""

import mujoco
import numpy as np
import pytest

from sim.duck import build_model, standing_targets
from sim.hal import JOINTS, SimHAL


@pytest.fixture(scope="module")
def pos_model() -> mujoco.MjModel:
    """Compile the baseline Mode B position-controlled model once per module."""
    return build_model("position")


def test_custom_signs_merge_onto_defaults(pos_model: mujoco.MjModel) -> None:
    """Verify a partial signs override keeps the default mirrored-joint signs."""
    hal = SimHAL(pos_model, signs={"head_yaw": 1.0})
    assert hal.signs[hal.index["right_hip_pitch"]] == -1.0
    assert hal.signs[hal.index["right_antenna"]] == -1.0
    assert hal.signs[hal.index["head_yaw"]] == 1.0


def test_explicit_override_of_default_joint(pos_model: mujoco.MjModel) -> None:
    """Verify a default joint sign can still be overridden explicitly."""
    hal = SimHAL(pos_model, signs={"right_hip_pitch": 1.0})
    assert hal.signs[hal.index["right_hip_pitch"]] == 1.0
    assert hal.signs[hal.index["right_antenna"]] == -1.0


def test_stands_with_merged_custom_calibration(pos_model: mujoco.MjModel) -> None:
    """Verify the robot stays upright for ~2 s with a partial signs override."""
    hal = SimHAL(pos_model, signs={"head_yaw": 1.0}, offsets={"head_yaw": 0.0})
    obs = hal.read_obs()
    while obs.t < 2.0:
        obs = hal.step(standing_targets(obs.t))
    assert obs.root_z > 0.12 and obs.trunk_up_z > 0.7


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_offsets(pos_model: mujoco.MjModel, bad: float) -> None:
    """Verify NaN and infinite offsets are rejected."""
    with pytest.raises(ValueError, match="offsets must be finite"):
        SimHAL(pos_model, offsets={"head_yaw": bad})


@pytest.mark.parametrize("bad", ["0.1", None, True, np.bool_(True)])
def test_rejects_non_real_offsets(pos_model: mujoco.MjModel, bad: object) -> None:
    """Verify strings, None and bools are rejected as offsets."""
    with pytest.raises(ValueError, match="offsets must be finite"):
        SimHAL(pos_model, offsets={"head_yaw": bad})  # type: ignore[dict-item]


@pytest.mark.parametrize("bad", [True, False, np.True_, np.False_, 0.5, 0.0, 2.0, "1", None])
def test_rejects_bad_signs(pos_model: mujoco.MjModel, bad: object) -> None:
    """Verify bool, np.bool_, non-unit, string and None signs are rejected."""
    with pytest.raises(ValueError, match="signs must be \\+-1"):
        SimHAL(pos_model, signs={"head_yaw": bad})  # type: ignore[dict-item]


def test_rejects_unknown_joint_names(pos_model: mujoco.MjModel) -> None:
    """Verify unknown joints in either mapping are rejected."""
    with pytest.raises(ValueError, match="Unknown joint"):
        SimHAL(pos_model, signs={"nope": 1.0})
    with pytest.raises(ValueError, match="Unknown joint"):
        SimHAL(pos_model, offsets={"nope": 0.1})


def test_accepts_numpy_numbers(pos_model: mujoco.MjModel) -> None:
    """Verify NumPy numeric scalars are accepted and arrays follow JOINTS order."""
    hal = SimHAL(
        pos_model, signs={"head_yaw": np.float64(-1.0)}, offsets={"head_yaw": np.float32(0.1)}
    )
    i = JOINTS.index("head_yaw")
    assert hal.signs[i] == -1.0
    assert hal.offsets[i] == pytest.approx(0.1)
