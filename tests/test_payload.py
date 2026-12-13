"""Tests for world-frame (zero pose) payload placement in build_model."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim.cad_payload import load_mass_props
from sim.duck import build_model

MASS = 0.1


def _forward(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


def _offset(model: mujoco.MjModel, parent: str, child: str) -> np.ndarray:
    data = _forward(model)
    return data.xpos[model.body(child).id] - data.xpos[model.body(parent).id]


def test_default_payload_offsets_are_world_frame() -> None:
    """Default payloads land at the documented world offsets from their parents."""
    model = build_model("position", MASS, MASS)
    np.testing.assert_allclose(
        _offset(model, "head_assembly", "head_payload"), (0.04, 0, 0.02), atol=1e-6
    )
    np.testing.assert_allclose(
        _offset(model, "trunk_assembly", "trunk_payload"), (-0.04, 0, 0.02), atol=1e-6
    )


def test_custom_trunk_payload_pos() -> None:
    """A custom trunk_payload_pos is honoured in world frame."""
    pos = (0.03, -0.01, 0.05)
    model = build_model("position", MASS, 0.0, trunk_payload_pos=pos)
    np.testing.assert_allclose(_offset(model, "trunk_assembly", "trunk_payload"), pos, atol=1e-6)


def test_custom_head_payload_pos() -> None:
    """A custom head_payload_pos is honoured in world frame."""
    pos = (0.06, 0.01, -0.02)
    model = build_model("position", 0.0, MASS, head_payload_pos=pos)
    np.testing.assert_allclose(_offset(model, "head_assembly", "head_payload"), pos, atol=1e-6)


@pytest.mark.parametrize("kwarg", ["trunk_payload_pos", "head_payload_pos"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_payload_pos_rejected(kwarg: str, bad: float) -> None:
    """Non-finite payload positions raise ValueError."""
    with pytest.raises(ValueError):
        build_model("position", MASS, MASS, **{kwarg: (bad, 0.0, 0.0)})


def test_head_payload_box_extents_are_world_axis() -> None:
    """World-frame inertia of the head payload matches a box with world dims (0.03, 0.05, 0.05)."""
    model = build_model("position", 0.0, MASS)
    data = _forward(model)
    bid = model.body("head_payload").id
    r_inertial = data.xmat[bid].reshape(3, 3) @ _quat_to_mat(model.body_iquat[bid])
    world = r_inertial @ np.diag(model.body_inertia[bid]) @ r_inertial.T
    a, b, c = 0.03, 0.05, 0.05
    expected = MASS * np.array([b * b + c * c, a * a + c * c, a * a + b * b]) / 12.0
    np.testing.assert_allclose(np.diag(world), expected, rtol=1e-9)
    np.testing.assert_allclose(world - np.diag(np.diag(world)), 0.0, atol=1e-12)


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


FIXTURE = Path(__file__).parent / "fixtures/mass_props.json"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, True, "5", None])
@pytest.mark.parametrize("where", ["bom_mass_g", "printed_g"])
def test_load_mass_props_rejects_bad_masses(tmp_path: Path, where: str, bad: object) -> None:
    """NaN/inf/negative/bool/non-numeric BOM mass_g and printed_g raise ValueError."""
    props = json.loads(FIXTURE.read_text())
    head = props["parts"]["head"]
    if where == "printed_g":
        head["printed_g"] = bad
    else:
        head["bom"][0]["mass_g"] = bad
    path = tmp_path / "mass_props.json"
    path.write_text(json.dumps(props))
    with pytest.raises(ValueError, match=r"mass_g|printed_g"):
        load_mass_props(path)
