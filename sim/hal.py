"""Hardware Abstraction Layer (HAL v0) contract for Open Duck Mini v2."""

from dataclasses import dataclass
import mujoco
import numpy as np

JOINTS: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "left_antenna",
    "right_antenna",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
HEAD_JOINTS: tuple[str, ...] = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
# right_hip_pitch has +Y world axis in ODM v2 MJCF while left_hip_pitch has -Y.
DEFAULT_SIGNS: dict[str, float] = {"right_hip_pitch": -1.0}


@dataclass(frozen=True)
class Obs:
    """Logical-space simulation state snapshot ordered by JOINTS."""

    t: float
    qpos: np.ndarray
    qvel: np.ndarray
    torque: np.ndarray
    root_z: float
    trunk_up_z: float


class SimHAL:
    """Name-based MuJoCo backend enforcing joint ordering, signs, offsets, and limits."""

    def __init__(
        self,
        model: mujoco.MjModel,
        signs: dict[str, float] | None = None,
        offsets: dict[str, float] | None = None,
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)

        self.act_ids = [model.actuator(n).id for n in JOINTS]
        self.qpos_adr = [model.jnt_qposadr[model.joint(n).id] for n in JOINTS]
        self.dof_adr = [model.jnt_dofadr[model.joint(n).id] for n in JOINTS]
        self.trunk_id = model.body("trunk_assembly").id
        self.floor_id = model.body("floor").id

        sign_map = DEFAULT_SIGNS if signs is None else signs
        offset_map = offsets or {}
        self.signs = np.array([sign_map.get(n, 1.0) for n in JOINTS], dtype=float)
        self.offsets = np.array([offset_map.get(n, 0.0) for n in JOINTS], dtype=float)
        self.index = {n: i for i, n in enumerate(JOINTS)}

    def joint_limits(self, name: str) -> tuple[float, float]:
        """Return logical (min, max) bounds for one joint."""
        i = self.index[name]
        aid = self.act_ids[i]
        raw = (
            self.model.actuator_ctrlrange[aid]
            if self.model.actuator_ctrllimited[aid]
            else self.model.jnt_range[self.model.joint(name).id]
        )
        a, b = (raw - self.offsets[i]) * self.signs[i]
        return float(min(a, b)), float(max(a, b))

    def read_obs(self) -> Obs:
        """Read logical-space state ordered by JOINTS."""
        return Obs(
            t=float(self.data.time),
            qpos=(self.data.qpos[self.qpos_adr] - self.offsets) * self.signs,
            qvel=self.data.qvel[self.dof_adr] * self.signs,
            torque=self.data.actuator_force[self.act_ids] * self.signs,
            root_z=float(self.data.qpos[2]),
            trunk_up_z=float(self.data.xmat[self.trunk_id, 8]),
        )

    def apply_targets(self, targets: dict[str, float]) -> None:
        """Map logical targets through sign/offset table, clamp raw ctrlrange, and write."""
        vec = np.zeros(len(JOINTS), dtype=float)
        for name, val in targets.items():
            vec[self.index[name]] = val
        raw = vec * self.signs + self.offsets
        limited = self.model.actuator_ctrllimited[self.act_ids].astype(bool)
        if limited.any():
            cr = self.model.actuator_ctrlrange[self.act_ids]
            raw[limited] = np.clip(raw[limited], cr[limited, 0], cr[limited, 1])
        self.data.ctrl[self.act_ids] = raw

    def step(self, targets: dict[str, float], push_xy: tuple[float, float] = (0.0, 0.0)) -> Obs:
        """Apply targets and trunk XY push force, advance one timestep, and return Obs."""
        self.apply_targets(targets)
        self.data.xfrc_applied[self.trunk_id, :2] = push_xy
        mujoco.mj_step(self.model, self.data)
        return self.read_obs()

    def has_self_collision(self) -> bool:
        """Return True if any active contact pair excludes the floor."""
        return any(
            self.model.geom_bodyid[c.geom1] != self.floor_id
            and self.model.geom_bodyid[c.geom2] != self.floor_id
            for c in self.data.contact[: self.data.ncon]
        )
