"""Torque-margin payload sweep and interactive teleop viewer for crouched standing."""

import argparse
import threading
import time
import numpy as np
from sim.duck import RAMP_S, build_model, standing_targets
from sim.hal import HEAD_JOINTS, JOINTS, STALL_ARR, SimHAL

SKUS = (("Base (Pi0 +0g)", 0), ("Edge (Pi5 +60g)", 60))
HEAD_STEPS_G = range(0, 301, 50)
_KEY_DELTAS: dict[int, tuple[str, float]] = {
    ord("W"): ("neck_pitch", 0.08),
    ord("S"): ("neck_pitch", -0.08),
    ord("I"): ("head_pitch", 0.08),
    ord("K"): ("head_pitch", -0.08),
    ord("J"): ("head_yaw", 0.10),
    ord("L"): ("head_yaw", -0.10),
    ord("U"): ("head_roll", 0.08),
    ord("O"): ("head_roll", -0.08),
}


class HeadTeleop:
    """Thread-safe keyboard head teleop controller for MuJoCo key_callback."""

    def __init__(self, limits: dict[str, tuple[float, float]]) -> None:
        self._limits = limits
        self._lock = threading.Lock()
        self.manual = False
        self.targets: dict[str, float] = {j: 0.0 for j in HEAD_JOINTS}

    def on_key(self, keycode: int) -> None:
        """Handle GLFW keycode to adjust head joints, recenter, or toggle mode."""
        with self._lock:
            if keycode == ord("M"):
                self.manual = not self.manual
            elif keycode == ord("C"):
                self.targets = {j: 0.0 for j in HEAD_JOINTS}
                self.manual = True
            elif action := _KEY_DELTAS.get(keycode):
                joint, delta = action
                lo, hi = self._limits[joint]
                self.targets[joint] = max(lo, min(hi, self.targets[joint] + delta))
                self.manual = True

    def head_override(self) -> dict[str, float] | None:
        """Return manual head targets when active, or None for automatic head bob."""
        with self._lock:
            return dict(self.targets) if self.manual else None


def _max_pct(forces: np.ndarray) -> tuple[float, str]:
    pcts = forces / STALL_ARR * 100.0
    idx = int(pcts.argmax())
    return float(pcts[idx]), JOINTS[idx]


def run_rollout(trunk_g: int, head_g: int, duration_s: float = 10.0) -> dict:
    """Simulate crouched standing with head bob and 2.5N pushes, returning pass metrics."""
    hal = SimHAL(build_model("position", trunk_g / 1000.0, head_g / 1000.0))
    dt = hal.model.opt.timestep
    steps = int(duration_s / dt)
    measure_start = int(RAMP_S / dt)

    peak = np.zeros(len(JOINTS))
    sq_force = np.zeros(len(JOINTS))
    fell = False
    self_col = False

    for k in range(steps):
        t = hal.data.time
        push = (2.5 if 3.0 <= t < 3.15 else 0.0, 2.5 if 6.0 <= t < 6.15 else 0.0)
        obs = hal.step(standing_targets(t), push)
        fell = fell or obs.root_z < 0.12 or obs.trunk_up_z < 0.7
        self_col = self_col or hal.has_self_collision()
        if k >= measure_start:
            force = np.abs(obs.torque)
            peak = np.maximum(peak, force)
            sq_force += force * force

    peak_pct, peak_joint = _max_pct(peak)
    rms_pct, rms_joint = _max_pct(np.sqrt(sq_force / max(1, steps - measure_start)))
    warned = int(hal.data.warning.number.sum()) > 0
    return {
        "fell": fell,
        "self_col": self_col,
        "warned": warned,
        "peak_pct": peak_pct,
        "peak_joint": peak_joint,
        "rms_pct": rms_pct,
        "rms_joint": rms_joint,
        "passed": (not fell) and (not self_col) and (not warned) and peak_pct < 50.0 and rms_pct < 30.0,
    }


def run_sweep() -> int:
    """Print Base vs. Edge payload sweep table and return 0 if +0g baselines pass."""
    baselines_ok = True
    for sku, trunk_g in SKUS:
        max_pass: int | None = None
        for head_g in HEAD_STEPS_G:
            res = run_rollout(trunk_g, head_g)
            if res["passed"]:
                max_pass = head_g
            elif head_g == 0:
                baselines_ok = False
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"{sku:16s} head+{head_g:3d}g | fell={str(res['fell']):5s} "
                f"col={str(res['self_col']):5s} peak={res['peak_pct']:4.1f}% "
                f"({res['peak_joint']:15s}) rms={res['rms_pct']:4.1f}% "
                f"({res['rms_joint']:15s}) | {status}"
            )
        print(f"=> {sku}: max passing head payload = +{max_pass}g\n" if max_pass is not None else f"=> {sku}: ALL FAILED\n")
    return 0 if baselines_ok else 1


def run_viewer() -> None:
    """Launch passive MuJoCo viewer running Mode B stance + keyboard head teleop."""
    import mujoco.viewer

    hal = SimHAL(build_model("position"))
    teleop = HeadTeleop({j: hal.joint_limits(j) for j in HEAD_JOINTS})
    print("Keys: W/S neck | I/K pitch | J/L yaw | U/O roll | M auto/manual | C center")
    with mujoco.viewer.launch_passive(hal.model, hal.data, key_callback=teleop.on_key) as viewer:
        while viewer.is_running():
            start = time.monotonic()
            with viewer.lock():
                hal.step(standing_targets(hal.data.time, teleop.head_override()))
            viewer.sync()
            if (rem := hal.model.opt.timestep - (time.monotonic() - start)) > 0:
                time.sleep(rem)


def main() -> int:
    """Dispatch torque sweep or interactive viewer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="Launch interactive mjpython viewer")
    if parser.parse_args().view:
        run_viewer()
        return 0
    return run_sweep()


if __name__ == "__main__":
    raise SystemExit(main())
