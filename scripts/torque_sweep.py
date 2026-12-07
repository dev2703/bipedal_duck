"""Torque-margin payload sweep and interactive viewer for crouched standing."""

import argparse
import time
import mujoco
import numpy as np
from sim.duck import STS3215_STALL_NM, build_model, reset_standing, standing_ctrl

SKUS = (("Base (Pi0 +0g)", 0), ("Edge (Pi5 +60g)", 60))
HEAD_STEPS_G = range(0, 301, 50)


def run_rollout(trunk_g: int, head_g: int, duration_s: float = 10.0) -> dict:
    """Simulate crouched standing with head bob and 2.5N pushes, returning pass metrics."""
    model = build_model("position", trunk_g / 1000.0, head_g / 1000.0)
    data = mujoco.MjData(model)
    reset_standing(model, data)

    dt = model.opt.timestep
    steps = int(duration_s / dt)
    measure_start = int(0.5 / dt)
    trunk_id = model.body("trunk_assembly").id
    floor_id = model.body("floor").id

    peak = np.zeros(model.nu)
    sq = np.zeros(model.nu)
    fell = False
    self_col = False

    for k in range(steps):
        t = k * dt
        data.ctrl[:] = standing_ctrl(t)
        push_x = 2.5 if 3.0 <= t < 3.15 else 0.0
        push_y = 2.5 if 6.0 <= t < 6.15 else 0.0
        data.xfrc_applied[trunk_id, :3] = [push_x, push_y, 0.0]
        mujoco.mj_step(model, data)

        fell = fell or data.qpos[2] < 0.12
        for c in data.contact[: data.ncon]:
            if model.geom_bodyid[c.geom1] != floor_id and model.geom_bodyid[c.geom2] != floor_id:
                self_col = True
        if k >= measure_start:
            force = np.abs(data.actuator_force)
            peak = np.maximum(peak, force)
            sq += force * force

    rms = np.sqrt(sq / max(1, steps - measure_start))
    peak_idx = int(peak.argmax())
    rms_idx = int(rms.argmax())
    peak_pct = float(peak[peak_idx] / STS3215_STALL_NM * 100.0)
    rms_pct = float(rms[rms_idx] / STS3215_STALL_NM * 100.0)
    return {
        "trunk_g": trunk_g,
        "head_g": head_g,
        "fell": fell,
        "self_col": self_col,
        "peak_pct": peak_pct,
        "peak_joint": model.actuator(peak_idx).name,
        "rms_pct": rms_pct,
        "rms_joint": model.actuator(rms_idx).name,
        "passed": (not fell) and (not self_col) and peak_pct < 50.0 and rms_pct < 30.0,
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
    """Launch passive MuJoCo viewer running Mode B crouched standing + head bob."""
    import mujoco.viewer

    model = build_model("position")
    data = mujoco.MjData(model)
    reset_standing(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start = time.monotonic()
            data.ctrl[:] = standing_ctrl(data.time)
            mujoco.mj_step(model, data)
            viewer.sync()
            if (rem := model.opt.timestep - (time.monotonic() - start)) > 0:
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
