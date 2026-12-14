# SPDX-License-Identifier: Apache-2.0
"""Clean-room bench commissioning tools: zero capture, IMU axis solver, wiggle, and log replay."""

from __future__ import annotations

import argparse
import contextlib
import math
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from runtime.config import MAX_TICK, MIN_TICK, STS_JOINTS, RobotConfig
from runtime.log import load_log
from runtime.sts import (
    REG_GOAL_POS,
    REG_POS,
    REG_TORQUE_ENABLE,
    TICKS_PER_RAD,
    StsBus,
    decode_pos_ticks,
    encode_goal_ticks,
)
from sim.hal import JOINTS, require_real, require_vec

_MIN_NORM = 1e-3
_MIN_TILT_SIN = math.sin(math.radians(15.0))


def _unit_proj(vec: np.ndarray, z_hat: np.ndarray, label: str) -> np.ndarray:
    u = vec / float(np.linalg.norm(vec))
    proj = u - float(u @ z_hat) * z_hat
    norm = float(np.linalg.norm(proj))
    if norm < _MIN_TILT_SIN:
        raise ValueError(f"{label} must be tilted >= 15 deg from still_g (sin={norm:.3f})")
    return proj / norm


def imu_axes(
    still_g: Sequence[float],
    beak_down_g: Sequence[float],
    left_side_g: Sequence[float],
    *,
    max_ortho_err_deg: float = 30.0,
) -> np.ndarray:
    """Solve IMU-to-robot SO(3) rotation from upright, beak-down, and left-side gravity vectors."""
    max_err = require_real(max_ortho_err_deg, "max_ortho_err_deg", gt=0.0, hi=89.9)
    vecs = (
        ("still_g", require_vec(still_g, 3, "still_g")),
        ("beak_down_g", require_vec(beak_down_g, 3, "beak_down_g")),
        ("left_side_g", require_vec(left_side_g, 3, "left_side_g")),
    )
    for name, vec in vecs:
        norm = float(np.linalg.norm(vec))
        if norm < _MIN_NORM:
            raise ValueError(f"{name} norm must be >= {_MIN_NORM}: {norm:.3e}")

    still, beak, left = vecs[0][1], vecs[1][1], vecs[2][1]
    # Upright gravity points along robot -Z; beak-down tilts +X downward; left-side tilts +Y down.
    z_hat = -still / float(np.linalg.norm(still))
    x_raw = _unit_proj(beak, z_hat, "beak_down_g")
    y_raw = _unit_proj(left, z_hat, "left_side_g")

    ortho_err = abs(math.degrees(math.acos(float(np.clip(x_raw @ y_raw, -1.0, 1.0)))) - 90.0)
    if ortho_err > max_err:
        raise ValueError(
            f"beak_down_g and left_side_g orthogonality error {ortho_err:.1f} deg > {max_err:.1f}"
        )
    if float(np.dot(np.cross(x_raw, y_raw), z_hat)) <= 0.0:
        raise ValueError("IMU pose chirality invalid: verify beak-down (+X) vs left-side (+Y)")

    r_raw = np.vstack([x_raw, y_raw, z_hat])
    u, _, vt = np.linalg.svd(r_raw)
    d = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    return (u @ np.diag([1.0, 1.0, d]) @ vt).astype(np.float64)


def capture_zero(
    bus: StsBus,
    cfg: RobotConfig,
    *,
    max_jump_rad: float = 0.35,
    force: bool = False,
) -> RobotConfig:
    """Disable STS torque, read all 14 servo centres, guard large jumps, and return new config."""
    jump_limit = require_real(max_jump_rad, "max_jump_rad", gt=0.0)
    sids = [cfg.servos[j][0] for j in STS_JOINTS]
    bus.sync_write(REG_TORQUE_ENABLE, [(sid, b"\x00") for sid in sids])
    replies = bus.sync_read(sids, REG_POS, 2)

    new_servos: dict[str, tuple[int, int]] = {}
    for joint in STS_JOINTS:
        sid, old_tick = cfg.servos[joint]
        raw = replies.get(sid)
        if raw is None or len(raw) != 2:
            raise RuntimeError(
                f"Servo {sid} ({joint}) failed to answer REG_POS during zero capture"
            )
        tick = int.from_bytes(raw, "little")
        if not (MIN_TICK <= tick <= MAX_TICK):
            raise RuntimeError(f"Servo {sid} ({joint}) returned out-of-range tick {tick}")
        jump_rad = abs(tick - old_tick) / TICKS_PER_RAD
        if not force and jump_rad > jump_limit:
            raise ValueError(
                f"Zero capture jump {jump_rad:.3f} rad on {joint} exceeds "
                f"max_jump_rad={jump_limit:.3f} (pass force=True to override)"
            )
        new_servos[joint] = (sid, tick)

    return replace(cfg, servos=new_servos)


def _cosine_seg(start: float, end: float, n: int) -> np.ndarray:
    ease = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, n + 1, dtype=np.float64) / n))
    return start + (end - start) * ease


def wiggle_joint(
    bus: StsBus,
    cfg: RobotConfig,
    joint: str,
    *,
    amp_rad: float = 0.1,
    steps: int = 10,
    sleep_s: float = 0.02,
) -> tuple[float, float]:
    """Safely wiggle one STS joint smoothly around its pose and return (min, max) delta rad."""
    if joint not in STS_JOINTS:
        raise ValueError(f"wiggle_joint requires an STS joint, got {joint!r}")
    amp = require_real(amp_rad, "amp_rad", gt=0.0, hi=0.25)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 4:
        raise ValueError(f"steps must be an int >= 4: {steps!r}")
    pause_s = require_real(sleep_s, "sleep_s", lo=0.0)

    sid, centre_tick = cfg.servos[joint]
    sign = cfg.signs[joint]
    lo, hi = cfg.limits[joint]

    raw_init = bus.read(sid, REG_POS, 2)
    init_tick = int.from_bytes(raw_init, "little")
    if not (MIN_TICK <= init_tick <= MAX_TICK):
        raise RuntimeError(f"Servo {sid} ({joint}) returned out-of-range tick {init_tick}")
    init_rad = decode_pos_ticks(init_tick, centre_tick, sign)
    if not (lo <= init_rad <= hi):
        raise ValueError(
            f"Servo {sid} ({joint}) initial pose {init_rad:.4f} rad is outside "
            f"limits [{lo:.4f}, {hi:.4f}]"
        )

    n1 = 1 if steps < 6 else max(2, steps // 4)
    n2 = max(2, steps // 2)
    n3 = steps - n1 - n2
    offsets = np.concatenate([
        _cosine_seg(0.0, amp, n1),
        _cosine_seg(amp, -amp, n2),
        _cosine_seg(-amp, 0.0, n3),
    ])

    init_raw = init_tick.to_bytes(2, "little")
    deltas: list[float] = []
    active_exc = False
    torque_enabled = False
    try:
        bus.write(sid, REG_GOAL_POS, init_raw)
        torque_enabled = True
        bus.write(sid, REG_TORQUE_ENABLE, b"\x01")
        for offset in offsets:
            target_rad = float(np.clip(init_rad + float(offset), lo, hi))
            goal_tick = encode_goal_ticks(target_rad, centre_tick, sign)
            bus.write(sid, REG_GOAL_POS, goal_tick.to_bytes(2, "little"))
            if pause_s > 0.0:
                time.sleep(pause_s)
            obs_tick = int.from_bytes(bus.read(sid, REG_POS, 2), "little")
            if not (MIN_TICK <= obs_tick <= MAX_TICK):
                raise RuntimeError(f"Servo {sid} ({joint}) returned out-of-range tick {obs_tick}")
            deltas.append(decode_pos_ticks(obs_tick, centre_tick, sign) - init_rad)
        bus.write(sid, REG_GOAL_POS, init_raw)
    except BaseException:
        active_exc = True
        raise
    finally:
        if torque_enabled:
            if active_exc:
                try:
                    bus.write(sid, REG_TORQUE_ENABLE, b"\x00", ack=False)
                except (OSError, TimeoutError, ValueError):
                    pass
            else:
                bus.write(sid, REG_TORQUE_ENABLE, b"\x00")

    return float(min(deltas)), float(max(deltas))


def replay_log(log_path: str | Path, *, view: bool = False) -> dict[str, Any]:
    """Replay logged joint targets in settled Mode B MuJoCo and report q/load RMSE."""
    rows = load_log(log_path)
    for idx, row in enumerate(rows):
        if row.get("targets") is None:
            raise ValueError(f"Log {log_path} is missing targets at tick {idx}")

    from rl.spec import SUBSTEPS
    from sim.duck import build_model
    from sim.lqr import settle

    model = build_model(mode="position")
    hal = settle(model, expected_mode="position")

    viewer_ctx: Any = contextlib.nullcontext()
    if view:
        import mujoco.viewer

        viewer_ctx = mujoco.viewer.launch_passive(hal.model, hal.data)

    n_joints = len(JOINTS)
    sq_q = np.zeros(n_joints, dtype=np.float64)
    sq_load = np.zeros(n_joints, dtype=np.float64)
    ticks_run = 0

    with viewer_ctx as viewer:
        for row in rows:
            if viewer is not None and not viewer.is_running():
                break
            targets = dict(zip(JOINTS, row["targets"], strict=True))
            lock_ctx = viewer.lock() if viewer is not None else contextlib.nullcontext()
            with lock_ctx:
                for _ in range(SUBSTEPS):
                    obs = hal.step(targets)
            if viewer is not None:
                viewer.sync()
                time.sleep(hal.dt * SUBSTEPS)
            q_err = obs.qpos - np.asarray(row["q"], dtype=np.float64)
            load_err = obs.torque - np.asarray(row["load"], dtype=np.float64)
            sq_q += q_err * q_err
            sq_load += load_err * load_err
            ticks_run += 1

    denom = max(1, ticks_run)
    q_rmse = np.sqrt(sq_q / denom)
    load_rmse = np.sqrt(sq_load / denom)
    return {
        "ticks": ticks_run,
        "per_joint": {
            j: {"q_rmse_rad": float(q_rmse[i]), "load_rmse_nm": float(load_rmse[i])}
            for i, j in enumerate(JOINTS)
        },
        "max_q_rmse_rad": float(np.max(q_rmse)),
        "max_load_rmse_nm": float(np.max(load_rmse)),
    }


def _load_cli_cfg(config_arg: Path | None, sku: str) -> RobotConfig:
    if config_arg is not None:
        if not config_arg.is_file():
            raise FileNotFoundError(f"Config file not found: {config_arg}")
        return RobotConfig.load(config_arg)
    default_path = Path("robot.json")
    return RobotConfig.load(default_path) if default_path.is_file() else RobotConfig.default(sku)


def _open_bus(port: str, baud: int, timeout: float) -> tuple[StsBus, Any]:
    import serial

    ser = serial.Serial(port=port, baudrate=baud, timeout=timeout)
    return StsBus(ser), ser


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Open Duck Mini v2 commissioning CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_zero = sub.add_parser("zero", help="Capture 14 STS3215 centre ticks")
    p_zero.add_argument("--port", default="/dev/ttyACM0")
    p_zero.add_argument("--baud", type=int, default=1_000_000)
    p_zero.add_argument("--timeout", type=float, default=0.05)
    p_zero.add_argument("--config", type=Path, default=None)
    p_zero.add_argument("--out", type=Path, default=None)
    p_zero.add_argument("--sku", choices=("base", "edge"), default="base")
    p_zero.add_argument("--max-jump-rad", type=float, default=0.35)
    p_zero.add_argument("--force", action="store_true")

    p_imu = sub.add_parser("imu", help="Solve IMU-to-robot rotation from 3 gravity poses")
    p_imu.add_argument("--still", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    p_imu.add_argument("--beak-down", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    p_imu.add_argument("--left-side", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    p_imu.add_argument("--max-ortho-err-deg", type=float, default=30.0)
    p_imu.add_argument("--config", type=Path, default=None)
    p_imu.add_argument("--out", type=Path, default=None)
    p_imu.add_argument("--sku", choices=("base", "edge"), default="base")

    p_wig = sub.add_parser("wiggle", help="Wiggle one STS3215 joint and report excursion")
    p_wig.add_argument("--joint", required=True, choices=STS_JOINTS)
    p_wig.add_argument("--port", default="/dev/ttyACM0")
    p_wig.add_argument("--baud", type=int, default=1_000_000)
    p_wig.add_argument("--timeout", type=float, default=0.05)
    p_wig.add_argument("--config", type=Path, default=None)
    p_wig.add_argument("--sku", choices=("base", "edge"), default="base")
    p_wig.add_argument("--amp-rad", type=float, default=0.1)
    p_wig.add_argument("--steps", type=int, default=10)
    p_wig.add_argument("--sleep-s", type=float, default=0.02)

    p_rep = sub.add_parser("replay", help="Replay a telemetry JSONL log in Mode B MuJoCo")
    p_rep.add_argument("log_path", type=Path)
    p_rep.add_argument("--view", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m runtime.commission``."""
    args = _build_parser().parse_args(argv)

    if args.cmd == "zero":
        cfg = _load_cli_cfg(args.config, args.sku)
        bus, ser = _open_bus(args.port, args.baud, args.timeout)
        try:
            updated = capture_zero(bus, cfg, max_jump_rad=args.max_jump_rad, force=args.force)
        finally:
            ser.close()
        out_path = args.out or args.config or Path("robot.json")
        updated.save(out_path)
        print(f"Saved zero calibration to {out_path}")
        print(f"{'joint':<16} {'id':>3} {'old':>5} {'new':>5} {'delta_rad':>10}")
        for j in STS_JOINTS:
            sid, old_t = cfg.servos[j]
            _, new_t = updated.servos[j]
            delta = (new_t - old_t) / TICKS_PER_RAD
            print(f"{j:<16} {sid:>3} {old_t:>5} {new_t:>5} {delta:+10.4f}")
        return 0

    if args.cmd == "imu":
        rot = imu_axes(
            args.still,
            args.beak_down,
            args.left_side,
            max_ortho_err_deg=args.max_ortho_err_deg,
        )
        print(f"imu_to_robot (det={np.linalg.det(rot):.6f}):")
        for row in rot:
            print(f"  [{row[0]:+.6f}, {row[1]:+.6f}, {row[2]:+.6f}]")
        out_path = args.out or args.config
        if out_path is not None:
            cfg = _load_cli_cfg(args.config, args.sku)
            updated = replace(cfg, imu_to_robot=rot)
            updated.save(out_path)
            print(f"Saved IMU calibration to {out_path}")
        return 0

    if args.cmd == "wiggle":
        cfg = _load_cli_cfg(args.config, args.sku)
        bus, ser = _open_bus(args.port, args.baud, args.timeout)
        try:
            lo_d, hi_d = wiggle_joint(
                bus,
                cfg,
                args.joint,
                amp_rad=args.amp_rad,
                steps=args.steps,
                sleep_s=args.sleep_s,
            )
        finally:
            ser.close()
        print(f"wiggle {args.joint}: min_delta={lo_d:+.4f} rad, max_delta={hi_d:+.4f} rad")
        return 0

    if args.cmd == "replay":
        res = replay_log(args.log_path, view=args.view)
        print(
            f"replay ticks={res['ticks']} "
            f"max_q_rmse={res['max_q_rmse_rad']:.4f} rad "
            f"max_load_rmse={res['max_load_rmse_nm']:.4f} Nm"
        )
        print(f"{'joint':<16} {'q_rmse_rad':>12} {'load_rmse_nm':>14}")
        for j in JOINTS:
            m = res["per_joint"][j]
            print(f"{j:<16} {m['q_rmse_rad']:>12.5f} {m['load_rmse_nm']:>14.5f}")
        return 0

    raise ValueError(f"Unknown command: {args.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
