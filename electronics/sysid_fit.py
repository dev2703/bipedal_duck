"""Pure-NumPy synthetic bench capture and STS3215 SysID parameter fitter (Slice 4)."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import numpy as np

from .spec import SYSID_CSV_COLUMNS

# Nominal STS3215 mechanical/electrical constants (est. pending bench capture).
NOMINAL_BUS_V = 7.4
GEARBOX_EFFICIENCY = 0.82
QUIESCENT_CURRENT_A = 0.08
SIM_DT_S = 0.002


def _motor_torque_constant(no_load_rad_s: float) -> float:
    """Estimate torque constant Kt (Nm/A) from back-EMF Ke = V_nom / w0 and efficiency."""
    return GEARBOX_EFFICIENCY * (NOMINAL_BUS_V / no_load_rad_s)


def synth(params: dict[str, float], seed: int = 0) -> str:
    """Generate a synthetic STS3215 SysID CSV matching SYSID_CSV_COLUMNS."""
    tau_stall = float(params.get("tau_stall_nm", 2.9))
    w0 = float(params.get("no_load_rad_s", 5.5))
    backlash = float(params.get("backlash_rad", 0.02))
    latency_ms = float(params.get("latency_ms", 16.0))
    kp = float(params.get("kp_nm_per_rad", 15.0))
    servo_id = int(params.get("servo_id", 1))
    noise_scale = float(params.get("noise_scale", 1.0))

    if tau_stall <= 0.0 or w0 <= 0.0 or backlash < 0.0 or latency_ms < 0.0:
        raise ValueError("Invalid SysID synthesis parameters")

    rng = np.random.default_rng(seed)
    dt = SIM_DT_S
    n_steps = 3000  # 6.0 s @ 500 Hz
    t_s = np.arange(n_steps, dtype=float) * dt
    delay_steps = max(0, round((latency_ms / 1000.0) / dt))

    # Build command profile:
    # 0.0 - 2.4 s: multi-speed bidirectional ramp (isolates backlash & kp)
    # 2.4 - 4.2 s: large step commands (isolates step onset latency)
    # 4.2 - 6.0 s: loaded speed sweeps (samples speed-torque linear drop-off)
    cmd_pos = np.zeros(n_steps, dtype=float)
    for i, t in enumerate(t_s):
        if t < 0.8:
            cmd_pos[i] = 0.8 * (t / 0.8)  # +1.0 rad/s
        elif t < 1.0:
            cmd_pos[i] = 0.8
        elif t < 1.8:
            cmd_pos[i] = 0.8 - 1.6 * ((t - 1.0) / 0.8)  # -2.0 rad/s
        elif t < 2.0:
            cmd_pos[i] = -0.8
        elif t < 2.4:
            cmd_pos[i] = -0.8 + 0.8 * ((t - 2.0) / 0.4)
        elif t < 3.3:
            cmd_pos[i] = 2.5 if t >= 2.5 else 0.0
        elif t < 4.2:
            cmd_pos[i] = -2.5 if t >= 3.4 else 2.5
        elif t < 5.1:
            # Far ahead target so servo pulls at full effort across speed range.
            cmd_pos[i] = 6.0
        else:
            cmd_pos[i] = -6.0

    k_t = _motor_torque_constant(w0)
    half_b = 0.5 * backlash
    kv = 0.04  # light internal motor damping

    # Simulate motor + backlash + inertial dyno load.
    theta_m = 0.0
    theta_out = 0.0
    omega = 0.0
    pos_arr = np.zeros(n_steps, dtype=float)
    vel_arr = np.zeros(n_steps, dtype=float)
    load_arr = np.zeros(n_steps, dtype=float)
    curr_arr = np.zeros(n_steps, dtype=float)
    bus_arr = np.zeros(n_steps, dtype=float)

    for i in range(n_steps):
        t = t_s[i]
        cmd_idx = max(0, i - delay_steps)
        cmd_eff = cmd_pos[cmd_idx]

        # Higher inertia during loaded speed-sweep phase so speed-torque slope is well sampled.
        inertia = 0.14 if t >= 4.2 else 0.015

        # Estimate bus voltage sag from previous current.
        prev_i = curr_arr[i - 1] if i > 0 else QUIESCENT_CURRENT_A
        bus_v = NOMINAL_BUS_V - 0.04 * prev_i

        # Speed-torque envelope: tau_avail = tau_s * (bus_v / 7.4) * max(0, 1 - |w| / w0).
        tau_avail = tau_stall * (bus_v / NOMINAL_BUS_V) * max(0.0, 1.0 - abs(omega) / w0)
        err = cmd_eff - theta_m
        tau_req = kp * err - kv * omega

        if abs(tau_req) >= tau_avail and tau_avail > 0.0:
            tau = np.sign(tau_req) * tau_avail
            duty = np.sign(tau_req) * 1000.0
        else:
            tau = tau_req
            duty = 1000.0 * (tau_req / max(tau_avail, 1e-6)) if tau_avail > 0.0 else 0.0
            duty = float(np.clip(duty, -1000.0, 1000.0))

        # Apply viscous load proportional to speed during ramps/steps.
        drag = 0.05 * omega
        alpha = (tau - drag) / inertia
        omega = float(np.clip(omega + alpha * dt, -w0 * 1.05, w0 * 1.05))
        theta_m += omega * dt

        # Mechanical backlash deadzone on output shaft.
        if theta_m - theta_out > half_b:
            theta_out = theta_m - half_b
        elif theta_m - theta_out < -half_b:
            theta_out = theta_m + half_b

        current_a = QUIESCENT_CURRENT_A + abs(tau) / k_t
        bus_v = NOMINAL_BUS_V - 0.04 * current_a

        pos_arr[i] = theta_out + rng.normal(0.0, 5e-4 * noise_scale)
        vel_arr[i] = omega + rng.normal(0.0, 5e-3 * noise_scale)
        load_arr[i] = np.clip(duty + rng.normal(0.0, 2.0 * noise_scale), -1000.0, 1000.0)
        curr_arr[i] = max(0.01, current_a + rng.normal(0.0, 5e-3 * noise_scale))
        bus_arr[i] = bus_v + rng.normal(0.0, 5e-3 * noise_scale)

    tx_t_s = t_s
    rx_t_s = t_s + (latency_ms / 1000.0) + rng.normal(0.0, 1e-4 * noise_scale, size=n_steps)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(SYSID_CSV_COLUMNS)
    for i in range(n_steps):
        writer.writerow(
            [
                f"{t_s[i]:.6f}",
                servo_id,
                f"{cmd_pos[i]:.6f}",
                f"{pos_arr[i]:.6f}",
                f"{vel_arr[i]:.6f}",
                f"{load_arr[i]:.2f}",
                f"{curr_arr[i]:.5f}",
                f"{bus_arr[i]:.4f}",
                f"{tx_t_s[i]:.6f}",
                f"{rx_t_s[i]:.6f}",
            ]
        )
    return buf.getvalue()


def _load_csv_arrays(csv_source: str | Path) -> dict[str, np.ndarray]:
    if isinstance(csv_source, Path):
        text = csv_source.read_text(encoding="utf-8")
    elif isinstance(csv_source, str):
        if "\n" not in csv_source and "," not in csv_source:
            text = Path(csv_source).read_text(encoding="utf-8")
        else:
            text = csv_source
    else:
        raise TypeError(f"Expected str or Path, got {type(csv_source).__name__}")

    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise ValueError("Empty SysID CSV input") from exc

    if tuple(header) != SYSID_CSV_COLUMNS:
        raise ValueError(
            f"CSV columns {tuple(header)} do not match SYSID_CSV_COLUMNS {SYSID_CSV_COLUMNS}"
        )

    rows = list(reader)
    if len(rows) < 20:
        raise ValueError(f"Insufficient SysID CSV rows: {len(rows)} < 20")

    data = np.asarray(rows, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("SysID CSV contains non-finite (nan/inf) values")
    bus_col = SYSID_CSV_COLUMNS.index("bus_v")
    if (data[:, bus_col] <= 0.0).any():
        raise ValueError("SysID CSV has non-positive bus_v")
    return {col: data[:, idx] for idx, col in enumerate(SYSID_CSV_COLUMNS)}


def _estimate_step_onset_latency_ms(
    t_s: np.ndarray,
    cmd_pos: np.ndarray,
    vel: np.ndarray,
    load_raw: np.ndarray,
) -> float | None:
    dt = float(np.median(np.diff(t_s)))
    if dt <= 0.0:
        return None
    d_cmd = np.abs(np.diff(cmd_pos, prepend=cmd_pos[0]))
    step_indices = np.where(d_cmd > 0.4)[0]
    if len(step_indices) == 0:
        return None

    # Detect step onset from signed load_raw jump (or velocity jump from near-rest).
    onset_estimates_ms: list[float] = []
    win_steps = min(len(t_s) - 1, max(5, int(round(0.08 / dt))))
    for idx in step_indices:
        if idx < 3 or idx + win_steps >= len(t_s):
            continue
        pre_load = float(np.mean(load_raw[max(0, idx - 5) : idx]))
        post_load = load_raw[idx : idx + win_steps]
        load_jump = np.where(np.abs(post_load - pre_load) > 400.0)[0]
        if len(load_jump) > 0:
            onset_estimates_ms.append(float(load_jump[0]) * dt * 1000.0)
            continue
        pre_vel = float(np.mean(np.abs(vel[max(0, idx - 5) : idx])))
        if pre_vel <= 0.25:
            post_vel = np.abs(vel[idx : idx + win_steps])
            vel_jump = np.where(post_vel > pre_vel + 0.12)[0]
            if len(vel_jump) > 0:
                onset_estimates_ms.append(float(vel_jump[0]) * dt * 1000.0)

    if onset_estimates_ms:
        return float(np.median(onset_estimates_ms))

    # Fallback: cross-correlate step impulses with |dv/dt| over [0, 50 ms].
    d_vel = np.abs(np.diff(vel, prepend=vel[0]))
    max_lag_steps = min(len(t_s) // 4, max(5, int(round(0.05 / dt))))
    scores = np.array(
        [
            float(np.dot(d_cmd, d_vel)) if lag == 0 else float(np.dot(d_cmd[:-lag], d_vel[lag:]))
            for lag in range(max_lag_steps + 1)
        ],
        dtype=float,
    )
    best_lag = int(np.argmax(scores))
    return max(0.0, best_lag * dt * 1000.0)


def fit(csv_source: str | Path) -> dict[str, Any]:
    """Fit STS3215 SysID parameters from a CSV string or path using pure NumPy."""
    cols = _load_csv_arrays(csv_source)
    t_s = cols["t_s"]
    cmd_pos = cols["cmd_pos_rad"]
    pos = cols["pos_rad"]
    vel = cols["vel_rad_s"]
    load_raw = cols["load_raw"]
    current_a = cols["current_a"]
    bus_v = cols["bus_v"]
    tx_t_s = cols["tx_t_s"]
    rx_t_s = cols["rx_t_s"]

    # 1. Latency from tx/rx timestamps and step-onset detection.
    rx_tx_ms = float(np.median((rx_t_s - tx_t_s) * 1000.0))
    step_ms = _estimate_step_onset_latency_ms(t_s, cmd_pos, vel, load_raw)
    if step_ms is not None:
        latency_ms = float(0.5 * (rx_tx_ms + step_ms))
    else:
        latency_ms = rx_tx_ms
        step_ms = rx_tx_ms
    latency_ms = max(0.0, latency_ms)

    # 2. Speed-torque drop-off on saturated samples:
    # I_norm = (I - I0) / (bus_v / 7.4) = I_stall * (1 - |w| / w0) = a + b * |w|.
    low_load_mask = np.abs(load_raw) < 120.0
    if np.any(low_load_mask):
        i_0 = float(np.percentile(current_a[low_load_mask], 15))
    else:
        i_0 = float(np.percentile(current_a, 5))
    i_0 = float(np.clip(i_0, 0.0, 0.25))

    sat_mask = (
        (np.abs(load_raw) >= 900.0)
        & (np.abs(vel) > 0.15)
        & (current_a > i_0 + 0.05)
    )
    if np.sum(sat_mask) < 10:
        # Fallback: select top 20% highest load samples where speed varies.
        thresh = float(np.percentile(np.abs(load_raw), 80))
        sat_mask = (np.abs(load_raw) >= thresh) & (np.abs(vel) > 0.1)

    w_sat = np.abs(vel[sat_mask])
    if w_sat.size < 5:
        raise ValueError("no saturated/loaded samples; capture does not excite the servo")
    i_norm = (current_a[sat_mask] - i_0) / (bus_v[sat_mask] / NOMINAL_BUS_V)

    # Trim top 5% speeds near asymptotic no-load saturation to preserve linear slope.
    w_cap = float(np.percentile(w_sat, 95))
    lin_mask = w_sat <= w_cap
    if np.sum(lin_mask) >= 5:
        w_sat = w_sat[lin_mask]
        i_norm = i_norm[lin_mask]

    design_st = np.column_stack([np.ones_like(w_sat), w_sat])
    coeff_st, _, _, _ = np.linalg.lstsq(design_st, i_norm, rcond=None)
    i_stall = float(max(0.05, coeff_st[0]))
    slope = float(coeff_st[1])
    if slope < -1e-4:
        no_load_rad_s = float(-i_stall / slope)
    else:
        no_load_rad_s = float(np.percentile(np.abs(vel), 99))

    k_t = _motor_torque_constant(no_load_rad_s)
    tau_stall_nm = float(k_t * i_stall)

    # 3. Backlash from latency-aligned bidirectional steady ramp hysteresis:
    # cmd_delayed - pos = (backlash / 2) * sign(vel) + k_lag * vel + offset.
    cmd_delayed = np.interp(t_s - (latency_ms / 1000.0), t_s, cmd_pos)
    cmd_rate = np.gradient(cmd_delayed, t_s)
    # Smooth vel slightly before differentiating so measurement noise doesn't mask steady ramps.
    kernel = np.ones(5, dtype=float) / 5.0
    vel_smooth = np.convolve(vel, kernel, mode="same")
    accel_smooth = np.gradient(vel_smooth, t_s)
    ramp_mask = (
        (np.abs(load_raw) < 750.0)
        & (np.abs(vel) > 0.25)
        & (np.abs(vel) < 0.65 * no_load_rad_s)
        & (np.abs(cmd_rate) > 0.25)
        & (np.abs(cmd_rate) < 4.0)
        & (np.abs(accel_smooth) < 4.0)
        & (np.sign(vel) == np.sign(cmd_rate))
    )
    if np.sum(ramp_mask) >= 10:
        err_ramp = cmd_delayed[ramp_mask] - pos[ramp_mask]
        vel_ramp = vel[ramp_mask]
        dir_ramp = np.sign(vel_ramp)
        design_bl = np.column_stack([dir_ramp, vel_ramp, np.ones_like(vel_ramp)])
        coeff_bl, _, _, _ = np.linalg.lstsq(design_bl, err_ramp, rcond=None)
        backlash_rad = float(max(0.0, 2.0 * coeff_bl[0]))
    else:
        backlash_rad = 0.0

    # 4. Unsaturated proportional stiffness kp_est for suggested Mode B.
    unsat_mask = (
        (np.abs(load_raw) < 750.0)
        & (np.abs(cmd_delayed - pos) > 0.02)
        & (np.abs(load_raw) > 20.0)
    )
    if np.sum(unsat_mask) >= 10:
        tau_meas = k_t * np.maximum(0.0, current_a[unsat_mask] - i_0) * np.sign(
            load_raw[unsat_mask]
        )
        design_kp = np.column_stack(
            [cmd_delayed[unsat_mask] - pos[unsat_mask], -vel[unsat_mask]]
        )
        coeff_kp, _, _, _ = np.linalg.lstsq(design_kp, tau_meas, rcond=None)
        kp_est = float(coeff_kp[0])
        if not np.isfinite(kp_est) or kp_est <= 0.0:
            kp_est = round(tau_stall_nm / 0.20, 3)
    else:
        kp_est = round(tau_stall_nm / 0.20, 3)

    delay_steps = int(round(latency_ms / (SIM_DT_S * 1000.0)))

    return {
        "tau_stall_nm": round(tau_stall_nm, 4),
        "no_load_rad_s": round(no_load_rad_s, 4),
        "backlash_rad": round(backlash_rad, 5),
        "latency_ms": round(latency_ms, 3),
        "rx_tx_latency_ms": round(rx_tx_ms, 3),
        "step_onset_latency_ms": round(step_ms, 3),
        "n_samples": int(len(t_s)),
        "suggested_mode_b": {
            "kp_est": round(kp_est, 3),
            "forcerange_nm": round(tau_stall_nm, 4),
            "delay_steps": delay_steps,
            "sim_dt_s": SIM_DT_S,
        },
        "est_note": (
            "SysID fit parameters (est.); verify against real STS3215 bench capture "
            "before updating sim/."
        ),
    }
