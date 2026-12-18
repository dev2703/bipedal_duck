"""Pure-NumPy synthetic bench capture and STS3215 SysID parameter fitter (Slice 4)."""

from __future__ import annotations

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


def _lstsq(y: np.ndarray, *cols: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.column_stack(cols), y, rcond=None)[0]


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
    n_steps = 3000  # 6.0 s @ 500 Hz
    t_s = np.arange(n_steps, dtype=float) * SIM_DT_S
    delay_steps = max(0, round((latency_ms / 1000.0) / SIM_DT_S))

    # 0-2.4s bidirectional ramps (backlash/kp), 2.4-4.2s steps (latency), 4.2-6.0s loaded sweeps.
    cmd_pos = np.select(
        [t_s < 2.4, t_s < 2.5, t_s < 3.4, t_s < 4.2, t_s < 5.1],
        [
            np.interp(t_s, [0.0, 0.8, 1.0, 1.8, 2.0, 2.4], [0.0, 0.8, 0.8, -0.8, -0.8, 0.0]),
            0.0, 2.5, -2.5, 6.0,
        ],
        default=-6.0,
    )

    k_t, half_b = _motor_torque_constant(w0), 0.5 * backlash
    theta_m = theta_out = omega = 0.0
    pos_arr, vel_arr, load_arr, curr_arr, bus_arr = (
        np.empty(n_steps, dtype=float) for _ in range(5)
    )
    prev_i = QUIESCENT_CURRENT_A
    bus_r_ohm, ctrl_kd, viscous_b = 0.04, 0.04, 0.05  # bus sag, PD damping, gearbox viscous drag
    for i in range(n_steps):
        cmd_eff = cmd_pos[max(0, i - delay_steps)]
        inertia = 0.14 if t_s[i] >= 4.2 else 0.015
        bus_v = NOMINAL_BUS_V - bus_r_ohm * prev_i
        # Linear speed-torque envelope scaled by instantaneous bus voltage.
        tau_avail = tau_stall * (bus_v / NOMINAL_BUS_V) * max(0.0, 1.0 - abs(omega) / w0)
        tau_req = kp * (cmd_eff - theta_m) - ctrl_kd * omega
        tau = float(np.clip(tau_req, -tau_avail, tau_avail))
        duty = (
            float(np.clip(1000.0 * (tau_req / max(tau_avail, 1e-6)), -1000.0, 1000.0))
            if tau_avail > 0.0 else 0.0
        )
        omega = float(np.clip(
            omega + ((tau - viscous_b * omega) / inertia) * SIM_DT_S, -w0 * 1.05, w0 * 1.05
        ))
        theta_m += omega * SIM_DT_S
        # Play-operator backlash deadband around motor shaft angle.
        theta_out = float(np.clip(theta_out, theta_m - half_b, theta_m + half_b))

        prev_i = QUIESCENT_CURRENT_A + abs(tau) / k_t
        pos_arr[i], vel_arr[i], load_arr[i] = theta_out, omega, duty
        curr_arr[i], bus_arr[i] = prev_i, NOMINAL_BUS_V - bus_r_ohm * prev_i

    pos_arr += rng.normal(0.0, 5e-4 * noise_scale, size=n_steps)
    vel_arr += rng.normal(0.0, 5e-3 * noise_scale, size=n_steps)
    load_arr = np.clip(load_arr + rng.normal(0.0, 2.0 * noise_scale, size=n_steps), -1000.0, 1000.0)
    curr_arr = np.maximum(0.01, curr_arr + rng.normal(0.0, 5e-3 * noise_scale, size=n_steps))
    bus_arr += rng.normal(0.0, 5e-3 * noise_scale, size=n_steps)
    rx_t_s = t_s + (latency_ms / 1000.0) + rng.normal(0.0, 1e-4 * noise_scale, size=n_steps)

    buf = io.StringIO()
    table = np.column_stack([
        t_s, np.full(n_steps, servo_id, dtype=float), cmd_pos,
        pos_arr, vel_arr, load_arr, curr_arr, bus_arr, t_s, rx_t_s,
    ])
    np.savetxt(
        buf, table, delimiter=",", header=",".join(SYSID_CSV_COLUMNS), comments="",
        fmt=["%.6f", "%d", "%.6f", "%.6f", "%.6f", "%.2f", "%.5f", "%.4f", "%.6f", "%.6f"],
    )
    return buf.getvalue()


def _load_csv_arrays(csv_source: str | Path) -> dict[str, np.ndarray]:
    if isinstance(csv_source, Path):
        text = csv_source.read_text(encoding="utf-8")
    elif isinstance(csv_source, str):
        text = (
            Path(csv_source).read_text(encoding="utf-8")
            if "\n" not in csv_source and "," not in csv_source
            else csv_source
        )
    else:
        raise TypeError(f"Expected str or Path, got {type(csv_source).__name__}")

    lines = text.splitlines()
    if not lines:
        raise ValueError("Empty SysID CSV input")
    header = tuple(lines[0].split(","))
    if header != SYSID_CSV_COLUMNS:
        raise ValueError(f"CSV columns {header} do not match SYSID_CSV_COLUMNS")
    if len(lines) - 1 < 20:
        raise ValueError(f"Insufficient SysID CSV rows: {len(lines) - 1} < 20")
    if any(not line.strip() for line in lines[1:]):
        raise ValueError("SysID CSV contains blank rows")

    data = np.loadtxt(lines[1:], delimiter=",", comments=None, dtype=float, ndmin=2)
    if data.shape != (len(lines) - 1, len(SYSID_CSV_COLUMNS)):
        raise ValueError(f"Unexpected SysID CSV shape {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError("SysID CSV contains non-finite (nan/inf) values")
    if (data[:, SYSID_CSV_COLUMNS.index("bus_v")] <= 0.0).any():
        raise ValueError("SysID CSV has non-positive bus_v")
    return {col: data[:, idx] for idx, col in enumerate(SYSID_CSV_COLUMNS)}


def _estimate_step_onset_latency_ms(
    t_s: np.ndarray, cmd_pos: np.ndarray, vel: np.ndarray, load_raw: np.ndarray
) -> float | None:
    dt = float(np.median(np.diff(t_s)))
    if dt <= 0.0:
        return None
    d_cmd = np.abs(np.diff(cmd_pos, prepend=cmd_pos[0]))
    step_indices = np.where(d_cmd > 0.4)[0]
    if len(step_indices) == 0:
        return None

    onsets_ms: list[float] = []
    win = min(len(t_s) - 1, max(5, int(round(0.08 / dt))))
    for idx in step_indices:
        if idx < 3 or idx + win >= len(t_s):
            continue
        pre_load = float(np.mean(load_raw[max(0, idx - 5) : idx]))
        load_jump = np.where(np.abs(load_raw[idx : idx + win] - pre_load) > 400.0)[0]
        if len(load_jump) > 0:
            onsets_ms.append(float(load_jump[0]) * dt * 1000.0)
            continue
        pre_vel = float(np.mean(np.abs(vel[max(0, idx - 5) : idx])))
        if pre_vel <= 0.25:
            vel_jump = np.where(np.abs(vel[idx : idx + win]) > pre_vel + 0.12)[0]
            if len(vel_jump) > 0:
                onsets_ms.append(float(vel_jump[0]) * dt * 1000.0)
    if onsets_ms:
        return float(np.median(onsets_ms))

    d_vel = np.abs(np.diff(vel, prepend=vel[0]))
    max_lag = min(len(t_s) // 4, max(5, int(round(0.05 / dt))))
    scores = [
        float(np.dot(d_cmd, d_vel)) if lag == 0 else float(np.dot(d_cmd[:-lag], d_vel[lag:]))
        for lag in range(max_lag + 1)
    ]
    return max(0.0, int(np.argmax(scores)) * dt * 1000.0)


def fit(csv_source: str | Path) -> dict[str, Any]:
    """Fit STS3215 SysID parameters from a CSV string or path using pure NumPy."""
    cols = _load_csv_arrays(csv_source)
    t_s, cmd_pos, pos, vel = cols["t_s"], cols["cmd_pos_rad"], cols["pos_rad"], cols["vel_rad_s"]
    load_raw, current_a, bus_v = cols["load_raw"], cols["current_a"], cols["bus_v"]

    rx_tx_ms = float(np.median((cols["rx_t_s"] - cols["tx_t_s"]) * 1000.0))
    step_ms = _estimate_step_onset_latency_ms(t_s, cmd_pos, vel, load_raw)
    step_ms = rx_tx_ms if step_ms is None else step_ms
    latency_ms = max(0.0, 0.5 * (rx_tx_ms + step_ms))

    low = np.abs(load_raw) < 120.0
    i_0 = float(np.clip(
        np.percentile(current_a[low] if np.any(low) else current_a, 15 if np.any(low) else 5),
        0.0, 0.25,
    ))
    sat = (np.abs(load_raw) >= 900.0) & (np.abs(vel) > 0.15) & (current_a > i_0 + 0.05)
    if np.sum(sat) < 10:
        sat = (np.abs(load_raw) >= np.percentile(np.abs(load_raw), 80)) & (np.abs(vel) > 0.1)

    w_sat = np.abs(vel[sat])
    if w_sat.size < 5:
        raise ValueError("no saturated/loaded samples; capture does not excite the servo")
    i_norm = (current_a[sat] - i_0) / (bus_v[sat] / NOMINAL_BUS_V)
    lin = w_sat <= np.percentile(w_sat, 95)
    if np.sum(lin) >= 5:
        w_sat, i_norm = w_sat[lin], i_norm[lin]

    c_st = _lstsq(i_norm, np.ones_like(w_sat), w_sat)
    i_stall = float(max(0.05, c_st[0]))
    no_load = (
        float(-i_stall / c_st[1])
        if c_st[1] < -1e-4
        else float(np.percentile(np.abs(vel), 99))
    )
    k_t = _motor_torque_constant(no_load)
    tau_stall = float(k_t * i_stall)

    cmd_del = np.interp(t_s - (latency_ms / 1000.0), t_s, cmd_pos)
    cmd_rate = np.gradient(cmd_del, t_s)
    accel_s = np.gradient(np.convolve(vel, np.ones(5) / 5.0, mode="same"), t_s)
    ramp = (
        (np.abs(load_raw) < 750.0) & (np.abs(vel) > 0.25) & (np.abs(vel) < 0.65 * no_load)
        & (np.abs(cmd_rate) > 0.25) & (np.abs(cmd_rate) < 4.0)
        & (np.abs(accel_s) < 4.0) & (np.sign(vel) == np.sign(cmd_rate))
    )
    backlash = (
        float(max(0.0, 2.0 * _lstsq(
            cmd_del[ramp] - pos[ramp], np.sign(vel[ramp]), vel[ramp], np.ones(int(np.sum(ramp)))
        )[0]))
        if np.sum(ramp) >= 10 else 0.0
    )

    unsat = (np.abs(load_raw) < 750.0) & (np.abs(cmd_del - pos) > 0.02) & (np.abs(load_raw) > 20.0)
    kp_est = round(tau_stall / 0.20, 3)
    if np.sum(unsat) >= 10:
        tau_meas = k_t * np.maximum(0.0, current_a[unsat] - i_0) * np.sign(load_raw[unsat])
        cand_kp = float(_lstsq(tau_meas, cmd_del[unsat] - pos[unsat], -vel[unsat])[0])
        if np.isfinite(cand_kp) and cand_kp > 0.0:
            kp_est = cand_kp

    return {
        "tau_stall_nm": round(tau_stall, 4),
        "no_load_rad_s": round(no_load, 4),
        "backlash_rad": round(backlash, 5),
        "latency_ms": round(latency_ms, 3),
        "rx_tx_latency_ms": round(rx_tx_ms, 3),
        "step_onset_latency_ms": round(step_ms, 3),
        "n_samples": int(len(t_s)),
        "suggested_mode_b": {
            "kp_est": round(kp_est, 3),
            "forcerange_nm": round(tau_stall, 4),
            "delay_steps": int(round(latency_ms / (SIM_DT_S * 1000.0))),
            "sim_dt_s": SIM_DT_S,
        },
        "est_note": (
            "SysID fit parameters (est.); verify against real STS3215 bench capture "
            "before updating sim/."
        ),
    }
