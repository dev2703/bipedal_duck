# SPDX-License-Identifier: Apache-2.0
"""Per-tick JSONL telemetry logger and STS3215 SysID CSV bridge (no MuJoCo)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from electronics.spec import SYSID_CSV_COLUMNS
from runtime.config import MAX_SERVO_ID, STS_JOINTS, RobotConfig
from sim.hal import JOINTS, STALL_NM, Obs, pack_joints, require_real, require_vec

_REQUIRED_KEYS = frozenset({"t", "q", "qd", "load"})
_N_JOINTS = len(JOINTS)


def _require_1d_vec(values: object, name: str) -> list[float]:
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 1D numeric sequence: {values!r}")
    return require_vec(values, raw.shape[0], name).tolist()


def _normalize_targets(targets: Mapping[str, float] | Sequence[float] | None) -> list[float] | None:
    if targets is None:
        return None
    if isinstance(targets, Mapping):
        if any(isinstance(v, bool | np.bool_) for v in targets.values()):
            raise ValueError("targets values must be finite real numbers, not bool")
        return pack_joints(dict(targets), "targets").tolist()
    return require_vec(targets, _N_JOINTS, "targets").tolist()


def _validate_tx_rx(
    tx_raw: object, rx_raw: object, prefix: str = ""
) -> tuple[float | None, float | None]:
    tx_t = None if tx_raw is None else require_real(tx_raw, f"{prefix}tx_t")
    rx_t = None if rx_raw is None else require_real(rx_raw, f"{prefix}rx_t")
    if tx_t is not None and rx_t is not None and rx_t < tx_t:
        raise ValueError(f"{prefix}rx_t must be >= tx_t: rx_t={rx_t}, tx_t={tx_t}")
    return tx_t, rx_t


class TickLog:
    """Append-only compact JSONL telemetry writer for robot and sim ticks."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("w", encoding="utf-8")
        self._closed = False

    def __enter__(self) -> TickLog:
        if self._closed:
            raise ValueError("TickLog is closed")
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Flush and close the underlying JSONL file."""
        if not self._closed:
            self._fp.flush()
            self._fp.close()
            self._closed = True

    def record(
        self,
        obs: Obs,
        *,
        action: Sequence[float] | None = None,
        targets: Mapping[str, float] | Sequence[float] | None = None,
        volts: float | None = None,
        temp_c: float | None = None,
        tx_t: float | None = None,
        rx_t: float | None = None,
        current_a: float | None = None,
        why: str | None = None,
    ) -> None:
        """Validate and append one telemetry tick as a compact JSONL line."""
        if self._closed:
            raise ValueError("Cannot record to a closed TickLog")
        if why is not None and not isinstance(why, str):
            raise ValueError(f"why must be a str or None: {why!r}")
        tx_val, rx_val = _validate_tx_rx(tx_t, rx_t)

        row = {
            "t": require_real(obs.t, "obs.t"),
            "q": require_vec(obs.qpos, _N_JOINTS, "obs.qpos").tolist(),
            "qd": require_vec(obs.qvel, _N_JOINTS, "obs.qvel").tolist(),
            "load": require_vec(obs.torque, _N_JOINTS, "obs.torque").tolist(),
            "volts": None if volts is None else require_real(volts, "volts"),
            "temp": None if temp_c is None else require_real(temp_c, "temp_c"),
            "tx_t": tx_val,
            "rx_t": rx_val,
            "current_a": None if current_a is None else require_real(current_a, "current_a"),
            "gravity": None
            if obs.gravity is None
            else require_vec(obs.gravity, 3, "obs.gravity").tolist(),
            "gyro": None if obs.gyro is None else require_vec(obs.gyro, 3, "obs.gyro").tolist(),
            "action": None if action is None else _require_1d_vec(action, "action"),
            "targets": _normalize_targets(targets),
            "why": why,
        }
        self._fp.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self._fp.flush()


def load_log(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate a JSONL telemetry log into a list of tick dicts."""
    src = Path(path)
    lines = src.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Log file is empty: {src}")

    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"Blank line {lineno} in log file: {src}")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at line {lineno} in {src}") from exc
        if not isinstance(obj, dict) or not (_REQUIRED_KEYS <= obj.keys()):
            raise ValueError(
                f"Line {lineno} in {src} must be a dict containing {sorted(_REQUIRED_KEYS)}"
            )
        require_real(obj["t"], f"line {lineno} t")
        require_vec(obj["q"], _N_JOINTS, f"line {lineno} q")
        require_vec(obj["qd"], _N_JOINTS, f"line {lineno} qd")
        require_vec(obj["load"], _N_JOINTS, f"line {lineno} load")
        if obj.get("targets") is not None:
            require_vec(obj["targets"], _N_JOINTS, f"line {lineno} targets")
        if obj.get("gravity") is not None:
            require_vec(obj["gravity"], 3, f"line {lineno} gravity")
        if obj.get("gyro") is not None:
            require_vec(obj["gyro"], 3, f"line {lineno} gyro")
        if obj.get("volts") is not None:
            require_real(obj["volts"], f"line {lineno} volts")
        if obj.get("temp") is not None:
            require_real(obj["temp"], f"line {lineno} temp")
        _validate_tx_rx(obj.get("tx_t"), obj.get("rx_t"), f"line {lineno} ")
        if obj.get("current_a") is not None:
            require_real(obj["current_a"], f"line {lineno} current_a")
        rows.append(obj)
    return rows


def to_sysid_csv(
    log_path: str | Path,
    joint: str,
    out_csv: str | Path,
    *,
    servo_id: int | None = None,
    default_bus_v: float = 7.4,
    allow_estimated: bool = False,
) -> Path:
    """Convert one joint's logged telemetry ticks into a SysID CSV for ``electronics.sysid_fit``.

    Requires measured ``volts``, ``current_a``, ``tx_t``, and ``rx_t`` on every tick unless
    ``allow_estimated=True`` is passed for approximate/uncalibrated conversion.
    """
    if joint not in JOINTS:
        raise ValueError(f"Unknown joint: {joint!r}")
    default_v = require_real(default_bus_v, "default_bus_v", gt=0.0)

    if servo_id is None:
        sid = RobotConfig.default().servos[joint][0] if joint in STS_JOINTS else 0
    elif isinstance(servo_id, bool) or not isinstance(servo_id, int) or not (
        0 <= servo_id <= MAX_SERVO_ID
    ):
        raise ValueError(f"servo_id must be an int in [0, {MAX_SERVO_ID}]: {servo_id!r}")
    else:
        sid = servo_id

    rows = load_log(log_path)
    j_idx = JOINTS.index(joint)
    stall_nm = STALL_NM[joint]

    out_lines = [",".join(SYSID_CSV_COLUMNS)]
    for idx, row in enumerate(rows):
        targets = row.get("targets")
        if targets is None:
            raise ValueError(f"Log {log_path} is missing targets at tick {idx}")
        t_s = float(row["t"])
        cmd_pos_rad = float(targets[j_idx])
        pos_rad = float(row["q"][j_idx])
        vel_rad_s = float(row["qd"][j_idx])
        torque = float(row["load"][j_idx])
        load_raw = float(np.clip(1000.0 * torque / stall_nm, -1000.0, 1000.0))

        volts_raw = row.get("volts")
        current_raw = row.get("current_a")
        bus_v = None if volts_raw is None else require_real(volts_raw, f"tick {idx} volts", gt=0.0)
        current_a = (
            None if current_raw is None else require_real(current_raw, f"tick {idx} current_a")
        )
        tx_t, rx_t = _validate_tx_rx(row.get("tx_t"), row.get("rx_t"), f"tick {idx} ")

        missing = [
            name
            for name, val in (
                ("volts", bus_v),
                ("current_a", current_a),
                ("tx_t", tx_t),
                ("rx_t", rx_t),
            )
            if val is None
        ]
        if missing and not allow_estimated:
            raise ValueError(
                f"Log {log_path} tick {idx} is missing measured field(s) {', '.join(missing)}; "
                "pass allow_estimated=True only for approximate/uncalibrated conversion"
            )

        if bus_v is None:
            bus_v = default_v
        if current_a is None:
            # est. motor current proxy when bench shunt telemetry is unmeasured.
            current_a = max(0.05, abs(torque) * 1.5)
        if tx_t is None and rx_t is None:
            tx_s = rx_s = t_s
        elif tx_t is None:
            assert rx_t is not None
            tx_s, rx_s = min(t_s, rx_t), rx_t
        elif rx_t is None:
            tx_s, rx_s = tx_t, max(t_s, tx_t)
        else:
            tx_s, rx_s = tx_t, rx_t

        out_lines.append(
            f"{t_s:.6f},{sid},{cmd_pos_rad:.6f},{pos_rad:.6f},{vel_rad_s:.6f},"
            f"{load_raw:.2f},{current_a:.5f},{bus_v:.4f},{tx_s:.6f},{rx_s:.6f}"
        )

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return out_path
