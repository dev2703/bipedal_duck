<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Troubleshooting

Symptom → cause → fix. Each entry is dated. Entries dated 2026-12-15 come from reading the code and from simulation, **not from hardware incidents**; thresholds marked `est.` are unmeasured. See [BRINGUP.md](BRINGUP.md), [WIRING.md](WIRING.md) and [ADR-0001.md](ADR-0001.md).

A software fault never replaces the latching hardware E-stop. If the robot is doing something dangerous, press it.

**Where to look**

| What | Meaning |
|---|---|
| `reason` from `run` | `ok`, `interrupt`, or the fault that stopped the loop |
| `robot.fault()` | `estop`, `pico`, `imu_stale`, `bus`, `servo`, `low_volts`, `hot` (highest priority first) |
| `fall`, `sim_fall` | Added by the loop and the simulator |
| `bus.bad_packets`, `robot.missed_reads`, `robot.last_servo_errors` | Servo bus health |
| `bridge.bad_frames`, `bridge.fault`, `bridge.foot` | Pico link health |

## Balance and motion

### 2026-12-15: standing shake, drift or oscillation

- **Cause:** IMU frame wrong (`imu_to_robot` never solved), stale observations, a late control loop, or a model that is not yet identified.
- **Check the frame:** run the [BRINGUP.md](BRINGUP.md) §4.2 snippet with `RobotConfig.load("robot.json")` (not `RobotConfig.default()`, which uses identity). Upright `gravity` is about `(0, 0, -1)`, beak-down makes x positive, left-side-down makes y positive. If not, redo [BRINGUP.md](BRINGUP.md) §4.2.
- **Check timing:** `late_ticks` in the `Stats` from `run` should be 0.
- **Probe delay in sim** with a trained policy (`make rl_train` writes `rl/artifacts/policy.onnx`; it is not in git). One tick is 20 ms. `--delay-ticks` delays observations, not commands:

  ```sh
  uv run --locked --group rl python -m runtime.loop --sim \
      --policy rl/artifacts/policy.onnx --cmd stand --delay-ticks 3
  ```

  `hold` and `head_wave` ignore observations, so they cannot show this. With the trained policy, 4 ticks of IMU delay destabilised `walk` into falling and increased 4 s stand drift substantially.
- **Compare a hardware log:** `uv run --locked python -m runtime.commission replay logs/bench_hold.jsonl`. Large `q` error points to tracking lag, compliance/load, or mechanical binding — **not** sign or zero (logged `q` is decoded with the same sign and centre used to command; verify sign and zero visually via `wiggle` and `zero`).
- **Fix:** repair the measurement or the timing. Do not tune gains to hide a latency or hardware fault.

## Faults

### 2026-12-15: `imu_stale`, or the loop will not start

- **Cause:** no IMU frame yet, or `age_ms` plus time since the host received it is over 100 ms `est.`.
  - `main.py` is not running on the Pico, or the UART is wrong: TX/RX swapped, Pi login console still on the port, wrong device (`/dev/serial0` Base, `/dev/ttyAMA0` Edge).
  - BNO085 dropped a report. The Pico sends `IMU` only once it has both rotation vector and gyro, and ages the frame by the older one.
  - I2C wiring or `R1_SDA` / `R2_SCL` missing.
  - SH-2 initialisation is bench-gated and may never have produced reports.
- **Fix:** run [WIRING.md](WIRING.md) §8 T2 (I2C scan shows `0x4a`) and T3. Watch `bridge.imu` and `bridge.bad_frames`. The hardware loop needs IMU frames even for `HoldPose`; `check_tilt=False` does not bypass this.

### 2026-12-15: `pico`

- **Cause:** the Pico saw no heartbeat for over 200 ms. With no host talking it latches this about 200 ms after boot, and re-arms only after 3 heartbeats.
- **Fix:** call `robot.read()` every 20 ms until `robot.fault()` clears, then call `run` at once, as in [BRINGUP.md](BRINGUP.md) §5.2. If it trips mid-run, look for a blocked loop or a blocking serial reader.

### 2026-12-15: `estop` with the button released, or random foot contacts

- **Cause:** `ESTOP_SENSE` or a foot input floating or shorted. The firmware enables no internal pulls (RP2350 erratum E9), so `R3_FOOT_L`, `R4_FOOT_R` and `R5_ESTOP_PU` are mandatory.
- **Fix:** check the three 10 kΩ pull-ups to `3V3_PICO` and the aux contact wiring ([WIRING.md](WIRING.md) §3.5).

### 2026-12-15: `bus`, or `bus.bad_packets` rising

- **Cause:**
  - Servo rail dead: E-stop, blown `F_MAIN`, open relay or unplugged E-stop tether. An unplugged tether kills the rail but does **not** report `estop`.
  - Stray bytes or RX desync, or the wrong port or baud (must be 1 Mbps).
  - Two servos with the same ID replying together.
  - Loose daisy-chain lead, or the adapter ground not joined to hub ground.
  - 2S LiPo sag under peak load browning out servos.
- **Note:** more than 3 `est.` incomplete reads in a row trips it; before the first complete read, one is enough.
- **Fix:** run [WIRING.md](WIRING.md) §8 T7 to find missing IDs, then split chains to isolate the fault. Check duplicates one servo at a time (T6). Feel the first lead of each leg chain for heat (GAP-6).

### 2026-12-15: `servo`

- **Cause:** a servo returned a non-zero error byte. Bit 0 is input voltage and bit 2 is overheat (`est.` — verify against the Feetech STS3215 datasheet).
- **Fix:** read `robot.last_servo_errors` (ID → byte). For bit 0 on a fresh pack, see [WIRING.md](WIRING.md) §9 GAP-5: many STS3215 7.4 V listings stop at 7.4 V, a full 2S pack is 8.4 V.

### 2026-12-15: `low_volts`

- **Cause:** the lowest servo reads under 6.4 V `est.` on `2S_SERVO`: flat pack, low C-rating, or drop across fuse, relay and wiring.
- **Fix:** charge the pack, check its C-rating, measure at the far ankle under load ([WIRING.md](WIRING.md) §8 T8). Stop using the pack at 6.6 V `est.` under load.

### 2026-12-15: `hot`

- **Cause:** a servo reports over 70 °C `est.`: stall, binding joint or too much payload.
- **Fix:** let it cool, move the joint by hand with torque off, recheck mass and `zero`.

### 2026-12-15: `fall`

- **Cause:** trunk tilted past about 45 degrees (up-axis cosine under 0.7), either really or because `imu_to_robot` is wrong. It is fatal: torque cuts with no ease-down, so support the robot.
- **Fix:** if it was upright, verify the IMU frame as above.

### 2026-12-15: `ramp_to aborted on ...` (direct `ramp_to`) or `run` returning a fault before torque-on

- **Cause:** `ramp_to` refuses torque under any fault, tilt or missing IMU. `run` returns that label as `reason`.
- **Fix:** follow the entry for the label. Then check battery charge and C-rating, the E-stop latch, and the `commission imu` pose signs.

## Calibration and logs

### 2026-12-15: `zero` or `wiggle` refuses

| Message | Cause and fix |
|---|---|
| `No module named 'serial'` | Add `--group pi` |
| `Config file not found` | `--config` path wrong; it never falls back to defaults |
| `failed to answer REG_POS` | `zero` sync-read got no reply from that servo (unpowered or wrong ID) |
| `TimeoutError: STS packet timeout` | `wiggle` got no reply from that servo (unpowered, wrong ID, or silent bus) |
| `Zero capture jump ... exceeds max_jump_rad` | Pose or horn moved. Fix it; `--force` only on first setup |
| `is outside limits` | Run `zero`, or move the joint inside its range with torque off |

### 2026-12-15: `to_sysid_csv` raises `missing measured field(s)`

- **Cause:** `volts`, `current_a`, `tx_t` or `rx_t` absent. `run()` never records `current_a`, `tx_t` or `rx_t`, and simulator logs have no `volts`.
- **Fix:** capture them on the bench. `allow_estimated=True` is only a pipeline check. Do not fill in `tx_t == rx_t`: it halves the fitted latency.

## Tooling

### 2026-12-15: MuJoCo aborts on headless Linux, or the macOS viewer will not open

- **Cause:** the default GLFW backend needs a display; on macOS the passive viewer needs `mjpython`.
- **Fix, Linux:** `sudo apt-get install -y --no-install-recommends libegl1 libgl1`, then prefix the command with `MUJOCO_GL=egl`. CI's CAD job installs `libgl1 libglu1-mesa libxrender1`.
- **Fix, macOS:** use `make stand`, or `uv run --locked mjpython -m runtime.commission replay LOG --view`.

### 2026-12-15: Modal training fails

| Symptom | Cause and fix |
|---|---|
| `modal: command not found` | Modal is not a project dependency; install and authenticate its CLI |
| `No module named` `electronics` or `firmware` | Those packages are not in the image. Do not import `runtime.config`, `runtime.log` or `runtime.sts` at module level in training code |
| `No module named runtime` | The `add_local_dir("runtime", ...)` line was removed from `rl/train_modal.py` |
| Missing `third_party/` assets | Run `make assets`, or use `make rl_train` |
| `deadline_s must be in (0, 840.0]` | `MODAL_DEADLINE_CAP_S` is `MODAL_TIMEOUT_S - 60` (840 s today) |

Budget: `$100` of Modal credit in total, under `$5` per run. Keep the container timeout and `retries=0`, and stay on CPU (`gpu=None`).
