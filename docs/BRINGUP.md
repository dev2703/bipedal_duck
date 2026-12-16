<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Hardware bring-up and commissioning

Runbook for the Open Duck Mini v2 build, **Base** (Pi Zero 2 W) and **Edge** (Pi 5) SKUs. Wiring, parts and electrical tests are in [WIRING.md](WIRING.md); design decisions and gates are in [ADR-0001.md](ADR-0001.md). Failures are in [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

**Status.** The host runtime is tested against the simulator and in-memory test doubles only. Nothing here has been verified on a physical robot. Numbers marked `est.` are unmeasured.

Run every command from the repo root.

## 0. Rules that apply to every step

1. **The latching hardware E-stop cuts the 2S servo rail directly** ([WIRING.md](WIRING.md) §3.1). Software faults supplement it and **never** replace it.
2. Suspend or support the robot, with a hand on the E-stop, whenever `2S_SERVO` is live. Tools and the control loop turn torque off on exit, and the robot drops.
3. Press the E-stop before plugging or unplugging any servo lead.
4. Stop your controller before releasing the E-stop, or the servos can snap to its goals.
5. The STS3215 bus stays on the SBC's USB-TTL adapter at 1 Mbps. Never connect it to the Pico 2.

## 1. Mechanical check

1. Run `make cad` to regenerate and check `cad/out/`.
2. No fit coupon ships in this repo. Before printing full parts, print a small test piece with your printer settings and try the real fasteners:
   - M2.5 board holes, 2.7 mm diameter (`M25_HOLE_DIA_MM` in `cad/params.py`).
   - M2 camera pilot bores, 2.0 mm diameter (`CAM_M2_BORE_RAD_MM` = 1.0 mm radius in `cad/sensory_head.py`).
3. Weigh the printed and bought parts. CAD masses are `est.` ([ADR-0001.md](ADR-0001.md), Slice 3).

## 2. Before applying power

1. Check polarity on the XT60, both holdup capacitors (Edge) and every diode.
2. Fit the fuses for your SKU ([WIRING.md](WIRING.md) §2).
3. Fit the external resistors: `R1_SDA`, `R2_SCL` (I2C) and `R3_FOOT_L`, `R4_FOOT_R`, `R5_ESTOP_PU`. Because of RP2350 erratum E9 the firmware enables no internal pulls (`Pin(n, Pin.IN, None)`).
4. Run [WIRING.md](WIRING.md) §8 in order:

| Test | Proves |
|---|---|
| T0 | Unpowered continuity against the net list |
| T1 | Rails on a current-limited supply; E-stop drops `2S_SERVO` |
| T2 | Pico 2 flash, inputs, BNO085 I2C address |
| T3 | Pi to Pico UART and heartbeat watchdog |
| T4 | Foot switches and E-stop telemetry |
| T5 | Antenna sweep |

Do not go on until the E-stop has been seen to kill the servo rail.

## 3. Servo IDs and horns, one servo at a time

| Joints, in order | IDs |
|---|---|
| `right_hip_yaw`, `right_hip_roll`, `right_hip_pitch`, `right_knee`, `right_ankle` | 10 to 14 |
| `left_hip_yaw`, `left_hip_roll`, `left_hip_pitch`, `left_knee`, `left_ankle` | 20 to 24 |
| `neck_pitch`, `head_pitch`, `head_yaw`, `head_roll` | 30 to 33 |

For each servo:

1. With the E-stop pressed, connect only this servo. Then release.
2. Set its ID with the [WIRING.md](WIRING.md) §8 **T6** script.
3. **Zero pose (`qpos = 0`) and horn fit:** The model's zero pose is upright with legs straight, feet parallel facing `+x`, level head facing `+x`, and antennas straight up (`right_hip_pitch` and `right_antenna` are mirrored relative to raw MJCF axes so left/right logical signs match; inspect visually with `uv run --locked mjpython -m mujoco.viewer --mjcf third_party/open_duck_mini_v2/scene.xml`, or `python` on Linux). Before mounting each horn in a joint (it moves at full speed), drive the servo to mid-range (tick 2048, `est.`), fit the horn as close to `qpos = 0` as the spline allows, and press Enter to release torque (the `try/finally` ensures Ctrl-C disables torque). Replace `20` with the new ID:

```sh
uv run --locked --group pi python -c '
import sys, serial
from runtime.sts import REG_GOAL_POS, REG_TORQUE_ENABLE, StsBus
with serial.Serial(sys.argv[1], 1_000_000, timeout=0.05) as ser:
    bus, sid = StsBus(ser), int(sys.argv[2])
    try:
        bus.write(sid, REG_GOAL_POS, (2048).to_bytes(2, "little"))
        bus.write(sid, REG_TORQUE_ENABLE, b"\x01")
        input("Fit the horn, then press Enter to release torque: ")
    finally:
        bus.write(sid, REG_TORQUE_ENABLE, b"\x00", ack=False)
' /dev/ttyACM0 20
```

4. Press the E-stop, label the servo and unplug it.

With all 14 installed, run **T7** (every ID answers), then **T8** (power under load).

## 4. Commissioning CLI

`uv run --locked python -m runtime.commission <zero|imu|wiggle|replay>`

`zero` and `wiggle` open the serial port, so they need `--group pi` (pyserial).

**Config resolution (`zero`, `imu`, `wiggle`):**

- `--config PATH` loads that file and fails with `FileNotFoundError` if it is missing.
- Without it, `./robot.json` is loaded if present, otherwise built-in defaults for `--sku` (`base` or `edge`). `--sku` is ignored when a file is loaded.

**Back up `robot.json` before every calibration change.** `zero` and `imu` overwrite it in place:

```sh
[ -f robot.json ] && cp robot.json "robot.json.$(date +%Y%m%d-%H%M%S).bak"
```

### 4.1 `zero`: capture joint centres

`zero` **disables torque on all 14 servos**, so support the robot first. Hold every joint in the model's zero pose (`qpos = 0`) while it reads. The captured ticks become logical 0 rad.

```sh
# First setup only: no calibration exists yet, so skip the jump guard. Edge: --sku edge.
uv run --locked --group pi python -m runtime.commission zero \
    --port /dev/ttyACM0 --sku base --force

# Every later run: keep the guard.
uv run --locked --group pi python -m runtime.commission zero \
    --port /dev/ttyACM0 --config robot.json --max-jump-rad 0.35
```

- Other flags: `--baud` (default 1000000), `--timeout` (default 0.05 s), `--out`.
- It saves to `--out`, else `--config`, else `robot.json`, and prints old tick, new tick and `delta_rad` per joint.
- A jump over `--max-jump-rad` aborts without saving. Find out why before using `--force`.
- Antennas are not captured.

### 4.2 `imu`: solve the mounting rotation

This needs IMU frames from the Pico 2: copy `firmware/pico2/{pins,controller,protocol,bno085,main}.py` to the Pico first ([WIRING.md](WIRING.md) §8 T2) and verify BNO085 SH-2 initialisation on the bench.

Capture gravity in the IMU frame in three poses (use `RobotConfig.default()` to capture raw IMU vectors before solving, or `RobotConfig.load("robot.json")` afterwards to verify the calibrated robot frame: upright ~`(0, 0, -1)`). Run once per pose with `2S_SERVO` off; use `/dev/ttyAMA0` on Edge:

```sh
uv run --locked --group pi python -c '
import sys, time, serial
from firmware.pico2.host_bridge import PicoHostBridge
from runtime.config import RobotConfig
from runtime.sts import StsBus, StsRobot

class Lines:  # non-blocking line reader, as in docs/WIRING.md T3
    def __init__(self, ser):
        self.ser, self.buf = ser, b""
    def write(self, data):
        self.ser.write(data)
    def read_line(self):
        self.buf += self.ser.read(self.ser.in_waiting)
        if b"\n" not in self.buf:
            return None
        line, self.buf = self.buf.split(b"\n", 1)
        return line + b"\n"

pico = serial.Serial(sys.argv[1], 115200, timeout=0)
bus = StsBus(serial.Serial(sys.argv[2], 1_000_000, timeout=0.05))
robot = StsRobot(bus, PicoHostBridge(Lines(pico)), RobotConfig.default())
for _ in range(50):
    gravity = robot.read().gravity
    time.sleep(0.02)
print("no IMU frames" if gravity is None else "%.4f %.4f %.4f" % tuple(gravity))
' /dev/serial0 /dev/ttyACM0
```

Then solve by substituting your three measured `<X Y Z>` vectors (do **not** guess — `--out robot.json` overwrites `imu_to_robot` in place):

```sh
uv run --locked python -m runtime.commission imu \
    --still <X Y Z> --beak-down <X Y Z> --left-side <X Y Z> \
    --out robot.json
```

- `--still` is upright, `--beak-down` is nose tipped down, `--left-side` is left side down. Tip at least 15 degrees from upright.
- The result is a right-handed `SO(3)` matrix stored as `imu_to_robot`. It is **only printed** unless you pass `--out` or `--config`.
- `--max-ortho-err-deg` (default 30) bounds how far from 90 degrees the two tilt directions may be. A `chirality invalid` error means a pose was swapped or mirrored.

### 4.3 `wiggle`: check one joint

Robot supported, E-stop in hand:

```sh
uv run --locked --group pi python -m runtime.commission wiggle \
    --joint head_yaw --port /dev/ttyACM0 --config robot.json \
    --amp-rad 0.1 --steps 100 --sleep-s 0.02
```

- Raised-cosine path `0 -> +amp -> -amp -> 0` around the present pose, then torque off.
- `--joint` takes the 14 STS joints. `--amp-rad` is at most 0.25, `--steps` at least 4 (default 10, too quick to watch).
- It refuses to start if the joint is outside its configured limits.
- **Watch the direction.** The printed `min_delta` / `max_delta` use the same sign as the command, so they cannot detect a reversed servo. If the first motion is opposite to the **logical positive direction** (note: `sim/hal.py` mirrors `right_hip_pitch` and `right_antenna` relative to the raw MJCF axes so left/right logical signs match), flip that joint in `signs` in `robot.json`.

### 4.4 `replay`: compare a log with the simulator

Offline, on your development machine (needs `make assets`):

```sh
uv run --locked python -m runtime.commission replay logs/bench_hold.jsonl
```

It drives the logged `targets` through Mode B MuJoCo and reports per-joint RMSE of `q` (rad) and `load` (Nm). Add `--view` to watch; on macOS use `uv run --locked mjpython -m runtime.commission replay logs/bench.jsonl --view`. A log produced by the simulator gives about zero error by construction; only hardware logs tell you anything.

## 5. Stand first

Order: simulator, then `HoldPose`, then `HeadWave`, and only then an RL policy.

### 5.1 Rehearse in the simulator

The wired CLI is **simulator only** (`--sim` is required). `make run-sim` runs the `head_wave` stand for 4 s; `make commission` only prints the commissioning help.

```sh
make assets
uv run --locked python -m runtime.loop --sim --policy hold --cmd stand --seconds 4
uv run --locked python -m runtime.loop --sim --policy head_wave --log logs/sim.jsonl
```

It prints `reason=`, tick timing and `dist_x_m=`, and exits 0 only for `reason=ok`.

### 5.2 Hardware: handoff boundary

**There is no hardware CLI yet.** `StsRobot` with `runtime.loop.run` is a Python API, verified against test doubles, **awaiting physical bench verification**. It cannot start until Pico `IMU` frames flow.

Complete sections 2 to 4 and T8 first. Copy `main.py` to the Pico ([WIRING.md](WIRING.md) §8 T2). Save this as `bench_stand.py` in the repo root:

```python
import sys
import time

import serial

from firmware.pico2.host_bridge import PicoHostBridge
from rl.spec import COMMANDS
from runtime.config import RobotConfig
from runtime.log import TickLog
from runtime.loop import HeadWave, HoldPose, run
from runtime.sts import StsBus, StsRobot


class Lines:  # non-blocking line reader, as in docs/WIRING.md T3
    def __init__(self, ser):
        self.ser, self.buf = ser, b""

    def write(self, data):
        self.ser.write(data)

    def read_line(self):
        self.buf += self.ser.read(self.ser.in_waiting)
        if b"\n" not in self.buf:
            return None
        line, self.buf = self.buf.split(b"\n", 1)
        return line + b"\n"


wave = "--wave" in sys.argv
policy = HeadWave() if wave else HoldPose()
pico = serial.Serial(sys.argv[1], 115200, timeout=0)
bus = StsBus(serial.Serial(sys.argv[2], 1_000_000, timeout=0.05))
bridge = PicoHostBridge(Lines(pico))
robot = StsRobot(bus, bridge, RobotConfig.load("robot.json"))

# Warm up before opening the log so an aborted pre-check never overwrites old data.
deadline = time.monotonic() + 2.0
while True:
    robot.read()
    why = robot.fault()
    if why is None and bridge.foot is not None and bridge.fault is not None:
        break
    if time.monotonic() > deadline:
        sys.exit(f"not ready: fault={why} foot={bridge.foot} pico={bridge.fault}")
    time.sleep(0.02)

log_path = "logs/bench_wave.jsonl" if wave else "logs/bench_hold.jsonl"
with TickLog(log_path) as log:
    reason, stats = run(
        robot,
        policy,
        COMMANDS["stand"],
        seconds=5.0,
        ramp_s=3.0,
        realtime=True,
        ease_on_soft_fault=True,
        log=log,
        head_fn=policy.head_targets if wave else None,
    )
print(reason, stats, f"bad_packets={bus.bad_packets} bad_frames={bridge.bad_frames}")
```

On Edge the Pico port is `/dev/ttyAMA0`. With the robot supported and a hand on the latching E-stop:

```sh
uv run --locked --group pi python bench_stand.py /dev/serial0 /dev/ttyACM0          # HoldPose -> logs/bench_hold.jsonl
uv run --locked --group pi python bench_stand.py /dev/serial0 /dev/ttyACM0 --wave   # HeadWave -> logs/bench_wave.jsonl
```

- `ramp_s=3.0` enables torque at the present pose and ramps to the crouch. It refuses under any fault, tilt or missing IMU.
- Pass: `ok`, `late_ticks` of 0 (20 ms budget), no new `bad_packets`, and the head moving the expected way.
- `run` always turns torque off on exit. A soft fault eases to the crouch first; `estop`, `pico` and `fall` do not.

## 6. SysID workflow

`TickLog` → `commission replay` → `runtime.log.to_sysid_csv` → `electronics.sysid_fit.fit`

`to_sysid_csv` requires measured `volts`, `current_a`, `tx_t` and `rx_t` on every tick. **`run()` does not record `current_a`, `tx_t` or `rx_t`**, so its logs are rejected by default. A real fit needs a bench capture that you write: call `TickLog.record` with a shunt reading and separate send and receive times, on a motion that excites the servo (at least 20 rows). No such tool ships yet.

`allow_estimated=True` is for checking the pipeline only:

```python
from electronics.sysid_fit import fit
from runtime.log import to_sysid_csv

csv = to_sysid_csv("logs/bench_hold.jsonl", "left_knee", "logs/left_knee.csv", allow_estimated=True)
print(fit(csv))
```

It proxies current from load and, with no timestamps, sets `tx_t == rx_t`, which halves the fitted latency. Do not feed these numbers into the model. A log without enough load raises `ValueError` (a static stand typically fails; use a loaded/dynamic leg motion once a SysID capture script is written).

## 7. Unmeasured thresholds

| Value | Used for | Source |
|---|---|---|
| Register addresses `40/42/56/62` & error bits `0/2` (`est.` / unverified) | Torque/goal/pos/volt reads & writes (verify against Feetech STS3215 table before first bench write) | `runtime/sts.py` |
| 6.4 V `est.` on `2S_SERVO` | `low_volts` fault (register 62) | `RAILS` in `electronics/spec.py` |
| 6.6 V `est.` under load on the pack | Stop using the pack | [WIRING.md](WIRING.md) §0 |
| 70 °C `est.` | `hot` fault | `max_temp_c` default of `StsRobot` |
| 100 ms `est.` | `imu_stale` fault | `max_imu_age_ms` default of `StsRobot` |
| 3 `est.` missed reads | `bus` fault | `max_missed_reads` default of `StsRobot` |
| 5.2 rad/s `est.` | No-load joint speed | `STS3215_MAX_VEL_RAD_S` in `sim/hal.py` |
| Speed and load registers, sign bits, load scale `est.` | Telemetry decode | `runtime/sts.py` |
| Tick 2048 `est.` | Default centre until `zero` | `DEFAULT_CENTRE_TICK` |
