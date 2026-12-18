<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Electronics build: schematic, carrier board and wiring

This is the bench guide for the ADR-0001 Slice 4 electronics. It covers both SKUs: **Base** (Pi Zero 2 W) and **Edge** (Pi 5 4GB).

- **Source of truth.** Nets, refdes, pins and rail gauges come from `electronics/spec.py` (`NETS`, `PICO_PINS`, `RAILS`) and from `electronics/kicad/{base,edge}_bom.csv`. A few things in the generated netlist can't be built as drawn. Each departure from it is tagged `DEV-n` and listed in §9.
- **Status.** Nothing here has been bench-measured. Currents, drops, masses and any rating not quoted from a datasheet are `est.`.
- **Scope.** Battery, fuses, E-stop, the 2S servo rail, the 14x STS3215 bus, the 5 V rails, Pi, Pico 2, BNO085, foot switches and the MG90S antennas. The camera, mics and speaker are not in `spec.py`, so they are not covered here.

## 0. Safety rules

1. For the first power-up, use a current-limited bench supply set to 7.4 V / 0.5 A, not the LiPo (§8 T1).
2. Fuse every wire at the point where it leaves a bigger one (§3.1). `F_MAIN` goes within 5 cm of the XT60.
3. The E-stop cuts `2S_SERVO` only. Servos and antennas go limp; the Pi and Pico stay up. Support the robot before you press it or release it.
4. Stop using the pack at **6.6 V under load** (`2S_BATT` `min_v`, 3.3 V/cell). Unplug the XT60 before charging on a 2S balance charger.
5. Never plug or unplug a servo lead while `2S_SERVO` is live.
6. Power the Pi from `5V_SBC` only. Never connect its own USB-C PSU at the same time.

## 1. Block diagram

```
 2S LiPo 6.6-8.4 V   J_BATT (XT60)
   |
   | 2S_BATT
   +--[F_SBC 3 A Base (DEV-5) / 7.5 A Edge]-(Edge: D_SBC_OR, 2x 3300 uF)-- U_SBC_BUCK 5 V
   |                                                                          | 5V_SBC
   |      Pi header pins 2+4 (J_SBC.5V) <-------------------------------------+
   |      Pico 2 VSYS via D_VSYS (DEV-1) -> 3V3_PICO -> BNO085, R1..R5 <------+
   |      SW_ESTOP (NC) -> K_ESTOP coil (DEV-3) <-----------------------------+
   |      U_USBTTL bus adapter, powered through the Pi's USB port
   |
   +--[F_MAIN 20 A Base / 25 A Edge]-- 2S_PROTECTED -- K_ESTOP contact (NO) -- 2S_SERVO
                                                                                 |
                hub (DEV-4): +-- left leg   5x STS3215  IDs 20-24 <--------------+
                             +-- right leg  5x STS3215  IDs 10-14 <--------------+
                             +-- neck/head  4x STS3215  IDs 30-33 <--------------+
                             +--[F_ANT 3 A (DEV-6)]-- U_ANT_BEC 5 V -- 2x MG90S

 Signals: Pi USB -> U_USBTTL -> STS_DATA -> hub D (half-duplex, 1 Mbps)
          Pi GPIO14/15 UART <-> Pico GP1/GP0 (115200 8N1, CRC-8 frames)
          Pico GP2/GP3 antenna PWM | GP4/GP5 BNO085 I2C | GP6/GP7 feet | GP8 E-stop aux (read-only)
```

## 2. Parts

| Ref | Base | Edge | Example part | Notes |
|---|---|---|---|---|
| `J_BATT` | x | x | XT60 male, robot side | The pack side is the XT60 female. Use a 2S LiPo rated for 25 A or more continuous (`est.`) |
| `F_MAIN` | 20 A | 25 A | ATM mini blade fuse in an inline holder | 16 AWG Base, 14 AWG Edge |
| `F_SBC` | 3 A (DEV-5) | 7.5 A (DEV-7) | ATM mini blade fuse in an inline holder | Tapped at the XT60, ahead of `F_MAIN` |
| `F_ANT` (DEV-6) | 3 A | 3 A | ATM mini blade fuse in an inline holder | Feeds the antenna BEC |
| `SW_ESTOP` + `SW_ESTOP_AUX` | x | x | 22 mm latching mushroom E-stop, twist to release, **1 NC + 1 NO** blocks | NC drives the coil (DEV-3). NO goes to GP8 |
| `K_ESTOP` (DEV-3) | x | x | Songle SLA-05VDC-SL-A, or a "5 V 30 A relay module" built on SLA-05VDC-SL-C | 5 V coil, 27.7 ohm, 180 mA. 30 A max switching. The datasheet gives AC ratings only, so the DC rating is `est.` |
| `D_K` (DEV-3) | x | x | 1N4007 | Coil flyback diode. Most relay modules already have one |
| `U_SBC_BUCK` | x | x | Pololu D36V28F5 (5 V 3.2 A, 5.3-50 V in) on Base; D36V50F5 (5 V 5.5 A, 5.5-50 V in) on Edge | Output is +/-4 %. See GAP-2 |
| `D_SBC_OR` | - | x | SK84, 40 V 8 A Schottky, SMC | VF about 0.5 V (`est.`) |
| `C_HOLDUP_1`, `C_HOLDUP_2` | - | x | 3300 uF 16 V low-ESR radial, 12.5 mm | Mind the polarity |
| `U_ANT_BEC` | x | x | Pololu D36V28F5 | 5 V +/-4 % |
| `U_USBTTL` | x | x | Waveshare Bus Servo Adapter (A) | CH343 chip. Both jumpers on **B**. Rated 5 A max, so it carries data only (DEV-4) |
| `U_PICO2` | x | x | Raspberry Pi Pico 2 with headers | |
| `D_VSYS` (DEV-1) | x | x | 1N5819 or SS14 Schottky | Anode on `5V_SBC`, cathode on VSYS |
| `U_BNO085` | x | x | Adafruit 4754 | VIN accepts 3-5 V. 10 kohm pull-ups on board. I2C address 0x4A |
| `R1_SDA`, `R2_SCL` | x | x | 4.7 kohm 1/4 W | Pull-ups to `3V3_PICO` |
| `R3_FOOT_L`, `R4_FOOT_R`, `R5_ESTOP_PU` | x | x | 10 kohm 1/4 W | RP2350-E9 external pull-ups to `3V3_PICO` |
| `R6_LED`, `D_FAULT` | - | - | not fitted (DEV-2) | The on-board LED on GP25 is the fault LED |
| `J_FOOT_L`, `J_FOOT_R` | x | x | SPST-NO microswitch per sole, e.g. Omron D2F-01L | Closes on ground contact |
| `J_ANT_L`, `J_ANT_R` | x | x | Tower Pro MG90S x2 | |
| `J_SBC` | Pi Zero 2 W | Pi 5 4GB + Active Cooler | | |
| Servos | x | x | 14x Feetech **STS3215 7.4 V C001 (1:345)** | The 12 V variants look identical. Check the label |
| Cables | x | x | Adapter lead: micro-USB OTG to USB-C (Base), USB-A to USB-C (Edge). 5264-type 3-pin servo leads | |
| Wire | x | x | Silicone, red and black: 14 / 16 / 18 / 20 / 22 AWG. 26 AWG for signals | |

## 3. Schematic

The ASCII convention is `REF.pin`, with `NET` in capitals. `A>K` marks a diode, anode first.

### 3.1 Battery, fuses and E-stop

```
J_BATT.1 (+) --+--[F_MAIN 20 A Base / 25 A Edge]-- 2S_PROTECTED -- K_ESTOP.COM
   2S_BATT     |                                                   K_ESTOP.NO -- 2S_SERVO (3.3)
               +--[F_SBC 3 A Base (DEV-5) / 7.5 A Edge]-- U_SBC_BUCK (3.2)
J_BATT.2 (-) -- GND

5V_SBC -- SW_ESTOP (NC) -- ESTOP_COIL --+-- K_ESTOP coil (+)
                                        |     D_K 1N4007: K to coil (+), A to coil (-)
GND ------------------------------------+-- K_ESTOP coil (-)

3V3_PICO -- R5_ESTOP_PU 10k --+-- U_PICO2.GP8 (pin 11)   ESTOP_SENSE
                              +-- SW_ESTOP_AUX (NO) -- GND
```

| E-stop | NC (coil) | K_ESTOP | `2S_SERVO` | NO (aux) | GP8 | `FOOT` estop field |
|---|---|---|---|---|---|---|
| Released | closed, 180 mA | closed | live | open | 1 | 0 |
| Pressed (latched) | open | open | dead | closed | 0 | 1 |
| Tether unplugged | open | open | dead | open | 1 | 0 |

The last row is fail-safe for power: the rail goes dead. The telemetry does not see it, which is acceptable because the aux contact is read-only.

### 3.2 5 V SBC supply

```
Base: 2S_BATT --[F_SBC 3 A]-- U_SBC_BUCK.VIN   (Pololu D36V28F5)
Edge: 2S_BATT --[F_SBC 7.5 A]-- 2S_SBC_FUSED -- D_SBC_OR (A>K, SK84) -- 2S_SBC_HOLDUP --+-- C_HOLDUP_1 (+) 3300 uF (-) -- GND
                                                                                        +-- C_HOLDUP_2 (+) 3300 uF (-) -- GND
                                                                                        +-- U_SBC_BUCK.VIN (Pololu D36V50F5)

U_SBC_BUCK.VOUT -- 5V_SBC --+-- J_SBC.5V   = Pi header pins 2 and 4
                            +-- D_VSYS (A>K, 1N5819) -- U_PICO2.VSYS (pin 39)        (DEV-1)
                            +-- SW_ESTOP NC -- K_ESTOP coil (3.1)
                            +-- U_USBTTL.5V through the Pi's USB port (no extra wire)
U_SBC_BUCK.GND -- GND --+-- J_BATT.2, on its own wire (W9)
                        +-- J_SBC.GND = Pi pins 6 (+14 on Edge)
```

On Edge, the 6600 uF bank charges in about 1 ms (`est.`) when the XT60 goes in, so a small spark there is expected.

### 3.3 Servo rail and bus

```
2S_SERVO (16 AWG) -- hub V --+-- J_STS_L.V -> left leg:  20 hip_yaw > 21 hip_roll > 22 hip_pitch > 23 knee > 24 ankle
                             +-- J_STS_R.V -> right leg: 10 hip_yaw > 11 hip_roll > 12 hip_pitch > 13 knee > 14 ankle
                             +-- J_STS_H.V -> neck/head: 30 neck_pitch > 31 head_pitch > 32 head_yaw > 33 head_roll
                             +--[F_ANT 3 A]-- U_ANT_BEC.VIN (3.4)
GND --------------- hub G ---+-- J_STS_L.G, J_STS_R.G, J_STS_H.G, U_ANT_BEC.GND
                             +-- U_USBTTL servo socket G   (data return: required)
U_USBTTL servo socket D -- hub D -- J_STS_L.D, J_STS_R.D, J_STS_H.D     STS_DATA
U_USBTTL servo socket V -- cut and insulate at both ends; never join it to 2S_SERVO
U_USBTTL DC jack and green terminal -- leave empty
U_USBTTL USB-C -- Pi USB (Base: micro-USB "USB" OTG port; Edge: any USB-A port)
```

`J_STS_BUS` is a single 3-pin header in the netlist, but it can't carry 14 servos. The adapter is limited to 5 A, and 5264-type pins are about 3 A each (`est.`). The hub therefore feeds three chains in parallel, and the adapter contributes only D and G. The servo IDs follow the Open Duck Mini v2 runtime convention.

### 3.4 Antennas

```
2S_SERVO --[F_ANT 3 A]-- U_ANT_BEC.VIN (D36V28F5)   U_ANT_BEC.VOUT -- 5V_ANTENNA_BEC --+-- J_ANT_L.VCC (red)
                         U_ANT_BEC.GND -- GND                                         +-- J_ANT_R.VCC (red)
U_PICO2.GP2 (pin 4) -- ANT_L_PWM -- J_ANT_L.PWM (orange)     J_ANT_L.GND (brown) -- GND
U_PICO2.GP3 (pin 5) -- ANT_R_PWM -- J_ANT_R.PWM (orange)     J_ANT_R.GND (brown) -- GND
```

The PWM is 50 Hz with 3.3 V logic. `controller.py` clamps pulses to 1000-2000 us and holds 1500 us neutral on any fault.

### 3.5 Pico 2 I/O

```
                 U_PICO2
PICO_UART_TX  GP0  pin 1  ---> Pi GPIO15 RXD (pin 10)        J_SBC.UART_RX
PICO_UART_RX  GP1  pin 2  <--- Pi GPIO14 TXD (pin 8)         J_SBC.UART_TX
GND                pin 3  ---- Pi GND (pin 9)
ANT_L_PWM     GP2  pin 4  ---- J_ANT_L.PWM
ANT_R_PWM     GP3  pin 5  ---- J_ANT_R.PWM
I2C_SDA       GP4  pin 6  --+- U_BNO085.SDA                  R1_SDA 4.7k to 3V3_PICO
I2C_SCL       GP5  pin 7  --+- U_BNO085.SCL                  R2_SCL 4.7k to 3V3_PICO
FOOT_SW_L     GP6  pin 9  ---- J_FOOT_L.1 (J_FOOT_L.2 = GND) R3_FOOT_L 10k to 3V3_PICO
FOOT_SW_R     GP7  pin 10 ---- J_FOOT_R.1 (J_FOOT_R.2 = GND) R4_FOOT_R 10k to 3V3_PICO
ESTOP_SENSE   GP8  pin 11 ---- SW_ESTOP_AUX.1 (.2 = GND)     R5_ESTOP_PU 10k to 3V3_PICO
3V3_PICO      3V3(OUT) pin 36 -- U_BNO085.VCC (breakout VIN), R1..R5  (keep under 300 mA)
5V_SBC  -- D_VSYS --> VSYS pin 39;  GND pins 3, 8, 13, 38
FAULT_LED     GP25: on-board LED, not on the header (DEV-2)
```

The firmware configures inputs as `Pin(n, Pin.IN, None)`, with no internal pull (RP2350-E9). That means R3, R4 and R5 are mandatory: without them the inputs float. On the I2C lines, R1/R2 in parallel with the breakout's 10 k give about 3.2 kohm.

## 4. Net list

Each row holds the exact members `electronics/spec.py` lists for that SKU, minus KiCad `PWR_*` flags. §8 T0 checks continuity against this table.

| SKU | Net | Members (`REF.pin`) | Build note |
|---|---|---|---|
| base | `2S_BATT` | `J_BATT.1`, `F_MAIN.1`, `U_SBC_BUCK.VIN` | Buck VIN goes through `F_SBC` 3 A (DEV-5) |
| edge | `2S_BATT` | `J_BATT.1`, `F_MAIN.1`, `F_SBC.1` | |
| both | `2S_PROTECTED` | `F_MAIN.2`, `SW_ESTOP.1` | `SW_ESTOP.1` is `K_ESTOP` COM (DEV-3) |
| both | `2S_SERVO` | `SW_ESTOP.2`, `J_STS_BUS.VCC`, `U_ANT_BEC.VIN` | `SW_ESTOP.2` is `K_ESTOP` NO. `J_STS_BUS` is the hub (DEV-4). BEC goes through `F_ANT` (DEV-6) |
| both | `5V_ANTENNA_BEC` | `U_ANT_BEC.VOUT`, `J_ANT_L.VCC`, `J_ANT_R.VCC` | |
| both | `5V_SBC` | `U_SBC_BUCK.VOUT`, `J_SBC.5V`, `U_USBTTL.5V`, `U_PICO2.VSYS` | VSYS goes through `D_VSYS` (DEV-1). `U_USBTTL.5V` comes from Pi USB |
| both | `3V3_PICO` | `U_PICO2.3V3`, `U_BNO085.VCC`, `R1_SDA.1`, `R2_SCL.1`, `R3_FOOT_L.1`, `R4_FOOT_R.1`, `R5_ESTOP_PU.1` | Pico pin 36. `VCC` is the breakout's VIN |
| both | `GND` | `J_BATT.2`, `U_SBC_BUCK.GND`, `U_ANT_BEC.GND`, `J_STS_BUS.GND`, `J_ANT_L.GND`, `J_ANT_R.GND`, `J_SBC.GND`, `U_USBTTL.GND`, `U_PICO2.GND`, `U_BNO085.GND`, `J_FOOT_L.2`, `J_FOOT_R.2`, `SW_ESTOP_AUX.2`, `D_FAULT.K` | `D_FAULT` not fitted (DEV-2) |
| edge | `GND` | `C_HOLDUP_1.2`, `C_HOLDUP_2.2` | Adds to the row above |
| both | `STS_DATA` | `U_USBTTL.DATA`, `J_STS_BUS.DATA` | Never on the Pico 2 |
| both | `PICO_UART_TX` | `U_PICO2.GP0`, `J_SBC.UART_RX` | Pico pin 1 to Pi pin 10 |
| both | `PICO_UART_RX` | `U_PICO2.GP1`, `J_SBC.UART_TX` | Pico pin 2 to Pi pin 8 |
| both | `ANT_L_PWM` | `U_PICO2.GP2`, `J_ANT_L.PWM` | Pico pin 4 |
| both | `ANT_R_PWM` | `U_PICO2.GP3`, `J_ANT_R.PWM` | Pico pin 5 |
| both | `I2C_SDA` | `U_PICO2.GP4`, `U_BNO085.SDA`, `R1_SDA.2` | Pico pin 6 |
| both | `I2C_SCL` | `U_PICO2.GP5`, `U_BNO085.SCL`, `R2_SCL.2` | Pico pin 7 |
| both | `FOOT_SW_L` | `U_PICO2.GP6`, `J_FOOT_L.1`, `R3_FOOT_L.2` | Pico pin 9 |
| both | `FOOT_SW_R` | `U_PICO2.GP7`, `J_FOOT_R.1`, `R4_FOOT_R.2` | Pico pin 10 |
| both | `ESTOP_SENSE` | `U_PICO2.GP8`, `SW_ESTOP_AUX.1`, `R5_ESTOP_PU.2` | Pico pin 11 |
| both | `FAULT_LED` | `U_PICO2.GP25`, `R6_LED.1` | **Not wireable.** GP25 is the on-board LED only (DEV-2) |
| both | `FAULT_LED_A` | `R6_LED.2`, `D_FAULT.A` | Not fitted (DEV-2) |
| edge | `2S_SBC_FUSED` | `F_SBC.2`, `D_SBC_OR.A` | |
| edge | `2S_SBC_HOLDUP` | `D_SBC_OR.K`, `C_HOLDUP_1.1`, `C_HOLDUP_2.1`, `U_SBC_BUCK.VIN` | |

These parts and nets are added beyond `spec.py`:

| Added | Connects | Why |
|---|---|---|
| `ESTOP_COIL` | `SW_ESTOP` NC to `K_ESTOP` coil (+) and `D_K.K`; `D_K.A` and coil (-) to GND | DEV-3 |
| `D_VSYS` | `5V_SBC` (A) to `U_PICO2.VSYS` (K) | DEV-1 |
| `F_SBC` on Base | `2S_BATT` to `U_SBC_BUCK.VIN` | DEV-5 |
| `F_ANT` | `2S_SERVO` to `U_ANT_BEC.VIN` | DEV-6 |
| `J_STS_L`, `J_STS_R`, `J_STS_H` | Three hub outputs (V, G, D) replacing `J_STS_BUS` | DEV-4 |

## 5. Pin maps

### 5.1 Raspberry Pi 40-pin header (Base and Edge are the same)

| Pin | Function | Net | To |
|---|---|---|---|
| 2, 4 | 5 V | `5V_SBC` | Buck VOUT (use both pins) |
| 6 (+14 on Edge) | GND | `GND` | Buck GND |
| 8 | GPIO14 TXD | `PICO_UART_RX` | Pico pin 2 (GP1) |
| 9 | GND | `GND` | Pico pin 3 |
| 10 | GPIO15 RXD | `PICO_UART_TX` | Pico pin 1 (GP0) |

GPIO pins are 3.3 V only. On Edge, the 5 V pair carries up to 4.5 A (`est.`), so use crimp contacts rated 3 A or more and split the current across both pins.

### 5.2 Connectors

| Connector | Pinout |
|---|---|
| STS3215 / adapter socket (5264-type, 3-pin, 2.5 mm) | The adapter silkscreen reads `D V G`. Lead colours vary by vendor, so buzz a lead against the silkscreen before cutting it. |
| MG90S (JR/Futaba, 2.54 mm) | Brown = GND, red = +5 V, orange = PWM |
| BNO085, Adafruit 4754 | VIN <- `3V3_PICO`, GND, SCL, SDA. Leave INT, RST, P0, P1, DI, CS and BT open: P0/P1 default to I2C, and DI low gives 0x4A |
| `J_FOOT_L`, `J_FOOT_R` (JST-XH 2P) | 1 = signal (GP6 / GP7), 2 = GND. Microswitch COM + NO |
| `J_ESTOP` tether (JST-XH 4P on the carrier) | 1 = `5V_SBC` -> NC-a, 2 = `ESTOP_COIL` <- NC-b, 3 = `ESTOP_SENSE` -> NO-a, 4 = `GND` -> NO-b. 4x 26 AWG up to 2 m long drops about 0.1 V at 180 mA, well above the 3.75 V coil pick-up |
| `J_COIL` (JST-XH 2P) | 1 = `ESTOP_COIL`, 2 = GND, to the relay coil. On a module, 1 goes to DC+ and 2 to DC-. Tie IN to DC+ with the trigger jumper on H; on a low-level-only module, tie IN to DC- instead. Either way the module is powered only through the E-stop NC, so it still fails safe |

## 6. Harness, wire by wire

Gauges and lengths match `RAILS`, so the drops validated by `make electronics` still apply. Use red for positive and black for GND, and tag every 2S wire "2S". Each converter gets its own return wire to the battery or hub; never let a return share the Pi, USB or UART grounds.

| # | From | To | Net | AWG | Max length | Note |
|---|---|---|---|---|---|---|
| W1 | `J_BATT.1` | `F_MAIN.1` | `2S_BATT` | 16 Base, 14 Edge | 0.25 m | Fuse within 5 cm of the XT60 |
| W2 | `J_BATT.2` | Hub G | `GND` | 16 Base, 14 Edge | 0.25 m | Main servo return |
| W3 | `F_MAIN.2` | `K_ESTOP` COM | `2S_PROTECTED` | 16 Base, 14 Edge | 0.25 m | |
| W4 | `K_ESTOP` NO | Hub V | `2S_SERVO` | 16 | 0.30 m | Silicone wire rated 25 A or more (Edge `F_MAIN` is 25 A) |
| W5 | Hub V/G/D | First servo of each chain | `2S_SERVO`, `GND`, `STS_DATA` | Stock 5264 lead | 0.30 m | One lead per chain. Leave slack at every joint |
| W6 | `J_BATT.1` | `F_SBC.1` | `2S_BATT` | 22 Base, 18 Edge | 0.25 m Base, 0.20 m Edge | Joined at the XT60 solder cup |
| W7 | `F_SBC.2` | `U_SBC_BUCK.VIN` (Base), `D_SBC_OR.A` (Edge) | `2S_BATT` / `2S_SBC_FUSED` | 22 Base, 18 Edge | as W6 | |
| W8 | `D_SBC_OR.K` | `C_HOLDUP_1.1`, `C_HOLDUP_2.1`, `U_SBC_BUCK.VIN` | `2S_SBC_HOLDUP` | 18 | 0.05 m | Edge only. Mount the caps at the buck pins, or the holdup doesn't help |
| W9 | `U_SBC_BUCK.GND` (Edge: + `C_HOLDUP_1.2`, `C_HOLDUP_2.2`) | `J_BATT.2` | `GND` | 22 Base, 18 Edge | 0.25 m Base, 0.20 m Edge | Buck input return, straight to the battery |
| W10 | `U_SBC_BUCK.VOUT`, `U_SBC_BUCK.GND` | Pi pins 2+4 / 6 (+14) | `5V_SBC` | 22 Base, 18 Edge | 0.25 m Base, 0.20 m Edge | |
| W11 | `U_SBC_BUCK.VOUT`, `U_SBC_BUCK.GND` (second pads) | Carrier `J_5V` | `5V_SBC` | as W10 | 0.10 m | Feeds the Pico and the relay coil |
| W12 | Hub V | `F_ANT`, then `U_ANT_BEC.VIN` | `2S_SERVO` | 20 | 0.20 m | |
| W13 | `U_ANT_BEC.GND` | Hub G | `GND` | 20 | 0.20 m | BEC input return |
| W14 | `U_ANT_BEC.VOUT`, `U_ANT_BEC.GND` | Carrier `J_BEC` | `5V_ANTENNA_BEC` | 20 | 0.20 m | MG90S leads (or JR extensions) run on up the neck |
| W15 | Carrier `J_UART` | Pi pins 8, 9, 10 | UART + GND | 26 | 0.20 m | |
| W16 | Carrier `J_IMU` | BNO085 | `3V3_PICO`, `GND`, `I2C_*` | 22 | 0.08 m | `3V3_PICO` rail: 22 AWG, 8 cm |
| W17 | Carrier `J_FOOT_L`, `J_FOOT_R` | Microswitches | `FOOT_SW_*`, `GND` | 26 | 0.5 m `est.` | Run down each leg with joint slack |
| W18 | Carrier `J_ESTOP` | E-stop box | see §5.2 | 26 | 2 m | Handheld tether. Only coil and sense current flow in it |
| W19 | Carrier `J_COIL` | `K_ESTOP` coil | `ESTOP_COIL`, `GND` | 26 | 0.15 m | |
| W20 | Adapter servo socket | Hub D, G | `STS_DATA`, `GND` | 5264 lead | 0.30 m | **V conductor cut** at both ends |
| W21 | Adapter USB-C | Pi USB | - | USB cable | 0.15 m | |

The adapter's G must join hub G, because the data needs that return path. Keep W2 thick and short: that way the servo return current doesn't come home through the USB cable.

## 7. Carrier board

### 7.1 Rev 0: perfboard (build it today)

The board carries logic only. All 2S wiring and its returns (W1-W9, W12, W13) stay off the perfboard.

```
70 x 50 mm double-sided perfboard, top view
+--------------------------------------------------------------------------------+
| J_5V[+ -]  J_BEC[+ -]   J_ANT_L[G V S]  J_ANT_R[G V S]    J_IMU[3V3 G SCL SDA] |
|  D_VSYS (band -> pin 39)                                    R1  R2             |
|  +---------------------------------------------------+                         |
|  | USB   U_PICO2 on 2x 1x20 female headers  pin1 ... |      R3  R4  R5         |
|  +---------------------------------------------------+                         |
| J_UART[G TX RX]  J_FOOT_L[S G]  J_FOOT_R[S G]  J_ESTOP[1 2 3 4]  J_COIL[1 2]   |
+--------------------------------------------------------------------------------+
```

- **Screw terminals.** `J_5V` and `J_BEC` are 2-pin 5.08 mm screw terminals, which take 18-20 AWG.
- **Bus wiring.** Run 22 AWG solid tinned bus wire for `5V_SBC`, `5V_ANTENNA_BEC`, `3V3_PICO` (from pin 36) and GND. Tie GND to Pico pins 3, 8, 13 and 38. Use 26-30 AWG for signals.
- **Resistors.** Fit R1-R5 beside their Pico pins, with their top ends on the 3V3 bus.
- **`J_UART` pinout.** G = GND, TX = GP0, RX = GP1. Wire TX to Pi pin 10 and RX to Pi pin 8.

### 7.2 Rev A: 2-layer PCB (future fab)

First put DEV-1 to DEV-6 into `electronics/spec.py` and `kicad_gen.py`, so `make electronics` keeps authority over ERC and the power budget. That is a separate code slice, not part of this file. Then lay the board out as follows.

| Item | Rule |
|---|---|
| Stackup | 2-layer FR-4, 1.6 mm, **2 oz** outer copper, HASL or ENIG |
| Zones | Power on the left: XT60, fuse holders, `K_ESTOP` + `D_K`, Edge `D_SBC_OR` + `C_HOLDUP`, Pololu modules on 0.1" headers, hub outputs `J_STS_L/R/H`. Logic on the right: everything from 7.1 |
| GND | Solid bottom pour. Keep the servo return path (`J_STS_*` G to `J_BATT.2`) inside the power zone on top and bottom pours, with 10 or more stitching vias (0.6 mm). Don't let it pass under the Pico, I2C or UART |
| Power pads | Solid zone connections (no thermal relief) on XT60, fuses, relay contacts and `J_STS_*` |
| Clearance | 0.25 mm general. 0.5 mm between 2S nets and logic |
| Silkscreen | Net name at every connector pin. Polarity on `C_HOLDUP`, `D_*` and XT60. Mark "2S 8.4 V MAX" |

Net-class widths follow IPC-2221 for external 2 oz copper.

| Class | Nets | Design current | Computed width | Use |
|---|---|---|---|---|
| 2S_MAIN | `2S_BATT`, `2S_PROTECTED`, `2S_SERVO`, power GND | 25 A Edge, 20 A Base (fuse) | 8.4 mm / 6.1 mm at dT 20 C | Pour of 9 mm or more, or top + bottom pours of 4.5 mm stitched |
| 2S_BRANCH | `J_STS_*` V/G, `2S_SBC_FUSED`, `2S_SBC_HOLDUP` | 8 A per chain (`est.`) | 1.7 mm at dT 20 C | 2.0 mm |
| 5V_SBC | `5V_SBC` | 5.5 A Edge (buck max) | 1.6 mm at dT 10 C | 2.0 mm |
| 5V_ANT | `5V_ANTENNA_BEC` | 3.2 A (BEC max) | 0.7 mm at dT 10 C | 1.0 mm |
| SIGNAL | GPIO, I2C, UART, `3V3_PICO`, `ESTOP_COIL` | 0.3 A or less | under 0.1 mm | 0.3 mm |

## 8. Bring-up and tests

Run the steps in order. Each step has to pass before the next one. The Pi-side commands run from a clone of this repo on the Pi.

**T0: unpowered continuity.** Check each row of §4 with a meter.
- From GND, the resistance to `2S_PROTECTED`, `2S_SERVO`, `5V_SBC`, `5V_ANTENNA_BEC` and `3V3_PICO` must not be under 100 ohm. On Edge it ramps up while the caps charge.
- The `K_ESTOP` COM-NO contact is open.
- The E-stop NC contact is closed when released and open when pressed. The NO contact is the reverse.
- Hub V, G and D are not shorted to each other.
- Each converter's return wire, checked before the carrier, Pi or USB adapter is connected (they join the grounds and would hide a missing wire): `U_SBC_BUCK` GND to `J_BATT.2` (W9; on Edge also both `C_HOLDUP` (-) leads) and `U_ANT_BEC` GND to hub G (W13) each read under 1 ohm.

**T1: bench supply, 7.4 V, 0.5 A limit.** Connect the carrier with the Pico out of its socket. Leave the Pi, servos and MG90S unplugged. Pass:
- `5V_SBC` and `5V_ANTENNA_BEC` read 4.80-5.20 V. Record both; GAP-2 explains why.
- The relay clicks, and `2S_SERVO` equals the supply.
- Press the E-stop: `2S_SERVO` and `5V_ANTENNA_BEC` drop to 0 V and `5V_SBC` doesn't change.
- Total current is about 0.2 A (`est.`, mostly the coil).

**T2: Pico 2 alone, over USB from your computer.** Leave the harness unpowered (DEV-1 makes this safe).
1. Flash MicroPython for `RPI_PICO2`: hold BOOTSEL, plug in, copy the UF2 across.
2. Copy the libraries and check the inputs and the IMU address. If `mpremote` isn't installed, prefix each command with `uvx`.

```sh
cd firmware/pico2 && mpremote cp controller.py protocol.py bno085.py pins.py :
mpremote exec "from machine import Pin; print([Pin(n, Pin.IN, None).value() for n in (6, 7, 8)])"
mpremote exec "from machine import I2C, Pin; print([hex(a) for a in I2C(0, scl=Pin(5), sda=Pin(4)).scan()])"
mpremote run main.py
```

Pass:
- The inputs print `[1, 1, 1]`. Holding a foot switch or the E-stop turns its entry to `0`.
- The I2C scan prints `['0x4a']`.
- Under `run`, the on-board LED lights about 0.2 s after start. That is the heartbeat-timeout fault, which is expected because there is no host yet.
- Ctrl-C ends the run, and the watchdog resets the board within 1 s.
- Copy `main.py` across last, once T3 passes: `mpremote cp main.py :`. Once it auto-starts, its watchdog resets the board 1 s after any Ctrl-C. To remove it, run `mpremote rm :main.py`, which usually finishes inside that window. If it doesn't, hold BOOTSEL, flash the universal `flash_nuke` UF2 (it covers RP2040 and RP2350), then flash MicroPython again.

**T3: Pi to Pico UART.** Use a bench supply at 7.4 V, with a 1 A limit on Base and 3 A on Edge. Put the Pico in its socket.
1. Set up the Pi's UART and install pyserial:
   - Base: `sudo raspi-config` > Interface Options > Serial Port. Login shell **No**, hardware **Yes**, then reboot. The port is `/dev/serial0`.
   - Edge: add `dtparam=uart0=on` to `/boot/firmware/config.txt` and reboot. The port is `/dev/ttyAMA0`; `serial0` points at the debug connector.
   - Optional on Edge, with the 5.5 A buck: `sudo rpi-eeprom-config --edit` and add `PSU_MAX_CURRENT=5000`.
   - Then `sudo apt install python3-serial`.
2. Run this, passing the port as the argument:

```sh
python3 - /dev/serial0 <<'EOF'
import sys
import time

import serial

from firmware.pico2.host_bridge import PicoHostBridge


class Lines:  # non-blocking reader: poll() must never stall the 50 ms heartbeat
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


bridge = PicoHostBridge(Lines(serial.Serial(sys.argv[1], 115200, timeout=0)))


def run(seconds, beat=True, ant=None, live=False):
    end, last = time.monotonic() + seconds, None
    while time.monotonic() < end:
        if beat:
            bridge.send_heartbeat()
        if ant:
            bridge.send_antennas(*ant)
        bridge.poll()
        if live and bridge.foot != last:
            last = bridge.foot
            print("  foot(L, R, estop) =", last)
        time.sleep(0.05)
    print(f"{seconds}s beat={beat} ant={ant}: fault={bridge.fault} bad={bridge.bad_frames}")


run(2)  # expect fault=(False, 'ok'): LED off
run(0.5, beat=False)  # expect fault=(True, 'hb_timeout'): LED on
run(2)  # 3 beats re-arm: fault=(False, 'ok')
for us in (1000, 2000, 1500):
    run(1, ant=(us, us))  # T5: antennas sweep (E-stop released)
run(20, live=True)  # T4: press each foot switch, then the E-stop
EOF
```

Pass:
- The three fault lines read `(False, 'ok')`, then `(True, 'hb_timeout')`, then `(False, 'ok')`.
- `bad` is at most 1. The first frame read can be a partial one.

**T4: E-stop with the Pi up.** During the final `run(20)` of T3:
- Each foot switch shows up in `foot`.
- Pressing the E-stop shows `estop=True` and drops `2S_SERVO` to 0 V, while the Pi and Pico stay up.
- Releasing it brings the relay back in.

**T5: antennas.** The T3 sweep moves both MG90S from end to end and back to the middle. With the E-stop pressed they go limp.

**T6: one servo at a time.** Plug in a single new servo; it is at ID 1. This script sets it to `NEW`:

```sh
python3 -m venv --system-site-packages ~/duckenv && ~/duckenv/bin/pip install feetech-servo-sdk
~/duckenv/bin/python - /dev/ttyACM0 1 20 <<'EOF'  # port, OLD id, NEW id (left_hip_yaw = 20)
import sys

from scservo_sdk import COMM_SUCCESS, PacketHandler, PortHandler

ADDR_ID, ADDR_LOCK, ADDR_POS, ADDR_VOLT, ADDR_TEMP = 5, 55, 56, 62, 63  # STS3215 control table
port, pk = PortHandler(sys.argv[1]), PacketHandler(0)  # 0 = STS byte order
old, new = int(sys.argv[2]), int(sys.argv[3])
assert port.openPort(), f"cannot open {sys.argv[1]}"  # SDK default 1 Mbps = factory default
model, comm, err = pk.ping(port, old)
assert comm == COMM_SUCCESS, f"no servo at id {old}: {pk.getTxRxResult(comm)}"
if new != old:
    pk.write1ByteTxRx(port, old, ADDR_LOCK, 0)  # unlock EEPROM
    pk.write1ByteTxRx(port, old, ADDR_ID, new)
    pk.write1ByteTxRx(port, new, ADDR_LOCK, 1)  # lock EEPROM
volt, comm, err = pk.read1ByteTxRx(port, new, ADDR_VOLT)
assert comm == COMM_SUCCESS, f"no reply at id {new}"
temp, _, _ = pk.read1ByteTxRx(port, new, ADDR_TEMP)
pos, _, _ = pk.read2ByteTxRx(port, new, ADDR_POS)
print(f"id={new} model={model} bus={volt / 10:.1f} V temp={temp} C pos={pos}/4095 err={err}")
EOF
```

Pass:
- The script prints `err=0`. Error bit 0 means input voltage and bit 2 means overheat.
- `bus` is within 0.2 V of the pack (`est.`).

Label each servo with its ID before plugging in the next one.

**T7: the whole bus.** Plug in all three chains and scan every ID:

```sh
~/duckenv/bin/python - /dev/ttyACM0 <<'EOF'
import sys

from scservo_sdk import COMM_SUCCESS, PacketHandler, PortHandler

LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
HEAD = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
IDS = {f"right_{j}": 10 + i for i, j in enumerate(LEG)}
IDS |= {f"left_{j}": 20 + i for i, j in enumerate(LEG)}
IDS |= {j: 30 + i for i, j in enumerate(HEAD)}
port, pk = PortHandler(sys.argv[1]), PacketHandler(0)
assert port.openPort(), f"cannot open {sys.argv[1]}"
missing = []
for name, sid in IDS.items():
    volt, comm, err = pk.read1ByteTxRx(port, sid, 62)
    ok = comm == COMM_SUCCESS
    if not ok:
        missing.append(name)
    print(f"{sid:2} {name:16} " + (f"{volt / 10:.1f} V err={err}" if ok else "NO REPLY"))
print("missing:", missing or "none")
EOF
```

Pass: `missing: none`, and every voltage is within 0.2 V of the others (`est.`).

**T8: power under load, on the LiPo.**
1. Support the robot. Enable torque at each servo's present position: read register 56, write it to 42, then write 1 to 40.
2. Push on the joints while measuring `2S_SERVO` at the far ankle and `5V_SBC` at the Pi header. Pass: `2S_SERVO` stays at 6.4 V or more (`2S_SERVO` `min_v`), and `vcgencmd get_throttled` returns `0x0`.
3. Press the E-stop under load. Pass: all 14 servos go limp and the Pi stays up.
4. Before releasing the E-stop, stop any controller: a controller that keeps sending goals snaps the servos to them the moment power returns.
5. Repeat at the 6.6 V cutoff and record `5V_SBC` (GAP-2, GAP-3).

**The IMU** passes at the wiring level with the T2 scan. Its SH-2 runtime is bench-gated (ADR Slice 4, item 4), so `IMU` frames may not appear in T3 until that init is validated.

## 9. Deviations and open gaps

| Tag | What | Why | Move into the spec |
|---|---|---|---|
| DEV-1 | Schottky `D_VSYS` from `5V_SBC` to VSYS | The Pico 2 datasheet (§5.5) feeds a second supply into VSYS through a Schottky. Without it, a USB cable to the Pico back-powers `5V_SBC`, and with it the Pi and the buck output | Add to `NETS` |
| DEV-2 | `R6_LED`/`D_FAULT` not fitted; the on-board LED is the fault LED | GP25 is not on the Pico 2 header (datasheet Fig. 2) | Drop them, or move `fault_led` to a header GPIO such as GP9 (needs a firmware change) |
| DEV-3 | `SW_ESTOP` becomes an E-stop NC contact driving the `K_ESTOP` 5 V coil, with the relay NO contact in the 2S path | Mushroom E-stop contacts are rated about 10 A and are not DC-rated for a 15-20 A rail. Still hardware only, and fail-safe: a dead coil or a cut tether means a dead rail | Add `K_ESTOP`, `D_K` and `ESTOP_COIL`. This also adds 180 mA to the `5V_SBC` budget |
| DEV-4 | `J_STS_BUS` becomes a 3-chain hub; the adapter carries D+G only | Adapter rated 5 A, pins about 3 A (`est.`) | Split into `J_STS_L/R/H` |
| DEV-5 | `F_SBC` 3 A on Base | In `base.net`, `U_SBC_BUCK.VIN` sits on `2S_BATT` ahead of `F_MAIN`, so it is unfused | Mirror Edge's `F_SBC` |
| DEV-6 | `F_ANT` 3 A at the BEC tap | `RAILS["5V_ANTENNA_BEC"].fuse_a = 3.0` has no part behind it | Add the part |
| DEV-7 | `F_SBC` 7.5 A on Edge | `RAILS["5V_SBC"].fuse_a` is 6.0, but mini blade fuses come in 2, 3, 4, 5, 7.5, 10, 15, 20, 25 and 30 A. 7.5 A is the next size up, still under the 18 AWG W6/W7 wire and the 8 A SK84 | Set `fuse_a` to 7.5 |
| GAP-1 | Stall current | The spec's 15.4 A peak implies 2.2 A per servo. STS3215 7.4 V listings give 2.5 A (Waveshare ST3215 table), which puts 50 % peak at 17.5 A (`est.`) | Re-run the power budget after SysID |
| GAP-2 | 5 V accuracy | Pololu fixed 5 V is +/-4 %, so it can be as low as 4.80 V, below `5V_SBC` `min_v` (4.90 Base, 4.95 Edge) | If T1 reads low, use an adjustable buck set to 5.1 V |
| GAP-3 | Regulator dropout and `D_SBC_OR` VF | `power_tree` models wire drop only | Measure in T8 at 6.6 V |
| GAP-4 | Mass | The carrier, relay (25 g), E-stop box, Pico and wiring are not in `cad/params.py` or the sim payload | Weigh them, then re-run `make sweep` before testing on the robot |
| GAP-5 | Servo voltage | Many STS3215 7.4 V listings say 6-7.4 V, while a full 2S pack is 8.4 V | Check the T6 error bit 0 on a fresh pack |
| GAP-6 | Chain lead current | The first lead of a 5-servo leg chain carries 3.3 A at the spec's walking current (0.66 A per servo) and 5.5 A at its peak, against about 3 A for a 5264-type pin (`est.`). `F_MAIN` protects the 16 AWG wiring, not these leads | In T8, feel each leg's first lead and connector after 5 minutes of walking. If either is warm, split each leg into two chains at the hub: hips (3) and knee + ankle (2) |

## 10. Sources

- Raspberry Pi Pico 2 datasheet, RP-008299-DS: Fig. 2 pinout (GP25 = LED), §5.5 Powering Pico 2 (Schottky into VSYS, 3V3 under 300 mA, VSYS 1.8-5.5 V). <https://datasheets.raspberrypi.com/pico/pico-2-datasheet.pdf>
- RP2350-E9 pull-down erratum: <https://github.com/raspberrypi/pico-feedback/issues/401>
- Universal `flash_nuke` UF2 (RP2040 and RP2350) for recovering a Pico 2: <https://www.cnx-software.com/2024/09/03/how-to-recover-a-bricked-raspberry-pi-pico-2-or-other-rp2350-board/>
- Pi 5 UART0 on GPIO14/15 (`dtparam=uart0=on`, `ttyAMA0`): <https://github.com/raspberrypi/documentation/pull/3294>
- Pi 5 power and `PSU_MAX_CURRENT`: <https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-009856-WP-1-USB%20Power%20delivery%20on%20Raspberry%20Pi%205.pdf>
- Waveshare Bus Servo Adapter (A), covering the jumper on B, CH343, the 5 A limit and the 1 Mbps default: <https://www.waveshare.com/wiki/Bus_Servo_Adapter_(A)>
- Feetech STS control table, from `sms_sts.py` in the official Feetech SDK (MIT): <https://github.com/ftservo/FTServo_Python>. The scripts above use the PyPI `feetech-servo-sdk` 1.0.0 API.
- STS3215 stall current: <https://docs.waveshare.com/ST3215_Servo>
- Mini blade fuse sizes and colours (Littelfuse MINI 297 series): <https://www.littelfuse.com/products/fuses/automotive-aftermarket-products/blade-fuses/mini.aspx>
- Pololu D36V28F5: <https://www.pololu.com/product/3782>. D36V50F5: <https://www.pololu.com/product/4091>
- Adafruit BNO085 pinouts: <https://learn.adafruit.com/adafruit-9-dof-orientation-imu-fusion-breakout-bno085/pinouts>
- Songle SLA (T90) relay datasheet: <https://www.songlerelay.com/sla-t90-relay.html>
- Tower Pro MG90S: <https://towerpro.com.tw/product/mg90s-3/>
- Servo ID convention (10-14 right leg, 20-24 left leg, 30-33 neck and head), from `rustypot_position_hwi.py`: <https://github.com/apirrone/Open_Duck_Mini_Runtime>
- Lessons from `meetsitaram/duck-droids` (Apache-2.0), `docs/feetech/WIRING.md` and `docs/dynamixel/TROUBLESHOOTING.md`: feed the legs from the battery rather than through the bus board; give the Pi its own supply, fed from the battery side; a buck rated for 9-36 V in can't regulate from 2S. <https://github.com/meetsitaram/duck-droids>
