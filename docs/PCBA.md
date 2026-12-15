<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Carrier PCB assembly

> **NOT ORDERABLE YET (Slice 8a scaffold).** The generated board has **5 of 84 board parts placed (5/12 zoned)**, **79 unplaced**, **5 unrouted nets** (`2S_BATT`, `2S_FUSED`, `3V3_PICO`, `I2C_SCL`, `I2C_SDA`), and an **unfilled `In1.Cu` GND zone**. `kicad-cli` was not run locally. Fabrication requires Slice 8b/8c: placement and routing decisions D1–D5, KiCad 8 `In1.Cu` zone refill, native `kicad-cli pcb drc --severity-all`, Gerber/Excellon drill export, and JLCPCB 3D/CPL orientation inspection.

## Board and stackup

| Item | Specification |
|---|---|
| Outline | 60.0 × 88.0 × 1.600 mm; 2.0 mm corner radius |
| Mounting | 4 × M2.5; 2.7 mm NPTH; 6.8 mm standoff keep-out, matching `cad/params.py` (`CARRIER_PCB_HOLES_MM`, `M25_HOLE_DIA_MM`, `STANDOFF_OD_MM`) |
| Stackup target | 4-layer JLC04161H-7628, FR4, ENIG |
| Copper | F.Cu 2 oz / 0.070 mm; In1.Cu 0.5 oz / 0.0175 mm GND plane; In2.Cu 0.5 oz / 0.0175 mm; B.Cu 2 oz / 0.070 mm |

Both Base (Pi Zero 2W) and Edge (Pi 5) share the same carrier PCB and populate the `5V_SBC` power path (`U_OR` `LM74700QDBVRQ1`, `Q_OR` `AON6354`, `C_OR_VCAP` `100 nF`, `U_SBC_BUCK` `TPS54620RGYR`, `L_SBC` `3.3 uH`, `J_SBC_PWR`). SKU differences live in `spec.DNP` and fuse ratings: Base marks the seven holdup cans `C_HOLD_1..7` (`1000 uF` each) DNP (`0 uF` installed) with `F_MAIN = 20 A` and `F_SBC = 3 A`; Edge populates `C_HOLD_1..7` (`7000 uF` installed) with `F_MAIN = 25 A` and `F_SBC = 7 A`. Optional spare servo ports `J_STS_L2` and `J_STS_R2` are DNP on both SKUs. Confirm all SKU DNP values in the generated BOM before assembly.

## Assembly split

JLCPCB assembly is top-side SMT only, using `jlcpcb_bom_base.csv` / `jlcpcb_bom_edge.csv` and matching `jlcpcb_cpl_base.csv` / `jlcpcb_cpl_edge.csv`. The CPL files currently contain headers only: zero SMT parts are placed in Slice 8a.

Hand-solder or install as kit/harness parts: `J_BATT` XT60, `K_ESTOP` `HF161F/05-HT`, `F_MAIN` mini (ATM) blade fuse holder (`Fuseholder_Blade_Mini_Keystone_3568`), `U_PICO2` headers/module, `U_BNO085` header/module, `J_STS_*` JST-XH, keyed 4P `J_ESTOP`, Micro-Fit 4P `J_SBC_PWR`, `J_ANT_L`/`J_ANT_R` headers, and JST-PH `J_SBC_UART` and `J_FOOT_*`. Check `electronics/spec.py` `BOARD_PARTS` for the complete assembly class and refdes list.

## Generated outputs (`electronics/kicad/`)

| File | Purpose |
|---|---|
| `duck_carrier.kicad_sch` | Dual-SKU schematic |
| `duck_carrier.kicad_pcb` | Generated PCB scaffold |
| `duck_carrier.kicad_pro` | KiCad project and design rules |
| `duck_carrier.svg` | Generated top-view placement/zone view |
| `base.net`, `edge.net` | SKU netlists |
| `base_bom.csv`, `edge_bom.csv` | SKU BOMs |
| `jlcpcb_bom_base.csv`, `jlcpcb_bom_edge.csv` | JLCPCB assembly BOMs |
| `jlcpcb_cpl_base.csv`, `jlcpcb_cpl_edge.csv` | JLCPCB component placement lists |
| `LICENSE` | KiCad outputs: CERN-OHL-P-2.0 |

KiCad outputs are CERN-OHL-P-2.0; generators and checkers are Apache-2.0.

## IPC-2221 current and track sizing

At dT = 20 C, 2 oz outer copper, and 1.0 A/via est. (`electronics/pcb_check.py`):

| Net group / path | Current | 1x 2 oz | F+B ea | Vias |
|---|---:|---:|---:|---:|
| `2S_BATT/FUSED/PROTECTED` | 25.0 A | 8.36 mm | 3.21 mm | 25 |
| `GND` | 25.0 A | 8.36 mm | 3.21 mm | 25 (`In1.Cu` 0.5 oz plane max 18.87 A unbroken; NOT credited for 25 A return) |
| `2S_SERVO` | 20.0 A | 6.14 mm | 2.36 mm | 20 |
| `5V_SBC` path | 7.0 A | 1.44 mm | 0.56 mm | 7 |
| `5V_ANTENNA_BEC` path | 3.0 A | 0.45 mm | 0.17 mm | 3 |

The via count is current divided by `VIA_AMPS`; `2 oz` outer `F.Cu`/`B.Cu` copper carries the `25.0 A` GND trunk (do not rely on the `0.5 oz` `In1.Cu` inner plane alone).

## Slice 8b/8c placement and routing roadmap

1. **D1 — `holdup_caps_7x1000uF` zone.** Its 44 × 21 mm footprint zone cannot contain seven `CP_Elec_10x10.5` parts with 13.3 × 11.0 mm courtyards. One ODM-clean physical layout is a 5 + 2 arrangement: five at 90° in x=[2.5..57.5], y=[58.3..71.6], then two at 0°/180° in x=[20.0..46.8], y=[71.8..82.8] (clearing ODM meshes by +0.80 mm / +2.69 mm and M2.5 holes by 7.70 mm). However, its lower row (`y >= 71.8 mm`) overlaps the current `j_batt_xt60` and `f_main_clip` zones (`y >= 79.6 mm`), so adopting it in Slice 8b requires relocating `J_BATT`/`F_MAIN` and updating `CARRIER_ZONES` in `cad/params.py`.
2. **D2 — board area, Pico stand-off & zone overhang.** 72 non-zoned parts need `~1867 mm² est.` versus `~1746 mm² est.` free top-side area (decide bottom-side parts or bay growth), plus resolve `U_PICO2` stand-off height (`8.0 mm est.` headroom vs 0603 passives under the module) and courtyard overhang outside current CAD zones (`F_MAIN` `2.01 mm`, `U_PICO2` USB end `1.55 mm`, `K_ESTOP` `0.55 mm`).
3. **D3 — connector depth.** Resolve torso-wall clearances for `J_USB`, `J_STS_*`, and `J_SBC_PWR` against connector mating and cable envelopes.
4. **D4 — routing as data, zone refill & strict completeness.** Slice 8a always generates an unfilled scaffold (and `kicad-cli` would flag expected unplaced/unrouted items until Slice 8b completes), so `ORDER-CHECK READY` requires a KiCad-refilled routed board workflow in Slice 8b where `scripts/electronics_check.py` accepts routed/refilled tracks/zones and treats `unplaced`/`unrouted`/`unfilled` as hard failures.
5. **D5 — KiCad 8 fabrication handoff.** Refill `In1.Cu` GND and thermal reliefs (`min_thickness 0.2 mm`), run `kicad-cli pcb drc --severity-all`, add silkscreen polarity markings (diode cathode bars, capacitor `+`), export Gerber and Excellon drill files via `pcb_check.kicad_cli_gerbers`, and verify CPL auxiliary origin and orientation in JLCPCB preview.

## Pre-fabrication engineering verification gate

These `est.` items are unmeasured or provisional and must be checked against vendor datasheets before fabrication:

- `HF161F/05-HT` PCB drill and pad drawing.
- `J_BATT` (`AMASS_XT60-M`): `8.1 mm est.` body / `0.1 mm` courtyard margin at `y = 83.60 mm` and pad-1 positive orientation against the chamfered negative housing.
- `TPS54620RGYR`: `RGY0014B` pad and thermal-via pattern; TI WEBENCH stability; `L_SBC = 3.3 uH`; `R_SBC_EN` (10 kΩ) / `R_SBC_EN_B` (4.7 kΩ) divider keeps EN ≤ 2.69 V and below the 6 V absolute maximum.
- `SY8113BADC`: `R_ANT_EN` (10 kΩ) / `R_ANT_EN_B` (10 kΩ) divider keeps EN ≤ 4.20 V.
- `CH343P` exposed pad size: 1.60 mm.
- Provisional footprint heights (`est.`): `J_USB` 3.26 mm; `J_BATT` 16.5 mm; `F_MAIN` 13.9 mm; pin headers 8.5 mm; `J_SBC_PWR`, `J_STS_*`, `J_ESTOP` 7.0 mm; JST-PH 6.0 mm; `K_ESTOP` 23.3 mm; `U_PICO2` 8.0 mm zone headroom.
- JLCPCB capability for 0.20 mm trace/space on 2 oz outer copper.
- Verify the stated holdup assumptions from `electronics/power_tree.py`: 1.5 ms target, 6.6 V start, 5.5 V end, 0.02 V ideal-diode drop and 5.37 V buck dropout are estimates.

## First-article bench bring-up

1. With power disconnected, check bare-board continuity and shorts.
2. Verify `J_BATT` XT60 polarity before applying power.
3. Ramp a current-limited PSU and check inrush into the 7000 uF Edge holdup bank.
4. Test the latching hardware E-stop cuts the 2S servo rail. A single-channel relay tether limits the safety architecture; keep the robot tethered and supervised. Software faults never replace the hardware E-stop.
5. Verify `5V_SBC`, `5V_ANTENNA_BEC`, and `3V3_PICO` under dummy load.
6. Check Pi 5 USB-C host operation with `dtoverlay=dwc2,dr_mode=host`.
7. Run a 10-minute thermal soak at rated load.
8. Run the 14-servo ping sweep (`docs/WIRING.md` §8 T7) and verify `bad_packets == 0` (no new `bad_packets` per `docs/BRINGUP.md` §5.2).
