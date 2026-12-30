# Bipedal Duck

An open-source bipedal humanoid education stack targeting a ~$380–$415 `est.` Base BOM, built on 14-DOF Open Duck Mini v2 legs/neck plus a clean-room sensory head to teach the control ladder (PID, LQR, impedance/admittance, PPO RL, imitation) across simulation and hardware.

Includes MuJoCo Mode A/B simulation, PPO RL + ONNX runtime, parametric `build123d` CAD, Blender visual shells, deterministic KiCad 8 schematics, Pico 2 MicroPython firmware, and a MuJoCo-free hardware runtime. Verified in simulation and in-memory test doubles only; nothing has run on physical hardware yet.

## Quickstart

```bash
make sync        # install locked Python environment via uv
make assets      # sparse-fetch Apache-2.0 Open Duck Mini v2 XML/STL assets
make doctor      # verify toolchain & Mode A/B MuJoCo compilation
make test        # run pytest suite
make lint        # run ruff checks
make sweep       # run Base vs. Edge head-payload torque sweep
make pid         # run Mode A P/PD/PID torque standing lab
make lqr         # run Mode A PID vs. whole-body LQR standing lab
make compliance  # run Mode A impedance vs. Mode B admittance lab + honesty table
make gait        # run clean-room reference gait inspection + open-loop Mode B probe
make rl_train    # run CPU-only Modal PPO training & export ONNX/JSON artifacts
make rl_eval     # evaluate ONNX policy through SimHAL deployment-path gates
make rl_stress   # run report-only RL latency, obs-noise, CAD-head & push stress suite
make rl_publish  # verify parity/gates, stage allowlist (no ckpt.pt), & push to HF Hub
make cad         # export clean-room CAD, run 20-gate fit/wall checks, & render cad_hero
make render      # render 1280x720 PBR studio hero.png & walking showcase.mp4 (Filament/GL)
make electronics # run Slice 4/8 power budget, KiCad ERC/PCBA DRC, and Pico 2 checks
make pcba        # alias for make electronics (carrier PCB DRC, SVG, and IPC table)
make head-act    # run Slice 6 head expression stall gates + ACT gaze lab
make studio      # launch local stdlib web studio for head expressions/gaze
make stand       # launch live MuJoCo standing viewer (uses mjpython on macOS)
make run-sim     # run 50 Hz unified runtime loop in Mode B MuJoCo (HeadWave)
make commission  # show hardware commissioning CLI (zero / imu / wiggle / replay)
```

## Architecture & Docs

- [docs/ADR-0001.md](docs/ADR-0001.md): Architecture decisions, quantitative gates, and Slices 0–9c definitions of done (incl. Modal + W&B Pareto results & HF Hub publisher).
- [docs/PCBA.md](docs/PCBA.md): 4-layer carrier PCB stackup, IPC-2221 sizing, Slice 8a `NOT ORDERABLE` gate, D1–D5 roadmap, and first-article bench checklist.
- [docs/WIRING.md](docs/WIRING.md): Electrical harness, canonical STS3215 IDs (`10–14`, `20–24`, `30–33`), RP2350 E9 pull-ups, and bench safety tests.
- [docs/BRINGUP.md](docs/BRINGUP.md): Step-by-step mechanical, servo ID, commissioning (`zero`/`imu`/`wiggle`/`replay`), and stand-first bring-up runbook (verified in simulation and test doubles only; physical hardware unverified).
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md): Symptom-to-fix diagnostic log for sim, RL, firmware, and hardware bring-up.

**Modules:** `sim/` (MuJoCo Mode A/B HAL, PID/LQR/compliance/gait/head ACT), `rl/` (PPO env, Modal trainer, ONNX/JSON runtime + `GaitTable` manifest), `runtime/` (MuJoCo-free 50 Hz loop, `StsBus`/`StsRobot`, `TickLog`, commissioning CLI), `cad/` + `blender/` (parametric `build123d` torso bay/head + visual shells), `electronics/` + `firmware/pico2/` (power tree, KiCad 8 schematic/PCB generators, pure-Python DRC oracle, SysID fitter, MicroPython Pico 2 firmware), `studio/` (stdlib head web studio).

## Head Teleop Keys (`make stand`)

- `Up` / `Down`: `head_pitch`
- `Left` / `Right`: `head_yaw`
- `6` / `7`: `neck_pitch`
- `8` / `9`: `head_roll`
- `,`: center head
- `.`: toggle automatic / manual head control

## Licensing

Code and MuJoCo wrappers are licensed under Apache-2.0 ([LICENSE](LICENSE)). Clean-room KiCad schematics, PCBs, and netlists under `electronics/kicad/` are licensed under CERN-OHL-P-2.0 ([electronics/kicad/LICENSE](electronics/kicad/LICENSE)), parametric CAD outputs under `cad/out/` are licensed under CERN-OHL-P-2.0 ([cad/LICENSE](cad/LICENSE)) while `cad/*.py` is Apache-2.0, Blender visual assets under `blender/out/` are licensed under CC-BY-4.0 ([blender/LICENSE](blender/LICENSE)) while `blender/shells.py` is Apache-2.0, and documentation under `docs/` is licensed under CC-BY-4.0. Third-party asset provenance and Apache-2.0 notice live in [NOTICE](NOTICE). Zero CC BY-NC-SA meshes or PCBs are included.
