# Bipedal Duck

An open-source bipedal humanoid education stack targeting an under-$400 Base BOM, built on 14-DOF Open Duck Mini v2 legs/neck plus a clean-room sensory head to teach the control ladder (PID, LQR, impedance/admittance, PPO RL, imitation) across simulation and hardware.

V1 focuses on bipedal standing, balance recovery, and locomotion; later slices add CAD (`build123d`), Blender visual shells, KiCad schematics, and dexterous/whole-body control.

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
make cad         # export clean-room CAD, run 20-gate fit/wall checks, & render hero
make electronics # run Slice 4 power budget, KiCad ERC, and Pico 2 firmware checks
make head-act    # run Slice 6 head expression stall gates + ACT gaze lab
make studio      # launch local stdlib web studio for head expressions/gaze
make stand       # launch live MuJoCo standing viewer (uses mjpython on macOS)
```

## Head Teleop Keys (`make stand`)

- `Up` / `Down`: `head_pitch`
- `Left` / `Right`: `head_yaw`
- `6` / `7`: `neck_pitch`
- `8` / `9`: `head_roll`
- `,`: center head
- `.`: toggle automatic / manual head control

## Licensing

Code and MuJoCo wrappers are licensed under Apache-2.0 ([LICENSE](LICENSE)). Clean-room KiCad schematics and netlists under `electronics/kicad/` are licensed under CERN-OHL-P-2.0 ([electronics/kicad/LICENSE](electronics/kicad/LICENSE)), parametric CAD outputs under `cad/out/` are licensed under CERN-OHL-P-2.0 ([cad/LICENSE](cad/LICENSE)) while `cad/*.py` is Apache-2.0, and Blender visual assets under `blender/out/` are licensed under CC-BY-4.0 ([blender/LICENSE](blender/LICENSE)) while `blender/shells.py` is Apache-2.0. Third-party asset provenance and Apache-2.0 notice live in [NOTICE](NOTICE). Zero CC BY-NC-SA meshes or PCBs are included.
