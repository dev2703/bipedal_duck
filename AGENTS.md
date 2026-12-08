# Bipedal Duck Engineering Rules (`AGENTS.md`)

`docs/ADR-0001.md` is the architecture source of truth. Build one smallest verifiable increment at a time and stop cleanly only where physical fabrication or bench hardware measurements are required.

## 1. Model Tiering & Parallel Delegation
- Use T3 `delegate_task` for all subagent work (never Antigravity `invoke_subagent` or `/teamwork`, and never poll `task_status` or `sleep` — follow `next`).
- **Co-plan every slice:** Neon (Orchestrator) + **Opus 5.5 high** (`claudeAgent` / `claude-opus-5-5`, `effort: high`).
- **Build features in parallel:** **Hydrogen** (`antigravity` / `gemini-4-hydrogen`, `thought_level: high`) + **Sonnet** (`claudeAgent` / `claude-sonnet-5-5`, `effort: high`) on strictly disjoint files/directories; coordinator integrates shared top-level files (`Makefile`, `pyproject.toml`, `README.md`, `docs/ADR-0001.md`).
- **Unit & integration tests:** **Opus 5.5 high** writes tests for every slice.
- **Menial recon, grep, & Standards reviews:** **Haiku** (`claudeAgent` / `claude-haiku-5-5`).

## 2. Software Engineering Discipline
- **Minimal lines:** every line must earn its keep. Zero speculative abstractions, zero overengineering, zero scope creep.
- **Deep modules:** put substantial capability behind small interfaces at clean seams (`codebase-design` vocabulary: `module`, `interface`, `depth`, `seam`, `adapter`, `leverage`, `locality`; pass the deletion test).
- **Honesty & clarity:** think before coding, fail loudly on invalid inputs/modes, surface tradeoffs up front, never tune gains to mask physics/hardware failures, never overwrite existing code in ways a maintainer cannot understand.
- **Tooling & style:** Ruff (`line-length = 100`, Python `>=3.11`, rules `E, F, I, UP, B`), `uv run --locked`, `python -m scripts.<name>` (zero manual `PYTHONPATH`). Preserve comments/docstrings unrelated to your diff; clean up only your own mess.

## 3. Post-Slice Review Ritual (Mandatory)
After every feature slice (and before pushing), run fresh-context parallel reviews against the pre-slice commit:
1. **Standards review** (Haiku): `pyproject.toml`, ADR rules, and full Fowler smell baseline.
2. **Spec review** (Sonnet): `docs/ADR-0001.md` fidelity, math correctness, and scope creep.
3. **Architecture audit** (Sonnet): `codebase-design` / `improve-codebase-architecture` deepening check.
Apply surgical fixes for any real bugs, violations, or `Strong` deepening findings before final verification.

## 4. Quantitative ADR-0001 Gates & Hardware Invariants
- **Actuators & control:** STS3215 (`1.86 N·m` stall, `~5.2 rad/s` no-load `est.`), MG90S antennas (`0.20 N·m`). Mode A/B rollouts must keep `<50%` stall peak, `<30%` stall RMS, zero falls, zero self-collisions, and zero MuJoCo warnings.
- **Mass & CAD:** Head assembly target `<= 80 g` under the `+100 g` standing ceiling; Edge SKU (Pi 5 + cooler + buck + holdup caps) trunk CoM `x <= 0.0`; Blender shells are visual-only (`contype=0 conaffinity=0`) with CAD mass/inertia fed back into `sim/duck.py`.
- **Electrical & Pico 2 safety:** Latching hardware E-stop cuts the 2S servo rail directly (never firmware-only); STS3215 bus terminates on the SBC USB-TTL adapter (never Pico 2); RP2350 erratum E9 requires external pull-ups (or pull-downs `<= 8.2 kΩ` incl. Thevenin resistance) and MicroPython `Pin(n, Pin.IN, None)` (never `Pin.PULL_NONE`).
- **Cloud GPU budget:** Strict `$100` Modal credit cap (`< $5`/run target; enforce hard container timeouts and CPU-only when MuJoCo mesh contacts bind).
- **Unknowns:** Mark unmeasured datasheet/bench quantities `est.` and document hardware handoff boundaries explicitly.

## 5. Clean-Room Licensing
- Code & MJCF: **Apache-2.0**. CAD & KiCad outputs: **CERN-OHL-P-2.0**. Docs & Blender assets: **CC BY 4.0 / CC0**.
- Zero `CC BY-NC-SA` meshes or PCBs; never import/copy unlicensed repos or `.pkl` binaries (`apirrone/Open_Duck_Playground` has no `LICENSE` file).

## 6. Verification, Commits & Frequent Direct Pushes
- Define concrete success criteria for every slice and loop until real shell runs of `make lint`, `make doctor`, `make test`, and the slice's live CLI (`make sweep`, `make pid`, `make lqr`, `make compliance`, `make gait`, `make cad`, `make electronics`, etc.) all exit `0` with verified metrics.
- **Push frequently:** commit and push directly to `origin main` after every verified slice (when parallel slices are running in the working tree, `git add` only that slice's files).
- **Commit messages:** **2–4 words max** (e.g., `Add AGENTS.md`, `Impedance added`, `Gait lab added`, `Electronics added`, `CAD head added`, `refactor`, `cleanup`).
