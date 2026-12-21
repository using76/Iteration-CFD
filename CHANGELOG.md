# Changelog

All notable changes to meteor-cfd (`ofgpu`). The project is source-available under the
Prosperity Public License 3.0.0; see `LICENSE` and `LICENSING.md`.

## 2.2.0 — 2026-12-21

Two merges on top of 2.1.0. PR #5 (c52b8cb) brings BAT-03: the course's 3-D thermal-runaway runs also run
on a CPU, so the whole course works on a PC without an NVIDIA GPU. PR #4 (3d32186) brings ten reviewed units
of Tranche 20 and the D17 clean-up, each of which makes a solver refuse by name a setting it used to drop, or
run wrongly, without a word - or honour one it ignored. The release commit changes only the version and this
file.

Measured on those commits' trees, one NVIDIA GeForce RTX 5070 Ti (sm_120, f64) and its 4-thread CPU, as the
BAT-03 commit message and `tools/battery/VALIDATION.md` ("CPU 3-D engine (BAT-03)") record. Each row is the
same case directory run with `--device gpu` and `--device cpu` (6 mm voxels, dt 0.5 s); the card was shared
with other jobs, so the walls are indicative:

| check | result, GPU against CPU |
|---|---|
| six-cell NMC stack at +25 °C (`check.py cpu3d`) | 200 °C crossings 0.5, 245, 448.5, 636, 805, 957 s on both; max \|ΔT_mean\| 0.007 K; 4.5 s / 1.7 s |
| `ilass_nmc`, −30 °C, G* 1 | propagated on both, crossings 0.5, 347, 672, 997, 1321.5, 1645 s equal, peaks within 0.0003 K; max \|ΔT_mean\| 0.638 K at one sample, the step cell 5 runs away (below); 33.3 s / 19.2 s |
| `ilass_nmc`, −30 °C, G* 0.35 | arrested on both; max \|ΔT\| 0.0004 K over 30,001 samples; 94.7 s / 144.2 s |
| `psep_I1`, −30 °C | propagated on both, crossings 0.5, 206, 392.5, 578 s equal; max \|ΔT\| 0.0008 K; 8.1 s / 5.1 s |
| `find_module_threshold`, 3-D, `ilass_nmc`, 3 cells, window 1,000 s | the same 10 runs and verdicts; T_cr −95.39 °C on both; 57.0 s / 26.6 s |
| 18650 pack, 2 × 10 aligned NMC at +20 °C, 54,400 cells | 20 of 20 on both, all 20 crossings equal (last 285.0 s); max \|ΔT_mean\| 0.016 K; 15.8 s / 31.7 s |
| full 3-D bisection, `ilass_nmc`, six cells, −120 / +20 °C, tol 0.5 K, 15,000 s window | the same 11 runs; T_cr −112.89 °C on both; 533 s / 624 s |
| a two-region 3 × 2 × 2 block case (cell kinetics with the gate and the limiter, contact resistance, fixedValue, fixedFluxTemperature and externalConvection faces) at numerics tolerance 1e-14 | `-csv`, history and every snapshot **byte-identical** to `ofgpu-cht`'s |
| a GPU user's runs (`auto` on the RTX 5070 Ti), BAT-03 against the tree before it | `diff -r` shows only the added `device` keys, wall-time fields and the new `3-D device:` stderr line |

The one 0.638 K sample was traced to the GPU's linear-solver tolerance, not the discretisation: the same case
directory run on the GPU at tolerance 1e-13 in place of the written 1e-9 gives a history equal to the CPU
engine's at every printed digit (2,801 time levels × 11 regions), and the GPU at 1e-9 against the GPU at
1e-13 shows the same 0.638 K.

### Added

**3-D thermal runaway on a CPU** (BAT-03). `tools/battery/cpu3d.py` solves the same discrete problem as
`ofgpu-cht` for the cases the course tools write - the same voxel mesh, face conductances (SPEC-LIT §46.4),
contact coupling (§47.4), boundary rows (§98.1), implicit-Euler step and §163's reaction split, transcribed
from `src/cht/reaction.rs` operation for operation - with one sparse LU factorisation per run (numpy and
scipy, f64; COLAMD ordering, 1.2 s on the 54,400-cell pack), takes the same command line and writes the same
history, snapshot and field files with the same names, columns and number formats, and refuses by name every
case item it does not solve ("GPU 의 ofgpu-cht 로 푸세요", exit 1). A `device` setting (`auto` by default,
`gpu`, `cpu`) picks the engine: `module.py --device`, `check.py solver --device`, and a `device` parameter on
the MCP tools `verify_solver`, `run_pack`, `run_module` and `find_module_threshold` (still nine tools).
`auto` takes the GPU when `ofgpu-cht` is found and `nvidia-smi` names an NVIDIA GPU, as before, and the CPU
otherwise; `gpu` without either is refused, naming why. Every 3-D run prints `3-D device: <label>` and
records `device` in its summary JSON. `check.py cpu3d` solves the six-cell stack on both and compares (the
CPU half alone when no GPU is found). scipy is imported only when the CPU engine runs; without it the tools
say `pip install scipy`.

### Changed: settings refused by name, or honoured

Every new refusal names the setting, the reason with its SPEC-LIT section and the alternative. Under
`-permissive` each keeps the run every earlier version made, with one warning - except the CUDA-graph
refusals (R-G1, R-S1, R-S2), hard errors, because those runs failed anyway. The numbers below are each unit's
own measurements, as its commit message records them.

- **ofgpu-plume honours `writePrecision`** on k, epsilon, T and nut (T20-PLM-02, d8ffbce). It wrote 6
  significant digits whatever `controlDict` said: at `writePrecision 17` it wrote 0.0143789 where the field
  held 0.014378895767619925. phi stays at 17 digits. `writeFormat binary` and a compressing `writeCompression`,
  which ran as ASCII and uncompressed without a word, are refused by name, as is an unreadable
  `writePrecision`.
- **Texts corrected** (D17-U13, f471771): the relaxation and two automesher refusals lose their stray space
  runs, ofgpu-plume's coefficient lines cite §40/§41 as ofgpu-k-epsilon's do and its `-graph` banners name the
  case's model, the chemistry refusals carry one SPEC-LIT tag, and the CAD writer's model refusal names the
  commit its registry quote is pinned to. No answer moves.
- **A pressure reference that would move a pinned pressure's level** (`pRefCell`, `pRefValue`, `pRefPoint`)
  is refused in ofgpu-buoyant, ofgpu-lowmach and ofgpu-vof (D17-U01a, 22bd03e). Each was dropped: with
  `pRefCell 3; pRefValue 1e5;` the three drivers wrote output byte-identical to the case without them. In
  ofgpu-vof every stated `pRefValue` is refused, 0 included, because p in the reference cell is rho g·x
  there (§20.5).
- **k, epsilon and omega wall functions named on nut** (`kqRWallFunction`, `epsilonWallFunction`,
  `omegaWallFunction`, `kLowReWallFunction`), and a k-based nut wall under an SA-background hybrid such as
  SpalartAllmarasDDES, are refused (D17-U01b, 5034f94). Each ran without a warning, and its k, epsilon and
  nut differed from the `nutkWallFunction` run's.
- **An empty patch on a direction more than one cell thick** is refused by every solver loader on the polyMesh
  routes (D17-U12, d196ed7): it contributes nothing to any surface integral, so the Gauss gradient of a uniform
  field was ±phi/dz in the first and last layers. ofgpu-compressible's JSONC route now honours
  `physics.fluid.Prt`, refuses a second Pr and a `PrtModel` it does not run, and prints that `nu` and `TRef`
  are unused.
- **ofgpu-lowmach** (D17-U03, 35cfa7b): a steadyState case run with `-endTime` runs one time scheme for every
  equation (the turbulence model was built on the case's steady scheme); an open transient run on a mesh with
  no pressure boundary is refused when something adds heat or mass - the heater, chemistry or dust here, and
  (T18-CHEM-02, 692da5b) a T boundary that exchanges heat, a radiation block, parcels, `species.sources` or a
  thermostat - because the open constraint discards the mean source every step (§25.2); run `-sealed` or give
  p a fixedValue patch. T18-CHEM-02 also refuses, in every mode, a pinned mesh whose velocity conditions
  prescribe a net boundary flux or leave a patch's flux open (R-O2), which `-sealed` cannot fix. The reacting
  route reserves the output names G, qr and phi as the mixture route does.
- **A thermostat in a species, chemistry or dust case** is refused (T20-THM-01, 4b5d6e8): its gain is one
  gas's rho(T_target) cp while those routes' energy equation carries another rho cp, so a stated 20 ms
  relaxed in 16.3 ms (30 % NH3), 21.8 ms (the same with `species.cp`), 21.2 ms (the reacting route) and
  30.0 ms (`dust.cp` 1500) against 19.9 ms for the gas alone. A rough nut name on a topology patch (empty,
  symmetry, cyclic, wedge, processor) no longer needs `Ks`.
- **ofgpu-buoyant `-graph`** with a captured solve on PCG, DIC or (on p) GAMG is refused before the run
  (T20-BUO-01a, 4d8c620). Those solvers check the matrix with a device-to-host copy that a CUDA graph cannot
  record, so the run used to write its five warm-up steps and then fail at the capture with a generic text.
  `solver::solve` and the pressure backend now refuse those settings by name inside any capture (R-S1,
  R-S2); PBiCGStab with DILU captures and replays byte-identical to the per-launch run.
- **ofgpu-buoyant `residualControl`** (T20-BUO-01b, fc89803) tests each key under the name of the field the
  run reports: steady U, Ux, Uy, Uz, p, T and the model's own fields (nuTilda under SpalartAllmaras),
  transient U, Ux, Uy, Uz and p. Under SpalartAllmaras `nuTilda 0.1` never stopped a run (300 units) and
  `k 0.1` stopped it on nu~'s residual; a laminar `k 0.1` "converged" at unit 2 on a k of zero. A key naming
  a field the run does not test is refused (R-RC1, R-RC2), and so is any control with `-fixedIters`, which
  used to be kept out of the solve while the run printed it (R-FX).

### What moves for an existing case

- An ofgpu-plume case that states a `writePrecision` other than 6 writes k, epsilon, T and nut at that
  precision.
- An ofgpu-buoyant run under SpalartAllmaras with `residualControl nuTilda` stops when it is met (at unit 20
  for 0.1 on the generated 8³ plume); `Ux`, `Uy`, `Uz` keys are now tested on a steady run; under
  SpalartAllmaras an OpenFOAM-template key such as `"(U|k|epsilon)"` is met on U alone, where nu~ also had to
  pass.
- ofgpu-buoyant `-graph` on every shipped buoyant case (p on PBiCGStab + DIC) stops before the run with R-G1,
  where it failed at the capture after writing the warm-up steps; set p's preconditioner to DILU.
- `cases/dust/rembeVented.jsonc` states the fluid Pr 0.71, the value every run of it used; nothing of its run
  moves.
- No other shipped case, documented command or test fixture meets a new refusal: each unit swept the tree
  (no shipped case states a pressure reference, a thermostat beside species or dust, or a k/epsilon/omega wall
  name on nut; no shipped JSONC case meets R-O2 transient or steady; no polyMesh is shipped under `cases/`).

### Known limits, named

- **The CPU engine solves what the course writes, nothing more:** solid conduction on axis-aligned hexahedral
  voxels (an ascii polyMesh or a region's block), fixedValue, zeroGradient, fixedFluxTemperature and
  externalConvection faces, contact resistances and the §163 reaction. A fluid region, a property curve, a
  volumetric source, radiation, a non-hexahedral or binary mesh, a reaction on a steady run and `$schema` are
  refused by name; use `ofgpu-cht`. Its time and memory beyond the 54,400-cell pack were not measured; on the
  release machine it is faster than the GPU on the module meshes and about half as fast on the pack.
- **scipy is needed for the CPU 3-D engine only** (`pip install scipy`); the 0-D tools and the GPU path do not
  import it.
- **`auto` picks the GPU only when `nvidia-smi` names one**, so a GPU PC without `nvidia-smi` on PATH runs the
  CPU engine under `auto`; the `3-D device:` line shows which ran.
- **At a runaway step the GPU at the cases' written tolerance 1e-9 is up to 0.64 K from an exact solve**
  (above); a tighter tolerance would change the cases the tools write, and was left to the user.
- Cell kinetics on the CPU engine is checked on the block case only, not through `module.py --kinetics cell`.
- ofgpu-buoyant still prints SpalartAllmaras's single residual under the labels k and epsilon, and laminar
  and algebraic-LES runs print zero columns there (docs/17 C230, the label half); a T or turbulence key still
  blocks the PIMPLE outer correctors' early exit in a steady run (C234). R-G1 does not check a transition
  model's gamma and ReThetat solver entries.
- The empty-patch check does not run in ofgpu-cht or ofgpu-datacentre, which read their own case formats.
- The prebuilt binaries link the Microsoft Visual C++ runtime (`VCRUNTIME140.dll`) dynamically and the zips do
  not bundle it; a PC without the Visual C++ 2015–2022 Redistributable (x64) needs it installed. The sm_86
  binaries were built but not run before release: the release machine has only an sm_120 card. Only NVIDIA
  driver 610.88 was tested.
- Every limit the 2.1.0 entry names still holds; in particular the 3-D module threshold is about 50 K colder
  than the papers' one-node model and is not a prediction - on either engine.

### Provenance

No GPL-, LGPL- or AGPL-licensed source was consulted. No source file was added under `rust/`, so `NOTICE` and
`PROVENANCE.md` still count 591. `tools/battery/cpu3d.py` transcribes this repository's own Rust and CUDA
(`src/cht.rs`, `src/cht/reaction.rs`, `src/cht/ambient.rs`, `cuda/cht.cu`) and imports only numpy, scipy
(BSD-3-Clause) and the standard library.

## 2.1.0 — 2026-12-21

A release for a course. `ofgpu-cht` gains a lithium-ion thermal-runaway heat source (SPEC-LIT §163),
`tools/battery` gains the course tools that drive it, and the release carries prebuilt Windows binaries so
that a student installs the engine without the CUDA Toolkit, MSVC or Rust. Three reviewed commits on top of
main 97f3bfa: BAT-01 4909af2, BAT-02a 1a2cbad and BAT-02b 33b0e94, merged into main by PR #2 (875edb8).

Measured on those commits' tree, one NVIDIA GeForce RTX 5070 Ti (sm_120, f64), as each commit message
records; the release commit changes only the version and this file:

| check | result |
|---|---|
| `ofgpu-cht` against the 0-D model, six-cell NMC stack at +25 °C | 200 °C crossings 0.5, 245, 448.5, 636, 805, 957 s in both, **max difference 0.0 s**; with the gate and limiter 0.5 … 1922 s, again 0.0 s |
| a case that names none of the new keys | **bitwise the case before**: `diff -r` of fields, logs and VTU empty on dieStack (steady stress), a 2 s transient dieStack and kaminskiPrakash (conjugate, 300 iterations) |
| `module.py` 0-D against PSEP (Oh et al., *Process Saf. Environ. Prot.* (2026) 110043) | T_cr in °C, paper / ours arrested at, propagates at: legacy −64.0 / −63.98, −63.93; I-1 −88.8 / −88.84, −88.77; A-1 −59.1 / −59.02, −58.96 |
| `module.py` 0-D against the ILASS-Korea manuscript | Table 2's six peaks within 1.8 K; seven T_cr rows inside our bisection bracket or within 0.7 K of it |
| 3-D 18650 pack, 2 × 10 aligned NMC at +20 °C, 54,400 cells | 20 of 20 cells run away, the last at 285.0 s; 8.2 s wall |
| library tests | `io::case_cht` and `cht::` 263 passed, 0 failed, 2 ignored; the audit filter 33 passed in f64 and in `single` |

### Added

**A cell that runs away.** A `thermalRunaway` reaction on a solid region of a transient conduction case:
four first-order Arrhenius decompositions (SEI, anode, cathode, electrolyte) and the internal short circuit
with its state of charge, transcribed from Bugryniec & Brown, *J. Energy Storage* 143 (2026) 119679
(§163.1–163.5), advanced in closed-form sub-steps under a temperature-step limit (§163.7), per thermal cell
or once per region (`"kinetics": "regionMean"`, §163.11). A region may start at its own `initialT` — the
nailed cell (§163.6). `-history` writes one line per region and step, `-snapshots` and `-snapshotInterval`
the field at chosen times (§163.10). Every bad entry is refused by name (§163.8). It is host arithmetic
between two corrections; no kernel was added.

**Two opt-in corrections of the short circuit**, from PSEP §2.3: `shortCircuitGate {temperature, width}`
multiplies the drain by a logistic in temperature, and `socLimiter` replaces the hard cut-off at zero charge
by S/(S + S0) with an implicit sub-step that never drains more than the cell holds (§163.12). A case that
names neither is bitwise the case before.

**The course tools, `tools/battery`.** `tr0d.py` (the 0-D stack in the solver's own equations and sub-step
order, no GPU), `pack3d.py` (18650 pack voxeliser, case writer and runner), `tr_pipeline.py`, `check.py`
(the environment check), `battery_mcp.py` (an MCP server with nine tools for an AI assistant such as Claude
Code) and `practice/` (the student folder). `module.py` re-solves the prismatic modules of ILASS and PSEP
from seven presets with a 0-D or a 3-D (`ofgpu-cht`) engine and bisects the critical store temperature;
`VALIDATION.md` sets every number it reports against the papers'. The solver is found through
`OFGPU_BIN_DIR`, then `tools/battery/bin/<sm120|sm86>`, then `rust/target/release`.

**Prebuilt Windows binaries.** Every `ofgpu-*` executable, built for sm_120 (RTX 50) and for sm_86 (RTX 30
and 40), attached to the release as two zips whose top folder unzips into `tools/battery/bin/`.

### Main since 2.0.0

736 commits reached main between v2.0.0 and 97f3bfa (668 without merges); the last 68 came through PR #1,
Tranche 20 (turbulence, VOF and species transport, the docs/19 V&V work, T18 follow-ups, D17 clean-up).
Source files under `rust/` went from 205 to 590, SPEC-LIT from 28,443 to 69,905 lines and from 87 to 142
numbered sections, and four binaries were added: `ofgpu-compressible`, `ofgpu-par`, `ofgpu-regions` and
`ofgpu-sample`. By SPEC-LIT's own section titles: the compressible gas (§122–127); species thermochemistry,
CHEMKIN reading, finite-rate kinetics, equilibrium, stiff integration, mixture-averaged transport and
turbulence–chemistry interaction (§128–134); radiation, P1 and fvDOM (§135–137); SPMD transports and
distributed flow (§138–140); native GAMG and the optional AMGX (§141); the f32 build (§112, §118); a native
tetrahedral mesher (§116); the boundary-condition catalogue (§120); Boussinesq buoyancy (§121); ALE motion
(§105); dust explosions (§151–159); rigid-body motion in six degrees of freedom (§161); Wilcox 2006 k-ω and
the Vreman, Sigma and kEqn subgrid models (§143, §162). PR #1 also brought BDF2 and Crank–Nicolson, VOF
with RAS turbulence, mixture energy, thermal Marangoni, cavitation and phase change, and `ofgpu-validate`
sections 96–98. Of 2.0.0's named limits, native multigrid now exists (§141), the f32 build is built and
measured (§112), and the 4.72 M-cell memory step was the whole-card free-memory reading, not an allocation
(§111).

### Known limits, named

- **The 3-D module threshold is not a prediction.** The resolved module puts ILASS NMC's T_cr at
  −113.10 / −112.02 °C where the one-node model the papers use gives −64.06 / −63.67: about 50 K colder. The
  3-D model carries the one-node λx and h_int uncalibrated and is not timing-calibrated — its first hand-off
  at +25 °C is 113.5 s against 210–481 s in Feng et al.'s three tests as PSEP §3.7 gives them — and the
  through-plane diffusion time, 2,200 s, is as long as the propagation. A model-form finding, recorded and
  not tuned; the course quotes the 0-D numbers.
- **No spacer option.** `--G-star` scales the face and busbar paths together, which is ILASS's own definition
  of G*, but PSEP Table 4's spacer rows (a resistance in series with the face path, the busbar kept) are
  not reproduced.
- **One more ignored test in the f32 build.** `an_insulated_pair_gains_exactly_the_heat_its_reactions_release`
  misses under `single` (relative 2.96e-5 against the 1e-5 cap — the f32 temperatures' accumulation over
  1,200 steps, not the energy ledger) and carries §112.3's attribute: the library count is 256.
- **The nailed cell starts at a fixed 179 °C (NMC) / 112 °C (LFP) at every store,** as both papers do, not
  at the store temperature plus a rise; at −64 °C it starts 243 K above the store. §163.5 records that
  Bugryniec & Brown's Eq. 18 as transcribed, with the cell mass, gives 239 °C at +25 °C; the solver computes
  neither and starts the region at the case's `initialT`. `--trigger-rise 154` moves PSEP A-1's T_cr by
  +18.6 K.
- **Presets mark what the papers do not state.** Every preset value names paper, table and page, or carries
  NOT STATED IN ILASS, OUR READING or NOT IN THE PAPERS WE HOLD; the Bugryniec & Brown critical h_dis
  (335.16 / 335.19 against PSEP's reproduction, 335.25–335.30) rests on OUR READING values.
- No venting, flame or radiation between cells; the kinetics are calibrated at room temperature and are not
  validated in a frozen store.
- The 3-D engine refuses by name a G* above about 1.0066 at λx = 0.176 W/mK; ILASS's G* = 2 point is 0-D
  only.
- Two propagation judges: the BAT-01 practice tools (`tr0d.critical_temperature`, `tr_pipeline.find_critical`)
  need every cell to cross within the window, the papers and `module.py` any cell but the nailed one.
  `--trigger-rise` silently wins over `--trigger-T` when both are given.
- The prebuilt binaries link the Microsoft Visual C++ runtime (`VCRUNTIME140.dll`) dynamically; a PC
  without the Visual C++ 2015–2022 Redistributable (x64) needs it installed. The sm_86 binaries were built
  but not run before release: the release machine has only an sm_120 card.

### Provenance

No GPL-, LGPL- or AGPL-licensed source was consulted for any of it. `src/cht/reaction.rs` is the one new
source file; all 591 under `rust/` carry that statement and a row in `PROVENANCE.md`. The papers were read
as text, and `tools/battery` imports only numpy, matplotlib, Pillow, the MCP SDK (MIT) and the standard
library.

## 2.0.0 — 2026-09-15

188 commits since 0.1.0. The engine grew a second physics, a mesh toolchain, a workbench, and — the
change that matters most — a habit of measuring itself on the card it runs on rather than trusting its
own unit tests.

Measured on the release commit, one NVIDIA GeForce RTX 5070 Ti (16 GB, driver 596.49, sm_120, f64):

| check | result |
|---|---|
| `ofgpu-validate` | **880 / 880 checks passed**, 835 live + 45 replayed, 35.7 min, exit 0 |
| library test suite | **1924 passed, 0 failed**, 8 ignored |
| GUI server / shared | 322 / 50 passed |
| device vs host | `ofgpu-probe`: `max \|gpu − cpu\| = 0.000e0`, bitwise identical |
| determinism | every run repeated; peak stress, iteration counts and residual lines bitwise identical |

### Added

**A solid that deforms.** Quasi-static thermo-elasticity on the same polyhedral mesh as the flow:
displacement solved segregated on the existing scalar LDU with Anderson acceleration, the traction
condition solved at the face, stress recovered as a tensor field with von Mises, principal stresses and
the hydrostatic/deviatoric split, and two bonded materials joined by a series coefficient rather than an
interpolated one. Gated on closed forms — free expansion, the linear-displacement patch test, a thick
cylinder driven through the conduction solve (≤ 1 % on three meshes with its grid-convergence index
beside it), and Timoshenko's 1925 bimetallic strip to 0.6 %.

**A conjugate run that tells the truth about convergence.** One residual per region on the §8.4
normalisation, and `converged` is printed only when every region met the tolerance — a union run whose
soft region sat four decades above the global number used to report success.

**Verification that measures its own order.** Observed order of accuracy and grid-convergence index
(Roache; Celik; Eça & Hoekstra), an uncertainty attached to every multi-mesh gate, and a gate that
carries no uncertainty now fails to register.

**A mesh per region, and a layout that names the pairs.** An imported polyMesh per region, a
`regions.json` manifest with conformal interface patch pairs whose k-th faces coincide, and a Python
toolchain that produces it: a geometry tool on OpenCASCADE (list, rename, transform, boolean, export),
multi-region meshing from one STEP, a multi-volume `.msh` split into standalone region meshes, and
recipes for the Turek–Hron benchmark and three solid gate bodies.

**Our own mesher.** `ofgpu-automesher`: octree, castellation, snapping, feature capture and layers,
with a quality gate a mesh cannot leave without passing, and a driver that runs the four stages behind
one command.

**A workbench.** A desktop-class window (viewport, mesh and post-processing, run monitor, case editor,
geometry tab) and an AI assistant that drives both the solver and the window through a typed tool
registry with an approval round trip — 35 tools, per-tool auto/ask/never policies, sessions on disk.

**Real-point output.** VTU with shared points and polyhedral cells instead of synthesised per-face
quads, point data beside cell data, and tensor fields.

### Changed

- The site-mesh toolchain became a documented recipe: one command from a STEP to polyMesh, Fluent and a
  fluid STEP, with a plume refinement box, node relocation smoothing and a worst-cell repair pass.
- `ofgpu-cht` gained a `mechanics` block, a `stress` run mode, an `output` block and a shipped schema.

### Known limits, named

This project states what it cannot do rather than letting a user discover it.

- **A bending-dominated slender body is refused.** The segregated displacement loop stalls above a
  slenderness of about 5 — measured on three meshes, at two Poisson ratios, with and without Aitken and
  Anderson acceleration, and with the implicit coefficient enlarged. The block-coupled matrix is named as
  the route and is the next section to be written. Compact bodies are what release 2 stands on.
- **A memory step at 4.72 M cells.** The k-ε model's device footprint jumps by about 6.4 GB between
  4.72 M and 4.80 M cells, deterministically, cutting the practical ceiling on a 16 GB card from roughly
  14 M cells to 6 M. Diagnosed, not yet fixed.
- **`solver GAMG;` runs PBiCGStab.** There is no multigrid in the default build and the substitution is
  currently silent. A refusal is planned.
- **Two gates miss and six are open**, all against published literature and all pre-existing; none is in
  the solid work. `ofgpu-validate` names each one.
- **The reference-data store does not exist yet.** Published numbers are literals in the gate binary;
  several source files describe a `reference/` directory that is not in the repository.
- Single GPU. The decomposition path is proved bitwise at 2 and 4 parts but runs the parts in sequence on
  one device.
- f64 only in practice: the `single` feature exists and nothing builds it.

### Provenance

No GPL-, LGPL- or AGPL-licensed source was consulted for any of it. Every one of the 205 source files
under `rust/` carries that statement and a row in `PROVENANCE.md`, and two tests enforce both directions.
The specification the code is written against (`rust/SPEC-LIT.md`, 28,443 lines, 87 sections) cites its
sources by DOI and a citation audit fails the build when a citation names a section that does not exist.

## 0.1.0 — 2026-09-04

First tagged state.
