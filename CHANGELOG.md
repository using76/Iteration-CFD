# Changelog

All notable changes to meteor-cfd (`ofgpu`). The project is source-available under the
Prosperity Public License 3.0.0; see `LICENSE` and `LICENSING.md`.

## Unreleased

### Added

**3-D thermal runaway on a CPU** (BAT-03). `tools/battery/cpu3d.py` solves the same discrete problem as
`ofgpu-cht` for the cases the course tools write - the same voxel mesh, face conductances (SPEC-LIT §46.4),
contact coupling (§47.4), boundary rows (§98.1), implicit-Euler step and §163's reaction split - with one
sparse LU factorisation (numpy and scipy, f64), takes the same command line and writes the same history,
snapshot and field files, and refuses by name every case item it does not solve. A `device` setting (`auto`
by default, `gpu`, `cpu`) picks the engine: `module.py --device`, `check.py solver --device`, and a `device`
parameter on the MCP tools `verify_solver`, `run_pack`, `run_module` and `find_module_threshold`; `auto` takes
the GPU when `ofgpu-cht` and an NVIDIA GPU are found, as before, and the CPU otherwise. Every 3-D result
records the device it ran on. `check.py cpu3d` solves the six-cell stack on both and compares. Against the
GPU on the same case directories: the six-cell NMC stack at +25 °C crosses 200 °C at 0.5, 245, 448.5, 636,
805 and 957 s on both; three `module.py` cases, a short threshold bisection and the 2 × 10 18650 pack give
the same verdicts, the same crossing times and peaks within 0.001 K (`tools/battery/VALIDATION.md`, "CPU 3-D
engine (BAT-03)"). scipy is needed only for the CPU engine.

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
