# tools/battery/module.py against the two papers

`module.py` (presets in `presets/*.json`) re-solves the prismatic modules of

- **ILASS**: H. Oh, J. T. Kim, D. H. Shin, H.-S. Lee, Y.-J. Jeon, C. Kang, J. H. Moon, "Critical temperature for
  thermal-runaway propagation in spent lithium-ion battery modules under frozen and ambient storage" (ILASS-Korea manuscript), and
- **PSEP**: H. Oh, J. T. Kim, D. H. Shin, J. H. Moon, *Process Saf. Environ. Prot.* (2026) 110043,
  doi 10.1016/j.psep.2026.110043 (uncorrected proof),

both built on Bugryniec & Brown, *J. Energy Storage* 143 (2026) 119679 (**B&B**; its text is not in our sources, so the
B&B numbers below are checked only where PSEP restates them).
Every number on the "ours" side was computed by `module.py` (BAT-02, 2026-12-20) and nothing was tuned to a paper.
A stated parameter is used as stated. Where we differ, the table says so.

T_cr follows both papers' definition: the coldest store at which propagation is still observed. We report the bisection
bracket as "arrested at / propagates at". The judge is a non-nailed cell's mean temperature reaching 200 °C within the window.

## 0-D (one node per cell, the papers' own model form)

| Quantity | Paper | Ours (0-D) | Difference |
|---|---|---|---|
| ILASS Table 2, peak cell 1..6 at +25 °C (°C) | 803.1, 901.9, 902.9, 898.8, 896.0, 893.4 | 803.3, 901.3, 901.1, 899.0, 896.3, 893.3 | +0.2, −0.6, −1.8, +0.2, +0.3, −0.1 K |
| ILASS NMC T_cr, G* = 1 | −64.1 (§4.2, Table 3, §5; −64 in the abstract and §4.1) | −64.06 / −63.67 | +0.04 to +0.4 K (ILASS bisects to 0.41 K, §2.4) |
| ILASS NMC T_cr, G* = 0.35 (Table 3; −20 in §4.1) | −19.8 | −19.80 / −19.53 | within the bracket |
| ILASS NMC T_cr, G* = 0.20 (Table 3) | −7.1 | −7.34 / −6.88 | within the bracket |
| ILASS LFP T_cr, G* = 1 | −28.0 (§4.2, §5) | −27.62 / −27.27 | +0.4 to +0.7 K |
| ILASS NMC T_cr, h_dis = 50 (§4.2) | −15.7 | −15.98 / −15.70 | within the bracket |
| ILASS NMC T_cr, h_dis = 100 (§4.2, Table 3) | +4.4 | +4.02 / +4.30 | −0.1 to −0.4 K |
| ILASS NMC T_cr, SOC0 = 0.2 (Table 3) | −48.5 | −48.83 / −48.44 | within the bracket |
| PSEP legacy T_cr (20 cells, 60,000 s) | −64.0 | −63.98 / −63.93 (0.1 K) | +0.02 to +0.07 K |
| PSEP I-1 T_cr (4 cells, 40,000 s) | −88.8 | −88.84 / −88.77 (0.1 K) | within the bracket |
| PSEP A-1 T_cr (4 cells, 40,000 s) | −59.1 | −59.02 / −58.96 (0.1 K) | +0.08 to +0.14 K |
| PSEP §3.7 and Table 3: nailed cell at T0 + 154 K instead of 179 °C | 18 K warmer, on A-2 (−56.9 → −38.9) | A-1: −59.0 → −40.4 (+18.6 K) | same size of shift (ours on A-1, the paper's row on A-2) |
| B&B critical h_dis with busbar 0.026 W/K (PSEP §2.4 reproduces 335.25–335.30), `bugryniec2026_nmc` at +25 °C | 335 | 335.16 / 335.19 (0.05 bracket) | −0.1 W/m²K against PSEP's reproduction; rests on the preset's OUR READING values (busbar, six cells, 15,000 s, the Eq. 18 start) |
| the same without the busbar (our check) | — | 284.43 | shows the busbar reading matters |

G_inter,0 computed from the geometry, 1/(2Rx + 1/(h_int Ax)) + G_bus, is 0.11515 W/K against ILASS's stated 0.1151.
The intact-cell short at +25 °C, with the four decompositions frozen, is 5.8825 W per 0.72 kg cell against PSEP §2.3's 5.88 W:
the Rust solver's reaction (`src/cht/reaction.rs`, unit test
`a_gated_cell_at_25_c_releases_no_short_circuit_heat_beyond_the_gate`) prints it, and tr0d.react on the `ilass_nmc` preset gives
the same 5.8825 W (supervisor's check, one 1 ms step); it is not a module.py output.
PSEP §2.3 says the gate multiplies "the state-of-charge rate outside the penetrated cell"; SPEC-LIT §163.12 and `tr0d.react` read
that as the depletion term only and leave the (dc_pe/dt + dc_ne/dt) SOC term ungated. The I-1 and A-1 rows above come out within
0.15 K of the paper under this reading; the other reading was not run.

Wall time: each 0-D bisection 2–9 s (13 runs at 0.1 K), the 20-cell 60,000 s legacy bisection 45 s, each h_dis bisection 6 s.
0-D step: dt 0.5 s; the ILASS G* = 1 bisection to 0.1 K gives −63.91 at dt 0.5, −63.91 at dt 1, −63.83 at dt 2 (0.08 K).

## 3-D (`ofgpu-cht`, regionMean kinetics)

Mesh: 6 mm voxels, 4 x 25 x 15 per cell (9,050 cells for six cells with the busbar bridges). Anisotropic κ = [λx, 30, 30],
the face path's contact resistance Rc = Ax (1/(G* G_face) − 2Rx) (exactly 1/h_int at G* = 1), and a solid busbar bridge
whose conductivity is calibrated by a two-cell steady run so that the measured cell-to-cell G matches G* G_inter,0:
the calibration error is 0.005 % (ILASS, G* = 1), 0.0000–0.0001 % (G* 0.35, 0.20), 0.0012 % (I-1), 0.0004 % (A-1).
The same bridge at 3 mm voxels calibrates to 0.003 % with κ 79.7 against 85.1 W/mK at 6 mm.
Exposed faces carry h_dis scaled by the true exposed area over the mesh's (the leg footprints).

| Quantity | Paper | Ours 0-D | Ours 3-D (6 mm) |
|---|---|---|---|
| ILASS Table 2 peaks at +25 °C | 803.1, 901.9, 902.9, 898.8, 896.0, 893.4 | see above | 796.2, 905.3, 906.5, 905.6, 904.4, 907.3 (dt 0.5); dt 2: within 1.1 K |
| ILASS +25 °C crossing times cell 2..6 (s) | not tabulated | 245.5, 449.0, 637.0, 807.0, 960.5 | 113.5, 215.5, 315.0, 411.5, 506.0 (dt 0.5); 116, 218, 318, 416, 510 (dt 2) |
| at the 0-D bracket ends ±1 K: ILASS NMC G* 1, 0.35, 0.20; LFP G* 1; PSEP I-1; A-1 | — | arrested at the cold end | **propagates at both ends, every one** |
| ILASS NMC T_cr, G* = 1 | −64.1 | −64.06 / −63.67 | **−113.10 / −112.02** (2 K bisection, dt 2) |

**Finding (model form, not tuned):** the resolved cell propagates far colder than the one-node cell with the same steady
conductance. The through-plane diffusion time of a cell, (D/2)²/α = 2,200 s with λx = 0.176 W/mK, is as long as the
propagation itself, so the one-node assumption (uniform cell, internal resistance D/(2λx)) holds only at steady state: in
3-D the face of the neighbour next to the nailed cell is heated through 1/h_int alone at first and the hand-off is about
twice as fast at +25 °C (113 s against 246 s to the second cell). The 0-D model reproduces the papers because the
papers are 0-D. This is PSEP's point (the threshold depends on the model form) seen from another side.
The 3-D model is also not calibrated: it carries the one-node λx and h_int, which ILASS and PSEP fitted for the one-node
network. Its first hand-off at +25 °C, 113.5 s, is less than half the 245 s of Feng et al.'s test 1 (210–481 s over the three
tests, PSEP §3.7), which the 0-D model meets (245.5 s), and its later hand-offs, 94.5–102 s, are faster than the 152.8–168.0 s means of the three tests. PSEP's
layered descriptions refit h_int to the experiment (17 and 4.2 W/m²K for I-2 and I-10, Table 2) and then sit within 4 K of one
node (two nodes) or 35–60 K warmer (ten nodes, §3.3), never 50 K colder.
So the 3-D threshold is a property of these uncalibrated parameters in a resolved body, not a prediction of the papers' module.

Grid: at 3 mm voxels (79,590 cells) the run still propagates at −113.10 °C (the 6 mm arrested end) and is arrested at
−118 and −125 °C, so the 3 mm T_cr lies in −118 / −113.1: at most 5 K colder than at 6 mm - the gap to 0-D (about 50 K)
is not a grid effect.
Kinetics at 3-D (dt 1, 6 mm, ±5 K around the 3-D bracket): regionMean propagates at −107.0 (cell 2's mean crosses 200 °C at
1,352 s) and is arrested at −118.1; cell kinetics propagates at both, the second cell's mean crossing 200 °C at 261 s and 283 s - per-cell kinetics
lets the face layer of the neighbour run away on its own.

Wall time: 3-D runs 3–19 s each when propagation decides early (the run stops 20 steps after the first crossing),
about 65 s for a full 15,000 s arrested window at dt 2; the 3-D bisection 277 s for 9 runs.
dt: 3-D dt 2 s (PSEP's largest BDF step) against dt 0.5 s moves the +25 °C crossing times by 2.5–4 s and the peaks by
at most 1.1 K; at −100 and −112.02 °C (the 3-D bracket's warm end) the verdict does not change between dt 0.5, 1 and 2 and the second
cell's crossing moves by 6.5 and 20.5 s (1099.5/1102/1106 s and 1807.5/1814/1828 s).

## The nailed cell's start (recorded, not changed)

Both papers start the nailed cell at 179 °C (NMC) / 112 °C (LFP) in every store (PSEP §2.2), and the presets do the same,
with the nailed cell's short-circuit heat taken at H_ec (1 − η − γ), γ = 0.51 on the nailed cell only and 0 elsewhere (PSEP Eq. (5), Table 1). At +25 °C the rise
179 − 25 = 154 K is γ H_ec / c_p with H_ec's 333,000 read per kilogram, no cell mass (0.51 · 333,000 / 1,100 = 154.4 K, i.e. 122 kJ
in the 0.72 kg cell, about 72 % of γ H_ec); tr0d.py's `T_trig_rise` and module.py (for a preset that fixes no start, the B&B
presets) compute this form. SPEC-LIT §163.5 transcribes B&B's Eq. 18 as T_int + γ H_ec / (c_p M), H_ec per cell, which gives
0.51 · 333,000 / 792 J/K = 214 K, 239 °C at +25 °C, and since BAT-02 states the same difference. The solver computes neither:
the nailed region starts at the case's `initialT`. Which form B&B intend we cannot tell from the papers we hold. Either way the start is not T0 + rise in a cold store:
at −64 °C the nailed cell starts 243 K above the store, carrying about 89 K more than the spent γ fraction released.
`--trigger-rise 154` gives the T0 + 154 K start; on A-1 it moves T_cr by +18.6 K (−59.0 → −40.4 °C). PSEP's 18 K (§3.7, Table 3)
is on the two-node A-2 (−56.9 → −38.9 °C), which module.py does not model, so this compares the size of the shift, not one variant.

## CPU 3-D engine (BAT-03, 2026-12-21)

`cpu3d.py` solves the same discrete problem as `ofgpu-cht` on a CPU (numpy/scipy, f64, sparse LU factorised once per run
in place of PCG/DIC to 1e-9). Each pair below is the same case directory run with `--device gpu` and `--device cpu`
(6 mm voxels, dt 0.5 s, regionMean kinetics, the presets' defaults; one output interval = one step = 0.5 s). Machine: one
NVIDIA GeForce RTX 5070 Ti shared with other jobs, a 4-thread CPU; walls are indicative.

| Gate | Case | Verdict GPU / CPU | 200 °C crossing per cell (s), GPU = CPU | Max crossing diff | Max peak diff | Max \|ΔT_mean\| over shared samples | Wall GPU / CPU |
|---|---|---|---|---|---|---|---|
| (a) | `check.py cpu3d`: NMC six-cell stack, +25 °C | propagated / propagated | 0.5, 245, 448.5, 636, 805, 957 (the published row) | 0 s | < 0.0001 K (history's 4 decimals) | 0.007 K (2,601 samples) | 4.5 s / 1.7 s |
| (b) | `ilass_nmc`, T0 −30 °C, G* 1 | propagated / propagated | 0.5, 347, 672, 997, 1321.5, 1645 | 0 s | 0.0003 K | 0.638 K (4,600 samples; one sample, cell 5 at 1321.5 s, the step it runs away; 4 samples above 0.05 K) | 33.3 s / 19.2 s |
| (b) | `ilass_nmc`, T0 −30 °C, G* 0.35 | arrested / arrested | 0.5, none, none, none, none, none | 0 s | 0.0001 K | 0.0004 K (30,001 samples) | 94.7 s / 144.2 s |
| (b) | `psep_I1`, T0 −30 °C | propagated / propagated | 0.5, 206, 392.5, 578 | 0 s | 0.0000 K | 0.0008 K (2,467 samples) | 8.1 s / 5.1 s |
| (c) | `find_module_threshold` 3d, `ilass_nmc`, 3 cells, window 1,000 s, bracket −110 / 0, tol 0.5 K | the same 10 runs and verdicts | T_cr −95.39 °C (arrested −95.82) on both | — | — | — | 57.0 s / 26.6 s |
| (d) | 18650 pack 2 × 10 aligned NMC +20 °C, h 1.9 mm, 54,400 cells | 20/20 / 20/20 | 0.5, 37, 68.5, … 285 (all 20 equal) | 0 s | 0.0003 K | 0.016 K (1,201 samples); snapshot maps 0.016 K | 15.8 s / 31.7 s |

The bus-bar calibration (`_calib`) gives the same conductivity on both to 2e-11 relative (85.0967805029509 against
85.09678050142979 W/mK at G* 1), so the two engines see the same model. The one 0.64 K history sample is the step
cell 5's mean goes from 116 °C to about 208 °C: both cross 200 °C in that step and agree again to 0.002 K one step later.
It is the GPU's linear-solver tolerance, not the discretisation (traced 2026-12-21): the G* 1 case directory run to
1,400 s on the GPU with `numerics.tolerance` 1e-13 in place of the written 1e-9 gives a history equal to the CPU
engine's at every printed digit (2,801 time levels × 11 regions, max |ΔT_mean| < 0.0001 K), and the GPU at 1e-9 against
the GPU at 1e-13 shows the same 0.638 K at 1321.5 s. At 1e-9 cell 5's mean is 0.003 K off one step before, and the
runaway step, whose Arrhenius rates multiply a small difference in the starting temperature, makes it 0.64 K. Every
gate holds.

A full 3-D bisection, `module.py --preset ilass_nmc --engine 3d --threshold -120 20 --tol 0.5` (six cells, 15,000 s window,
dt 0.5): the same 11 runs and verdicts on both, T_cr −112.89 °C (arrested at −113.16), 533 s on the GPU and 624 s on the
CPU. A run that propagates stops early (2–18 s on the CPU); an arrested run solves the whole window, 106–155 s on the CPU
against 110–122 s on the GPU. On this machine the CPU engine is faster than the GPU on the small module meshes and about
twice slower on the 54,400-cell pack; a slower PC takes proportionally longer.

## What this does not show

No venting, flame or radiation is modelled. The kinetics were calibrated at room temperature (ARC) and are not validated in
a frozen store. The B&B preset readings marked "OUR READING" in `presets/bugryniec2026_*.json` (busbar 0.026 W/K, six cells,
15,000 s, the Eq. 18 start) are not in the papers we hold. The 3-D numbers above are the solver's; no experiment backs them.
