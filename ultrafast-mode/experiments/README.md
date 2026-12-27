# Three published experiments

`cargo test --release --test experiments -- --ignored --nocapture` runs every case here and prints
solver and measurement side by side; one case alone: `ofgpu-ultrafast experiments/ksite_870.jsonc -out out`.
What came out: `THEORY.md` 9.9 and 9.11.

- `ksite_*.jsonc`: liquid hydrogen in NASA's K-Site tank, pressed up, shut and shaken. `ksite.csv` is Table I and
  `ksite_869.csv`, `ksite_870.csv` are Fig. 11 of Moran, McNelis, Kudlac, Haberbusch and Satornino, NASA TM-106625 (1994).
  These are the nine tests of Table I pressed to 35 or 36 psia with cold hydrogen (71 to 111 R as it enters). The others with
  hydrogen, warm gas or 20 psia, are not here and were not run.
- `cylinder_*.jsonc`: water in a lying cylinder, swayed. `cylinder_*.csv` are the measured curves of Figs. 13 to 16 of
  P. K. Kirar, G. Ruffini and others, "Numerical benchmarking of the sloshing regimes found in a horizontal cylindrical tank
  under lateral excitation", Computers and Fluids 324 (2027) 107351, https://doi.org/10.1016/j.compfluid.2026.107351, licensed
  under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ (the experiment is Martin's, UPM). Changed by us: the curves
  were read off the drawings and resampled.
- `grotle_*.jsonc`: water under its own steam in a lying steel cylinder, not moved and turned end over end by 3 degrees at 0.29,
  0.40 and 0.57 Hz, after H. T. Grotle and V. Aesoy, "Numerical simulations of sloshing and the thermodynamic response due to
  mixing", Energies 10 (2017) 1338, https://doi.org/10.3390/en10091338, licensed under CC BY 4.0. The measured curves of its
  Figs. 5, 6 and 11 are `../tests/data/grotle2017_*.csv`. Changed by us: read off the drawings and resampled. Only the pages with
  the experiment were read.
- Chosen in `grotle_*`, by the tank at rest and the temperatures at the start alone: the layer's age, 0.10 bar of air (add it to
  `p0`: 10026 Pa), a wall of 16 kJ/(m2 K), the depth of the heads, one period of growth (`THEORY.md` 9.11).
- Chosen, for the reports do not say it: in the K-Site tank the gas's profile (870's from Fig. 7, the others' that profile with its
  excess over saturation scaled to the gas's mass), the layer's age (hold plus a third of the pressing up), a wall of 1000 J/(m2 K)
  that begins at 27 to 44 K like the gas beside it, 45 W/m2 from outside, 10 s of growth of the sway. In the
  cylinder the sway grows for 4 s: chosen after a first set with 2 periods, by the first six periods of the measured curves
  alone, which are not judged (`THEORY.md` 9.9).
