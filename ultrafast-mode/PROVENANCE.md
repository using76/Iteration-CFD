# Provenance: where every file came from

As [`../rust/PROVENANCE.md`](../rust/PROVENANCE.md), for this crate. The
categories:

- **literature**: written from the papers its header or [`THEORY.md`](THEORY.md)
  names.
- **original**: designed here.
- **format**: reads or writes a public file format.
- **carried over**: taken from this repository's own `rust/`, changed as stated.

**No file was written from GPL-licensed source, and none was opened.** Some of the
authors cited also publish GPL codes; the papers alone are cited, for their
formulas.

| File | Category | Written from |
|---|---|---|
| `cuda/common.h` | original | the structs shared with the host; the grouping of cells of THEORY.md 5.2; reductions |
| `cuda/plic.h` | literature | Scardovelli and Zaleski 2000 (the problem); the forward volume derived in THEORY.md 3.2; the inverse from `rust/SPEC-LIT.md` (20.15d); Aulisa et al. 2007 and Youngs' differences as described there (the normal) |
| `cuda/heat.h` | original, literature | the law of the layer, its age and the columns derived in THEORY.md 9 from the heat equation; the limited slope from van Leer 1977; the renewal where the surface breaks from Lamont and Scott 1970, with the loss of energy that `cuda/uf.cu` sums and the share kept by a wave set from the experiments in Arndt's thesis of 2011 (THEORY.md 9.4); the clock of a layer that waves mix is derived in THEORY.md 9.2, its law is that of `src/case.rs` |
| `cuda/wall.h` | original | THEORY.md 16: the slab beside a wall by its modes, their lumps, the wetting and the wall's own heat, derived there from the heat equation; no source consulted |
| `cuda/loads.h`, `src/loads.rs` | original | THEORY.md 18: the pressure at the walls as the scheme itself has it, the balance of momentum in a moving frame, a textbook law; no source consulted |
| `cuda/transport.h` | literature | Weymouth and Yue 2010; Rudman 1998; Arrufat et al. 2021; van Leer 1977 |
| `cuda/pressure.h` | literature, original | Tatebe 1993 (multigrid as the preconditioner); aggregation and the coarse coefficients of THEORY.md 5.2, the weights of 5.3 |
| `cuda/tank.h` | original | the surface at a slanted wall, derived in THEORY.md 12.2 |
| `cuda/uf.cu` | literature, original | THEORY.md 3 to 9 and 12; the open shares of cells and faces after Hirt and Sicilian 1985, as a known method, the paper not opened; the last acceleration in the predictor as in Goda 1979 and Guermond, Minev and Shen 2006, carried and taken back as derived in THEORY.md 3.4; `poseAt` and `frameAt` carried over from `rust/src/tank_motion.rs` (`rust/SPEC-LIT.md` 20.14); conditional nodes from NVIDIA's CUDA documentation |
| `src/abi.rs` | original | the host's side of `cuda/common.h` |
| `src/case.rs` | carried over, format | this repository's JSONC case format (`docs/schema/case-1.json`); the rules for patches and refusals as in `rust/src/io/case_json.rs`, written anew for the keys used here; the steepness below which no wave breaks from Banner, Babanin and Young 2000, the paper not opened, as appendix A1 of arXiv:2101.11904 quotes it (THEORY.md 9.4); the diffusivity of a layer that a wave mixes from Ludwig, Dreyer and Hopfinger, Int. J. Heat Mass Transfer 66 (2013) 223, the paper not opened, as a poster of Wang, Hughes and Webley (CERN, Indico event 1296489, contribution 455), arXiv:2508.21802, arXiv:2310.11399 and arXiv:2212.12246 quote it, all four opened (THEORY.md 9.10) |
| `src/device.rs` | original | the choice between the card and the engine of `cpu/`; how a library is found by its name, from Microsoft's documentation of LoadLibraryEx and the source of cudarc 0.19.9 (MIT or Apache-2.0) |
| `src/compare.rs` | original | the differences of two histories, THEORY.md 11 |
| `src/gas.rs`, `cuda/gas.h` | original | THEORY.md 14: a closed tank's gas from the equations of `src/saturation.rs`; Clausius and Clapeyron's relation as textbook knowledge |
| `src/gpu.rs` | original | the CUDA driver API |
| `src/history.rs` | carried over | the columns of `ofgpu-vof -tankHistory` (`rust/src/bin/vof.rs`, `rust/SPEC-LIT.md` 20.14 and 20.16) |
| `src/lib.rs` | original | |
| `src/main.rs` | original | |
| `src/motion.rs` | carried over | `rust/src/tank_motion.rs`: the block, its checks, the spline, the table |
| `src/output.rs` | format | the VTK XML image format and the ParaView collection |
| `src/program.rs` | original | the CUDA driver API's graphs, from NVIDIA's documentation and `cuda.h` 13.3 |
| `src/progress.rs` | original | the form of the line and its pace from `rust/SPEC-LIT.md` 31.5; THEORY.md 8.1 |
| `src/regex.rs` | carried over | `rust/src/io/regex.rs`, unchanged but for a comment |
| `src/report.rs` | original | THEORY.md 11; the calendar's rule for leap years |
| `src/solver.rs` | original | THEORY.md 5.2, 6, 8 and 9 |
| `src/tank.rs` | original, literature | THEORY.md 12: the shapes and their shares by Gauss's quadrature; open shares after Hirt and Sicilian 1985 and Johansen and Colella 1998, as known methods, the papers not opened; the small-cell rule designed here; the first mode by inverse iteration with conjugate gradients and Jacobi's rotations, textbook methods; those along and across by Lanczos' steps (1950), a textbook method; how much higher that wave is at the wall than in the mean derived in 12.4 |
| `src/saturation.rs` | literature, original | THEORY.md 13.3: published equations of state, transport equations and surface tensions, each named with its paper, table and range at the head of the file, coefficients typed from the papers opened, two of them corrected by the same papers' tables; the solution for saturation and three fits of surface tension are this file's own. No code or data of CoolProp or REFPROP |
| `cases/nitrogenTank.jsonc`, `cases/sealedNitrogenTank.jsonc`, `cases/warmHydrogenTank.jsonc` | original | |
| `src/verify.rs` | original, literature | THEORY.md 11; the options and lines of `ofgpu-vof` (`rust/src/bin/vof.rs`); FNV-1a, the hash of Fowler, Noll and Vo, from its published definition; `signal` of the C standard |
| `src/map.rs` | original | THEORY.md 19; no source consulted |
| `src/sea.rs` | literature, original | THEORY.md 20: the JONSWAP spectrum (Hasselmann and others 1973, the report not opened; form and constants as SINTEF's SIMO manual and lecture notes state them); SplitMix64 (Steele, Lea and Flood 2014) from its published constants; ITTC 7.5-02-07-02.1, opened; the choice of the harmonics is this project's |
| `src/wall.rs` | original | THEORY.md 16.1: the lumps' shares and rates |
| `src/boiling.rs`, `cuda/boiling.h` | literature, original | THEORY.md 17. Opened and read: E. G. Brentari, P. J. Giarratano, R. V. Smith, *Boiling Heat Transfer for Oxygen, Nitrogen, Hydrogen, and Helium*, NBS Technical Note 317, 1965 (https://nvlpubs.nist.gov/nistpubs/Legacy/TN/nbstechnicalnote317.pdf), equations 2.1 to 2.4 and 2.6; J. H. Lienhard, V. K. Dhir, *On the Prediction of the Minimum Pool Boiling Heat Flux*, J. Heat Transfer 102 (1980) 457, equation 3 with Berenson's constant. For comparison only, nothing of it is in the code: F. Ahmad et al., Int. J. Heat Mass Transfer 263 (2026) 128625, equations 16 and 21, figures 11 and 12. Only the abstract: P. J. Berenson, *Transition Boiling Heat Transfer from a Horizontal Surface*, MIT, 1960 (the straight line of the transition). Not opened, known through the first two: Kutateladze 1952, Breen and Westwater 1962, Zuber 1959. Rohsenow 1952 and Cooper 1984 were not opened and nothing of them is used. The steps of the wall's temperature, the joining with the history and the way of the vapour are this project's own |
| `build.rs` | carried over | the pattern of `rust/build.rs`; `cuda/uf.cu` is compiled four times, for a box and for a tank with a shape, each open or closed |
| `tests/common/mod.rs`, `tests/compare.rs`, `tests/exact.rs`, `tests/plane.rs`, `tests/pressure.rs`, `tests/reader.rs`, `tests/speed.rs` | original | |
| `tests/heat.rs` | original | exact solutions of THEORY.md 9, among them a strained layer followed on a linear standing wave (W3, 9.7); the tank and nitrogen's values of `rust/tests/vof_interface_heat.rs` (E6, E8) |
| `tests/breaking.rs` | original, literature | tanks after the experiments of Moran et al. 1994, Lacapere et al. 2007 and Arndt 2011, with the figures that Arndt's thesis tabulates (THEORY.md 9.4); Lacapere was not read, Moran only for `tests/experiments.rs` |
| `tests/experiments.rs`, `experiments/*.jsonc`, `experiments/README.md` | original | the cases are this project's, after the reports of the next row and of the row of `grotle2017_*`; what the reports do not give was chosen here (`experiments/README.md`) |
| `experiments/ksite*.csv`, `experiments/cylinder_*.csv` | literature, data | M. E. Moran, N. B. McNelis, M. T. Kudlac, M. S. Haberbusch, G. A. Satornino, NASA TM-106625, 1994, opened: Table I typed, Fig. 11 read off; a work of the US government. Kirar and others, Computers and Fluids 324 (2027) 107351, opened, CC BY 4.0: Table 5, the measured curves of Figs. 13 to 16 and the medians of Fig. 17, read off the drawings, the curves resampled. The figures are not in the repository |
| `tests/closed.rs` | original | balances of mass and energy worked out in the test; the half space under a surface whose temperature is a ramp or a sine, textbook solutions of conduction; the mean Nusselt numbers of G. de Vahl Davis's heated cavity, as this project's brief gives them, the paper not opened |
| `tests/flow.rs` | literature | Lamb, *Hydrodynamics*, art. 231 (two layers); Landau and Lifshitz, *Fluid Mechanics*, sections 24 and 25 (the damping) |
| `tests/sealed.rs` | original | tanks at rest drawn at random, and moving tanks of cryogenic liquids |
| `tests/tank.rs` | original, literature | closed forms of volumes and surfaces; the zeros of J1' and the mechanical analogy of a cylinder as in Ibrahim, *Liquid Sloshing Dynamics*, 2005; the first modes of a lying cylinder and a sphere half full as known from McIver 1989, the paper not opened, each found again by the eigenproblem of THEORY.md 12.4; the plate's frequency solved here, not taken from Evans and McIver 1987 |
| `tests/saturation.rs` | original, literature | points of NIST's Chemistry WebBook (SRD 69), read 2026-12-25; check values and table rows of the papers of THEORY.md 13.3 |
| `tests/verify.rs`, `tests/stand_in/vof.rs` | original | the figures of a report worked out again from THEORY.md 11.1 alone; a stand-in for `ofgpu-vof` |
| `tests/engine.rs` | original | the card and the processor's engine against each other |
| `tests/rooms.rs` | original | rooms counted in the test by joining cells |
| `tests/loads.rs` | original, data not included | hydrostatics; linear theory of a swayed rectangular tank of two layers by its modes, a textbook result worked out anew in the test; SPHERIC benchmark 10 (Souto-Iglesias, Botia-Vera), description and data opened at https://www.spheric-sph.org/tests/test-10, no licence stated, read from a folder of the user's; the papers it names were not opened |
| `tests/mixing.rs` | original | the exact flux of a still half space whose diffusivity jumps, worked out in THEORY.md 9.2; the law of 9.10 written out again from the four that quote it |
| `tests/map.rs` | original | single runs whose cases the test writes itself; closed forms of the volume of a box and of a cylinder with round heads |
| `tests/sea.rs` | literature, original | the spectrum and its integrals written out again in the test; Te = 0.903 Tp for gamma 3.3 from D. Apsley's lecture notes as a search result quotes them; the motions of one harmonic by hand |
| `tests/boiling.rs` | literature, original | the correlations of `src/boiling.rs` written out again from the same two sources; the curves and measured points of figures 2.2 and 2.3 of NBS Technical Note 317, read off the scan to some 5 %; the cooling wall integrated in the test |
| `tests/wall.rs` | original | exact solutions of the heat equation (a slab between a film and a cold wall, a half space under a wall of fixed temperature or of finite heat), known textbook results worked out anew in the test; erfc from its series and continued fraction |
| `tests/vortex.rs` | literature, original | Taylor and Green's vortex; Saint-Venant's torsion constant of a square bar (the liquid in a box that turns); a pair of vortices |
| `tests/data/*.csv` but for `grotle2017_*` | original | results of this repository's `ofgpu-vof`; each file states the commit, the case and the options |
| `tests/data/grotle2017_*.csv`, `experiments/grotle_*.jsonc` | literature, data | H. T. Grotle, V. Aesoy, Energies 10 (2017) 1338, CC BY 4.0: Figs. 5, 6 and 11 read off the drawings and resampled (each file says how). Only the five pages with the experiment were opened; the paper's appendix, which prints source code, was not. The properties of water and steam are from NIST's Chemistry WebBook, SRD 69, read 2026-12-27 |
