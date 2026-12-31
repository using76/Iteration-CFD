# Provenance: where every file came from

As [`../rust/PROVENANCE.md`](../rust/PROVENANCE.md) and
[`../ultrafast-mode/PROVENANCE.md`](../ultrafast-mode/PROVENANCE.md), for this
crate; the categories are the latter's. The kernels themselves are those of
`ultrafast-mode/cuda` and `rust/cuda`, compiled from there, and none is copied here.

**No file was written from GPL-licensed source, and none was opened.**

| File | Category | Written from |
|---|---|---|
| `build.rs` | original, carried over | the environment of `cl.exe` as in `ultrafast-mode/build.rs`; the lists of the kernels of `rust/cuda`, read from their text, are original |
| `shim/cuda_runtime.h` | original | what the CUDA C++ Programming Guide says the words do; how `fminf`, `fmaxf` and the conversions treat zeros, NaN and overflow was measured on a card |
| `shim/lanes.h`, `shim/kernel.h`, `shim/uf.cpp` | original | the order of the sums is that of `ultrafast-mode/cuda/common.h` |
| `shim/simd.h`, `shim/twins.h`, `shim/flow_twins.h`, `shim/step_twins.h` | original | kernels of `ultrafast-mode/cuda` a row of lanes at once: the operations and their order are the source's; the instructions by Intel's Intrinsics Guide |
| `shim/own_math.h`, `shim/same_math.h` | original | Taylor series, the identities of the exponential, the logarithm and the arcsine, Halley's iteration, Hermite's recurrence for the derivatives of erf: textbook knowledge; the constants computed with mpmath |
| `shim/rust.cpp`, `shim/rust_runtime.h` | original | the words of the CUDA C++ Programming Guide that the kernels of `rust/cuda` use beside those of `cuda_runtime.h`; the order of a block's lanes is `shim/kernel.h`'s |
| `shim/more_math.h`, `shim/same_math_rust.h`, `shim/same_math_card.h` | original | as `own_math.h`: half-angle identities, Newton's and Halley's iteration, the Taylor series of erf about the points of a table; the constants computed with mpmath |
| `src/wholes.rs`, `shim/whole.h` | original | the statements of the kernels of `rust/cuda`, moved by a program and not written again; the order of the lanes' sums is that of `rust/cuda/solver.cu` and `cartesian_mg.cu` |
| `shim/cmg_twins.h` | original | kernels of `rust/cuda/cartesian_mg.cu` a row of cells at once: the operations and their order are the source's |
| `src/sources.rs` | original | FNV-1a |
| `src/lib.rs` | original | the names, signatures and structs of NVIDIA's CUDA Driver API reference and of `cuda.h` 13.3 |
| `src/kernels.rs`, `src/graph.rs`, `src/team.rs`, `src/check.rs` | original | - |
| `src/cores.rs` | original | Microsoft's documentation of CPU sets and of `GlobalMemoryStatusEx`; the files of Linux's /sys and /proc/meminfo |
