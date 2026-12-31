// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// One unit of rust/cuda for the processor. build.rs compiles this once for each
// unit, precision and level of instructions, with UNIT the file, KERNELS the
// namespace, EXPORT the name of the table, and ROWS_OF and GLOBALS_OF the lists it
// read from the unit after the preprocessor; WHOLES_OF has the text of whole.h.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#define ON_THREAD __declspec(thread)
#else
#define __forceinline inline __attribute__((always_inline))
#define ON_THREAD __thread
#endif
// Shuffles a lane may come to: exactsum.cu has the most, 5 words of 10.
#define SHUFFLES 64
extern "C" { extern ON_THREAD unsigned long long ofgpuShuffled[SHUFFLES + 1][32]; }
#ifdef SHUFFLED_HERE // one for all the units
extern "C" { ON_THREAD unsigned long long ofgpuShuffled[SHUFFLES + 1][32]; }
#else

// A name of the shim's that the units use for their own.
#define lane laneNow
namespace KERNELS {
#include "cuda_runtime.h"
#undef lane
#include "rust_runtime.h"
#include UNIT
}
#define lane laneNow
#include "kernel.h"
#undef lane
#include "whole.h"
#ifdef TWINS_OF
#include TWINS_OF
#endif
namespace KERNELS {
#include WHOLES_OF
static const KernelRow ROWS[] = {
#include ROWS_OF
};
static const GlobalRow GLOBALS[] = {
#include GLOBALS_OF
    {nullptr, nullptr, 0},
};
}
extern "C" const KernelSet *EXPORT() {
    static const KernelSet set = {KERNELS::ROWS, sizeof KERNELS::ROWS / sizeof *KERNELS::ROWS, nullptr, 0, KERNELS::GLOBALS, sizeof KERNELS::GLOBALS / sizeof *KERNELS::GLOBALS - 1};
    return &set;
}
#endif
