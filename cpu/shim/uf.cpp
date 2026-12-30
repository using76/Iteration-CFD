// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The kernels of ultrafast-mode for the processor. build.rs compiles this once
// for each variant and level of instructions, with KERNELS the namespace and
// EXPORT the name of the table.
#include <cstdint>
#include <utility>
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#define __forceinline inline __attribute__((always_inline))
#endif

namespace KERNELS {
#include "cuda_runtime.h"
#include "uf.cu"
}
#include "kernel.h"

namespace KERNELS {
static const KernelRow ROWS[] = {
    KERNEL(abiSizes, ONE_LANE), KERNEL(batchBegin, EACH_LANE), KERNEL(stepBegin, EACH_LANE), KERNEL(interfacePotential, EACH_LANE),
    KERNEL(cutWet, EACH_LANE), KERNEL(predictor, EACH_LANE), KERNEL(predictorNear, EACH_LANE), KERNEL(buoyancy, EACH_LANE),
    KERNEL(pressureSetup, LAST_FIRST), KERNEL(coarsen, EACH_LANE), KERNEL(coarsenDiagonal, EACH_LANE), KERNEL(down, EACH_LANE),
    KERNEL(restriction, EACH_LANE), KERNEL(up, EACH_LANE), KERNEL(upLast, EACH_LANE), KERNEL(upLastDot, LAST_FIRST), KERNEL(tail, ONE_LANE),
    KERNEL(cgDirection, LAST_FIRST), KERNEL(cgUpdate, LAST_FIRST), KERNEL(reduceParts, LAST_FIRST), KERNEL(project, EACH_LANE),
    KERNEL(courant, LAST_FIRST), KERNEL(cutFlux, EACH_LANE), KERNEL(liquidFlux, EACH_LANE), KERNEL(transport, EACH_LANE),
    KERNEL(transportHeat, EACH_LANE), KERNEL(transportNear, EACH_LANE), KERNEL(transportHeatNear, EACH_LANE), KERNEL(wallHeat, EACH_LANE),
    KERNEL(skinHeat, LAST_FIRST), KERNEL(skinBoil, LAST_FIRST), KERNEL(steamRises, EACH_LANE), KERNEL(skinGive, EACH_LANE),
    KERNEL(pairEnd, EACH_LANE), KERNEL(surfaceAge, ASK_FIRST), KERNEL(layerStart, EACH_LANE), KERNEL(layerStartEnd, EACH_LANE),
    KERNEL(surfaceHeat, EACH_LANE), KERNEL(exchangeHeat, LAST_FIRST), KERNEL(evaporate, LAST_FIRST), KERNEL(heatEnd, LAST_FIRST),
    KERNEL(bulkHeat, LAST_FIRST), KERNEL(tankSums, LAST_FIRST), KERNEL(stepEnd, LAST_FIRST), KERNEL(rimPlanes, EACH_LANE),
    KERNEL(continueSurface, EACH_LANE), KERNEL(loadPotential, EACH_LANE), KERNEL(loadFluid, LAST_FIRST), KERNEL(loadFaces, LAST_FIRST),
    KERNEL(loadPatches, LAST_FIRST), KERNEL(loadRow, LAST_FIRST), KERNEL(stage, EACH_LANE), KERNEL(planeTest, EACH_LANE),
    KERNEL(normalTest, EACH_LANE), KERNEL(surfaceTest, EACH_LANE), KERNEL(boilTest, EACH_LANE), KERNEL(lawTest, EACH_LANE),
};
}
extern "C" const KernelSet *EXPORT() {
    static const KernelSet set = {KERNELS::ROWS, sizeof KERNELS::ROWS / sizeof *KERNELS::ROWS, &KERNELS::G, sizeof(KERNELS::Globals)};
    return &set;
}
