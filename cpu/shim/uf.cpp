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
#include "step_twins.h"
// For the test of what stops it: one more sum than there is room for.
static void asksTooOften() {
    double v = 1.0;
    for (int n = 0; n <= MOST_ASKS; n++) v = blockReduce(v, (double *)nullptr, Add());
}
}

namespace KERNELS {
static const KernelRow ROWS[] = {
    KERNEL(abiSizes, ONE_LANE), KERNEL(batchBegin, EACH_LANE), KERNEL(stepBegin, EACH_LANE), KERNEL(interfacePotential, EACH_LANE),
    KERNEL(cutWet, EACH_LANE), KERNEL_AND(predictor, EACH_LANE, predictorTwin), KERNEL(predictorNear, EACH_LANE), KERNEL(buoyancy, EACH_LANE),
    KERNEL_AND(pressureSetup, LAST_FIRST, pressureSetupTwin), KERNEL(coarsen, EACH_LANE), KERNEL(coarsenDiagonal, EACH_LANE), KERNEL_AND(down, EACH_LANE, downTwin),
    KERNEL_AND(restriction, EACH_LANE, restrictionTwin), KERNEL_AND(up, EACH_LANE, upTwin), KERNEL_AND(upLast, EACH_LANE, upLastTwin), KERNEL_AND(upLastDot, LAST_FIRST, upLastDotTwin), KERNEL_AND(tail, ONE_LANE, tailTwin),
    KERNEL_AND(cgDirection, LAST_FIRST, cgDirectionTwin), KERNEL_AND(cgUpdate, LAST_FIRST, cgUpdateTwin), KERNEL(reduceParts, LAST_FIRST), KERNEL_AND(project, EACH_LANE, projectTwin),
    KERNEL_AND(courant, LAST_FIRST, courantTwin), KERNEL(cutFlux, EACH_LANE), KERNEL_AND(liquidFlux, EACH_LANE, liquidFluxTwin), KERNEL_AND(transport, EACH_LANE, (sweepTwin<false, transport>)),
    KERNEL_AND(transportHeat, EACH_LANE, (sweepTwin<true, transportHeat>)), KERNEL_AND(transportNear, EACH_LANE, (nearTwin<false, transportNear>)), KERNEL_AND(transportHeatNear, EACH_LANE, (nearTwin<true, transportHeatNear>)), KERNEL(wallHeat, EACH_LANE),
    KERNEL(skinHeat, LAST_FIRST), KERNEL(skinBoil, LAST_FIRST), KERNEL(steamRises, EACH_LANE), KERNEL(skinGive, EACH_LANE),
    KERNEL(pairEnd, EACH_LANE), KERNEL(surfaceAge, ASK_FIRST), KERNEL(layerStart, EACH_LANE), KERNEL(layerStartEnd, EACH_LANE),
    KERNEL(surfaceHeat, EACH_LANE), KERNEL(exchangeHeat, LAST_FIRST), KERNEL_AND(evaporate, LAST_FIRST, evaporateTwin), KERNEL(heatEnd, LAST_FIRST),
    KERNEL(bulkHeat, LAST_FIRST), KERNEL_AND(tankSums, LAST_FIRST, tankSumsTwin), KERNEL(stepEnd, LAST_FIRST), KERNEL(rimPlanes, EACH_LANE),
    KERNEL(continueSurface, EACH_LANE), KERNEL(loadPotential, EACH_LANE), KERNEL(loadFluid, LAST_FIRST), KERNEL(loadFaces, LAST_FIRST),
    KERNEL(loadPatches, LAST_FIRST), KERNEL(loadRow, LAST_FIRST), KERNEL(stage, EACH_LANE), KERNEL(planeTest, EACH_LANE),
    KERNEL(normalTest, EACH_LANE), KERNEL(surfaceTest, EACH_LANE), KERNEL(boilTest, EACH_LANE), KERNEL(lawTest, EACH_LANE), KERNEL(asksTooOften, LAST_FIRST),
};
}
extern "C" const KernelSet *EXPORT() {
    static const KernelSet set = {KERNELS::ROWS, sizeof KERNELS::ROWS / sizeof *KERNELS::ROWS, &KERNELS::G, sizeof(KERNELS::Globals)};
    return &set;
}
