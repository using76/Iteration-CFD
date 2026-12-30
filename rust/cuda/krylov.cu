// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  krylov.cu - the kernels of a Krylov iteration that stand still once the
  solve has met its test (SPD-01b, SPEC-LIT section 113.6).

  Written from:
    ofgpu SPEC-LIT.md sections 8, 21, 113 and 141.13, this repository's own
  No GPL-licensed source was consulted.

  The kernels are those of solver.cu, precon.cu and cartesian_mg.cu, included
  here with a first line that returns when the stop word is set, so the host
  may launch past the end of a solve and look later: not a bit moves. The test
  that sets the word leaves the iteration beside it.

  The words are the module's own: one solve at a time on one stream.
\*---------------------------------------------------------------------------*/
#define OFGPU_STOP_GATE if (kryStop[0] != 0) return;
#define OFGPU_DONE_GATE if (kryStop[0] != 1) return;
#define OFGPU_STOP_SET(flag, iter) kryStop[1] = OFGPU_ITER(iter); kryStop[0] = 1
#define OFGPU_STOP_GONE(iter) kryStop[1] = OFGPU_ITER(iter); kryStop[0] = 3
#ifdef OFGPU_STEP_GRAPH
#define OFGPU_ITER(iter) ((iter) + kryPassed)
#endif
#include "ofgpu_device.cuh"

//- 0 running, 1 the test is met, 2 the matrix is not symmetric and has to be,
//  3 the residual is no number any more (OFGPU_SINGLE, SPEC-LIT 118.4); and the
//  iteration that said so.
__device__ oflabel kryStop[2];

#ifdef OFGPU_STEP_GRAPH
//- The iterations the loop of a graph has made before those it now makes
//  (SPEC-LIT 81.16).
__device__ oflabel kryPassed;
#endif

#include "solver.cu"
#include "precon.cu"
#include "cartesian_mg.cu"

//- A solve begins.
extern "C" __global__ void kryStart()
{
    if (OFGPU_TID != 0) return;
    kryStop[0] = 0;
    kryStop[1] = 0;
#ifdef OFGPU_STEP_GRAPH
    kryPassed = 0;
#endif
}

#ifdef OFGPU_STEP_GRAPH
//- Before a loop with `made` 0 and at the end of its body with `by`: whether
//  the body's `by` iterations are to be made once more. `room` is what
//  maxIter leaves the loop.
extern "C" __global__ void kryAgain(cudaGraphConditionalHandle loop, oflabel made, oflabel by, oflabel room)
{
    if (OFGPU_TID != 0) return;
    kryPassed += made;
    cudaGraphSetConditional(loop, kryStop[0] == 0 && kryPassed + by <= room ? 1u : 0u);
}
#endif

//- `SymmetryDefects::is_symmetric` on the two defects and their scales.
extern "C" __global__ void kryRefuse(const ofscalar* __restrict__ defects, ofscalar tolerance)
{
    if (OFGPU_TID != 0) return;
    for (int k = 0; k < 4; k += 2)
    {
        const ofscalar d = defects[k], scale = defects[k + 1];
        if (!(scale == (ofscalar)0 || d <= tolerance*scale)) kryStop[0] = 2;
    }
}

//- out[cmpt] = x of a solve that has stopped by itself, or of any when `last`.
extern "C" __global__ void kryAccept
(
    ofvec3* __restrict__ out,
    const ofscalar* __restrict__ x,
    oflabel cmpt,
    oflabel n,
    oflabel last
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n || kryStop[0] == 2 || (kryStop[0] == 0 && !last)) return;
    if (cmpt == 0) out[i].x = x[i];
    else if (cmpt == 1) out[i].y = x[i];
    else out[i].z = x[i];
}

//- What the host asks of a solve, in one block it copies once.
extern "C" __global__ void kryPack
(
    double* __restrict__ out,
    const ofscalar* __restrict__ initialRes,
    const ofscalar* __restrict__ finalRes,
    const ofscalar* __restrict__ normFactor,
    const ofscalar* __restrict__ defects,
    const double* __restrict__ more
)
{
    if (OFGPU_TID != 0) return;
    out[0] = kryStop[0];
    out[1] = kryStop[1];
    out[2] = initialRes[0];
    out[3] = finalRes[0];
    out[4] = normFactor[0];
    for (int k = 0; k < 4; k++) out[5 + k] = defects[k];
    for (int k = 0; k < 3; k++) out[9 + k] = more[k];
}
