// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  solver.cu - Krylov linear solvers, with every control scalar on the device.

  Written from:
    Saad, Iterative Methods for Sparse Linear Systems, 2nd ed. (2003):
      section 6.7   preconditioned conjugate gradient
      section 7.4.2 preconditioned BiCGStab
      chapter 10    incomplete factorisations
      section 12.4  multi-colour reordering (why there is no ILU here yet)
    van der Vorst, SIAM J. Sci. Stat. Comput. 13 (1992) 631-644  (BiCGStab)
    Hestenes & Stiefel, J. Res. Natl. Bur. Stand. 49 (1952) 409  (CG)
    ofgpu SPEC-LIT.md section 8; its section 8.4 residual normalisation is
      OUR OWN DESIGN and is marked as such where it is implemented.
  No GPL-licensed source was consulted.

  ---------------------------------------------------------------------------
  Two rules shape everything below.

  1. NO HOST ARITHMETIC ON SOLVER SCALARS. rho, alpha, omega, beta, the
     normalisation factor and the residuals are all ofscalar* pointing at
     device memory. The scalar updates are one-thread kernels that read and
     write those pointers; the vector updates dereference them on the device.
     Nothing in an iteration needs the host to know a number, which is what
     lets an entire timestep be captured as a CUDA graph.

  2. NO CUB. CUB is a host template library and this translation unit is
     compiled device-only, so the reductions are written out here: a warp
     shuffle, then one value per warp through shared memory, then a second
     kernel over the per-block partials. Both stages walk their input with a
     fixed grid stride, so for a given length the summation order is fixed and
     the answer is bitwise reproducible run to run. Every accumulator and
     every per-block partial is `ofacc` - double in BOTH builds (SPEC-LIT
     118.1) - so the f32 build's sums do not lose the terms a float tree
     loses: each term is widened before it is added, and the result is
     rounded once, when stage two stores it.

  Every division that can meet a zero denominator is guarded and yields zero
  rather than an infinity. That matters more here than anywhere else in the
  crate: in fixed-iteration mode nobody looks at the numbers until the solve
  is over, so a single NaN would silently poison the whole field.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

#ifndef OFGPU_STOP_GONE
#define OFGPU_STOP_GONE(iter)
#endif

//- Smallest denominator that is allowed to divide. Below it the quotient is
//  taken to be zero, which freezes the affected update instead of producing an
//  infinity. Set well above the denormal range of each precision.
#ifdef OFGPU_SINGLE
#define OFGPU_TINY 1e-30f
#else
#define OFGPU_TINY 1e-290
#endif

#define OFGPU_FULL_MASK 0xffffffffu

//- Absolute value written out rather than taken from <cmath>, so that this
//  file needs no host header and behaves the same in both precisions.
OFGPU_DEV ofscalar ofabs_(ofscalar a) { return a < (ofscalar)0 ? -a : a; }

//- num/den, or zero when den is too small to divide by. See the header note.
OFGPU_DEV ofscalar safeDiv_(ofscalar num, ofscalar den)
{
    return ofabs_(den) > (ofscalar)OFGPU_TINY ? num/den : (ofscalar)0;
}

//- The maximum of the reductions: `ofmax_`'s body on `ofacc` operands. It is
//  NOT an overload of `ofmax_` - in the f64 build `ofacc` and `ofscalar` are
//  the same type, so an overload would be a redefinition (SPEC-LIT 118.1).
OFGPU_DEV ofacc accMax_(ofacc a, ofacc b) { return a > b ? a : b; }


// ==========================================================================
//  1. Block reduction primitives
//
//  Both assume blockDim.x is a multiple of the warp size and no larger than
//  1024, which every launcher in src/solver.rs guarantees (it launches with
//  device::BLOCK == 256). Every thread of the block must reach these - there
//  is no early return before them anywhere in this file.
// ==========================================================================

OFGPU_DEV ofacc warpSum_(ofacc v)
{
    for (int off = 16; off > 0; off >>= 1)
    {
        v += __shfl_down_sync(OFGPU_FULL_MASK, v, off);
    }
    return v;
}

OFGPU_DEV ofacc warpMax_(ofacc v)
{
    for (int off = 16; off > 0; off >>= 1)
    {
        v = accMax_(v, __shfl_down_sync(OFGPU_FULL_MASK, v, off));
    }
    return v;
}

//- Sum over the whole block. Valid in thread 0 only.
OFGPU_DEV ofacc blockSum_(ofacc v)
{
    __shared__ ofacc warpAcc[32];

    const unsigned lane = threadIdx.x & 31u;
    const unsigned wid  = threadIdx.x >> 5;
    const unsigned nw   = (blockDim.x + 31u) >> 5;

    v = warpSum_(v);
    if (lane == 0) warpAcc[wid] = v;
    __syncthreads();

    // Only warp 0 finishes, and every lane of it participates so the full
    // shuffle mask is honest; lanes past the warp count contribute zero.
    v = (threadIdx.x < nw) ? warpAcc[threadIdx.x] : (ofacc)0;
    if (wid == 0) v = warpSum_(v);
    return v;
}

//- Maximum over the whole block. Valid in thread 0 only. The identity is 0
//  because every caller reduces a magnitude.
OFGPU_DEV ofacc blockMax_(ofacc v)
{
    __shared__ ofacc warpAcc[32];

    const unsigned lane = threadIdx.x & 31u;
    const unsigned wid  = threadIdx.x >> 5;
    const unsigned nw   = (blockDim.x + 31u) >> 5;

    v = warpMax_(v);
    if (lane == 0) warpAcc[wid] = v;
    __syncthreads();

    v = (threadIdx.x < nw) ? warpAcc[threadIdx.x] : (ofacc)0;
    if (wid == 0) v = warpMax_(v);
    return v;
}


// ==========================================================================
//  2. Reductions, stage one: n values -> one partial per block
//
//  Grid-stride so the number of partials is capped by the launcher rather
//  than growing with n; that keeps the stage-two buffer a fixed size and the
//  summation order a pure function of (n, gridDim). Each term is formed
//  exactly as today in ofscalar and widened to ofacc as it is added, and the
//  per-block partials are ofacc (SPEC-LIT 118.1).
// ==========================================================================

extern "C" __global__ void solSumStage1
(
    ofacc* __restrict__ partials,
    const ofscalar* __restrict__ x,
    oflabel n
)
{
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc acc = 0;
    for (oflabel i = (oflabel)OFGPU_TID; i < n; i += stride) acc += (ofacc)x[i];

    acc = blockSum_(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}


extern "C" __global__ void solSumMagStage1
(
    ofacc* __restrict__ partials,
    const ofscalar* __restrict__ x,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc acc = 0;
    for (oflabel i = (oflabel)OFGPU_TID; i < n; i += stride) acc += (ofacc)ofabs_(x[i]);

    acc = blockSum_(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}


extern "C" __global__ void solDotStage1
(
    ofacc* __restrict__ partials,
    const ofscalar* __restrict__ a,
    const ofscalar* __restrict__ b,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc acc = 0;
    for (oflabel i = (oflabel)OFGPU_TID; i < n; i += stride) acc += (ofacc)a[i]*(ofacc)b[i];

    acc = blockSum_(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}


//- (a,b) and (a,a) in one pass.
//
//  BiCGStab needs (t,s) and (t,t) at the same point, and they share the load
//  of t; fusing them saves a kernel launch and a re-read of the vector in
//  every single iteration.
extern "C" __global__ void solDot2Stage1
(
    ofacc* __restrict__ partialsAB,
    ofacc* __restrict__ partialsAA,
    const ofscalar* __restrict__ a,
    const ofscalar* __restrict__ b,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc ab = 0;
    ofacc aa = 0;
    for (oflabel i = (oflabel)OFGPU_TID; i < n; i += stride)
    {
        const ofacc ai = (ofacc)a[i];
        ab += ai*(ofacc)b[i];
        aa += ai*ai;
    }

    ab = blockSum_(ab);
    __syncthreads();          // the two reductions may share shared memory
    aa = blockSum_(aa);

    if (threadIdx.x == 0)
    {
        partialsAB[blockIdx.x] = ab;
        partialsAA[blockIdx.x] = aa;
    }
}


//- max|x|. A NaN counts as an infinity: the comparison in accMax_ would pass
//  over it, and a change that is no number would read as no change.
extern "C" __global__ void solMaxMagStage1
(
    ofacc* __restrict__ partials,
    const ofscalar* __restrict__ x,
    oflabel n
)
{
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc acc = 0;
    for (oflabel i = (oflabel)OFGPU_TID; i < n; i += stride) acc = accMax_(acc, x[i] == x[i] ? (ofacc)ofabs_(x[i]) : (ofacc)INFINITY);

    acc = blockMax_(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}


//- SPEC-LIT section 8.4, first stage: sum|A.psi - A.xRef| + sum|b - A.xRef|.
//
//  *DESIGN* - the normalisation is ours, not the literature-prescribed one.
//  Both sums are accumulated together because they share the load of A.xRef.
extern "C" __global__ void solNormFactorStage1
(
    ofacc* __restrict__ partials,
    const ofscalar* __restrict__ Apsi,
    const ofscalar* __restrict__ b,
    const ofscalar* __restrict__ AxRef,
    oflabel n
)
{
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc acc = 0;
    for (oflabel i = (oflabel)OFGPU_TID; i < n; i += stride)
    {
        const ofscalar ax = AxRef[i];
        acc += (ofacc)ofabs_(Apsi[i] - ax) + (ofacc)ofabs_(b[i] - ax);
    }

    acc = blockSum_(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}


// ==========================================================================
//  3. Reductions, stage two: the partials -> one DEVICE scalar
//
//  Launched with exactly one block, which walks the partials with a grid
//  stride, so any number of partials is handled by one launch and the result
//  never touches the host. The partials are ofacc and the stage-two
//  accumulator is ofacc (SPEC-LIT 118.1); thread 0 forms its stored value
//  ONCE in ofscalar and everything downstream of it reads that rounded value.
// ==========================================================================

//- out[0] = sum(partials) + offset.
//
//  offset carries the eps of SPEC-LIT section 8.4 when this finishes the
//  normalisation factor, and is zero everywhere else. It is a compile-time
//  constant of the method, not a solver scalar, so passing it by value costs
//  the host nothing.
extern "C" __global__ void solSumStage2
(
    ofscalar* __restrict__ out,
    const ofacc* __restrict__ partials,
    oflabel nParts,
    ofscalar offset
)
{
    ofacc acc = 0;
    for (oflabel i = (oflabel)threadIdx.x; i < nParts; i += (oflabel)blockDim.x)
    {
        acc += partials[i];
    }

    acc = blockSum_(acc);
    if (threadIdx.x == 0) out[0] = (ofscalar)(acc + (ofacc)offset);
}


extern "C" __global__ void solSum2Stage2
(
    ofscalar* __restrict__ outA,
    ofscalar* __restrict__ outB,
    const ofacc* __restrict__ partialsA,
    const ofacc* __restrict__ partialsB,
    oflabel nParts
)
{
    ofacc a = 0;
    ofacc b = 0;
    for (oflabel i = (oflabel)threadIdx.x; i < nParts; i += (oflabel)blockDim.x)
    {
        a += partialsA[i];
        b += partialsB[i];
    }

    a = blockSum_(a);
    __syncthreads();
    b = blockSum_(b);

    if (threadIdx.x == 0)
    {
        outA[0] = (ofscalar)a;
        outB[0] = (ofscalar)b;
    }
}


extern "C" __global__ void solMaxStage2
(
    ofscalar* __restrict__ out,
    const ofacc* __restrict__ partials,
    oflabel nParts
)
{
    ofacc acc = 0;
    for (oflabel i = (oflabel)threadIdx.x; i < nParts; i += (oflabel)blockDim.x)
    {
        acc = accMax_(acc, partials[i]);
    }

    acc = blockMax_(acc);
    if (threadIdx.x == 0) out[0] = (ofscalar)acc;
}


//- Is the matrix symmetric? First stage of the two maxima that answer it.
//
//  A symmetric LDU matrix has upper[f] == lower[f] on every internal face, so
//  the question is whether max|upper - lower| is round-off against the size of
//  the coefficients themselves. Both maxima are taken in one pass because they
//  read the same two arrays.
//
//  This exists because SPEC-LIT S8.2 restricts PCG to symmetric positive
//  definite systems, and S13.4's rule says a request the solver cannot honour
//  must fail loudly: a conjugate-gradient solve of an asymmetric matrix does
//  not converge slowly, it converges to the wrong thing or not at all.
extern "C" __global__ void solSymDefectStage1
(
    ofacc* __restrict__ partialsDefect,
    ofacc* __restrict__ partialsScale,
    const ofscalar* __restrict__ upper,
    const ofscalar* __restrict__ lower,
    oflabel n
)
{
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc defect = 0;
    ofacc scale = 0;
    for (oflabel i = (oflabel)OFGPU_TID; i < n; i += stride)
    {
        const ofscalar u = upper[i];
        const ofscalar l = lower[i];
        defect = accMax_(defect, (ofacc)ofabs_(u - l));
        scale = accMax_(scale, accMax_((ofacc)ofabs_(u), (ofacc)ofabs_(l)));
    }

    defect = blockMax_(defect);
    __syncthreads();
    scale = blockMax_(scale);

    if (threadIdx.x == 0)
    {
        partialsDefect[blockIdx.x] = defect;
        partialsScale[blockIdx.x] = scale;
    }
}


//- The COUPLED half of the same question - SPEC-LIT S48.3.
//
//  solSymDefectStage1 above compares upper against lower and NOTHING ELSE.
//  A boundary face whose bNbrCell names a real cell carries an off-diagonal
//  too - amul applies it as -boundaryCoeffs[bf]*psi[nbr] - and the two faces
//  of one couple are the two halves of the pair A(P,Q), A(Q,P). If they
//  differ the matrix is asymmetric, and before S48.3 the check said
//  "symmetric" anyway, so PCG and DIC - which this function exists to guard,
//  and which are defined only for symmetric systems - would have been chosen
//  for a matrix that has no symmetry at all.
//
//  Nothing in the tree makes them differ today: fvLapBoundary's coupled
//  branch writes both from one `coef`, and S47.2's interface kernel writes
//  both sides from one h_G and one |Sf| deliberately. The hazard is a future
//  one-sided term - a radiative interface flux (S47.10), a one-sided source,
//  an AMI weight - and closing it costs this one kernel.
//
//  An unpaired face contributes nothing: it is either uncoupled, or coupled
//  by a mesh that never recorded its pairing, and in neither case is there a
//  second coefficient to compare against.
extern "C" __global__ void solCoupledSymDefectStage1
(
    ofacc* __restrict__ partialsDefect,
    ofacc* __restrict__ partialsScale,
    const ofscalar* __restrict__ boundaryCoeffs,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bNbrFace,
    oflabel n
)
{
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc defect = 0;
    ofacc scale = 0;
    for (oflabel i = (oflabel)OFGPU_TID; i < n; i += stride)
    {
        if (bNbrCell[i] < 0) continue;

        const oflabel j = bNbrFace[i];
        if (j < 0 || j >= n) continue;

        const ofscalar a = boundaryCoeffs[i];
        const ofscalar b = boundaryCoeffs[j];
        defect = accMax_(defect, (ofacc)ofabs_(a - b));
        scale = accMax_(scale, accMax_((ofacc)ofabs_(a), (ofacc)ofabs_(b)));
    }

    defect = blockMax_(defect);
    __syncthreads();
    scale = blockMax_(scale);

    if (threadIdx.x == 0)
    {
        partialsDefect[blockIdx.x] = defect;
        partialsScale[blockIdx.x] = scale;
    }
}


//- Second stage of solSymDefectStage1: two maxima, one launch.
extern "C" __global__ void solMax2Stage2
(
    ofscalar* __restrict__ outA,
    ofscalar* __restrict__ outB,
    const ofacc* __restrict__ partialsA,
    const ofacc* __restrict__ partialsB,
    oflabel nParts
)
{
    ofacc a = 0;
    ofacc b = 0;
    for (oflabel i = (oflabel)threadIdx.x; i < nParts; i += (oflabel)blockDim.x)
    {
        a = accMax_(a, partialsA[i]);
        b = accMax_(b, partialsB[i]);
    }

    a = blockMax_(a);
    __syncthreads();
    b = blockMax_(b);

    if (threadIdx.x == 0)
    {
        outA[0] = (ofscalar)a;
        outB[0] = (ofscalar)b;
    }
}


// ==========================================================================
//  4. The matrix-vector product
// ==========================================================================

//- Apsi = A.psi, in the LDU form src/ldu.rs documents:
//
//      A(owner[f], neighbour[f]) = upper[f]
//      A(neighbour[f], owner[f]) = lower[f]
//
//  written as a GATHER over the merged row map: one thread per cell walking
//  its own faces. No atomics, no scatter, a fixed summation order per cell,
//  and therefore bitwise reproducible.
//
//  Coupled (cyclic) boundary faces stay in the matrix rather than folding into
//  the source, again as src/ldu.rs specifies, so the row picks up
//  -boundaryCoeffs[bf]*psi[nbr] for each of them. bNbrCell[bf] < 0 marks
//  every other kind of boundary face, whose contribution has already been
//  folded into diag and source before the solve.
//
//  SPEC-LIT S70. This is the product every PBiCGStab and PCG iteration calls,
//  and it is a SECOND implementation of the row sum - cuda/ldu.cu's lduAmul is
//  the first. Both walk rfOffset/rfFace/rfFlags, which order a row by the
//  GLOBAL face id, so a cut internal face - which becomes a boundary face on
//  both sides and would otherwise move from the end of one loop to the end of
//  another - keeps its place. Under the identity global map the merged list is
//  the two old lists concatenated, so the additions below are in exactly the
//  order they were and nothing moves.
extern "C" __global__ void solAmul
(
    ofscalar* __restrict__ Apsi,
    const ofscalar* __restrict__ psi,
    const ofscalar* __restrict__ diag,
    const ofscalar* __restrict__ upper,
    const ofscalar* __restrict__ lower,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ rfOffset,
    const oflabel* __restrict__ rfFace,
    const oflabel* __restrict__ rfFlags,
    const ofscalar* __restrict__ boundaryCoeffs,
    const oflabel* __restrict__ bNbrCell,
    oflabel nCells
)
{
    OFGPU_STOP_GATE
    const oflabel c = (oflabel)OFGPU_TID;
    if (c >= nCells) return;

    ofscalar acc = diag[c]*psi[c];

    for (oflabel j = rfOffset[c]; j < rfOffset[c + 1]; ++j)
    {
        const oflabel f = rfFace[j];
        if (f < 0) continue;                 // dropped by a corrupt mesh

        const oflabel fl = rfFlags[j];

        if (fl & OFGPU_RF_BOUNDARY)
        {
            const oflabel nc = bNbrCell[f];
            if (nc >= 0) acc -= boundaryCoeffs[f]*psi[nc];
        }
        else
        {
            acc += (fl & OFGPU_RF_OWNS) ? upper[f]*psi[neighbour[f]]
                                        : lower[f]*psi[owner[f]];
        }
    }

    Apsi[c] = acc;
}


// ==========================================================================
//  5. Elementwise vector work
// ==========================================================================

extern "C" __global__ void solCopy
(
    ofscalar* __restrict__ dst,
    const ofscalar* __restrict__ src,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    dst[i] = src[i];
}


//- out = a - b
extern "C" __global__ void solSub
(
    ofscalar* __restrict__ out,
    const ofscalar* __restrict__ a,
    const ofscalar* __restrict__ b,
    oflabel n
)
{
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    out[i] = a[i] - b[i];
}


//- dst[i] = value[0]*factor, for every i.
//
//  value is a device scalar; factor is 1/nCells, which the host is allowed to
//  know because it is a property of the mesh rather than of the solution.
extern "C" __global__ void solBroadcastScaled
(
    ofscalar* __restrict__ dst,
    const ofscalar* __restrict__ value,
    ofscalar factor,
    oflabel n
)
{
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    dst[i] = value[0]*factor;
}


//- v = psi outside [offset, offset+n), xRef[0]*factor inside it: the masked
//  reference vector of the region's own system (see src/solver.rs
//  device_norm_factor_ranged). With offset 0 and n == nCells this writes
//  exactly what solBroadcastScaled writes, which is what keeps the ranged
//  norm over the whole system bitwise equal to the global one.
extern "C" __global__ void solMaskedReference
(
    ofscalar* __restrict__ dst,
    const ofscalar* __restrict__ psi,
    const ofscalar* __restrict__ xRef,
    ofscalar factor,
    oflabel offset,
    oflabel n,
    oflabel nCells
)
{
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= nCells) return;
    dst[i] = (i >= offset && i < offset + n) ? xRef[0]*factor : psi[i];
}


// ---- preconditioners -----------------------------------------------------
//
//  Only two exist here: none, and Jacobi. An incomplete factorisation (Saad
//  chapter 10) would converge in fewer iterations, but its forward/back sweep
//  is sequential over the cells, and a naive parallel sweep computes a
//  DIFFERENT operator on every launch - one that depends on how the blocks
//  happened to interleave. Doing it properly needs the multi-colour
//  reordering of Saad section 12.4: colour the adjacency graph, then sweep one
//  colour at a time so that no two cells updated together depend on each
//  other. Until that reordering exists, src/solver.rs maps DIC and DILU onto
//  Jacobi: a slow preconditioner is better than a wrong one.

//- rDiag = 1/diag, computed once per solve.
extern "C" __global__ void solInvertDiag
(
    ofscalar* __restrict__ rDiag,
    const ofscalar* __restrict__ diag,
    oflabel n
)
{
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    const ofscalar d = diag[i];
    // A zero diagonal is a broken matrix, not something to divide by. Falling
    // back to 1 turns the preconditioner into the identity on that row, which
    // leaves the SOLVE correct and merely slower.
    rDiag[i] = ofabs_(d) > (ofscalar)OFGPU_TINY ? (ofscalar)1/d : (ofscalar)1;
}


//- Jacobi: M = diag(A), so y = M^-1 x is one multiply per cell.
extern "C" __global__ void solPrecondJacobi
(
    ofscalar* __restrict__ y,
    const ofscalar* __restrict__ x,
    const ofscalar* __restrict__ rDiag,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    y[i] = x[i]*rDiag[i];
}


// ---- BiCGStab vector updates (van der Vorst 1992; Saad section 7.4.2) -----
//
//  Every one of these dereferences its scalars on the DEVICE. None of the
//  numbers below is ever known to the host.

//- p = r + beta*(p - omega*v)
extern "C" __global__ void solPUpdate
(
    ofscalar* __restrict__ p,
    const ofscalar* __restrict__ r,
    const ofscalar* __restrict__ v,
    const ofscalar* __restrict__ beta,
    const ofscalar* __restrict__ omega,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    p[i] = r[i] + beta[0]*(p[i] - omega[0]*v[i]);
}


//- s = r - alpha*v
extern "C" __global__ void solSUpdate
(
    ofscalar* __restrict__ s,
    const ofscalar* __restrict__ r,
    const ofscalar* __restrict__ v,
    const ofscalar* __restrict__ alpha,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    s[i] = r[i] - alpha[0]*v[i];
}


//- psi += alpha*pHat + omega*sHat
extern "C" __global__ void solXUpdate
(
    ofscalar* __restrict__ psi,
    const ofscalar* __restrict__ pHat,
    const ofscalar* __restrict__ sHat,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ omega,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    psi[i] += alpha[0]*pHat[i] + omega[0]*sHat[i];
}


//- r = s - omega*t
extern "C" __global__ void solRUpdate
(
    ofscalar* __restrict__ r,
    const ofscalar* __restrict__ s,
    const ofscalar* __restrict__ t,
    const ofscalar* __restrict__ omega,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    r[i] = s[i] - omega[0]*t[i];
}


// ---- CG vector updates (Hestenes & Stiefel 1952; Saad section 6.7) --------

//- y += a*x, with a a device scalar
extern "C" __global__ void solAxpy
(
    ofscalar* __restrict__ y,
    const ofscalar* __restrict__ x,
    const ofscalar* __restrict__ a,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    y[i] += a[0]*x[i];
}


//- y -= a*x, with a a device scalar
extern "C" __global__ void solAxmy
(
    ofscalar* __restrict__ y,
    const ofscalar* __restrict__ x,
    const ofscalar* __restrict__ a,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    y[i] -= a[0]*x[i];
}


//- p = z + beta*p
extern "C" __global__ void solPUpdateCg
(
    ofscalar* __restrict__ p,
    const ofscalar* __restrict__ z,
    const ofscalar* __restrict__ beta,
    oflabel n
)
{
    OFGPU_STOP_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    p[i] = z[i] + beta[0]*p[i];
}


// ==========================================================================
//  6. The scalar updates
//
//  One thread each. They exist so that no iteration of either solver has to
//  tell the host a number: rho, alpha, omega and beta are read from device
//  memory, combined, and written straight back. The Krylov loops of
//  src/solver.rs no longer launch them per sweep: section 7 does the same
//  arithmetic in thread 0 of the reduction that feeds it (SPEC-LIT 113.1).
//  They stay for the setup of a solve, the test before the first sweep,
//  src/distsolve.rs, and as the reference the fused loop is tested against.
// ==========================================================================

extern "C" __global__ void solSetScalar(ofscalar* dst, ofscalar value)
{
    if (OFGPU_TID != 0) return;
    dst[0] = value;
}


extern "C" __global__ void solCopyScalar(ofscalar* dst, const ofscalar* src)
{
    if (OFGPU_TID != 0) return;
    dst[0] = src[0];
}


//- q = num/den, guarded. Both operands and the result are device scalars.
extern "C" __global__ void solDivideScalar
(
    ofscalar* __restrict__ q,
    const ofscalar* __restrict__ num,
    const ofscalar* __restrict__ den
)
{
    if (OFGPU_TID != 0) return;
    q[0] = safeDiv_(num[0], den[0]);
}


//- beta = (rho/rhoOld)*(alpha/omega), the BiCGStab recurrence coefficient.
//
//  Both quotients are guarded independently. A zero rhoOld or omega is the
//  classic BiCGStab breakdown; yielding zero freezes the search-direction
//  update instead of filling the field with NaN, and the residual test then
//  ends the solve at the next check.
extern "C" __global__ void solBetaBicg
(
    ofscalar* __restrict__ beta,
    const ofscalar* __restrict__ rho,
    const ofscalar* __restrict__ rhoOld,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ omega
)
{
    if (OFGPU_TID != 0) return;
    beta[0] = safeDiv_(rho[0], rhoOld[0])*safeDiv_(alpha[0], omega[0]);
}


//- The convergence flag, set on the device and never cleared here.
//
//  res and res0 are UNSCALED, i.e. sum|b - A.psi|; the normalisation of
//  SPEC-LIT section 8.4 is applied by multiplying the tolerance by the norm
//  factor rather than by dividing the residual, which is the same test with
//  one fewer division and no chance of dividing by a zero factor.
//
//  The flag is sticky: once set it stays set, so the host may sample it every
//  checkInterval iterations instead of every iteration and still never miss a
//  convergence. In krylov.cu setting it also stops the solve's kernels.
extern "C" __global__ void solConvergenceTest
(
    oflabel* __restrict__ flag,
    const ofscalar* __restrict__ res,
    const ofscalar* __restrict__ res0,
    const ofscalar* __restrict__ normFactor,
    ofscalar tolerance,
    ofscalar relTol,
    oflabel iter,
    oflabel minIter
)
{
    OFGPU_STOP_GATE
    if (OFGPU_TID != 0) return;
    if (OFGPU_ITER(iter) < minIter) return;

    const ofscalar r = res[0];

    bool done = r <= tolerance*normFactor[0];
    if (relTol > (ofscalar)0) done = done || (r <= relTol*res0[0]);

    // `inf <= tolerance*inf` is no convergence.
    if (done && isfinite(normFactor[0])) { OFGPU_STOP_SET(flag, iter); }
}


//- Pack the three reported numbers into one contiguous triple.
//
//  Purely so that a solve that wants to log its residuals costs ONE
//  device-to-host copy instead of three. Nothing in the iteration calls this.
extern "C" __global__ void solPackReport
(
    ofscalar* __restrict__ out3,
    const ofscalar* __restrict__ initialRes,
    const ofscalar* __restrict__ finalRes,
    const ofscalar* __restrict__ normFactor
)
{
    if (OFGPU_TID != 0) return;
    out3[0] = initialRes[0];
    out3[1] = finalRes[0];
    out3[2] = normFactor[0];
}


// ==========================================================================
//  7. Stage two, fused with the scalar update it feeds (SPEC-LIT 113.1)
//
//  Each kernel is solSumStage2 (or solSum2Stage2) with its body unchanged,
//  and then, in thread 0, the arithmetic of the one-thread kernel of
//  section 6 that the Krylov loop used to launch next: the same loads, the
//  same IEEE operations in the same order. The sum is used from the
//  register it was stored from, which holds exactly the stored value.
//  offset stays a runtime argument, as in solSumStage2: acc + 0 turns a -0
//  sum into +0, and a folded constant need not. The stage-two accumulator
//  and the partials it reads are ofacc (SPEC-LIT 118.1); thread 0 rounds its
//  stored value ONCE to ofscalar and EVERYTHING after that line operates on
//  the rounded value, which is what keeps this section's loops the unfused
//  ones bit for bit in both builds.
// ==========================================================================

//- out = sum(partials) + offset ; q = safeDiv(num, out)
extern "C" __global__ void solSumStage2Divide
(
    ofscalar* __restrict__ out,
    ofscalar* __restrict__ q,
    const ofscalar* __restrict__ num,
    const ofacc* __restrict__ partials,
    oflabel nParts,
    ofscalar offset
)
{
    ofacc acc = 0;
    for (oflabel i = (oflabel)threadIdx.x; i < nParts; i += (oflabel)blockDim.x)
    {
        acc += partials[i];
    }

    acc = blockSum_(acc);
    if (threadIdx.x == 0)
    {
        const ofscalar d = (ofscalar)(acc + (ofacc)offset);
        out[0] = d;
        q[0] = safeDiv_(num[0], d);
    }
}


//- rho = sum(partials) + offset ;
//  beta = safeDiv(rho, rhoOld)*safeDiv(alpha, omega) ; rhoOld = rho
//
//  solBetaBicg, and the end-of-sweep rhoOld = rho copy, which moves here
//  because nothing reads rhoOld between the two points.
extern "C" __global__ void solSumStage2Beta
(
    ofscalar* __restrict__ rho,
    ofscalar* __restrict__ beta,
    ofscalar* __restrict__ rhoOld,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ omega,
    const ofacc* __restrict__ partials,
    oflabel nParts,
    ofscalar offset
)
{
    ofacc acc = 0;
    for (oflabel i = (oflabel)threadIdx.x; i < nParts; i += (oflabel)blockDim.x)
    {
        acc += partials[i];
    }

    acc = blockSum_(acc);
    if (threadIdx.x == 0)
    {
        const ofscalar r = (ofscalar)(acc + (ofacc)offset);
        rho[0] = r;
        beta[0] = safeDiv_(r, rhoOld[0])*safeDiv_(alpha[0], omega[0]);
        rhoOld[0] = r;
    }
}


//- out = sum(partials) + offset ; q = safeDiv(out, prev) ; prev = out
//
//  PCG's beta = rho'/rho followed by rho = rho'.
extern "C" __global__ void solSumStage2Ratio
(
    ofscalar* __restrict__ out,
    ofscalar* __restrict__ q,
    ofscalar* __restrict__ prev,
    const ofacc* __restrict__ partials,
    oflabel nParts,
    ofscalar offset
)
{
    ofacc acc = 0;
    for (oflabel i = (oflabel)threadIdx.x; i < nParts; i += (oflabel)blockDim.x)
    {
        acc += partials[i];
    }

    acc = blockSum_(acc);
    if (threadIdx.x == 0)
    {
        const ofscalar v = (ofscalar)(acc + (ofacc)offset);
        out[0] = v;
        q[0] = safeDiv_(v, prev[0]);
        prev[0] = v;
    }
}


//- outA = sum(partialsA), outB = sum(partialsB) ; q = safeDiv(outA, outB)
extern "C" __global__ void solSum2Stage2Divide
(
    ofscalar* __restrict__ outA,
    ofscalar* __restrict__ outB,
    ofscalar* __restrict__ q,
    const ofacc* __restrict__ partialsA,
    const ofacc* __restrict__ partialsB,
    oflabel nParts
)
{
    ofacc a = 0;
    ofacc b = 0;
    for (oflabel i = (oflabel)threadIdx.x; i < nParts; i += (oflabel)blockDim.x)
    {
        a += partialsA[i];
        b += partialsB[i];
    }

    a = blockSum_(a);
    __syncthreads();
    b = blockSum_(b);

    if (threadIdx.x == 0)
    {
        const ofscalar sa = (ofscalar)a, sb = (ofscalar)b;
        outA[0] = sa;
        outB[0] = sb;
        q[0] = safeDiv_(sa, sb);
    }
}


//- res = sum(partials) + offset, then solConvergenceTest's test on it.
//
//  The flag is sticky exactly as in solConvergenceTest: set to 1 once the
//  test is met, never cleared here.
extern "C" __global__ void solSumStage2Converged
(
    ofscalar* __restrict__ res,
    oflabel* __restrict__ flag,
    const ofacc* __restrict__ partials,
    oflabel nParts,
    ofscalar offset,
    const ofscalar* __restrict__ res0,
    const ofscalar* __restrict__ normFactor,
    ofscalar tolerance,
    ofscalar relTol,
    oflabel iter,
    oflabel minIter
)
{
    OFGPU_STOP_GATE
    ofacc acc = 0;
    for (oflabel i = (oflabel)threadIdx.x; i < nParts; i += (oflabel)blockDim.x)
    {
        acc += partials[i];
    }

    acc = blockSum_(acc);
    if (threadIdx.x == 0)
    {
        const ofscalar r = (ofscalar)(acc + (ofacc)offset);
        res[0] = r;
        if (OFGPU_ITER(iter) >= minIter)
        {
            bool done = r <= tolerance*normFactor[0];
            if (relTol > (ofscalar)0) done = done || (r <= relTol*res0[0]);
            if (done && isfinite(normFactor[0])) { OFGPU_STOP_SET(flag, iter); }
        }
#ifdef OFGPU_SINGLE
        // The sum is a double: no finite float residual makes it overflow, and
        // no iteration brings one back that is gone.
        if (!isfinite(acc)) { OFGPU_STOP_GONE(iter); }
#endif
    }
}


// ==========================================================================
//  8. The f32 build's widening copy (SPEC-LIT 118.1)
// ==========================================================================

#ifdef OFGPU_SINGLE
//- The f32 build's copy of one stage-two result into a gathered `ofacc`
//  array - src/exactsum.rs `gather_scalar_slot`, the `ncclAllGather` stand-in
//  of SPEC-LIT section 72. A `memcpy_dtod` moves bytes and cannot widen a
//  float to a double, and the gathered stage two must add in ofacc, so the
//  copy widens instead. Exact, because every float is a double. f32 only: in
//  the f64 build ofacc IS ofscalar and the byte copy is kept, and this
//  function does not exist in the cubin at all.
extern "C" __global__ void solWidenToAcc(ofacc* __restrict__ dst, const ofscalar* __restrict__ src, oflabel at)
{
    if (OFGPU_TID != 0) return;
    dst[at] = (ofacc)src[0];
}
#endif


// ==========================================================================
//  9. Mixed-precision iterative refinement - SPEC-LIT 118.4 (F32-06)
//
//  A float Krylov solve stops at the float floor: its recurrence and its
//  section 8.4 residual are float vectors, so a tolerance below about
//  kappa*u32 is never met. These kernels wrap the UNCHANGED float method:
//  the solution and the residual are carried in double and the float solver
//  computes only a scaled correction. f32 only - in the f64 build nothing
//  below exists and the cubin does not change by a byte.
// ==========================================================================

#ifdef OFGPU_SINGLE

//- |a| for double, written out the way ofabs_ is for ofscalar, so this file
//  still needs no host header.
OFGPU_DEV double fabs64_(double a) { return a < 0.0 ? -a : a; }

//- solAmul's row loop (section 4) with every coefficient widened to double
//  and the product accumulated in double: this is (A.x)_c of SPEC-LIT
//  118.4.3 for the DOUBLE solution x^k. The same gather over the same merged
//  row map in the same order, so it is solAmul's row sum in double exactly.
OFGPU_DEV double amul64Row_
(
    oflabel c,
    const double* __restrict__ x,
    const ofscalar* __restrict__ diag,
    const ofscalar* __restrict__ upper,
    const ofscalar* __restrict__ lower,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ rfOffset,
    const oflabel* __restrict__ rfFace,
    const oflabel* __restrict__ rfFlags,
    const ofscalar* __restrict__ boundaryCoeffs,
    const oflabel* __restrict__ bNbrCell
)
{
    double acc = (double)diag[c] * x[c];

    for (oflabel j = rfOffset[c]; j < rfOffset[c + 1]; ++j)
    {
        const oflabel f = rfFace[j];
        if (f < 0) continue;                 // dropped by a corrupt mesh

        const oflabel fl = rfFlags[j];

        if (fl & OFGPU_RF_BOUNDARY)
        {
            const oflabel nc = bNbrCell[f];
            if (nc >= 0) acc -= (double)boundaryCoeffs[f] * x[nc];
        }
        else
        {
            acc += (fl & OFGPU_RF_OWNS) ? (double)upper[f] * x[neighbour[f]]
                                        : (double)lower[f] * x[owner[f]];
        }
    }

    return acc;
}

//- The same row applied to the CONSTANT field `xr`: (A.(x_ref*1))_c of
//  118.4.2. Written out rather than reusing amul64Row_ with a materialised
//  constant vector, so the launch needs no extra buffer; every term is the
//  same (double)coef * xr the row loop would form.
OFGPU_DEV double amul64ConstRow_
(
    oflabel c,
    double xr,
    const ofscalar* __restrict__ diag,
    const ofscalar* __restrict__ upper,
    const ofscalar* __restrict__ lower,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ rfOffset,
    const oflabel* __restrict__ rfFace,
    const oflabel* __restrict__ rfFlags,
    const ofscalar* __restrict__ boundaryCoeffs,
    const oflabel* __restrict__ bNbrCell
)
{
    double acc = (double)diag[c] * xr;

    for (oflabel j = rfOffset[c]; j < rfOffset[c + 1]; ++j)
    {
        const oflabel f = rfFace[j];
        if (f < 0) continue;

        const oflabel fl = rfFlags[j];

        if (fl & OFGPU_RF_BOUNDARY)
        {
            const oflabel nc = bNbrCell[f];
            if (nc >= 0) acc -= (double)boundaryCoeffs[f] * xr;
        }
        else
        {
            acc += (fl & OFGPU_RF_OWNS) ? (double)upper[f] * xr
                                        : (double)lower[f] * xr;
        }
    }

    return acc;
}


//- (118.4.1) x^0 = fl64(psi). Exact: every float is a double.
extern "C" __global__ void solWiden
(
    double* __restrict__ dst,
    const ofscalar* __restrict__ src,
    oflabel n
)
{
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    dst[i] = (double)src[i];
}


//- (118.4.9) psi = fl32(x^final): one rounding of each entry, which no
//  float field can avoid.
extern "C" __global__ void solNarrow
(
    ofscalar* __restrict__ dst,
    const double* __restrict__ src,
    oflabel n
)
{
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    dst[i] = (ofscalar)src[i];
}


//- (118.4.2) x_ref, and every R_k through its stage-two: the grid-strided
//  sum of a DOUBLE vector, the shape of solSumStage1. Every thread reaches
//  blockSum_ - there is no early return before it.
extern "C" __global__ void solSum64Stage1
(
    ofacc* __restrict__ partials,
    const double* __restrict__ x,
    oflabel n
)
{
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc acc = 0;
    for (oflabel i = (oflabel)OFGPU_TID; i < n; i += stride) acc += x[i];

    acc = blockSum_(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}


//- (118.4.2) the section 8.4 normalisation formed ONCE, in double, at the
//  starting field: N = sum|A.x - A.(x_ref*1)| + sum|b - A.(x_ref*1)|. x_ref
//  arrives as its device sum and 1/n; eps64 (f64::MIN_POSITIVE) is the
//  stage-two offset, the same place section 8.4's eps takes in the float
//  factor. Stage one; solSumStage2To64 finishes it. Every thread reaches
//  blockSum_.
extern "C" __global__ void solNormFactor64Stage1
(
    ofacc* __restrict__ partials,
    const double* __restrict__ x,
    const double* __restrict__ sumX,
    double invN,
    const ofscalar* __restrict__ b,
    const ofscalar* __restrict__ diag,
    const ofscalar* __restrict__ upper,
    const ofscalar* __restrict__ lower,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ rfOffset,
    const oflabel* __restrict__ rfFace,
    const oflabel* __restrict__ rfFlags,
    const ofscalar* __restrict__ boundaryCoeffs,
    const oflabel* __restrict__ bNbrCell,
    oflabel nCells
)
{
    const double xr = sumX[0] * invN;
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc acc = 0;
    for (oflabel c = (oflabel)OFGPU_TID; c < nCells; c += stride)
    {
        const double ax = amul64Row_(c, x, diag, upper, lower, owner,
                                     neighbour, rfOffset, rfFace, rfFlags,
                                     boundaryCoeffs, bNbrCell);
        const double axr = amul64ConstRow_(c, xr, diag, upper, lower, owner,
                                           neighbour, rfOffset, rfFace,
                                           rfFlags, boundaryCoeffs, bNbrCell);
        acc += fabs64_(ax - axr) + fabs64_((double)b[c] - axr);
    }

    acc = blockSum_(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}


//- (118.4.3) stage one of R_k = sum_i |r_i|, r = b - A.x: the double rows of
//  the residual, one gather per row, summed in ofacc. Stage one;
//  solSumStage2To64 finishes it. Every thread reaches blockSum_.
extern "C" __global__ void solResidual64Stage1
(
    ofacc* __restrict__ partials,
    const ofscalar* __restrict__ b,
    const double* __restrict__ x,
    const ofscalar* __restrict__ diag,
    const ofscalar* __restrict__ upper,
    const ofscalar* __restrict__ lower,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ rfOffset,
    const oflabel* __restrict__ rfFace,
    const oflabel* __restrict__ rfFlags,
    const ofscalar* __restrict__ boundaryCoeffs,
    const oflabel* __restrict__ bNbrCell,
    oflabel nCells
)
{
    const oflabel stride = (oflabel)(blockDim.x*gridDim.x);
    ofacc acc = 0;
    for (oflabel c = (oflabel)OFGPU_TID; c < nCells; c += stride)
    {
        const double ax = amul64Row_(c, x, diag, upper, lower, owner,
                                     neighbour, rfOffset, rfFace, rfFlags,
                                     boundaryCoeffs, bNbrCell);
        acc += fabs64_((double)b[c] - ax);
    }

    acc = blockSum_(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}


//- (118.4.5) btilde = fl32(r . (1/R_k)): the correction's right-hand side,
//  scaled to unit 1-norm IN DOUBLE before the single rounding, so a residual
//  far below float's normal range neither underflows nor meets OFGPU_TINY.
//  One thread per cell, like the elementwise kernels.
extern "C" __global__ void solResidual64Scaled
(
    ofscalar* __restrict__ out,
    const ofscalar* __restrict__ b,
    const double* __restrict__ x,
    const ofscalar* __restrict__ diag,
    const ofscalar* __restrict__ upper,
    const ofscalar* __restrict__ lower,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ rfOffset,
    const oflabel* __restrict__ rfFace,
    const oflabel* __restrict__ rfFlags,
    const ofscalar* __restrict__ boundaryCoeffs,
    const oflabel* __restrict__ bNbrCell,
    double invSigma,
    oflabel nCells
)
{
    const oflabel c = (oflabel)OFGPU_TID;
    if (c >= nCells) return;

    const double ax = amul64Row_(c, x, diag, upper, lower, owner,
                                 neighbour, rfOffset, rfFace, rfFlags,
                                 boundaryCoeffs, bNbrCell);
    out[c] = (ofscalar)(((double)b[c] - ax) * invSigma);
}


//- (118.4.7) of a solve that keeps x^k until R_{k+1} is known to be a number.
extern "C" __global__ void solCorrect64
(
    double* __restrict__ out,
    const double* __restrict__ x,
    const ofscalar* __restrict__ d,
    double sigma,
    oflabel n
)
{
    OFGPU_DONE_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    out[i] = x[i] + sigma * (double)d[i];
}


//- (118.4.7) x^{k+1} = x^k + R_k . fl64(d). Exact widening of the float
//  correction, then the scaled accumulate in double.
extern "C" __global__ void solAxpyWiden
(
    double* __restrict__ x,
    const ofscalar* __restrict__ d,
    double sigma,
    oflabel n
)
{
    OFGPU_DONE_GATE
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    x[i] += sigma * (double)d[i];
}


//- Stage two of every refinement reduction, in DOUBLE: solSumStage2's body
//  with the stored value kept in double instead of rounded to ofscalar.
//  offset carries eps64 for the normalisation factor and is zero everywhere
//  else, exactly as in solSumStage2.
extern "C" __global__ void solSumStage2To64
(
    double* __restrict__ out,
    const ofacc* __restrict__ partials,
    oflabel nParts,
    double offset
)
{
    ofacc acc = 0;
    for (oflabel i = (oflabel)threadIdx.x; i < nParts; i += (oflabel)blockDim.x)
    {
        acc += partials[i];
    }

    acc = blockSum_(acc);
    if (threadIdx.x == 0) out[0] = acc + offset;
}


//- (118.12.1) A double carried through a FLOAT halo exchange as three
//  floats: hi = fl32(x), mid = fl32(x - hi), lo = fl32(x - hi - mid). Both
//  subtractions are exact in double (the remainder of a round-to-nearest
//  holds the low bits of x and nothing else), and lo is exact whenever
//  ulp64(x) >= 2^-149, i.e. for 2^-97 <= |x| < 2^128, and for x = 0. No FTZ:
//  this build has no --use_fast_math, so a subnormal lo is kept.
extern "C" __global__ void solSplit3
(
    ofscalar* __restrict__ hi,
    ofscalar* __restrict__ mid,
    ofscalar* __restrict__ lo,
    const double* __restrict__ x,
    oflabel n
)
{
    const oflabel i = (oflabel)OFGPU_TID;
    if (i >= n) return;
    const double v = x[i];
    const ofscalar h = (ofscalar)v;
    const double e1 = v - (double)h;
    const ofscalar m = (ofscalar)e1;
    const double e2 = e1 - (double)m;
    hi[i] = h;
    mid[i] = m;
    lo[i] = (ofscalar)e2;
}


//- (118.12.2) x = (hi + mid) + lo on the cells [begin, end) - the halo the
//  exchange has just filled. hi + mid = x - e2 is representable, so both
//  sums are exact and x comes back to the bit within (118.12.1)'s range.
extern "C" __global__ void solJoin3
(
    double* __restrict__ x,
    const ofscalar* __restrict__ hi,
    const ofscalar* __restrict__ mid,
    const ofscalar* __restrict__ lo,
    oflabel begin,
    oflabel end
)
{
    const oflabel i = begin + (oflabel)OFGPU_TID;
    if (i >= end) return;
    x[i] = ((double)hi[i] + (double)mid[i]) + (double)lo[i];
}

//- (139.10, PAR-14 run 2) The per-cell residual terms `|b - A.x|` of
//  (118.4.3), materialised in double so exactsum.cu's accumulator can take
//  them: solResidual64Stage1's own expression, one thread per cell, over the
//  part's OWNED cells only - a halo cell's row is its owner's, and summing
//  it twice would make the world sum depend on the cut.
extern "C" __global__ void solResidual64Terms
(
    double* __restrict__ out,
    const ofscalar* __restrict__ b,
    const double* __restrict__ x,
    const ofscalar* __restrict__ diag,
    const ofscalar* __restrict__ upper,
    const ofscalar* __restrict__ lower,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ rfOffset,
    const oflabel* __restrict__ rfFace,
    const oflabel* __restrict__ rfFlags,
    const ofscalar* __restrict__ boundaryCoeffs,
    const oflabel* __restrict__ bNbrCell,
    oflabel nCells
)
{
    const oflabel c = (oflabel)OFGPU_TID;
    if (c >= nCells) return;

    const double ax = amul64Row_(c, x, diag, upper, lower, owner, neighbour,
                                 rfOffset, rfFace, rfFlags, boundaryCoeffs,
                                 bNbrCell);
    out[c] = fabs64_((double)b[c] - ax);
}


//- (139.10, PAR-14 run 2) The per-cell section 8.4 terms
//  `|A.x - A.x_ref| + |b - A.x_ref|` of (118.4.2), materialised in double:
//  solNormFactor64Stage1's own expression, one thread per cell, over the
//  part's OWNED cells only, for the same reason.
extern "C" __global__ void solNormFactor64Terms
(
    double* __restrict__ out,
    const double* __restrict__ x,
    const double* __restrict__ sumX,
    double invN,
    const ofscalar* __restrict__ b,
    const ofscalar* __restrict__ diag,
    const ofscalar* __restrict__ upper,
    const ofscalar* __restrict__ lower,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ rfOffset,
    const oflabel* __restrict__ rfFace,
    const oflabel* __restrict__ rfFlags,
    const ofscalar* __restrict__ boundaryCoeffs,
    const oflabel* __restrict__ bNbrCell,
    oflabel nCells
)
{
    const double xr = sumX[0] * invN;
    const oflabel c = (oflabel)OFGPU_TID;
    if (c >= nCells) return;

    const double ax = amul64Row_(c, x, diag, upper, lower, owner, neighbour,
                                 rfOffset, rfFace, rfFlags, boundaryCoeffs,
                                 bNbrCell);
    const double axr = amul64ConstRow_(c, xr, diag, upper, lower, owner,
                                       neighbour, rfOffset, rfFace, rfFlags,
                                       boundaryCoeffs, bNbrCell);
    out[c] = fabs64_(ax - axr) + fabs64_((double)b[c] - axr);
}

#endif  // OFGPU_SINGLE
