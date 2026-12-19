// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  mixdiff.cu - mixture-averaged diffusion coefficients on the device
  (SPEC-LIT 133.17, T20-SPC-06a): the first Chapman-Enskog binary
  coefficient (133.43) with the Neufeld-Janzen-Aziz collision integral
  (133.42), the Hirschfelder-Curtiss mixture coefficient (133.44), and the
  face diffusivity of a per-cell laminar field.

  Written from:
    ofgpu SPEC-LIT.md section 133.17, which states every expression below;
      the device twin of `LennardJonesSet` in src/chem/transport.rs
    Neufeld, Janzen & Aziz (1972), DOI 10.1063/1.1678363 - the
      Omega(1,1)* fit; the paper was not read: its eight coefficients are
      read from FDS (NIST) Source/data.f90 at ecef8d4, as SPEC-LIT 133.17
      records
    Svehla, NASA TR R-132 (1962) - the Lennard-Jones constants the host
      uploads (none is spelled here)
  Informed by a review of Cantera 3.2.0 (BSD-3-Clause)
  src/transport/GasTransport.cpp and Foehncraft v2.1.0 (MIT)
  crates/foehncraft-flow/src/species.rs; no code was copied.
  No GPL-licensed source was consulted.

  ------------------------------------------------------------------------
  Layout
  ------------------------------------------------------------------------

  N members in GasMixture order: the N-1 solved, then the inert. `w[N]`
  (kg/mol) and `pair[3 (k N + j) + {0, 1, 2}]` = (sigma_kj in m, eps_kj in
  K, (3/16) sqrt(2 pi k_B^3 / m_kj) / pi) are `ofacc` and uploaded once.
  The solved members' Y are staged as `ofacc` in `yAcc[i stride + c]` by
  mdStageY, which also forms their sum in `ofscalar` in member order -
  spcAccumulate's sum - so the inert closes exactly as spcCloseInert
  closes it. Outputs: `D[k stride + c]` for every member, the inert's
  included, `lnWbar[c]`, `yInert[c]`, `status[c]`.

  Every coefficient is formed in `ofacc` and rounded once to `ofscalar`
  (update_density_mixture's rule), so the single build carries the f64
  host value to one rounding. One thread per entry, reading only its own
  entry: no atomics, bitwise reproducible. The two status reductions at
  the bottom use integer atomicMax/atomicMin, whose result does not depend
  on the order of the threads.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

//- The 200 K floor of SPEC-LIT 133.7 T1, `TRANSPORT_FLOOR_K` on the host.
#define MD_FLOOR_K 200.0
//- `status::OUTSIDE_TRANSPORT_RANGE` in src/chem/device.rs: T below the
//  floor or not finite. Every output of that entry is NaN.
#define MD_STATUS_BELOW_FLOOR 10


// ==========================================================================
//  (133.42)-(133.43): one binary coefficient, in ofacc
// ==========================================================================

OFGPU_DEV ofacc mdOmega11(ofacc ts)
{
    return 1.06036*pow(ts, -0.15610) + 0.19300*exp(-0.47635*ts)
         + 1.03587*exp(-1.52996*ts) + 1.76474*exp(-3.89411*ts);
}

//- D_kj = pref (T sqrt T) / (sigma^2 Omega(T/eps) p): the host's
//  `LennardJonesSet::binary_diffusion`, operation for operation.
OFGPU_DEV ofacc mdBinary(const ofacc* __restrict__ pr, ofacc t, ofacc p)
{
    const ofacc sigma = pr[0];
    return pr[2]*(t*sqrt(t))/(sigma*sigma*mdOmega11(t/pr[1])*p);
}


// ==========================================================================
//  Staging: the solved Y as ofacc, and their sum in ofscalar
// ==========================================================================

extern "C" __global__ void mdStageY
(
    ofacc* __restrict__ yAcc,
    ofscalar* __restrict__ sum,
    const ofscalar* __restrict__ y,
    oflabel first,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    const ofscalar v = y[c];
    yAcc[c] = (ofacc)v;
    sum[c] = (first ? (ofscalar)0 : sum[c]) + v;
}


// ==========================================================================
//  (133.44): every member's D_km, ln Wbar and the closed inert
// ==========================================================================

extern "C" __global__ void mdCoefficients
(
    ofscalar* __restrict__ D,
    ofscalar* __restrict__ lnWbar,
    ofscalar* __restrict__ yInert,
    int* __restrict__ status,
    const ofscalar* __restrict__ T,
    const ofacc* __restrict__ yAcc,
    const ofscalar* __restrict__ sum,
    const ofacc* __restrict__ w,
    const ofacc* __restrict__ pair,
    ofacc p0,
    oflabel N,
    oflabel stride,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    const ofacc t = (ofacc)T[c];
    if (!isfinite(t) || t < MD_FLOOR_K)
    {
        const ofscalar nan = (ofscalar)NAN;
        for (oflabel k = 0; k < N; ++k) D[k*stride + c] = nan;
        lnWbar[c] = nan;
        yInert[c] = nan;
        status[c] = MD_STATUS_BELOW_FLOOR;
        return;
    }

    // spcCloseInert's rule, on spcAccumulate's sum.
    ofscalar v = (ofscalar)1 - sum[c];
    if (v < (ofscalar)0) v = (ofscalar)0;
    if (v > (ofscalar)1) v = (ofscalar)1;
    yInert[c] = v;
    const ofacc yN = (ofacc)v;
    const oflabel last = N - 1;

    // Wbar = 1 / sum_i Y_i/W_i, every member in order.
    ofacc s = 0;
    for (oflabel i = 0; i < N; ++i)
    {
        const ofacc yi = i < last ? yAcc[i*stride + c] : yN;
        s += yi/w[i];
    }
    const ofacc wbar = 1/s;
    lnWbar[c] = (ofscalar)log(wbar);

    for (oflabel k = 0; k < N; ++k)
    {
        ofacc num = 0;
        for (oflabel j = 0; j < N; ++j)
        {
            if (j == k) continue;
            num += j < last ? yAcc[j*stride + c] : yN;
        }
        ofacc d;
        if (num == 0)
        {
            // The equal-trace limit at a pure member k.
            ofacc sw = 0, sinv = 0;
            for (oflabel j = 0; j < N; ++j)
            {
                if (j == k) continue;
                sw += w[j];
                sinv += 1/mdBinary(pair + 3*(k*N + j), t, p0);
            }
            d = sw/(w[k]*sinv);
        }
        else
        {
            ofacc den = 0;
            for (oflabel j = 0; j < N; ++j)
            {
                if (j == k) continue;
                const ofacc yj = j < last ? yAcc[j*stride + c] : yN;
                den += yj/(w[j]*mdBinary(pair + 3*(k*N + j), t, p0));
            }
            d = num/(wbar*den);
        }
        D[k*stride + c] = (ofscalar)d;
    }
    status[c] = 0;
}


// ==========================================================================
//  The status read: max over the entries, then the first entry with it
// ==========================================================================

extern "C" __global__ void mdStatusReset
(
    int* __restrict__ redMax,
    int* __restrict__ redFirst,
    oflabel n
)
{
    if (OFGPU_TID != 0) return;
    redMax[0] = 0;
    redFirst[0] = n;
}

extern "C" __global__ void mdStatusMax
(
    int* __restrict__ redMax,
    const int* __restrict__ status,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    const int s = status[c];
    if (s != 0) atomicMax(redMax, s);
}

extern "C" __global__ void mdStatusFirst
(
    int* __restrict__ redFirst,
    const int* __restrict__ status,
    int want,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    if (status[c] == want) atomicMin(redFirst, (int)c);
}


// ==========================================================================
//  The face diffusivity of a per-cell laminar field: turbulence.cu's
//  turbGammaInternal / turbGammaBoundary character for character, with nu
//  replaced by lam[owner], lam[neighbour] and lamB[i]. Filled with the
//  constant, it is the constant path bit for bit (SPEC-LIT 133.17, H1).
// ==========================================================================

extern "C" __global__ void mdGammaInternal
(
    ofscalar* __restrict__ gammaMagSf,
    const ofscalar* __restrict__ nut,
    const ofscalar* __restrict__ lam,
    const ofscalar* __restrict__ weights,
    const ofscalar* __restrict__ magSf,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    ofscalar rSigma,
    oflabel nInternalFaces
)
{
    const oflabel f = OFGPU_TID;
    if (f >= nInternalFaces) return;

    const ofscalar w = weights[f];
    const ofscalar gP = lam[owner[f]] + rSigma*nut[owner[f]];
    const ofscalar gN = lam[neighbour[f]] + rSigma*nut[neighbour[f]];

    gammaMagSf[f] = (w*gP + ((ofscalar)1 - w)*gN)*magSf[f];
}


extern "C" __global__ void mdGammaBoundary
(
    ofscalar* __restrict__ bGammaMagSf,
    const ofscalar* __restrict__ nutB,
    const ofscalar* __restrict__ lamB,
    const ofscalar* __restrict__ bMagSf,
    ofscalar rSigma,
    oflabel nBoundaryFaces
)
{
    const oflabel i = OFGPU_TID;
    if (i >= nBoundaryFaces) return;

    bGammaMagSf[i] = (lamB[i] + rSigma*nutB[i])*bMagSf[i];
}
