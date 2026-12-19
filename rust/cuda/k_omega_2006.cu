// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  k_omega_2006.cu - the three pieces of arithmetic that make Wilcox's 2006
  k-omega different from his 1988 form (src/models/k_omega.rs): the stress-
  limited eddy viscosity nu_t = k/omega_hat, the k/omega diffusivity ratio,
  and the omega equation's sources (the omega_hat production, the per-cell
  beta = beta_0 f_beta and the cross-diffusion term).

  Written from:
    Wilcox, "Formulation of the k-omega Turbulence Model Revisited",
      AIAA J. 46(11) (2008) 2823-2838, doi:10.2514/1.36541, and Wilcox,
      "Turbulence Modeling for CFD", 3rd ed., DCW Industries (2006), as
      SPEC-LIT 143.2 transcribes the NASA TMR page (cited, not read)
    Patankar, "Numerical Heat Transfer and Fluid Flow" (1980) section 4.2 -
      the S = S_u + S_p psi linearisation the sources feed
    ofgpu SPEC-LIT.md section 143.3, which states every expression below
  No GPL-licensed source was consulted.

  ------------------------------------------------------------------------
  Layout and sign convention
  ------------------------------------------------------------------------

  gradU[c] is row-major with (i,j) = dU_j/dx_i, as everywhere in this crate.
  chi is transpose-invariant (S is unchanged and Omega changes sign, three
  times), so this layout and the oracle's du_i/dx_j give the same sum.

  The equation is assembled as

      ddt(psi) + div(phi, psi) - laplacian(Gamma_eff, psi) + Sp*psi = Su

  so the destruction beta_0 f_beta omega^2 arrives as Sp = beta_0 f_beta omega
  (positive) and the production and the cross-diffusion as Su (non-negative).
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

#ifdef OFGPU_SINGLE
OFGPU_DEV ofscalar ofsqrt_(ofscalar a) { return sqrtf(a); }
OFGPU_DEV ofscalar ofabs_(ofscalar a) { return fabsf(a); }
#else
OFGPU_DEV ofscalar ofsqrt_(ofscalar a) { return sqrt(a); }
OFGPU_DEV ofscalar ofabs_(ofscalar a) { return fabs(a); }
#endif

//- P = 2 S:S - (2/3) tr^2, sstProductionByNut's arithmetic verbatim
//  (sst.cu), written out here so this unit compiles on its own.
OFGPU_DEV ofscalar kw06Production(const oftensor& g)
{
    const ofscalar tr = g.xx + g.yy + g.zz;

    const ofscalar dd =
          (g.xx + g.xx)*g.xx + (g.xy + g.yx)*g.xy + (g.xz + g.zx)*g.xz
        + (g.yx + g.xy)*g.yx + (g.yy + g.yy)*g.yy + (g.yz + g.zy)*g.yz
        + (g.zx + g.xz)*g.zx + (g.zy + g.yz)*g.zy + (g.zz + g.zz)*g.zz;

    return dd - ((ofscalar)2/(ofscalar)3)*tr*tr;
}

//- omega_hat = max(omega, C_lim sqrt(max(P, 0)/beta*)), SPEC-LIT (143.19).
OFGPU_DEV ofscalar kw06OmegaHat
(
    ofscalar w, ofscalar Pc, ofscalar betaStar, ofscalar cLim
)
{
    return ofmax_(w, cLim*ofsqrt_(Pc/betaStar));
}


// ==========================================================================
//  r = k/omega for the diffusivities, SPEC-LIT (143.22)
//
//  omega and not omega_hat (SPEC-LIT 143.2: "the diffusivities use k/omega,
//  not nu_t"). Used on the cells and, by a second launch, on the boundary
//  faces; a face with k = 0 (a wall) gives r = 0 so its diffusivity is nu.
//  The nutMax cap is SPEC-LIT 6.1's DESIGN cap, not a Wilcox feature.
// ==========================================================================

extern "C" __global__ void kw06Ratio
(
    ofscalar* __restrict__ r,
    const ofscalar* __restrict__ k,
    const ofscalar* __restrict__ w,
    ofscalar nutMax,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    const ofscalar kc = ofmax_(k[c], (ofscalar)0);
    const ofscalar wc = w[c];

    r[c] = (kc == (ofscalar)0)
        ? (ofscalar)0
        : ((wc > (ofscalar)0) ? ofmin_(kc/wc, nutMax) : nutMax);
}


// ==========================================================================
//  nu_t = k/omega_hat, SPEC-LIT (143.19)
//
//  With cLim = 0 and omega > 0 this is turbNutKOmega bit for bit.
// ==========================================================================

extern "C" __global__ void kw06Nut
(
    ofscalar* __restrict__ nut,
    const ofscalar* __restrict__ k,
    const ofscalar* __restrict__ w,
    const oftensor* __restrict__ gradU,
    ofscalar betaStar,
    ofscalar cLim,
    ofscalar nutMax,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    const ofscalar Pc = ofmax_(kw06Production(gradU[c]), (ofscalar)0);
    const ofscalar wh = kw06OmegaHat(w[c], Pc, betaStar, cLim);
    const ofscalar kc = ofmax_(k[c], (ofscalar)0);

    const ofscalar v = (wh > (ofscalar)0) ? kc/wh : nutMax;

    nut[c] = ofmin_(v, nutMax);
}


// ==========================================================================
//  The omega equation's sources, SPEC-LIT (143.20)-(143.21)
//
//      su = gamma (omega/omega_hat) Pc + (dot > 0 ? sigma_do/omega dot : 0)
//      sp = beta_0 f_beta omega
//
//  with Pc = max(P, 0), dot = grad k . grad omega, and
//
//      chi    = |O_ij O_jk Sh_ki| / (beta* omega)^3      (i, then j, then k)
//      f_beta = (1 + fBetaNum chi)/(1 + fBetaDen chi)
//
//  gamma (omega/omega_hat) Pc is gamma (omega/k) nu_t P with nu_t = k/omega_hat
//  (no division by k). fBetaNum = fBetaDen = 0 gives f_beta = 1 exactly.
// ==========================================================================

extern "C" __global__ void kw06OmegaSources
(
    ofscalar* __restrict__ su,
    ofscalar* __restrict__ sp,
    const ofscalar* __restrict__ w,
    const oftensor* __restrict__ gradU,
    const ofvec3* __restrict__ gradK,
    const ofvec3* __restrict__ gradW,
    ofscalar gamma,
    ofscalar beta0,
    ofscalar betaStar,
    ofscalar sigmaDo,
    ofscalar cLim,
    ofscalar fBetaNum,
    ofscalar fBetaDen,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    const oftensor t = gradU[c];
    const ofscalar wc = w[c];

    const ofscalar Pc = ofmax_(kw06Production(t), (ofscalar)0);
    const ofscalar wh = kw06OmegaHat(wc, Pc, betaStar, cLim);

    const ofscalar g[3][3] =
    {
        { t.xx, t.xy, t.xz },
        { t.yx, t.yy, t.yz },
        { t.zx, t.zy, t.zz }
    };
    const ofscalar tr = t.xx + t.yy + t.zz;

    ofscalar O[3][3];
    ofscalar Sh[3][3];
    #pragma unroll
    for (int i = 0; i < 3; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 3; ++j)
        {
            O[i][j] = (g[i][j] - g[j][i])/(ofscalar)2;
            Sh[i][j] = (g[i][j] + g[j][i])/(ofscalar)2;
        }
        Sh[i][i] -= tr/(ofscalar)2;
    }

    ofscalar sum = 0;
    #pragma unroll
    for (int i = 0; i < 3; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 3; ++j)
        {
            #pragma unroll
            for (int k = 0; k < 3; ++k)
            {
                sum += O[i][j]*O[j][k]*Sh[k][i];
            }
        }
    }

    const ofscalar bw = betaStar*wc;
    const ofscalar chi = ofabs_(sum)/(bw*bw*bw);
    const ofscalar fb =
        ((ofscalar)1 + fBetaNum*chi)/((ofscalar)1 + fBetaDen*chi);

    const ofvec3 gk = gradK[c];
    const ofvec3 gw = gradW[c];
    const ofscalar dot = gk.x*gw.x + gk.y*gw.y + gk.z*gw.z;

    su[c] = gamma*(wc/wh)*Pc
          + ((dot > (ofscalar)0) ? sigmaDo/wc*dot : (ofscalar)0);
    sp[c] = beta0*fb*wc;
}
