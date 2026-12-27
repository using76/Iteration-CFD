// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  vof_phase_change.cu - cavitation in the two-phase mixture of src/vof.rs
  (T20-VOF-05): the mass-transfer coefficients of three models, the source
  they put into the alpha sub-cycle, the dilatation Courant number, and the
  continuity measure with the dilatation taken out. A unit of its own, so
  cuda/vof.cu - and with it every existing VOF kernel's SASS - is untouched
  by construction, and a run without phase change never loads it.
  T20-VOF-06 appends one kernel, vofPcLee: Lee's thermal model through the
  same interface, driven by the energy equation's temperature.

  Written from:
    R. F. Kunz, D. A. Boger, D. R. Stinebring, T. S. Chyczewski, J. W.
      Lindau, H. J. Gibeling, S. Venkateswaran, T. R. Govindan, Computers &
      Fluids 29 (2000) 849-875 (cited, not read)
    C. L. Merkle, J. Feng, P. E. O. Buelow, 3rd Int. Symp. on Cavitation
      (CAV1998), Grenoble (1998) (cited, not read)
    G. H. Schnerr, J. Sauer, 4th Int. Conf. on Multiphase Flow (ICMF-2001),
      New Orleans (2001) (cited, not read)
    I. Senocak, W. Shyy, Int. J. Numer. Meth. Fluids 44 (2004) 975-995 - the
      comparison whose forms the Kunz and Merkle coefficients follow (cited,
      not read)
    Lord Rayleigh, Phil. Mag. 34 (1917) 94-98 - the inertial growth rate
      (cited, not read)
    S. V. Patankar, "Numerical Heat Transfer and Fluid Flow" (1980) section
      4.2 - the pointwise-implicit split of a linear source
    W. H. Lee, "A pressure iteration scheme for two-phase flow modeling",
      in T. N. Veziroglu (ed.), Multiphase Transport: Fundamentals, Reactor
      Safety, Applications, Hemisphere, Washington (1980) - vofPcLee (cited,
      not read)
    ofgpu SPEC-LIT.md sections 20.8 and 20.9, which state every expression
      below
  No GPL-licensed source was consulted.

  ------------------------------------------------------------------------
  The interface (SPEC-LIT 20.8)
  ------------------------------------------------------------------------

  Phase 1 (alpha = 1) is the liquid, phase 2 its vapour. Every model gives
  two non-negative cell coefficients, frozen at the step's start state:

      mdot = mc (1 - alpha) - mv alpha       kg/(m^3 s), + = condensation

  One thread per cell, OFGPU_TID; each thread reads and writes only its own
  cell (the GATHER rule of cuda/vof.cu's header), so every result is bitwise
  reproducible. The model kernels read alpha CLAMPED to [0, 1]; the field
  itself is never clamped.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

#ifdef OFGPU_SINGLE
OFGPU_DEV ofscalar vpcSqrt(ofscalar a) { return sqrtf(a); }
OFGPU_DEV ofscalar vpcCbrt(ofscalar a) { return cbrtf(a); }
OFGPU_DEV ofscalar vpcAbs(ofscalar a)  { return fabsf(a); }
#else
OFGPU_DEV ofscalar vpcSqrt(ofscalar a) { return sqrt(a); }
OFGPU_DEV ofscalar vpcCbrt(ofscalar a) { return cbrt(a); }
OFGPU_DEV ofscalar vpcAbs(ofscalar a)  { return fabs(a); }
#endif

//- alpha clamped to [0, 1].
OFGPU_DEV ofscalar vpcClamp(ofscalar a)
{
    return ofmin_(ofmax_(a, (ofscalar)0), (ofscalar)1);
}

#ifdef OFGPU_SINGLE
OFGPU_DEV ofscalar vpcMul(ofscalar a, ofscalar b) { return __fmul_rn(a, b); }
OFGPU_DEV ofscalar vpcAdd(ofscalar a, ofscalar b) { return __fadd_rn(a, b); }
#else
OFGPU_DEV ofscalar vpcMul(ofscalar a, ofscalar b) { return __dmul_rn(a, b); }
OFGPU_DEV ofscalar vpcAdd(ofscalar a, ofscalar b) { return __dadd_rn(a, b); }
#endif

//- The static pressure of SPEC-LIT 20.5, p = p_rgh + rho (g . x), in the
//  order of vofBodyForceFlux's gh. Written with the round-to-nearest
//  intrinsics, which the compiler never contracts into a fused multiply-add,
//  so that a host twin forming the same products and sums in the same order
//  reproduces p bit for bit: p - p_v cancels, and an fma's single rounding
//  against the twin's two would show in it relative to |p - p_v|.
OFGPU_DEV ofscalar vpcPressure
(
    ofscalar pRgh, ofscalar rho, const ofvec3& c, ofscalar gx, ofscalar gy, ofscalar gz
)
{
    const ofscalar gh = vpcAdd(vpcAdd(vpcMul(gx, c.x), vpcMul(gy, c.y)), vpcMul(gz, c.z));
    return vpcAdd(pRgh, vpcMul(rho, gh));
}


// ==========================================================================
//  SPEC-LIT 20.8 - Kunz et al. (2000), in the form of Senocak & Shyy (2004)
//
//      mc = kc a^2                    kc = Cc rho2 / t_inf  (every p)
//      mv = kv max(p_v - p, 0)        kv = Cv rho2 / (q_inf t_inf)
// ==========================================================================
extern "C" __global__ void vofPcKunz
(
    ofscalar* __restrict__ mc,
    ofscalar* __restrict__ mv,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ pRgh,
    const ofscalar* __restrict__ rho,
    const ofvec3* __restrict__ C,
    ofscalar gx,
    ofscalar gy,
    ofscalar gz,
    ofscalar pSat,
    ofscalar kc,
    ofscalar kv,
    oflabel n
)
{
    OFGPU_STEP(gx); OFGPU_STEP(gy); OFGPU_STEP(gz);
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    const ofscalar a = vpcClamp(alpha[c]);
    const ofscalar p = vpcPressure(pRgh[c], rho[c], C[c], gx, gy, gz);

    mc[c] = kc*(a*a);
    mv[c] = kv*ofmax_(pSat - p, (ofscalar)0);
}


// ==========================================================================
//  SPEC-LIT 20.8 - Merkle, Feng & Buelow (1998), in the same form
//
//      mc = kc max(p - p_v, 0)        kc = Cc rho1 / (q_inf t_inf)
//      mv = kv max(p_v - p, 0)        kv = Cv rho1 rho1 / (rho2 q_inf t_inf)
// ==========================================================================
extern "C" __global__ void vofPcMerkle
(
    ofscalar* __restrict__ mc,
    ofscalar* __restrict__ mv,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ pRgh,
    const ofscalar* __restrict__ rho,
    const ofvec3* __restrict__ C,
    ofscalar gx,
    ofscalar gy,
    ofscalar gz,
    ofscalar pSat,
    ofscalar kc,
    ofscalar kv,
    oflabel n
)
{
    OFGPU_STEP(gx); OFGPU_STEP(gy); OFGPU_STEP(gz);
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    // alpha is in the argument list only to keep the model kernels one
    // shape; Merkle's coefficients do not depend on it.
    const ofscalar p = vpcPressure(pRgh[c], rho[c], C[c], gx, gy, gz);

    mc[c] = kc*ofmax_(p - pSat, (ofscalar)0);
    mv[c] = kv*ofmax_(pSat - p, (ofscalar)0);
}


// ==========================================================================
//  SPEC-LIT 20.8 - Schnerr & Sauer (2001), written without a division by
//  R_B or by a (both vanish at the ends of [0, 1]):
//
//      av  = 1 - a
//      U_R = sqrt(two3 |p - p_v|)           two3 = 2/(3 rho1)
//      K   = (rr / rho) kss U_R             rr = rho1 rho2, kss = 3 cbrt(4 pi n/3)
//      mc  = Cc K cbrt(a^4 / av)            p > p_v and av > 0, else 0
//      mv  = Cv K cbrt(a av^2)              p < p_v, else 0
//
//  so that mc (1 - a) = mv a = (rho1 rho2 / rho) a av (3 / R_B) U_R (times
//  Cc or Cv), R_B = cbrt((3/(4 pi n)) av / a). In floating point av is
//  exactly 0 or at least half an ulp of 1, so a^4/av cannot overflow; the
//  av > 0 test covers the exact 0. At p == p_v both are 0.
// ==========================================================================
extern "C" __global__ void vofPcSchnerrSauer
(
    ofscalar* __restrict__ mc,
    ofscalar* __restrict__ mv,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ pRgh,
    const ofscalar* __restrict__ rho,
    const ofvec3* __restrict__ C,
    ofscalar gx,
    ofscalar gy,
    ofscalar gz,
    ofscalar pSat,
    ofscalar rr,
    ofscalar kss,
    ofscalar two3,
    ofscalar cc,
    ofscalar cv,
    oflabel n
)
{
    OFGPU_STEP(gx); OFGPU_STEP(gy); OFGPU_STEP(gz);
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    const ofscalar a = vpcClamp(alpha[c]);
    const ofscalar av = (ofscalar)1 - a;
    const ofscalar p = vpcPressure(pRgh[c], rho[c], C[c], gx, gy, gz);
    const ofscalar dp = p - pSat;

    const ofscalar uR = vpcSqrt(two3*vpcAbs(dp));
    const ofscalar K = (rr/rho[c])*kss*uR;

    const ofscalar a2 = a*a;
    mc[c] = (dp > (ofscalar)0 && av > (ofscalar)0) ? cc*K*vpcCbrt(a2*a2/av) : (ofscalar)0;
    mv[c] = (dp < (ofscalar)0) ? cv*K*vpcCbrt(a*(av*av)) : (ofscalar)0;
}


// ==========================================================================
//  SPEC-LIT 20.8 (D3) - the dilatation Courant number, folded into the
//  alpha Courant number vofCourant has just written:
//
//      a = clamp(alpha), m = mc (1 - a) - mv a
//      co = max(co, |m| kpc)            kpc = (1/rho2 - 1/rho1) / (1 + c_alpha)
//
//  The host multiplies the maximum by dt (1 + c_alpha), so the step's Courant
//  number becomes max(Co_adv, dt max|mdot| (1/rho2 - 1/rho1)).
// ==========================================================================
extern "C" __global__ void vofPcCourant
(
    ofscalar* __restrict__ co,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ mc,
    const ofscalar* __restrict__ mv,
    ofscalar kpc,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    const ofscalar a = vpcClamp(alpha[c]);
    const ofscalar m = mc[c]*((ofscalar)1 - a) - mv[c]*a;
    co[c] = ofmax_(co[c], vpcAbs(m)*kpc);
}


// ==========================================================================
//  SPEC-LIT 20.8 (D2) - the alpha source of one sub-cycle, after the
//  low-order update and before the limiter, pointwise implicit (Patankar
//  section 4.2):
//
//      a     = alpha                    the low-order value
//      an    = (a + dtau mc / rho1) / (1 + dtau (mc + mv) / rho1)
//      alpha = an
//      mdot += weight (mc (1 - an) - mv an)        weight = 1/n_sub
//
//  an - a = dtau (mc (1 - an) - mv an) / rho1 in real arithmetic, so the
//  source accumulated here is exactly what moved alpha. The map sends
//  [0, 1] into [0, 1] for any dtau, mc, mv >= 0. No clip.
// ==========================================================================
extern "C" __global__ void vofPcSource
(
    ofscalar* __restrict__ alpha,
    ofscalar* __restrict__ mdot,
    const ofscalar* __restrict__ mc,
    const ofscalar* __restrict__ mv,
    ofscalar dtau,
    ofscalar invRho1,
    ofscalar weight,
    oflabel n
)
{
    OFGPU_STEP(dtau);
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    const ofscalar a = alpha[c];
    const ofscalar kc = mc[c];
    const ofscalar kv = mv[c];
    const ofscalar an = (a + dtau*kc*invRho1)/((ofscalar)1 + dtau*(kc + kv)*invRho1);

    alpha[c] = an;
    mdot[c] += weight*(kc*((ofscalar)1 - an) - kv*an);
}


// ==========================================================================
//  SPEC-LIT 20.8 (D4) - the continuity measure with the dilatation taken
//  out, between smpFaceFluxSum and the reduction:
//
//      div -= V kv mdot                 kv = 1/rho1 - 1/rho2
// ==========================================================================
extern "C" __global__ void vofPcContinuity
(
    ofscalar* __restrict__ div,
    const ofscalar* __restrict__ mdot,
    const ofscalar* __restrict__ V,
    ofscalar kv,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    div[c] -= V[c]*kv*mdot[c];
}


// ==========================================================================
//  SPEC-LIT 20.9 (T20-VOF-06) - Lee (1980): relaxation toward T_sat, driven
//  by the energy equation's temperature at the step's start (T^n)
//
//      d  = T - T_sat
//      mv = d > 0 ? ke d : 0          ke = r_e rho1 / T_sat  (evaporation)
//      mc = d < 0 ? kc (-d) : 0       kc = r_c rho2 / T_sat  (condensation)
//
//  ke and kc are formed once on the host. T == T_sat gives both 0. Lee's
//  rate is linear in alpha, so the hook's source, Courant number and
//  dilatation apply unchanged.
// ==========================================================================
extern "C" __global__ void vofPcLee
(
    ofscalar* __restrict__ mc,
    ofscalar* __restrict__ mv,
    const ofscalar* __restrict__ T,
    ofscalar Tsat,
    ofscalar ke,
    ofscalar kc,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    const ofscalar d = T[c] - Tsat;
    mv[c] = d > (ofscalar)0 ? ke*d : (ofscalar)0;
    mc[c] = d < (ofscalar)0 ? kc*(-d) : (ofscalar)0;
}
