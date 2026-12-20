// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  les_sgs.cu - two more algebraic subgrid viscosities, Vreman's and Sigma,
  in a unit of their own so that cuda/les.cu - and with it every existing LES
  kernel's SASS - is untouched by construction; and kEqn's eddy viscosity
  and linearised sources (T20-TRB-04b, appended after them).

  Written from:
    Vreman, "An eddy-viscosity subgrid-scale model for turbulent shear flow:
      Algebraic theory and applications", Phys. Fluids 16 (2004) 3670-3681
      (cited, not read)
    Nicoud, Baya Toda, Cabrit, Bose & Lee, "Using singular values to build a
      subgrid-scale model for large eddy simulations", Phys. Fluids 23 (2011)
      085106 (cited, not read)
    Yoshizawa, Phys. Fluids 29 (1986) 2152-2164, and Fureby, Tabor, Weller
      & Gosman, Phys. Fluids 9 (1997) 1416-1429 - kEqn, the one-equation
      subgrid model and its transport form (both cited, not read)
    ofgpu SPEC-LIT.md section 162, which states every expression below
  No GPL-licensed source was consulted.

  ------------------------------------------------------------------------
  Layout
  ------------------------------------------------------------------------

  gradU[c] is row-major with T(i,j) = dU_j/dx_i, as everywhere in this
  crate; that T is Vreman's alpha_ij. Both models read it through

      G_ij = sum_m T(m,i) T(m,j)            (G = T^T T)

  whose eigenvalues are the squares of T's singular values. One thread per
  cell, no neighbours, no atomics: every result is bitwise reproducible.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

#ifdef OFGPU_SINGLE
OFGPU_DEV ofscalar ofsqrt_(ofscalar a) { return sqrtf(a); }
OFGPU_DEV ofscalar ofacos_(ofscalar a) { return acosf(a); }
OFGPU_DEV ofscalar ofcos_(ofscalar a)  { return cosf(a); }
#else
OFGPU_DEV ofscalar ofsqrt_(ofscalar a) { return sqrt(a); }
OFGPU_DEV ofscalar ofacos_(ofscalar a) { return acos(a); }
OFGPU_DEV ofscalar ofcos_(ofscalar a)  { return cos(a); }
#endif

//- G = T^T T, in the order xx, xy, xz, yy, yz, zz, each sum over m = x, y, z.
struct LesSgsGram
{
    ofscalar xx, xy, xz, yy, yz, zz;
};

OFGPU_DEV LesSgsGram lesSgsGram(const oftensor& g)
{
    LesSgsGram G;
    G.xx = g.xx*g.xx + g.yx*g.yx + g.zx*g.zx;
    G.xy = g.xx*g.xy + g.yx*g.yy + g.zx*g.zy;
    G.xz = g.xx*g.xz + g.yx*g.yz + g.zx*g.zz;
    G.yy = g.xy*g.xy + g.yy*g.yy + g.zy*g.zy;
    G.yz = g.xy*g.xz + g.yy*g.yz + g.zy*g.zz;
    G.zz = g.xz*g.xz + g.yz*g.yz + g.zz*g.zz;
    return G;
}


// ==========================================================================
//  SPEC-LIT (162.1)-(162.2) - Vreman (2004)
//
//      aa   = sum_ij T(i,j)^2
//      B    = G_xx G_yy - G_xy^2 + G_xx G_zz - G_xz^2 + G_yy G_zz - G_yz^2
//      nu_t = c Delta^2 sqrt(B/aa)     where aa > 0 and B > 0, else 0
//
//  With an isotropic Delta, Vreman's beta_ij = Delta^2 G_ij and
//  B_beta = Delta^4 B. B is zero in a pure shear (G has rank one), which is
//  what makes nu_t vanish there with no damping function.
// ==========================================================================

extern "C" __global__ void lesNutVreman
(
    ofscalar* __restrict__ nut,
    const oftensor* __restrict__ gradU,
    const ofscalar* __restrict__ delta,
    ofscalar cv,
    ofscalar nutMax,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    const oftensor g = gradU[c];

    const ofscalar aa =
        g.xx*g.xx + g.xy*g.xy + g.xz*g.xz
      + g.yx*g.yx + g.yy*g.yy + g.yz*g.yz
      + g.zx*g.zx + g.zy*g.zy + g.zz*g.zz;

    const LesSgsGram G = lesSgsGram(g);

    const ofscalar B =
        G.xx*G.yy - G.xy*G.xy
      + G.xx*G.zz - G.xz*G.xz
      + G.yy*G.zz - G.yz*G.yz;

    if (!(aa > (ofscalar)0 && B > (ofscalar)0))
    {
        nut[c] = (ofscalar)0;
        return;
    }

    const ofscalar d2 = delta[c]*delta[c];
    nut[c] = ofmin_(cv*d2*ofsqrt_(B/aa), nutMax);
}


// ==========================================================================
//  SPEC-LIT (162.3)-(162.5) - Sigma (Nicoud et al. 2011)
//
//      nu_t = (C_sigma Delta)^2 D ,
//      D    = sigma3 (sigma1 - sigma2)(sigma2 - sigma3) / sigma1^2
//
//  sigma1 >= sigma2 >= sigma3 >= 0 are T's singular values, the square roots
//  of G's eigenvalues by the closed form of the paper's appendix:
//
//      I1 = tr G ,  I2 = ((tr G)^2 - tr(G^2))/2 ,  I3 = det G
//      a1 = I1^2/9 - I2/3
//      a2 = I1^3/27 - I1 I2/6 + I3/2
//      a3 = acos(clamp(a2/a1^{3/2}, -1, 1))/3
//      lam1 = I1/3 + 2 sqrt(a1) cos(a3)
//      lam2 = I1/3 - 2 sqrt(a1) cos(pi/3 + a3)
//      lam3 = I1/3 - 2 sqrt(a1) cos(pi/3 - a3)
//
//  Guards, in this order: a1 <= 0 is three equal eigenvalues, so the three
//  sigma are equal and D = 0; sigma1 = 0 gives nu_t = 0; D = max(D, 0); then
//  the nutMax cap. Squaring T makes a small singular value accurate only to
//  about sqrt(eps) sigma1 (SPEC-LIT 162.2): that is a property of the
//  closed form, recorded there, not corrected here.
// ==========================================================================

extern "C" __global__ void lesNutSigma
(
    ofscalar* __restrict__ nut,
    const oftensor* __restrict__ gradU,
    const ofscalar* __restrict__ delta,
    ofscalar csigma,
    ofscalar nutMax,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    const oftensor g = gradU[c];
    const LesSgsGram G = lesSgsGram(g);

    const ofscalar I1 = G.xx + G.yy + G.zz;
    const ofscalar trG2 =
        G.xx*G.xx + G.yy*G.yy + G.zz*G.zz
      + (ofscalar)2*(G.xy*G.xy + G.xz*G.xz + G.yz*G.yz);
    const ofscalar I2 = (I1*I1 - trG2)/(ofscalar)2;
    const ofscalar I3 =
        G.xx*(G.yy*G.zz - G.yz*G.yz)
      - G.xy*(G.xy*G.zz - G.yz*G.xz)
      + G.xz*(G.xy*G.yz - G.yy*G.xz);

    const ofscalar third = I1/(ofscalar)3;
    const ofscalar a1 = I1*I1/(ofscalar)9 - I2/(ofscalar)3;

    ofscalar s1, s2, s3;
    if (!(a1 > (ofscalar)0))
    {
        s1 = ofsqrt_(ofmax_(third, (ofscalar)0));
        s2 = s1;
        s3 = s1;
    }
    else
    {
        const ofscalar pi = (ofscalar)3.14159265358979323846;
        const ofscalar a2 =
            I1*I1*I1/(ofscalar)27 - I1*I2/(ofscalar)6 + I3/(ofscalar)2;
        const ofscalar r = ofsqrt_(a1);
        const ofscalar q = ofmax_(ofmin_(a2/(a1*r), (ofscalar)1), (ofscalar)-1);
        const ofscalar a3 = ofacos_(q)/(ofscalar)3;

        const ofscalar lam1 = third + (ofscalar)2*r*ofcos_(a3);
        const ofscalar lam2 = third - (ofscalar)2*r*ofcos_(pi/(ofscalar)3 + a3);
        const ofscalar lam3 = third - (ofscalar)2*r*ofcos_(pi/(ofscalar)3 - a3);

        s1 = ofsqrt_(ofmax_(lam1, (ofscalar)0));
        s2 = ofsqrt_(ofmax_(lam2, (ofscalar)0));
        s3 = ofsqrt_(ofmax_(lam3, (ofscalar)0));
    }

    if (!(s1 > (ofscalar)0))
    {
        nut[c] = (ofscalar)0;
        return;
    }

    const ofscalar D =
        ofmax_(s3*(s1 - s2)*(s2 - s3)/(s1*s1), (ofscalar)0);

    const ofscalar cd = csigma*delta[c];
    nut[c] = ofmin_(cd*cd*D, nutMax);
}


// ==========================================================================
//  SPEC-LIT (162.6)-(162.8) - kEqn, the one-equation subgrid kinetic energy
//  (Yoshizawa 1986; the transport form of Fureby et al. 1997)
//
//      nu_t = C_k Delta sqrt(k)
//      d k/dt + div(phi k) - div((nu + nu_t) grad k)
//           = G - (2/3) k div u - C_e k^{3/2}/Delta
//
//  The transport equation is assembled on the host side by RasCore; these
//  two kernels give it the eddy viscosity and the two linearised sources:
//  the Patankar sink sp = C_e sqrt(k)/Delta, so -sp k is -C_e k^{3/2}/Delta
//  taken implicitly, and susp = (2/3) div u, which fvm_susp splits by sign.
//  k below zero (a solve's undershoot before bound_k) reads as zero.
// ==========================================================================

extern "C" __global__ void lesKEqnNut
(
    ofscalar* __restrict__ nut,
    const ofscalar* __restrict__ k,
    const ofscalar* __restrict__ delta,
    ofscalar ck,
    ofscalar nutMax,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    nut[c] = ofmin_(ck*delta[c]*ofsqrt_(ofmax_(k[c], (ofscalar)0)), nutMax);
}


extern "C" __global__ void lesKEqnSources
(
    ofscalar* __restrict__ sp,
    ofscalar* __restrict__ susp,
    const ofscalar* __restrict__ k,
    const ofscalar* __restrict__ delta,
    const ofscalar* __restrict__ divU,
    ofscalar ce,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    const ofscalar d = delta[c];
    sp[c] = d > (ofscalar)0
        ? ce*ofsqrt_(ofmax_(k[c], (ofscalar)0))/d
        : (ofscalar)0;
    susp[c] = ((ofscalar)2/(ofscalar)3)*divU[c];
}
