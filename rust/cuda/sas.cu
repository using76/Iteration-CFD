// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  sas.cu - the scale-adaptive source of SST-SAS: |U''| from the cell velocity
  gradient, and Q_SAS, added to k-omega SST's omega equation (SPEC-LIT
  section 164).

  Written from:
    F. R. Menter, Y. Egorov, "The scale-adaptive simulation method for
      unsteady turbulent flow predictions. Part 1: Theory and model
      description", Flow Turbul. Combust. 85 (2010) 113-138,
      doi:10.1007/s10494-010-9264-5 - cited, NOT read (paywalled): the form
      and the four constants are the T20-TRB-05 contract's transcription
      (its D2), as SPEC-LIT section 164.1 states them
    Y. Egorov, F. R. Menter, R. Lechner, D. Cokljat, Part 2, ibid. 139-165,
      and Y. Egorov, F. R. Menter in Advances in Hybrid RANS-LES Modelling,
      NNFM 97, Springer (2008) - cited, not read
    ofgpu SPEC-LIT.md section 33.1 - a second derivative as the Gauss sum of
      the face-interpolated cell gradient, and section 164.2, which states
      this one
  No GPL-licensed source was consulted.

  One thread per cell. sasDivGradU gathers over the cell's own faces in the
  mesh's fixed CSR order; sasSource reads only its own cell. No atomic, no
  reduction, no branch on anything but the cell's own values, so both launch
  inside a captured CUDA graph.

  gradU[c] is row-major with (i,j) = dU_j/dx_i, as everywhere in this crate,
  so the divergence of grad U runs over the FIRST index.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

//- PatchKind::Empty, as turbulence.cu names it.
#define OFPATCH_EMPTY 2

#ifdef OFGPU_SINGLE
OFGPU_DEV ofscalar ofsqrt_(ofscalar a) { return sqrtf(a); }
#else
OFGPU_DEV ofscalar ofsqrt_(ofscalar a) { return sqrt(a); }
#endif


//- u2 = |U''| = |laplacian(U)|, SPEC-LIT (164.4): the Gauss divergence of the
//  face-interpolated cell gradient. A boundary face takes the owner cell's
//  tensor (section 33.1's zero-gradient extrapolation); an `empty` face adds
//  nothing.
extern "C" __global__ void sasDivGradU
(
    ofscalar* __restrict__ u2,
    const oftensor* __restrict__ gradU,
    const ofscalar* __restrict__ w,
    const ofvec3* __restrict__ Sf,
    const ofvec3* __restrict__ bSf,
    const ofscalar* __restrict__ V,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bFaceCells,
    const oflabel* __restrict__ bKind,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    ofscalar lx = 0, ly = 0, lz = 0;

    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        const oflabel f = cfFace[j];
        const ofscalar wf = w[f];
        const ofscalar omw = (ofscalar)1 - wf;

        const oftensor go = gradU[owner[f]];
        const oftensor gn = gradU[neighbour[f]];

        const ofscalar txx = wf*go.xx + omw*gn.xx;
        const ofscalar txy = wf*go.xy + omw*gn.xy;
        const ofscalar txz = wf*go.xz + omw*gn.xz;
        const ofscalar tyx = wf*go.yx + omw*gn.yx;
        const ofscalar tyy = wf*go.yy + omw*gn.yy;
        const ofscalar tyz = wf*go.yz + omw*gn.yz;
        const ofscalar tzx = wf*go.zx + omw*gn.zx;
        const ofscalar tzy = wf*go.zy + omw*gn.zy;
        const ofscalar tzz = wf*go.zz + omw*gn.zz;

        const ofvec3 s = Sf[f];
        const ofscalar sg = cfOwn[j] ? (ofscalar)1 : (ofscalar)-1;

        lx += sg*(s.x*txx + s.y*tyx + s.z*tzx);
        ly += sg*(s.x*txy + s.y*tyy + s.z*tzy);
        lz += sg*(s.x*txz + s.y*tyz + s.z*tzz);
    }

    for (oflabel j = bcfOffset[c]; j < bcfOffset[c + 1]; ++j)
    {
        const oflabel b = bcfFace[j];
        if (bKind[b] == OFPATCH_EMPTY) continue;

        const oftensor t = gradU[bFaceCells[b]];
        const ofvec3 s = bSf[b];

        lx += s.x*t.xx + s.y*t.yx + s.z*t.zx;
        ly += s.x*t.xy + s.y*t.yy + s.z*t.zy;
        lz += s.x*t.xz + s.y*t.yz + s.z*t.zz;
    }

    const ofscalar rv = 1/V[c];
    lx *= rv; ly *= rv; lz *= rv;

    u2[c] = ofsqrt_(lx*lx + ly*ly + lz*lz);
}


//- Q_SAS of SPEC-LIT (164.1)-(164.3), written to `q` every call and added to
//  the omega equation's explicit source where it is positive. `cmuQuarter`
//  is betaStar^(1/4). Guards: omega <= 0 gives no source; S == 0 or u2 == 0
//  (an infinite L_vK) gives T1 = 0; k <= 0 drops the grad k branch.
extern "C" __global__ void sasSource
(
    ofscalar* __restrict__ su,
    ofscalar* __restrict__ q,
    const ofscalar* __restrict__ k,
    const ofscalar* __restrict__ omega,
    const ofvec3* __restrict__ gradK,
    const ofvec3* __restrict__ gradOmega,
    const ofscalar* __restrict__ S,
    const ofscalar* __restrict__ u2,
    const ofscalar* __restrict__ betaB,
    const ofscalar* __restrict__ gammaB,
    const ofscalar* __restrict__ delta,
    ofscalar betaStar,
    ofscalar cmuQuarter,
    ofscalar kappa,
    ofscalar zeta2,
    ofscalar sigmaPhi,
    ofscalar C,
    ofscalar Cs,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    const ofscalar kc = ofmax_(k[c], (ofscalar)0);
    const ofscalar w = omega[c];
    ofscalar qq = 0;

    if (w > 0)
    {
        const ofscalar s = S[c];
        const ofscalar u = u2[c];
        ofscalar t1 = 0;
        if (s > 0 && u > 0)
        {
            const ofscalar L = ofsqrt_(kc)/(cmuQuarter*w);
            const ofscalar den = betaB[c]/betaStar - gammaB[c];
            const ofscalar lmin = Cs*ofsqrt_(kappa*zeta2/den)*delta[c];
            const ofscalar lvk = ofmax_(kappa*s/u, lmin);
            const ofscalar r = L/lvk;
            t1 = zeta2*kappa*s*s*r*r;
        }

        const ofvec3 gw = gradOmega[c];
        const ofvec3 gk = gradK[c];
        const ofscalar tw = (gw.x*gw.x + gw.y*gw.y + gw.z*gw.z)/(w*w);
        const ofscalar tk = (kc > 0)
            ? (gk.x*gk.x + gk.y*gk.y + gk.z*gk.z)/(kc*kc)
            : (ofscalar)0;
        const ofscalar t2 = C*((ofscalar)2*kc/sigmaPhi)*ofmax_(tw, tk);
        const ofscalar d = t1 - t2;
        qq = (d > 0) ? d : (ofscalar)0;
    }

    q[c] = qq;
    if (qq > 0) su[c] += qq;
}
