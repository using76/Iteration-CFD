// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  vof_thinc.cu - the THINC reconstruction of the phase fraction on polyhedral
  cells and its face average, the optional high-order face value of the alpha
  step (T20-VOF-10a, SPEC-LIT section 20.13).

  Written from:
    B. Xie, F. Xiao, "Toward efficient and accurate interface capturing on
      arbitrary hybrid unstructured grids: the THINC method with quadratic
      surface representation and Gaussian quadrature", J. Comput. Phys. (2017)
      - cited, NOT read: the tanh profile, the quadratic surface, the cell
      average as the constraint and the face average as the flux value
    Y.-L. Yoo, "Moment-based approximation of cell and face integrals in
      THINC/QQ reconstruction on unstructured grids", arXiv 2609.38215 (2026)
      - equations only, as section 20.13 transcribes them: the closed forms of
      the cell and the face average from the mean and the variance of the
      surface polynomial
    informed by a review of CaNS-Fizzy v2.0.0's README and docs/INFO_INPUT.md
      (MIT); no source file read
    ofgpu SPEC-LIT.md section 20.13, which states every expression below, and
      sections 20.1 and 20.4, whose gradient, face normal and epsilon it uses
  No GPL-licensed source was consulted.

  Gather only: a cell sums over its own internal faces in the mesh's fixed CSR
  order, and a face reads its two cells. No atomic, no reduction. Loaded by
  Vof::enable_thinc alone, so a run without THINC never loads this unit.

  A symmetric tensor is six consecutive ofscalar per cell or face,
  [xx, yy, zz, xy, xz, yz].
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

//- The six components of a symmetric tensor.
struct ofsym
{
    ofscalar xx, yy, zz, xy, xz, yz;
};

OFGPU_DEV ofsym loadSym(const ofscalar* __restrict__ a, oflabel i)
{
    ofsym t;
    t.xx = a[6*i];     t.yy = a[6*i + 1]; t.zz = a[6*i + 2];
    t.xy = a[6*i + 3]; t.xz = a[6*i + 4]; t.yz = a[6*i + 5];
    return t;
}

//- T v
OFGPU_DEV ofvec3 symMul(const ofsym& t, const ofvec3& v)
{
    return mkvec
    (
        t.xx*v.x + t.xy*v.y + t.xz*v.z,
        t.xy*v.x + t.yy*v.y + t.yz*v.z,
        t.xz*v.x + t.yz*v.y + t.zz*v.z
    );
}

//- tr(A B) = A : B for two symmetric tensors.
OFGPU_DEV ofscalar symDot(const ofsym& a, const ofsym& b)
{
    return a.xx*b.xx + a.yy*b.yy + a.zz*b.zz
         + (ofscalar)2*(a.xy*b.xy + a.xz*b.xz + a.yz*b.yz);
}

//- v^T (M - s s^T) v: the variance of v . x over the cell or face whose first
//  and second moments are s and M.
OFGPU_DEV ofscalar momVariance(const ofsym& m, const ofvec3& s, const ofvec3& v)
{
    const ofscalar sv = dot3(s, v);
    return dot3(v, symMul(m, v)) - sv*sv;
}


//- r_c: the cell's gradient plus those of its face neighbours. The direction
//  vofThincCell takes the interface normal from.
extern "C" __global__ void vofThincRing
(
    ofvec3* __restrict__ ring,
    const ofvec3* __restrict__ gradAlpha,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    ofvec3 r = gradAlpha[c];
    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        const oflabel f = cfFace[j];
        const ofvec3 g = gradAlpha[cfOwn[j] ? neighbour[f] : owner[f]];
        r.x += g.x; r.y += g.y; r.z += g.z;
    }
    ring[c] = r;
}


//- The reconstruction H = (1/2)[1 + tanh(bhat P(x) + D)] of one cell,
//  P(x) = n . xi + (1/2) xi^T K xi about the cell centre: n from the ring, K
//  the Gauss gradient of the face unit normals (quadratic != 0) limited to
//  h |K|_F <= cK, bhat = beta/h with h the cell's extent along n, and D from
//  the cell average alpha. iface = 0 marks a cell that keeps the upwind value.
extern "C" __global__ void vofThincCell
(
    ofvec3* __restrict__ nrm,
    ofscalar* __restrict__ kq,
    ofscalar* __restrict__ dcon,
    ofscalar* __restrict__ bhat,
    oflabel* __restrict__ iface,
    const ofscalar* __restrict__ alpha,
    const ofvec3* __restrict__ gradAlpha,
    const ofvec3* __restrict__ ring,
    const ofscalar* __restrict__ w,
    const ofvec3* __restrict__ Sf,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const ofscalar* __restrict__ V,
    const ofvec3* __restrict__ sC,
    const ofscalar* __restrict__ mC,
    ofscalar beta,
    ofscalar epsT,
    ofscalar epsN,
    ofscalar cK,
    oflabel quadratic,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    const ofscalar a = alpha[c];
    const ofvec3 g = gradAlpha[c];
    const ofscalar magG = sqrt(dot3(g, g));

    if (!(a >= epsT && a <= (ofscalar)1 - epsT && magG > epsN))
    {
        nrm[c] = mkvec(0, 0, 0);
        for (int i = 0; i < 6; ++i) kq[6*c + i] = 0;
        dcon[c] = 0;
        bhat[c] = 0;
        iface[c] = 0;
        return;
    }

    const ofvec3 r = ring[c];
    const ofscalar magR = sqrt(dot3(r, r));
    const bool useRing = magR > epsN;
    const ofvec3 v = useRing ? r : g;
    const ofscalar rm = (ofscalar)1/(useRing ? magR : magG);
    const ofvec3 n = mkvec(v.x*rm, v.y*rm, v.z*rm);

    const ofvec3 s = sC[c];
    const ofsym M = loadSym(mC, c);
    const ofscalar h = sqrt((ofscalar)12*momVariance(M, s, n));
    const ofscalar bh = beta/h;

    ofsym K;
    K.xx = 0; K.yy = 0; K.zz = 0; K.xy = 0; K.xz = 0; K.yz = 0;

    if (quadratic)
    {
        for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
        {
            const oflabel f = cfFace[j];
            const ofscalar wf = w[f];
            const ofvec3 gP = gradAlpha[owner[f]];
            const ofvec3 gN = gradAlpha[neighbour[f]];
            const ofvec3 gf = mkvec
            (
                wf*gP.x + ((ofscalar)1 - wf)*gN.x,
                wf*gP.y + ((ofscalar)1 - wf)*gN.y,
                wf*gP.z + ((ofscalar)1 - wf)*gN.z
            );
            // The sign of the outward area vector goes with the normaliser.
            const ofscalar q = (cfOwn[j] ? (ofscalar)1 : (ofscalar)-1)/(sqrt(dot3(gf, gf)) + epsN);
            const ofvec3 nf = mkvec(q*gf.x, q*gf.y, q*gf.z);
            const ofvec3 S = Sf[f];

            K.xx += S.x*nf.x;
            K.yy += S.y*nf.y;
            K.zz += S.z*nf.z;
            K.xy += (ofscalar)0.5*(S.x*nf.y + S.y*nf.x);
            K.xz += (ofscalar)0.5*(S.x*nf.z + S.z*nf.x);
            K.yz += (ofscalar)0.5*(S.y*nf.z + S.z*nf.y);
        }

        const ofscalar rV = (ofscalar)1/V[c];
        const ofscalar hK = h*rV*sqrt(symDot(K, K));
        const ofscalar q = rV*(hK > cK ? cK/hK : (ofscalar)1);
        K.xx *= q; K.yy *= q; K.zz *= q;
        K.xy *= q; K.xz *= q; K.yz *= q;
    }

    const ofscalar m = dot3(n, s) + (ofscalar)0.5*symDot(K, M);
    const ofscalar cf = sqrt((ofscalar)1 + (ofscalar)3.14159265358979323846*beta*beta/(ofscalar)24);

    nrm[c] = n;
    kq[6*c] = K.xx;     kq[6*c + 1] = K.yy; kq[6*c + 2] = K.zz;
    kq[6*c + 3] = K.xy; kq[6*c + 4] = K.xz; kq[6*c + 5] = K.yz;
    dcon[c] = cf*atanh((ofscalar)2*a - (ofscalar)1) - bh*m;
    bhat[c] = bh;
    iface[c] = 1;
}


//- The fluxes vofAlphaFlux writes, with the face average q of the upwind
//  cell's reconstruction as the high-order value: phi_L = phi alpha_u,
//  A = phi q - phi_L. A non-interface upwind cell has q = alpha_u.
extern "C" __global__ void vofThincFlux
(
    ofscalar* __restrict__ phiL,
    ofscalar* __restrict__ anti,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ phi,
    const ofvec3* __restrict__ nrm,
    const ofscalar* __restrict__ kq,
    const ofscalar* __restrict__ dcon,
    const ofscalar* __restrict__ bhat,
    const oflabel* __restrict__ iface,
    const ofvec3* __restrict__ C,
    const ofvec3* __restrict__ Cf,
    const ofvec3* __restrict__ sF,
    const ofscalar* __restrict__ mF,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    oflabel nFaces
)
{
    const oflabel f = OFGPU_TID;
    if (f >= nFaces) return;

    const ofscalar ph = phi[f];
    const oflabel u = (ph >= 0) ? owner[f] : neighbour[f];
    const ofscalar au = alpha[u];
    ofscalar q = au;

    if (iface[u])
    {
        const ofvec3 xc = C[u];
        const ofvec3 xf = Cf[f];
        const ofvec3 xi = mkvec(xf.x - xc.x, xf.y - xc.y, xf.z - xc.z);
        const ofvec3 n = nrm[u];
        const ofsym K = loadSym(kq, u);
        const ofvec3 s = sF[f];
        const ofsym M = loadSym(mF, f);

        const ofvec3 Kx = symMul(K, xi);
        const ofvec3 g = mkvec(n.x + Kx.x, n.y + Kx.y, n.z + Kx.z);

        const ofscalar m = dot3(n, xi) + (ofscalar)0.5*dot3(xi, Kx) + dot3(g, s)
                         + (ofscalar)0.5*symDot(K, M);
        const ofscalar vf = momVariance(M, s, g);
        const ofscalar bh = bhat[u];

        const ofscalar z = (bh*m + dcon[u])
            /sqrt((ofscalar)1 + (ofscalar)1.57079632679489661923*bh*bh*vf);
        q = (ofscalar)0.5*((ofscalar)1 + tanh(z));
    }

    const ofscalar lo = ph*au;
    phiL[f] = lo;
    anti[f] = ph*q - lo;
}
