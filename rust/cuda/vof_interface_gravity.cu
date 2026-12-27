// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  vof_interface_gravity.cu - gravity's face force on the mixture's density
  jump, taken at the interface's potential (SLO-01b, SPEC-LIT section 20.15).

  Written from:
    ofgpu SPEC-LIT.md section 20.15, which derives every expression below, and
      section 20.5, whose face force this replaces
    R. Scardovelli, S. Zaleski, J. Comput. Phys. 164 (2000) 228-237 - cited,
      NOT read: that the volume a plane cuts from a box has a closed inverse
    S. Popinet, Annu. Rev. Fluid Mech. 50 (2018) 49-75 - cited, NOT read:
      gravity as an interfacial force
  No GPL-licensed source was consulted.

  Gather only: a cell sums over its own faces in the mesh's fixed CSR order,
  and a face reads its two cells. No atomic, no reduction. Loaded by Vof::new
  with interfaceGravity sharp, and by section 20.16's InterfaceHeat for
  vofInterfacePlanes (SLO-02), and by nothing else. A FIELD's bc_kind is asked only against
  OFGPU_BC_DIRECTION_MIXED; every OFPATCH_* is asked of the mesh's b_kind.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

//- PatchKind in src/mesh.rs, as cuda/vof.cu defines them.
#define OFPATCH_EMPTY     2
#define OFPATCH_SYMMETRY  3
#define OFPATCH_WEDGE     7
//- BcKind::DirectionMixed in src/field.rs.
#define OFGPU_BC_DIRECTION_MIXED 37

//- An extent of the box under this share of the whole is a rounding.
#ifdef OFGPU_SINGLE
#define OFGPU_FLAT ((ofscalar)1e-7)
#else
#define OFGPU_FLAT ((ofscalar)1e-15)
#endif

OFGPU_DEV ofscalar igAbs(ofscalar a) { return a < 0 ? -a : a; }

//- vofFluxIsPrescribed of cuda/vof.cu, term for term.
OFGPU_DEV bool igFluxIsPrescribed(oflabel kind, ofscalar fr, oflabel uKind)
{
    return kind == OFPATCH_EMPTY
        || kind == OFPATCH_SYMMETRY
        || kind == OFPATCH_WEDGE
        || uKind == OFGPU_BC_DIRECTION_MIXED
        || fr >= (ofscalar)1;
}

//- y = -2 sin(asin(q)/3): the root of y^3 - 3 y = 2 q nearest 0.
OFGPU_DEV ofscalar middleRoot(ofscalar q)
{
    const ofscalar c = q > (ofscalar)1 ? (ofscalar)1 : (q < (ofscalar)-1 ? (ofscalar)-1 : q);
    return (ofscalar)-2*sin(asin(c)/(ofscalar)3);
}

//- The depth t, from the corner the plane enters by, of a cut of volume
//  fraction a <= 1/2 of a box with extents m1 <= m2 <= m3 along the normal,
//  m1 + m2 + m3 = 1.
OFGPU_DEV ofscalar cutDepth(ofscalar a, ofscalar m1, ofscalar m2, ofscalar m3)
{
    if (m1 < OFGPU_FLAT) m1 = 0;
    const ofscalar m12 = m1 + m2;
    const ofscalar v = (ofscalar)6*m2*m3*a;

    if (v < m1*m1) return cbrt(v*m1);
    if (v < (ofscalar)3*m2*(m2 - m1) + m1*m1)
    {
        return (ofscalar)0.5*m1 + sqrt(v/(ofscalar)3 - m1*m1/(ofscalar)12);
    }
    if (m12 <= m3 && (ofscalar)2*m3*a >= m12) return m3*a + (ofscalar)0.5*m12;
    if (m1 <= 0) return m2;

    const ofscalar e = m3 - m2;
    if (m3 < m12 && v >= (ofscalar)3*m3*(m3 - m1) + m1*m1 - e*e*e/m1)
    {
        const ofscalar p = m1*m2 - (ofscalar)0.25*(m12 - m3)*(m12 - m3);
        const ofscalar r = sqrt(p);
        return (ofscalar)0.5
            + r*middleRoot((ofscalar)1.5*m3*((ofscalar)0.5 - a)*(m1*m2/p)/r);
    }
    const ofscalar r = sqrt((ofscalar)2*m1*m2);
    return m12 + r*middleRoot((ofscalar)1.5*((ofscalar)0.5*m12 - m3*a)/r);
}

//- D: the box of sides w has the fraction alpha on the side n . x < D.
OFGPU_DEV ofscalar boxDistance(ofscalar alpha, const ofvec3& n, const ofvec3& w)
{
    ofscalar a = igAbs(n.x*w.x), b = igAbs(n.y*w.y), c = igAbs(n.z*w.z), s;
    if (a > b) { s = a; a = b; b = s; }
    if (b > c) { s = b; b = c; c = s; }
    if (a > b) { s = a; a = b; b = s; }
    const ofscalar total = a + b + c;
    if (!(total > 0)) return 0;

    const bool few = alpha <= (ofscalar)0.5;
    const ofscalar rt = (ofscalar)1/total;
    const ofscalar t = cutDepth(few ? alpha : (ofscalar)1 - alpha, a*rt, b*rt, c*rt);
    const ofscalar d = (t - (ofscalar)0.5)*total;
    return few ? d : -d;
}


//- The interface plane of a cell, n . (x - C) = D with n out of the liquid;
//  false, and nothing written, for a cell without an interface.
//
//  The normal is the gradient averaged over the cell (twice) and its
//  neighbours, each with the part of its gradient that lies in the face
//  between them: A v = 2 g_P + sum_f (I - k k^T) g_N, A = 2 I + sum_f (I -
//  k k^T). On a uniform square mesh that is the 3 x 3 stencil with weights
//  1 2 1.
OFGPU_DEV bool cellPlane
(
    ofvec3& n,
    ofscalar& D,
    oflabel c,
    const ofscalar* __restrict__ alpha,
    const ofvec3* __restrict__ gradAlpha,
    const ofvec3* __restrict__ width,
    const ofvec3* __restrict__ Sf,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const ofvec3* __restrict__ bSf,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar epsT,
    ofscalar epsN
)
{
    const ofscalar al = alpha[c];
    if (!(al > epsT && al < (ofscalar)1 - epsT)) return false;

    ofscalar xx = 2, yy = 2, zz = 2, xy = 0, xz = 0, yz = 0;
    ofvec3 r = gradAlpha[c];
    r.x *= 2; r.y *= 2; r.z *= 2;

    const oflabel ni = cfOffset[c + 1] - cfOffset[c];
    const oflabel nb = bcfOffset[c + 1] - bcfOffset[c];
    for (oflabel j = 0; j < ni + nb; ++j)
    {
        ofvec3 S;
        oflabel N;
        if (j < ni)
        {
            const oflabel f = cfFace[cfOffset[c] + j];
            S = Sf[f];
            N = cfOwn[cfOffset[c] + j] ? neighbour[f] : owner[f];
        }
        else
        {
            const oflabel f = bcfFace[bcfOffset[c] + j - ni];
            S = bSf[f];
            N = bNbrCell[f];
            if (N < 0) continue;
        }
        const ofscalar q = (ofscalar)1/sqrt(dot3(S, S));
        const ofvec3 k = mkvec(q*S.x, q*S.y, q*S.z);
        const ofvec3 g = gradAlpha[N];
        const ofscalar kg = dot3(k, g);
        xx += (ofscalar)1 - k.x*k.x;
        yy += (ofscalar)1 - k.y*k.y;
        zz += (ofscalar)1 - k.z*k.z;
        xy -= k.x*k.y; xz -= k.x*k.z; yz -= k.y*k.z;
        r.x += g.x - k.x*kg;
        r.y += g.y - k.y*kg;
        r.z += g.z - k.z*kg;
    }

    // A is symmetric and at least 2 I: its adjugate over its determinant.
    const ofscalar cxx = yy*zz - yz*yz, cyy = xx*zz - xz*xz, czz = xx*yy - xy*xy;
    const ofscalar cxy = xz*yz - xy*zz, cxz = xy*yz - xz*yy, cyz = xy*xz - yz*xx;
    const ofscalar rd = (ofscalar)1/(xx*cxx + xy*cxy + xz*cxz);
    const ofvec3 v = mkvec
    (
        rd*(cxx*r.x + cxy*r.y + cxz*r.z),
        rd*(cxy*r.x + cyy*r.y + cyz*r.z),
        rd*(cxz*r.x + cyz*r.y + czz*r.z)
    );
    const ofscalar mag = sqrt(dot3(v, v));
    if (!(mag > epsN)) return false;

    const ofscalar m = (ofscalar)-1/mag;
    n = mkvec(m*v.x, m*v.y, m*v.z);
    D = boxDistance(al, n, width[c]);
    return true;
}


//- gh: g . x at the foot of the perpendicular from the centre of a mixed cell
//  on its own interface plane; weight: alpha (1 - alpha), 0 marking a cell
//  without an interface.
extern "C" __global__ void vofInterfacePotential
(
    ofscalar* __restrict__ gh,
    ofscalar* __restrict__ weight,
    const ofscalar* __restrict__ alpha,
    const ofvec3* __restrict__ gradAlpha,
    const ofvec3* __restrict__ width,
    const ofvec3* __restrict__ C,
    const ofvec3* __restrict__ Sf,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const ofvec3* __restrict__ bSf,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar epsT,
    ofscalar epsN,
    ofscalar gx,
    ofscalar gy,
    ofscalar gz,
    oflabel nCells
)
{
    OFGPU_STEP(gx); OFGPU_STEP(gy); OFGPU_STEP(gz);
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    gh[c] = 0;
    weight[c] = 0;
    ofvec3 n;
    ofscalar D;
    if (!cellPlane(n, D, c, alpha, gradAlpha, width, Sf, owner, neighbour, cfOffset, cfFace, cfOwn,
        bSf, bNbrCell, bcfOffset, bcfFace, epsT, epsN)) return;

    const ofscalar al = alpha[c];
    const ofvec3 x = C[c];
    gh[c] = gx*(x.x + D*n.x) + gy*(x.y + D*n.y) + gz*(x.z + D*n.z);
    weight[c] = al*((ofscalar)1 - al);
}


//- The planes themselves, for a caller that needs more than gravity's
//  potential of them (SPEC-LIT 20.16); normal 0 marks a cell without one.
extern "C" __global__ void vofInterfacePlanes
(
    ofvec3* __restrict__ normal,
    ofscalar* __restrict__ dist,
    const ofscalar* __restrict__ alpha,
    const ofvec3* __restrict__ gradAlpha,
    const ofvec3* __restrict__ width,
    const ofvec3* __restrict__ Sf,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const ofvec3* __restrict__ bSf,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar epsT,
    ofscalar epsN,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;

    ofvec3 n;
    ofscalar D;
    const bool has = cellPlane(n, D, c, alpha, gradAlpha, width, Sf, owner, neighbour, cfOffset,
        cfFace, cfOwn, bSf, bNbrCell, bcfOffset, bcfFace, epsT, epsN);
    normal[c] = has ? n : mkvec(0, 0, 0);
    dist[c] = has ? D : (ofscalar)0;
}


//- g . x_G of a face: its two cells' by their weights, g . x_f without either.
OFGPU_DEV ofscalar facePotential
(
    ofscalar hP, ofscalar wP, ofscalar hN, ofscalar wN, ofscalar atFace
)
{
    const ofscalar w = wP + wN;
    return w > 0 ? (wP*hP + wN*hN)/w : atFace;
}

//- phib -= (g . x_G) delta (rho_N - rho_P) |Sf| on the internal faces.
extern "C" __global__ void vofSharpGravityFlux
(
    ofscalar* __restrict__ phib,
    const ofscalar* __restrict__ snGradRhoMagSf,
    const ofscalar* __restrict__ gh,
    const ofscalar* __restrict__ weight,
    const ofvec3* __restrict__ Cf,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    ofscalar gx,
    ofscalar gy,
    ofscalar gz,
    oflabel n
)
{
    OFGPU_STEP(gx); OFGPU_STEP(gy); OFGPU_STEP(gz);
    const oflabel f = OFGPU_TID;
    if (f >= n) return;

    const oflabel P = owner[f], N = neighbour[f];
    const ofvec3 x = Cf[f];
    phib[f] -= snGradRhoMagSf[f]*facePotential
    (
        gh[P], weight[P], gh[N], weight[N], gx*x.x + gy*x.y + gz*x.z
    );
}


//- The same through a couple, N's potential carried to P's side of it; on
//  every other boundary face section 20.5's flux, and nothing where the flux
//  is prescribed.
extern "C" __global__ void vofSharpGravityFluxBoundary
(
    ofscalar* __restrict__ bphib,
    const ofscalar* __restrict__ snGradRhoMagSf,
    const ofscalar* __restrict__ rho,
    const ofscalar* __restrict__ gh,
    const ofscalar* __restrict__ weight,
    const ofvec3* __restrict__ bCf,
    const ofscalar* __restrict__ bDeltaCoeffs,
    const ofscalar* __restrict__ bMagSf,
    const oflabel* __restrict__ bFaceCells,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bNbrFace,
    const oflabel* __restrict__ bKind,
    const ofscalar* __restrict__ fr,
    const oflabel* __restrict__ uKind,
    ofscalar gx,
    ofscalar gy,
    ofscalar gz,
    oflabel nbf
)
{
    OFGPU_STEP(gx); OFGPU_STEP(gy); OFGPU_STEP(gz);
    const oflabel i = OFGPU_TID;
    if (i >= nbf) return;
    if (igFluxIsPrescribed(bKind[i], fr[i], uKind[i])) return;

    const ofvec3 x = bCf[i];
    const ofscalar atFace = gx*x.x + gy*x.y + gz*x.z;
    const oflabel N = bNbrCell[i], j = bNbrFace[i];
    if (N < 0 || j < 0)
    {
        bphib[i] -= atFace*snGradRhoMagSf[i];
        return;
    }

    // The face's stored rho is the couple's interpolated one: the jump is
    // taken from the two cells, as p_rgh's own coefficient takes it.
    const oflabel P = bFaceCells[i];
    const ofvec3 y = bCf[j];
    const ofscalar across = atFace - (gx*y.x + gy*y.y + gz*y.z);
    bphib[i] -= bDeltaCoeffs[i]*(rho[N] - rho[P])*bMagSf[i]*facePotential
    (
        gh[P], weight[P], gh[N] + across, weight[N], atFace
    );
}
