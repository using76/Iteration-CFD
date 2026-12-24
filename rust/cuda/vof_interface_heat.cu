// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  vof_interface_heat.cu - evaporation and condensation from the heat that
  reaches the interface (SLO-02, SPEC-LIT section 20.16).

  Written from:
    ofgpu SPEC-LIT.md section 20.16, which derives every expression below;
      section 20.15 for the plane of a cell and where it cuts a face's line;
      section 20.8 for the mass source's place in the alpha sub-cycle
    I. Tanasawa, Adv. Heat Transfer 21 (1991) 55 - cited, NOT read: the
      kinetic resistance of an interface, linearised about saturation
    O. Kartuzova, M. Kassemi, AIAA SciTech 2024, NTRS 20230017517, eq. (9) -
      the Schrage flux
  No GPL-licensed source was consulted.

  Temperatures are measured from T_sat: th = T - T_sat. Masses are kg, + for
  evaporation. Gather only: a face reads its two cells, a cell sums over its
  own faces in the mesh's fixed CSR order. No atomic, no reduction. Loaded by
  Vof::enable_phase_change for InterfaceHeat alone.

  The links of a face (one array each on the internal and the boundary faces;
  for a boundary face P is its cell and N the couple's other one):
      side      1: P is liquid; -1: N is; 0: the interface does not cross
      aP, aN    W/K to the interface from P and from N
      across    W/K from P to N past it (0 with kinetics none)
      area      |Sf| |n . e|, m^2
      ref       the temperature the kinetics pull T_G to, from T_sat, K
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

//- PatchKind::Empty in src/mesh.rs.
#define OFPATCH_EMPTY 2
//- `kinetics` in src/vof_interface_heat.rs.
#define IH_NONE 0
#define IH_SCHRAGE 2

OFGPU_DEV ofscalar ihAbs(ofscalar a) { return a < 0 ? -a : a; }
OFGPU_DEV ofscalar ihClamp01(ofscalar a)
{
    return a < 0 ? (ofscalar)0 : (a > (ofscalar)1 ? (ofscalar)1 : a);
}

//- (20.15g): where the interface cuts x_P + s d and its normal n there. A
//  face between two pure cells is the interface itself, at s = atFace.
OFGPU_DEV void ihCrossing
(
    ofscalar& s, ofvec3& n,
    ofscalar aP, ofscalar aN,
    const ofvec3& nP, ofscalar dP, const ofvec3& nN, ofscalar dN,
    const ofvec3& d, ofscalar magD, ofscalar atFace
)
{
    const ofscalar least = (ofscalar)1e-6*magD;
    const ofscalar cP = dot3(nP, d), cN = dot3(nN, d);
    const bool hP = ihAbs(cP) > least, hN = ihAbs(cN) > least;
    const ofscalar sP = hP ? ihClamp01(dP/cP) : (ofscalar)0;
    const ofscalar sN = hN ? ihClamp01((ofscalar)1 + dN/cN) : (ofscalar)0;
    const ofscalar eP = ihAbs(aP - (ofscalar)0.5), eN = ihAbs(aN - (ofscalar)0.5);

    if (hP && hN && eP == eN)
    {
        s = (ofscalar)0.5*(sP + sN);
        n = mkvec(nP.x + nN.x, nP.y + nN.y, nP.z + nN.z);
        const ofscalar m = sqrt(dot3(n, n));
        if (m > 0) { n.x /= m; n.y /= m; n.z /= m; } else { n = nP; }
        return;
    }
    if (hP && (!hN || eP < eN)) { s = sP; n = nP; return; }
    if (hN) { s = sN; n = nN; return; }
    const ofscalar r = (ofscalar)1/(aP >= (ofscalar)0.5 ? magD : -magD);
    s = atFace;
    n = mkvec(r*d.x, r*d.y, r*d.z);
}

struct IhLink { oflabel side; ofscalar aP, aN, across, area, ref; };

//- The conductances of one crossing face. hi is Tanasawa's h_i; for
//  Schrage flux = L K p_ref/sqrt(T_sat) and B = L M/R (20.16g).
OFGPU_DEV IhLink ihLink
(
    ofscalar alP, ofscalar alN,
    const ofvec3& nP, ofscalar dP, const ofvec3& nN, ofscalar dN,
    const ofvec3& d, const ofvec3& S, ofscalar atFace,
    ofscalar kP, ofscalar kN, ofscalar thP, ofscalar thN,
    oflabel kinetics, ofscalar hi, ofscalar flux, ofscalar B, ofscalar Tsat
)
{
    IhLink l;
    l.side = 0; l.aP = 0; l.aN = 0; l.across = 0; l.area = 0; l.ref = 0;
    const bool liqP = alP >= (ofscalar)0.5;
    if (liqP == (alN >= (ofscalar)0.5)) return l;

    const ofscalar magD = sqrt(dot3(d, d)), magS = sqrt(dot3(S, S));
    ofscalar s;
    ofvec3 n;
    ihCrossing(s, n, alP, alN, nP, dP, nN, dN, d, magD, atFace);
    const ofscalar least = (ofscalar)1e-3;
    const ofscalar gP = kP*magS/(ofmax_(s, least)*magD);
    const ofscalar gN = kN*magS/(ofmax_((ofscalar)1 - s, least)*magD);

    l.side = liqP ? 1 : -1;
    l.area = ihAbs(dot3(n, S));
    if (kinetics == IH_NONE) { l.aP = gP; l.aN = gN; return l; }

    ofscalar h = hi;
    if (kinetics == IH_SCHRAGE)
    {
        // L m''(T_G) = flux (exp(B (1/T_sat - 1/T_G)) sqrt(T_sat/T_G) -
        // sqrt(T_sat/T_v)): Newton on the balance of the face at the
        // temperatures given, then the tangent there.
        const ofscalar gas = sqrt(Tsat/(Tsat + (liqP ? thN : thP)));
        const ofscalar in = gP*thP + gN*thN, g = gP + gN;
        ofscalar tg = 0, q = 0;
        for (int k = 0; k < 30; ++k)
        {
            const ofscalar T = Tsat + tg;
            const ofscalar e = flux*exp(B*tg/(Tsat*T))*sqrt(Tsat/T);
            q = e - flux*gas;
            h = e*(B/(T*T) - (ofscalar)0.5/T);
            const ofscalar step = (in - g*tg - l.area*q)/(g + l.area*h);
            const ofscalar most = (ofscalar)0.1*Tsat;
            const ofscalar by = step > most ? most : (step < -most ? -most : step);
            if (k == 29 || ihAbs(by) <= (ofscalar)1e-14*Tsat) break;
            tg += by;
        }
        l.ref = tg - q/h;
    }
    const ofscalar gi = h*l.area;
    const ofscalar r = (ofscalar)1/(gP + gN + gi);
    l.aP = gP*gi*r;
    l.aN = gN*gi*r;
    l.across = gP*gN*r;
    return l;
}

//- The conductivity of cell c's own phase, with rho cp nu_t/Prt of it.
OFGPU_DEV ofscalar ihConductivity
(
    ofscalar al, ofscalar k1, ofscalar k2, ofscalar t1, ofscalar t2,
    const ofscalar* __restrict__ nut, oflabel c, oflabel useNut
)
{
    const bool liq = al >= (ofscalar)0.5;
    const ofscalar k = liq ? k1 : k2;
    return useNut ? k + (liq ? t1 : t2)*nut[c] : k;
}


// ==========================================================================
//  (20.16b), (20.16c) - the links, and what they take out of the energy
//  equation's own coefficients: the face's laplacian coefficient becomes
//  `across`, and its heat-capacity flux, which carries T_sat, th = 0, is 0
// ==========================================================================
extern "C" __global__ void vofIhLinks
(
    oflabel* __restrict__ side,
    ofscalar* __restrict__ aP,
    ofscalar* __restrict__ aN,
    ofscalar* __restrict__ across,
    ofscalar* __restrict__ area,
    ofscalar* __restrict__ ref,
    ofscalar* __restrict__ kMagSf,
    ofscalar* __restrict__ rhoCpPhi,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ th,
    const ofvec3* __restrict__ normal,
    const ofscalar* __restrict__ dist,
    const ofscalar* __restrict__ nut,
    const ofvec3* __restrict__ C,
    const ofvec3* __restrict__ Sf,
    const ofscalar* __restrict__ weights,
    const ofscalar* __restrict__ deltaCoeffs,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    ofscalar k1, ofscalar k2, ofscalar t1, ofscalar t2,
    oflabel useNut,
    oflabel kinetics, ofscalar hi, ofscalar flux, ofscalar B, ofscalar Tsat,
    oflabel n
)
{
    const oflabel f = OFGPU_TID;
    if (f >= n) return;

    const oflabel P = owner[f], N = neighbour[f];
    const ofvec3 x = C[P], y = C[N];
    const IhLink l = ihLink
    (
        alpha[P], alpha[N], normal[P], dist[P], normal[N], dist[N],
        mkvec(y.x - x.x, y.y - x.y, y.z - x.z), Sf[f], (ofscalar)1 - weights[f],
        ihConductivity(alpha[P], k1, k2, t1, t2, nut, P, useNut),
        ihConductivity(alpha[N], k1, k2, t1, t2, nut, N, useNut),
        th[P], th[N], kinetics, hi, flux, B, Tsat
    );
    side[f] = l.side;
    aP[f] = l.aP; aN[f] = l.aN; across[f] = l.across; area[f] = l.area; ref[f] = l.ref;
    if (l.side == 0) return;
    kMagSf[f] = l.across/deltaCoeffs[f];
    rhoCpPhi[f] = 0;
}

//- The same through a couple. Every other boundary face has no link.
extern "C" __global__ void vofIhLinksBoundary
(
    oflabel* __restrict__ side,
    ofscalar* __restrict__ aP,
    ofscalar* __restrict__ aN,
    ofscalar* __restrict__ across,
    ofscalar* __restrict__ area,
    ofscalar* __restrict__ ref,
    ofscalar* __restrict__ kMagSf,
    ofscalar* __restrict__ rhoCpPhi,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ th,
    const ofvec3* __restrict__ normal,
    const ofscalar* __restrict__ dist,
    const ofscalar* __restrict__ nut,
    const ofvec3* __restrict__ C,
    const ofvec3* __restrict__ bSf,
    const ofvec3* __restrict__ bCf,
    const ofscalar* __restrict__ bWeights,
    const ofscalar* __restrict__ bDeltaCoeffs,
    const oflabel* __restrict__ bFaceCells,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bNbrFace,
    ofscalar k1, ofscalar k2, ofscalar t1, ofscalar t2,
    oflabel useNut,
    oflabel kinetics, ofscalar hi, ofscalar flux, ofscalar B, ofscalar Tsat,
    oflabel n
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n) return;

    side[i] = 0;
    aP[i] = 0; aN[i] = 0; across[i] = 0; area[i] = 0; ref[i] = 0;
    const oflabel P = bFaceCells[i], N = bNbrCell[i], j = bNbrFace[i];
    if (N < 0 || j < 0) return;

    const ofvec3 x = C[P], y = C[N], p = bCf[i], q = bCf[j];
    const IhLink l = ihLink
    (
        alpha[P], alpha[N], normal[P], dist[P], normal[N], dist[N],
        mkvec(p.x - x.x + y.x - q.x, p.y - x.y + y.y - q.y, p.z - x.z + y.z - q.z),
        bSf[i], (ofscalar)1 - bWeights[i],
        ihConductivity(alpha[P], k1, k2, t1, t2, nut, P, useNut),
        ihConductivity(alpha[N], k1, k2, t1, t2, nut, N, useNut),
        th[P], th[N], kinetics, hi, flux, B, Tsat
    );
    if (l.side == 0) return;
    side[i] = l.side;
    aP[i] = l.aP; aN[i] = l.aN; across[i] = l.across; area[i] = l.area; ref[i] = l.ref;
    kMagSf[i] = l.across/bDeltaCoeffs[i];
    rhoCpPhi[i] = 0;
}


// ==========================================================================
//  T measured from T_sat, and back
// ==========================================================================

//- th = T - T_sat, but th stays where T is still what it was written as:
//  T_sat + th rounds, and a slow warming would be lost in it under single.
extern "C" __global__ void vofIhShift
(
    ofscalar* __restrict__ th,
    const ofscalar* __restrict__ T,
    ofscalar Tsat,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    if (T[c] != Tsat + th[c]) th[c] = T[c] - Tsat;
}

extern "C" __global__ void vofIhUnshift
(
    ofscalar* __restrict__ T,
    const ofscalar* __restrict__ th,
    ofscalar Tsat,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    T[c] = Tsat + th[c];
}


// ==========================================================================
//  (20.16d) - the links' rows: diag_c += sum_f a, source_c += sum_f a ref
// ==========================================================================
extern "C" __global__ void vofIhRows
(
    ofscalar* __restrict__ diag,
    ofscalar* __restrict__ source,
    const ofscalar* __restrict__ aP,
    const ofscalar* __restrict__ aN,
    const ofscalar* __restrict__ ref,
    const ofscalar* __restrict__ baP,
    const ofscalar* __restrict__ bref,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    ofscalar a = 0, b = 0;
    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        const oflabel f = cfFace[j];
        const ofscalar g = cfOwn[j] ? aP[f] : aN[f];
        a += g;
        b += g*ref[f];
    }
    for (oflabel j = bcfOffset[c]; j < bcfOffset[c + 1]; ++j)
    {
        const oflabel i = bcfFace[j];
        a += baP[i];
        b += baP[i]*bref[i];
    }
    diag[c] += a;
    source[c] += b;
}


// ==========================================================================
//  (20.16e) - the heat each crossing face used, as a mass, on the cell that
//  gives it first: the gas side of an evaporating face, the liquid side of a
//  condensing one
//
//      found_c = sum_f (aP (th_P - ref) + aN (th_N - ref)) dt/L
//      pend_c  = left_c + found_c
// ==========================================================================
extern "C" __global__ void vofIhFound
(
    ofscalar* __restrict__ pend,
    ofscalar* __restrict__ found,
    const ofscalar* __restrict__ left,
    const ofscalar* __restrict__ th,
    const oflabel* __restrict__ side,
    const ofscalar* __restrict__ aP,
    const ofscalar* __restrict__ aN,
    const ofscalar* __restrict__ ref,
    const oflabel* __restrict__ bside,
    const ofscalar* __restrict__ baP,
    const ofscalar* __restrict__ baN,
    const ofscalar* __restrict__ bref,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar dtByL,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    ofscalar q = 0;
    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        const oflabel f = cfFace[j];
        if (side[f] == 0) continue;
        const ofscalar Q = aP[f]*(th[owner[f]] - ref[f]) + aN[f]*(th[neighbour[f]] - ref[f]);
        const bool liquid = cfOwn[j] ? side[f] > 0 : side[f] < 0;
        if ((Q > 0) != liquid) q += Q;
    }
    for (oflabel j = bcfOffset[c]; j < bcfOffset[c + 1]; ++j)
    {
        const oflabel i = bcfFace[j];
        if (bside[i] == 0) continue;
        const ofscalar Q = baP[i]*(th[c] - bref[i]) + baN[i]*(th[bNbrCell[i]] - bref[i]);
        if ((Q > 0) != (bside[i] > 0)) q += Q;
    }
    found[c] = q*dtByL;
    pend[c] = left[c] + found[c];
}


// ==========================================================================
//  (20.16f) - what a cell cannot give or take goes through its crossing
//  faces to the other side, by their areas
// ==========================================================================

//- want = what the cell keeps; over = the rest per unit of crossing area.
extern "C" __global__ void vofIhKeep
(
    ofscalar* __restrict__ want,
    ofscalar* __restrict__ over,
    const ofscalar* __restrict__ pend,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ V,
    const oflabel* __restrict__ side,
    const ofscalar* __restrict__ area,
    const oflabel* __restrict__ bside,
    const ofscalar* __restrict__ barea,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar rho1,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    const ofscalar m = pend[c], a = ihClamp01(alpha[c]);
    want[c] = m;
    over[c] = 0;
    // Evaporation leaves the gas side of the interface only, condensation the
    // liquid side only: a cell already on the other side keeps what it has.
    if (m == 0 || (m > 0) == (alpha[c] >= (ofscalar)0.5)) return;
    const ofscalar room = rho1*V[c]*(m > 0 ? a : (ofscalar)1 - a);
    if (ihAbs(m) <= room) return;

    ofscalar w = 0;
    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        if (side[cfFace[j]] != 0) w += area[cfFace[j]];
    }
    for (oflabel j = bcfOffset[c]; j < bcfOffset[c + 1]; ++j)
    {
        if (bside[bcfFace[j]] != 0) w += barea[bcfFace[j]];
    }
    if (!(w > 0)) return;
    want[c] = m > 0 ? room : -room;
    over[c] = (m - want[c])/w;
}

//- want += what the cells across the crossing faces could not keep.
extern "C" __global__ void vofIhSpill
(
    ofscalar* __restrict__ want,
    const ofscalar* __restrict__ over,
    const oflabel* __restrict__ side,
    const ofscalar* __restrict__ area,
    const oflabel* __restrict__ bside,
    const ofscalar* __restrict__ barea,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bNbrFace,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    ofscalar m = 0;
    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        const oflabel f = cfFace[j];
        if (side[f] != 0) m += area[f]*over[cfOwn[j] ? neighbour[f] : owner[f]];
    }
    for (oflabel j = bcfOffset[c]; j < bcfOffset[c + 1]; ++j)
    {
        const oflabel i = bcfFace[j];
        // The couple's own area, which its cell divided by.
        if (bside[i] != 0) m += barea[bNbrFace[i]]*over[bNbrCell[i]];
    }
    want[c] += m;
}


// ==========================================================================
//  20.8's hook with a mass given instead of two coefficients
// ==========================================================================

//- The dilatation Courant number, of what the cell can give or take now.
extern "C" __global__ void vofIhCourant
(
    ofscalar* __restrict__ co,
    const ofscalar* __restrict__ want,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ V,
    ofscalar rho1,
    ofscalar kpcByDt,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    const ofscalar a = ihClamp01(alpha[c]);
    const ofscalar room = rho1*V[c]*(want[c] > 0 ? a : (ofscalar)1 - a);
    co[c] = ofmax_(co[c], ofmin_(ihAbs(want[c]), room)/V[c]*kpcByDt);
}

//- One sub-cycle's source, `share` of what is left, within the cell's room.
//  What it takes is exactly what mdot (kg/(m^3 s), + for condensation, over
//  the whole step) records and `left` loses.
extern "C" __global__ void vofIhSource
(
    ofscalar* __restrict__ alpha,
    ofscalar* __restrict__ mdot,
    ofscalar* __restrict__ left,
    const ofscalar* __restrict__ V,
    ofscalar rho1,
    ofscalar share,
    ofscalar rDeltaT,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    const ofscalar m = left[c];
    if (m == 0) return;
    const ofscalar full = rho1*V[c], a = ihClamp01(alpha[c]);
    const ofscalar room = full*(m > 0 ? a : (ofscalar)1 - a);
    ofscalar take = share*m;
    if (ihAbs(take) > room) take = m > 0 ? room : -room;

    // What alpha can hold of it: under single a small mass rounds away, and
    // stays owed until there is enough of it.
    const ofscalar now = alpha[c] - take/full;
    take = (alpha[c] - now)*full;
    alpha[c] = now;
    mdot[c] -= take*rDeltaT/V[c];
    left[c] = m - take;
}


// ==========================================================================
//  The history's sums (20.16h), per cell: the heat that reaches the interface
//  from this side of it, on its liquid and on its gas cells, and the area,
//  counted once, on the liquid ones
// ==========================================================================
extern "C" __global__ void vofIhMeasure
(
    ofscalar* __restrict__ fromLiquid,
    ofscalar* __restrict__ fromGas,
    ofscalar* __restrict__ cellArea,
    const ofscalar* __restrict__ th,
    const oflabel* __restrict__ side,
    const ofscalar* __restrict__ aP,
    const ofscalar* __restrict__ aN,
    const ofscalar* __restrict__ across,
    const ofscalar* __restrict__ area,
    const ofscalar* __restrict__ ref,
    const oflabel* __restrict__ bside,
    const ofscalar* __restrict__ baP,
    const ofscalar* __restrict__ bacross,
    const ofscalar* __restrict__ barea,
    const ofscalar* __restrict__ bref,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    ofscalar ql = 0, qg = 0, A = 0;
    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        const oflabel f = cfFace[j];
        if (side[f] == 0) continue;
        const bool own = cfOwn[j] != 0;
        const ofscalar q = (own ? aP[f] : aN[f])*(th[c] - ref[f])
            + across[f]*(th[c] - th[own ? neighbour[f] : owner[f]]);
        if (own ? side[f] > 0 : side[f] < 0) { ql += q; A += area[f]; } else { qg += q; }
    }
    for (oflabel j = bcfOffset[c]; j < bcfOffset[c + 1]; ++j)
    {
        const oflabel i = bcfFace[j];
        if (bside[i] == 0) continue;
        const ofscalar q = baP[i]*(th[c] - bref[i]) + bacross[i]*(th[c] - th[bNbrCell[i]]);
        if (bside[i] > 0) { ql += q; A += barea[i]; } else { qg += q; }
    }
    fromLiquid[c] = ql;
    fromGas[c] = qg;
    cellArea[c] = A;
}

//- x = V alpha th, for the mean superheat of the liquid.
extern "C" __global__ void vofIhLiquidHeat
(
    ofscalar* __restrict__ x,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ th,
    const ofscalar* __restrict__ V,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    x[c] = V[c]*alpha[c]*th[c];
}
