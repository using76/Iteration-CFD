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

  Each phase has its own temperature, measured from T_sat: th[0] of the liquid
  and th[1] of the gas, on every cell that holds the phase (SLO-02b). A cell is
  a majority cell of the phase whose fraction is the larger, the liquid at
  1/2. Masses are kg, + for evaporation. Gather only: a face reads its two
  cells, a cell sums over its own faces in the mesh's fixed CSR order. No
  atomic, no reduction. Loaded by Vof::enable_phase_change for InterfaceHeat
  alone.

  The links of a face (one array each on the internal and the boundary faces;
  for a boundary face P is its cell and N the couple's other one):
      side      1: P is liquid; -1: N is; 0: the interface does not cross
      s         where the interface cuts the line from P to N, in [0, 1]
      aP, aN    W/K to the interface from P and from N, each from its own phase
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

//- The surface of a tank whose gas has a pressure of its own is not at 0 but
//  where cuda/vof_gas_space.cu says, which defines these otherwise and includes
//  this file (SLO-05, section 20.21). `gas` is 1 for the gas's side.
#ifndef IH_CLOSED_TANK
#define IH_ABOVE(gas, t) (t)        // th less the surface's
#define IH_REF(gas, r) r            // `ref`, from th's own zero
#define IH_THIN(gas)                // the start's density over that of now
#define IH_WHOLE(gas)               // the reverse, for W of what a row has
#define IH_WIDE                     // the root of IH_THIN(1)
#define IH_OFF                      // what the gas's th leaves out of T
#define IH_OFF_BACK
#define IH_BY_LATENT                // the start's latent heat over that of now
#define IH_GIVEN_UP(source, gives)
#define IH_PHASE_PARAM
#define IH_OFF_OF(gas)
#define IH_LINE_ARG
#define IH_ROOT_PARAMS
#define IH_ROOT_ARGS(P, N)
#define IH_GAS_ROOT(r, liqP) r
#define IH_START_PARAM
#define IH_START_ARG
#define IH_GAS_START(r0, l) r0
#define IH_AGE_PARAMS
#endif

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

//- (20.17b): the distance over which the mean of a layer of the phase, L deep
//  along the face's line, conducts to the surface there; c = |n . e| and w =
//  sqrt(a tau). L/2 for a layer far thicker than the depth. The series is
//  that of the bracket, whose two terms cancel for a small xi.
OFGPU_DEV ofscalar ihLayer(ofscalar L, ofscalar c, ofscalar w)
{
    const ofscalar x = L*c/((ofscalar)2*w), y = x*x;
    if (!(x >= (ofscalar)0.5))
    {
        static const double a[10] =
        {
            1.0, -1.0/6, 1.0/30, -1.0/168, 1.0/1080, -1.0/7920, 1.0/65520, -1.0/604800, 1.0/6168960, -1.0/68947200
        };
        ofscalar sum = (ofscalar)a[9];
        for (int i = 8; i >= 0; --i) sum = sum*y + (ofscalar)a[i];
        return (ofscalar)0.5*L*sum;
    }
    const ofscalar rootPi = (ofscalar)1.7724538509055160273;
    return rootPi*w/c*(erf(x) + expm1(-y)/(x*rootPi));
}

//- What the law knows of a side: its liquid's or gas's mean in the face's two
//  cells, which are one volume, at the step's start; the temperature far from
//  the surface (0: not known); sqrt(a tau) at the step's start.
struct IhFar { ofscalar mean, far, w0; };

OFGPU_DEV IhFar ihFar(ofscalar vP, ofscalar tP, ofscalar vN, ofscalar tN, ofscalar far, ofscalar w0)
{
    IhFar q;
    q.mean = (vP*tP + vN*tN)/(vP + vN);
    q.far = far;
    q.w0 = w0;
    return q;
}

//- (20.17j): the part of the conductance that keeps a side to the law's flux
//  for the far temperature: the mean the law has at the step's start over the
//  one that is there, 1 at most.
OFGPU_DEV ofscalar ihCut(const IhFar& q, ofscalar L, ofscalar c)
{
    if (!(q.mean*q.far > 0)) return 1;
    const ofscalar rootPi = (ofscalar)1.7724538509055160273;
    const ofscalar G = q.w0 > 0 ? ihLayer(L, c, q.w0)*c/(rootPi*q.w0) : (ofscalar)1;
    return ofmin_(G*q.far/q.mean, (ofscalar)1);
}

struct IhLink { oflabel side; ofscalar s, aP, aN, across, area, ref; };

//- The conductances of one crossing face (20.16a): a majority cell and what
//  lies past the face are one volume, whose mean stands (s + 1/2)/2 |d| from
//  the surface. hi is Tanasawa's h_i; for Schrage flux = L K p_ref/sqrt(T_sat)
//  and B = L M/R (20.16i). With `layer` the distance is (20.17b)'s: rP, rN
//  the root of each cell's age and aL, aG that of each phase's diffusivity.
OFGPU_DEV IhLink ihLink
(
    ofscalar alP, ofscalar alN,
    const ofvec3& nP, ofscalar dP, const ofvec3& nN, ofscalar dN,
    const ofvec3& d, const ofvec3& S, ofscalar atFace,
    ofscalar kP, ofscalar kN, ofscalar thP, ofscalar thN,
    oflabel kinetics, ofscalar hi, ofscalar flux, ofscalar B, ofscalar Tsat,
    oflabel layer, ofscalar rP, ofscalar rN, ofscalar aL, ofscalar aG,
    const IhFar& liquid, const IhFar& gas IH_ROOT_PARAMS
)
{
    IhLink l;
    l.side = 0; l.s = 0; l.aP = 0; l.aN = 0; l.across = 0; l.area = 0; l.ref = 0;
    const bool liqP = alP >= (ofscalar)0.5;
    if (liqP == (alN >= (ofscalar)0.5)) return l;

    const ofscalar magD = sqrt(dot3(d, d)), magS = sqrt(dot3(S, S));
    ofscalar s;
    ofvec3 n;
    ihCrossing(s, n, alP, alN, nP, dP, nN, dN, d, magD, atFace);
    const ofscalar half = (ofscalar)0.5;
    ofscalar gP = kP*magS/(half*(s + half)*magD);
    ofscalar gN = kN*magS/(half*((ofscalar)1 - s + half)*magD);
    if (layer)
    {
        // The liquid's cell of the face is one of the surface's (20.17d).
        const ofscalar r = liqP ? rP : rN, c = ihAbs(dot3(n, d))/magD;
        const ofscalar lP = (s + half)*magD, lN = ((ofscalar)1 - s + half)*magD;
        gP = kP*magS/ihLayer(lP, c, (liqP ? aL : aG)*(liqP ? r : IH_GAS_ROOT(r, liqP)))*ihCut(liqP ? liquid : gas, lP, c);
        gN = kN*magS/ihLayer(lN, c, (liqP ? aG : aL)*(liqP ? IH_GAS_ROOT(r, liqP) : r))*ihCut(liqP ? gas : liquid, lN, c);
    }

    l.side = liqP ? 1 : -1;
    l.s = s;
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

//- (20.17l): the part of the surface that passes heat, IL_SHARE of
//  cuda/vof_interface_layer.cu. The surface's area stays whole.
#define IH_SHARE 7
OFGPU_DEV void ihShare(IhLink& l, double share)
{
    const ofscalar q = (ofscalar)share;
    l.aP *= q; l.aN *= q; l.across *= q;
}

//- Both sides of the face of P and N, for ihCut. `far` and `start`, the
//  root of the age at the step's start, are of the cells; the age is that of
//  the liquid's cell for both.
OFGPU_DEV void ihSides
(
    IhFar& liquid, IhFar& gas,
    const ofscalar* __restrict__ alpha, const ofscalar* __restrict__ thL, const ofscalar* __restrict__ thG,
    const ofscalar* __restrict__ far, const ofscalar* __restrict__ start,
    ofscalar aL, ofscalar aG, oflabel P, oflabel N IH_START_PARAM
)
{
    const bool liqP = alpha[P] >= (ofscalar)0.5;
    const oflabel l = liqP ? P : N, g = liqP ? N : P;
    const ofscalar r0 = start[l];
    const ofscalar vP = alpha[P], vN = alpha[N];
    liquid = ihFar(vP, IH_ABOVE(0, thL[P]), vN, IH_ABOVE(0, thL[N]), far[l], aL*r0);
    gas = ihFar
    (
        (ofscalar)1 - vP, IH_ABOVE(1, thG[P]), (ofscalar)1 - vN, IH_ABOVE(1, thG[N]), far[g], aG*IH_GAS_START(r0, l)
    );
}

//- The conductivity of cell c's own phase, with rho cp nu_t/Prt of it.
OFGPU_DEV ofscalar ihConductivity
(
    ofscalar al, ofscalar k1, ofscalar k2, ofscalar t1, ofscalar t2,
    const ofscalar* __restrict__ nut, oflabel c, oflabel useNut
)
{
    const bool liq = al >= (ofscalar)0.5;
    const ofscalar k = liq ? k1 : k2 IH_THIN(1);
    return useNut ? k + (liq ? t1 : t2)*nut[c] : k;
}

//- T - T_sat of the phase cell c is a majority cell of.
OFGPU_DEV ofscalar ihOwn
(
    const ofscalar* __restrict__ alpha, const ofscalar* __restrict__ thL, const ofscalar* __restrict__ thG, oflabel c
)
{
    return alpha[c] >= (ofscalar)0.5 ? thL[c] : thG[c];
}


// ==========================================================================
//  (20.16a), (20.16b) - the links
// ==========================================================================
extern "C" __global__ void vofIhLinks
(
    oflabel* __restrict__ side,
    ofscalar* __restrict__ s,
    ofscalar* __restrict__ aP,
    ofscalar* __restrict__ aN,
    ofscalar* __restrict__ across,
    ofscalar* __restrict__ area,
    ofscalar* __restrict__ ref,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofvec3* __restrict__ normal,
    const ofscalar* __restrict__ dist,
    const ofscalar* __restrict__ nut,
    const ofvec3* __restrict__ C,
    const ofvec3* __restrict__ Sf,
    const ofscalar* __restrict__ weights,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    ofscalar k1, ofscalar k2, ofscalar t1, ofscalar t2,
    oflabel useNut,
    oflabel kinetics, ofscalar hi, ofscalar flux, ofscalar B, ofscalar Tsat,
    oflabel layer, const ofscalar* __restrict__ root, ofscalar aL, ofscalar aG,
    const ofscalar* __restrict__ far, const ofscalar* __restrict__ start,
    const double* __restrict__ energy,
    oflabel n IH_AGE_PARAMS
)
{
    const oflabel f = OFGPU_TID;
    if (f >= n) return;

    const oflabel P = owner[f], N = neighbour[f];
    const ofvec3 x = C[P], y = C[N];
    IhFar liquid = { 0, 0, 0 }, gas = { 0, 0, 0 };
    if (layer && (alpha[P] >= (ofscalar)0.5) != (alpha[N] >= (ofscalar)0.5))
        ihSides(liquid, gas, alpha, thL, thG, far, start, aL, aG IH_WIDE, P, N IH_START_ARG);
    IhLink l = ihLink
    (
        alpha[P], alpha[N], normal[P], dist[P], normal[N], dist[N],
        mkvec(y.x - x.x, y.y - x.y, y.z - x.z), Sf[f], (ofscalar)1 - weights[f],
        ihConductivity(alpha[P], k1, k2, t1, t2, nut, P, useNut),
        ihConductivity(alpha[N], k1, k2, t1, t2, nut, N, useNut),
        ihOwn(alpha, thL, thG, P), ihOwn(alpha, thL, thG, N), kinetics, hi, flux, B, Tsat,
        layer, root[P], root[N], aL, aG IH_WIDE, liquid, gas IH_ROOT_ARGS(P, N)
    );
    if (layer) ihShare(l, energy[IH_SHARE]);
    side[f] = l.side; s[f] = l.s;
    aP[f] = l.aP; aN[f] = l.aN; across[f] = l.across; area[f] = l.area; ref[f] = l.ref;
}

//- The same through a couple. Every other boundary face has no link.
extern "C" __global__ void vofIhLinksBoundary
(
    oflabel* __restrict__ side,
    ofscalar* __restrict__ s,
    ofscalar* __restrict__ aP,
    ofscalar* __restrict__ aN,
    ofscalar* __restrict__ across,
    ofscalar* __restrict__ area,
    ofscalar* __restrict__ ref,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofvec3* __restrict__ normal,
    const ofscalar* __restrict__ dist,
    const ofscalar* __restrict__ nut,
    const ofvec3* __restrict__ C,
    const ofvec3* __restrict__ bSf,
    const ofvec3* __restrict__ bCf,
    const ofscalar* __restrict__ bWeights,
    const oflabel* __restrict__ bFaceCells,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bNbrFace,
    ofscalar k1, ofscalar k2, ofscalar t1, ofscalar t2,
    oflabel useNut,
    oflabel kinetics, ofscalar hi, ofscalar flux, ofscalar B, ofscalar Tsat,
    oflabel layer, const ofscalar* __restrict__ root, ofscalar aL, ofscalar aG,
    const ofscalar* __restrict__ far, const ofscalar* __restrict__ start,
    const double* __restrict__ energy,
    oflabel n IH_AGE_PARAMS
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n) return;

    side[i] = 0; s[i] = 0;
    aP[i] = 0; aN[i] = 0; across[i] = 0; area[i] = 0; ref[i] = 0;
    const oflabel P = bFaceCells[i], N = bNbrCell[i], j = bNbrFace[i];
    if (N < 0 || j < 0) return;

    const ofvec3 x = C[P], y = C[N], p = bCf[i], q = bCf[j];
    IhFar liquid = { 0, 0, 0 }, gas = { 0, 0, 0 };
    if (layer && (alpha[P] >= (ofscalar)0.5) != (alpha[N] >= (ofscalar)0.5))
        ihSides(liquid, gas, alpha, thL, thG, far, start, aL, aG IH_WIDE, P, N IH_START_ARG);
    IhLink l = ihLink
    (
        alpha[P], alpha[N], normal[P], dist[P], normal[N], dist[N],
        mkvec(p.x - x.x + y.x - q.x, p.y - x.y + y.y - q.y, p.z - x.z + y.z - q.z),
        bSf[i], (ofscalar)1 - bWeights[i],
        ihConductivity(alpha[P], k1, k2, t1, t2, nut, P, useNut),
        ihConductivity(alpha[N], k1, k2, t1, t2, nut, N, useNut),
        ihOwn(alpha, thL, thG, P), ihOwn(alpha, thL, thG, N), kinetics, hi, flux, B, Tsat,
        layer, root[P], root[N], aL, aG IH_WIDE, liquid, gas IH_ROOT_ARGS(P, N)
    );
    if (layer) ihShare(l, energy[IH_SHARE]);
    side[i] = l.side; s[i] = l.s;
    aP[i] = l.aP; aN[i] = l.aN; across[i] = l.across; area[i] = l.area; ref[i] = l.ref;
}


// ==========================================================================
//  T measured from T_sat, for each phase, and back
// ==========================================================================

//- Where T is not what the last solve wrote, a caller wrote it: both phases
//  take it. Elsewhere th keeps the digits T_sat + th rounds away.
extern "C" __global__ void vofIhRead
(
    ofscalar* __restrict__ thL,
    ofscalar* __restrict__ thG,
    ofscalar* __restrict__ written,
    const ofscalar* __restrict__ T,
    ofscalar Tsat,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n || T[c] == written[c]) return;
    thL[c] = T[c] - Tsat;
    thG[c] = thL[c] IH_OFF;
    written[c] = T[c];
}

//- th = T - T_sat, of the boundary's reference values.
extern "C" __global__ void vofIhShift
(
    ofscalar* __restrict__ th,
    const ofscalar* __restrict__ T,
    ofscalar Tsat,
    oflabel n IH_PHASE_PARAM
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n) return;
    th[i] = T[i] - Tsat IH_OFF_OF(gas);
}

//- (20.16g): the mixture's T, by the heat capacities the two phases hold.
extern "C" __global__ void vofIhWrite
(
    ofscalar* __restrict__ T,
    ofscalar* __restrict__ written,
    const ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofscalar* __restrict__ rcL,
    const ofscalar* __restrict__ rcG,
    ofscalar Tsat,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    T[c] = Tsat + (rcL[c]*thL[c] + rcG[c]*(thG[c] IH_OFF_BACK))/(rcL[c] + rcG[c]);
    written[c] = T[c];
}


// ==========================================================================
//  (20.16e) - the conduction of one phase. Between two of its majority cells
//  its own; on a face with a minority cell, a tie that makes the two cells one
//  temperature: by the smaller of what they hold and, between a minority cell
//  and a majority one, by the mass phase change takes out of the first. What
//  changes phase leaves at T_sat, so its superheat stays behind, and a cell
//  that is nearly emptied cannot hold it.
// ==========================================================================
#define IH_TIE 100

//- Is cell c a majority cell of the phase?
OFGPU_DEV bool ihMajority(const ofscalar* __restrict__ alpha, oflabel c, oflabel gas)
{
    return (alpha[c] >= (ofscalar)0.5) != (gas != 0);
}

//- What cell c gives up of the phase by phase change, kg/s.
OFGPU_DEV ofscalar ihLeaving(const ofscalar* __restrict__ mdot, const ofscalar* __restrict__ V, oflabel c, oflabel gas)
{
    return V[c]*ofmax_(gas ? mdot[c] : -mdot[c], (ofscalar)0);
}

//- The tie of P and N, W/K, `g` the conductance of the face.
OFGPU_DEV ofscalar ihTie
(
    ofscalar g, const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ mdot, const ofscalar* __restrict__ V, ofscalar cp,
    oflabel P, oflabel N, oflabel gas
)
{
    const ofscalar p = gas ? (ofscalar)1 - alpha[P] : alpha[P], q = gas ? (ofscalar)1 - alpha[N] : alpha[N];
    const bool hP = ihMajority(alpha, P, gas), hN = ihMajority(alpha, N, gas);
    const ofscalar v = ofmin_(p, q);
    return IH_TIE*((v > (ofscalar)1e-9 ? g*v : 0) + (hP != hN ? cp*ihLeaving(mdot, V, hP ? N : P, gas) IH_THIN(gas) : 0));
}

extern "C" __global__ void vofIhConduction
(
    ofscalar* __restrict__ kMagSf,
    ofscalar* __restrict__ tie,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ nut,
    const ofscalar* __restrict__ mdot,
    const ofscalar* __restrict__ V,
    const ofscalar* __restrict__ magSf,
    const ofscalar* __restrict__ weights,
    const ofscalar* __restrict__ deltaCoeffs,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    ofscalar cp, ofscalar k, ofscalar t,
    oflabel useNut, oflabel gas,
    oflabel n
)
{
    const oflabel f = OFGPU_TID;
    if (f >= n) return;
    const oflabel P = owner[f], N = neighbour[f];
    const ofscalar g = magSf[f]*(useNut ? k IH_THIN(gas) + t*(weights[f]*nut[P] + ((ofscalar)1 - weights[f])*nut[N]) : k IH_THIN(gas));
    const bool both = ihMajority(alpha, P, gas) && ihMajority(alpha, N, gas);
    kMagSf[f] = both ? g : 0;
    tie[f] = both ? 0 : ihTie(g*deltaCoeffs[f], alpha, mdot, V, cp, P, N, gas)/deltaCoeffs[f];
}

//- The same through a couple; a patch conducts to the majority phase of its
//  cell alone. What a minority cell loses through it leaves therefore at the
//  cell's own th and not at the patch's: its flux goes from bflux to bout,
//  which vofIhRows adds to the diagonal. nut is the boundary's own.
extern "C" __global__ void vofIhConductionBoundary
(
    ofscalar* __restrict__ kMagSf,
    ofscalar* __restrict__ tie,
    ofscalar* __restrict__ bflux,
    ofscalar* __restrict__ bout,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ bnut,
    const ofscalar* __restrict__ mdot,
    const ofscalar* __restrict__ V,
    const ofscalar* __restrict__ bMagSf,
    const ofscalar* __restrict__ bDeltaCoeffs,
    const oflabel* __restrict__ bFaceCells,
    const oflabel* __restrict__ bNbrCell,
    ofscalar cp, ofscalar k, ofscalar t,
    oflabel useNut, oflabel gas,
    oflabel n
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n) return;
    const oflabel P = bFaceCells[i], N = bNbrCell[i];
    const ofscalar g = bMagSf[i]*(useNut ? k IH_THIN(gas) + t*bnut[i] : k IH_THIN(gas));
    const bool both = ihMajority(alpha, P, gas) && (N < 0 || ihMajority(alpha, N, gas));
    const bool out = N < 0 && !both && bflux[i] > 0;
    bout[i] = out ? bflux[i] : 0;
    if (out) bflux[i] = 0;
    kMagSf[i] = both ? g : 0;
    tie[i] = both || N < 0 ? 0 : ihTie(g*bDeltaCoeffs[i], alpha, mdot, V, cp, P, N, gas)/bDeltaCoeffs[i];
}


// ==========================================================================
//  (20.16c), (20.16d) - the limited part of a phase's convection, explicit,
//  on the state the step starts from
//
//  A cell's line through face g goes on through the face opposite, `opp`.
//  Face ids: g < nIf internal, nIf + i the boundary face i, -1 none.
// ==========================================================================
struct IhLines
{
    const oflabel *owner, *neighbour, *bFaceCells, *bNbrCell, *bNbrFace, *opp, *bOpp, *side, *bSide;
    const ofscalar *s, *bs, *weights, *bWeights, *len, *bLen;
    oflabel nIf;
};

//- Does the interface cross face g?
OFGPU_DEV bool ihCrosses(const IhLines& m, oflabel g)
{
    return g < m.nIf ? m.side[g] != 0 : m.bSide[g - m.nIf] != 0;
}

//- From cell c's centre to face g along its line.
OFGPU_DEV ofscalar ihToFace(const IhLines& m, oflabel c, oflabel g)
{
    if (g >= m.nIf)
    {
        const oflabel i = g - m.nIf;
        return m.bNbrCell[i] < 0 ? m.bLen[i] : ((ofscalar)1 - m.bWeights[i])*m.bLen[i];
    }
    return (m.owner[g] == c ? (ofscalar)1 - m.weights[g] : m.weights[g])*m.len[g];
}

//- From cell c's centre to where its own phase ends towards g: the interface
//  if it crosses the face, the face otherwise.
OFGPU_DEV ofscalar ihToEnd(const IhLines& m, oflabel c, oflabel g)
{
    if (!ihCrosses(m, g)) return ihToFace(m, c, g);
    if (g >= m.nIf) return m.bs[g - m.nIf]*m.bLen[g - m.nIf];
    return (m.owner[g] == c ? m.s[g] : (ofscalar)1 - m.s[g])*m.len[g];
}

OFGPU_DEV oflabel ihOpposite(const IhLines& m, oflabel c, oflabel g)
{
    if (g >= m.nIf) return m.bOpp[g - m.nIf];
    return m.opp[2*g + (m.owner[g] == c ? 0 : 1)];
}

//- How far towards g the mean of cell c's volume stands from its centre.
OFGPU_DEV ofscalar ihMean(const IhLines& m, oflabel c, oflabel g)
{
    const oflabel o = ihOpposite(m, c, g);
    if (!ihCrosses(m, g) && (o < 0 || !ihCrosses(m, o))) return 0;
    return (ofscalar)0.5*(ihToEnd(m, c, g) - (o < 0 ? ihToFace(m, c, g) : ihToEnd(m, c, o)));
}

//- The slope of th from the mean of cell c, `x` towards g of its centre,
//  through g: to th = 0 on the interface, or to the mean of the cell across.
//  False where there is neither.
OFGPU_DEV bool ihSlope
(
    ofscalar& slope, const IhLines& m, const ofscalar* __restrict__ th, oflabel c, oflabel g, ofscalar x IH_PHASE_PARAM
)
{
    if (ihCrosses(m, g))
    {
        slope = -IH_ABOVE(gas, th[c])/ofmax_(ihToEnd(m, c, g) - x, (ofscalar)1e-3*ihToFace(m, c, g));
        return true;
    }
    oflabel a, h = g;
    ofscalar len;
    if (g < m.nIf)
    {
        a = m.owner[g] == c ? m.neighbour[g] : m.owner[g];
        len = m.len[g];
    }
    else
    {
        const oflabel i = g - m.nIf;
        a = m.bNbrCell[i];
        if (a < 0) return false;
        h = m.nIf + m.bNbrFace[i];
        len = m.bLen[i];
    }
    slope = (th[a] - th[c])/(len - ihMean(m, a, h) - x);
    return true;
}

//- The part of F th, out of cell c through g, that implicit upwind leaves out:
//  the donor's profile, van Leer's monotonised central slope, taken half the
//  step's travel past the face, for upwind is first order in time as well.
OFGPU_DEV ofscalar ihLimited
(
    const IhLines& m, const ofscalar* __restrict__ th, const ofscalar* __restrict__ alpha,
    ofscalar F, ofscalar travel, ofscalar magS, ofscalar V, oflabel c, oflabel g, oflabel gas
)
{
    // Beyond the surface the phase has no profile of its own.
    if (!ihMajority(alpha, c, gas)) return 0;
    const oflabel o = ihOpposite(m, c, g);
    if (o < 0) return 0;
    const ofscalar x = ihMean(m, c, g);
    ofscalar on, back;
    if (!ihSlope(on, m, th, c, g, x IH_LINE_ARG) || !ihSlope(back, m, th, c, o, -x IH_LINE_ARG)) return 0;
    back = -back;
    if (on*back <= 0) return 0;
    const ofscalar least = ofmin_((ofscalar)2*ofmin_(ihAbs(on), ihAbs(back)), (ofscalar)0.5*ihAbs(on + back));
    const ofscalar at = ihToFace(m, c, g) - x + (ofscalar)0.5*ofmin_(travel, V/magS);
    const ofscalar d = (on > 0 ? least : -least)*at, most = ihAbs(IH_ABOVE(gas, th[c]));
    return F*(d > most ? most : (d < -most ? -most : d));
}

extern "C" __global__ void vofIhLimited
(
    ofscalar* __restrict__ corr,
    const ofscalar* __restrict__ flux,
    const ofscalar* __restrict__ bflux,
    const ofscalar* __restrict__ th0,
    const ofscalar* __restrict__ alpha0,
    const oflabel* __restrict__ side, const ofscalar* __restrict__ s,
    const oflabel* __restrict__ bSide, const ofscalar* __restrict__ bs,
    const ofscalar* __restrict__ len, const ofscalar* __restrict__ bLen,
    const oflabel* __restrict__ opp, const oflabel* __restrict__ bOpp,
    const ofscalar* __restrict__ weights, const ofscalar* __restrict__ bWeights,
    const ofscalar* __restrict__ magSf, const ofscalar* __restrict__ bMagSf,
    const ofscalar* __restrict__ V,
    const oflabel* __restrict__ owner, const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bFaceCells, const oflabel* __restrict__ bNbrCell, const oflabel* __restrict__ bNbrFace,
    ofscalar dtByRc, oflabel gas,
    oflabel nIf, oflabel n
)
{
    OFGPU_STEP(dtByRc);
    // corr holds the internal faces, then the boundary's.
    const oflabel j = OFGPU_TID;
    if (j >= n) return;
    corr[j] = 0;
    const IhLines m =
    {
        owner, neighbour, bFaceCells, bNbrCell, bNbrFace, opp, bOpp, side, bSide, s, bs, weights, bWeights, len, bLen, nIf
    };
    const bool inside = j < nIf;
    const oflabel i = j - nIf;
    if (!inside && bNbrCell[i] < 0) return;
    const ofscalar F = inside ? flux[j] : bflux[i];
    if (F == 0) return;
    const ofscalar magS = inside ? magSf[j] : bMagSf[i];
    const oflabel c = inside ? (F > 0 ? owner[j] : neighbour[j]) : (F > 0 ? bFaceCells[i] : bNbrCell[i]);
    const oflabel g = inside || F > 0 ? j : nIf + bNbrFace[i];
    corr[j] = ihLimited(m, th0, alpha0, F, ihAbs(F)*dtByRc/magS, magS, V[c], c, g, gas);
}


// ==========================================================================
//  (20.16f) - what the interface and the limited fluxes add to the rows of one
//  phase, once the matrix is whole
//
//      diag_c   += sum_f (a + across) + sum_f bout_f + gives_c
//      source_c += sum_f (a ref + across th_other) - sum_f (+-corr_f)
//
//  gives: a minority cell without a majority one beside it, spray or a last
//  film, has no tie to leave its superheat by. What it loses by phase change,
//  cp m, gives that superheat to the interface. So does the row of a cell
//  without the phase, which a full cell's rho cp V/dt holds near th = 0: what
//  heat its last fluxes left there is not lost.
// ==========================================================================
extern "C" __global__ void vofIhRows
(
    ofscalar* __restrict__ diag,
    ofscalar* __restrict__ source,
    ofscalar* __restrict__ gives,
    const ofscalar* __restrict__ mdot,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ other,
    const ofscalar* __restrict__ corr,
    const ofscalar* __restrict__ bout,
    const ofscalar* __restrict__ aP,
    const ofscalar* __restrict__ aN,
    const ofscalar* __restrict__ across,
    const ofscalar* __restrict__ ref,
    const ofscalar* __restrict__ baP,
    const ofscalar* __restrict__ bacross,
    const ofscalar* __restrict__ bref,
    const ofscalar* __restrict__ V,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar cp, ofscalar rcByDt, ofscalar none, oflabel gas,
    oflabel nIf, oflabel n
)
{
    OFGPU_STEP(rcByDt);
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    // The phase's majority cells alone reach the interface with it.
    const bool own = ihMajority(alpha, c, gas);
    bool alone = !own;
    ofscalar a = 0, b = 0;
    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        const oflabel f = cfFace[j];
        const bool P = cfOwn[j] != 0;
        b -= P ? corr[f] : -corr[f];
        const oflabel o = P ? neighbour[f] : owner[f];
        if (ihMajority(alpha, o, gas)) alone = false;
        if (!own) continue;
        const ofscalar g = P ? aP[f] : aN[f];
        a += g + across[f];
        b += g*IH_REF(gas, ref[f]);
        if (across[f] > 0) b += across[f]*other[o];
    }
    for (oflabel j = bcfOffset[c]; j < bcfOffset[c + 1]; ++j)
    {
        const oflabel i = bcfFace[j];
        a += bout[i];
        b -= corr[nIf + i];
        const oflabel o = bNbrCell[i];
        if (o >= 0 && ihMajority(alpha, o, gas)) alone = false;
        if (!own) continue;
        a += baP[i] + bacross[i];
        b += baP[i]*IH_REF(gas, bref[i]);
        if (bacross[i] > 0) b += bacross[i]*other[o];
    }
    gives[c] = alone ? cp*ihLeaving(mdot, V, c, gas) IH_THIN(gas) : 0;
    diag[c] += a + gives[c];
    source[c] += b;
    const ofscalar whole = rcByDt*V[c];
    if (diag[c] < none*whole) { diag[c] += whole; gives[c] += whole; }
    IH_GIVEN_UP(source[c], gives[c])
}


// ==========================================================================
//  (20.16h) - the heat each crossing face used, as a mass, on the cell that
//  gives it first: the gas side of an evaporating face, the liquid side of a
//  condensing one
//
//      Q_f     = aP (th_P - ref) + aN (th_N - ref)
//      found_c = (sum_f Q_f + sum_k gives_k th_k) dt/L,
//      pend_c  = left_c + found_c
// ==========================================================================
extern "C" __global__ void vofIhFound
(
    ofscalar* __restrict__ pend,
    ofscalar* __restrict__ found,
    const ofscalar* __restrict__ left,
    const ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofscalar* __restrict__ givesL,
    const ofscalar* __restrict__ givesG,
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
    OFGPU_STEP(dtByL);
    const oflabel c = OFGPU_TID;
    if (c >= n) return;

    ofscalar q = givesL[c]*IH_ABOVE(0, thL[c]) + givesG[c]*IH_ABOVE(1, thG[c]) IH_WHOLE(1);
    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        const oflabel f = cfFace[j];
        if (side[f] == 0) continue;
        const ofscalar Q = aP[f]*((side[f] > 0 ? thL : thG)[owner[f]] - IH_REF(side[f] < 0, ref[f])) IH_WHOLE(side[f] < 0)
            + aN[f]*((side[f] > 0 ? thG : thL)[neighbour[f]] - IH_REF(side[f] > 0, ref[f])) IH_WHOLE(side[f] > 0);
        const bool liquid = cfOwn[j] ? side[f] > 0 : side[f] < 0;
        if ((Q > 0) != liquid) q += Q;
    }
    for (oflabel j = bcfOffset[c]; j < bcfOffset[c + 1]; ++j)
    {
        const oflabel i = bcfFace[j];
        if (bside[i] == 0) continue;
        const ofscalar Q = baP[i]*((bside[i] > 0 ? thL : thG)[c] - IH_REF(bside[i] < 0, bref[i])) IH_WHOLE(bside[i] < 0)
            + baN[i]*((bside[i] > 0 ? thG : thL)[bNbrCell[i]] - IH_REF(bside[i] > 0, bref[i])) IH_WHOLE(bside[i] > 0);
        if ((Q > 0) != (bside[i] > 0)) q += Q;
    }
    found[c] = q*dtByL IH_BY_LATENT;
    pend[c] = left[c] + found[c];
}

//- The heat that passes the interface without changing phase: the gas took
//  across (th_G - th_L) of the liquid's new th, the liquid gave across (th_L -
//  th_G) of the gas's old one. The liquid takes what is between them.
extern "C" __global__ void vofIhSettle
(
    ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofscalar* __restrict__ thG0,
    const ofscalar* __restrict__ rcL,
    const ofscalar* __restrict__ V,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ across,
    const ofscalar* __restrict__ bacross,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar dt,
    oflabel n
)
{
    OFGPU_STEP(dt);
    const oflabel c = OFGPU_TID;
    if (c >= n || alpha[c] < (ofscalar)0.5) return;
    ofscalar q = 0;
    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        const oflabel f = cfFace[j], o = cfOwn[j] ? neighbour[f] : owner[f];
        if (across[f] > 0) q += across[f]*(thG[o] - thG0[o]);
    }
    for (oflabel j = bcfOffset[c]; j < bcfOffset[c + 1]; ++j)
    {
        const oflabel i = bcfFace[j], o = bNbrCell[i];
        if (bacross[i] > 0) q += bacross[i]*(thG[o] - thG0[o]);
    }
    thL[c] += q*dt/(rcL[c]*V[c]);
}


// ==========================================================================
//  (20.16j) - what a cell cannot give or take goes through its crossing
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
    OFGPU_STEP(kpcByDt);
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
    OFGPU_STEP(rDeltaT);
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
//  The history's sums (20.16k), per cell: the heat that reaches the interface
//  from this side of it, on its liquid and on its gas cells, and the area,
//  counted once, on the liquid ones
// ==========================================================================
extern "C" __global__ void vofIhMeasure
(
    ofscalar* __restrict__ fromLiquid,
    ofscalar* __restrict__ fromGas,
    ofscalar* __restrict__ cellArea,
    const ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofscalar* __restrict__ givesL,
    const ofscalar* __restrict__ givesG,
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

    ofscalar ql = givesL[c]*IH_ABOVE(0, thL[c]), qg = givesG[c]*IH_ABOVE(1, thG[c]) IH_WHOLE(1), A = 0;
    for (oflabel j = cfOffset[c]; j < cfOffset[c + 1]; ++j)
    {
        const oflabel f = cfFace[j];
        if (side[f] == 0) continue;
        const bool own = cfOwn[j] != 0;
        const bool liquid = own ? side[f] > 0 : side[f] < 0;
        const ofscalar th = (liquid ? thL : thG)[c], past = (liquid ? thG : thL)[own ? neighbour[f] : owner[f]];
        const ofscalar q = (own ? aP[f] : aN[f])*(th - IH_REF(!liquid, ref[f])) IH_WHOLE(!liquid) + across[f]*(th - past);
        if (liquid) { ql += q; A += area[f]; } else { qg += q; }
    }
    for (oflabel j = bcfOffset[c]; j < bcfOffset[c + 1]; ++j)
    {
        const oflabel i = bcfFace[j];
        if (bside[i] == 0) continue;
        const ofscalar th = (bside[i] > 0 ? thL : thG)[c], past = (bside[i] > 0 ? thG : thL)[bNbrCell[i]];
        const ofscalar q = baP[i]*(th - IH_REF(bside[i] < 0, bref[i])) IH_WHOLE(bside[i] < 0) + bacross[i]*(th - past);
        if (bside[i] > 0) { ql += q; A += barea[i]; } else { qg += q; }
    }
    fromLiquid[c] = ql;
    fromGas[c] = qg;
    cellArea[c] = A;
}

//- x = V alpha th[0], for the mean superheat of the liquid.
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
    x[c] = V[c]*alpha[c]*IH_ABOVE(0, th[c]);
}
