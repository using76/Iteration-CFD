// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  vof_interface_layer.cu - the age of the surface's thermal layer: its
  transport with the liquid, its law, and its spread to the cells beside the
  surface (SLO-06, SPEC-LIT section 20.17).

  Written from:
    ofgpu SPEC-LIT.md section 20.17, which derives every expression below;
      section 20.15 for the plane of a cell
    J. C. Lamont, D. S. Scott, AIChE J. 16 (1970) 513 - cited, NOT read: the
      constant 0.4, as ISIJ Int. 64 (2024) 1 states it
  No GPL-licensed source was consulted.

  An age below 0 marks a cell that knows none. Gather only: a cell sums over
  its own faces in the mesh's fixed CSR order. No atomic, no reduction. Loaded
  by Vof::enable_phase_change for `layer age` alone.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

//- A cell and its neighbours at least this full are liquid.
#define IL_FULL ((ofscalar)0.999)
//- Cells from the surface inwards in which b is looked for.
#define IL_DEPTH 5
//- In converging flow the age grows without limit; the distance (20.17b) has
//  long been the resolved cell's by then.
#define IL_OLDEST ((ofscalar)1e12)

//- The faces of cell c, internal then boundary, by one index.
struct IlFaces
{
    const oflabel *owner, *neighbour, *bNbrCell, *cfOffset, *cfFace, *cfOwn, *bcfOffset, *bcfFace;
};

struct IlFace { oflabel f, N; bool inside, own; };

OFGPU_DEV oflabel ilCount(const IlFaces& m, oflabel c)
{
    return m.cfOffset[c + 1] - m.cfOffset[c] + m.bcfOffset[c + 1] - m.bcfOffset[c];
}

//- N < 0: a patch.
OFGPU_DEV IlFace ilFace(const IlFaces& m, oflabel c, oflabel j)
{
    IlFace g;
    const oflabel ni = m.cfOffset[c + 1] - m.cfOffset[c];
    g.inside = j < ni;
    if (g.inside)
    {
        g.f = m.cfFace[m.cfOffset[c] + j];
        g.own = m.cfOwn[m.cfOffset[c] + j] != 0;
        g.N = g.own ? m.neighbour[g.f] : m.owner[g.f];
    }
    else
    {
        g.f = m.bcfFace[m.bcfOffset[c] + j - ni];
        g.own = true;
        g.N = m.bNbrCell[g.f];
    }
    return g;
}


//- A mean of known ages by their roots, since what a layer lacks of its heat
//  goes with the root. About the first of them, so that equal ages give that
//  age to the last bit; held between the least and the largest.
struct IlMean { ofscalar first, base, sum, weight, lo, hi; };

OFGPU_DEV IlMean ilNone() { const IlMean m = { -1, 0, 0, 0, 0, 0 }; return m; }

OFGPU_DEV void ilAdd(IlMean& m, ofscalar t, ofscalar w)
{
    if (!(t >= 0) || !(w > 0)) return;
    const ofscalar r = sqrt(t);
    if (m.first < 0) { m.first = t; m.base = r; m.lo = r; m.hi = r; }
    m.sum += w*(r - m.base);
    m.weight += w;
    m.lo = ofmin_(m.lo, r);
    m.hi = ofmax_(m.hi, r);
}

OFGPU_DEV ofscalar ilValue(const IlMean& m)
{
    if (m.first < 0) return (ofscalar)-1;
    if (m.lo == m.hi) return m.first;
    const ofscalar r = ofmin_(ofmax_(m.base + m.sum/m.weight, m.lo), m.hi);
    return r*r;
}


// ==========================================================================
//  (20.17c) - the age goes where the liquid goes: of `rounds` equal parts of
//  the step the one numbered `round`, from 1
// ==========================================================================
extern "C" __global__ void vofIlCarry
(
    ofscalar* __restrict__ out,
    const ofscalar* __restrict__ age,
    const ofscalar* __restrict__ alpha0,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ alphaPhi,
    const ofscalar* __restrict__ bAlphaPhi,
    const ofscalar* __restrict__ V,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar dt,
    oflabel round, oflabel rounds,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    const IlFaces m = { owner, neighbour, bNbrCell, cfOffset, cfFace, cfOwn, bcfOffset, bcfFace };

    // What stays of the liquid the cell held, and whether any age is near.
    const ofscalar part = dt/rounds;
    const ofscalar a = alpha0[c] + (alpha[c] - alpha0[c])*((ofscalar)(round - 1)/rounds);
    ofscalar stays = a*V[c];
    const oflabel nf = ilCount(m, c);
    bool any = age[c] >= 0;
    for (oflabel j = 0; j < nf; ++j)
    {
        const IlFace g = ilFace(m, c, j);
        const ofscalar F = g.inside ? (g.own ? alphaPhi[g.f] : -alphaPhi[g.f]) : bAlphaPhi[g.f];
        if (F > 0) stays -= F*part;
        else if (F < 0 && g.N >= 0 && age[g.N] >= 0) any = true;
    }
    if (!any) { out[c] = -1; return; }

    IlMean mean = ilNone();
    ilAdd(mean, age[c], stays);
    for (oflabel j = 0; j < nf; ++j)
    {
        const IlFace g = ilFace(m, c, j);
        const ofscalar F = g.inside ? (g.own ? alphaPhi[g.f] : -alphaPhi[g.f]) : bAlphaPhi[g.f];
        if (F < 0 && g.N >= 0) ilAdd(mean, age[g.N], -F*part);
    }
    out[c] = mean.first < 0 ? age[c] : ilValue(mean);
}


// ==========================================================================
//  (20.17d) - the surface's cells: those of alpha >= 1/2 with a face to one
//  below. b there, the law over the step, the root of the age the step's
//  links conduct by; and, times the cell's area, of sqrt(tau): what conduction
//  adds to it, what it is without the gain of b < 0, and that gain.
// ==========================================================================

//- Has c a crossing face? n: the surface's normal there out of the liquid, its
//  own plane's, else that of the planes across its crossing faces, else the
//  faces' own.
OFGPU_DEV bool ilCrossed
(
    ofvec3& n, const IlFaces& m, oflabel c,
    const ofscalar* __restrict__ alpha, const ofvec3* __restrict__ normal,
    const ofvec3* __restrict__ Sf, const ofvec3* __restrict__ bSf
)
{
    const bool liquid = alpha[c] >= (ofscalar)0.5;
    bool found = false;
    ofvec3 across = mkvec(0, 0, 0), out = mkvec(0, 0, 0);
    const oflabel nf = ilCount(m, c);
    for (oflabel j = 0; j < nf; ++j)
    {
        const IlFace g = ilFace(m, c, j);
        if (g.N < 0 || (alpha[g.N] >= (ofscalar)0.5) == liquid) continue;
        found = true;
        ofvec3 S = g.inside ? Sf[g.f] : bSf[g.f];
        if (g.own != liquid) S = mkvec(-S.x, -S.y, -S.z);
        const ofscalar q = sqrt(dot3(S, S));
        const ofvec3 p = normal[g.N];
        across.x += q*p.x; across.y += q*p.y; across.z += q*p.z;
        out.x += S.x; out.y += S.y; out.z += S.z;
    }
    if (!found) return false;
    n = normal[c];
    if (!(dot3(n, n) > 0)) n = across;
    if (!(dot3(n, n) > 0)) n = out;
    const ofscalar q = sqrt(dot3(n, n));
    if (q > 0) { n.x /= q; n.y /= q; n.z /= q; }
    return true;
}

//- Is c a cell of the surface?
OFGPU_DEV bool ilSurface
(
    ofvec3& n, const IlFaces& m, oflabel c,
    const ofscalar* __restrict__ alpha, const ofvec3* __restrict__ normal,
    const ofvec3* __restrict__ Sf, const ofvec3* __restrict__ bSf
)
{
    return alpha[c] >= (ofscalar)0.5 && ilCrossed(n, m, c, alpha, normal, Sf, bSf);
}

//- The normal ihCrossing takes on the line d from the liquid's cell c to N.
OFGPU_DEV ofvec3 ilAcross(ofscalar aC, ofscalar aN, const ofvec3& nC, const ofvec3& nN, const ofvec3& d)
{
    const ofscalar magD = sqrt(dot3(d, d)), least = (ofscalar)1e-6*magD;
    const ofscalar cC = dot3(nC, d), cN = dot3(nN, d), half = (ofscalar)0.5;
    const bool hC = cC > least || cC < -least, hN = cN > least || cN < -least;
    const ofscalar eC = aC - half, eN = half - aN;
    if (hC && hN && eC == eN)
    {
        const ofvec3 n = mkvec(nC.x + nN.x, nC.y + nN.y, nC.z + nN.z);
        const ofscalar m = sqrt(dot3(n, n));
        return m > 0 ? mkvec(n.x/m, n.y/m, n.z/m) : nC;
    }
    if (hC && (!hN || eC < eN)) return nC;
    if (hN) return nN;
    return mkvec(d.x/magD, d.y/magD, d.z/magD);
}

//- Cell c and every cell beside it are liquid.
OFGPU_DEV bool ilLiquid(const IlFaces& m, oflabel c, const ofscalar* __restrict__ alpha)
{
    if (!(alpha[c] >= IL_FULL)) return false;
    const oflabel nf = ilCount(m, c);
    for (oflabel j = 0; j < nf; ++j)
    {
        const oflabel N = ilFace(m, c, j).N;
        if (N >= 0 && !(alpha[N] >= IL_FULL)) return false;
    }
    return true;
}

//- From the centre of cell a to that of the cell across its face g.
OFGPU_DEV ofvec3 ilLine
(
    const IlFace& g, oflabel a,
    const ofvec3* __restrict__ C, const ofvec3* __restrict__ bCf, const oflabel* __restrict__ bNbrFace
)
{
    const ofvec3 x = C[a], y = C[g.N];
    ofvec3 d = mkvec(y.x - x.x, y.y - x.y, y.z - x.z);
    if (!g.inside)
    {
        const ofvec3 p = bCf[g.f], q = bCf[bNbrFace[g.f]];
        d.x += p.x - q.x; d.y += p.y - q.y; d.z += p.z - q.z;
    }
    return d;
}

extern "C" __global__ void vofIlSurface
(
    ofscalar* __restrict__ age,
    ofscalar* __restrict__ root,
    ofscalar* __restrict__ start,
    ofscalar* __restrict__ strain,
    ofscalar* __restrict__ seen,
    ofscalar* __restrict__ still,
    ofscalar* __restrict__ made,
    ofscalar* __restrict__ held,
    ofscalar* __restrict__ gain,
    const ofscalar* __restrict__ carried,
    const ofscalar* __restrict__ alpha,
    const ofvec3* __restrict__ normal,
    const ofvec3* __restrict__ U,
    const ofvec3* __restrict__ bU,
    const ofscalar* __restrict__ bAlphaPhi,
    const ofscalar* __restrict__ turbulent,
    const ofvec3* __restrict__ C,
    const ofscalar* __restrict__ V,
    const ofvec3* __restrict__ Sf,
    const ofvec3* __restrict__ bSf,
    const ofvec3* __restrict__ bCf,
    const ofscalar* __restrict__ weights,
    const ofscalar* __restrict__ bWeights,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bNbrFace,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar dt,
    oflabel useTurbulent,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;
    const IlFaces m = { owner, neighbour, bNbrCell, cfOffset, cfFace, cfOwn, bcfOffset, bcfFace };
    age[c] = -1; root[c] = 0; start[c] = 0; strain[c] = 0;
    made[c] = 0; held[c] = 0; gain[c] = 0;
    ofvec3 n = mkvec(0, 0, 0);
    if (!ilSurface(n, m, c, alpha, normal, Sf, bSf)) return;

    // Inwards, against n, to the first cell whose neighbours are all liquid.
    oflabel a = c;
    bool whole = false;
    for (int step = 0; ; ++step)
    {
        whole = ilLiquid(m, a, alpha);
        if (whole || step == IL_DEPTH) break;
        oflabel next = -1;
        ofscalar most = 0;
        const oflabel nf = ilCount(m, a);
        for (oflabel j = 0; j < nf; ++j)
        {
            const IlFace g = ilFace(m, a, j);
            if (g.N < 0) continue;
            const ofvec3 d = ilLine(g, a, C, bCf, bNbrFace);
            const ofscalar by = -dot3(n, d)/sqrt(dot3(d, d));
            if (by > most) { most = by; next = g.N; }
        }
        if (next < 0 || !(alpha[next] >= (ofscalar)0.5)) break;
        a = next;
    }

    // b = -n . grad u . n of that cell, Gauss with the linear face value. Of a
    // patch's velocity the part across it alone: the shear beside a wall is
    // the wall's layer, not the surface's.
    ofscalar b = 0;
    if (whole)
    {
        const oflabel nf = ilCount(m, a);
        const ofscalar ua = dot3(n, U[a]);
        ofscalar s = 0;
        for (oflabel j = 0; j < nf; ++j)
        {
            const IlFace g = ilFace(m, a, j);
            const ofscalar S = g.inside ? (g.own ? dot3(n, Sf[g.f]) : -dot3(n, Sf[g.f])) : dot3(n, bSf[g.f]);
            if (S == 0) continue;
            // About the cell's own value, which a closed cell does not see.
            ofscalar u;
            if (g.N < 0)
            {
                const ofvec3 p = bSf[g.f], w = bU[g.f], v = U[a];
                u = dot3(n, p)*dot3(p, mkvec(w.x - v.x, w.y - v.y, w.z - v.z))/dot3(p, p);
            }
            else
            {
                const ofscalar w = g.inside ? (g.own ? weights[g.f] : (ofscalar)1 - weights[g.f]) : bWeights[g.f];
                u = ((ofscalar)1 - w)*(dot3(n, U[g.N]) - ua);
            }
            s -= S*u;
        }
        b = s/V[a];
        if (useTurbulent) b += turbulent[a];
    }
    strain[c] = b;
    seen[c] += 1;
    if (!whole) still[c] += 1;

    // A surface without a known age is new.
    const ofscalar t0 = carried[c] >= 0 ? carried[c] : (ofscalar)0;
    const ofscalar x = (ofscalar)2*b*dt;
    const ofscalar f = x == 0 ? (ofscalar)1 : -expm1(-x)/x;
    const ofscalar t1 = ofmin_(t0*exp(-x) + dt*f, IL_OLDEST);
    age[c] = t1;
    const ofscalar r0 = sqrt(t0), r1 = sqrt(t1), still1 = sqrt(t0 + dt);
    root[c] = (ofscalar)0.5*(r0 + r1);
    start[c] = r0;

    ofscalar area = 0;
    bool enters = false;
    const oflabel nf = ilCount(m, c);
    for (oflabel j = 0; j < nf; ++j)
    {
        const IlFace g = ilFace(m, c, j);
        if (g.N < 0) { enters = enters || bAlphaPhi[g.f] < 0; continue; }
        if (alpha[g.N] >= (ofscalar)0.5) continue;
        const ofvec3 p = ilAcross(alpha[c], alpha[g.N], normal[c], normal[g.N], ilLine(g, c, C, bCf, bNbrFace));
        const ofscalar q = dot3(p, g.inside ? Sf[g.f] : bSf[g.f]);
        area += q < 0 ? -q : q;
    }
    gain[c] = r1 > still1 ? area*(r1 - still1) : (ofscalar)0;
    held[c] = area*ofmin_(r1, still1);
    // Liquid that enters through a patch brings a layer of its own.
    made[c] = area*dt/(still1 + r0) + (enters ? area*r1 : (ofscalar)0);
}


// ==========================================================================
//  (20.17h) - sum A sqrt(tau) may be what conduction has made of it: the part
//  of the gain that keeps to that, and the budget after the step. budget0
//  below 0: a first step, whose layer is the budget.
// ==========================================================================
extern "C" __global__ void vofIlBudget
(
    double* __restrict__ budget,
    ofscalar* __restrict__ part,
    const double* __restrict__ budget0,
    const ofscalar* __restrict__ made,
    const ofscalar* __restrict__ held,
    const ofscalar* __restrict__ gain
)
{
    if (OFGPU_TID != 0) return;
    const double has = held[0], more = gain[0];
    const double b = budget0[0] < 0 ? has + more : budget0[0] + made[0];
    const double room = b - has;
    budget[0] = b;
    part[0] = room >= more ? (ofscalar)1 : (room > 0 ? (ofscalar)(room/more) : (ofscalar)0);
}

extern "C" __global__ void vofIlGrant
(
    ofscalar* __restrict__ age,
    ofscalar* __restrict__ root,
    const ofscalar* __restrict__ carried,
    const ofscalar* __restrict__ part,
    ofscalar dt,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    const ofscalar q = part[0];
    if (q >= 1 || !(age[c] >= 0)) return;
    const ofscalar t0 = carried[c] >= 0 ? carried[c] : (ofscalar)0;
    const ofscalar still1 = sqrt(t0 + dt), r1 = sqrt(age[c]);
    if (!(r1 > still1)) return;
    const ofscalar r = still1 + q*(r1 - still1);
    age[c] = r*r;
    root[c] = (ofscalar)0.5*(sqrt(t0) + r);
}


// ==========================================================================
//  One layer of cells more knows the age: the mean of its neighbours that do
// ==========================================================================
extern "C" __global__ void vofIlSpread
(
    ofscalar* __restrict__ out,
    const ofscalar* __restrict__ age,
    const ofscalar* __restrict__ magSf,
    const ofscalar* __restrict__ bMagSf,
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
    if (age[c] >= 0) { out[c] = age[c]; return; }
    const IlFaces m = { owner, neighbour, bNbrCell, cfOffset, cfFace, cfOwn, bcfOffset, bcfFace };
    IlMean mean = ilNone();
    const oflabel nf = ilCount(m, c);
    for (oflabel j = 0; j < nf; ++j)
    {
        const IlFace g = ilFace(m, c, j);
        if (g.N >= 0) ilAdd(mean, age[g.N], g.inside ? magSf[g.f] : bMagSf[g.f]);
    }
    out[c] = ilValue(mean);
}


// ==========================================================================
//  (20.17f) - what turbulence adds to b: 0.08 pi sqrt(eps/nu), eps the
//  field, or 0.09 k omega
// ==========================================================================
extern "C" __global__ void vofIlTurbulent
(
    ofscalar* __restrict__ b,
    const ofscalar* __restrict__ dissipation,
    const ofscalar* __restrict__ k,
    oflabel isOmega,
    ofscalar nu,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    const ofscalar e = isOmega ? (ofscalar)0.09*k[c]*dissipation[c] : dissipation[c];
    b[c] = (ofscalar)0.25132741228718347*sqrt(ofmax_(e, (ofscalar)0)/nu);
}


// ==========================================================================
//  The history: area over the root of the age; and a sum put beside another,
//  to be read together
// ==========================================================================
extern "C" __global__ void vofIlByRoot
(
    ofscalar* __restrict__ x,
    const ofscalar* __restrict__ area,
    const ofscalar* __restrict__ age,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    x[c] = area[c] > 0 ? area[c]/sqrt(ofmax_(age[c], (ofscalar)0)) : (ofscalar)0;
}

extern "C" __global__ void vofIlPair
(
    ofscalar* __restrict__ out,
    const ofscalar* __restrict__ x,
    oflabel i
)
{
    if (OFGPU_TID == 0) out[i] = x[0];
}


// ==========================================================================
//  (20.17i) - the temperature far from the surface, of each cell with a
//  crossing face and of the phase it is a majority cell of: that furthest from
//  saturation of its own and of the cells met going into the phase, two at
//  least and on to where the layer has ended. 0: a patch, the other phase or
//  the end of the search came first.
// ==========================================================================
#define IL_REACH 12
//- 2*4: erf(4) is 1 to 1.6e-8.
#define IL_ENDED ((ofscalar)8)
extern "C" __global__ void vofIlFar
(
    ofscalar* __restrict__ far,
    const ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ age,
    const ofvec3* __restrict__ normal,
    const ofvec3* __restrict__ C,
    const ofvec3* __restrict__ Sf,
    const ofvec3* __restrict__ bSf,
    const ofvec3* __restrict__ bCf,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bNbrFace,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar aL, ofscalar aG,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    far[c] = 0;
    const IlFaces m = { owner, neighbour, bNbrCell, cfOffset, cfFace, cfOwn, bcfOffset, bcfFace };
    ofvec3 to;
    if (!(age[c] >= 0) || !ilCrossed(to, m, c, alpha, normal, Sf, bSf)) return;
    const bool liquid = alpha[c] >= (ofscalar)0.5;
    const ofscalar* th = liquid ? thL : thG;
    if (liquid) to = mkvec(-to.x, -to.y, -to.z);
    const ofscalar ended = IL_ENDED*(liquid ? aL : aG)*sqrt(age[c]);

    ofscalar most = th[c], deep = 0;
    oflabel a = c;
    for (int step = 1; step <= IL_REACH; ++step)
    {
        oflabel next = -1;
        ofscalar best = 0, by = 0;
        const oflabel nf = ilCount(m, a);
        for (oflabel j = 0; j < nf; ++j)
        {
            const IlFace g = ilFace(m, a, j);
            ofvec3 d;
            if (g.N >= 0) d = ilLine(g, a, C, bCf, bNbrFace);
            else { const ofvec3 p = bCf[g.f], x = C[a]; d = mkvec(p.x - x.x, p.y - x.y, p.z - x.z); }
            const ofscalar q = dot3(to, d), cosine = q/sqrt(dot3(d, d));
            if (cosine > best) { best = cosine; by = q; next = g.N; }
        }
        if (next < 0 || (alpha[next] >= (ofscalar)0.5) != liquid) return;
        a = next;
        deep += by;
        const ofscalar t = th[a];
        if (t*t > most*most) most = t;
        if (step >= 2 && deep >= ended) { far[c] = most; return; }
    }
}
