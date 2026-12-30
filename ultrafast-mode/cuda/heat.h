// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// Evaporation: a temperature for each phase, the age of the surface's thermal
// layer, and the heat the layer passes (THEORY.md 9). Everything here is
// derived there from the heat equation; the monotone slope is van Leer's
// (J. Comput. Phys. 23 (1977) 276).
// No GPL-licensed source was consulted.
#pragma once
#include "gas.h"
#include "transport.h"

// ---- the law of the layer (THEORY.md 9.2) --------------------------------

// d tau/dt = 1 - 2 b tau over dt for a constant b.
FN float agedBy(float tau, float b, float dt) {
    const float x = 2.f * b * dt;
    const float f = fabsf(x) < 1e-3f ? 1.f - 0.5f * x : -expm1f(-x) / x;
    return tau * expf(-x) + dt * f;
}

// The square root of tau whose inverse is the mean of tau^(-1/2) over such a
// step, for steps in which a fast renewal reaches its balance: from the
// integral of dt/sqrt(tau), y = sqrt(2 b tau) and 1 - y1^2 = (1 - y0^2) e^-x.
// Short steps, and compression, take the mean of the ends.
FN float meanRoot(float t0, float t1, float b, float dt) {
    const float r0 = sqrtf(t0), r1 = sqrtf(t1), x = b * dt; // half of agedBy's
    if (x < 1e-2f) return 0.5f * (r0 + r1);
    const float w = sqrtf(2.f * b);
    return x / (w * (log1pf(w * (r1 - r0) / (1.f + w * r0)) + x));
}

// The distance over which the mean of a layer of depth L conducts to the
// surface; r is sqrt(tau). L/2 for a layer far thicker than L.
FN float layerDistance(float L, float a, float r) {
    const float w = sqrtf(a) * r;
    if (!(L < 2e3f * w)) return w * 1.7724538509f - (w * w) * (2.f / L);
    const float x = L / (2.f * w), y = x * x;
    if (x < 0.3f) return 0.5f * L * (1.f - y * (1.f / 6.f - y * (1.f / 30.f - y * (1.f / 168.f - y / 1080.f))));
    return (erff(x) + expm1f(-y) / (x * 1.7724538509f)) * (w * 1.7724538509f);
}

// Waves that do not break mix the liquid as if it conducted Nu times as well: its
// heat runs on a clock that goes as much faster (THEORY.md 9.2), and tau is that
// clock's. The gas's goes on as it was, and tau with it where there is one alone.
FN float mixOf(int ph) { return ph ? 1.f : G.ctl->mix; }
FN bool twoAges() { if constexpr (CLOSED) return true; else return G.age[0] != nullptr; }

// ---- the surface in a cell ------------------------------------------------

// dV/dt of cutVolume: the plane's area over |m| (Euclid) in the unit cube.
FN float cutSlope(float m1, float m2, float m3, float t) {
    sort3(m1, m2, m3);
    if (m1 < 1e-6f) m1 = 0.f;
    if (t > 0.5f) t = 1.f - t;
    if (!(t > 0.f)) t = 0.f;
    const float m12 = m1 + m2;
    if (t >= m12 && t <= m3) return 1.f / m3;
    auto D = [m1](float s) { return s <= 0.f ? 0.f : s < m1 ? 3.f * s * (s / m1) : 6.f * s - 3.f * m1; };
    return ((D(t) - D(t - m2)) - D(t - m3)) / (6.f * m2 * m3);
}

// Direction 0..2 of the normal's largest part, whether it points up, and the
// cosine between the two.
FN unsigned short packFace(int d, bool up, float cosine) {
    return (unsigned short)(d | (up ? 4 : 0) | ((int)(cosine * 8191.f) << 3));
}
FN int faceDir(unsigned short f) { return f & 3; }
FN int faceSign(unsigned short f) { return f & 4 ? 1 : -1; }
FN float faceCos(unsigned short f) { return (float)(f >> 3) / 8191.f; }

// The share a phase has of a cell. In a closed tank liquid follows the gas that
// condenses, and a cell may end a hair over full: it has no gas then, and not
// less than none, for a mean of temperatures by such shares has no bound
// (THEORY.md 14.7).
FN float share(int ph, float a) {
    if constexpr (CLOSED) if (ph) return fmaxf(1.f - a, 0.f);
    return ph ? 1.f - a : a;
}
// That of cell q; none in the solid.
FN float shareIn(int ph, const float *a, int q) {
    if constexpr (SHAPED) if (G.cap[q] == 0.f) return 0.f;
    return share(ph, a[q]);
}

// The volume a surface cell's heat is taken from: the column through the cell
// along d, from the far end of the surface to the first whole cell of the
// phase. `each(cell, share)` sees every cell of it.
struct Column {
    float V, S, P; // volume in cells, surface in 1/m, the surface's shadow along d in cells
};
// `surfaceOf(q, y, face)` gives the surface of the column's cell q, y its place
// along d: what `surfaceAge` left, or in a run without phase change found anew.
struct KeptSurface {
    FN float operator()(int q, int, unsigned short &face) const {
        const float A = G.area[q];
        if (A > 0.f) face = G.face[q];
        return A;
    }
};
template <class E, class S = KeptSurface> FN Column column(const float *a, int ph, int id, int x, int d, int sg, E each, S surfaceOf = {}) {
    const int n = G.L[0].n[d], s = G.L[0].s[d], in = ph ? sg : -sg; // the way into the phase
    Column c = {0.f, 0.f, 0.f};
    auto take = [&](int q, int y, float v) {
        if constexpr (SHAPED) v *= G.cap[q];
        c.V += v;
        unsigned short face = 0;
        const float A = surfaceOf(q, y, face);
        if (A > 0.f) { c.S += A; c.P += A * faceCos(face) * G.h[d]; }
        each(q, v);
    };
    const float v0 = share(ph, a[id]);
    float last = v0;
    for (int m = 1; m <= 3; m++) { // back over the rest of the surface
        const int y = x - m * in;
        if (y < 0 || y >= n) break;
        if constexpr (SHAPED) if (G.open[d][id + (in > 0 ? 1 - m : m) * s] == 0.f) break;
        const float v = share(ph, a[id - m * in * s]);
        if (v <= MIXED_EPS || v > last + 1e-6f) break;
        take(id - m * in * s, y, v);
        last = v;
    }
    take(id, x, v0);
    last = v0;
    for (int m = 1; m <= 4; m++) {
        const int y = x + m * in;
        if (y < 0 || y >= n) break;
        if constexpr (SHAPED) if (G.open[d][id + (in > 0 ? m : 1 - m) * s] == 0.f) break;
        const float v = share(ph, a[id + m * in * s]);
        if (v < last - 1e-6f) break; // a sheet: its other side
        take(id + m * in * s, y, v);
        if (v >= 1.f - MIXED_EPS) break;
        last = v;
    }
    return c;
}

// One surface a column, however many cells touch it: what counts of each.
FN float onceIn(const Column &c) { return c.P > 1.f ? 1.f / c.P : 1.f; }

// The share of its heat that every cell of the column gives to the surface of
// cell id in this step (THEORY.md 9.3), and the surface, 1/m. Of a surface that
// breaks only `exchange` passes heat (9.4); the books keep the whole of it.
FN float layerShare(const Column &c, int ph, int id, float r, float dt, float &A) {
    const float k = onceIn(c);
    A = G.area[id] * k;
    if (!(c.V > 0.f) || !(c.S > 0.f)) return 0.f;
    const float L = c.V / (c.S * k);
    // A film too thin to hold its heat for a step gives a quarter of it.
    return fminf(kdOf(ph) * (dt * mixOf(ph)) * (A * G.ctl->exchange) / (layerDistance(L, kdOf(ph), r) * c.V), 0.25f);
}

// Mean of the layer's profile over the depth L, of the value far below.
FN float layerMean(float L, float a, float r) { return layerDistance(L, a, r) / (1.7724538509f * (sqrtf(a) * r)); }

// ---- transport of a phase's heat (THEORY.md 9.1) ---------------------------

FN float minmod(float a, float b) {
    if (!(a * b > 0.f)) return 0.f;
    return fabsf(a) < fabsf(b) ? a : b;
}

// Temperature that the volume f of phase ph takes along through the face
// between cells lo and lo + sd; x is lo's place along d.
FN float carried(const float *th, const float *a, int ph, int lo, int x, int n, int sd, int d, float f) {
    const bool fwd = f > 0.f;
    const int D = fwd ? lo : lo + sd, xd = fwd ? x : x + 1, o = fwd ? sd : -sd, e = fwd ? 1 : -1;
    if (xd < 0 || xd >= n) { // what comes in from outside
        const int side = 2 * d + (xd >= n);
        return G.tbc[side] == 1 || G.tbc[side] == 3 ? wallT(ph, G.tval[side][ph]) : th[fwd ? lo + sd : lo];
    }
    const float t = th[D], v = share(ph, a[D]) * capAt(D);
    const float co = v > 0.f ? fminf(1.f, fabsf(f) / v) : 1.f;
    const bool wu = xd - e < 0 || xd - e >= n, wd = xd + e < 0 || xd + e >= n;
    if (wu || wd) return t;
    const bool u = shareIn(ph, a, D - o) > MIXED_EPS, w = shareIn(ph, a, D + o) > MIXED_EPS;
    float s; // half the slope towards the face
    if (u && w) s = 0.5f * limited(t - th[D - o], th[D + o] - t);
    else if (w) s = minmod(th[D + o] - t, aboveSurface(ph, t)); // the surface is behind: saturation there
    else if (u) s = minmod(t - th[D - o], -aboveSurface(ph, t)); // the surface is ahead
    else s = 0.f;
    return t + (1.f - co) * s;
}

// Heat out of the tank with a phase or through its walls, for the books.
FN void bookOut(int ph, double q) {
    atomicAdd((unsigned long long *)G.ctl->side + ph, (unsigned long long)llrint(q * 68719476736.0));
}

// One phase's temperature after a sweep along d: fl and fh its volumes through
// the two faces, v1 its share after it, dil what the sweep's dilatation gave
// it, at the temperature t0 of the substep's start: over the sweeps the
// dilatations add up to nothing, and so does their heat. Conduction along d
// over the substep goes with it: it reads the same line of cells. `made` is the
// vapour the surface puts here, which comes at saturation (THEORY.md 14.2).
FN float sweptHeat(const float *th, const float *a, int ph, int id, int x, int n, int sd, int d, float fl, float fh, float v1,
                   float dil, float t0, float made = 0.f) {
    const float t = th[id];
    if (!(v1 > 1e-9f)) return t;
    // Most cells lie in liquid or gas of one temperature.
    if ((!CLOSED || made == 0.f) && x > 1 && x < n - 2 && t0 == t && th[id - sd] == t && th[id + sd] == t && th[id - 2 * sd] == t && th[id + 2 * sd] == t) return t;
    const float v0 = share(ph, a[id]);
    float lo = fminf(t, surfaceT(ph)), hi = fmaxf(t, surfaceT(ph)), r = 0.f, wall = 0.f;
    auto seen = [&](float q) { lo = fminf(lo, q); hi = fmaxf(hi, q); };
    const float g = kdOf(ph) * G.ctl->lam * G.rh[d] * G.rh[d], mixed = g * mixOf(ph);
    float gain[2] = {0.f, 0.f};
    for (int m = 0; m < 2; m++) {
        const int side = 2 * d + m;
        if (x != (m ? n - 1 : 0)) {
            const int q = m ? id + sd : id - sd;
            float b = fminf(shareIn(ph, a, q), v0);
            if constexpr (SHAPED) b *= G.open[d][m ? q : id];
            if (b > MIXED_EPS) {
                seen(th[q]);
                gain[m] = mixed * b * (th[q] - t);
            }
        } else if (G.tbc[side] == 1 || G.tbc[side] == 2) {
            const float w = v0 * (G.tbc[side] == 1 ? 2.f * g * (wallT(ph, G.tval[side][ph]) - t) : G.ctl->lam * G.rh[d] * wallFlux(ph, G.tval[side][ph]));
            bookOut(ph, -(double)w);
            wall += w;
        }
    }
    if (fh != 0.f) { const float q = carried(th, a, ph, id, x, n, sd, d, fh); seen(q); r = fh * (q - t); }
    if (fl != 0.f) { const float q = carried(th, a, ph, id - sd, x - 1, n, sd, d, fl); seen(q); r -= fl * (q - t); }
    if (dil != 0.f) { seen(t0); r -= dil * (t0 - t); }
    if constexpr (CLOSED) r += made * aboveSurface(ph, t);
    // Outside the range of what met only in a cell nearly empty.
    return fminf(fmaxf(t + ((gain[0] + gain[1]) - r) / v1, lo), hi) + wall / v1;
}

// Volumes in 2^-50 cells and heats in 2^-28 (what cells hold) or 2^-44 (what
// they give) K cells: integers, exact in any order of adding, and far faster
// than f64 on the cards this is for.
FN long long fixed50(float v) { return llrintf(v * 1125899906842624.f); }
FN long long fixed44(float v) { return llrintf(v * 17592186044416.f); }
FN long long fixed28(float v) { return llrintf(v * 268435456.f); }

#ifdef OFGPU_CPU
FN bool blockAwake() { // asked once a block: another may wake it meanwhile
    if (lane.awake < 0) lane.awake = G.awake[blockId()] != 0;
    return lane.awake;
}
#else
FN int blockAwake() { return G.awake[blockId()]; }
// blockReduce for n values, `sums` of them to be added and of the rest the
// largest: two barriers for all.
FN void blockReduceAll(long long *v, int sums, int n, long long *sm) {
    const int id = threadIdx.x + blockDim.x * threadIdx.y, warps = (blockDim.x * blockDim.y) >> 5;
    for (int s = 16; s > 0; s >>= 1)
        for (int w = 0; w < n; w++) {
            const long long o = __shfl_xor_sync(0xffffffffu, v[w], s);
            v[w] = w < sums ? v[w] + o : max(v[w], o);
        }
    if ((id & 31) == 0) for (int w = 0; w < n; w++) sm[w * warps + (id >> 5)] = v[w];
    __syncthreads();
    if (id < n) { // thread w has value w
        v[0] = sm[id * warps];
        for (int q = 1; q < warps; q++) v[0] = id < sums ? v[0] + sm[id * warps + q] : max(v[0], sm[id * warps + q]);
    }
}
// What follows is done for the sums from `from` up to `to`, each by the thread
// that has it; `id` is that thread's number.
#define WITH_SUMS(id, from, to) if (id >= from && id < to)
#define SUM_OF(v, id) v[0]
#endif

// Blocks that hold a surface, or cells that give heat to one or owe liquid.
FN void wake(int id) {
    const Level &l = G.L[0];
    const int k = id / l.s[2], q = id - k * l.s[2], j = q / l.s[1], i = q - j * l.s[1];
    int *f = G.awake + i / BX + G.grid[0] * (j / BY + G.grid[1] * k);
    if (!*f) *f = 1;
}
