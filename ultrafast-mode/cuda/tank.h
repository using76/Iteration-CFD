// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The surface in a cell that a slanted wall cuts, and beyond the wall
// (THEORY.md 12.2). uf.cu is compiled twice: with SHAPED_TANK for a tank that
// is not its box, and without, where nothing here is used.
//
// Lengths are in cells from a cell's centre. The liquid is n.x < t with
// |n1| + |n2| + |n3| = 1, the tank m.x < w.
// Everything here is derived in THEORY.md 12.2; no source was consulted.
#pragma once
#include "plic.h"

struct Plane { float n[3], t; }; // n = 0: no surface here
FN bool isPlane(const Plane &p) { return p.n[0] != 0.f || p.n[1] != 0.f || p.n[2] != 0.f; }
FN bool isMixed(float al) { return al > MIXED_EPS && al < 1.f - MIXED_EPS; }

FN int largest(const float n[3]) {
    int d = 0;
    for (int e = 1; e < 3; e++) if (fabsf(n[e]) > fabsf(n[d])) d = e;
    return d;
}

// The part a..b of a cell as LINES^2 columns along the largest part of n: of
// each the stretch lo..hi that is in the tank, less what the plane's slope
// takes there, so that the liquid in it is s - lo with s = t/|n_d|, held to
// 0..hi - lo.
#define LINES 6
struct Columns { float lo[LINES * LINES], hi[LINES * LINES], nd, weight, all; };
// f(m, lo, hi) of every column m, in the order of the sums; `of` takes nd and
// weight. a and b close in on what is in the tank first, so that the columns
// see a corner however small.
template <class C, class F> FN void eachColumn(const float n[3], const float m[3], float w, float a[3], float b[3], C &of, const F &f) {
    float least[3];
    for (int e = 0; e < 3; e++) least[e] = fminf(m[e] * a[e], m[e] * b[e]);
    for (int e = 0; e < 3; e++) {
        const float left = w - (least[(e + 1) % 3] + least[(e + 2) % 3]);
        if (m[e] > 1e-6f) b[e] = fmaxf(a[e], fminf(b[e], left / m[e]));
        else if (m[e] < -1e-6f) a[e] = fminf(b[e], fmaxf(a[e], left / m[e]));
    }
    const int d = largest(n), p = (d + 1) % 3, q = (d + 2) % 3;
    const float sg = n[d] > 0.f ? 1.f : -1.f, nd = fabsf(n[d]), md = m[d] * sg;
    const float from = sg > 0.f ? a[d] : -b[d], to = sg > 0.f ? b[d] : -a[d];
    of.weight = (b[p] - a[p]) * (b[q] - a[q]) / (float)(LINES * LINES);
    of.nd = nd;
    for (int v = 0; v < LINES; v++)
        for (int u = 0; u < LINES; u++) {
            const float x = a[p] + (b[p] - a[p]) * ((float)u + 0.5f) / LINES, y = a[q] + (b[q] - a[q]) * ((float)v + 0.5f) / LINES;
            const float r = w - (m[p] * x + m[q] * y);
            float lo = from, hi = to;
            if (md > 1e-6f) hi = fminf(hi, r / md);
            else if (md < -1e-6f) lo = fmaxf(lo, r / md);
            else if (r < 0.f) hi = lo;
            hi = fmaxf(hi, lo);
            f(u + LINES * v, lo, hi, (n[p] * x + n[q] * y) / nd);
        }
}
FN void columnsOf(const float n[3], const float m[3], float w, float a[3], float b[3], Columns &c) {
    c.all = 0.f;
    eachColumn(n, m, w, a, b, c, [&](int m, float lo, float hi, float slope) {
        c.lo[m] = lo + slope;
        c.hi[m] = hi + slope;
        c.all += (hi - lo) * c.weight;
    });
}
// The part of them below the plane, -1 where there is none: `liquidIn` over
// `all` with no column kept.
FN float wetPart(const Plane &p, const float m[3], float w, float a[3], float b[3]) {
    struct { float nd, weight; } c = {1.f, 0.f};
    float all = 0.f, v = 0.f;
    eachColumn(p.n, m, w, a, b, c, [&](int, float lo, float hi, float slope) {
        v += fmaxf(fminf(p.t / c.nd, hi + slope) - (lo + slope), 0.f);
        all += (hi - lo) * c.weight;
    });
    return all > 0.f ? v * c.weight / all : -1.f;
}
// Liquid in the columns, and how fast it grows with t.
FN float liquidIn(const Columns &c, float t, float &rate) {
    const float s = t / c.nd;
    float v = 0.f;
    int cut = 0;
    for (int m = 0; m < LINES * LINES; m++) {
        v += fmaxf(fminf(s, c.hi[m]) - c.lo[m], 0.f);
        cut += s > c.lo[m] && s < c.hi[m];
    }
    rate = (float)cut * (c.weight / c.nd);
    return v * c.weight;
}

FN bool hasWall(const Wall &w) { return w.m[0] != 0.f || w.m[1] != 0.f || w.m[2] != 0.f; }

// The liquid's share of a cell's open part below the plane.
FN float shareBelow(const Wall &w, const Plane &p) {
    if (!hasWall(w)) return cutVolume(fabsf(p.n[0]), fabsf(p.n[1]), fabsf(p.n[2]), p.t + 0.5f);
    float a[3] = {-0.5f, -0.5f, -0.5f}, b[3] = {0.5f, 0.5f, 0.5f};
    const float s = wetPart(p, w.m, w.w, a, b);
    return s >= 0.f ? s : p.t > 0.f ? 1.f : 0.f;
}
// The t that leaves the share `al` of the open part below the plane; false
// where the columns see nothing of the tank.
FN bool planeFor(const Wall &w, float al, Plane &p) {
    if (!hasWall(w)) {
        p.t = cutPlane(fabsf(p.n[0]), fabsf(p.n[1]), fabsf(p.n[2]), al) - 0.5f;
        return true;
    }
    Columns c;
    float a[3] = {-0.5f, -0.5f, -0.5f}, b[3] = {0.5f, 0.5f, 0.5f};
    columnsOf(p.n, w.m, w.w, a, b, c);
    if (!(c.all > 0.f)) return false;
    // V(t) is increasing and made of straight pieces: Newton's step where it
    // stays between what is known to be too little and too much.
    const float want = al * c.all;
    float lo = -0.5f, hi = 0.5f, t = fminf(fmaxf(p.t, -0.49f), 0.49f);
    for (int m = 0; m < 24; m++) {
        float rate;
        const float v = liquidIn(c, t, rate) - want;
        if (fabsf(v) <= 2e-7f * c.all) break;
        if (v < 0.f) lo = t; else hi = t;
        const float s = t - v / rate;
        t = rate > 0.f && s > lo && s < hi ? s : 0.5f * (lo + hi);
    }
    p.t = t;
    return true;
}

// The liquid's share of what lies in the slab of width w next to the high or
// low d-face of a cell and in the tank.
FN float shareOfSlab(const Wall &wall, const Plane &p, int d, bool hi, float w) {
    if (!hasWall(wall)) {
        const float al = cutVolume(fabsf(p.n[0]), fabsf(p.n[1]), fabsf(p.n[2]), p.t + 0.5f);
        return slabVolume(p.n, al, d, hi, w) / w;
    }
    float a[3] = {-0.5f, -0.5f, -0.5f}, b[3] = {0.5f, 0.5f, 0.5f};
    if (hi) a[d] = 0.5f - w; else b[d] = w - 0.5f;
    return wetPart(p, wall.m, wall.w, a, b);
}

// Where the plane's level does not change when it is turned and the liquid
// below it kept: the middle of the columns it cuts. False if it cuts none.
FN bool pivotOf(const Wall &w, const Plane &pl, float mid[3]) {
    float a[3] = {-0.5f, -0.5f, -0.5f}, b[3] = {0.5f, 0.5f, 0.5f};
    struct { float nd, weight; } c = {1.f, 0.f};
    const int d = largest(pl.n), p = (d + 1) % 3, q = (d + 2) % 3;
    int u = 0, v = 0, cut = 0;
    eachColumn(pl.n, w.m, w.w, a, b, c, [&](int m, float lo, float hi, float slope) {
        const float s = pl.t / c.nd;
        if (s > lo + slope && s < hi + slope) { u += 2 * (m % LINES) + 1; v += 2 * (m / LINES) + 1; cut++; }
    });
    if (!cut) return false;
    mid[p] = a[p] + (b[p] - a[p]) * (float)u / (float)(2 * LINES * cut);
    mid[q] = a[q] + (b[q] - a[q]) * (float)v / (float)(2 * LINES * cut);
    mid[d] = (pl.t - (pl.n[p] * mid[p] + pl.n[q] * mid[q])) / pl.n[d];
    return true;
}

// Shadow, along the largest part of n, of the plane's piece in the cell and in
// the tank, of a cell's face: the unit square cut by three straight lines.
// `mid` is the piece's centroid, from the cell's centre.
FN float shadowInside(const Wall &wall, const Plane &pl, float mid[3]) {
    const int d = largest(pl.n), p = (d + 1) % 3, q = (d + 2) % 3;
    const float nd = pl.n[d];
    // f0 + f1 x + f2 y >= 0
    const float s = 0.5f * fabsf(nd), k = wall.m[d] / nd;
    const float f[3][3] = {{s - pl.t, pl.n[p], pl.n[q]}, {s + pl.t, -pl.n[p], -pl.n[q]},
                           {wall.w - k * pl.t, k * pl.n[p] - wall.m[p], k * pl.n[q] - wall.m[q]}};
    float x[8] = {-0.5f, 0.5f, 0.5f, -0.5f}, y[8] = {-0.5f, -0.5f, 0.5f, 0.5f};
    int n = 4;
    for (int c = 0; c < (hasWall(wall) ? 3 : 2); c++) {
        float u[8], v[8];
        int m = 0;
        for (int i = 0; i < n; i++) {
            const int j = i + 1 < n ? i + 1 : 0;
            const float a = f[c][0] + f[c][1] * x[i] + f[c][2] * y[i], b = f[c][0] + f[c][1] * x[j] + f[c][2] * y[j];
            if (a >= 0.f) { u[m] = x[i]; v[m++] = y[i]; }
            if ((a >= 0.f) != (b >= 0.f)) { const float r = a / (a - b); u[m] = x[i] + r * (x[j] - x[i]); v[m++] = y[i] + r * (y[j] - y[i]); }
        }
        n = m;
        for (int i = 0; i < n; i++) { x[i] = u[i]; y[i] = v[i]; }
    }
    float area = 0.f, sx = 0.f, sy = 0.f;
    for (int i = 2; i < n; i++) {
        const float a = (x[i - 1] - x[0]) * (y[i] - y[0]) - (x[i] - x[0]) * (y[i - 1] - y[0]);
        area += a;
        sx += a * ((x[i - 1] - x[0]) + (x[i] - x[0]));
        sy += a * ((y[i - 1] - y[0]) + (y[i] - y[0]));
    }
    if (area == 0.f) return 0.f;
    mid[p] = x[0] + sx / (3.f * area);
    mid[q] = y[0] + sy / (3.f * area);
    mid[d] = (pl.t - (pl.n[p] * mid[p] + pl.n[q] * mid[q])) / nd;
    return 0.5f * fabsf(area);
}

// ---- the cells of the wall's list ------------------------------------------

FN Plane planeAt(int src, int slot) {
    const float *q = G.plane[src] + 4 * slot;
    return {{q[0], q[1], q[2]}, q[3]};
}
FN void keepPlane(int dst, int slot, const Plane &p) {
    float *q = G.plane[dst] + 4 * slot;
    for (int e = 0; e < 3; e++) q[e] = p.n[e];
    q[3] = p.t;
}

// 0 for the wall's cells in the tank, 1 and 2 beyond it, -1 for the whole ones
// next to those and 9 for all else.
FN int layerOf(int slot) { return slot < 0 ? (rimOf(slot) >= 0 ? -1 : 9) : slot < G.opens ? 0 : slot < G.second ? 1 : 2; }

// Does a cell that a wall cuts know where the surface is? A trace of liquid or
// of gas in it, left by a flux, says only that the plane touches the corner of
// what is open there, and would bend the surface towards that.
FN bool knows(float al) { return al > 1e-3f && al < 1.f - 1e-3f; }

// Fractions while the wall's cells are being renewed: theirs are still those
// of `old`, which nobody writes; all others are `now`'s.
struct Renewing {
    const float *now, *old;
    int n[3], s[3];
    FN float operator[](int c) const { return G.slot[c] >= 0 ? old[c] : now[c]; }
    FN float at(int i, int j, int k) const {
        i = min(max(i, 0), n[0] - 1);
        j = min(max(j, 0), n[1] - 1);
        k = min(max(k, 0), n[2] - 1);
        return (*this)[i + s[1] * j + s[2] * k];
    }
};

// Does the surface lie within 45 degrees of level, by the acceleration the
// liquid feels, with the liquid below?
FN bool facesUp(const float n[3]) {
    float up = 0.f, nn = 0.f, gg = 0.f;
    for (int e = 0; e < 3; e++) {
        const float m = n[e] * G.rh[e], g = (float)G.ctl->geff[e];
        up -= m * g;
        nn += m * m;
        gg += g * g;
    }
    return up > 0.f && 2.f * up * up > nn * gg;
}

// How far a neighbour o cells off lies at the same height: 1 at it, 0 above
// and below; 1 for all where nothing is known of the height.
FN float levelWith(const int o[3], const float g[3]) { // g: Ctl::geff
#ifdef OFGPU_CPU // the same for every cell of a launch
    static thread_local float of[6], kept[27];
    static thread_local unsigned known = 0;
    const int at = (o[0] + 1) + 3 * (o[1] + 1) + 9 * (o[2] + 1);
    for (int e = 0; e < 3; e++)
        if (of[e] != g[e] || of[e + 3] != G.h[e]) { of[e] = g[e]; of[e + 3] = G.h[e]; known = 0; }
    if (known >> at & 1) return kept[at];
    known |= 1u << at;
    float &level = kept[at];
#else
    float level;
#endif
    float up = 0.f, oo = 0.f, gg = 0.f;
    for (int e = 0; e < 3; e++) {
        const float x = (float)o[e] * G.h[e];
        up += x * g[e];
        oo += x * x;
        gg += g[e] * g[e];
    }
    level = gg > 0.f ? sq(sq(1.f - up * up / (oo * gg))) : 1.f;
    return level;
}

// The normal there. Three cells hold a column of a surface as steep as one cell
// a cell or so; what a wall cuts needs the true slope, so columns that end
// where they are clean, up to three cells off, are tried first.
FN void wallNormal(const Renewing &f, int i, int j, int k, int shut, float n[3]) {
    planeNormal(f, i, j, k, n);
    if (shut) return;
    const int d = largest(n), p = (d + 1) % 3, q = (d + 2) % 3;
    const float sg = n[d] > 0.f ? 1.f : -1.f;
    float slope[2] = {0.f, 0.f};
    for (int m = 0; m < 2; m++) {
        const int e = m ? q : p;
        if (G.L[0].n[e] == 1) continue;
        for (int o = -1; o <= 1; o += 2) {
            // Out of the liquid until the gas is clean, and into it until the
            // liquid is; a fold on the way has no height.
            float H = 0.f;
            for (int side = 1; side >= -1; side -= 2) {
                float last = -1.f;
                bool clean = false;
                for (int u = side > 0 ? 0 : 1; u <= 3 && !clean; u++) {
                    int c[3] = {i, j, k};
                    c[e] += o;
                    c[d] += (int)sg * side * u;
                    const float v = f.at(c[0], c[1], c[2]), g = side > 0 ? v : 1.f - v;
                    if (last >= 0.f && g > last + 1e-6f) return;
                    H += (float)side * g;
                    last = g;
                    clean = g <= MIXED_EPS;
                }
                if (!clean) return;
            }
            slope[m] -= 0.5f * (float)o * H;
        }
    }
    const float s = add3(fabsf(slope[0]), 1.f, fabsf(slope[1]));
    n[p] = slope[0] / s;
    n[q] = slope[1] / s;
    n[d] = sg / s;
}

// Which way a drop lies in a cell that a wall cuts, or a bubble: with nothing
// of its phase in the cells above and below, the differences around it are the
// solid's, which is a guess, and a drop drawn at the top of its cell is not in
// what leaves below: it is pushed for ever and does not fall (THEORY.md 12.2).
// So it lies on the low side of its cell, a bubble on the high one.
FN void lieLow(const float *real, float al, const int cc[3], int id, float n[3]) {
    const double *g = G.ctl->geff;
    int d = 0; // the axis nearest to gravity
    for (int e = 1; e < 3; e++) if (fabs(g[e]) > fabs(g[d])) d = e;
    if (g[d] == 0.0) return;
    const int s = G.L[0].s[d];
    for (int hi = 0; hi < 2; hi++) {
        if (cc[d] == (hi ? G.L[0].n[d] - 1 : 0) || G.open[d][id + hi * s] == 0.f) continue;
        const float v = real[id + (hi ? s : -s)];
        if ((al < 0.5f ? v : 1.f - v) > 1e-3f) return;
    }
    float x[3];
    for (int e = 0; e < 3; e++) x[e] = -(float)g[e] * G.h[e];
    const float all = add3(fabsf(x[0]), fabsf(x[1]), fabsf(x[2]));
    for (int e = 0; e < 3; e++) n[e] = x[e] / all;
}

// Of the nine cells a places along x from one of the wall's list: 1 if none
// holds liquid, 2 if none holds gas. The fractions are as `Renewing` has them.
FN int phasesAt(const Wall &w, int dst, int a) {
    const float *__restrict__ now = G.a[dst], *__restrict__ old = G.a[1 - dst];
    const Level &l = G.L[0];
    const int k = w.id / l.s[2], j = (w.id - k * l.s[2]) / l.s[1], i = min(max(w.id - k * l.s[2] - j * l.s[1] + a, 0), l.n[0] - 1);
    float least = 1.f, most = 0.f;
    for (int c = -1; c <= 1; c++)
        for (int b = -1; b <= 1; b++) {
            const int q = i + l.s[1] * min(max(j + b, 0), l.n[1] - 1) + l.s[2] * min(max(k + c, 0), l.n[2] - 1);
            const float v = (w.listed >> (13 + a + 3 * b + 9 * c) & 1 ? old : now)[q];
            least = fminf(least, v);
            most = fmaxf(most, v);
        }
    return (most <= MIXED_EPS) | (least >= 1.f - MIXED_EPS) << 1;
}
#ifdef OFGPU_CPU
// `phasesAt` of all three at once: a row of cells a load.
FN int phasesRound(const Wall &w, int dst) {
    const float *__restrict__ now = G.a[dst], *__restrict__ old = G.a[1 - dst];
    const Level &l = G.L[0];
    const int k = w.id / l.s[2], j = (w.id - k * l.s[2]) / l.s[1], i = w.id - k * l.s[2] - j * l.s[1];
    if (i == 0 || i == l.n[0] - 1) return phasesAt(w, dst, -1) & phasesAt(w, dst, 0) & phasesAt(w, dst, 1);
    __m128 least = _mm_set1_ps(1.f), most = _mm_setzero_ps();
    const __m128i lanes = _mm_setr_epi32(1, 2, 4, 0);
    for (int c = -1; c <= 1; c++)
        for (int b = -1; b <= 1; b++) {
            const int q = i - 1 + l.s[1] * min(max(j + b, 0), l.n[1] - 1) + l.s[2] * min(max(k + c, 0), l.n[2] - 1);
            const __m128 listed = _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(w.listed >> (12 + 3 * b + 9 * c)), lanes), lanes));
            const __m128 v = _mm_or_ps(_mm_and_ps(listed, _mm_loadu_ps(old + q)), _mm_andnot_ps(listed, _mm_loadu_ps(now + q)));
            least = _mm_min_ps(v, least); // of a number and none the number, as fminf
            most = _mm_max_ps(v, most);
        }
    const int none = _mm_movemask_ps(_mm_cmple_ps(most, _mm_set1_ps(MIXED_EPS))) & 7, full = _mm_movemask_ps(_mm_cmpge_ps(least, _mm_set1_ps(1.f - MIXED_EPS))) & 7;
    return (none == 7) | (full == 7) << 1;
}
#endif
// Is a cell like all 27 round it? Most of the list is, far from the surface.
FN bool isLone(float own, int phases) { return !isMixed(own) && (own <= MIXED_EPS ? phases & 1 : phases & 2); }

// Before `continueSurface`: the normals that it asks for, each found once - of
// the wall's cells in the tank, left where their planes go, and of the whole
// ones next to the list, with their planes - and the list of the cells that
// have a surface near them; the others are done here. The order of that list is
// not always the same, and nothing depends on it.
extern "C" __global__ void rimPlanes(int dst, int fill) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x, rim = m - G.opens, slot = m - 32 * ((G.opens + G.rims + 31) / 32);
    if (slot >= 0) {
        if (fill) return; // then all are
        // The list goes along x, so most cells have those beside them from the
        // threads beside their own.
        bool busy = false;
        const bool one = slot < G.walls;
        Wall w = {};
        w.id = -9;
        if (one) w = G.wall[slot];
#ifdef OFGPU_CPU // each for itself: the neighbours' answers are the same; the block's take places next to each other
        static thread_local int found[128], count;
        const int x = threadIdx.x;
        if (x == 0 || slot == 0) count = 0;
        if (one) {
            const float own = w.layer ? G.a[1 - dst][w.id] : G.real[dst][w.id];
            busy = isMixed(own) || !isLone(own, phasesRound(w, dst));
            if (busy) {
                found[count++] = slot;
            } else {
                G.a[dst][w.id] = own > 0.5f ? 1.f : 0.f;
                keepPlane(dst, slot, {{0.f, 0.f, 0.f}, 0.f});
            }
        }
        if (x == (int)blockDim.x - 1 && count) {
            const int from = atomicAdd(&G.ctl->busy, count);
            for (int m = 0; m < count; m++) G.busy[from + m] = found[m];
        }
#else
        const int lane = threadIdx.x & 31, mine = one ? phasesAt(w, dst, 0) : 0;
        const int lowId = __shfl_up_sync(0xffffffffu, w.id, 1), highId = __shfl_down_sync(0xffffffffu, w.id, 1);
        int low = __shfl_up_sync(0xffffffffu, mine, 1), high = __shfl_down_sync(0xffffffffu, mine, 1);
        if (one) {
            const float own = w.layer ? G.a[1 - dst][w.id] : G.real[dst][w.id];
            if (lane == 0 || lowId != w.id - 1) low = phasesAt(w, dst, -1);
            if (lane == 31 || highId != w.id + 1) high = phasesAt(w, dst, 1);
            busy = !isLone(own, low & mine & high);
            if (!busy) {
                G.a[dst][w.id] = own > 0.5f ? 1.f : 0.f;
                keepPlane(dst, slot, {{0.f, 0.f, 0.f}, 0.f});
            }
        }
        // the row's busy cells take places next to each other
        const unsigned row = __ballot_sync(0xffffffffu, busy);
        if (!row) return;
        int from = 0;
        if (__ffs(row) - 1 == lane) from = atomicAdd(&G.ctl->busy, __popc(row));
        from = __shfl_sync(0xffffffffu, from, __ffs(row) - 1);
        if (busy) G.busy[from + __popc(row & ((1u << lane) - 1))] = slot;
#endif
        return;
    }
    const Level &l = G.L[0];
    if (rim >= G.rims) return;
    const int id = rim < 0 ? G.wall[m].id : G.rim[rim];
    const float al = rim < 0 ? G.real[dst][id] : G.a[dst][id];
    if (!isMixed(al)) return;
    const int k = id / l.s[2], j = (id - k * l.s[2]) / l.s[1], i = id - k * l.s[2] - j * l.s[1];
    const Renewing f = {G.a[dst], G.a[1 - dst], {l.n[0], l.n[1], l.n[2]}, {1, l.s[1], l.s[2]}};
    float n[3], *q = rim < 0 ? G.plane[dst] + 4 * m : G.rimPlane + 4 * rim;
    wallNormal(f, i, j, k, rim < 0 ? G.wall[m].shut : 0, n);
    const int cc[3] = {i, j, k};
    if (rim < 0 && m < G.cuts) lieLow(G.real[dst], al, cc, id, n);
    for (int e = 0; e < 3; e++) q[e] = n[e];
    if (rim >= 0) q[3] = cutPlane(fabsf(n[0]), fabsf(n[1]), fabsf(n[2]), al) - 0.5f;
}

#ifdef OFGPU_CPU
// The 27 cells round one, known before: how far off, squared, and which of the
// plates `shut` counts lie between.
struct Around { int far[27], shut[27]; };
constexpr Around around() {
    Around a = {};
    for (int m = 0; m < 27; m++) {
        const int o[3] = {m % 3 - 1, m / 3 % 3 - 1, m / 9 - 1};
        for (int e = 0; e < 3; e++) {
            a.far[m] += o[e] * o[e];
            if (o[e]) a.shut[m] |= 1 << (2 * e + (o[e] > 0));
        }
    }
    return a;
}
static constexpr Around AROUND = around();
#endif

// The fraction of every cell of the wall's list after a sweep. With `fill`, at
// the start, the fractions of whole cells are stated for the case's mesh: the
// liquid that the open parts have is what lies below, and the closed cells the
// device has round that mesh take what continues it, in some rounds.
extern "C" __global__ void continueSurface(int dst, int fill) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= (fill ? G.walls : G.ctl->busy)) return;
    const int slot = fill ? m : G.busy[m];
    const Wall w = G.wall[slot];
    const Level &l = G.L[0];
    const int id = w.id, k = id / l.s[2], j = (id - k * l.s[2]) / l.s[1], i = id - k * l.s[2] - j * l.s[1];
    const int cc[3] = {i, j, k}, src = 1 - dst;
    const Renewing f = {G.a[dst], G.a[src], {l.n[0], l.n[1], l.n[2]}, {1, l.s[1], l.s[2]}};
    const bool open = w.layer == 0;
    Plane p = {{0.f, 0.f, 0.f}, 0.f};
    bool stated = fill;
    for (int e = 0; e < 3; e++) stated &= cc[e] >= G.pad[e] && cc[e] < G.pad[e] + G.user[e];
    if (stated) {
        const float al = G.a[dst][id];
        if (isMixed(al)) {
            wallNormal(f, i, j, k, w.shut, p.n);
            p.t = cutPlane(fabsf(p.n[0]), fabsf(p.n[1]), fabsf(p.n[2]), al) - 0.5f;
        }
        keepPlane(dst, slot, p);
        if (open) G.real[dst][id] = isPlane(p) ? shareBelow(w, p) : al;
        return;
    }
    const float al = open ? G.real[dst][id] : 0.f;
    const float *__restrict__ now = G.a[dst], *__restrict__ old = G.a[src], *__restrict__ real = G.real[dst], *__restrict__ cap = G.cap;
    const int *__restrict__ slots = G.slot;
    const float own = open ? al : f[id];
    // All that is asked of the 27 cells is read at once: one after the other
    // would take most of the time.
    int at[27], sq[27];
    float there[27];
    int in = 0; // those in the mesh
#ifdef OFGPU_CPU
    if (i > 0 && j > 0 && k > 0 && i < l.n[0] - 1 && j < l.n[1] - 1 && k < l.n[2] - 1) { // as below, for a cell inside
        in = (1 << 27) - 1;
        for (int m = 0, c = -1; c <= 1; c++)
            for (int b = -1; b <= 1; b++)
                for (int a = -1; a <= 1; a++, m++) {
                    const int q = id + a + l.s[1] * b + l.s[2] * c;
                    at[m] = q;
                    sq[m] = slots[q];
                    there[m] = sq[m] >= 0 ? old[q] : now[q];
                }
    } else
#endif
    for (int m = 0; m < 27; m++) {
        const int o[3] = {m % 3 - 1, m / 3 % 3 - 1, m / 9 - 1};
        bool inside = true;
        at[m] = 0;
        for (int e = 0; e < 3; e++) {
            const int x = cc[e] + o[e], y = min(max(x, 0), l.n[e] - 1);
            inside &= x == y;
            at[m] += l.s[e] * y;
        }
        in |= (int)inside << m;
        sq[m] = slots[at[m]];
        const float n = now[at[m]], p = old[at[m]];
        there[m] = sq[m] >= 0 ? p : n;
    }
    if (fill && isLone(own, phasesAt(w, dst, -1) & phasesAt(w, dst, 0) & phasesAt(w, dst, 1))) {
        G.a[dst][id] = own > 0.5f ? 1.f : 0.f;
        keepPlane(dst, slot, p);
        return;
    }
    // The planes of the neighbours that have a surface, continued to here; the
    // nearer and the wider open the more.
    float sum = 0.f, wet = 0.f, all = 0.f, n[3] = {0.f, 0.f, 0.f}, t = 0.f;
    unsigned planes = 0;
    const float pull[3] = {(float)G.ctl->geff[0], (float)G.ctl->geff[1], (float)G.ctl->geff[2]};
    float g[27], held[27];
    for (int m = 0; m < 27; m++) { g[m] = cap[at[m]]; held[m] = real[at[m]]; }
    for (int m = 0; m < 27; m++) {
#ifdef OFGPU_CPU // what is asked of few is not worked out for all
        if (const int layer = layerOf(sq[m]); m == 13 || !(in >> m & 1) || (w.shut & AROUND.shut[m]) || layer > 2 || !(layer < w.layer || (open && layer == 0))) continue;
#endif
        const int o[3] = {m % 3 - 1, m / 3 % 3 - 1, m / 9 - 1};
        const int far = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
        bool asked = m != 13 && (in >> m & 1);
        for (int e = 0; e < 3; e++) asked &= !(o[e] && (w.shut >> (2 * e + (o[e] > 0)) & 1));
        const int layer = layerOf(sq[m]);
        asked &= layer <= 2 && (layer < w.layer || (open && layer == 0));
        if (!asked) continue;
        g[m] = (layer > 0 ? 0.1f : g[m]) / (float)far;
        if (layer == 0 && !fill) there[m] = held[m];
        const float same = levelWith(o, pull);
        all += same * g[m];
        wet += same * g[m] * there[m];
        if (layer < 0 ? isMixed(there[m]) : layer > 0 || knows(there[m])) planes |= 1u << m;
    }
    for (; planes; planes &= planes - 1) {
        const int m = __ffs(planes) - 1;
        const float *q = sq[m] < 0 ? G.rimPlane + 4 * rimOf(sq[m]) : G.plane[src] + 4 * sq[m];
        const Plane u = {{q[0], q[1], q[2]}, q[3]};
        if (!isPlane(u)) continue;
        sum += g[m];
        for (int e = 0; e < 3; e++) n[e] += g[m] * u.n[e];
        t += g[m] * (u.t + add3(u.n[0] * (m % 3 - 1), u.n[1] * (m / 3 % 3 - 1), u.n[2] * (m / 9 - 1)));
    }
    const float len = add3(fabsf(n[0]), fabsf(n[1]), fabsf(n[2]));
    Plane x = {{0.f, 0.f, 0.f}, 0.f};
    if (sum > 0.f && len > 0.1f * sum) x = {{n[0] / len, n[1] / len, n[2] / len}, t / len};
    // Behind a wall along the mesh the value of the nearest cell goes on, as in
    // a box, where the surface is far from level: a plane there leaves films
    // beside the wall. A surface near its rest needs the plane to stay so, under
    // a roof it touches, and so does every cell next to a slanted wall.
    if (w.layer == 1 && !fill && isPlane(x) && !facesUp(x.n)) {
        int best = 4, whole = -1;
        bool cut = false;
        for (int m = 0; m < 27; m++) {
            const int a = m % 3 - 1, b = m / 3 % 3 - 1, c = m / 9 - 1, far = a * a + b * b + c * c;
            if (!(in >> m & 1) || cap[at[m]] == 0.f) continue;
            cut |= sq[m] >= 0 && sq[m] < G.cuts;
            if (far < best) { best = far; whole = at[m]; }
        }
        if (whole >= 0 && !cut) {
            G.a[dst][id] = G.real[dst][whole];
            keepPlane(dst, slot, p);
            return;
        }
    }
    // Without a plane, as where the surface lies on a face of the mesh, what is
    // open knows by itself; the solid is as most of what is next to it at its
    // own height. The majority of all is the gas where the tank widens upwards.
    float v = open ? (hasWall(w) ? (al > 0.5f ? 1.f : 0.f) : al) : all > 0.f && wet > 0.5f * all ? 1.f : 0.f;
    if (open && (hasWall(w) ? knows(al) : isMixed(al))) {
        p = planeAt(dst, slot);
        p.t = planeAt(src, slot).t;
        if (planeFor(w, al, p)) {
            v = cutVolume(fabsf(p.n[0]), fabsf(p.n[1]), fabsf(p.n[2]), p.t + 0.5f);
            G.a[dst][id] = fminf(fmaxf(v, 2.f * MIXED_EPS), 1.f - 2.f * MIXED_EPS);
            keepPlane(dst, slot, p);
            return;
        }
        p.n[0] = p.n[1] = p.n[2] = 0.f;
    }
    if (isPlane(x) && (!open || hasWall(w))) {
        if (open) {
            // It may touch what is open here, no more: there is next to
            // nothing of the one phase, and a face it called wet would be
            // pushed as if there were.
            Plane e = x;
            if (planeFor(w, fminf(fmaxf(al, 1e-3f), 1.f - 1e-3f), e)) x.t = al < 0.5f ? fminf(x.t, e.t) : fmaxf(x.t, e.t);
        }
        v = cutVolume(fabsf(x.n[0]), fabsf(x.n[1]), fabsf(x.n[2]), x.t + 0.5f);
        if (isMixed(v)) p = x;
    }
    G.a[dst][id] = v;
    keepPlane(dst, slot, p);
}
