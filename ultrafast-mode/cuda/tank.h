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
// a and b close in on what is in the tank first, so that the columns see a
// corner however small.
FN void columnsOf(const float n[3], const float m[3], float w, float a[3], float b[3], Columns &c) {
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
    c.weight = (b[p] - a[p]) * (b[q] - a[q]) / (float)(LINES * LINES);
    c.nd = nd;
    c.all = 0.f;
    for (int v = 0; v < LINES; v++)
        for (int u = 0; u < LINES; u++) {
            const float x = a[p] + (b[p] - a[p]) * ((float)u + 0.5f) / LINES, y = a[q] + (b[q] - a[q]) * ((float)v + 0.5f) / LINES;
            const float r = w - (m[p] * x + m[q] * y);
            float lo = from, hi = to;
            if (md > 1e-6f) hi = fminf(hi, r / md);
            else if (md < -1e-6f) lo = fmaxf(lo, r / md);
            else if (r < 0.f) hi = lo;
            hi = fmaxf(hi, lo);
            const float slope = (n[p] * x + n[q] * y) / nd;
            c.lo[u + LINES * v] = lo + slope;
            c.hi[u + LINES * v] = hi + slope;
            c.all += (hi - lo) * c.weight;
        }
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
    Columns c;
    float a[3] = {-0.5f, -0.5f, -0.5f}, b[3] = {0.5f, 0.5f, 0.5f};
    columnsOf(p.n, w.m, w.w, a, b, c);
    if (!(c.all > 0.f)) return p.t > 0.f ? 1.f : 0.f;
    float rate;
    return liquidIn(c, p.t, rate) / c.all;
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
    Columns c;
    columnsOf(p.n, wall.m, wall.w, a, b, c);
    float rate;
    return c.all > 0.f ? liquidIn(c, p.t, rate) / c.all : -1.f;
}

// Where the plane's level does not change when it is turned and the liquid
// below it kept: the middle of the columns it cuts. False if it cuts none.
FN bool pivotOf(const Wall &w, const Plane &pl, float mid[3]) {
    float a[3] = {-0.5f, -0.5f, -0.5f}, b[3] = {0.5f, 0.5f, 0.5f};
    Columns c;
    columnsOf(pl.n, w.m, w.w, a, b, c);
    const int d = largest(pl.n), p = (d + 1) % 3, q = (d + 2) % 3;
    const float s = pl.t / c.nd;
    int u = 0, v = 0, cut = 0;
    for (int m = 0; m < LINES * LINES; m++)
        if (s > c.lo[m] && s < c.hi[m]) { u += 2 * (m % LINES) + 1; v += 2 * (m / LINES) + 1; cut++; }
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
FN float levelWith(const int o[3]) {
    float up = 0.f, oo = 0.f, gg = 0.f;
    for (int e = 0; e < 3; e++) {
        const float x = (float)o[e] * G.h[e], g = (float)G.ctl->geff[e];
        up += x * g;
        oo += x * x;
        gg += g * g;
    }
    return gg > 0.f ? sq(sq(1.f - up * up / (oo * gg))) : 1.f;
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

// The fraction of every cell of the wall's list after a sweep. With `fill`, at
// the start, the fractions of whole cells are stated for the case's mesh: the
// liquid that the open parts have is what lies below, and the closed cells the
// device has round that mesh take what continues it, in some rounds.
extern "C" __global__ void continueSurface(int dst, int fill) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= G.walls) return;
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
    // Most of the wall is far from the surface.
    bool lone = true;
    const float own = open ? al : f[id];
    for (int c = -1; c <= 1 && lone; c++)
        for (int b = -1; b <= 1; b++)
            for (int a = -1; a <= 1; a++) {
                const float v = f.at(i + a, j + b, k + c);
                if (own <= MIXED_EPS ? v > MIXED_EPS : v < 1.f - MIXED_EPS) lone = false;
            }
    if (lone && !isMixed(own)) {
        G.a[dst][id] = own > 0.5f ? 1.f : 0.f;
        keepPlane(dst, slot, p);
        return;
    }
    // The planes of the neighbours that have a surface, continued to here; the
    // nearer and the wider open the more.
    float sum = 0.f, wet = 0.f, all = 0.f, n[3] = {0.f, 0.f, 0.f}, t = 0.f;
    for (int c = -1; c <= 1; c++)
        for (int b = -1; b <= 1; b++)
            for (int a = -1; a <= 1; a++) {
                const int o[3] = {a, b, c}, at[3] = {i + a, j + b, k + c};
                bool in = a || b || c;
                for (int e = 0; e < 3; e++) {
                    in &= at[e] >= 0 && at[e] < l.n[e];
                    in &= !(o[e] && (w.shut >> (2 * e + (o[e] > 0)) & 1));
                }
                if (!in) continue;
                const int q = at[0] + l.s[1] * at[1] + l.s[2] * at[2], sq = G.slot[q];
                const int layer = sq >= 0 ? G.wall[sq].layer : isWhole(sq) ? -1 : 9;
                if (layer > 2 || (layer >= w.layer && !(open && layer == 0))) continue;
                const float g = (layer > 0 ? 0.1f : G.cap[q]) / (float)(a * a + b * b + c * c);
                const float v = layer == 0 && !fill ? G.real[dst][q] : f[q];
                const float same = levelWith(o);
                all += same * g;
                wet += same * g * v;
                Plane u;
                if (layer < 0) {
                    if (!isMixed(v)) continue;
                    wallNormal(f, at[0], at[1], at[2], 0, u.n);
                    u.t = cutPlane(fabsf(u.n[0]), fabsf(u.n[1]), fabsf(u.n[2]), v) - 0.5f;
                } else {
                    if (layer == 0 && !knows(v)) continue;
                    u = planeAt(src, sq);
                    if (!isPlane(u)) continue;
                }
                sum += g;
                for (int e = 0; e < 3; e++) n[e] += g * u.n[e];
                t += g * (u.t + add3(u.n[0] * a, u.n[1] * b, u.n[2] * c));
            }
    const float len = add3(fabsf(n[0]), fabsf(n[1]), fabsf(n[2]));
    Plane x = {{0.f, 0.f, 0.f}, 0.f};
    if (sum > 0.f && len > 0.1f * sum) x = {{n[0] / len, n[1] / len, n[2] / len}, t / len};
    // Behind a wall along the mesh the value of the nearest cell goes on, as in
    // a box, where the surface is far from level: a plane there leaves films
    // beside the wall. A surface near its rest needs the plane to stay so, under
    // a roof it touches, and so does every cell next to a slanted wall.
    if (w.layer == 1 && !fill) {
        int best = 4, whole = -1;
        bool cut = false;
        for (int c = -1; c <= 1; c++)
            for (int b = -1; b <= 1; b++)
                for (int a = -1; a <= 1; a++) {
                    const int at[3] = {i + a, j + b, k + c}, far = a * a + b * b + c * c;
                    if (at[0] < 0 || at[1] < 0 || at[2] < 0 || at[0] >= l.n[0] || at[1] >= l.n[1] || at[2] >= l.n[2]) continue;
                    const int q = at[0] + l.s[1] * at[1] + l.s[2] * at[2], sq = G.slot[q];
                    if (G.cap[q] == 0.f) continue;
                    cut |= sq >= 0 && hasWall(G.wall[sq]);
                    if (far < best) { best = far; whole = q; }
                }
        if (whole >= 0 && !cut && isPlane(x) && !facesUp(x.n)) {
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
        wallNormal(f, i, j, k, w.shut, p.n);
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
