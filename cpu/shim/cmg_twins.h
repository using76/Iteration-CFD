// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The kernels of cartesian_mg.cu that the profile names as dear, a row of cells at
// once. A cell's sum takes its terms in the source's order; here a row takes the
// first term for all its cells, then the second, so each pass is a plain loop that
// the compiler makes wide. A cell without a neighbour leaves its pass out, as
// there. The source stays in the table beside each (kernel.h); src/kernels.rs
// holds the two against each other bit for bit.
#pragma once
namespace KERNELS {

constexpr int ROW = 256; // cells at once

// row(q, len): cells q.id to q.id + len of one row, of those from `from` to `to`.
template <class R> FROM void rowsOf(const int n[3], int from, int to, const R &row) {
    while (from < to) {
        const MgCell q = mgCell(n, from);
        const int len = min(min(n[0] - q.c[0], to - from), ROW);
        row(q, len);
        from += len;
    }
}
// go(a, side, i0, i1, b, m): the cells i0 to i1 of the row have a neighbour on that
// side of axis a, the first cell's would be m, and the coupling lies at b.
template <class G> FROM void sidesOf(const int n[3], const int s[3], const MgCell &q, int len, const G &go) {
    for (int a = 0; a < 3; a++) {
        const int low = a == 0 ? q.c[0] == 0 : 0, high = a == 0 ? len - (q.c[0] + len == n[0]) : len;
        if (a == 0 || q.c[a] > 0) go(a, -1, low, len, q.id - s[a], q.id - s[a]);
        if (a == 0 || q.c[a] + 1 < n[a]) go(a, 1, 0, high, q.id, q.id + s[a]);
    }
}
// mgProduct of a field that lies in memory.
FROM void productRow(const MgLevel &l, const MgCell &q, int len, const float *of, float *__restrict s) {
    const float *__restrict own = of + q.id, *__restrict ex = l.ex + q.id;
    for (int i = 0; i < len; i++) s[i] = ex[i] * own[i];
    sidesOf(l.n, l.s, q, len, [&](int a, int, int i0, int i1, int at, int m) {
        const float *__restrict b = l.b[a] + at, *__restrict v = of + m;
        for (int i = i0; i < i1; i++) s[i] += b[i] * (own[i] - v[i]);
    });
}

FROM void downRows(const MgLevel &l, int from, int to) {
    rowsOf(l.n, from, to, [&](const MgCell &q, int len) {
        float s[ROW];
        for (int i = 0; i < len; i++) s[i] = 0.f;
        sidesOf(l.n, l.s, q, len, [&](int a, int, int i0, int i1, int at, int m) {
            const float *__restrict b = l.b[a] + at, *__restrict di = l.di + m, *__restrict r = l.r + m;
            for (int i = i0; i < i1; i++) s[i] += b[i] * (MG_OM1 * di[i] * r[i]);
        });
        const float *__restrict di = l.di + q.id, *__restrict r = l.r + q.id;
        float *__restrict x = l.x + q.id;
        for (int i = 0; i < len; i++) {
            const float x1 = MG_OM1 * di[i] * r[i];
            x[i] = x1 + MG_OM2 * (di[i] * (r[i] + s[i]) - x1);
        }
    });
}

FROM void restrictRows(const MgLevel &l, const MgLevel &m, int from, int to) {
    while (from < to) {
        const MgCell q = mgCell(m.n, from);
        const int *first = m.start[0] + q.c[0], i0 = first[0];
        int len = min(m.n[0] - q.c[0], to - from);
        while (len > 1 && first[len] - i0 > ROW) len = (len + 1) / 2;
        if (first[len] - i0 > ROW) { // one cell of a very long row
            mgRestrict(l, m, from++);
            continue;
        }
        bool pairs = true;
        for (int c = 0; c < len; c++) pairs = pairs && first[c + 1] - first[c] == 2;
        float *__restrict s = m.r + from;
        for (int c = 0; c < len; c++) s[c] = 0.f;
        for (int k = m.start[2][q.c[2]]; k < m.start[2][q.c[2] + 1]; k++)
            for (int j = m.start[1][q.c[1]]; j < m.start[1][q.c[1] + 1]; j++) {
                MgCell f;
                f.id = i0 + l.s[1] * j + l.s[2] * k;
                f.c[0] = i0; f.c[1] = j; f.c[2] = k;
                float left[ROW];
                const int fine = first[len] - i0;
                productRow(l, f, fine, l.x, left);
                const float *__restrict r = l.r + f.id;
                for (int i = 0; i < fine; i++) left[i] = r[i] - left[i];
                if (pairs) {
                    for (int c = 0; c < len; c++) s[c] = s[c] + left[2 * c] + left[2 * c + 1];
                    continue;
                }
                for (int c = 0; c < len; c++)
                    for (int i = first[c]; i < first[c + 1]; i++) s[c] += left[i - i0];
            }
        from += len;
    }
}

FROM void upRows(const MgLevel &l, const MgLevel &m, int from, int to) {
    rowsOf(l.n, from, to, [&](const MgCell &q, int len) {
        // y = x and what the coarser level has for the cell, in this row and beside it.
        const auto fill = [&](float *__restrict y, int c0, int c1, int c2, int count) {
            const float *__restrict x = l.x + c0 + l.s[1] * c1 + l.s[2] * c2, *__restrict mx = m.x + m.s[1] * l.parent[1][c1] + m.s[2] * l.parent[2][c2];
            const int *__restrict up = l.parent[0] + c0;
            for (int i = 0; i < count; i++) y[i] = x[i] + mx[up[i]];
        };
        float room[ROW + 2], s[ROW], beside[ROW];
        const int low = q.c[0] > 0, high = q.c[0] + len < l.n[0];
        fill(room + 1 - low, q.c[0] - low, q.c[1], q.c[2], len + low + high);
        const float *y = room + 1, *__restrict ex = l.ex + q.id;
        for (int i = 0; i < len; i++) s[i] = ex[i] * y[i];
        sidesOf(l.n, l.s, q, len, [&](int a, int side, int i0, int i1, int at, int) {
            const float *__restrict b = l.b[a] + at, *v = y + side;
            if (a > 0) {
                fill(beside, q.c[0], q.c[1] + (a == 1 ? side : 0), q.c[2] + (a == 2 ? side : 0), len);
                v = beside;
            }
            for (int i = i0; i < i1; i++) s[i] += b[i] * (y[i] - v[i]);
        });
        const float *__restrict di = l.di + q.id, *__restrict r = l.r + q.id;
        float *__restrict t = l.t + q.id;
        for (int i = 0; i < len; i++) t[i] = y[i] + MG_OM2 * di[i] * (r[i] - s[i]);
    });
}

FROM void lastRows(const MgLevel &l, int from, int to) {
    rowsOf(l.n, from, to, [&](const MgCell &q, int len) {
        float s[ROW];
        productRow(l, q, len, l.t, s);
        const float *__restrict di = l.di + q.id, *__restrict r = l.r + q.id, *__restrict t = l.t + q.id;
        float *__restrict x = l.x + q.id;
        for (int i = 0; i < len; i++) x[i] = t[i] + MG_OM1 * di[i] * (r[i] - s[i]);
    });
}

// ---- the kernels -------------------------------------------------------------------

static void cmgDownTwin(const Span &span, const oflabel *lev, const oflabel *maps, float *pool, oflabel v) {
    if (kryStop[0] != 0) return;
    const MgLevel l = mgLevel(lev, maps, pool, v);
    downRows(l, (int)span.from, least(span.to, l.cells));
}
static void cmgRestrictTwin(const Span &span, const oflabel *lev, const oflabel *maps, float *pool, oflabel v) {
    if (kryStop[0] != 0) return;
    const MgLevel m = mgLevel(lev, maps, pool, v);
    restrictRows(mgLevel(lev, maps, pool, v - 1), m, (int)span.from, least(span.to, m.cells));
}
static void cmgUpTwin(const Span &span, const oflabel *lev, const oflabel *maps, float *pool, oflabel v) {
    if (kryStop[0] != 0) return;
    const MgLevel l = mgLevel(lev, maps, pool, v);
    upRows(l, mgLevel(lev, maps, pool, v + 1), (int)span.from, least(span.to, l.cells));
}
static void cmgLastTwin(const Span &span, const oflabel *lev, const oflabel *maps, float *pool, oflabel v) {
    if (kryStop[0] != 0) return;
    const MgLevel l = mgLevel(lev, maps, pool, v);
    lastRows(l, (int)span.from, least(span.to, l.cells));
}
// One block, whose lanes share each loop out: here each loop is whole.
static void cmgTailTwin(const Span &, const oflabel *lev, const oflabel *maps, float *pool, oflabel tail, oflabel nLev) {
    if (kryStop[0] != 0) return;
    for (int v = tail; v < nLev; v++) {
        const MgLevel l = mgLevel(lev, maps, pool, v - 1), m = mgLevel(lev, maps, pool, v);
        restrictRows(l, m, 0, m.cells);
        if (v + 1 < nLev) downRows(m, 0, m.cells);
        else for (int id = 0; id < m.cells; id++) m.x[id] = m.di[id] * m.r[id];
    }
    for (int v = nLev - 2; v >= tail; v--) {
        const MgLevel l = mgLevel(lev, maps, pool, v), m = mgLevel(lev, maps, pool, v + 1);
        upRows(l, m, 0, l.cells);
        lastRows(l, 0, l.cells);
    }
}

// cells(at, count, x): the lanes from x on have the cells from `at` on; what a lane
// adds goes into sum[x], and lane 0's sum of a block into partials.
template <class C> FROM void sumBlocks(const Span &span, ofacc *partials, int cells, const C &each) {
    const int lanes = (int)laneNow.size.x;
    for (unsigned b = span.first; b < span.last; b++) {
        ofacc sum[MOST_LANES];
        for (int x = 0; x < lanes; x++) sum[x] = 0;
        for (long long at = (long long)b * lanes; at < cells; at += (long long)lanes * laneNow.grid.x) each((int)at, least(lanes, cells - at), sum);
        partials[b] = sumOfLanes(sum, lanes);
    }
}
static void cmgLastDotTwin(const Span &span, ofacc *__restrict partials, const oflabel *lev, const oflabel *maps, float *pool) {
    if (kryStop[0] != 0) return;
    const MgLevel l = mgLevel(lev, maps, pool, 0);
    sumBlocks(span, partials, l.cells, [&](int at, int count, ofacc *__restrict sum) {
        lastRows(l, at, at + count);
        const float *__restrict x = l.x + at, *__restrict r = l.r + at;
        for (int i = 0; i < count; i++) sum[i] += (ofacc)x[i] * (ofacc)r[i];
    });
}
static void cmgDirectionTwin(const Span &span, ofacc *__restrict partials, ofscalar *__restrict pNew, ofscalar *__restrict q, const ofscalar *__restrict p,
                             const float *__restrict z, const ofscalar *__restrict A, const ofscalar *__restrict betaPtr, oflabel nx, oflabel ny, oflabel nz, oflabel first) {
    if (kryStop[0] != 0) return;
    const int n[3] = {nx, ny, nz}, s[3] = {1, nx, nx * ny}, cells = nx * ny * nz;
    const ofscalar beta = first ? (ofscalar)0 : betaPtr[0];
    sumBlocks(span, partials, cells, [&](int from, int count, ofacc *sum) {
        rowsOf(n, from, from + count, [&](const MgCell &c, int len) {
            ofscalar d[ROW], Ap[ROW];
            const ofscalar *__restrict p0 = p + c.id, *__restrict A0 = A + c.id;
            const float *__restrict z0 = z + c.id;
            for (int i = 0; i < len; i++) d[i] = (ofscalar)z0[i] + beta * p0[i];
            for (int i = 0; i < len; i++) Ap[i] = A0[i] * d[i];
            sidesOf(n, s, c, len, [&](int a, int, int i0, int i1, int at, int m) {
                const ofscalar *__restrict u = A + (a + 1) * cells + at, *__restrict pm = p + m;
                const float *__restrict zm = z + m;
                for (int i = i0; i < i1; i++) Ap[i] += u[i] * ((ofscalar)zm[i] + beta * pm[i] - d[i]);
            });
            ofscalar *__restrict to = pNew + c.id, *__restrict of = q + c.id;
            ofacc *__restrict into = sum + (c.id - from);
            for (int i = 0; i < len; i++) to[i] = d[i];
            for (int i = 0; i < len; i++) of[i] = Ap[i];
            for (int i = 0; i < len; i++) into[i] += (ofacc)d[i] * (ofacc)Ap[i];
        });
    });
}
}
