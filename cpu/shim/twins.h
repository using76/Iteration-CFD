// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// Kernels a second time, a row of lanes at once (simd.h), for those the profile
// names as dear. The first way, the common source of ultrafast-mode/cuda lane by
// lane, stays in the table beside each: tests/engine.rs holds the two against
// each other bit for bit, and OFGPU_CPU_PLAIN=1 runs it. So the operations and
// their order are the source's, and what is rare in a row goes to the source
// itself, lane by lane (`byLane`).
//
// Rows are read a little beyond their ends; the engine leaves room before and
// after every allocation (src/lib.rs).
#pragma once
#include "simd.h"

constexpr int LANES = BX * BY;

// A launch, for a lane that is done by the common source.
struct Place {
    void *const *params;
    const unsigned *grid;
    unsigned block;
    int bx, by, k; // of the block
};
template <auto F> FROM void byLane(const Place &w, int x, int y) {
    lane.size = {BX, BY, 1};
    lane.grid = {w.grid[0], w.grid[1], w.grid[2]};
    lane.block = {(unsigned)w.bx, (unsigned)w.by, (unsigned)w.k};
    lane.thread = {(unsigned)x, (unsigned)y, 0};
    Call<F>::once(w.params);
}
template <auto F> FROM void byLanes(const Place &w, int x, int y, M which) {
    for (unsigned b = bits(which); b; b &= b - 1) byLane<F>(w, x + __ffs((int)b) - 1, y);
}
template <class R> FROM void eachBlock(void *const *p, const unsigned *grid, unsigned first, unsigned last, const R &f) {
    for (unsigned b = first; b < last; b++) f(Place{p, grid, b, (int)(b % grid[0]), (int)(b / grid[0] % grid[1]), (int)(b / grid[0] / grid[1])});
}
// row(y, j, k, i0, i1): the rows of a block that have cells of the level.
template <class R> FROM void cellRows(const Level &l, const Place &w, const R &row) {
    const int i0 = w.bx * BX, i1 = min(i0 + BX, l.n[0]);
    if (w.k >= l.n[2] || i0 >= i1) return;
    for (int y = 0; y < BY && w.by * BY + y < l.n[1]; y++) row(y, w.by * BY + y, w.k, i0, i1);
}

// ---- the operators of pressure.h ------------------------------------------------

// Which of a row's neighbours there are.
struct Beside {
    bool jl, jh, kl, kh;
    __forceinline Beside(const Level &l, int j, int k) : jl(j > 0), jh(j < l.n[1] - 1), kl(k > 0), kh(k < l.n[2] - 1) {}
};
template <class V> FROM F neighbours(const Level &l, const Beside &b, int c, int i, const V &val) {
    const int y = l.s[1], z = l.s[2];
    F s = only(~atPlace(i, 0), load(l.b[0] + c) * val(c - 1)) + only(below(i, l.n[0] - 1), load(l.b[0] + c + 1) * val(c + 1));
    s = s + ((b.jl ? load(l.b[1] + c) * val(c - y) : none()) + (b.jh ? load(l.b[1] + c + y) * val(c + y) : none()));
    if (l.n[2] > 1) s = s + ((b.kl ? load(l.b[2] + c) * val(c - z) : none()) + (b.kh ? load(l.b[2] + c + z) * val(c + z) : none()));
    return s;
}
template <class V> FROM F outflow(const Level &l, const Beside &b, int c, int i, F v, const V &val) {
    const int y = l.s[1], z = l.s[2];
    F s = load(l.b[0] + c) * (v - only(~atPlace(i, 0), val(c - 1))) + load(l.b[0] + c + 1) * (v - only(below(i, l.n[0] - 1), val(c + 1)));
    s = s + (load(l.b[1] + c) * (v - (b.jl ? val(c - y) : none())) + load(l.b[1] + c + y) * (v - (b.jh ? val(c + y) : none())));
    if (G.three) s = s + (load(l.b[2] + c) * (v - (b.kl ? val(c - z) : none())) + load(l.b[2] + c + z) * (v - (b.kh ? val(c + z) : none())));
    return s;
}
FROM F diagonalRow(const Level &l, int c) {
    F s = (load(l.b[0] + c) + load(l.b[0] + c + 1)) + (load(l.b[1] + c) + load(l.b[1] + c + l.s[1]));
    if (G.three) s = s + (load(l.b[2] + c) + load(l.b[2] + c + l.s[2]));
    return s;
}

FROM void downRow(const Level &l, int j, int k, int i0, int i1) {
    const Beside b(l, j, k);
    const F om1 = all(OM1), om2 = all(OM2);
    for (int i = i0; i < i1; i += W) {
        const int c = i + l.s[1] * j + l.s[2] * k;
        const F r = load(l.r + c), di = load(l.di + c), x1 = om1 * (r * di);
        const F s = neighbours(l, b, c, i, [&](int m) { return om1 * (load(l.r + m) * load(l.di + m)); });
        store(l.x + c, below(i, i1), x1 + om2 * (di * ((r - om1 * r) + s)));
    }
}
FROM void upLastRow(const Level &l, int j, int k, int i0, int i1, double *dot) {
    const Beside b(l, j, k);
    const F om1 = all(OM1);
    for (int i = i0; i < i1; i += W) {
        const int c = i + l.s[1] * j + l.s[2] * k;
        const F t = load(l.t + c), s = neighbours(l, b, c, i, [&](int m) { return load(l.t + m); });
        const F r = load(l.r + c), x = (t - om1 * t) + om1 * (load(l.di + c) * (r + s));
        const M in = below(i, i1);
        store(l.x + c, in, x);
        if (dot) storeProduct(dot + (i - i0), in, x, r);
    }
}
FROM void coarsestRow(const Level &l, int j, int k, const float *from, float *to) {
    const Beside b(l, j, k);
    const F om = all(0.8f);
    for (int i = 0; i < l.n[0]; i += W) {
        const int c = i + l.s[1] * j + l.s[2] * k;
        const F x = load(from + c), s = neighbours(l, b, c, i, [&](int m) { return load(from + m); });
        store(to + c, below(i, l.n[0]), (x - om * x) + om * (load(l.di + c) * (load(l.r + c) + s)));
    }
}

// At most BX coarse cells of a row of m, from its finer level l.
FROM void restrictRow(const Level &l, const Level &m, int J, int K, int I0, int I1) {
    const int from = start(l, 0, I0), to = start(l, 0, I1), j0 = start(l, 1, J), k0 = start(l, 2, K);
    const int nj = start(l, 1, J + 1) - j0, nk = start(l, 2, K + 1) - k0;
    float left_[2 * BX + 2 + W], sx[3][BX], sy[3][BX];
    float *out = m.r + I0 + m.s[1] * J + m.s[2] * K;
    int at[BX + 1];
    for (int I = I0; I <= I1; I++) at[I - I0] = start(l, 0, I) - from;
    const int n = I1 - I0;
    auto join = [](float *to, const float (*v)[BX], int rows, int n) { // rows of three or fewer, as restrictCell adds them
        if (rows == 3) for (int c = 0; c < n; c++) to[c] = (v[0][c] + v[2][c]) + v[1][c];
        else if (rows == 2) for (int c = 0; c < n; c++) to[c] = v[0][c] + v[1][c];
        else for (int c = 0; c < n; c++) to[c] = v[0][c] + 0.f;
    };
    for (int c = 0; c < nk; c++) {
        for (int b = 0; b < nj; b++) {
            const int j = j0 + b, k = k0 + c, row = l.s[1] * j + l.s[2] * k;
            const Beside near(l, j, k);
            for (int i = from; i < to; i += W) {
                const int q = i + row;
                const F s = neighbours(l, near, q, i, [&](int w) { return load(l.x + w); });
                store(left_ + (i - from), only(load(l.di + q) > none(), (load(l.r + q) - diagonalRow(l, q) * load(l.x + q)) + s));
            }
            for (int c = 0; c < n; c++) {
                const float *v = left_ + at[c];
                const int ni = at[c + 1] - at[c];
                sx[b][c] = ni == 3 ? (v[0] + v[2]) + v[1] : ni == 2 ? v[0] + v[1] : v[0] + 0.f;
            }
        }
        join(sy[c], sx, nj, n);
    }
    join(out, sy, nk, n);
}

// The coarse cell of each fine one from i0 - 1 to i1, at place 0.
struct Parents {
    int at[BX + 2];
    __forceinline Parents(const Level &l, int i0, int i1) {
        for (int i = i0 - 1; i <= i1; i++) at[i - i0 + 1] = i >= 0 && i < l.n[0] ? parent(l, 0, i) : 0;
    }
};
// At most BX cells of a row of l, with the correction of the coarser m.
FROM void upRow(const Level &l, const Level &m, const Parents &p, int j, int k, int i0, int i1) {
    const Beside b(l, j, k);
    const int n = i1 - i0 + 2;
    float e[5][BX + 2 + W];
    auto spread = [&](float *to, int J, int K) {
        const float *__restrict from = m.x + m.s[1] * J + m.s[2] * K;
        for (int i = 0; i < n; i++) to[i] = from[p.at[i]];
    };
    const int J = parent(l, 1, j), K = parent(l, 2, k);
    spread(e[0], J, K);
    if (b.jl) spread(e[1], parent(l, 1, j - 1), K);
    if (b.jh) spread(e[2], parent(l, 1, j + 1), K);
    if (b.kl) spread(e[3], J, parent(l, 2, k - 1));
    if (b.kh) spread(e[4], J, parent(l, 2, k + 1));
    const int y = l.s[1], z = l.s[2];
    const float *x = l.x;
    const F om2 = all(OM2);
    for (int i = i0; i < i1; i += W) {
        const int c = i + y * j + z * k, w = i - i0;
        const F x3 = load(x + c) + load(e[0] + w + 1);
        F s = only(~atPlace(i, 0), load(l.b[0] + c) * (load(x + c - 1) + load(e[0] + w))) + only(below(i, l.n[0] - 1), load(l.b[0] + c + 1) * (load(x + c + 1) + load(e[0] + w + 2)));
        s = s + ((b.jl ? load(l.b[1] + c) * (load(x + c - y) + load(e[1] + w + 1)) : none()) + (b.jh ? load(l.b[1] + c + y) * (load(x + c + y) + load(e[2] + w + 1)) : none()));
        if (l.n[2] > 1)
            s = s + ((b.kl ? load(l.b[2] + c) * (load(x + c - z) + load(e[3] + w + 1)) : none()) + (b.kh ? load(l.b[2] + c + z) * (load(x + c + z) + load(e[4] + w + 1)) : none()));
        store(l.t + c, below(i, i1), (x3 - om2 * x3) + om2 * (load(l.di + c) * (load(l.r + c) + s)));
    }
}

FROM int levelOf(void *const *p) { return *(const int *)p[0]; }
#define TWIN(name) static void name(void *const *p, const unsigned *grid, const unsigned *, unsigned first, unsigned last)

TWIN(downTwin) {
    const Level &l = G.L[levelOf(p)];
    eachBlock(p, grid, first, last, [&](const Place &w) { cellRows(l, w, [&](int, int j, int k, int i0, int i1) { downRow(l, j, k, i0, i1); }); });
}
TWIN(restrictionTwin) {
    const Level &l = G.L[levelOf(p) - 1], &m = G.L[levelOf(p)];
    eachBlock(p, grid, first, last, [&](const Place &w) { cellRows(m, w, [&](int, int j, int k, int i0, int i1) { restrictRow(l, m, j, k, i0, i1); }); });
}
TWIN(upTwin) {
    const Level &l = G.L[levelOf(p)], &m = G.L[levelOf(p) + 1];
    eachBlock(p, grid, first, last, [&](const Place &w) {
        const Parents of(l, w.bx * BX, min(w.bx * BX + BX, l.n[0]));
        cellRows(l, w, [&](int, int j, int k, int i0, int i1) { upRow(l, m, of, j, k, i0, i1); });
    });
}
TWIN(upLastTwin) {
    const Level &l = G.L[levelOf(p)];
    eachBlock(p, grid, first, last, [&](const Place &w) { cellRows(l, w, [&](int, int j, int k, int i0, int i1) { upLastRow(l, j, k, i0, i1, nullptr); }); });
}
// A sum over a block's lanes, 0 where there is no cell, in the card's order.
template <class R> FROM void summed(const Level &l, void *const *p, const unsigned *grid, unsigned first, unsigned last, const R &row) {
    eachBlock(p, grid, first, last, [&](const Place &w) {
        double v[LANES + W] = {};
        cellRows(l, w, [&](int y, int j, int k, int i0, int i1) { row(v + BX * y, j, k, i0, i1); });
        G.part[w.block] = blockTree(v, LANES, Add());
    });
}
TWIN(upLastDotTwin) {
    const Level &l = G.L[0];
    summed(l, p, grid, first, last, [&](double *v, int j, int k, int i0, int i1) { upLastRow(l, j, k, i0, i1, v); });
}
TWIN(cgDirectionTwin) {
    const Level &l = G.L[0];
    const F beta = all(G.ctl->beta);
    summed(l, p, grid, first, last, [&](double *v, int j, int k, int i0, int i1) {
        const Beside b(l, j, k);
        for (int i = i0; i < i1; i += W) {
            const int c = i + l.s[1] * j + l.s[2] * k;
            auto val = [&](int m) { return load(l.x + m) + beta * load(G.pd + m); };
            const F t = val(c), A = outflow(l, b, c, i, t, val);
            const M in = below(i, i1);
            store(l.t + c, in, t);
            store(G.Ap + c, in, A);
            storeProduct(v + (i - i0), in, t, A);
        }
    });
}
TWIN(cgUpdateTwin) {
    const Level &l = G.L[0];
    const F al = all(G.ctl->alpha);
    summed(l, p, grid, first, last, [&](double *v, int j, int k, int i0, int i1) {
        for (int i = i0; i < i1; i += W) {
            const int c = i + l.s[1] * j + l.s[2] * k;
            const M in = below(i, i1);
            const F t = load(l.t + c), r = load(l.r + c) - al * load(G.Ap + c);
            store(G.p + c, in, load(G.p + c) + al * t);
            store(l.r + c, in, r);
            store(G.pd + c, in, t);
            storeProduct(v + (i - i0), in, r, r);
        }
    });
}

// f(j, k, i0, i1) over a small level, BX cells at a time.
template <class R> FROM void wholeLevel(const Level &l, const R &f) {
    for (int k = 0; k < l.n[2]; k++) for (int j = 0; j < l.n[1]; j++) for (int i = 0; i < l.n[0]; i += BX) f(j, k, i, min(i + BX, l.n[0]));
}
TWIN(tailTwin) {
    const int last_ = G.nlev - 1;
    for (int v = G.tail; v < last_; v++) {
        const Level &l = G.L[v], &m = G.L[v + 1];
        wholeLevel(l, [&](int j, int k, int i0, int i1) { downRow(l, j, k, i0, i1); });
        wholeLevel(m, [&](int j, int k, int i0, int i1) { restrictRow(l, m, j, k, i0, i1); });
    }
    const Level &z = G.L[last_];
    wholeLevel(z, [&](int j, int k, int i0, int i1) { for (int i = i0; i < i1; i++) z.x[i + z.s[1] * j + z.s[2] * k] = 0.f; });
    for (int s = 0; s < 8; s++)
        for (int k = 0; k < z.n[2]; k++) for (int j = 0; j < z.n[1]; j++) coarsestRow(z, j, k, s & 1 ? z.t : z.x, s & 1 ? z.x : z.t);
    for (int v = last_ - 1; v >= G.tail; v--) {
        const Level &l = G.L[v], &m = G.L[v + 1];
        for (int i = 0; i < l.n[0]; i += BX) {
            const Parents of(l, i, min(i + BX, l.n[0]));
            for (int k = 0; k < l.n[2]; k++) for (int j = 0; j < l.n[1]; j++) upRow(l, m, of, j, k, i, min(i + BX, l.n[0]));
        }
        wholeLevel(l, [&](int j, int k, int i0, int i1) { upLastRow(l, j, k, i0, i1, nullptr); });
    }
    if (!G.sealed) return;
    const Level &l = G.L[G.tail];
    LaneSums x = {}, y = {}; // the block has MOST_LANES lanes, a cell each in turn
    int q = 0;
    wholeLevel(l, [&](int j, int k, int i0, int i1) {
        for (int i = i0; i < i1; i += W) {
            const int c = i + l.s[1] * j + l.s[2] * k, n = min(W, i1 - i);
            double a[W], b[W];
            const F D = diagonalRow(l, c);
            storeProduct(a, below(i, i1), D, load(l.x + c));
            storeProduct(b, below(i, i1), D, all(1.f));
            for (int w = 0; w < n; w++, q++) { x.v[q % MOST_LANES] += a[w]; y.v[q % MOST_LANES] += b[w]; }
        }
    });
    const float m = (float)(blockTree(x.v, MOST_LANES, Add()) / blockTree(y.v, MOST_LANES, Add()));
    wholeLevel(l, [&](int j, int k, int i0, int i1) { for (int i = i0; i < i1; i++) l.x[i + l.s[1] * j + l.s[2] * k] -= m; });
}
