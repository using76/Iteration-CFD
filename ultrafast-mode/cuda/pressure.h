// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// div(1/rho grad p) by conjugate gradients with one multigrid V-cycle as the
// preconditioner (THEORY.md 5).
//
// Written from:
//   A. McAdams, E. Sifakis, J. Teran, SCA 2010 - the V-cycle inside CG
//   the aggregation Galerkin product of any algebraic multigrid text, its
//     coarse faces divided by the distance between the coarse centres
// No GPL-licensed source was consulted.
#pragma once
#include "common.h"

// Two damped Jacobi sweeps whose product is small over (0.35, 2), the upper
// part of the spectrum of D^-1 A; the second pair runs in the other order, so
// that the cycle is symmetric. Found by a scan over both: THEORY.md 5.3.
#define OM1 1.7f
#define OM2 0.56f

// Product of neighbours and coefficients at cell c, val(index) being the
// vector. A boundary face couples to nothing: its value outside is 0.
template <class V> FN float neighbours(const Level &l, int c, int i, int j, int k, V val) {
    float s = (i > 0 ? l.b[0][c] * val(c - 1) : 0.f) + (i < l.n[0] - 1 ? l.b[0][c + 1] * val(c + 1) : 0.f);
    s += (j > 0 ? l.b[1][c] * val(c - l.s[1]) : 0.f) + (j < l.n[1] - 1 ? l.b[1][c + l.s[1]] * val(c + l.s[1]) : 0.f);
    if (l.n[2] > 1)
        s += (k > 0 ? l.b[2][c] * val(c - l.s[2]) : 0.f) + (k < l.n[2] - 1 ? l.b[2][c + l.s[2]] * val(c + l.s[2]) : 0.f);
    return s;
}
// A times the vector at c, whose value there is v, by the differences over the
// faces: a constant added to the vector then takes no digits from the answer.
template <class V> FN float outflow(const Level &l, int c, int i, int j, int k, float v, V val) {
    const int y = l.s[1], z = l.s[2];
    float s = l.b[0][c] * (v - (i > 0 ? val(c - 1) : 0.f)) + l.b[0][c + 1] * (v - (i < l.n[0] - 1 ? val(c + 1) : 0.f));
    s += l.b[1][c] * (v - (j > 0 ? val(c - y) : 0.f)) + l.b[1][c + y] * (v - (j < l.n[1] - 1 ? val(c + y) : 0.f));
    if (G.three) s += l.b[2][c] * (v - (k > 0 ? val(c - z) : 0.f)) + l.b[2][c + z] * (v - (k < l.n[2] - 1 ? val(c + z) : 0.f));
    return s;
}
FN float diagonal(const Level &l, int c) {
    float s = (l.b[0][c] + l.b[0][c + 1]) + (l.b[1][c] + l.b[1][c + l.s[1]]);
    if (G.three) s += l.b[2][c] + l.b[2][c + l.s[2]];
    return s;
}

// Both pre-smoothing sweeps from zero in one pass: the first is om1 r/D.
FN void downCell(const Level &l, int i, int j, int k) {
    const int c = i + l.s[1] * j + l.s[2] * k;
    const float *__restrict__ r = l.r, *__restrict__ di = l.di;
    const float x1 = OM1 * (r[c] * di[c]);
    // r - A x1 with D x1 = om1 r
    const float s = neighbours(l, c, i, j, k, [&](int m) { return OM1 * (r[m] * di[m]); });
    l.x[c] = x1 + OM2 * (di[c] * ((r[c] - OM1 * r[c]) + s));
}

// The residual summed over the fine cells of coarse cell (I, J, K).
FN void restrictCell(const Level &l, const Level &m, int I, int J, int K) {
    const int i0 = start(l, 0, I), j0 = start(l, 1, J), k0 = start(l, 2, K);
    const int ni = start(l, 0, I + 1) - i0, nj = start(l, 1, J + 1) - j0, nk = start(l, 2, K + 1) - k0;
    const float *__restrict__ x = l.x, *__restrict__ r = l.r, *__restrict__ di = l.di;
    float sz[3] = {0.f, 0.f, 0.f};
    for (int c = 0; c < nk; c++) {
        float sy[3] = {0.f, 0.f, 0.f};
        for (int b = 0; b < nj; b++) {
            float sx[3] = {0.f, 0.f, 0.f};
            for (int a = 0; a < ni; a++) {
                const int i = i0 + a, j = j0 + b, k = k0 + c, q = i + l.s[1] * j + l.s[2] * k;
                const float D = diagonal(l, q);
                sx[a] = di[q] > 0.f ? (r[q] - D * x[q]) + neighbours(l, q, i, j, k, [&](int w) { return x[w]; }) : 0.f;
            }
            sy[b] = ni == 3 ? add3(sx[0], sx[1], sx[2]) : sx[0] + sx[1];
        }
        sz[c] = nj == 3 ? add3(sy[0], sy[1], sy[2]) : sy[0] + sy[1];
    }
    m.r[I + m.s[1] * J + m.s[2] * K] = nk == 3 ? add3(sz[0], sz[1], sz[2]) : sz[0] + sz[1];
}

// The coarse correction and the first post-smoothing sweep in one pass.
FN void upCell(const Level &l, const Level &m, int i, int j, int k) {
    const int c = i + l.s[1] * j + l.s[2] * k;
    const float *__restrict__ x = l.x, *__restrict__ e = m.x;
    const int I = parent(l, 0, i), J = parent(l, 1, j), K = parent(l, 2, k);
    const int C = I + m.s[1] * J + m.s[2] * K;
    const float x3 = x[c] + e[C];
    float s = (i > 0 ? l.b[0][c] * (x[c - 1] + e[C - I + parent(l, 0, i - 1)]) : 0.f) +
              (i < l.n[0] - 1 ? l.b[0][c + 1] * (x[c + 1] + e[C - I + parent(l, 0, i + 1)]) : 0.f);
    const int y = l.s[1], z = l.s[2];
    s += (j > 0 ? l.b[1][c] * (x[c - y] + e[C + m.s[1] * (parent(l, 1, j - 1) - J)]) : 0.f) +
         (j < l.n[1] - 1 ? l.b[1][c + y] * (x[c + y] + e[C + m.s[1] * (parent(l, 1, j + 1) - J)]) : 0.f);
    if (l.n[2] > 1)
        s += (k > 0 ? l.b[2][c] * (x[c - z] + e[C + m.s[2] * (parent(l, 2, k - 1) - K)]) : 0.f) +
             (k < l.n[2] - 1 ? l.b[2][c + z] * (x[c + z] + e[C + m.s[2] * (parent(l, 2, k + 1) - K)]) : 0.f);
    // om (r - A x3)/D + x3 = (1 - om) x3 + om (r + s)/D
    l.t[c] = (x3 - OM2 * x3) + OM2 * (l.di[c] * (l.r[c] + s));
}

FN float upLastCell(const Level &l, int i, int j, int k) {
    const int c = i + l.s[1] * j + l.s[2] * k;
    const float *__restrict__ t = l.t;
    const float s = neighbours(l, c, i, j, k, [&](int m) { return t[m]; });
    return l.x[c] = (t[c] - OM1 * t[c]) + OM1 * (l.di[c] * (l.r[c] + s));
}

// One Jacobi sweep for the coarsest level.
FN void coarsestCell(const Level &l, int i, int j, int k, const float *from, float *to) {
    const int c = i + l.s[1] * j + l.s[2] * k;
    const float s = neighbours(l, c, i, j, k, [&](int m) { return from[m]; });
    to[c] = (from[c] - 0.8f * from[c]) + 0.8f * (l.di[c] * (l.r[c] + s));
}

// Coefficients of the level below: the fine faces that lie on the coarse one,
// added, times the ratio of the distances between the centres on either side.
FN float coarseFace(const Level &l, int d, int I, int J, int K) {
    const int N[3] = {I, J, K};
    int i0[3], cnt[3];
    for (int e = 0; e < 3; e++) {
        i0[e] = start(l, e, N[e]);
        cnt[e] = e == d ? 1 : start(l, e, N[e] + 1) - i0[e];
    }
    const float *b = l.b[d];
    float sz[3] = {0.f, 0.f, 0.f};
    for (int c = 0; c < cnt[2]; c++) {
        float sy[3] = {0.f, 0.f, 0.f};
        for (int q = 0; q < cnt[1]; q++) {
            float sx[3] = {0.f, 0.f, 0.f};
            for (int a = 0; a < cnt[0]; a++) sx[a] = b[i0[0] + a + l.s[1] * (i0[1] + q) + l.s[2] * (i0[2] + c)];
            sy[q] = cnt[0] == 3 ? add3(sx[0], sx[1], sx[2]) : sx[0] + sx[1];
        }
        sz[c] = cnt[1] == 3 ? add3(sy[0], sy[1], sy[2]) : sy[0] + sy[1];
    }
    const float sum = cnt[2] == 3 ? add3(sz[0], sz[1], sz[2]) : sz[0] + sz[1];
    // twice the distance between the centres, in fine spacings
    const int at = i0[d], n = l.n[d];
    const int wl = at > 0 ? at - start(l, d, N[d] - 1) : 0, wh = at < n ? start(l, d, N[d] + 1) - at : 0;
    const float fine = at > 0 && at < n ? 2.f : 1.f; // a boundary face sits half a spacing off
    return sum * (fine / (float)(wl + wh));
}
