// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The plane that stands for the interface in one cell, and the volume it cuts.
// Everything is in units of the cell: a cell is the unit cube, n is a normal
// in those units with |n1| + |n2| + |n3| = 1 pointing out of the liquid.
//
// Written from:
//   R. Scardovelli, S. Zaleski, J. Comput. Phys. 164 (2000) 228 - the problem;
//     the inverse in the cancellation-free form of rust/SPEC-LIT.md (20.15d),
//     the forward volume in the form derived in THEORY.md 3.2
//   E. Aulisa et al., J. Comput. Phys. 225 (2007) 2301 - the choice between
//     centred columns and Youngs' differences for the normal
// No GPL-licensed source was consulted.
#pragma once
#include "common.h"

#define MIXED_EPS 1e-6f

// Volume of { x in cube : m.x < t } for m1 <= m2 <= m3, sum 1.
FN float cutVolumeSorted(float m1, float m2, float m3, float t) {
    if (t <= 0.f) return 0.f;
    if (t >= 1.f) return 1.f;
    const bool up = t > 0.5f;
    if (up) t = 1.f - t;
    const float m12 = m1 + m2;
    float v;
    // P(a) = (a^3 - (a - m1)_+^3) / m1
    auto P = [m1](float a) { return a <= 0.f ? 0.f : a < m1 ? a * a * (a / m1) : 3.f * a * (a - m1) + m1 * m1; };
    if (t < m12) {
        v = (P(t) - P(t - m2) - P(t - m3)) / (6.f * m2 * m3);
    } else if (t <= m3) {
        v = (t - 0.5f * m12) / m3;
    } else {
        v = (P(t) - P(t - m2) - P(t - m3)) / (6.f * m2 * m3);
    }
    return up ? 1.f - v : v;
}

FN void sort3(float &a, float &b, float &c) {
    float t;
    if (a > b) { t = a; a = b; b = t; }
    if (b > c) { t = b; b = c; c = t; }
    if (a > b) { t = a; a = b; b = t; }
}

FN float cutVolume(float m1, float m2, float m3, float t) {
    const float s = add3(m1, m2, m3);
    if (s <= 0.f) return t > 0.f ? 1.f : 0.f;
    sort3(m1, m2, m3);
    return cutVolumeSorted(m1 / s, m2 / s, m3 / s, t / s);
}

// The t of the plane that leaves the fraction `al` behind it (m sums to 1).
FN float cutPlane(float m1, float m2, float m3, float al) {
    sort3(m1, m2, m3);
    if (m1 < 1e-6f) m1 = 0.f;
    const bool up = al > 0.5f;
    const float a = up ? 1.f - al : al;
    const float m12 = m1 + m2, v = 6.f * m2 * m3 * a;
    float t;
    if (a <= 0.f) t = 0.f;
    else if (v < m1 * m1) t = cbrtf(v * m1);
    else if (v < 3.f * m2 * (m2 - m1) + m1 * m1) t = 0.5f * m1 + sqrtf(fmaxf(v / 3.f - m1 * m1 / 12.f, 0.f));
    else if (m12 <= m3 && 2.f * m3 * a >= m12) t = m3 * a + 0.5f * m12;
    else {
        const float V3 = m3 < m12 ? 3.f * m3 * (m3 - m1) + m1 * m1 - (m3 - m2) * ((m3 - m2) * ((m3 - m2) / m1)) : 1e30f;
        if (v >= V3) {
            const float p = m1 * m2 - 0.25f * sq(m12 - m3);
            const float q = 1.5f * m3 * (0.5f - a) * (m1 * m2 / p) / sqrtf(p);
            t = 0.5f - 2.f * sqrtf(p) * sinf(asinf(fminf(fmaxf(q, -1.f), 1.f)) / 3.f);
        } else {
            const float p = 2.f * m1 * m2;
            const float q = 1.5f * (0.5f * m12 - m3 * a) / sqrtf(p);
            t = m12 - 2.f * sqrtf(p) * sinf(asinf(fminf(fmaxf(q, -1.f), 1.f)) / 3.f);
        }
    }
    return up ? 1.f - t : t;
}

// Liquid in the slab of width `w` next to the high (hi) or low face along d,
// of a cell of fraction `al` with normal n. Held inside what the cell has:
// not more than al or w, not less than what does not fit in the rest.
FN float slabVolume(const float n[3], float al, int d, bool hi, float w) {
    if (al <= MIXED_EPS) return 0.f;
    if (al >= 1.f - MIXED_EPS) return w;
    float m[3] = {fabsf(n[0]), fabsf(n[1]), fabsf(n[2])};
    float t = cutPlane(m[0], m[1], m[2], al);
    // distances grow from the liquid's corner: the slab is at the far end
    // when the normal points to its face
    if ((n[d] > 0.f) == hi) t -= m[d] * (1.f - w);
    m[d] *= w;
    const float v = w * cutVolume(m[0], m[1], m[2], t);
    return fmaxf(fminf(v, fminf(al, w)), fmaxf(0.f, al - (1.f - w)));
}

// Fraction of a cell beyond the box: the nearest cell's, so the surface meets
// a wall at a right angle.
struct Frac {
    const float *a;
    int n[3], s[3];
#ifdef OFGPU_CPU
    FN float operator[](int c) const { return a[c]; }
#endif
    FN float at(int i, int j, int k) const {
        i = min(max(i, 0), n[0] - 1);
        j = min(max(j, 0), n[1] - 1);
        k = min(max(k, 0), n[2] - 1);
        return a[i + s[1] * j + s[2] * k];
    }
};
FN Frac frac(const float *a) {
    const Level &l = G.L[0];
    return {a, {l.n[0], l.n[1], l.n[2]}, {1, l.s[1], l.s[2]}};
}

// Cells beyond a side that is a wall or beyond a plate go on as those before it
// do: a level surface that meets it at a slant then has its true normal.
FN void goOn(float A[3][3][3], int i, int j, int k) {
    const Level &l = G.L[0];
    const int slot = G.slot[i + l.s[1] * j + l.s[2] * k], shut = slot >= 0 ? G.wall[slot].shut : 0;
    const int c[3] = {i, j, k};
    for (int d = 0; d < 3; d++) {
        const bool lo = (c[d] == 0 && G.side[2 * d] == WALL) || (shut >> (2 * d) & 1);
        const bool hi = (c[d] == l.n[d] - 1 && G.side[2 * d + 1] == WALL) || (shut >> (2 * d + 1) & 1);
        if (!lo && !hi) continue;
        float *q = &A[0][0][0];
        const int s = d == 0 ? 1 : d == 1 ? 3 : 9, p = d == 0 ? 3 : 1, o = d == 2 ? 3 : 9;
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                float *x = q + a * p + b * o;
                if (lo && hi) x[0] = x[2 * s] = x[s];
                else if (lo) x[0] = 2.f * x[s] - x[2 * s];
                else x[2 * s] = 2.f * x[s] - x[0];
            }
    }
}

// Normal from the 27 cells around (i, j, k): the best of the three centred
// column estimates, or Youngs' weighted differences where these are flatter.
template <class F> FN void planeNormal(const F &f, int i, int j, int k, float n[3]) {
    float A[3][3][3];
#ifdef OFGPU_CPU // no neighbour to hold inside the mesh
    if (i > 0 && j > 0 && k > 0 && i < f.n[0] - 1 && j < f.n[1] - 1 && k < f.n[2] - 1) {
        const int id = i + f.s[1] * j + f.s[2] * k;
        for (int c = 0; c < 3; c++)
            for (int b = 0; b < 3; b++)
                for (int a = 0; a < 3; a++) A[c][b][a] = f[id + (a - 1) + f.s[1] * (b - 1) + f.s[2] * (c - 1)];
    } else
#endif
    for (int c = 0; c < 3; c++)
        for (int b = 0; b < 3; b++)
            for (int a = 0; a < 3; a++) A[c][b][a] = f.at(i + a - 1, j + b - 1, k + c - 1);
    if constexpr (SHAPED) goOn(A, i, j, k);
    // sums of three along each axis through the lines next to the centre
    auto along = [&A](int d, int a, int b) {
        if (d == 0) return add3(A[b][a][0], A[b][a][1], A[b][a][2]); // (y, z)
        if (d == 1) return add3(A[b][0][a], A[b][1][a], A[b][2][a]); // (x, z)
        return add3(A[0][b][a], A[1][b][a], A[2][b][a]);             // (x, y)
    };
    // Youngs: differences of the 1 2 1 weighted planes
    auto w3 = [](float a, float b, float c) { return (a + c) + 2.f * b; };
    float y[3];
    {
        auto px = [&](int a) {
            return w3(w3(A[0][0][a], A[0][1][a], A[0][2][a]), w3(A[1][0][a], A[1][1][a], A[1][2][a]),
                      w3(A[2][0][a], A[2][1][a], A[2][2][a]));
        };
        auto py = [&](int b) {
            return w3(w3(A[0][b][0], A[0][b][1], A[0][b][2]), w3(A[1][b][0], A[1][b][1], A[1][b][2]),
                      w3(A[2][b][0], A[2][b][1], A[2][b][2]));
        };
        auto pz = [&](int c) {
            return w3(w3(A[c][0][0], A[c][0][1], A[c][0][2]), w3(A[c][1][0], A[c][1][1], A[c][1][2]),
                      w3(A[c][2][0], A[c][2][1], A[c][2][2]));
        };
        y[0] = px(0) - px(2);
        y[1] = py(0) - py(2);
        y[2] = pz(0) - pz(2);
    }
    float best = -1.f;
    for (int d = 0; d < 3; d++) {
        const int p = d == 0 ? 1 : 0, q = d == 2 ? 1 : 2; // the two other axes
        float m[3];
        m[p] = 0.5f * (along(d, 0, 1) - along(d, 2, 1));
        m[q] = 0.5f * (along(d, 1, 0) - along(d, 1, 2));
        m[d] = y[d] > 0.f ? 1.f : y[d] < 0.f ? -1.f : 0.f;
        const float s = add3(fabsf(m[0]), fabsf(m[1]), fabsf(m[2]));
        if (m[d] != 0.f && 1.f / s > best) {
            best = 1.f / s;
            for (int e = 0; e < 3; e++) n[e] = m[e] / s;
        }
    }
    const float s = add3(fabsf(y[0]), fabsf(y[1]), fabsf(y[2]));
    if (s <= 0.f) {
        n[0] = 0.f; n[1] = 1.f; n[2] = 0.f; // a cell its neighbours tell nothing about
        return;
    }
    const float ym = fmaxf(fabsf(y[0]), fmaxf(fabsf(y[1]), fabsf(y[2]))) / s;
    if (ym < best) for (int e = 0; e < 3; e++) n[e] = y[e] / s;
}
