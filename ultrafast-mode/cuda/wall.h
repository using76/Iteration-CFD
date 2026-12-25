// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// Heat through a wall that has a history (THEORY.md 16): what is outside, the
// wall's own heat capacity, and the thermal layer beside it, thinner than a
// cell. The fluid within a depth L of the wall is a slab whose far side is
// insulated; what the cells beyond conduct is known from the cells. Its
// response is a sum of decaying modes, the first exact, the rest in lumps
// (src/wall.rs). Everything here is derived in THEORY.md 16 from the heat
// equation; no source was consulted.
#pragma once
#include "heat.h"
#include "tank.h"

// The rise of a slab's mean, K, over a step in which the wall's temperature
// moves by dw: `by` + dw `per`.
struct Rise { float by, per; };

// `gap` is T_wall less the slab's mean; y becomes the modes after the step for
// dw = 0, and y + dw lift[] with it.
FN Rise slabRise(float y[MODES], float lift[MODES], float x) { // x: a dt/L^2
    Rise r = {0.f, G.modes_rest};
    for (int n = 0; n < MODES; n++) {
        const float z = G.mode_rate[n] * x, gone = -expm1f(-z);
        lift[n] = z < 1e-4f ? 1.f - 0.5f * z : gone / z;
        r.by += G.mode_share[n] * y[n] * gone;
        r.per += G.mode_share[n] * (z < 1e-4f ? 0.5f * z : 1.f - lift[n]);
        y[n] *= 1.f - gone;
    }
    return r;
}

// The liquid's share of the wall's face in the cell.
FN float wetShare(const Skin &s, float al) {
    if (!isMixed(al)) return al > 0.5f ? 1.f : 0.f;
    const int id = s.id, d = s.dir >> 1;
    const bool hi = s.dir & 1;
    float w;
    if constexpr (SHAPED) {
        const Plane p = planeAt(0, G.slot[id]);
        if (hasWall(G.wall[G.slot[id]]) || !isPlane(p)) return al;
        w = shareOfSlab(G.wall[G.slot[id]], p, d, hi, 1e-3f);
    } else {
        const Level &l = G.L[0];
        const int k = id / l.s[2], j = (id - k * l.s[2]) / l.s[1];
        float n[3];
        planeNormal(frac(G.a[0]), id - k * l.s[2] - j * l.s[1], j, k, n);
        w = slabVolume(n, al, d, hi, 1e-3f) * 1e3f;
    }
    return fminf(fmaxf(w, 0.f), 1.f);
}
