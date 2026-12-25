// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// Boiling at a wall (THEORY.md 17): the curve from src/boiling.rs's tables, the
// wall's temperature through a step on it, and the way a bubble rises.
#pragma once
#include "wall.h"

constexpr int BOIL_P = 65, BOIL_V = 5, BOIL_X = 64;
constexpr float LEAST_G = 0.01f; // of the source's gravity: below, the curve stays that of this one

// The curve at one pressure and gravity. Superheats in K, fluxes in W/m2.
struct Curve {
    float sat;            // T_sat less that of the start
    float a, peak, least; // q = a x^2.5; the critical flux; the least of film boiling
    float x_peak, x_least, film, slope; // where they are; the film's factor; of the straight line between, in logarithms
};

FN float filmAt(float lx) { // ln of the flux
    const float *f = G.boil + BOIL_P * BOIL_V, y = (lx - G.boil_x0) / G.boil_dx;
    const int i = min(max((int)floorf(y), 0), BOIL_X - 2);
    return f[i] + (y - i) * (f[i + 1] - f[i]);
}
FN void fiveAt(float p, float v[BOIL_V], int n) { // cubics through the four nodes round ln p, as atPressure
    const float x = (logf(p) - G.boil_p0) / G.boil_dp;
    const int i = min(max((int)floorf(x), 1), BOIL_P - 3);
    const float b = x - i, a = b + 1.f, c = b - 1.f, d = b - 2.f;
    const float w[4] = {-b * c * d / 6.f, 0.5f * a * c * d, -0.5f * a * b * d, a * b * c / 6.f};
    for (int m = 0; m < n; m++) {
        v[m] = 0.f;
        for (int k = 0; k < 4; k++) v[m] += w[k] * G.boil[(i - 1 + k) * BOIL_V + m];
    }
}
FN float satAt(float p) { float v[1]; fiveAt(p, v, 1); return v[0]; }

FN Curve curveAt(float p, float g) {
    float v[BOIL_V];
    fiveAt(p, v, BOIL_V);
    const float lg = logf(fmaxf(g / 9.8f, LEAST_G));
    Curve c;
    c.sat = v[0];
    c.a = expf(v[1]);
    c.peak = expf(v[2] + 0.25f * lg);
    c.x_peak = powf(c.peak / c.a, 0.4f);
    c.film = v[4] + 0.375f * lg;
    // where the film's curve passes the least flux: it rises throughout
    const float want = v[3] + 0.25f * lg - c.film;
    float lo = G.boil_x0, hi = G.boil_x0 + G.boil_dx * (BOIL_X - 1);
    for (int n = 0; n < 24; n++) {
        const float mid = 0.5f * (lo + hi);
        if (filmAt(mid) < want) lo = mid; else hi = mid;
    }
    const float lx = fmaxf(lo, logf(1.01f * c.x_peak));
    c.x_least = expf(lx);
    c.least = expf(filmAt(lx) + c.film);
    c.slope = logf(c.least / c.peak) / (lx - logf(c.x_peak));
    return c;
}
FN float boils(const Curve &c, float x) {
    if (!(x > 0.f)) return 0.f;
    if (x <= c.x_peak) return fminf(c.a * x * x * sqrtf(x), c.peak);
    if (x >= c.x_least) return expf(filmAt(logf(x)) + c.film);
    return c.peak * powf(x / c.x_peak, c.slope);
}

// What a wall with liquid on the share `wet` of it gives and gets, W/m2 of the
// wall: `liquid` + `more` (T - T0) is what the liquid's layer conducts in the
// mean of the step, `gas` the same.
struct Trade { float liquid, liquid_more, gas, gas_more, wet; };

// Over the step on the curve. The wall's T moves by `dw`; `E` is what the liquid
// side took, J/m2. False if boiling was at no time more than conduction. At
// the end `film`: no liquid touches the wall.
FN bool boilStep(const Curve &c, const Trade &q, const Outside &o, float T0, float dt, float &dw, float &E, bool &film) {
    bool more = false;
    const float x0 = T0 - c.sat;
    auto liquid = [&](float x) {
        const float k = q.liquid + q.liquid_more * (x - x0);
        if (!(x > 0.f)) return k;
        const float b = q.wet * boils(c, x);
        if (x > c.x_peak) { more = true; return b; }
        if (b > k) { more = true; return b; }
        return fminf(k, q.wet * c.peak);
    };
    if (o.kind == 0) {
        const float f = liquid(x0);
        film = x0 > c.x_peak;
        E = f * dt;
        return more;
    }
    const float beyond = o.t - c.sat;
    auto outside = [&](float x) { return o.kind == 1 ? o.q : o.h * (beyond - x); };
    auto net = [&](float x) { return outside(x) - (q.gas + q.gas_more * (x - x0)) - liquid(x); };
    // Exponential steps, exact for a straight line, as long as the superheat
    // moves by 3 %. Without heat of its own the wall goes to its balance in the
    // same way, over a time without end.
    const bool still = o.cap > 0.f;
    const float C = still ? o.cap : 1.f;
    float x = x0, left = still ? dt : 1e30f, in = 0.f;
    for (int n = 0; n < 500 && left > 0.f; n++) {
        const float d = 0.01f * fmaxf(fabsf(x), 0.1f), most = 3.f * d, f = net(x);
        const float J = (net(x + d) - f) / (d * C), v = f / C;
        auto moved = [&](float s) { const float z = J * s; return fabsf(z) < 1e-3f ? v * s * (1.f + 0.5f * z) : z > 60.f ? copysignf(1e30f, v) : v * expm1f(z) / J; };
        float s = left, by = moved(s);
        if (fabsf(by) > most && n < 499) {
            by = copysignf(most, v);
            const float z = by * J / v; // expm1(J s)
            s = fminf(fabsf(z) < 1e-3f ? by / v * (1.f - 0.5f * z) : log1pf(z) / J, left);
        } else if (fabsf(by) > most) by = copysignf(most, v);
        in += outside(x + 0.5f * by) * s;
        x += by;
        left -= s;
        if (!still && fabsf(by) < 1e-5f * fmaxf(fabsf(x), 0.1f)) break;
    }
    film = x > c.x_peak;
    dw = x - x0;
    const float gas = q.gas + 0.5f * q.gas_more * dw;
    E = still ? in - C * dw - gas * dt : (outside(x) - gas) * dt;
    return more;
}

// Up from a cell against gravity, sliding along what is in the way, to the
// cell with the surface or, under a roof, to the highest there is: `to`; `out`
// is the cell whose gas the vapour joins. Returns the depth, m: from the wall, on
// the side `dir` of the cell, to the surface within the last one.
FN float wayUp(int id, int dir, int &to, int &out) {
    const Level &l = G.L[0];
    const float *__restrict__ a = liquid(0), *f = G.ctl->fg;
    const float g = sqrtf(add3(f[0] * f[0], f[1] * f[1], f[2] * f[2]));
    int at[3] = {id % l.s[1], id % l.s[2] / l.s[1], id / l.s[2]};
    float e[3], room[3], high = 0.f, across = 1e30f; // m to the face ahead; through a cell
    for (int d = 0; d < 3; d++) {
        e[d] = g > 0.f ? -f[d] / g : 0.f;
        if (fabsf(e[d]) < 0.02f || l.n[d] < 2) e[d] = 0.f;
        room[d] = 0.5f * G.h[d];
        if (e[d] != 0.f) across = fminf(across, G.h[d] / fabsf(e[d]));
    }
    high = 0.5f * G.h[dir >> 1] * (dir & 1 ? -e[dir >> 1] : e[dir >> 1]);
    out = -1;
    for (int n = 0; n < l.n[0] + l.n[1] + l.n[2]; n++) {
        if (a[id] < 1.f - MIXED_EPS) {
            float ahead = across;
            for (int d = 0; d < 3; d++) if (e[d] != 0.f) ahead = fminf(ahead, room[d] / fabsf(e[d]));
            if (across < 1e29f) high += ahead - (1.f - a[id]) * across;
            break;
        }
        int go = -1, next = -1;
        float t = 1e30f;
        for (int d = 0; d < 3; d++) {
            if (e[d] == 0.f) continue;
            const bool hi = e[d] > 0.f;
            const int q = hi ? id + l.s[d] : id - l.s[d];
            if (hi ? at[d] + 1 >= l.n[d] : at[d] == 0) continue;
            if (openAt(d, hi ? q : id) == 0.f || capAt(q) == 0.f) continue;
            const float s = room[d] / fabsf(e[d]);
            if (s < t) { t = s; go = d; next = q; }
        }
        if (go < 0) break;
        for (int d = 0; d < 3; d++) {
            const float s = fminf(room[d], t * fabsf(e[d])); // no further than the wall
            room[d] -= s;
            high += s * fabsf(e[d]);
        }
        if (a[next] < 0.01f) { out = next; break; }
        at[go] += e[go] > 0.f ? 1 : -1;
        room[go] = G.h[go];
        id = next;
    }
    to = id;
    if (out < 0) out = id;
    return fmaxf(high, 0.f);
}
