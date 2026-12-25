// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The gas of a closed tank (THEORY.md 14): one density and one pressure, from
// its mass and its energy, once a step and in f64; and what of it the cells
// read. The tables are src/gas.rs's. Everything here is behind CLOSED: with
// open sides, or without vof.gasSpace, no kernel has any of it.
// No GPL-licensed source was consulted.
#pragma once
#include "common.h"

// ---- what the cells read --------------------------------------------------

// The temperatures of both phases are stored from the saturation the run
// starts at, and the gas's less an offset beside: compression warms all of the
// gas alike, and to add a millionth of a kelvin to every f32 in every step
// would lose it. So the surface's temperature is a number, one a phase.
FN float surfaceT(int ph) { if constexpr (CLOSED) return G.ctl->gas.surf[ph]; else return 0.f; }
FN float aboveSurface(int ph, float t) { if constexpr (CLOSED) return t - G.ctl->gas.surf[ph]; else return t; }
FN float kdOf(int ph) { if constexpr (CLOSED) return ph ? G.ctl->gas.kd : G.kd[0]; else return G.kd[ph]; }
FN float volOf(int ph) { if constexpr (CLOSED) return G.ctl->gas.vol[ph]; else return G.vol[ph]; }
// T of a wall, and a heat flux in K m/s, for a phase.
FN float wallT(int ph, float t) { if constexpr (CLOSED) return ph ? t - G.ctl->gas.off : t; else return t; }
FN float wallFlux(int ph, float q) { if constexpr (CLOSED) return ph ? q * G.ctl->gas.thin : q; else return q; }

// The velocity's divergence in a cell, 1/s of its volume: where liquid went
// into the gas the volume it makes there, and less of all the gas alike in the
// cells that hold more gas than liquid (THEORY.md 14.2).
FN float vapourMade(int id) { return G.src[id] * G.ctl->gas.flow; }
FN float gasRoom(float al, float cap) { return al < 0.5f && cap > 0.f ? (1.f - al) * cap : 0.f; }

// ---- the tables -----------------------------------------------------------

constexpr int LAW_P = 65, LAW_RHO = 257;
struct Three { double a, b, c; };
FN Three readLaw(const Three *v, int n, double x) { // cubics through the four nodes round x
    const int i = min(max((int)floor(x), 1), n - 3);
    const double b = x - i, a = b + 1.0, c = b - 1.0, d = b - 2.0;
    const double w[4] = {-b * c * d / 6.0, 0.5 * a * c * d, -0.5 * a * b * d, a * b * c / 6.0};
    Three s = {0.0, 0.0, 0.0};
    for (int m = 0; m < 4; m++) {
        const Three t = v[i - 1 + m];
        s.a += w[m] * t.a;
        s.b += w[m] * t.b;
        s.c += w[m] * t.c;
    }
    return s;
}
// T_sat, the latent heat and the saturated vapour's enthalpy.
FN Three atPressure(double p) { return readLaw((const Three *)G.law, LAW_P, (log(p) - G.law_p0) / G.law_dp); }
// A/rho^2, S/rho and E of p = A + S T and u = cv T + E.
FN Three atDensity(double rho) { return readLaw((const Three *)G.law + LAW_P, LAW_RHO, rho / G.law_drho); }

// ---- once a step ----------------------------------------------------------

// Gas leaves from the whole of the gas space alike until the pressure is the
// vent's (THEORY.md 14.6). It takes the enthalpy cv T + E + p/rho of the gas
// with it, the mean of before and after. The secant from the isentropic guess
// is at rounding after three or four rounds.
FN void ventGas(Gas &g, double room) {
    g.vent = 0.0;
    if (!(G.p_vent > 0.0) || !(g.p > G.p_vent)) return;
    const double m = g.mass, U = g.energy, h0 = (U + g.p * room) / m;
    double x0 = 0.0, f0 = g.p - G.p_vent, x = m * f0 * G.cv_g / (g.p * G.cp_g);
    for (int n = 0; n < 8; n++) {
        double h = h0, p = g.p;
        for (int o = 0; o < 3; o++) { // what is left has the enthalpy that the mean needs
            g.mass = m - x;
            g.energy = U - x * 0.5 * (h0 + h);
            g.rho = g.mass / room;
            const Three line = atDensity(g.rho);
            g.t = (g.energy / g.mass - line.c) / G.cv_g;
            p = g.rho * (g.rho * line.a + g.t * line.b);
            h = (g.energy + p * room) / g.mass;
        }
        g.p = p;
        const double f = p - G.p_vent;
        if (fabs(f) < 1e-12 * G.p_vent || f == f0) break;
        const double next = x - f * (x - x0) / (f - f0);
        x0 = x;
        f0 = f;
        x = next;
    }
    g.vent = m - g.mass;
    g.vented += g.vent;
}

// `y` is the liquid that went into the gas in the step, cells; the heat of the
// gas's cells is in c.heat[1] and c.side[1], K cells at the density they had.
FN void gasStep(Ctl &c, double y) {
    Gas &g = c.gas;
    const double room = G.space - (c.volume0 - c.out), side = (double)c.side[1] / 68719476736.0;
    const double heat = -(c.heat[1] + (side - g.side)), dm = G.rho_l * y;
    g.side = side;
    // What the cells should hold in the mean, by the same exchanges, against what
    // they do: the offset below makes up for it, and it is reported.
    const double mean = c.content[1] / room, due = (g.mass * g.mean + g.rho * heat + dm * g.surf[1]) / (g.mass + dm);
    c.mended_heat[1] += fabs(due - mean) * room * g.rho / G.rho_g;
    // The vapour comes with the enthalpy it has at saturation, and the liquid it
    // was leaves its room to the gas.
    g.energy += g.rho * G.cp_g * heat + dm * g.enthalpy - g.p * y;
    g.mass += dm;
    g.rho = g.mass / room;
    const Three line = atDensity(g.rho);
    g.t = (g.energy / g.mass - line.c) / G.cv_g;
    g.p = g.rho * (g.rho * line.a + g.t * line.b);
    if (!(g.p > 0.0)) { c.diverged = 1; return; }
    ventGas(g, room);
    if (g.p < G.p_low) c.diverged = 2;
    if (g.p > G.p_high) c.diverged = 3;
    const Three at = atPressure(g.p);
    const double latent = at.b, sat = at.a - G.t_start, off = g.t - G.t_start - mean;
    g.enthalpy = at.c;
    g.mean = mean;
    g.t_sat = sat;
    g.moved[0] = (float)(sat - g.exact[0]);
    g.moved[1] = (float)((sat - off) - g.exact[1]);
    g.exact[0] = sat;
    g.exact[1] = sat - off;
    g.surf[0] = (float)sat;
    g.surf[1] = (float)(sat - off);
    g.off = (float)off;
    g.thin = (float)(G.rho_g / g.rho);
    g.kd = (float)(G.kd[1] * (G.rho_g / g.rho));
    g.vol[0] = (float)(G.vol[0] * (G.latent / latent));
    g.vol[1] = (float)(G.vol[1] * (G.latent / latent) * (g.rho / G.rho_g));
}

// The next step's divergence: its sum over the tank is 0, for what the gas
// gives way by is worked out from what the surface makes.
FN void gasFlow(Ctl &c, long long made, long long room) {
    Gas &g = c.gas;
    const double m = (double)made / 1125899906842624.0, w = (double)room / 16777216.0;
    const double flow = c.dt > 0.0 && w > 0.0 ? (G.rho_l / g.rho - 1.0) / c.dt : 0.0;
    g.flow = (float)flow;
    g.sink = w > 0.0 ? (float)(m * flow / w) : 0.f;
    g.made = fabs(m * flow);
}
