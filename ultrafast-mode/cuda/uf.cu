// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// Every kernel of the ultrafast solver, one translation unit. The order they
// run in is src/solver.rs's `step_program`; the formulas are THEORY.md's, by
// section. Provenance per part: pressure.h, plic.h, transport.h; the motion
// of the tank is rust/src/tank_motion.rs's (house code), moved to the device.
// No GPL-licensed source was consulted.
#include "common.h"
#include "plic.h"
#include "pressure.h"
#include "transport.h"

__constant__ Globals G;

#define CELL                                          \
    const int i = blockIdx.x * BX + threadIdx.x;      \
    const int j = blockIdx.y * BY + threadIdx.y;      \
    const int k = blockIdx.z;

extern "C" __global__ void abiSizes(int *out) {
    out[0] = sizeof(Level); out[1] = sizeof(Motion); out[2] = sizeof(Ctl); out[3] = sizeof(Row); out[4] = sizeof(Globals);
}

// ==========================================================================
//  The frame (rust/SPEC-LIT.md 20.14)
// ==========================================================================

FN void poseAt(const Motion &m, double t, double q[6], double dq[6], double ddq[6]) {
    for (int a = 0; a < 6; a++) q[a] = dq[a] = ddq[a] = 0.0;
    if (m.kind == 1) {
        double r = 1.0, dr = 0.0, ddr = 0.0;
        if (m.ramp > 0.0 && t < m.ramp) {
            const double s = t > 0.0 ? t / m.ramp : 0.0, w = s * (1.0 - s);
            r = s * s * s * (10.0 + s * (6.0 * s - 15.0));
            dr = 30.0 * w * w / m.ramp;
            ddr = 60.0 * w * (1.0 - 2.0 * s) / (m.ramp * m.ramp);
        }
        for (int a = 0; a < 6; a++) {
            double y = 0.0, dy = 0.0, ddy = 0.0;
            for (int h = 0; h < m.count[a]; h++) {
                const double w = 2.0 * 3.14159265358979323846 / m.period[a][h];
                double s, c;
                sincos(w * t + m.phase[a][h], &s, &c);
                y += m.amp[a][h] * s;
                dy += m.amp[a][h] * w * c;
                ddy -= m.amp[a][h] * w * w * s;
            }
            q[a] = r * y;
            dq[a] = dr * y + r * dy;
            ddq[a] = ddr * y + 2.0 * dr * dy + r * ddy;
        }
    } else if (m.kind == 2) {
        const int n = m.rows;
        const double *T = m.table;
        int lo = 0, hi = n - 1; // the interval that holds t
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (T[mid] <= t) lo = mid; else hi = mid;
        }
        const double h = T[lo + 1] - T[lo], A = (T[lo + 1] - t) / h, B = (t - T[lo]) / h;
        for (int a = 0; a < 6; a++) {
            const double *y = T + n * (1 + 2 * a), *s = y + n;
            q[a] = A * y[lo] + B * y[lo + 1] + ((A * A * A - A) * s[lo] + (B * B * B - B) * s[lo + 1]) * h * h / 6.0;
            dq[a] = (y[lo + 1] - y[lo]) / h + ((3.0 * B * B - 1.0) * s[lo + 1] - (3.0 * A * A - 1.0) * s[lo]) * h / 6.0;
            ddq[a] = A * s[lo] + B * s[lo + 1];
        }
    }
}

// g_eff, the angular velocity and its rate in tank axes at time t.
FN void frameAt(double t, Ctl &c) {
    double q[6], dq[6], ddq[6];
    poseAt(G.mot, t, q, dq, ddq);
    double sa, ca, sb, cb, sc, cc;
    sincos(q[3], &sa, &ca);
    sincos(q[4], &sb, &cb);
    sincos(q[5], &sc, &cc);
    const double v0 = G.grav[0] - ddq[0], v1 = G.grav[1] - ddq[1], v2 = G.grav[2] - ddq[2];
    const double a0 = cc * v0 + sc * v1, a1 = cc * v1 - sc * v0;
    const double b0 = cb * a0 - sb * v2, b2 = cb * v2 + sb * a0;
    c.geff[0] = b0;
    c.geff[1] = ca * a1 + sa * b2;
    c.geff[2] = ca * b2 - sa * a1;
    const double da = dq[3], db = dq[4], dc = dq[5];
    c.om[0] = -sb * dc + da;
    c.om[1] = sa * cb * dc + ca * db;
    c.om[2] = ca * cb * dc - sa * db;
    c.omd[0] = -sb * ddq[5] + ddq[3] - cb * db * dc;
    c.omd[1] = sa * cb * ddq[5] + ca * ddq[4] + (ca * cb * da - sa * sb * db) * dc - sa * da * db;
    c.omd[2] = ca * cb * ddq[5] - sa * ddq[4] + (-sa * cb * da - ca * sb * db) * dc - ca * da * db;
    for (int a = 0; a < 6; a++) c.pose[a] = q[a];
}

// The potential of g_eff and of the centrifugal force at a point from the
// box centre (THEORY.md 2.2).
FN float centrifugal(const Ctl &c, const float x[3]) {
    const float r0 = x[0] - G.rc[0], r1 = x[1] - G.rc[1], r2 = x[2] - G.rc[2];
    const float a = c.fw[1] * r2 - c.fw[2] * r1, b = c.fw[2] * r0 - c.fw[0] * r2, d = c.fw[0] * r1 - c.fw[1] * r0;
    return 0.5f * add3(a * a, b * b, d * d);
}
FN float potentialAt(const Ctl &c, const float x[3]) {
    return add3(c.fg[0] * x[0], c.fg[1] * x[1], c.fg[2] * x[2]) + centrifugal(c, x);
}
FN float centreOf(int d, int i) { return 0.5f * (float)(2 * i + 1 - G.L[0].n[d]) * G.h[d]; }

// ==========================================================================
//  Start of a batch and of a step: one thread each
// ==========================================================================

extern "C" __global__ void batchBegin() {
    Ctl &c = *G.ctl;
    c.n_batch = 0;
    setCond(C_STEP, !c.hold && !c.diverged && c.t < c.t_stop);
}

extern "C" __global__ void stepBegin() {
    Ctl &c = *G.ctl;
    frameAt(c.t, c);
    for (int d = 0; d < 3; d++) {
        c.fg[d] = (float)c.geff[d];
        c.fw[d] = (float)c.om[d];
        c.fwd[d] = (float)c.omd[d];
    }
    const double g = sqrt(c.geff[0] * c.geff[0] + c.geff[1] * c.geff[1] + c.geff[2] * c.geff[2]);
    // THEORY.md 6.2: the Courant number, the shortest surface wave, viscosity,
    // the motion; growth by at most 1.25 a step.
    double dt = fmin(G.dt_max, fmin(G.visc_dt, G.motion_dt));
    if (g > 0.0) dt = fmin(dt, G.wave_h / sqrt(g));
    if (c.u_sum > 0.0) dt = fmin(dt, G.max_co / c.u_sum);
    if (c.dt_free > 0.0) dt = fmin(dt, 1.25 * c.dt_free);
    c.dt_free = dt;
    const double left = c.t_stop - c.t; // the last two steps share what is left
    if (dt >= left) dt = left; else if (2.0 * dt > left) dt = 0.5 * left;
    c.dt = dt;
    c.kick = 0.5 * (c.dt_prev + dt);
    c.fkick = (float)c.kick;
    c.phi0 = potentialAt(c, G.xref);
}

// ==========================================================================
//  The potential of the interface in the cells it crosses (THEORY.md 4.1)
// ==========================================================================

// Height of the column through the cell along d, from the cell's centre and
// in cells: the liquid lies towards -sg. False without a clean top or bottom.
FN bool columnHeight(const Frac &f, const int c[3], int d, int sg, float &H) {
    const float a0 = f.at(c[0], c[1], c[2]);
    float up = 0.f, down = 0.f;
    bool ok = false;
    float prev = a0;
    int o[3] = {0, 0, 0};
    o[d] = sg;
    for (int m = 1; m <= 4; m++) { // away from the liquid
        const float b = f.at(c[0] + m * o[0], c[1] + m * o[1], c[2] + m * o[2]);
        if (b < MIXED_EPS) { ok = true; break; }
        if (b > prev + 1e-6f) return false;
        up += b;
        prev = b;
    }
    if (!ok) return false;
    prev = a0;
    for (int m = 1; m <= 4; m++) {
        const float b = f.at(c[0] - m * o[0], c[1] - m * o[1], c[2] - m * o[2]);
        if (b > 1.f - MIXED_EPS) { H = ((a0 - 0.5f) + up) - down; return true; }
        if (b < prev - 1e-6f) return false;
        down += 1.f - b;
        prev = b;
    }
    return false;
}

extern "C" __global__ void interfacePotential() {
    CELL
    const Level &l = G.L[0];
    if (i >= l.n[0] || j >= l.n[1] || k >= l.n[2]) return;
    const Frac f = frac(G.a[0]);
    const int id = i + l.s[1] * j + l.s[2] * k;
    const float al = f.a[id];
    if (al <= MIXED_EPS || al >= 1.f - MIXED_EPS) return; // no reader asks for it
    const Ctl &c = *G.ctl;
    float n[3];
    planeNormal(f, i, j, k, n);
    int d = 0;
    for (int e = 1; e < 3; e++) if (fabsf(n[e]) > fabsf(n[d])) d = e;
    const int cc[3] = {i, j, k};
    float x[3] = {centreOf(0, i), centreOf(1, j), centreOf(2, k)};
    const int sg = n[d] > 0.f ? 1 : -1;
    float H;
    if (columnHeight(f, cc, d, sg, H)) {
        x[d] += sg > 0 ? H * G.h[d] : -(H * G.h[d]);
    } else {
        // foot of the perpendicular from the centre on the cell's plane
        const float T = cutPlane(fabsf(n[0]), fabsf(n[1]), fabsf(n[2]), al) - 0.5f;
        float m[3];
        for (int e = 0; e < 3; e++) m[e] = n[e] * G.rh[e];
        const float s = T / add3(m[0] * m[0], m[1] * m[1], m[2] * m[2]);
        for (int e = 0; e < 3; e++) x[e] += s * m[e];
    }
    G.phi[id] = potentialAt(c, x) - c.phi0;
}

// ==========================================================================
//  Predictor: forces, viscosity and the face coefficients (THEORY.md 4)
// ==========================================================================

// Harmonic mean of the viscosity of the four cells round an edge.
FN float edgeMu(float a, float b, float c, float d) {
    auto inv = [](float al) { return 1.f / (G.mu2 + (G.mu1 - G.mu2) * fminf(fmaxf(al, 0.f), 1.f)); };
    return 4.f / ((inv(a) + inv(b)) + (inv(c) + inv(d)));
}
FN float cellMu(float al) { return G.mu2 + (G.mu1 - G.mu2) * al; }
FN float cellRho(float al) { return G.rho2 + (G.rho1 - G.rho2) * al; }
FN bool isMixed(float al) { return al > MIXED_EPS && al < 1.f - MIXED_EPS; }

extern "C" __global__ void predictor() {
    CELL
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, cc[3] = {i, j, k};
    if (i > l.n[0] || j > l.n[1] || k > (G.three ? l.n[2] : 0)) return;
    const int id = i + l.s[1] * j + l.s[2] * k;
    const float *__restrict__ a = G.a[0];
    const Ctl &c = *G.ctl;
    for (int e = 0; e < nd; e++) {
        bool in = true;
        for (int o = 0; o < 3; o++) if (o != e && cc[o] >= l.n[o]) in = false;
        if (!in) continue;
        const float *__restrict__ u = G.q[0][e];
        const int se = l.s[e], at = cc[e], ne = l.n[e];
        const int edge = at == 0 ? G.side[2 * e] : at == ne ? G.side[2 * e + 1] : -1;
        if (edge == WALL) {
            G.L[0].b[e][id] = 0.f;
            G.q[1][e][id] = 0.f;
            continue;
        }
        const int P = at > 0 ? id - se : id, N = at < ne ? id : id - se;
        const float aP = a[P], aN = a[N];
        const float beta = 1.f / cellRho(0.5f * (aP + aN));
        G.L[0].b[e][id] = G.w[e] * (edge == OPEN ? 2.f * beta : beta);
        float x[3];
        for (int o = 0; o < 3; o++) x[o] = centreOf(o, cc[o]);
        x[e] = (float)(at - 0.5f * ne) * G.h[e];
        float acc = 0.f;
        // the density's jump at the potential of the interface
        if (edge < 0 && aP != aN) {
            const float wP = isMixed(aP) ? aP * (1.f - aP) : 0.f, wN = isMixed(aN) ? aN * (1.f - aN) : 0.f;
            float phi;
            if (wP + wN > 0.f) phi = ((wP > 0.f ? wP * G.phi[P] : 0.f) + (wN > 0.f ? wN * G.phi[N] : 0.f)) / (wP + wN);
            else phi = potentialAt(c, x) - c.phi0;
            acc -= ((phi * (aN - aP)) * (G.rho1 - G.rho2)) * (beta * G.rh[e]);
        }
        // Euler and Coriolis; the centrifugal force is in the potential
        const int p = (e + 1) % 3, q = (e + 2) % 3;
        auto at4 = [&](int d) { // the d velocity at this face
            if (d == 2 && !G.three) return 0.f;
            const float *v = G.q[0][d];
            return 0.25f * ((v[P] + v[P + l.s[d]]) + (v[N] + v[N + l.s[d]]));
        };
        const bool turns = c.fw[0] != 0.f || c.fw[1] != 0.f || c.fw[2] != 0.f || c.fwd[0] != 0.f || c.fwd[1] != 0.f || c.fwd[2] != 0.f;
        if (turns) {
            acc -= c.fwd[p] * (x[q] - G.rc[q]) - c.fwd[q] * (x[p] - G.rc[p]);
            acc -= 2.f * (c.fw[p] * at4(q) - c.fw[q] * at4(p));
        }
        // div(mu (grad u + grad u^T))
        const float u0 = u[id];
        float visc = 0.f;
        if (edge < 0) {
            visc = (2.f * G.rh[e] * G.rh[e]) * (cellMu(aN) * (u[id + se] - u0) - cellMu(aP) * (u0 - u[id - se]));
            for (int d = 0; d < nd; d++) {
                if (d == e) continue;
                const int sd = l.s[d], ad = cc[d], n = l.n[d];
                const float *v = G.q[0][d];
                float lo = 0.f, hi = 0.f;
                if (ad > 0 || G.side[2 * d] == WALL) {
                    const int m = ad > 0 ? sd : 0;
                    const float um = ad > 0 ? u[id - sd] : -u0;
                    lo = edgeMu(aP, aN, a[P - m], a[N - m]) * ((u0 - um) * G.rh[d] + (v[N] - v[P]) * G.rh[e]);
                }
                if (ad < n - 1 || G.side[2 * d + 1] == WALL) {
                    const int m = ad < n - 1 ? sd : 0;
                    const float um = ad < n - 1 ? u[id + sd] : -u0;
                    hi = edgeMu(aP, aN, a[P + m], a[N + m]) * ((um - u0) * G.rh[d] + (v[N + sd] - v[P + sd]) * G.rh[e]);
                }
                visc += G.rh[d] * (hi - lo);
            }
        }
        G.q[1][e][id] = u0 + c.fkick * (acc + visc * beta);
    }
}

// Pressure less rho (potential - phi0) on an open side: the atmosphere there
// has the gas's hydrostatic pressure, whatever leaves (THEORY.md 4.4).
FN float openPressure(const Ctl &c, int d, bool high, int i, int j, int k, float al) {
    float x[3] = {centreOf(0, i), centreOf(1, j), centreOf(2, k)};
    x[d] = 0.5f * (float)(high ? G.L[0].n[d] : -G.L[0].n[d]) * G.h[d];
    const float rho = cellRho(al), g = add3(c.fg[0] * x[0], c.fg[1] * x[1], c.fg[2] * x[2]);
    return G.pfix[2 * d + high] + (G.rho2 - rho) * g - rho * (centrifugal(c, x) - c.phi0);
}

// Diagonal, right-hand side and first residual; b.b beside r.r.
extern "C" __global__ void pressureSetup() {
    CELL
    __shared__ double sm[BX * BY / 32];
    const Level &l = G.L[0];
    double rr = 0.0, bb = 0.0;
    if (i < l.n[0] && j < l.n[1] && k < l.n[2]) {
        const int id = i + l.s[1] * j + l.s[2] * k, cc[3] = {i, j, k};
        const Ctl &c = *G.ctl;
        const float D = diagonal(l, id);
        l.di[id] = D > 0.f ? 1.f / D : 0.f;
        float dv[3] = {0.f, 0.f, 0.f}, wall = 0.f;
        const int nd = G.three ? 3 : 2;
        for (int d = 0; d < nd; d++) {
            dv[d] = (G.q[1][d][id + l.s[d]] - G.q[1][d][id]) * G.rh[d];
            if (cc[d] == 0 && G.side[2 * d] == OPEN) wall += l.b[d][id] * openPressure(c, d, false, i, j, k, G.a[0][id]);
            if (cc[d] == l.n[d] - 1 && G.side[2 * d + 1] == OPEN)
                wall += l.b[d][id + l.s[d]] * openPressure(c, d, true, i, j, k, G.a[0][id]);
        }
        const float b = wall - (G.hmin * G.hmin / c.fkick) * add3(dv[0], dv[1], dv[2]);
        const float *__restrict__ p = G.p;
        const float r = (b - D * p[id]) + neighbours(l, id, i, j, k, [&](int m) { return p[m]; });
        l.r[id] = r;
        rr = (double)r * r;
        bb = (double)b * b;
    }
    const double s = blockReduce(rr, sm, Add());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId()] = s;
    __syncthreads();
    const double q = blockReduce(bb, sm, Add());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId() + gridDim.x * gridDim.y * gridDim.z] = q;
}

extern "C" __global__ void coarsen(int lev) { // coefficients of level lev from lev - 1
    CELL
    const Level &l = G.L[lev - 1], &m = G.L[lev];
    if (i > m.n[0] || j > m.n[1] || k > (G.three ? m.n[2] : 0)) return;
    const int id = i + m.s[1] * j + m.s[2] * k, cc[3] = {i, j, k};
    for (int d = 0; d < (G.three ? 3 : 2); d++) {
        bool in = true;
        for (int o = 0; o < 3; o++) if (o != d && cc[o] >= m.n[o]) in = false;
        if (in) m.b[d][id] = coarseFace(l, d, i, j, k);
    }
}
extern "C" __global__ void coarsenDiagonal(int lev) {
    CELL
    const Level &m = G.L[lev];
    if (i >= m.n[0] || j >= m.n[1] || k >= m.n[2]) return;
    const int id = i + m.s[1] * j + m.s[2] * k;
    const float D = diagonal(m, id);
    m.di[id] = D > 0.f ? 1.f / D : 0.f;
}

// ==========================================================================
//  The V-cycle
// ==========================================================================

#define INSIDE(l) (i < (l).n[0] && j < (l).n[1] && k < (l).n[2])

extern "C" __global__ void down(int lev) {
    CELL
    if (INSIDE(G.L[lev])) downCell(G.L[lev], i, j, k);
}
extern "C" __global__ void restriction(int lev) { // onto lev from lev - 1
    CELL
    if (INSIDE(G.L[lev])) restrictCell(G.L[lev - 1], G.L[lev], i, j, k);
}
extern "C" __global__ void up(int lev) {
    CELL
    if (INSIDE(G.L[lev])) upCell(G.L[lev], G.L[lev + 1], i, j, k);
}
extern "C" __global__ void upLast(int lev) {
    CELL
    if (INSIDE(G.L[lev])) upLastCell(G.L[lev], i, j, k);
}
extern "C" __global__ void upLastDot() { // the finest level, with r.z
    CELL
    __shared__ double sm[BX * BY / 32];
    double v = 0.0;
    if (INSIDE(G.L[0])) {
        const float z = upLastCell(G.L[0], i, j, k);
        v = (double)z * G.L[0].r[i + G.L[0].s[1] * j + G.L[0].s[2] * k];
    }
    v = blockReduce(v, sm, Add());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId()] = v;
}

// The rest of the cycle on the small levels, in one block: a launch costs more
// than the work there.
extern "C" __global__ void tail() {
    const int T = blockDim.x;
#define EACH(l, body)                                                        \
    for (int q = threadIdx.x; q < (l).cells; q += T) {                       \
        const int k = q / ((l).n[0] * (l).n[1]), w = q - k * (l).n[0] * (l).n[1]; \
        const int j = w / (l).n[0], i = w - j * (l).n[0];                    \
        body;                                                                \
    }                                                                        \
    __syncthreads();
    const int last = G.nlev - 1;
    for (int v = G.tail; v < last; v++) {
        const Level &l = G.L[v], &m = G.L[v + 1];
        EACH(l, downCell(l, i, j, k))
        EACH(m, restrictCell(l, m, i, j, k))
    }
    const Level &z = G.L[last];
    EACH(z, z.x[i + z.s[1] * j + z.s[2] * k] = 0.f)
    for (int s = 0; s < 4; s++) {
        EACH(z, coarsestCell(z, i, j, k, z.x, z.t))
        EACH(z, coarsestCell(z, i, j, k, z.t, z.x))
    }
    for (int v = last - 1; v >= G.tail; v--) {
        const Level &l = G.L[v], &m = G.L[v + 1];
        EACH(l, upCell(l, m, i, j, k))
        EACH(l, upLastCell(l, i, j, k))
    }
#undef EACH
}

// ==========================================================================
//  Conjugate gradients
// ==========================================================================

extern "C" __global__ void cgDirection() { // t = z + beta d, A t, t.A t
    CELL
    __shared__ double sm[BX * BY / 32];
    const Level &l = G.L[0];
    double v = 0.0;
    if (INSIDE(l)) {
        const int id = i + l.s[1] * j + l.s[2] * k;
        const float beta = G.ctl->beta;
        const float *__restrict__ z = l.x, *__restrict__ d = G.pd;
        const float t = z[id] + beta * d[id];
        const float A = diagonal(l, id) * t - neighbours(l, id, i, j, k, [&](int m) { return z[m] + beta * d[m]; });
        l.t[id] = t;
        G.Ap[id] = A;
        v = (double)t * A;
    }
    v = blockReduce(v, sm, Add());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId()] = v;
}
extern "C" __global__ void cgUpdate() {
    CELL
    __shared__ double sm[BX * BY / 32];
    const Level &l = G.L[0];
    double v = 0.0;
    if (INSIDE(l)) {
        const int id = i + l.s[1] * j + l.s[2] * k;
        const float al = G.ctl->alpha, t = l.t[id];
        G.p[id] += al * t;
        const float r = l.r[id] - al * G.Ap[id];
        l.r[id] = r;
        G.pd[id] = t;
        v = (double)r * r;
    }
    v = blockReduce(v, sm, Add());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId()] = v;
}

enum { R_SETUP, R_RZ, R_PAP, R_RR, R_COURANT };

// Adds (or takes the largest of) the blocks' values, then does the scalar
// work that waits for them: one launch instead of two.
extern "C" __global__ void reduceParts(int what, int n) {
    __shared__ double sm[8];
    const int id = threadIdx.x + BX * threadIdx.y;
    double v[2] = {0.0, 0.0};
    const int two = what == R_SETUP || what == R_COURANT;
    for (int w = 0; w <= two; w++) {
        for (int m = id; m < n; m += 256) v[w] = what == R_COURANT ? fmax(v[w], G.part[m + w * n]) : v[w] + G.part[m + w * n];
        v[w] = what == R_COURANT ? blockReduce(v[w], sm, Max()) : blockReduce(v[w], sm, Add());
        __syncthreads();
    }
    if (id) return;
    Ctl &c = *G.ctl;
    switch (what) {
    case R_SETUP: {
        // THEORY.md 5.4: r is h^2/kick times a divergence
        const double a = G.tol_abs * G.hmin * G.hmin / (c.kick * fmax(c.dt, 1e-30));
        c.tol2 = fmax(G.tol_rel * G.tol_rel * v[1], a * a * G.L[0].cells);
        c.rr = c.rr0 = v[0];
        c.it = 0;
        c.rz = 0.0;
        setCond(C_PCG, v[0] > c.tol2 && v[0] < 1e30);
        break;
    }
    case R_RZ:
        c.beta = c.it > 0 && c.rz != 0.0 ? (float)(v[0] / c.rz) : 0.f;
        c.rz = v[0];
        break;
    case R_PAP:
        c.alpha = v[0] > 0.0 ? (float)(c.rz / v[0]) : 0.f;
        break;
    case R_RR:
        c.rr = v[0];
        c.it++;
        setCond(C_PCG, v[0] > c.tol2 && c.it < G.it_max && c.alpha != 0.f && v[0] < 1e30);
        break;
    case R_COURANT:
        c.iters += c.it;
        c.it_peak = max(c.it_peak, c.it);
        c.unconverged += c.rr > c.tol2;
        c.u_sum = v[0];
        c.u_max = v[1];
        if (!(v[1] < G.u_bound)) c.diverged = 1; // THEORY.md 6.4
        c.npairs = c.diverged ? 1 : max(1, (int)ceil(c.dt * v[0] - 1e-6));
        c.pairs = c.npairs;
        c.pairs_peak = max(c.pairs_peak, c.npairs);
        c.lam = (float)(c.dt / (2 * c.npairs));
        setCond(C_PAIR, 1);
    }
}

// The projected velocity, which carries everything through the step, and the
// transported one, which starts from it.
extern "C" __global__ void project() {
    CELL
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, cc[3] = {i, j, k};
    if (i > l.n[0] || j > l.n[1] || k > (G.three ? l.n[2] : 0)) return;
    const int id = i + l.s[1] * j + l.s[2] * k;
    const Ctl &c = *G.ctl;
    const float *__restrict__ p = G.p;
    for (int e = 0; e < nd; e++) {
        bool in = true;
        for (int o = 0; o < 3; o++) if (o != e && cc[o] >= l.n[o]) in = false;
        if (!in) continue;
        const int se = l.s[e], ne = l.n[e];
        float lo, hi;
        if (cc[e] == 0) {
            if (G.side[2 * e] == WALL) { G.q[0][e][id] = G.U[e][id] = 0.f; continue; }
            hi = p[id];
            lo = openPressure(c, e, false, i, j, k, G.a[0][id]);
        } else if (cc[e] == ne) {
            if (G.side[2 * e + 1] == WALL) { G.q[0][e][id] = G.U[e][id] = 0.f; continue; }
            lo = p[id - se];
            const int m[3] = {i - (e == 0), j - (e == 1), k - (e == 2)};
            hi = openPressure(c, e, true, m[0], m[1], m[2], G.a[0][id - se]);
        } else {
            lo = p[id - se];
            hi = p[id];
        }
        const float u = G.q[1][e][id] - (c.fkick / (G.hmin * G.hmin)) * G.h[e] * (l.b[e][id] * (hi - lo));
        G.q[0][e][id] = u;
        G.U[e][id] = u;
    }
}

extern "C" __global__ void courant() {
    CELL
    __shared__ float sm[BX * BY / 32];
    const Level &l = G.L[0];
    float sum = 0.f, most = 0.f;
    if (INSIDE(l)) {
        const int id = i + l.s[1] * j + l.s[2] * k;
        float s[3] = {0.f, 0.f, 0.f};
        for (int d = 0; d < (G.three ? 3 : 2); d++) {
            const float m = fmaxf(fabsf(G.U[d][id]), fabsf(G.U[d][id + l.s[d]]));
            s[d] = m * G.rh[d];
            most = m > most ? m : most;
            if (!(m < 1e30f)) most = 1e30f; // a NaN too
        }
        sum = add3(s[0], s[1], s[2]);
        if (!(sum < 1e30f)) sum = 1e30f;
    }
    const float a = blockReduce(sum, sm, Max());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId()] = a;
    __syncthreads();
    const float b = blockReduce(most, sm, Max());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId() + gridDim.x * gridDim.y * gridDim.z] = b;
}

// ==========================================================================
//  Transport (THEORY.md 3): the liquid's flux through the d faces, then the
//  fraction and the three momenta
// ==========================================================================

extern "C" __global__ void liquidFlux(int d, int src, int first) {
    CELL
    const Level &l = G.L[0];
    int cc[3] = {i, j, k};
    for (int o = 0; o < 3; o++) if (cc[o] >= l.n[o] + (o == d)) return;
    const int id = i + l.s[1] * j + l.s[2] * k;
    const float *__restrict__ a = G.a[src];
    if (first && cc[d] < l.n[d]) G.c[id] = a[id] >= 0.5f;
    // The same product, rounded alike, as in `transport`: the gas that crosses
    // the face of a full cell is then 0 and not a rounding error, which would
    // fall on one side of 1 more often than on the other and lose liquid.
    const float lam = G.U[d][id] * (G.ctl->lam * G.rh[d]);
    float F = 0.f;
    if (lam != 0.f) {
        const bool hi = lam > 0.f; // the donor's high face
        if (hi) cc[d]--;
        if (cc[d] >= 0 && cc[d] < l.n[d]) {
            const float al = a[hi ? id - l.s[d] : id], w = fabsf(lam);
            if (al >= 1.f - MIXED_EPS) F = w;
            else if (al > MIXED_EPS) {
                float n[3];
                planeNormal(frac(a), cc[0], cc[1], cc[2], n);
                F = slabVolume(n, al, d, hi, w);
            }
            if (!hi) F = -F;
        }
    }
    G.F[id] = F;
    // Liquid that leaves through an open side, counted so that the volume can
    // be balanced. Integers: the order of the additions does not matter.
    const int at = d == 0 ? i : d == 1 ? j : k;
    if (F != 0.f && ((at == 0 && G.side[2 * d] == OPEN) || (at == l.n[d] && G.side[2 * d + 1] == OPEN)))
        atomicAdd((unsigned long long *)&G.ctl->sums[7], (unsigned long long)llrint(fabs((double)F) * 1099511627776.0));
}

extern "C" __global__ void transport(int d, int src) {
    CELL
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, cc[3] = {i, j, k};
    if (i > l.n[0] || j > l.n[1] || k > (G.three ? l.n[2] : 0)) return;
    const int id = i + l.s[1] * j + l.s[2] * k, sd = l.s[d], n = l.n[d];
    const float *__restrict__ a = G.a[src], *__restrict__ F = G.F, *__restrict__ U = G.U[d];
    const float lam = G.ctl->lam * G.rh[d];
    auto next = [&](int c) { // the fraction after this sweep
        const float Fl = F[c], Fh = F[c + sd];
        if (!G.c[c]) return a[c] - (Fh - Fl);
        return 1.f - ((1.f - a[c]) - ((U[c + sd] * lam - Fh) - (U[c] * lam - Fl)));
    };
    const bool cell = i < l.n[0] && j < l.n[1] && k < l.n[2];
    float an = 0.f;
    if (cell) G.a[1 - src][id] = an = next(id);
    for (int e = 0; e < nd; e++) {
        bool in = true;
        for (int o = 0; o < 3; o++) if (o != e && cc[o] >= l.n[o]) in = false;
        if (!in) continue;
        const int se = l.s[e], at = cc[e], ne = l.n[e];
        if ((at == 0 && G.side[2 * e] == WALL) || (at == ne && G.side[2 * e + 1] == WALL)) {
            G.q[1 - src][e][id] = 0.f;
            continue;
        }
        const int P = at > 0 ? id - se : id, N = at < ne ? id : id - se;
        const float aN = N == id ? an : next(N), aP = P == id ? an : next(P);
        const float rho = cellRho(0.5f * (aP + aN));
        float ml = 0.f, mh = 0.f;
        if (e == d) {
            if (at > 0) ml = 0.5f * (massFlux(F, U, id - sd, lam) + massFlux(F, U, id, lam));
            if (at < ne) mh = 0.5f * (massFlux(F, U, id, lam) + massFlux(F, U, id + sd, lam));
        } else {
            ml = 0.5f * (massFlux(F, U, P, lam) + massFlux(F, U, N, lam));
            mh = 0.5f * (massFlux(F, U, P + sd, lam) + massFlux(F, U, N + sd, lam));
        }
        const float *__restrict__ q = G.q[src][e];
        const int x = cc[d], top = e == d ? n : n - 1;
        auto val = [&](int o) { // the velocity o places along d; beyond a wall it turns round
            const int y = x + o;
            if (y >= 0 && y <= top) return q[id + o * sd];
            if (e == d) return q[id + ((y < 0 ? 0 : top) - x) * sd];
            const int m = y < 0 ? -1 - y : 2 * top + 1 - y;
            if (G.side[2 * d + (y > 0)] == OPEN || m < 0 || m > top) return 0.f;
            return -q[id + (m - x) * sd];
        };
        const float v0 = q[id];
        float r = 0.f, fl = 0.f, fh = 0.f;
        if (ml != 0.f) {
            const float vm = val(-1), co = 0.5f * (1.f - fminf(1.f, fabsf(ml) / rho));
            const float f = ml > 0.f ? vm + co * limited(vm - val(-2), v0 - vm) : v0 - co * limited(v0 - vm, val(1) - v0);
            fl = ml * (f - v0);
        }
        if (mh != 0.f) {
            const float vp = val(1), co = 0.5f * (1.f - fminf(1.f, fabsf(mh) / rho));
            const float f = mh > 0.f ? v0 + co * limited(v0 - val(-1), vp - v0) : vp - co * limited(vp - v0, val(2) - vp);
            fh = mh * (f - v0);
        }
        r = fh - fl;
        G.q[1 - src][e][id] = v0 - r / rho;
    }
}

extern "C" __global__ void pairEnd() { setCond(C_PAIR, --G.ctl->pairs > 0); }

// ==========================================================================
//  History (rust/SPEC-LIT.md 20.14): sums in fixed point, exact in any order
// ==========================================================================

extern "C" __global__ void tankSums() {
    CELL
    __shared__ long long sm[BX * BY / 32];
    const Level &l = G.L[0];
    long long v[6] = {0, 0, 0, 0, 0, 0};
    if (INSIDE(l)) {
        const Frac f = frac(G.a[0]);
        const float al = f.at(i, j, k);
        const long long q = llrintf(al * 16777216.f); // 2^24
        v[0] = q;
        v[1] = q * (2 * i + 1);
        v[2] = q * (2 * j + 1);
        v[3] = q * (2 * k + 1);
        const float gx = (f.at(i + 1, j, k) - f.at(i - 1, j, k)) * (0.5f * G.rh[0]);
        const float gy = (f.at(i, j + 1, k) - f.at(i, j - 1, k)) * (0.5f * G.rh[1]);
        const float gz = G.three ? (f.at(i, j, k + 1) - f.at(i, j, k - 1)) * (0.5f * G.rh[2]) : 0.f;
        v[4] = llrintf(sqrtf(add3(gx * gx, gy * gy, gz * gz)) * G.hmin * 1048576.f); // 2^20
        // how far outside [0, 1] the fraction is, 2^-40
        v[5] = llrintf(fmaxf(fmaxf(-al, al - 1.f), 0.f) * 1.099511627776e12f);
    }
    const int n = gridDim.x * gridDim.y * gridDim.z;
    for (int w = 0; w < 6; w++) {
        const long long s = w < 5 ? blockReduce(v[w], sm, Add()) : blockReduce(v[w], sm, Max());
        if (threadIdx.x + threadIdx.y == 0) G.ipart[blockId() + w * n] = s;
        __syncthreads();
    }
}

FN void writeRow(Ctl &c, Row &r) {
    const double vol = (double)c.sums[0] / 16777216.0;
    r.v[0] = c.t;
    for (int a = 0; a < 6; a++) r.v[1 + a] = c.pose[a];
    for (int a = 0; a < 3; a++) r.v[7 + a] = c.geff[a];
    r.v[10] = vol; // in cells; the host has the cell's f64 volume
    for (int a = 0; a < 3; a++) r.v[11 + a] = c.sums[0] ? 0.5 * (double)c.sums[1 + a] / (double)c.sums[0] : 0.0;
    r.v[14] = (double)c.sums[4] / 1048576.0;
    r.v[15] = c.dt;
    r.v[16] = c.it;
    r.v[17] = sqrt(c.rr / G.L[0].cells) * c.kick * c.dt / ((double)G.hmin * G.hmin);
    r.v[18] = c.u_max;
    r.v[19] = c.dt * c.u_sum;
    r.v[20] = c.npairs;
    r.v[21] = (double)c.sums[5] / 1099511627776.0;
    r.v[22] = (double)c.step;
    r.v[24] = (double)c.sums[7] / 1099511627776.0;
    r.v[23] = c.rr0 > 0.0 ? sqrt(c.rr / c.rr0) : 0.0;
}

// End of a step (or, with `initial`, the row of the state the run starts in).
extern "C" __global__ void stepEnd(int n, int initial) {
    __shared__ long long sm[8];
    const int id = threadIdx.x + BX * threadIdx.y;
    Ctl &c = *G.ctl;
    for (int w = 0; w < 6; w++) {
        long long v = 0;
        for (int m = id; m < n; m += 256) v = w < 5 ? v + G.ipart[m + w * n] : max(v, G.ipart[m + w * n]);
        v = w < 5 ? blockReduce(v, sm, Add()) : blockReduce(v, sm, Max());
        if (id == 0) c.sums[w] = v;
        __syncthreads();
    }
    if (id) return;
    if (!initial) {
        c.t += c.dt;
        if (fabs(c.t_stop - c.t) < 1e-9 * fmax(1.0, fabs(c.t_stop))) c.t = c.t_stop;
        c.dt_prev = c.dt;
        c.step++;
    }
    frameAt(c.t, c); // the row states the frame at its own time
    writeRow(c, G.ring[initial ? 0 : c.n_batch]);
    if (!initial) {
        c.n_batch++;
        setCond(C_STEP, !c.diverged && c.t < c.t_stop && c.n_batch < c.batch_max);
    }
}

// ==========================================================================
//  Output: cell-centred copies, so that the run goes on while they travel
// ==========================================================================

extern "C" __global__ void stage(float *out) { // alpha, U (3), p_rgh, packed
    CELL
    const Level &l = G.L[0];
    if (!INSIDE(l)) return;
    const int id = i + l.s[1] * j + l.s[2] * k;
    const long long at = i + (long long)l.n[0] * (j + (long long)l.n[1] * k), n = l.cells;
    const Ctl &c = *G.ctl;
    const float al = G.a[0][id];
    out[at] = al;
    for (int d = 0; d < 3; d++)
        out[n + 3 * at + d] = d == 2 && !G.three ? 0.f : 0.5f * (G.U[d][id] + G.U[d][id + l.s[d]]);
    // p_rgh = p - rho g.x with x from the mesh's origin, as ofgpu-vof writes it
    const float x[3] = {centreOf(0, i), centreOf(1, j), centreOf(2, k)};
    const float gm = add3(c.fg[0] * G.xmid[0], c.fg[1] * G.xmid[1], c.fg[2] * G.xmid[2]);
    out[4 * n + at] = G.p[id] + cellRho(al) * (centrifugal(c, x) - c.phi0) + (G.rho2 - cellRho(al)) * gm;
}

// Test entry: planes and slabs of given normals and fractions.
extern "C" __global__ void planeTest(const float *in, float *out, int n) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n) return;
    const float *q = in + 6 * m; // n[3], fraction, slab width, direction and side
    const int code = (int)q[5];
    const float t = cutPlane(fabsf(q[0]), fabsf(q[1]), fabsf(q[2]), q[3]);
    out[3 * m] = t;
    out[3 * m + 1] = cutVolume(fabsf(q[0]), fabsf(q[1]), fabsf(q[2]), t);
    out[3 * m + 2] = slabVolume(q, q[3], code >> 1, code & 1, q[4]);
}
extern "C" __global__ void normalTest(float *out) {
    CELL
    const Level &l = G.L[0];
    if (!INSIDE(l)) return;
    float n[3];
    planeNormal(frac(G.a[0]), i, j, k, n);
    for (int d = 0; d < 3; d++) out[3 * (i + l.n[0] * (j + l.n[1] * k)) + d] = n[d];
}
