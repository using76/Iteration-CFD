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
#include "heat.h"
#include "tank.h"
#include "boiling.h"

__constant__ Globals G;

#define CELL                                          \
    const int i = blockIdx.x * BX + threadIdx.x;      \
    const int j = blockIdx.y * BY + threadIdx.y;      \
    const int k = blockIdx.z;
FN int threadId() { return blockIdx.x * blockDim.x + threadIdx.x; } // over a list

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

// The frame as the cells read it.
FN void narrow(Ctl &c) {
    for (int d = 0; d < 3; d++) {
        c.fg[d] = (float)c.geff[d];
        c.fw[d] = (float)c.om[d];
        c.fwd[d] = (float)c.omd[d];
    }
}

extern "C" __global__ void stepBegin() {
    Ctl &c = *G.ctl;
    frameAt(c.t, c);
    narrow(c);
    const double g = sqrt(c.geff[0] * c.geff[0] + c.geff[1] * c.geff[1] + c.geff[2] * c.geff[2]);
    // THEORY.md 6.2: the Courant number, the shortest surface wave, viscosity,
    // the motion; growth by at most 1.25 a step.
    double dt = fmin(G.dt_max, fmin(G.visc_dt, G.motion_dt));
    if (g > 0.0) dt = fmin(dt, G.wave_h / sqrt(g));
    if (c.u_sum > 0.0) dt = fmin(dt, G.max_co / c.u_sum);
    if constexpr (CLOSED) if (c.gas.kd > 0.f) dt = fmin(dt, 0.25 / (c.gas.kd * G.lap));
    if (c.mix > 1.f) dt = fmin(dt, 0.25 / (c.mix * G.kd[0] * G.lap));
    if (c.dt_free > 0.0) dt = fmin(dt, 1.25 * c.dt_free);
    c.dt_free = dt;
    const double left = c.t_stop - c.t; // the last two steps share what is left
    if (dt >= left) dt = left; else if (2.0 * dt > left) dt = 0.5 * left;
    c.dt = dt;
    c.kick = 0.5 * (c.dt_prev + dt);
    c.fkick = (float)c.kick;
    c.phi0 = potentialAt(c, G.xref);
    if (G.skins) for (int w = 0; w < SKIN_SUMS; w++) c.skin[w] = 0;
    if (G.boil) {
        c.crested = c.crests[1] > 0;
        if (c.crested) c.crest = (double)c.crests[0] / (double)c.crests[1] / 16.0;
        c.crests[0] = c.crests[1] = c.hottest = 0;
    }
}

// ==========================================================================
//  The potential of the interface in the cells it crosses (THEORY.md 4.1)
// ==========================================================================

// Height of the column through the cell along d, from the cell's centre and
// in cells: the liquid lies towards -sg. False without a clean top or bottom.
FN bool columnHeight(const Frac &f, const int c[3], int d, int sg, float &H) {
    const float a0 = f.at(c[0], c[1], c[2]);
    // A column ends at a plate, and where nothing is known of the solid.
    auto ends = [&](int m) {
        int q[3] = {c[0], c[1], c[2]};
        q[d] += m;
        const Level &l = G.L[0];
        if (q[d] < 0 || q[d] >= l.n[d]) return false;
        const int s = G.slot[q[0] + l.s[1] * q[1] + l.s[2] * q[2]];
        const bool high = m >= 0; // the face on the way here, or for 0 none
        return s == -2 || (m != 0 && s >= 0 && (G.wall[s].shut >> (2 * d + !high) & 1));
    };
    float up = 0.f, down = 0.f;
    bool ok = false;
    float prev = a0;
    int o[3] = {0, 0, 0};
    o[d] = sg;
    for (int m = 1; m <= 4; m++) { // away from the liquid
        if constexpr (SHAPED) if (ends(m * sg)) return false;
        const float b = f.at(c[0] + m * o[0], c[1] + m * o[1], c[2] + m * o[2]);
        if (b < MIXED_EPS) { ok = true; break; }
        if (b > prev + 1e-6f) return false;
        up += b;
        prev = b;
    }
    if (!ok) return false;
    prev = a0;
    for (int m = 1; m <= 4; m++) {
        if constexpr (SHAPED) if (ends(-m * sg)) return false;
        const float b = f.at(c[0] - m * o[0], c[1] - m * o[1], c[2] - m * o[2]);
        if (b > 1.f - MIXED_EPS) { H = ((a0 - 0.5f) + up) - down; return true; }
        if (b < prev - 1e-6f) return false;
        down += 1.f - b;
        prev = b;
    }
    return false;
}

// How much further the surface of a column stands than the plane of its cell
// `id` says, in cells: by the liquid that the cells before and behind it along d
// have beyond what that plane would leave them. Liquid that crosses a face
// before the cell below is full would otherwise stand at two levels, and a
// narrow column of a cut cell swing by itself. Nothing at rest, and nothing
// where the plane goes on into the next cell, whose own then says more: there
// this one's slope, never exact, would count for a cell's length.
constexpr float REACH = 0.05f;
FN float beyond(const Plane &p, int id, int at, int d) {
    const int s = G.L[0].s[d];
    float more = 0.f;
    for (int side = -1; side <= 1; side += 2) {
        const int q = id + side * s;
        if (at + side < 0 || at + side >= G.L[0].n[d] || G.cap[q] == 0.f) continue;
        const float open = G.open[d][side > 0 ? q : id];
        if (open == 0.f) continue;
        const int slot = G.slot[q];
        const Wall none = {};
        const Plane x = {{p.n[0], p.n[1], p.n[2]}, fminf(fmaxf(p.t - (float)side * p.n[d], -0.5f), 0.5f)};
        // The widest the column is in the two cells, the same seen from either:
        // the levels then follow from an energy, and it has its least at rest.
        const int low = side > 0 ? id : q;
        const float wide = fmaxf(fmaxf(G.open[d][low], open), fmaxf(G.open[d][low + 2 * s], fmaxf(G.cap[id], G.cap[q])));
        const float left = shareBelow(slot >= 0 ? G.wall[slot] : none, x);
        const float misses = fmaxf(1.f - fminf(left, 1.f - left) / REACH, 0.f);
        more += misses * G.cap[q] * (G.real[0][q] - left) / wide;
    }
    return fminf(fmaxf(more, -0.5f), 0.5f);
}

extern "C" __global__ void interfacePotential() {
    CELL
    const Level &l = G.L[0];
    if (i >= l.n[0] || j >= l.n[1] || k >= l.n[2]) return;
    const Frac f = frac(G.a[0]);
    const int id = i + l.s[1] * j + l.s[2] * k;
    const float al = f.a[id];
    if constexpr (SHAPED) { if (!isMixed(G.real[0][id])) return; }
    else if (al <= MIXED_EPS || al >= 1.f - MIXED_EPS) return; // no reader asks for it
    const Ctl &c = *G.ctl;
    if constexpr (SHAPED) if (const int slot = G.slot[id]; slot >= 0 && hasWall(G.wall[slot])) {
        // Where the piece of the surface that is in the tank has its middle:
        // the level there follows from the cell's own liquid, whatever the
        // slope, so the force is the slope of an energy (THEORY.md 12.2).
        // A trace has no plane; it lies on the face towards most of its phase.
        const Plane p = planeAt(0, slot);
        float m[3] = {0.f, 0.f, 0.f};
        if (isPlane(p)) {
            const int cc[3] = {i, j, k}, d = largest(p.n);
            // a plane that no more than touches what is open has no middle
            if (!pivotOf(G.wall[slot], p, m) && shadowInside(G.wall[slot], p, m) == 0.f) m[d] = fminf(fmaxf(p.t / p.n[d], -0.5f), 0.5f);
            m[d] += (p.n[d] > 0.f ? 1.f : -1.f) * beyond(p, id, cc[d], d);
        } else {
            const float *__restrict__ real = G.real[0], own = real[id], less = own < 0.5f ? 1.f : -1.f;
            const int cc[3] = {i, j, k};
            float most = 0.1f; // or it is inside the other phase, anywhere here
            for (int d = 0; d < (G.three ? 3 : 2); d++)
                for (int hi = 0; hi < 2; hi++) {
                    if (cc[d] == (hi ? l.n[d] - 1 : 0) || G.open[d][id + hi * l.s[d]] == 0.f) continue;
                    const float v = less * (real[id + (hi ? l.s[d] : -l.s[d])] - own);
                    if (v <= most) continue;
                    most = v;
                    m[0] = m[1] = m[2] = 0.f;
                    m[d] = hi ? 0.5f : -0.5f;
                }
        }
        const float x[3] = {centreOf(0, i) + m[0] * G.h[0], centreOf(1, j) + m[1] * G.h[1], centreOf(2, k) + m[2] * G.h[2]};
        G.phi[id] = potentialAt(c, x) - c.phi0;
        return;
    }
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
// Does a slanted wall cut the cell? One that only touches a wall is a whole one.
FN bool isCut(int id) {
    const int slot = G.slot[id];
    return slot >= 0 && slot < G.cuts;
}
// Liquid's share of what is open of the face between P and N, by the planes of
// those that are the wall's, held between the shares of the two cells. The plane
// of a small share is a guess, and a face called wet by more than the liquid
// beside it has weight without its mass: that throws the gas at several times
// gravity (THEORY.md 12.2).
// `mine` is what the cell `whose` is known to see already.
FN float wetShare(int src, int e, int P, int N, float otherwise, int whose = -1, float mine = 0.f) {
    float s[2] = {-1.f, -1.f};
    for (int m = 0; m < 2; m++) {
        const int q = m ? N : P, slot = q < 0 ? -1 : G.slot[q];
        if (slot < 0) continue;
        const float al = G.real[src][q];
        const Plane p = planeAt(src, slot);
        s[m] = q == whose ? mine : isMixed(al) && isPlane(p) ? shareOfSlab(G.wall[slot], p, e, m == 0, 1e-3f) : isMixed(al) ? -1.f : al;
    }
    if (P < 0 || N < 0) return s[0] >= 0.f ? s[0] : s[1] >= 0.f ? s[1] : otherwise;
    const float aP = G.real[src][P], aN = G.real[src][N];
    const float wet = s[0] >= 0.f && s[1] >= 0.f ? 0.5f * (s[0] + s[1]) : s[0] >= 0.f ? s[0] : s[1] >= 0.f ? s[1] : otherwise;
    return fminf(fmaxf(wet, fminf(aP, aN)), fmaxf(aP, aN));
}

// Liquid's share of the open volume of a face, half of either cell's.
FN float ofFace(float aP, float aN, int P, int N) {
    if constexpr (SHAPED) return (G.cap[P] * aP + G.cap[N] * aN) / (G.cap[P] + G.cap[N]);
    else return 0.5f * (aP + aN);
}
// Opening of a face over the volume it moves: what a difference of pressure or
// potential between the cells does to its velocity (THEORY.md 12.1).
FN float gripOf(int e, int id, int P, int N) {
    if constexpr (SHAPED) return G.open[e][id] / (0.5f * (G.cap[P] + G.cap[N]));
    else return 1.f;
}

// What the last projection added to the liquid's velocity, for half a step
// (`lent`, below), in arrays that are free from one pressure loop to the next.
#define NOT_LIQUID 1e30f
FN float *halfStep(int e) { return e == 0 ? G.L[0].x : e == 1 ? G.L[0].t : G.Ap; }
// In a tank that moves, the velocity at the end of the step, for the Coriolis
// force of the next kick: the mean of the last velocity and of what the last
// acceleration would make of the next. The transported one alone feeds a
// turning flow (THEORY.md 4.2). Free from the pressure loop to the next setup.
FN float *midKick(int e) { return e == 0 ? G.L[0].r : e == 1 ? G.L[0].di : G.pd; }

// div(mu (grad u + grad u^T)) beside a wall that is not a side of the box: the
// stress through the open share of the faces of the volume W, and on the rest
// that of a wall half the volume's width away (THEORY.md 12.3).
FN float shapedViscosity(const float *a, int e, const int cc[3], int id, int P, int N, int nd) {
    const Level &l = G.L[0];
    const float *u = G.q[0][e], u0 = u[id], aP = a[P], aN = a[N], cP = G.cap[P], cN = G.cap[N], W = 0.5f * (cP + cN);
    const int se = l.s[e];
    float s = (2.f * G.rh[e] * G.rh[e]) * (cellMu(aN) * cN * (u[id + se] - u0) - cellMu(aP) * cP * (u0 - u[id - se]));
    for (int d = 0; d < nd; d++) {
        if (d == e) continue;
        const int sd = l.s[d];
        const float *v = G.q[0][d], *o = G.open[d];
        const float al = 0.5f * (o[P] + o[N]), ah = 0.5f * (o[P + sd] + o[N + sd]);
        float lo = 0.f, hi = 0.f;
        if (al > 0.f && cc[d] > 0) lo = edgeMu(aP, aN, a[P - sd], a[N - sd]) * ((u0 - (G.open[e][id - sd] > 0.f ? u[id - sd] : -u0)) * G.rh[d] + (v[N] - v[P]) * G.rh[e]);
        if (ah > 0.f && cc[d] < l.n[d] - 1) hi = edgeMu(aP, aN, a[P + sd], a[N + sd]) * (((G.open[e][id + sd] > 0.f ? u[id + sd] : -u0) - u0) * G.rh[d] + (v[N + sd] - v[P + sd]) * G.rh[e]);
        s += G.rh[d] * ((hi * ah - lo * al) - over((0.5f * (cellMu(aP) + cellMu(aN))) * (2.f * u0 * G.rh[d]) * fabsf(ah - al), fmaxf(W, 0.5f)));
    }
    return over(s, W);
}

// The work on a cell's own columns is done by kernels over the wall's list, and
// left where the kernel over all cells reads it: together the two would need
// three times the registers, and fewer blocks would run at a time.
//
// f(face, P, N) for the lower or upper face across e of a cut cell; the one
// between two cut cells is the upper's. Beyond the mesh there is cell -1. A
// thread does one face: two would take it twice as long, and there are few.
template <class F> FN void cutFaces(int slot, bool upper, int e, const F &f) {
    const Level &l = G.L[0];
    const int id = G.wall[slot].id, s = l.s[e], k = id / l.s[2], j = (id - k * l.s[2]) / l.s[1];
    const int at = e == 0 ? id - k * l.s[2] - j * l.s[1] : e == 1 ? j : k;
    if (!upper) f(id, at > 0 ? id - s : -1, id);
    else if (at == l.n[e] - 1) f(id + s, id, -1);
    else if (!isCut(id + s)) f(id + s, id, id + s);
}
// The liquid's share of those faces, where the predictor will put its velocity.
extern "C" __global__ void cutWet() {
    if (!G.cuts) return;
    const float *__restrict__ a = liquid(0);
    const int part = threadId() / G.cuts, e = part / 2;
    if (e >= (G.three ? 3 : 2)) return;
    cutFaces(threadId() % G.cuts, part & 1, e, [&](int id, int P, int N) {
        if (P >= 0 && N >= 0 && G.open[e][id] > 0.f && a[P] != a[N]) G.q[1][e][id] = wetShare(0, e, P, N, 0.5f * (a[P] + a[N]));
    });
}

// The cells near a wall have kernels of their own, over a list, and the kernel
// over all cells is the box's: together, most rows of 32 cells would go through
// both. In the list a cell's index, and a bit for each face across e that is
// closed at one of the places -2, -1, 1, 2 along another axis d.
FN int bitOf(int e, int d, int o) { return 4 * (2 * e + (d == (e + 1) % 3 ? 0 : 1)) + (o < 0 ? o + 2 : o + 1); }
#define NEAR_CELL(entry)                                                                      \
    const int id_ = G.near[2 * (entry)], k = id_ / G.L[0].s[2],                               \
              j = (id_ - k * G.L[0].s[2]) / G.L[0].s[1], i = id_ - k * G.L[0].s[2] - j * G.L[0].s[1];
// The entry of this thread for a sweep along `kernel` or the predictor; -1 none.
FN int nearEntry(int kernel) {
    const int m = G.nears[kernel] + threadId();
    return m < G.nears[kernel + 1] ? m : -1;
}
FN int placeOf(int i, int j, int k) {
    const Level &l = G.L[0];
    if (i > l.n[0] || j > l.n[1] || k > (G.three ? l.n[2] : 0)) return -2;
    return G.slot[i + l.s[1] * j + l.s[2] * k];
}
// With `far` no share is read.
template <bool far> FN void predict(int i, int j, int k) {
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, cc[3] = {i, j, k};
    if (i > l.n[0] || j > l.n[1] || k > (G.three ? l.n[2] : 0)) return;
    const int id = i + l.s[1] * j + l.s[2] * k;
    const float *__restrict__ a = liquid(0);
    const Ctl &c = *G.ctl;
    for (int e = 0; e < nd; e++) {
        bool in = true;
        for (int o = 0; o < 3; o++) if (o != e && cc[o] >= l.n[o]) in = false;
        if (!in) continue;
        const float *__restrict__ u = G.q[0][e];
        const int se = l.s[e], at = cc[e], ne = l.n[e];
        const int edge = at == 0 ? G.side[2 * e] : at == ne ? G.side[2 * e + 1] : -1;
        if (edge == WALL || (!far && openAt(e, id) == 0.f)) {
            G.L[0].b[e][id] = 0.f;
            G.q[1][e][id] = 0.f;
            continue;
        }
        const int P = at > 0 ? id - se : id, N = at < ne ? id : id - se;
        const float aP = a[P], aN = a[N];
        const float beta = 1.f / cellRho(far ? 0.5f * (aP + aN) : ofFace(aP, aN, P, N));
        [[maybe_unused]] const float grip = far ? 1.f : gripOf(e, id, P, N), wet = far ? 0.f : G.q[1][e][id]; // cutWet's, beside a cut cell
        G.L[0].b[e][id] = G.w[e] * (edge == OPEN ? 2.f * beta : beta);
        if constexpr (!far) G.L[0].b[e][id] *= grip * G.open[e][id];
        float x[3];
        for (int o = 0; o < 3; o++) x[o] = centreOf(o, cc[o]);
        x[e] = (float)(at - 0.5f * ne) * G.h[e];
        float acc = 0.f;
        // the density's jump at the potential of the interface
        if constexpr (!far) {
            // No branch: beside a wall nearly every row of cells has one cell
            // for each, and a load waited for in each.
            const float wP = isMixed(aP) ? aP * (1.f - aP) : 0.f, wN = isMixed(aN) ? aN * (1.f - aN) : 0.f, hP = G.phi[P], hN = G.phi[N];
            const float here = potentialAt(c, x) - c.phi0, mean = ((wP > 0.f ? wP * hP : 0.f) + (wN > 0.f ? wN * hN : 0.f)) / (wP + wN);
            const float phi = wP + wN > 0.f ? mean : here;
            // One step at either cell's own potential, from its share of
            // liquid to the face's: the force then does the work that the
            // liquid through the face needs (THEORY.md 12.2).
            const float cut = (wP > 0.f ? hP : phi) * (wet - aP) + (wN > 0.f ? hN : phi) * (aN - wet);
            const float jump = (int)isCut(P) | (int)isCut(N) ? cut : phi * (aN - aP), a1 = acc - (jump * (G.rho1 - G.rho2)) * (beta * G.rh[e]);
            acc = edge < 0 && aP != aN ? a1 : acc;
        } else if (edge < 0 && aP != aN) {
            const float wP = isMixed(aP) ? aP * (1.f - aP) : 0.f, wN = isMixed(aN) ? aN * (1.f - aN) : 0.f;
            float phi;
            if (wP + wN > 0.f) phi = ((wP > 0.f ? wP * G.phi[P] : 0.f) + (wN > 0.f ? wN * G.phi[N] : 0.f)) / (wP + wN);
            else phi = potentialAt(c, x) - c.phi0;
            const float jump = phi * (aN - aP);
            acc -= (jump * (G.rho1 - G.rho2)) * (beta * G.rh[e]);
        }
        // Euler and Coriolis; the centrifugal force is in the potential
        const int p = (e + 1) % 3, q = (e + 2) % 3;
        const bool first = !(c.dt_prev > 0.0); // no step before to have left it
        auto at4 = [&](int d) { // the d velocity at this face in the middle of the kick
            if (d == 2 && !G.three) return 0.f;
            const float *v = first ? G.q[0][d] : midKick(d);
            if constexpr (!far) { // through the faces, over what the cells hold: no work done, as in a box
                const int s = l.s[d];
                auto w = [&](int m) { return first ? v[m] * G.open[d][m] : v[m]; };
                return 0.25f * (over(w(P) + w(P + s), G.cap[P]) + over(w(N) + w(N + s), G.cap[N]));
            }
            return 0.25f * ((v[P] + v[P + l.s[d]]) + (v[N] + v[N + l.s[d]]));
        };
        const bool turns = c.fw[0] != 0.f || c.fw[1] != 0.f || c.fw[2] != 0.f || c.fwd[0] != 0.f || c.fwd[1] != 0.f || c.fwd[2] != 0.f;
        if (turns) {
            acc -= c.fwd[p] * (x[q] - G.rc[q]) - c.fwd[q] * (x[p] - G.rc[p]);
            acc -= 2.f * (c.fw[p] * at4(q) - c.fw[q] * at4(p));
        }
        if constexpr (!far) acc *= grip;
        // div(mu (grad u + grad u^T))
        const float u0 = u[id];
        float visc = 0.f;
        if constexpr (!far) { if (edge < 0) visc = shapedViscosity(a, e, cc, id, P, N, nd); }
        else if (edge < 0) {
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
extern "C" __global__ void predictor() {
    CELL
    if constexpr (SHAPED) if (!isClear(FORCES, placeOf(i, j, k))) return; // predictorNear's
    predict<true>(i, j, k);
}
extern "C" __global__ void predictorNear() {
    const int m = nearEntry(FORCES);
    if (m < 0) return;
    NEAR_CELL(m)
    predict<false>(i, j, k);
}

// Density a cell has lost by its temperature, kg/m3 (THEORY.md 15).
FN float lighterBy(int id) {
    if (!(G.expand[1] > 0.f)) return 0.f;
    const float al = liquid(0)[id];
    return (al > 0.f ? al * G.rho1 * G.expand[0] * (G.th[0][0][id] - G.level[0]) : 0.f)
         + (al < 1.f ? (1.f - al) * G.rho2 * G.expand[1] * (G.th[0][1][id] - G.level[1]) : 0.f);
}
// Buoyancy inside each phase (THEORY.md 15): the frame's acceleration at the
// face times what the phases there weigh less by their temperature, over the
// density of the flow. After the predictor, and launched with vof.buoyancy alone.
FN float frameForce(const Ctl &c, int e, const float r[3]) { // r from the rotation's centre
    const int m = (e + 1) % 3, o = (e + 2) % 3;
    auto turn = [&](int d) { const int p = (d + 1) % 3, q = (d + 2) % 3; return c.fw[p] * r[q] - c.fw[q] * r[p]; };
    return c.fg[e] - ((c.fw[m] * turn(o) - c.fw[o] * turn(m)) + (c.fwd[m] * r[o] - c.fwd[o] * r[m]));
}
extern "C" __global__ void buoyancy() {
    CELL
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, cc[3] = {i, j, k};
    if (i > l.n[0] || j > l.n[1] || k > (G.three ? l.n[2] : 0)) return;
    const int id = i + l.s[1] * j + l.s[2] * k;
    const float *__restrict__ a = liquid(0);
    const Ctl &c = *G.ctl;
    for (int e = 0; e < nd; e++) {
        bool in = true;
        for (int o = 0; o < 3; o++) if (o != e && cc[o] >= l.n[o]) in = false;
        const int se = l.s[e], at = cc[e];
        if (!in || at == 0 || at == l.n[e] || openAt(e, id) == 0.f) continue; // an open side has the atmosphere's weight
        const int P = id - se;
        float r[3];
        for (int o = 0; o < 3; o++) r[o] = (o == e ? (float)(at - 0.5f * l.n[e]) * G.h[e] : centreOf(o, cc[o])) - G.rc[o];
        G.q[1][e][id] -= c.fkick * gripOf(e, id, P, id) * frameForce(c, e, r) * (ofFace(lighterBy(P), lighterBy(id), P, id) / cellRho(ofFace(a[P], a[id], P, id)));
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

// Diagonal, right-hand side and first residual; b.b beside r.r. In a sealed
// tank the level of the pressure too, its mean by the diagonal's weight: that
// is the gas's, whose faces have the largest coefficients.
extern "C" __global__ void pressureSetup() {
    CELL
    __shared__ double sm[BX * BY / 32];
    const Level &l = G.L[0];
    double rr = 0.0, bb = 0.0, dp = 0.0, dd = 0.0;
    if (i < l.n[0] && j < l.n[1] && k < l.n[2]) {
        const int id = i + l.s[1] * j + l.s[2] * k, cc[3] = {i, j, k};
        const Ctl &c = *G.ctl;
        const float D = diagonal(l, id);
        l.di[id] = D > 0.f ? 1.f / D : 0.f;
        float dv[3] = {0.f, 0.f, 0.f}, wall = 0.f;
        const int nd = G.three ? 3 : 2;
        for (int d = 0; d < nd; d++) {
            dv[d] = (G.q[1][d][id + l.s[d]] * openAt(d, id + l.s[d]) - G.q[1][d][id] * openAt(d, id)) * G.rh[d];
            if (cc[d] == 0 && G.side[2 * d] == OPEN) wall += l.b[d][id] * openPressure(c, d, false, i, j, k, liquid(0)[id]);
            if (cc[d] == l.n[d] - 1 && G.side[2 * d + 1] == OPEN)
                wall += l.b[d][id + l.s[d]] * openPressure(c, d, true, i, j, k, liquid(0)[id]);
        }
        float div = add3(dv[0], dv[1], dv[2]);
        if constexpr (CLOSED) { // for the sweeps too; the potential's place is free from the predictor on
            G.phi[id] = vapourMade(id) - c.gas.sink * gasRoom(liquid(0)[id], capAt(id));
            div -= G.phi[id];
        }
        const float b = wall - (G.hmin * G.hmin / c.fkick) * div;
        const float *__restrict__ p = G.p;
        const float r = b - outflow(l, id, i, j, k, p[id], [&](int m) { return p[m]; });
        l.r[id] = r;
        rr = (double)r * r;
        bb = (double)b * b;
        dp = (double)D * p[id];
        dd = D;
    }
    const double s = blockReduce(rr, sm, Add());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId()] = s;
    __syncthreads();
    const double q = blockReduce(bb, sm, Add());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId() + gridDim.x * gridDim.y * gridDim.z] = q;
    if (!G.sealed) return;
    __syncthreads();
    const int n = gridDim.x * gridDim.y * gridDim.z;
    const double u = blockReduce(dp, sm, Add());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId() + 2 * n] = u;
    __syncthreads();
    const double v = blockReduce(dd, sm, Add());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId() + 3 * n] = v;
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
#ifdef OFGPU_CPU // one lane does the cells of all, but for the sums, which keep the card's order
#define FIRST_CELL 0
#define NEXT_CELL 1
#define SUM_OF_CELLS LaneSums
#define MINE(sum) sum.v[q % T]
#else
#define FIRST_CELL threadIdx.x
#define NEXT_CELL T
#define SUM_OF_CELLS double
#define MINE(sum) sum
#endif
#define EACH(l, body)                                                        \
    for (int q = FIRST_CELL; q < (l).cells; q += NEXT_CELL) {                \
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
    // In a sealed tank any constant may be added to the answer. The one that
    // leaves the gas at 0 is the one that costs no digits: the gas's
    // coefficients are the largest, and they multiply it (THEORY.md 5.5).
    if (G.sealed) {
        __shared__ double sm[16];
        const Level &l = G.L[G.tail];
        SUM_OF_CELLS x = {}, y = {};
        EACH(l, { const int c = i + l.s[1] * j + l.s[2] * k; const double D = diagonal(l, c); MINE(x) += D * l.x[c]; MINE(y) += D; })
        const double a = blockReduce(x, sm, Add());
        __syncthreads();
        const double b = blockReduce(y, sm, Add());
        if (threadIdx.x == 0) sm[0] = a / b;
        __syncthreads();
        const float m = (float)sm[0];
        EACH(l, l.x[i + l.s[1] * j + l.s[2] * k] -= m)
    }
#undef EACH
#undef FIRST_CELL
#undef NEXT_CELL
#undef SUM_OF_CELLS
#undef MINE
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
        const float A = outflow(l, id, i, j, k, t, [&](int m) { return z[m] + beta * d[m]; });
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
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    const int more = what == R_SETUP ? (G.sealed ? 3 : 1) : what == R_COURANT ? 2 : 0;
    for (int w = 0; w <= more; w++) {
        const bool most = what == R_COURANT && w < 2;
        for (int m = id; m < n; m += 256) v[w] = most ? fmax(v[w], G.part[m + w * n]) : v[w] + G.part[m + w * n];
        v[w] = most ? blockReduce(v[w], sm, Max()) : blockReduce(v[w], sm, Add());
        __syncthreads();
    }
    long long power = 0;
    if (what == R_COURANT && G.heat) {
        for (int m = id; m < n; m += 256) power += G.ipart[m];
        power = blockReduce(power, (long long *)sm, Add());
    }
    long long all = 0; // the sum of what the cells' divergence was to be, cells/s
    if constexpr (CLOSED) if (what == R_COURANT) {
        __syncthreads();
        for (int m = id; m < n; m += 256) all += G.ipart[m + n];
        all = blockReduce(all, (long long *)sm, Add());
    }
    if (id) return;
    Ctl &c = *G.ctl;
    switch (what) {
    case R_SETUP: {
        // THEORY.md 5.4: r is h^2/kick times a divergence
        const double a = G.tol_abs * G.hmin * G.hmin / (c.kick * fmax(c.dt, 1e-30));
        c.tol2 = fmax(G.tol_rel * G.tol_rel * v[1], a * a * G.counted);
        c.p_level = G.sealed ? v[2] / v[3] : 0.0;
        c.rr = c.rr0 = v[0];
        c.it = 0;
        c.rz = 0.0;
        // Evaporation lowers a surface at rest by less than the tolerance sees,
        // and the pressure of before would lift it again: once at least.
        setCond(C_PCG, v[0] > (G.heat ? 0.0 : c.tol2) && v[0] < 1e30);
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
        // What the loop carries as its residual leaves out what rounding does to
        // the pressure; the velocity that comes out of it does not.
        {
            const bool stopped = c.rr > c.tol2;
            c.rr = v[2] * sq(G.hmin) * sq(G.hmin) / (c.kick * c.kick);
            c.unconverged += stopped || c.rr > 4.0 * c.tol2;
        }
        c.power[0] = power;
        if constexpr (CLOSED) if (c.gas.made > 0.0) c.gas.left = fmax(c.gas.left, fabs((double)all) / 1099511627776.0 / c.gas.made);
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

// The velocity that the liquid's acceleration adds in half a step, on the low
// e-face of a cell, times the liquid's share of the face's mass (THEORY.md
// 3.4). `project` leaves it where the liquid has half the face; next to that it
// is the mean of the neighbours that have it, so that the liquid's velocity
// goes on past the surface, whichever way that moves; gas has none.
FN float lent(float af, const int cc[3], int e, int id) { // af: the liquid's share of the face
    const Level &l = G.L[0];
    if (af <= MIXED_EPS) return 0.f;
    const float *__restrict__ w = halfStep(e);
    float v = w[id];
    if (v == NOT_LIQUID) {
        float sum[3] = {0.f, 0.f, 0.f}, n = 0.f;
        for (int o = 0; o < 3; o++) {
            const float lo = cc[o] > 0 ? w[id - l.s[o]] : NOT_LIQUID, hi = cc[o] < l.n[o] - 1 ? w[id + l.s[o]] : NOT_LIQUID;
            sum[o] = (lo != NOT_LIQUID ? lo : 0.f) + (hi != NOT_LIQUID ? hi : 0.f);
            n += (float)(lo != NOT_LIQUID) + (float)(hi != NOT_LIQUID);
        }
        if (n == 0.f) return 0.f;
        v = add3(sum[0], sum[1], sum[2]) / n;
    }
    return v * (af * G.rho1 / cellRho(af));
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
        float lo, hi, *half = halfStep(e);
        half[id] = NOT_LIQUID;
        if (openAt(e, id) == 0.f) { G.q[0][e][id] = G.U[e][id] = 0.f; continue; }
        if (cc[e] == 0) {
            if (G.side[2 * e] == WALL) { G.q[0][e][id] = G.U[e][id] = 0.f; continue; }
            hi = p[id];
            lo = openPressure(c, e, false, i, j, k, liquid(0)[id]);
        } else if (cc[e] == ne) {
            if (G.side[2 * e + 1] == WALL) { G.q[0][e][id] = G.U[e][id] = 0.f; continue; }
            lo = p[id - se];
            const int m[3] = {i - (e == 0), j - (e == 1), k - (e == 2)};
            hi = openPressure(c, e, true, m[0], m[1], m[2], liquid(0)[id - se]);
        } else {
            lo = p[id - se];
            hi = p[id];
        }
        float b = l.b[e][id];
        if constexpr (SHAPED) b /= G.open[e][id];
        const float u = G.q[1][e][id] - (c.fkick / (G.hmin * G.hmin)) * G.h[e] * (b * (hi - lo));
        float w = 0.f;
        if (cc[e] > 0 && cc[e] < ne) {
            const float af = ofFace(liquid(0)[id - se], liquid(0)[id], id - se, id);
            if (af >= 0.5f) {
                half[id] = w = (float)(0.5 * c.dt / c.kick) * (u - G.q[0][e][id]);
                w *= af * G.rho1 / cellRho(af);
            }
        }
        G.q[0][e][id] = u + w;
        G.U[e][id] = u * openAt(e, id);
    }
}

// Mean through a cell's two faces, and the velocity: the same in a box.
FN float cellFlux(int d, int id) { return d == 2 && !G.three ? 0.f : 0.5f * (G.U[d][id] + G.U[d][id + G.L[0].s[d]]); }
FN float cellU(int d, int id) {
    if constexpr (SHAPED) {
        if (d == 2 && !G.three) return 0.f;
        const int m = id + G.L[0].s[d];
        const float a = G.open[d][id] + G.open[d][m];
        return a > 0.f ? (G.U[d][id] + G.U[d][m]) / a : 0.f;
    } else return cellFlux(d, id);
}

// Kinetic energy that gas carries out of a cell through open sides, in the units of
// `powerOf`: it leaves the tank and is not lost. What comes in has the speed through the
// side alone, as `val` in `sweep` has it. Of a cell the gas's share leaves, as it lies.
FN long long gasOut(int id, const int cc[3], float al, float thin) {
    long long sum = 0;
    for (int d = 0; d < (G.three ? 3 : 2); d++)
        for (int m = 0; m < 2; m++) {
            if (G.side[2 * d + m] != OPEN || cc[d] != (m ? G.L[0].n[d] - 1 : 0)) continue;
            const int f = id + m * G.L[0].s[d];
            const float o = openAt(d, f);
            if (o == 0.f) continue;
            const float out = m ? G.U[d][f] : -G.U[d][f], through = G.U[d][f] / o;
            float u[3] = {0.f, 0.f, 0.f};
            if (out > 0.f) for (int e = 0; e < 3; e++) u[e] = cellU(e, id);
            u[d] = through;
            const float gas = out > 0.f ? fmaxf(1.f - al, 0.f) : 1.f;
            sum += llrintf(thin * gas * out * G.rh[d] * (0.5f * add3(u[0] * u[0], u[1] * u[1], u[2] * u[2])) * 1073741824.f);
        }
    return sum;
}

// Power of the frame's forces on both fluids of a cell (THEORY.md 9.4), 2^-30 of
// a cell's volume times m2/s3, over the liquid's density: of the frame in `fg`,
// `fw` and `fwd` and of the velocity of the last projection. Of the gas's weight
// what the liquid displaces is all that works: the rest is a pressure, which an
// open side has too (4.4). A whole number: a mirrored tank has the same.
FN long long powerOf(int id, const int cc[3]) {
    const float al = liquid(0)[id], thin = G.rho2 / G.rho1;
    if (capAt(id) == 0.f) return 0;
    // warm fluid weighs less: what that does is work, not breaking
    float weight = al * (1.f - thin);
    if (G.expand[0] > 0.f && al > 0.f) weight -= al * G.expand[0] * (G.th[0][0][id] - G.level[0]);
    if (G.expand[1] > 0.f && al < 1.f) weight -= (1.f - al) * thin * G.expand[1] * (G.th[0][1][id] - G.level[1]);
    const float mass = al + (1.f - al) * thin;
    const Ctl &c = *G.ctl;
    float r[3], s[3], p[3];
    for (int e = 0; e < 3; e++) r[e] = centreOf(e, cc[e]) - G.rc[e];
    for (int e = 0; e < 3; e++) { const int m = (e + 1) % 3, o = (e + 2) % 3; s[e] = c.fw[m] * r[o] - c.fw[o] * r[m]; }
    for (int e = 0; e < 3; e++) {
        const int m = (e + 1) % 3, o = (e + 2) % 3;
        const float turn = (c.fw[m] * s[o] - c.fw[o] * s[m]) + (c.fwd[m] * r[o] - c.fwd[o] * r[m]);
        p[e] = cellFlux(e, id) * (weight * c.fg[e] - mass * turn);
    }
    return llrintf(add3(p[0], p[1], p[2]) * 1073741824.f) - gasOut(id, cc, al, thin);
}

extern "C" __global__ void courant() {
    CELL
    __shared__ double space[(CLOSED ? 2 : 1) * BX * BY / 32];
    float *sm = (float *)space;
    const Level &l = G.L[0];
    float sum = 0.f, most = 0.f;
    long long power = 0, all = 0;
    double left = 0.0;
    if (INSIDE(l)) {
        const int id = i + l.s[1] * j + l.s[2] * k;
        float s[3] = {0.f, 0.f, 0.f}, dv[3] = {0.f, 0.f, 0.f};
        const int cc[3] = {i, j, k};
        for (int d = 0; d < (G.three ? 3 : 2); d++) {
            dv[d] = (G.U[d][id + l.s[d]] - G.U[d][id]) * G.rh[d];
            // what `project` could not lend: next to the liquid
            float af = 0.f, m = fmaxf(fabsf(G.U[d][id]), fabsf(G.U[d][id + l.s[d]])), v = m; // through the faces, and the speed
            if constexpr (SHAPED) {
                const float o = G.open[d][id];
                af = cc[d] > 0 && o > 0.f ? ofFace(liquid(0)[id - l.s[d]], liquid(0)[id], id - l.s[d], id) : 0.f;
                if (af > MIXED_EPS && af < 0.5f) G.q[0][d][id] = G.U[d][id] / o + lent(af, cc, d, id);
                const float q = G.open[d][id + l.s[d]];
                v = fmaxf(o > 0.f ? fabsf(G.U[d][id]) / o : 0.f, q > 0.f ? fabsf(G.U[d][id + l.s[d]]) / q : 0.f);
                // Of a cut cell what passes through it, half of what crosses its
                // faces: the bound of THEORY.md 3.2 is on that, and behind a
                // slanted wall the larger face alone is up to twice as much.
                if (G.cap[id] < 1.f) m = G.cap[id] > 0.f ? 0.5f * (fabsf(G.U[d][id]) + fabsf(G.U[d][id + l.s[d]])) / G.cap[id] : 0.f;
            } else {
                af = cc[d] > 0 ? 0.5f * (G.a[0][id - l.s[d]] + G.a[0][id]) : 0.f;
                if (af > MIXED_EPS && af < 0.5f) G.q[0][d][id] = G.U[d][id] + lent(af, cc, d, id);
            }
            s[d] = m * G.rh[d];
            most = v > most ? v : most;
            if (!(v < 1e30f)) most = 1e30f; // a NaN too
        }
        sum = add3(s[0], s[1], s[2]);
        if (!(sum < 1e30f)) sum = 1e30f;
        if (G.sealed) G.p[id] -= (float)G.ctl->p_level; // for the next step
        if constexpr (SHAPED) if (G.cap[id] == 0.f) G.p[id] = 0.f; // or it would drift
        left = add3(dv[0], dv[1], dv[2]);
        if constexpr (CLOSED) {
            left -= G.phi[id];
            all = llrint((double)G.phi[id] * 1099511627776.0);
        }
        left *= left;
        if (G.heat) power = powerOf(id, cc);
    }
    const float a = blockReduce(sum, sm, Max());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId()] = a;
    __syncthreads();
    const float b = blockReduce(most, sm, Max());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId() + gridDim.x * gridDim.y * gridDim.z] = b;
    __syncthreads();
    const double q = blockReduce(left, space, Add());
    if (threadIdx.x + threadIdx.y == 0) G.part[blockId() + 2 * gridDim.x * gridDim.y * gridDim.z] = q;
    if (!G.heat) return;
    __syncthreads();
    if constexpr (CLOSED) {
        long long v[2] = {power, all};
        blockReduceAll(v, 2, 2, (long long *)space);
#ifdef OFGPU_CPU
        const int w = laneId();
        WITH_SUMS(w, 0, 2) G.ipart[blockId() + w * gridDim.x * gridDim.y * gridDim.z] = SUM_OF(v, w);
#else
        if (threadIdx.y == 0 && threadIdx.x < 2) G.ipart[blockId() + threadIdx.x * gridDim.x * gridDim.y * gridDim.z] = v[0];
#endif
        return;
    }
    const long long w = blockReduce(power, (long long *)space, Add());
    if (threadIdx.x + threadIdx.y == 0) G.ipart[blockId()] = w;
}

// ==========================================================================
//  Transport (THEORY.md 3): the liquid's flux through the d faces, then the
//  fraction and the three momenta
// ==========================================================================

// Liquid in the volume w that leaves cell `from` through a face of the opening
// `open`, where that cell or the one beyond is the wall's: what of the slab as
// thick as w asks lies below the surface's plane, moved by what the face's
// share differs from the same cell's view of it, so that a slow flux carries
// the share that the force counts with. Held inside what the cell has for this
// face, liquid and gas.
FN float fromWallCell(int src, int from, int to, float al, const float n[3], int d, bool hi, float w, float has, float gas, float open) {
    const int slot = G.slot[from];
    const float x = fminf(fmaxf(w / open, 1e-3f), 1.f);
    float s, thin;
    if (slot >= 0) {
        const Plane p = planeAt(src, slot);
        // The columns are not exact: a cell that empties, or fills, through
        // this face must do so to the last of it, or it leaves a film. In a
        // thinner slab they are too few to tell.
        if (isPlane(p) && x > 0.02f && x < 1.f && hasWall(G.wall[slot])) {
            const float rest = shareOfSlab(G.wall[slot], p, d, !hi, 1.f - x);
            if (rest == 0.f || rest == 1.f) return fmaxf(0.f, rest == 0.f ? fminf(has, w) : w - gas);
        }
        s = isPlane(p) ? shareOfSlab(G.wall[slot], p, d, hi, x) : -1.f;
        thin = s >= 0.f ? shareOfSlab(G.wall[slot], p, d, hi, 1e-3f) : -1.f;
    } else {
        s = slabVolume(n, al, d, hi, x) / x;
        thin = slabVolume(n, al, d, hi, 1e-3f) * 1e3f;
    }
    if (s < 0.f) s = al; // the slab is too thin a part of the tank to see
    else if (thin >= 0.f) s = fminf(fmaxf(s + (hi ? wetShare(src, d, from, to, thin, from, thin) : wetShare(src, d, to, from, thin, from, thin)) - thin, 0.f), 1.f);
    return fmaxf(fminf(w * s, fminf(has, w)), fmaxf(0.f, w - gas));
}

extern "C" __global__ void cutFlux(int d, int src) {
    const Level &l = G.L[0];
    if (threadId() == 0) G.ctl->busy = 0; // for the kernels after this sweep
    if (threadId() >= 2 * G.cuts) return;
    cutFaces(threadId() % G.cuts, threadId() >= G.cuts, d, [&](int id, int P, int N) {
        const float lam = G.U[d][id] * (G.ctl->lam * G.rh[d]), w = fabsf(lam);
        const bool hi = lam > 0.f; // the donor's high face
        const int from = hi ? P : N;
        if (lam == 0.f || from < 0) return;
        const int k = from / l.s[2], j = (from - k * l.s[2]) / l.s[1];
        const float al = liquid(src)[from];
        if (!isMixed(al)) return;
        const int cc[3] = {from - k * l.s[2] - j * l.s[1], j, k}, back = hi ? from - l.s[d] : from + l.s[d];
        const float other = G.U[d][hi ? from : from + l.s[d]] * (G.ctl->lam * G.rh[d]), out = fmaxf(hi ? -other : other, 0.f);
        // Where fluid leaves by the other face too: if that is found here as
        // well, each may take of the liquid and of the gas its part of the
        // volume that leaves; if it is `liquidFlux`'s, what that leaves.
        const bool plain = out > 0.f && !isCut(from) && !(cc[d] != (hi ? 0 : l.n[d] - 1) && isCut(back));
        float n[3] = {0.f, 1.f, 0.f}, has = al * G.cap[from], gas = (1.f - al) * G.cap[from];
        if (G.slot[from] < 0 || plain) planeNormal(frac(G.a[src]), cc[0], j, k, n);
        if (plain) {
            const float took = slabVolume(n, al, d, !hi, out);
            has = fmaxf(has - took, 0.f);
            gas = fmaxf(gas - (out - took), 0.f);
        } else {
            has *= w / (w + out);
            gas *= w / (w + out);
        }
        G.F[id] = fromWallCell(src, from, hi ? N : P, al, n, d, hi, w, has, gas, G.open[d][id]);
    });
}

extern "C" __global__ void liquidFlux(int d, int src, int first) {
    CELL
    const Level &l = G.L[0];
    int cc[3] = {i, j, k};
    for (int o = 0; o < 3; o++) if (cc[o] >= l.n[o] + (o == d)) return;
    const int id = i + l.s[1] * j + l.s[2] * k, at = cc[d];
    const float *__restrict__ a = G.a[src];
    if (first && cc[d] < l.n[d]) {
        G.c[id] = liquid(src)[id] >= 0.5f;
        // In a closed tank two bits more, so that a sweep reads what is asked of
        // the divergence in the few cells alone where it has to know it.
        if constexpr (CLOSED) G.c[id] |= (G.c[id] && G.phi[id] != 0.f ? 2 : 0) | (G.src[id] != 0.f ? 4 : 0);
    }
    // The same product, rounded alike, as in `transport`: the gas that crosses
    // the face of a full cell is then 0 and not a rounding error, which would
    // fall on one side of 1 more often than on the other and lose liquid.
    const float lam = G.U[d][id] * (G.ctl->lam * G.rh[d]);
    float F = 0.f;
    if (lam != 0.f) {
        const bool hi = lam > 0.f; // the donor's high face
        if (hi) cc[d]--;
        if (cc[d] >= 0 && cc[d] < l.n[d]) {
            const int from = hi ? id - l.s[d] : id;
            const float al = liquid(src)[from], w = fabsf(lam);
            if (al >= 1.f - MIXED_EPS) F = w;
            else if (SHAPED && al > MIXED_EPS && ((at > 0 && isCut(id - l.s[d])) || (at < l.n[d] && isCut(id)))) F = G.F[id]; // cutFlux's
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
    if (F != 0.f && ((at == 0 && G.side[2 * d] == OPEN) || (at == l.n[d] && G.side[2 * d + 1] == OPEN)))
        atomicAdd((unsigned long long *)&G.ctl->sums[7], (unsigned long long)llrint(fabs((double)F) * 1099511627776.0));
}

// One sweep; with HEAT the phases' temperatures go along with their volumes.
template <bool HEAT, bool far> FN void sweep(int i, int j, int k, int d, int src, int first, int last, int shut = 0) {
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, cc[3] = {i, j, k};
    if (i > l.n[0] || j > l.n[1] || k > (G.three ? l.n[2] : 0)) return;
    const int id = i + l.s[1] * j + l.s[2] * k, sd = l.s[d], n = l.n[d];
    const float *__restrict__ a = liquid(src), *__restrict__ F = G.F, *__restrict__ U = G.U[d];
    const unsigned char *__restrict__ whole = G.c;
    const float lam = G.ctl->lam * G.rh[d];
    const bool back = last && G.ctl->pairs == 1; // the step's last sweep: what was lent comes back
    struct Next { float a, added; }; // the fraction after this sweep, and the mass its dilatation adds
    // The divergence asked for is the gas's also where the liquid takes the
    // dilatation: `asked`; the vapour made in the cell is part of it.
    auto asked = [&](int c) { return G.phi[c] * (G.ctl->lam / (float)nd); };
    auto vapour = [&](int c) { return whole[c] & 4 ? vapourMade(c) * (G.ctl->lam / (float)nd) : 0.f; };
    auto after = [&](int c) {
        const float Fl = F[c], Fh = F[c + sd], ul = U[c] * lam, uh = U[c + sd] * lam;
        if constexpr (!far) {
            // Near a wall all is read before the first question is asked: a
            // row of cells there gives every answer, and waits for each load.
            const float v = G.cap[c], ac = a[c];
            const bool w = CLOSED ? whole[c] & 1 : whole[c];
            if (v == 0.f) return Next{0.f, 0.f};
            const float part = over(w ? (uh - Fh) - (ul - Fl) : Fh - Fl, v);
            if constexpr (CLOSED) if (whole[c] & 2) if (const float m = asked(c); m != 0.f) return Next{1.f - ((1.f - ac) - (part - over(m, v))), ((uh - ul) - m) * G.rho1 + m * G.rho2};
            return Next{w ? 1.f - ((1.f - ac) - part) : ac - part, (uh - ul) * (w ? G.rho1 : G.rho2)};
        }
        if (!(CLOSED ? whole[c] & 1 : whole[c])) return Next{a[c] - (Fh - Fl), (uh - ul) * G.rho2};
        if constexpr (CLOSED) if (whole[c] & 2) if (const float m = asked(c); m != 0.f) return Next{1.f - ((1.f - a[c]) - (((uh - Fh) - (ul - Fl)) - m)), ((uh - ul) - m) * G.rho1 + m * G.rho2};
        return Next{1.f - ((1.f - a[c]) - ((uh - Fh) - (ul - Fl))), (uh - ul) * G.rho1};
    };
    const bool cell = i < l.n[0] && j < l.n[1] && k < l.n[2];
    const Next own = cell ? after(id) : Next{0.f, 0.f};
    const float an = own.a;
    if constexpr (SHAPED) {
        if (cell) {
            G.real[1 - src][id] = an;
            if (far || G.slot[id] < 0) G.a[1 - src][id] = an; // the wall's: continueSurface
        }
    } else if (cell) G.a[1 - src][id] = an;
    if (HEAT && cell && (far || capAt(id) > 0.f)) {
        const int big = (CLOSED ? G.c[id] & 1 : G.c[id]) ? 0 : 1; // the phase that takes the dilatation
        if (first) G.th0[id] = G.th[src][big][id];
        const float ul = U[id] * lam, uh = U[id + sd] * lam;
        float made = 0.f, fresh = 0.f; // what condenses goes as it is
        if constexpr (CLOSED) { made = vapour(id); fresh = fmaxf(made, 0.f); }
        for (int ph = 0; ph < 2; ph++) {
            const float v1 = share(ph, an) * (far ? 1.f : capAt(id)), fl = ph ? ul - F[id] : F[id], fh = ph ? uh - F[id + sd] : F[id + sd];
            if (v1 <= 1e-7f && fl == 0.f && fh == 0.f) continue; // none of it here
            const float *__restrict__ th = G.th[src][ph];
            for (int m = 0; m < 2; m++) { // out through an open side
                const float f = m ? fh : fl;
                if (cc[d] != (m ? n - 1 : 0) || G.side[2 * d + m] != OPEN || f == 0.f) continue;
                const float q = carried(th, a, ph, m ? id : id - sd, m ? cc[d] : -1, n, sd, d, f);
                bookOut(ph, (m ? 1.0 : -1.0) * f * q);
            }
            if constexpr (CLOSED) {
                const float dil = (ph == big ? (uh - ul) - made : 0.f) + (ph ? made - fresh : 0.f);
                G.th[1 - src][ph][id] = sweptHeat(th, a, ph, id, cc[d], n, sd, d, fl, fh, v1, dil, ph == big ? G.th0[id] : th[id], ph ? fresh : 0.f);
            } else
            G.th[1 - src][ph][id] = sweptHeat(th, a, ph, id, cc[d], n, sd, d, fl, fh, v1, ph == big ? uh - ul : 0.f,
                                               ph == big ? G.th0[id] : th[id]);
        }
    }
    for (int e = 0; e < nd; e++) {
        bool in = true;
        for (int o = 0; o < 3; o++) if (o != e && cc[o] >= l.n[o]) in = false;
        if (!in) continue;
        const int se = l.s[e], at = cc[e], ne = l.n[e];
        const float *__restrict__ q = G.q[src][e];
        const int x = cc[d], top = e == d ? n : n - 1;
        [[maybe_unused]] float held[5]; // the velocities -2..2 places along d
        if constexpr (!far) for (int o = -2; o <= 2; o++) held[o + 2] = q[x + o >= 0 && x + o <= top ? id + o * sd : id];
        if ((at == 0 && G.side[2 * e] == WALL) || (at == ne && G.side[2 * e + 1] == WALL) || (!far && openAt(e, id) == 0.f)) {
            G.q[1 - src][e][id] = 0.f;
            if (back) midKick(e)[id] = 0.f;
            continue;
        }
        const int P = at > 0 ? id - se : id, N = at < ne ? id : id - se;
        const Next nN = N == id ? own : after(N), nP = P == id ? own : after(P);
        const float aN = nN.a, aP = nP.a;
        // the mass of the face's volume, a cell's being 1
        float rho;
        if constexpr (SHAPED) rho = 0.5f * ((far ? 1.f : G.cap[P]) * cellRho(aP) + (far ? 1.f : G.cap[N]) * cellRho(aN));
        else rho = cellRho(0.5f * (aP + aN));
        float ml = 0.f, mh = 0.f;
        if (e == d) {
            if (at > 0) ml = 0.5f * (massFlux(F, U, id - sd, lam) + massFlux(F, U, id, lam));
            if (at < ne) mh = 0.5f * (massFlux(F, U, id, lam) + massFlux(F, U, id + sd, lam));
        } else {
            ml = 0.5f * (massFlux(F, U, P, lam) + massFlux(F, U, N, lam));
            mh = 0.5f * (massFlux(F, U, P + sd, lam) + massFlux(F, U, N + sd, lam));
        }
        auto val = [&](int o) { // the velocity o places along d; beyond a wall it turns round
            const int y = x + o;
            if constexpr (!far) {
                // A closed face has no velocity along the wall to give: the
                // one next to it goes on.
                if (e != d && y >= 0 && y <= top) {
                    const int s = o > 0 ? 1 : -1;
                    if (shut >> bitOf(e, d, s) & 1) return held[2];
                    return shut >> bitOf(e, d, o) & 1 ? held[2 + s] : held[2 + o];
                }
            }
            if (y >= 0 && y <= top) return far ? q[id + o * sd] : held[2 + o];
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
        // The mass added has the mean of the velocities before and after the
        // sweep: second order, where the first alone feeds a vortex (THEORY.md 3.3).
        float v1 = v0 - r / (rho - 0.25f * (nP.added + nN.added));
        if (back) {
            const bool inner = at > 0 && at < ne;
            if (inner) v1 -= lent(far ? 0.5f * (aP + aN) : ofFace(aP, aN, P, N), cc, e, id);
            if (G.mot.kind) {
                const float w = halfStep(e)[id];
                if constexpr (SHAPED) { // through the face
                    const float o = far ? 1.f : G.open[e][id];
                    midKick(e)[id] = w == NOT_LIQUID ? v1 * o : 0.5f * (G.U[e][id] + v1 * o) + w * o;
                } else midKick(e)[id] = w == NOT_LIQUID ? v1 : 0.5f * (G.U[e][id] + v1) + w;
            }
        }
        G.q[1 - src][e][id] = v1;
    }
}

extern "C" __global__ void transport(int d, int src, int last) {
    CELL
    if constexpr (SHAPED) if (!isClear(d, placeOf(i, j, k))) return; // transportNear's
    sweep<false, true>(i, j, k, d, src, 0, last);
}
extern "C" __global__ void transportHeat(int d, int src, int first, int last) {
    CELL
    if constexpr (SHAPED) if (!isClear(d, placeOf(i, j, k))) return;
    sweep<true, true>(i, j, k, d, src, first, last);
}
extern "C" __global__ void transportNear(int d, int src, int last) {
    const int m = nearEntry(d);
    if (m < 0) return;
    NEAR_CELL(m)
    sweep<false, false>(i, j, k, d, src, 0, last, G.near[2 * m + 1]);
}
extern "C" __global__ void transportHeatNear(int d, int src, int first, int last) {
    const int m = nearEntry(d);
    if (m < 0) return;
    NEAR_CELL(m)
    sweep<true, false>(i, j, k, d, src, first, last, G.near[2 * m + 1]);
}

// Heat through the wall of a tank that is not its box, over the step
// (THEORY.md 12.3): a wall of a stated T conducts over half the depth of what
// the cell holds, by the exponential of its rate, so that no step is too long.
extern "C" __global__ void wallHeat() {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= G.walls || G.wall[slot].layer || !(G.wall[slot].area > 0.f)) return;
    const Wall &w = G.wall[slot];
    const float dt = (float)G.ctl->dt, cap = G.cap[w.id];
    for (int ph = 0; ph < 2; ph++) {
        const float s = share(ph, G.real[0][w.id]) * cap;
        if (s <= 1e-7f) continue;
        float &t = G.th[0][ph][w.id];
        const float deep = fminf(0.5f * cap / w.area, 0.5f * G.hmin);
        const float gain = G.wbc == 1 ? (t - wallT(ph, G.wval[ph])) * expm1f(-kdOf(ph) * dt * w.area / (cap * deep)) : wallFlux(ph, G.wval[ph]) * dt * w.area / cap;
        t += gain;
        bookOut(ph, -(double)gain * s);
    }
}

// Heat between a wall with a history and the fluid beside it, over the step
// (THEORY.md 16): the wall's temperature and both phases' modes together, so
// that what one gives the other gets. `skinGive` puts it into the cells.
template <bool BOIL> FN void skinStep(long long *sm) {
    const int m = blockIdx.x * BX * BY + threadIdx.x + BX * threadIdx.y;
    long long v[SKIN_SUMS] = {};
    if (m < G.skins) {
        Skin &s = G.skin[m];
        const Outside &o = G.outside[s.patch];
        const Level &l = G.L[0];
        const int d = s.dir >> 1, two = s.inner >= 0 ? 2 : 1, at[2] = {s.id, s.inner}, in = at[two - 1];
        const float dt = (float)G.ctl->dt, h = G.h[d], *__restrict__ a = liquid(0);
        const float wet = wetShare(s, a[s.id]);
        const bool first = s.wet < 0.f;
        float y[2][MODES], lift[2][MODES], part[2], face[2], mean[2], depth[2], hold[2], fresh[2] = {0.f, 0.f};
        Rise rise[2] = {};
        for (int ph = 0; ph < 2; ph++) {
            face[ph] = ph ? 1.f - wet : wet;
            part[ph] = mean[ph] = hold[ph] = 0.f;
            for (int q = 0; q < two; q++) {
                const float w = shareIn(ph, a, at[q]) * capAt(at[q]);
                part[ph] += w;
                mean[ph] += w * G.th[0][ph][at[q]];
            }
            // One phase alone on the face has all that the cells hold of it.
            if (part[ph] > 1e-6f) mean[ph] /= part[ph]; else face[ph] = 0.f;
        }
        if (isnan(s.t)) // it starts with the fluid's temperature
            s.t = s.t0 = (face[0] * mean[0] + face[1] * mean[1]) / fmaxf(face[0] + face[1], 1e-6f);
        for (int ph = 0; ph < 2; ph++) {
            if (!(face[ph] > 1e-4f)) {
                for (int n = 0; n < MODES; n++) y[ph][n] = lift[ph][n] = 0.f;
                continue;
            }
            // The fluid's volume on a unit of its share of the wall, m.
            const float all = part[ph] / s.area, L = fminf(fmaxf(all / face[ph], 0.1f * h), 1.5f * h), kd = kdOf(ph);
            const float gap = wallT(ph, s.t) - mean[ph];
            depth[ph] = fminf(L * face[ph], all);
            hold[ph] = G.kappa[ph] / kd * depth[ph];
            if (!o.layer) { // by the cells: over half the depth
                const float e = -expm1f(-2.f * kd * dt / (L * L));
                rise[ph] = {gap * e, 0.5f * e};
                for (int n = 0; n < MODES; n++) y[ph][n] = lift[ph][n] = 0.f;
                continue;
            }
            const float had = first ? 0.f : fminf(ph ? 1.f - s.wet : s.wet, face[ph]) / face[ph];
            float off = -gap;
            if (had > 0.f) {
                for (int n = 0; n < MODES; n++) y[ph][n] = s.y[ph][n];
                // What the next cell conducted goes in at the far side...
                if (s.next >= 0) {
                    float b = fminf(shareIn(ph, a, in), shareIn(ph, a, s.next));
                    if constexpr (SHAPED) b *= G.open[d][s.dir & 1 ? in : s.next];
                    const float f = kd * dt * G.rh[d] * G.rh[d] * b * (G.th[0][ph][s.next] - G.th[0][ph][in]) / part[ph];
                    for (int n = 0; n < FIRST; n++) y[ph][n] -= G.mode_far[n] * f;
                }
                for (int n = 0; n < MODES; n++) off += G.mode_share[n] * y[ph][n];
            }
            // ... and all else that moved the cells' mean moved all of the slab
            // alike. Where the wall was just covered it is new to the fluid.
            for (int n = 0; n < MODES; n++) y[ph][n] = had > 0.f ? had * (y[ph][n] - off / (1.f - G.modes_rest)) + (1.f - had) * gap : gap;
            fresh[ph] = (1.f - had) * gap * G.modes_rest;
            rise[ph] = slabRise(y[ph], lift[ph], kd * dt / (L * L));
        }
        // The wall over the step: C dT = what comes from outside less what the
        // fluid takes. The outside sees the mean of an exponential.
        float dw = 0.f;
        const float gives = hold[0] * (rise[0].by + fresh[0]) + hold[1] * (rise[1].by + fresh[1]);
        const float per = hold[0] * rise[0].per + hold[1] * rise[1].per;
        if (o.kind == 1) dw = (o.q * dt - gives) / (o.cap + per);
        if (o.kind == 2) {
            const float r = o.h * dt, x = o.cap > 0.f ? r / o.cap : 1e9f;
            const float w = x < 1e-2f ? 0.5f + x / 12.f : -1.f / expm1f(-x) - 1.f / x;
            dw = (r * (o.t - s.t) - gives) / (o.cap + per + r * w);
        }
        const float J = s.area * G.cell_volume;
        double sum = 0.0;
        // Boiling: more than the layer conducts, or in its place (THEORY.md 17).
        bool film = false, boiled = false;
        float into = 0.f; // K, the rise of the liquid's slab in its place
        if constexpr (BOIL) {
            Steam &steam = G.steam[m];
            steam.y = 0;
            // T of saturation at the surface is the least there is
            if (hold[0] > 0.f && face[0] > 1e-3f && fmaxf(s.t, s.t + dw) > surfaceT(0)) {
                const float *f = G.ctl->fg, g = sqrtf(add3(f[0] * f[0], f[1] * f[1], f[2] * f[2]));
                const float p = CLOSED ? (float)G.ctl->gas.p : G.p_gas, high = wayUp(s.id, s.dir, steam.to, steam.out);
                const Curve c = curveAt(p + G.rho1 * g * high, g);
                const Trade q = {hold[0] * (rise[0].by + fresh[0]) / dt, 2.f * hold[0] * rise[0].per / dt,
                                 hold[1] * (rise[1].by + fresh[1]) / dt, 2.f * hold[1] * rise[1].per / dt, face[0]};
                float by = dw, E = 0.f;
                boiled = boilStep(c, q, o, s.t, dt, by, E, film);
                if (boiled) {
                    dw = by;
                    // The cells beside it first come to saturation at their
                    // depth; the rest is vapour.
                    const float K = G.kappa[0] / kdOf(0), cold = K * (part[0] / s.area) * fmaxf(c.sat - mean[0], 0.f), warms = fminf(E, cold);
                    into = warms / hold[0];
                    steam.y = fixed50((E - warms) / K * s.area * volOf(0));
                    v[SKIN_BOILED] = steam.y;
                    sum += (double)(E - warms) * J;
                }
            }
        }
        for (int ph = 0; ph < 2; ph++) {
            if (!(hold[ph] > 0.f)) continue;
            const float up = BOIL && boiled && !ph ? into : rise[ph].by + fresh[ph] + dw * rise[ph].per;
            sum += (double)(hold[ph] * up) * J;
            // The mean of the cells rises by less where the slab is not all of it.
            const float t = up * (depth[ph] * s.area / part[ph]);
            for (int q = 0; q < two; q++) atomicAdd((unsigned long long *)G.gain[ph] + at[q], (unsigned long long)fixed44(t * (shareIn(ph, a, at[q]) * capAt(at[q]))));
            // Under a film of vapour the liquid is as if it had never touched it.
            const bool off = BOIL && film && !ph;
            for (int n = 0; n < MODES; n++) s.y[ph][n] = off ? 0.f : y[ph][n] + dw * lift[ph][n];
        }
        s.t += dw;
        s.wet = wet;
        v[s.patch] = llrint(sum * 1099511627776.0);                                      // J, 2^-40
        v[SKIN_AREA] = llrintf(J * 1073741824.f);                                       // m2, 2^-30
        v[SKIN_T] = llrint((double)J * s.t * 1073741824.0);                             // m2 K, 2^-30
        v[SKIN_HELD] = llrint((double)J * o.cap * (double)(s.t - s.t0) * 1073741824.0); // J, 2^-30
    }
    blockReduceAll(v, SKIN_SUMS, SKIN_SUMS, sm);
    const int id = threadIdx.x + BX * threadIdx.y;
    WITH_SUMS(id, 0, SKIN_SUMS) if (SUM_OF(v, id)) atomicAdd((unsigned long long *)G.ctl->skin + id, (unsigned long long)SUM_OF(v, id));
}

extern "C" __global__ void skinHeat() {
    __shared__ long long sm[SKIN_SUMS * BX * BY / 32];
    skinStep<false>(sm);
}
extern "C" __global__ void skinBoil() {
    __shared__ long long sm[SKIN_SUMS * BX * BY / 32];
    skinStep<true>(sm);
}
// The bubbles are at the surface within the step: the liquid they were comes off
// there, with what evaporates (THEORY.md 17.3). After `surfaceAge`, which clears
// what the step before made.
extern "C" __global__ void steamRises() {
    const int m = threadId();
    if (m >= G.skins || !G.steam[m].y) return;
    const Steam &s = G.steam[m];
    atomicAdd((unsigned long long *)G.owed[1] + s.to, (unsigned long long)s.y);
    wake(s.to);
    if constexpr (CLOSED) {
        atomicAdd((unsigned long long *)G.made + s.out, (unsigned long long)s.y);
        wake(s.out);
    }
}

// Each cell once. What an f32 temperature is too coarse to take stays for the
// next step, so that a small flux is not lost.
extern "C" __global__ void skinGive() {
    const int m = threadId();
    if (m >= G.skin_cells) return;
    const int id = G.skin_cell[m];
    for (int ph = 0; ph < 2; ph++) {
        long long &g = G.gain[ph][id];
        const float v = share(ph, liquid(0)[id]) * capAt(id);
        if (!g || !(v > 1e-7f)) continue;
        float &t = G.th[0][ph][id];
        const float to = t + (float)((double)g / 17592186044416.0 / v);
        const double q = (double)(to - t) * v;
        t = to;
        g -= llrint(q * 17592186044416.0);
        if (q != 0.0) bookOut(ph, -q);
    }
}

extern "C" __global__ void pairEnd() { setCond(C_PAIR, --G.ctl->pairs > 0); }

// ==========================================================================
//  Phase change (THEORY.md 9): once a step, after the transport
// ==========================================================================

// The normal of a surface that lies on the faces of a whole cell, between it
// and clean gas, and its area in 1/m; false if the cell has no such face.
FN bool faceSurface(const float *a, const int cc[3], int id, float n[3], float &A) {
    const Level &l = G.L[0];
    float u[3], len = 0.f;
    bool any = false;
    for (int d = 0; d < 3; d++) {
        bool lo = cc[d] > 0 && a[id - l.s[d]] <= MIXED_EPS, hi = cc[d] < l.n[d] - 1 && a[id + l.s[d]] <= MIXED_EPS;
        if constexpr (SHAPED) { lo = lo && G.open[d][id] > 0.f; hi = hi && G.open[d][id + l.s[d]] > 0.f; }
        n[d] = (float)hi - (float)lo;
        any |= n[d] != 0.f;
        u[d] = n[d] * G.rh[d];
        if constexpr (SHAPED) if (n[d] != 0.f) u[d] *= G.open[d][n[d] > 0.f ? id + l.s[d] : id];
        len += u[d] * u[d];
    }
    A = sqrtf(len); // the plane that joins the faces' far edges
    return any;
}

// The most, or the least, liquid in the open cells around one.
FN float besideOpen(const int cc[3], int id, bool most) {
    const Level &l = G.L[0];
    float v = most ? 0.f : 1.f;
    for (int c = -1; c <= 1; c++)
        for (int b = -1; b <= 1; b++)
            for (int a = -1; a <= 1; a++) {
                const int x[3] = {cc[0] + a, cc[1] + b, cc[2] + c}, q = id + a + l.s[1] * b + l.s[2] * c;
                if (q == id || x[0] < 0 || x[1] < 0 || x[2] < 0 || x[0] >= l.n[0] || x[1] >= l.n[1] || x[2] >= l.n[2] || capAt(q) == 0.f) continue;
                v = most ? fmaxf(v, liquid(0)[q]) : fminf(v, liquid(0)[q]);
            }
    return v;
}

// The liquid in the next cell along the normal, of what is open of it: the
// fraction carried on into the wall reads a trace of gas along it as a cell
// half empty. Where the wall itself is next, the open cells around decide
// (THEORY.md 12.2).
FN float nextOpen(const int cc[3], int id, int to, bool most) {
    return SHAPED && capAt(to) == 0.f ? besideOpen(cc, id, most) : liquid(0)[to];
}

// Where the surface is in cell (i, j, k): its area, its direction; false
// where there is none worth the name. A trace of the other phase inside a
// phase has a plane but no surface: the next cells along the normal decide.
FN bool surfaceIn(const Frac &f, const int cc[3], int id, float &A, unsigned short &face) {
    const Level &l = G.L[0];
    if (capAt(id) == 0.f) return false;
    const float al = liquid(0)[id];
    if (al <= MIXED_EPS) return false;
    float n[3];
    if (al >= 1.f - MIXED_EPS) {
        if (!faceSurface(liquid(0), cc, id, n, A)) return false;
    } else if (SHAPED && G.slot[id] >= 0) {
        const Plane p = planeAt(0, G.slot[id]);
        if (!isPlane(p)) return false;
        float u = 0.f;
        for (int e = 0; e < 3; e++) { n[e] = p.n[e]; u += sq(n[e] * G.rh[e]); }
        float mid[3];
        A = shadowInside(G.wall[G.slot[id]], p, mid) / fabsf(n[largest(n)]) * sqrtf(u);
    } else {
        planeNormal(f, cc[0], cc[1], cc[2], n);
        float u = 0.f;
        for (int e = 0; e < 3; e++) u += sq(n[e] * G.rh[e]);
        A = cutSlope(fabsf(n[0]), fabsf(n[1]), fabsf(n[2]), cutPlane(fabsf(n[0]), fabsf(n[1]), fabsf(n[2]), al)) * sqrtf(u);
    }
    int d = 0;
    for (int e = 1; e < 3; e++) if (fabsf(n[e]) > fabsf(n[d])) d = e;
    const int sg = n[d] > 0.f ? 1 : -1, s = l.s[d];
    const int out = cc[d] + sg, in = cc[d] - sg;
    if (al < 0.5f) {
        const float b = in < 0 || in >= l.n[d] ? (al > 0.01f ? 1.f : 0.f) : nextOpen(cc, id, id - sg * s, true);
        if (!(b > al && b >= 0.25f)) return false;
    } else {
        const float b = out < 0 || out >= l.n[d] ? (al < 0.99f ? 0.f : 1.f) : nextOpen(cc, id, id + sg * s, false);
        if (!(b < al && b <= 0.75f)) return false;
    }
    float len = 0.f;
    for (int e = 0; e < 3; e++) len += sq(n[e] * G.rh[e]);
    face = packFace(d, sg > 0, fminf(fabsf(n[d]) * G.rh[d] / sqrtf(len), 1.f));
    return A > 0.f;
}

// Does the wall cut a cell, or one that shares a face with it?
FN bool besideWall(const int cc[3], int id) {
    const Level &l = G.L[0];
    auto wall = [](int q) { return capAt(q) == 0.f || isCut(q); };
    if (isCut(id)) return true;
    for (int d = 0; d < 3; d++)
        if ((cc[d] > 0 && wall(id - l.s[d])) || (cc[d] < l.n[d] - 1 && wall(id + l.s[d]))) return true;
    return false;
}

// The mean age of the surface within two cells every way; below 0 without one.
FN float ageAround(const float *__restrict__ T, const float *__restrict__ T2, float &other, const int cc[3], int id) {
    const Level &l = G.L[0];
    float sum = 0.f, all = 0.f, sum2 = 0.f;
    for (int c = -2; c <= 2; c++)
        for (int b = -2; b <= 2; b++)
            for (int a = -2; a <= 2; a++) {
                const int x[3] = {cc[0] + a, cc[1] + b, cc[2] + c}, q = id + a + l.s[1] * b + l.s[2] * c;
                if (x[0] < 0 || x[1] < 0 || x[2] < 0 || x[0] >= l.n[0] || x[1] >= l.n[1] || x[2] >= l.n[2] || capAt(q) == 0.f || T[q] < 0.f) continue;
                sum += T[q];
                if (T2) sum2 += T2[q];
                all += 1.f;
            }
    if (!(all > 0.f)) return -1.f;
    if (T2) other = sum2 / all;
    return sum / all;
}

// The age the surface brings along: the mean of the ages round the point it
// came from, along the surface with the weights of linear interpolation, and
// across it from wherever the old surface was. Along a slanted wall the line
// where the surface ends runs further than that in a step, and the old surface
// is looked for two cells off every way. A surface without one near it is new.
// Where the gas's layer has an age `other` beside the liquid's, it is in the same cells.
FN float broughtAge(const float *__restrict__ T, const float *__restrict__ T2, float &other, const int cc[3], int id, int d, const float u[3], float dt) {
    const Level &l = G.L[0];
    int lo[3], cnt[3];
    float w[3][5];
    for (int e = 0; e < 3; e++) {
        const float y = (float)cc[e] - u[e] * dt * G.rh[e];
        if (e == d) {
            lo[e] = (int)floorf(y + 0.5f) - 2;
            cnt[e] = 5;
            for (int m = 0; m < 5; m++) w[e][m] = fmaxf(0.f, 1.f - fabsf((float)(lo[e] + m) - y) / 2.5f);
        } else {
            lo[e] = (int)floorf(y);
            cnt[e] = l.n[e] > 1 ? 2 : 1;
            const float r = y - (float)lo[e];
            w[e][0] = l.n[e] > 1 ? 1.f - r : 1.f;
            w[e][1] = r;
        }
    }
    auto gather = [&](bool wide) {
        float sum = 0.f, all = 0.f, first = -1.f;
        float sum2 = 0.f, first2 = 0.f;
        for (int c = 0; c < cnt[2]; c++)
            for (int b = 0; b < cnt[1]; b++)
                for (int a = 0; a < cnt[0]; a++) {
                    const int q[3] = {min(max(lo[0] + a, 0), l.n[0] - 1), min(max(lo[1] + b, 0), l.n[1] - 1), min(max(lo[2] + c, 0), l.n[2] - 1)};
                    const int at = q[0] + l.s[1] * q[1] + l.s[2] * q[2];
                    const float t = capAt(at) > 0.f ? T[at] : -1.f; // the solid has none
                    const float g = wide ? 1.f : (w[0][a] * w[1][b]) * w[2][c];
                    if (t < 0.f || !(g > 0.f)) continue;
                    if (T2) {
                        const float u = T2[at];
                        if (first < 0.f) first2 = u;
                        sum2 += g * (u - first2);
                    }
                    if (first < 0.f) first = t;
                    sum += g * (t - first); // a uniform age comes out as it went in
                    all += g;
                }
        if (T2) other = all > 0.f ? fmaxf(first2 + sum2 / all, 0.f) : 0.f;
        return all > 0.f ? first + sum / all : -1.f;
    };
    float t = gather(false);
    if (t < 0.f) t = gather(true);
    if constexpr (SHAPED) if (t < 0.f && besideWall(cc, id)) t = ageAround(T, T2, other, cc, id);
    return fmaxf(t, 0.f);
}

// Liquid owed by a cell that has none left (or no room for more) goes to the
// neighbour with most (least) liquid, in equal parts to equal ones.
FN void passOn(const Frac &f, const int cc[3], int id, long long owed) {
    const Level &l = G.L[0];
    const int ph = owed > 0 ? 0 : 1; // the phase that is to give way
    if (capAt(id) == 0.f || share(ph, liquid(0)[id]) > MIXED_EPS) return;
    float most = 1e-3f;
    int to[6], n = 0;
    for (int e = 0; e < 3; e++)
        for (int s = -1; s <= 1; s += 2) {
            if (cc[e] + s < 0 || cc[e] + s >= l.n[e]) continue;
            if (openAt(e, s > 0 ? id + l.s[e] : id) == 0.f) continue;
            const float v = share(ph, liquid(0)[id + s * l.s[e]]);
            if (v < most) continue;
            if (v > most) n = 0;
            most = v;
            to[n++] = id + s * l.s[e];
        }
    if (!n) return;
    const long long part = owed / n;
    for (int m = 0; m < n; m++) { atomicAdd((unsigned long long *)G.owed[1] + to[m], (unsigned long long)part); wake(to[m]); }
    G.owed[0][id] = owed - part * n;
}

// From the column's mean the law takes the liquid far below to be mean /
// layerMean from saturation. In a wave the transport spreads the layer over
// more cells than the column has, which so looks too warm. No liquid far below
// is further from saturation than the furthest cell met on the way down past
// the layer, so the share is cut to what that allows (THEORY.md 9.3).
FN float asFarAllows(const Column &c, int ph, int id, int x, int d, int sg, float r) {
    if (!(c.V > 0.f) || !(c.S > 0.f)) return 1.f;
    const Level &l = G.L[0];
    const float *__restrict__ th = G.th[0][ph], *__restrict__ a = liquid(0);
    const int in = ph ? sg : -sg;
    float H = 0.f, far = 0.f;
    int q = id;
    column(a, ph, id, x, d, sg, [&](int m, float s) { H += s * aboveSurface(ph, th[m]); far = fmaxf(far, fabsf(aboveSurface(ph, th[m]))); q = m; });
    float z = c.V * fmaxf(c.P, 1.f) / c.S; // the column's depth, as in layerShare
    const float mean = fabsf(H) / c.V, most = mean / layerMean(z, kdOf(ph), r);
    const float step = G.h[d] * faceCos(G.face[id]), past = 8.f * sqrtf(kdOf(ph)) * r; // erf(4) is 1
    int y = x + (q - id) / l.s[d];
    // Two cells at least: the first may hold some of what was spread.
    for (int m = 0; m < 2 || z < past; m++, z += step) {
        q += in * l.s[d];
        y += in;
        if (m == 12 || y < 0 || y >= l.n[d] || capAt(q) == 0.f || share(ph, a[q]) < 1.f - MIXED_EPS) return 1.f; // nothing to judge by
        far = fmaxf(far, fabsf(aboveSurface(ph, th[q])));
    }
    return most > far ? far / most : 1.f;
}

// The square root of the age of a phase's layer, the mean over the step. In a
// closed tank, and where waves mix the liquid, the gas has its own, in the
// liquid's fluxes, free by then.
FN float *rootOf(int ph) { return ph && twoAges() ? G.F : G.phi; }

extern "C" __global__ void surfaceAge() {
    CELL
    const Level &l = G.L[0];
    const Frac f = frac(G.a[0]);
    const int id = i + l.s[1] * j + l.s[2] * k, cc[3] = {i, j, k};
    float A = 0.f;
    unsigned short face = 0;
    const bool here = INSIDE(l), is = here && surfaceIn(f, cc, id, A, face);
    // Nothing now and nothing before: the block is as it was.
    if (!__syncthreads_or(is) && !blockAwake()) return;
    if (!here) return;
    if constexpr (CLOSED) if (G.made[id]) G.made[id] = 0; // of the step before
    const long long owed = G.owed[0][id];
    if (owed) passOn(f, cc, id, owed);
    if (!is) {
        G.area[id] = 0.f;
        G.tau[1][id] = -1.f;
        if (twoAges()) G.age[1][id] = -1.f;
        return;
    }
    wake(id);
    const int d = faceDir(face), sg = faceSign(face);
    const float dt = (float)G.ctl->dt;
    const int in = cc[d] - sg, q = liquid(0)[id] >= 0.5f || in < 0 || in >= l.n[d] || capAt(id - sg * l.s[d]) == 0.f ? id : id - sg * l.s[d];
    const float u[3] = {cellU(0, q), cellU(1, q), cellU(2, q)};
    G.area[id] = A;
    G.face[id] = face;
    // Breaking renews every piece of the surface alike. The strain of the
    // resolved flow is left out: a wave's comes to nothing, and what the mesh
    // shows of it does not (THEORY.md 9.4).
    float gas = 0.f;
    const float b = G.ctl->b_break, t0 = broughtAge(G.tau[0], G.age[0], gas, cc, id, d, u, dt) * G.ctl->too_old, t1 = agedBy(t0, b, dt * mixOf(0));
    G.tau[1][id] = t1;
    G.phi[id] = b > 0.f ? meanRoot(t0, t1, b, dt) : 0.5f * (sqrtf(t0) + sqrtf(t1)); // free since the predictor
    if constexpr (CLOSED) { // `ageLayer` goes on from here
        G.tau[1][id] = t0;
        gas *= G.ctl->too_old;
        G.age[1][id] = gas;
        G.F[id] = sqrtf(gas); // for layerStart, with a step of 0
    } else if (twoAges()) {
        G.age[1][id] = agedBy(gas, b, dt);
        G.F[id] = b > 0.f ? meanRoot(gas, G.age[1][id], b, dt) : 0.5f * (sqrtf(gas) + sqrtf(G.age[1][id]));
    }
}

// The surface's temperature follows the pressure. What the layer lacks of heat
// goes as dT sqrt(tau), dT from the surface to far below it, and a surface that
// changes its temperature takes no heat by that: the age changes instead, by
// (dT before / dT after)^2, d tau/dt = 1 - 2 b tau - 2 tau (d dT/dt)/dT
// (THEORY.md 14.3). Where dT changes its sign a new layer begins, of age 0; what
// the old one lacked is in the cells and stays there.
//
// dT is read far below, where the layer has ended or twelve cells further. The
// mean of the column is no substitute: it keeps the heat of the layers before
// and crosses the surface's temperature at another time than the liquid does.
constexpr float OLDEST = 1e10f; // s
FN float movedAge(const Column &c, int q, int ph, int id, const int cc[3], float t0) { // the column's last cell is q
    const float moved = G.ctl->gas.moved[ph];
    if (moved == 0.f || !(t0 > 0.f)) return t0;
    const Level &l = G.L[0];
    const unsigned short face = G.face[id];
    const int d = faceDir(face), sg = faceSign(face), in = ph ? sg : -sg;
    const float *__restrict__ a = liquid(0);
    if (!(c.V > 0.f) || !(c.S > 0.f)) return t0;
    const float step = G.h[d] * faceCos(face), past = 8.f * sqrtf(kdOf(ph) * t0); // erf(4) is 1
    float z = c.V * fmaxf(c.P, 1.f) / c.S;
    int y = cc[d] + (q - id) / l.s[d];
    for (int m = 0; m < 2 || (z < past && m < 12); m++, z += step) { // as asFarAllows
        const int o = q + in * l.s[d];
        y += in;
        if (y < 0 || y >= l.n[d] || capAt(o) == 0.f || share(ph, a[o]) < 1.f - MIXED_EPS) break;
        q = o;
    }
    // A film, a drop or a corner that no whole cell lies behind has no liquid
    // far below and so no dT. Condensed at saturation it would have next to none,
    // and an age of 0 or without end for the pieces beside it to take over.
    if (share(ph, a[q]) < 1.f - MIXED_EPS) return t0;
    const float is = aboveSurface(ph, G.th[0][ph][q]), was = is + moved;
    if (!(was * is > 0.f)) return 0.f;
    return fminf(t0 * sq(was / is), OLDEST);
}
// The age of a phase's layer after the step, and its root: what surfaceAge
// leaves to be done once the columns are known.
FN void ageLayer(const Column &c, int q, int ph, int id, const int cc[3]) {
    const float dt = (float)G.ctl->dt, b = G.ctl->b_break;
    float *__restrict__ age = ph ? G.age[1] : G.tau[1];
    const float was = age[id], t0 = movedAge(c, q, ph, id, cc, was), t1 = agedBy(t0, b, dt * mixOf(ph));
    if (ph == 0) G.q[1][0][id] = sqrtf(t0) - sqrtf(was); // for the books of the layer's depth; free since the transport
    age[id] = t1;
    rootOf(ph)[id] = b > 0.f ? meanRoot(t0, t1, b, dt) : 0.5f * (sqrtf(t0) + sqrtf(t1));
}

// At the start, for a surface that has an age already (after surfaceAge with a
// step of 0): the temperatures stated are those far from the surface, and the
// cells hold the layer's deficit. Each column takes the mean of its depth and
// the cells beyond it that of theirs; a cell in several columns their mean.
extern "C" __global__ void layerStart(int ph) {
    CELL
    if (!INSIDE(G.L[0])) return;
    const Level &l = G.L[0];
    const int id = i + l.s[1] * j + l.s[2] * k, cc[3] = {i, j, k};
    if (!(G.area[id] > 0.f)) return;
    const unsigned short face = G.face[id];
    const int d = faceDir(face), sg = faceSign(face), in = ph ? sg : -sg;
    const float *__restrict__ a = liquid(0);
    const Column c = column(a, ph, id, cc[d], d, sg, [](int, float) {});
    if (!(c.V > 0.f) || !(c.S > 0.f)) return;
    const float r = rootOf(ph)[id], w = 2.f * sqrtf(kdOf(ph)) * r;
    float z = c.V * fmaxf(c.P, 1.f) / c.S, whole = z * layerMean(z, kdOf(ph), r);
    auto give = [&](int q, float m) {
        atomicAdd(G.rate[0] + q, (int)lrintf(m * 1048576.f));
        atomicAdd(G.rate[1] + q, 1);
    };
    int last = id;
    column(a, ph, id, cc[d], d, sg, [&](int q, float) { give(q, whole / z); last = q; });
    const float step = G.h[d] * faceCos(face);
    int x = cc[d] + (last - id) / l.s[d];
    for (last += in * l.s[d], x += in; x >= 0 && x < l.n[d] && z < 4.f * w && capAt(last) > 0.f && share(ph, a[last]) >= 1.f - MIXED_EPS; last += in * l.s[d], x += in) {
        const float z1 = z + step, below = z1 * layerMean(z1, kdOf(ph), r);
        give(last, fminf((below - whole) / step, 1.f));
        z = z1;
        whole = below;
    }
}
extern "C" __global__ void layerStartEnd(int ph) {
    CELL
    if (!INSIDE(G.L[0])) return;
    const int id = i + G.L[0].s[1] * j + G.L[0].s[2] * k;
    if (const int n = G.rate[1][id]) G.th[0][ph][id] *= (float)G.rate[0][id] / (1048576.f * (float)n);
    G.rate[0][id] = G.rate[1][id] = 0;
}

extern "C" __global__ void surfaceHeat() {
    CELL
    if (!INSIDE(G.L[0]) || !blockAwake()) return;
    const Level &l = G.L[0];
    const int id = i + l.s[1] * j + l.s[2] * k, cc[3] = {i, j, k};
    if (!(G.area[id] > 0.f)) return;
    const unsigned short face = G.face[id];
    const int d = faceDir(face), sg = faceSign(face);
    const float dt = (float)G.ctl->dt;
    for (int ph = 0; ph < 2; ph++) {
        float A, r = rootOf(ph)[id];
        int end = id;
        const Column c = column(liquid(0), ph, id, cc[d], d, sg, [&](int q, float) { if constexpr (CLOSED) end = q; });
        if constexpr (CLOSED) { ageLayer(c, end, ph, id, cc); r = rootOf(ph)[id]; }
        const int e = (int)lrintf(layerShare(c, ph, id, r, dt, A) * asFarAllows(c, ph, id, cc[d], d, sg, r) * 1073741824.f);
        column(liquid(0), ph, id, cc[d], d, sg, [&](int q, float) { atomicAdd(G.rate[ph] + q, e); wake(q); });
    }
}

// What a cell keeps of its heat when it gives the share r per unit time of
// its own to the surface: exp(-r), so no share is too large.
FN float given(int r) { return -expm1f(-(float)r * 9.31322575e-10f); }
// Liquid that evaporates leaves its cell at the cell's temperature (evaporate
// below), so the column keeps that much of what it gives: together it is the
// layer's heat.
FN float kept(int ph, float t) { return ph ? 1.f : fmaxf(1.f - volOf(0) * t, 0.f); }

// Sums first, then the largest: see blockReduceAll.
enum { H_LIQUID, H_GAS, H_AREA, H_AGE, H_DEPTH, H_CARRIED1, H_CARRIED2, H_CONTENT1, H_CONTENT2, H_OWED, H_MOVED, H_MADE, H_ROOM, H_SPEED, H_WARM, H_PARTS };

// The heat that the cells of a surface cell's columns give it, made into
// liquid to evaporate. The cells themselves change in `evaporate`.
// The cell whose gas the vapour of a surface cell joins: itself, or the next one
// outwards if more of it is liquid. In a cell of liquid the volume it makes
// would carry that liquid off through the upper face.
FN int vapourGoes(const float *a, int id, const int cc[3], int d, int sg) {
    const int y = cc[d] + sg, q = id + sg * G.L[0].s[d];
    if (a[id] < 0.5f || y < 0 || y >= G.L[0].n[d] || openAt(d, sg > 0 ? q : id) == 0.f) return id;
    return capAt(q) > 0.f && a[q] < 0.5f ? q : id;
}

extern "C" __global__ void exchangeHeat() {
    CELL
    __shared__ long long sm[7 * BX * BY / 32];
    const Level &l = G.L[0];
    const int n = gridDim.x * gridDim.y * gridDim.z, id = i + l.s[1] * j + l.s[2] * k, cc[3] = {i, j, k};
    constexpr int N = CLOSED ? 7 : 6;
    const int at[7] = {H_LIQUID, H_GAS, H_AREA, H_AGE, H_DEPTH, CLOSED ? H_MOVED : H_SPEED, H_SPEED}, thread = threadIdx.x + BX * threadIdx.y;
    if (!blockAwake()) {
        if (thread < N) G.ipart[blockId() + at[thread] * n] = 0;
        return;
    }
    long long v[7] = {0, 0, 0, 0, 0, 0, 0};
    if (INSIDE(l) && G.area[id] > 0.f) {
        const float *__restrict__ a = liquid(0);
        const float dt = (float)G.ctl->dt, r = G.phi[id];
        const unsigned short face = G.face[id];
        const int d = faceDir(face), sg = faceSign(face);
        float m = 0.f, A = 0.f;
        for (int ph = 0; ph < 2; ph++) {
            const float r = rootOf(ph)[id];
            const Column c = column(a, ph, id, cc[d], d, sg, [](int, float) {});
            const float e = (float)(int)lrintf(layerShare(c, ph, id, r, dt, A) * asFarAllows(c, ph, id, cc[d], d, sg, r) * 1073741824.f);
            float H = 0.f;
            const float *__restrict__ th = G.th[0][ph];
            column(a, ph, id, cc[d], d, sg, [&](int q, float s) {
                const int R = G.rate[ph][q];
                const float t = aboveSurface(ph, th[q]);
                if (R > 0) H += (s * (t * kept(ph, t))) * (given(R) * (e / (float)R));
            });
            v[ph] = fixed44(H);
            m += H * volOf(ph);
        }
        v[2] = fixed28(A * G.hmin);
        v[3] = fixed28(A * G.hmin / fmaxf(r, 1e-6f));
        v[4] = fixed28(A * G.hmin * sqrtf(G.tau[1][id]));
        v[N - 1] = A > 0.f ? fixed28(fabsf(m) * (G.rho1 / G.rho2) / (A * dt)) : 0;
        if constexpr (CLOSED) v[5] = fixed28(A * G.hmin * G.q[1][0][id]);
        atomicAdd((unsigned long long *)G.owed[1] + id, (unsigned long long)fixed50(m));
        if constexpr (CLOSED) {
            const int to = vapourGoes(a, id, cc, d, sg);
            atomicAdd((unsigned long long *)G.made + to, (unsigned long long)fixed50(m));
            wake(to);
        }
    }
    blockReduceAll(v, N - 1, N, sm);
    WITH_SUMS(thread, 0, N) G.ipart[blockId() + at[thread] * n] = SUM_OF(v, thread);
}

// The cells give their heat, and the liquid owed leaves them as far as the
// fraction can show it: a step's worth is often less than its last digit, and
// stays owed.
extern "C" __global__ void evaporate() {
    CELL
    __shared__ long long sm[8 * BX * BY / 32];
    const Level &l = G.L[0];
    const int n = gridDim.x * gridDim.y * gridDim.z, thread = threadIdx.x + BX * threadIdx.y;
    // The largest last; in a closed tank before it the vapour made and the room
    // of the cells of gas (THEORY.md 14.2).
    constexpr int N = CLOSED ? 8 : 6;
    const int at[8] = {H_CONTENT1, H_CONTENT2, H_CARRIED1, H_CARRIED2, H_OWED, CLOSED ? H_MADE : H_WARM, H_ROOM, H_WARM}, awake = blockAwake();
    long long v[8] = {};
    bool stay = false; // something for the next step to find
    if (INSIDE(l) && capAt(i + l.s[1] * j + l.s[2] * k) > 0.f) {
        const int id = i + l.s[1] * j + l.s[2] * k;
        const float cap = capAt(id);
        float al = liquid(0)[id], t[2] = {0.f, 0.f};
        for (int ph = 0; ph < 2; ph++) {
            const int R = awake ? G.rate[ph][id] : 0;
            if (R) G.rate[ph][id] = 0;
            if (share(ph, al) <= 1e-7f && !R) continue;
            t[ph] = G.th[0][ph][id];
            if (R) { const float up = aboveSurface(ph, t[ph]); t[ph] += (up * ((float)G.ctl->mend_heat[ph] - kept(ph, up))) * given(R); }
        }
        if (awake) {
            const long long more = G.owed[1][id];
            const float A = G.area[id];
            long long owed = G.owed[0][id] + more;
            if (A > 0.f) owed += fixed50((float)G.ctl->mend_volume * A);
            if (more) G.owed[1][id] = 0;
            if (owed) {
                float b;
                if constexpr (SHAPED) {
                    b = fminf(fmaxf(al - (float)owed * 8.8817841970012523e-16f / cap, 0.f), 1.f);
                    owed -= fixed50(al * cap) - fixed50(b * cap);
                } else {
                    b = fminf(fmaxf(al - (float)owed * 8.8817841970012523e-16f, 0.f), 1.f);
                    owed -= fixed50(al) - fixed50(b);
                }
                if (more) {
                    // The phase that gives way leaves at its own temperature and
                    // its heat goes to the surface; the other comes at saturation.
                    const int ph = more > 0 ? 0 : 1;
                    const float y = (float)llabs(more) * 8.8817841970012523e-16f;
                    float H = y * aboveSurface(ph, t[ph]);
                    if constexpr (CLOSED) if (ph) H *= (float)(G.rho_l / G.ctl->gas.rho); // as much gas as makes that liquid
                    v[2 + ph] = fixed44(H);
                    owed += fixed50(H * volOf(ph));
                    const float now = share(1 - ph, b) * cap;
                    if (now > 0.f) t[1 - ph] -= aboveSurface(1 - ph, t[1 - ph]) * fminf(y / now, 1.f);
                }
                if constexpr (SHAPED) {
                    if (b != al) G.real[0][id] = al = b;
                    if (isWhole(G.slot[id])) G.a[0][id] = al;
                } else if (b != al) G.a[0][id] = al = b;
                G.owed[0][id] = owed;
            }
            v[4] = owed;
            G.tau[0][id] = G.tau[1][id];
            stay = A > 0.f || owed;
            if constexpr (CLOSED) {
                const long long made = G.made[id];
                if (made || G.src[id] != 0.f) G.src[id] = (float)made * 8.8817841970012523e-16f;
                stay |= made != 0;
                v[5] = fixed50(G.src[id]);
            }
            if (twoAges()) G.age[0][id] = G.age[1][id];
        }
        for (int ph = 0; ph < 2; ph++) {
            const float s = share(ph, al);
            if (s <= 1e-7f) continue;
            if (awake) G.th[0][ph][id] = t[ph];
            v[ph] = fixed28(s * cap * t[ph]);
        }
        if constexpr (CLOSED) v[6] = llrintf(gasRoom(al, cap) * 16777216.f);
        if (al > 0.5f) v[N - 1] = fixed28(aboveSurface(0, t[0]));
    }
    if (awake) {
        const int on = __syncthreads_or(stay);
        if (thread == 0) G.awake[blockId()] = on;
    }
    blockReduceAll(v, N - 1, N, sm);
    WITH_SUMS(thread, 0, N) G.ipart[blockId() + at[thread] * n] = SUM_OF(v, thread);
}

extern "C" __global__ void heatEnd(int n) {
    __shared__ long long sm[8 * H_PARTS];
    const int id = threadIdx.x + BX * threadIdx.y;
    long long q[H_PARTS];
    for (int w = 0; w < H_PARTS; w++) {
        q[w] = 0;
        for (int m = id; m < n; m += 256) q[w] = w >= H_SPEED ? max(q[w], G.ipart[m + w * n]) : q[w] + G.ipart[m + w * n];
    }
    blockReduceAll(q, H_SPEED, H_PARTS, sm);
    __syncthreads(); // the others may still be reading
    WITH_SUMS(id, 0, H_PARTS) sm[id] = SUM_OF(q, id); // gathered for thread 0
    __syncthreads();
    if (id) return;
    double s[H_PARTS];
    for (int w = 0; w < H_PARTS; w++) s[w] = (double)sm[w] / (w <= H_GAS || w == H_CARRIED1 || w == H_CARRIED2 ? 17592186044416.0 : 268435456.0);
    s[H_AREA] /= G.hmin;
    s[H_AGE] /= G.hmin;
    s[H_DEPTH] /= G.hmin;
    s[H_MOVED] /= G.hmin;
    Ctl &c = *G.ctl;
    for (int ph = 0; ph < 2; ph++) {
        c.heat[ph] = s[ph] + s[H_CARRIED1 + ph];
        c.evaporated += c.heat[ph] * volOf(ph);
    }
    if (G.boil) { // paid for by the walls, not by the cells
        const double y = (double)c.skin[SKIN_BOILED] / 1125899906842624.0;
        c.boiled += y;
        c.evaporated += y;
    }
    c.owed = sm[H_OWED];
    const double out = c.evaporated - (double)c.owed / 1125899906842624.0;
    c.out_step = out - c.out;
    c.out = out;
    for (int ph = 0; ph < 2; ph++) {
        c.content[ph] = s[H_CONTENT1 + ph];
        // What each phase should hold, and by what share its columns give more
        // or less in the next step to bring it there.
        c.due[ph] -= c.heat[ph];
        if constexpr (CLOSED) { // the gas's is gasStep's, of the whole of it
            if (ph) break;
            c.due[0] -= c.gas.surf[0] * c.out_step; // what left was that far from the start's saturation
        }
        const double lack = (c.due[ph] - (double)c.side[ph] / 68719476736.0) - c.content[ph];
        c.mended_heat[ph] += s[ph] * c.mend_heat[ph];
        c.mend_heat[ph] = s[ph] != 0.0 ? fmin(fmax(lack / s[ph], -0.5), 0.5) : 0.0;
    }
    c.area = s[H_AREA];
    // The age at which the whole surface would pass the same heat, unmixed.
    c.age = s[H_AGE] > 0.0 ? s[H_AREA] / s[H_AGE] * (s[H_AREA] / s[H_AGE]) / ((double)c.mix * c.mix) : 0.0;
    // The heat the layer lacks came by conduction (THEORY.md 9.5): what the
    // cells' area makes beyond all that was ever conducted comes off all ages
    // alike.
    const double most = c.depth > 0.0 ? fmax(c.depth + (CLOSED ? s[H_MOVED] : 0.0), 0.0) + 0.5 * (c.dt * c.mix) * s[H_AGE] : s[H_DEPTH];
    c.too_old = s[H_DEPTH] > most ? (float)((most / s[H_DEPTH]) * (most / s[H_DEPTH])) : 1.f;
    c.depth = most;
    c.left_out = fmax(c.left_out, s[H_SPEED]);
    c.warm_max = s[H_WARM];
    frameAt(c.t + c.dt, c); // for the power in `tankSums`
    narrow(c);
    if constexpr (CLOSED) {
        gasStep(c, c.out_step);
        gasFlow(c, sm[H_MADE], sm[H_ROOM]);
    }
}

// Liquid far above saturation at its depth would boil by itself, and nothing
// here does that: how far it is (THEORY.md 17.5). Its depth is that below the
// surface's mean height in the step before, across the gravity of the moment.
// A step in which no liquid is that far above the surface's own T has none.
extern "C" __global__ void bulkHeat() {
    CELL
    Ctl &c = *G.ctl;
    if (!(c.warm_max > G.bulk)) return;
    __shared__ long long sm[3 * BX * BY / 32];
    const Level &l = G.L[0];
    long long v[3] = {0, 0, 0};
    const int id = i + l.s[1] * j + l.s[2] * k;
    if (INSIDE(l) && capAt(id) > 0.f) {
        const float g = sqrtf(add3(c.fg[0] * c.fg[0], c.fg[1] * c.fg[1], c.fg[2] * c.fg[2]));
        const float z = g > 0.f ? -add3(c.fg[0] * centreOf(0, i), c.fg[1] * centreOf(1, j), c.fg[2] * centreOf(2, k)) / g : 0.f, A = G.area[id] * G.hmin;
        if (A > 0.f) {
            float across = 1e30f; // a cell, along gravity: the surface is within it
            for (int d = 0; d < 3; d++) if (fabsf(c.fg[d]) > 0.02f * g) across = fminf(across, G.h[d] * g / fabsf(c.fg[d]));
            v[0] = fixed28(A * (z + (across < 1e29f ? (liquid(0)[id] - 0.5f) * across : 0.f)));
            v[1] = llrintf(A * 16777216.f);
        }
        if (c.crested && liquid(0)[id] > 0.5f) {
            const float p = (CLOSED ? (float)c.gas.p : G.p_gas) + G.rho1 * g * fmaxf((float)c.crest - z, 0.f);
            v[2] = max(fixed28(G.th[0][0][id] - satAt(p)), 0ll);
        }
    }
    blockReduceAll(v, 2, 3, sm);
    const int t = threadIdx.x + BX * threadIdx.y;
    WITH_SUMS(t, 0, 2) if (SUM_OF(v, t)) atomicAdd((unsigned long long *)c.crests + t, (unsigned long long)SUM_OF(v, t));
    WITH_SUMS(t, 2, 3) if (SUM_OF(v, t)) atomicMax(&c.hottest, SUM_OF(v, t));
}

// ==========================================================================
//  History (rust/SPEC-LIT.md 20.14): sums in fixed point, exact in any order
// ==========================================================================

// With phase change also what the liquid's mechanical energy is made of
// (THEORY.md 9.4): integers, so that a mirrored tank gives the same.
// The last is the wetted wall, of a tank that is not its box alone.
enum { M_KINETIC = 6, M_POWER, M_LIQUID, M_WET, M_ALL }; // M_LIQUID: the kinetic energy of the liquid alone
FN int sumsOf() { return SHAPED ? M_ALL : G.heat ? M_WET : M_KINETIC; }

// The surface of a cell as exchangeHeat counts it, found from the fractions alone.
FN float shownArea(const Frac &f, int i, int j, int k, int id) {
    const int cc[3] = {i, j, k};
    float A;
    unsigned short face;
    if (!surfaceIn(f, cc, id, A, face)) return 0.f;
    const int d = faceDir(face);
    const Column c = column(liquid(0), 1, id, cc[d], d, faceSign(face), [](int, float) {}, [&](int q, int y, unsigned short &of) {
        int at[3] = {i, j, k};
        at[d] = y;
        float S;
        return surfaceIn(f, at, q, S, of) ? S : 0.f;
    });
    return A * onceIn(c);
}

extern "C" __global__ void tankSums() {
    CELL
    __shared__ long long sm[BX * BY / 32];
    const Level &l = G.L[0];
    long long v[M_ALL] = {};
    const int here = i + l.s[1] * j + l.s[2] * k;
    if (INSIDE(l) && capAt(here) > 0.f) {
        const Frac f = frac(G.a[0]);
        const float cap = capAt(here), al = liquid(0)[here];
        const long long q = llrintf(al * cap * 16777216.f); // 2^24
        v[0] = q;
        v[1] = q * (2 * i + 1);
        v[2] = q * (2 * j + 1);
        v[3] = q * (2 * k + 1);
        // The surface's area, 2^20. In a box the gradient of the fraction, as ofgpu-vof
        // has it. In a shaped tank that gradient has the traces of gas on the wall
        // in it, carried on into the solid: there it is the area the heat passes
        // through (THEORY.md 12.2), which with phase change `writeRow` has already.
        if constexpr (SHAPED) {
            if (!G.heat || G.ctl->step == 0) v[4] = llrintf(shownArea(f, i, j, k, here) * G.hmin * 1048576.f);
        } else {
            const float gx = (f.at(i + 1, j, k) - f.at(i - 1, j, k)) * (0.5f * G.rh[0]);
            const float gy = (f.at(i, j + 1, k) - f.at(i, j - 1, k)) * (0.5f * G.rh[1]);
            const float gz = G.three ? (f.at(i, j, k + 1) - f.at(i, j, k - 1)) * (0.5f * G.rh[2]) : 0.f;
            v[4] = llrintf(sqrtf(add3(gx * gx, gy * gy, gz * gz)) * G.hmin * cap * 1048576.f);
        }
        // how far outside [0, 1] the fraction is, 2^-40
        v[5] = llrintf(fmaxf(fmaxf(-al, al - 1.f), 0.f) * 1.099511627776e12f);
        if constexpr (SHAPED) if (G.slot[here] >= 0) v[M_WET] = llrintf(al * G.wall[G.slot[here]].area * G.hmin * 1048576.f);
        if (G.heat) { // of both fluids, over the liquid's density
            const int id = i + l.s[1] * j + l.s[2] * k;
            const float u[3] = {cellU(0, id), cellU(1, id), cellU(2, id)};
            v[M_KINETIC] = llrintf((al + (1.f - al) * (G.rho2 / G.rho1)) * cap * (0.5f * add3(u[0] * u[0], u[1] * u[1], u[2] * u[2])) * 1073741824.f); // 2^30
            v[M_LIQUID] = llrintf(al * cap * (0.5f * add3(u[0] * u[0], u[1] * u[1], u[2] * u[2])) * 1073741824.f);
            const int cc[3] = {i, j, k};
            v[M_POWER] = powerOf(id, cc);
        }
    }
    const int n = gridDim.x * gridDim.y * gridDim.z;
    for (int w = 0; w < sumsOf(); w++) {
        const long long s = w != 5 ? blockReduce(v[w], sm, Add()) : blockReduce(v[w], sm, Max());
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
    for (int a = 0; a < 3; a++) r.v[11 + a] = c.sums[0] ? 0.5 * (double)c.sums[1 + a] / (double)c.sums[0] - (SHAPED ? G.pad[a] : 0) : 0.0;
    r.v[14] = SHAPED && G.heat && c.step > 0 ? c.area * G.hmin : (double)c.sums[4] / 1048576.0;
    r.v[15] = c.dt;
    r.v[16] = c.it;
    r.v[17] = sqrt(c.rr / G.counted) * c.kick * c.dt / ((double)G.hmin * G.hmin);
    r.v[18] = c.u_max;
    r.v[19] = c.dt * c.u_sum;
    r.v[20] = c.npairs;
    r.v[21] = (double)c.sums[5] / 1099511627776.0;
    r.v[22] = (double)c.step;
    r.v[24] = (double)c.sums[7] / 1099511627776.0;
    r.v[23] = c.rr0 > 0.0 ? sqrt(c.rr / c.rr0) : 0.0;
    const double unit = 1.0 / 1125899906842624.0;
    r.v[25] = c.out;
    r.v[26] = c.out_step;
    r.v[27] = c.heat[0];
    r.v[28] = c.heat[1];
    r.v[29] = c.area;
    r.v[30] = c.sums[0] ? c.content[0] / vol : 0.0;
    r.v[31] = c.evaporated;
    r.v[32] = (double)c.owed * unit;
    r.v[33] = c.age;
    r.v[34] = c.left_out;
    r.v[35] = c.warm_max;
    r.v[36] = c.content[0];
    r.v[37] = c.content[1];
    r.v[38] = c.mended_volume;
    r.v[39] = c.mended_heat[0];
    r.v[40] = c.loss_mean;
    r.v[41] = c.breaking;
    r.v[42] = c.lost;
    r.v[43] = c.broke;
    r.v[64] = c.near;
    r.v[44] = (double)c.sums[6] / 1048576.0;
    if (G.skins) {
        for (int p = 0; p < 6; p++) r.v[53 + p] = c.dt > 0.0 ? (double)c.skin[p] / 1099511627776.0 / c.dt : 0.0;
        const double area = (double)c.skin[SKIN_AREA];
        r.v[59] = area > 0.0 ? (double)c.skin[SKIN_T] / area : 0.0; // from saturation at the start, K
        r.v[60] = (double)c.skin[SKIN_HELD] / 1073741824.0;
        r.v[61] = area > 0.0;
        r.v[62] = c.boiled;
        r.v[63] = (double)c.hottest / 268435456.0;
    }
    if constexpr (CLOSED) { // as the others: from saturation, of a gas of the start's density
        const Gas &g = c.gas;
        const double room = G.space - (c.volume0 - c.out);
        r.v[28] *= g.rho / G.rho_g;
        r.v[30] -= c.sums[0] ? g.surf[0] : 0.0;
        r.v[36] -= g.surf[0] * vol;
        r.v[37] = (g.t - G.t_start - g.t_sat) * room * g.rho / G.rho_g;
        r.v[45] = g.p;
        r.v[46] = G.t_start + g.t_sat;
        r.v[47] = g.mass;
        r.v[48] = g.t;
        r.v[49] = g.vented;
        r.v[50] = c.dt > 0.0 ? g.vent / c.dt : 0.0;
        r.v[51] = g.left;
        r.v[52] = c.mended_heat[1];
    }
}

// The share of its energy a wave that does not break may lose in a radian.
// Chosen from published measurements, THEORY.md 9.4; not to be fitted.
constexpr double KEPT_LOSS = 0.03;

constexpr double STIRRED = 0.69; // as in src/case.rs

// What the liquid lost of its mechanical energy in the step, and how much of
// that is breaking (THEORY.md 9.4). The velocity u stands between the steps'
// ends, so the kick at the step's start works half on the velocity before it
// and half on u; `power` is that of the forces of either end on u.
FN void breaking(Ctl &c, double t0) {
    const double v = (double)c.sums[0] / 16777216.0, unit = 1.0 / 1073741824.0;
    if (!(v > 0.0)) return;
    const double k = (double)c.energy * unit / v;
    double loss = c.step > 1 ? (c.half_work + 0.5 * c.dt * ((double)c.power[0] * unit / v)) - (k - c.kinetic) : 0.0; // before the first there was no velocity
    // The vent takes from the whole gas alike, and its motion with it: of what the
    // flow gives way by (`sink`) the part that left, not what the pressure took up.
    if constexpr (CLOSED) if (c.gas.vent > 0.0 && c.step > 1)
        loss -= fmax(0.0, k - (double)c.own * unit / v) * fmin(c.gas.vent / c.gas.mass, fmax(0.0, (double)c.gas.sink * c.dt));
    c.kinetic = k;
    c.half_work = 0.5 * c.dt * ((double)c.power[1] * unit / v);
    c.lost += loss;
    const double part = -expm1(-c.dt * G.w1 / 6.283185307179586); // a memory of one natural period
    c.loss_mean += (loss / c.dt - c.loss_mean) * part;
    c.kinetic_mean += (k - c.kinetic_mean) * part;
    c.liquid_mean += ((double)c.own * unit / v - c.liquid_mean) * part;
    // A wave that keeps its shape loses little of its energy, twice the kinetic.
    // Before a whole period there is no mean to judge by, and no wave breaks that
    // is not steep, whatever the gas over it does: what a liquid so slow loses is
    // the walls' and the gas's.
    const bool known = c.t * G.w1 > 6.283185307179586 && 2.0 * c.liquid_mean > G.whole;
    const double holds = KEPT_LOSS * G.w1 * (2.0 * c.kinetic_mean);
    c.breaking = known ? fmax(0.0, c.loss_mean - holds) : 0.0;
    c.near = known ? fmax(0.0, c.loss_mean / holds) : 0.0;
    if (c.breaking > 0.0) c.broke += c.t - t0;
    if (G.renew > 0.f && c.breaking > 0.0) {
        c.b_break = G.renew * (float)sqrt(c.breaking);
        c.exchange = (float)(1.0 - c.breaking / c.loss_mean * (1.0 - fmin(1.0, c.area > 0.0 ? G.still / c.area : 1.0)));
    } else {
        c.b_break = 0.f;
        c.exchange = 1.f;
    }
    // Under a wave that holds, the law of THEORY.md 9.10 for the next step.
    c.mix = G.mixes > 0.0 && !(c.breaking > 0.0) ? (float)fmax(1.0, pow(c.liquid_mean / G.mixes, STIRRED)) : 1.f;
}

// End of a step (or, with `initial`, the row of the state the run starts in).
extern "C" __global__ void stepEnd(int n, int initial) {
    __shared__ long long sm[8];
    const int id = threadIdx.x + BX * threadIdx.y;
    Ctl &c = *G.ctl;
    for (int w = 0; w < sumsOf(); w++) {
        long long v = 0;
        for (int m = id; m < n; m += 256) v = w != 5 ? v + G.ipart[m + w * n] : max(v, G.ipart[m + w * n]);
        v = w != 5 ? blockReduce(v, sm, Add()) : blockReduce(v, sm, Max());
        if (id == 0) (w < M_KINETIC ? c.sums[w] : w == M_KINETIC ? c.energy : w == M_POWER ? c.power[1] : w == M_LIQUID ? c.own : c.sums[6]) = v;
        __syncthreads();
    }
    if (id) return;
    const double mixed = c.mix; // in this step
    if (!initial) {
        if (G.heat) {
            // THEORY.md 9.5: the volume the liquid should have, against it.
            const double due = c.volume0 - (double)c.sums[7] / 1099511627776.0 - c.out;
            const double over = (double)c.sums[0] / 16777216.0 - due;
            c.mend_volume = c.area > 0.0 ? over / c.area : 0.0;
            c.mended_volume += over;
        }
        const double t0 = c.t;
        c.t += c.dt;
        if (fabs(c.t_stop - c.t) < 1e-9 * fmax(1.0, fabs(c.t_stop))) c.t = c.t_stop;
        c.dt_prev = c.dt;
        c.step++;
        if (G.heat && G.w1 > 0.0) breaking(c, t0);
    }
    frameAt(c.t, c); // the row states the frame at its own time
    writeRow(c, G.ring[initial ? 0 : c.n_batch]);
    G.ring[initial ? 0 : c.n_batch].v[65] = mixed;
    if (!initial) {
        c.n_batch++;
        setCond(C_STEP, !c.diverged && c.t < c.t_stop && c.n_batch < c.batch_max);
    }
}

// ==========================================================================
//  Loads on the tank
// ==========================================================================

#include "loads.h"

// ==========================================================================
//  Output: cell-centred copies, so that the run goes on while they travel
// ==========================================================================

// A cell's place in what goes to the host, of `n` cells in all, or -1.
FN long long packedAt(int i, int j, int k, long long &n) {
    const Level &l = G.L[0];
    if constexpr (SHAPED) {
        i -= G.pad[0]; j -= G.pad[1]; k -= G.pad[2];
        if (i < 0 || j < 0 || k < 0 || i >= G.user[0] || j >= G.user[1] || k >= G.user[2]) return -1;
        n = (long long)G.user[0] * G.user[1] * G.user[2];
        return i + (long long)G.user[0] * (j + (long long)G.user[1] * k);
    }
    n = l.cells;
    return i + (long long)l.n[0] * (j + (long long)l.n[1] * k);
}

extern "C" __global__ void stage(float *out) { // alpha, U (3), p_rgh and with phase change T - T_sat, packed
    CELL
    const Level &l = G.L[0];
    if (!INSIDE(l)) return;
    const int id = i + l.s[1] * j + l.s[2] * k;
    long long n = 0;
    const long long at = packedAt(i, j, k, n);
    if (at < 0) return;
    const Ctl &c = *G.ctl;
    const float al = capAt(id) > 0.f ? liquid(0)[id] : 0.f;
    out[at] = al;
    for (int d = 0; d < 3; d++) out[n + 3 * at + d] = cellU(d, id);
    // p_rgh = p - rho g.x with x from the mesh's origin, as ofgpu-vof writes it
    const float x[3] = {centreOf(0, i), centreOf(1, j), centreOf(2, k)};
    const float gm = add3(c.fg[0] * G.xmid[0], c.fg[1] * G.xmid[1], c.fg[2] * G.xmid[2]);
    out[4 * n + at] = G.p[id] + cellRho(al) * (centrifugal(c, x) - c.phi0) + (G.rho2 - cellRho(al)) * gm;
    if (G.heat) { // the mixture's, by the phases' heat capacities
        const float c1 = al * volOf(0), c2 = (1.f - al) * volOf(1);
        out[5 * n + at] = (c1 * G.th[0][0][id] + c2 * (CLOSED ? G.th[0][1][id] + c.gas.off : G.th[0][1][id])) / (c1 + c2);
    }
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
// Test entry: area and age of the surface's cells, packed.
extern "C" __global__ void surfaceTest(float *out) {
    CELL
    const Level &l = G.L[0];
    if (!INSIDE(l)) return;
    const int id = i + l.s[1] * j + l.s[2] * k;
    long long n = 0;
    const long long at = packedAt(i, j, k, n);
    if (at < 0) return;
    out[at] = G.area[id];
    out[n + at] = G.tau[0][id];
}

// Test entry: the layer's distance and age, of L, a, sqrt(tau), tau, b, dt.
// The curve of boiling for gates: superheat, pressure and gravity in; the flux,
// T_sat less that of the start, and the superheats of the peak and the least.
extern "C" __global__ void boilTest(const float *in, float *out, int n) {
    const int m = threadId();
    if (m >= n) return;
    const Curve c = curveAt(in[3 * m + 1], in[3 * m + 2]);
    out[4 * m] = boils(c, in[3 * m]);
    out[4 * m + 1] = c.sat;
    out[4 * m + 2] = c.x_peak;
    out[4 * m + 3] = c.x_least;
}

extern "C" __global__ void lawTest(const float *in, float *out, int n) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n) return;
    const float *q = in + 6 * m;
    out[2 * m] = layerDistance(q[0], q[1], q[2]);
    out[2 * m + 1] = agedBy(q[3], q[4], q[5]);
}
