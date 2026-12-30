// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// What the fluid does to the tank (THEORY.md 18): the pressure at the walls'
// faces and at stated points, the force and the moment of pressure and friction,
// and the fluid's own momentum to check them by. Between the projection and the
// transport: the pressure, the surface and the frame are then of the step's start.
// Own derivations; the kernels run with vof.loads or vof.pressurePoints alone.
#pragma once

// The fluid of a cell as its walls see it.
struct Near {
    float x[3], phi;         // the centre, from the box's; the potential there less phi0
    float p, rho, heavy, al; // total pressure at the centre, or on the surface where one is; density, and the weight's
    float level;             // the potential of that surface, less phi0
    float turn[3], gain[3];  // Pa/m beside the potential's: Euler and Coriolis; what the fluid gains in speed
    bool mixed;
};

// Acceleration of the liquid in a cell, of the last kick (`project` left half a
// step of it at the faces), m/s2; 0 in the gas.
FN float gains(int d, int id) {
    if (d == 2 && !G.three) return 0.f;
    const float *w = halfStep(d);
    const float lo = w[id], hi = w[id + G.L[0].s[d]];
    return ((lo != NOT_LIQUID ? lo : 0.f) + (hi != NOT_LIQUID ? hi : 0.f)) / (float)G.ctl->dt;
}

// `n` is the wall's normal: the speed along it falls to 0 on the way there, so
// half of that part counts in the mean over the way.
FN Near nearWall(int id, const float n[3]) {
    const Level &l = G.L[0];
    const Ctl &c = *G.ctl;
    Near q;
    const int k = id / l.s[2], j = (id - k * l.s[2]) / l.s[1], i = id - k * l.s[2] - j * l.s[1];
    q.x[0] = centreOf(0, i); q.x[1] = centreOf(1, j); q.x[2] = centreOf(2, k);
    q.phi = potentialAt(c, q.x) - c.phi0;
    q.al = liquid(0)[id];
    q.rho = cellRho(q.al);
    q.heavy = q.rho - lighterBy(id);
    q.mixed = isMixed(q.al);
    q.level = q.mixed ? G.load_phi[id] : q.phi;
    q.p = G.p[id] + q.rho * q.level;
    float r[3], u[3], a[3], along = 0.f;
    for (int d = 0; d < 3; d++) {
        r[d] = q.x[d] - G.rc[d];
        u[d] = cellU(d, id);
        a[d] = gains(d, id);
        along += a[d] * n[d];
    }
    for (int d = 0; d < 3; d++) {
        const int m = (d + 1) % 3, o = (d + 2) % 3;
        const float turn = (c.fwd[m] * r[o] - c.fwd[o] * r[m]) + 2.f * (c.fw[m] * u[o] - c.fw[o] * u[m]);
        q.turn[d] = -(q.heavy * turn);
        q.gain[d] = -q.rho * (a[d] - 0.5f * along * n[d]);
    }
    return q;
}

// Total pressure at x, a mean over places whose potentials lie evenly up to
// `spread` either side of that of x: liquid under the surface, gas over it.
FN float pressureAt(const Near &q, const float x[3], float spread) {
    const float phi = potentialAt(*G.ctl, x) - G.ctl->phi0, way = phi - q.level;
    float more;
    if (q.mixed) {
        const float wet = way >= spread ? way : way <= -spread ? 0.f : sq(way + spread) / (4.f * spread);
        more = G.rho2 * way + (G.rho1 - G.rho2) * wet;
    } else {
        more = q.heavy * way;
    }
    auto push = [&](int d) { return (q.turn[d] + q.gain[d]) * (x[d] - q.x[d]); };
    return q.p + more + add3(push(0), push(1), push(2));
}

// Mean over the low or high side of a cell along d.
FN float pressureOn(const Near &q, int d, bool high) {
    float x[3] = {q.x[0], q.x[1], q.x[2]}, spread = 0.f;
    x[d] += (high ? 0.5f : -0.5f) * G.h[d];
    if (q.mixed) for (int e = 0; e < (G.three ? 3 : 2); e++) if (e != d) spread += 0.5f * fabsf(G.ctl->fg[e]) * G.h[e];
    return pressureAt(q, x, spread);
}

// What the walls that cut a cell leave open of its two sides along d, less the
// shares `lo` and `hi` that they take: the force of the cell on them over the
// side's area. The pressure at a face is what the predictor and the projection
// took it for, so that the sum over the cells is what the fluid's momentum did
// not get (THEORY.md 18.2).
FN float onCutWall(const Near &q, const Face &w) {
    if constexpr (!SHAPED) return 0.f;
    const Ctl &c = *G.ctl;
    const int d = w.d, s = G.L[0].s[d];
    const float *__restrict__ a = liquid(0);
    float phi[2], p[2];
    for (int hi = 0; hi < 2; hi++) {
        float x[3] = {q.x[0], q.x[1], q.x[2]};
        x[d] += (hi ? 0.5f : -0.5f) * G.h[d];
        phi[hi] = potentialAt(c, x) - c.phi0;
        const int face = w.id + (hi ? s : 0), to = w.id + (hi ? s : -s), P = hi ? w.id : to, N = hi ? to : w.id;
        float own = phi[hi], there = q.rho; // the surface's potential and the density at the face
        if (G.open[d][face] > 0.f && G.cap[to] > 0.f && a[to] != q.al) {
            const bool mixed = isMixed(a[to]);
            const float level = mixed ? G.load_phi[to] : own;
            if ((int)isCut(P) | (int)isCut(N)) {
                own = q.mixed ? q.level : level;
                there = cellRho(wetShare(0, d, P, N, 0.5f * (a[P] + a[N])));
            } else {
                const float u = q.mixed ? q.al * (1.f - q.al) : 0.f, v = mixed ? a[to] * (1.f - a[to]) : 0.f;
                if (u + v > 0.f) own = ((u > 0.f ? u * q.level : 0.f) + (v > 0.f ? v * level : 0.f)) / (u + v);
                // the force does not say; beside a cell of one phase the face is in it
                there = !q.mixed && mixed ? q.rho : q.mixed && !mixed ? cellRho(a[to]) : cellRho(ofFace(a[P], a[N], P, N));
            }
        }
        p[hi] = G.p[w.id] + q.rho * own + there * (phi[hi] - own) + (q.heavy - q.rho) * (phi[hi] - q.phi) + (hi ? 0.5f : -0.5f) * G.h[d] * q.turn[d];
    }
    return (w.lo * p[0] - w.hi * p[1]) + w.cap * (q.heavy * (phi[1] - phi[0]) + q.turn[d] * G.h[d]);
}

#ifndef OFGPU_CPU // there lanes.h has it
// Sums of a block, N at once, with one wait where `blockReduce` for each would
// have fifty: every warp its own, then a thread for each sum over the warps. The
// warp adds in the type it is given: f64 is 64 times dearer than f32 here, and a
// tree of 32 values of f32 loses less than they had lost already.
template <int N, class T> FN void blockSums(T (&v)[N], double *sm, double *to, int stride) {
    static_assert(N <= BX, "a thread of the first row has one sum");
    for (int w = 0; w < N; w++) {
        for (int s = BX / 2; s; s >>= 1) v[w] += __shfl_down_sync(~0u, v[w], s);
        if (threadIdx.x == 0) sm[w + N * threadIdx.y] = v[w];
    }
    __syncthreads();
    const int w = threadIdx.x;
    if (threadIdx.y || w >= N) return;
    double sum = 0.0;
    for (int b = 0; b < BY; b++) sum += sm[w + N * b];
    to[w * stride] = sum;
}
#endif

// The surface's potential, which a closed tank writes over before the pressure is known.
extern "C" __global__ void loadPotential() {
    CELL
    const Level &l = G.L[0];
    if (!INSIDE(l)) return;
    const int id = i + l.s[1] * j + l.s[2] * k;
    G.load_phi[id] = G.phi[id];
}

// Over all cells, in cells: the weight's density, that times the place, the
// momentum, the volume of the gas and its pressure, and those of everything.
enum { F_MASS, F_PLACE, F_MOMENTUM = 4, F_GAS = 7, F_GAS_P, F_ROOM, F_ROOM_P, F_ALL };
extern "C" __global__ void loadFluid() {
    CELL
    __shared__ double sm[F_ALL * BY];
    const Level &l = G.L[0];
    float v[F_ALL] = {};
    const int id = i + l.s[1] * j + l.s[2] * k;
    if (INSIDE(l) && capAt(id) > 0.f) {
        const float al = liquid(0)[id], cap = capAt(id), rho = cellRho(al), heavy = (rho - lighterBy(id)) * cap;
        const float x[3] = {centreOf(0, i), centreOf(1, j), centreOf(2, k)};
        v[F_MASS] = heavy;
        for (int d = 0; d < 3; d++) {
            v[F_PLACE + d] = heavy * x[d];
            if (d == 2 && !G.three) continue;
            const int m = id + l.s[d];
            float u = G.U[d][id] + G.U[d][m];
            if constexpr (SHAPED) u = over(G.U[d][id], G.open[d][id]) + over(G.U[d][m], G.open[d][m]);
            v[F_MOMENTUM + d] = 0.5f * rho * cap * u;
        }
        const float level = isMixed(al) ? G.load_phi[id] : potentialAt(*G.ctl, x) - G.ctl->phi0, p = G.p[id] + rho * level;
        if (al <= MIXED_EPS) { v[F_GAS] = cap; v[F_GAS_P] = cap * p; }
        v[F_ROOM] = cap;
        v[F_ROOM_P] = cap * p;
    }
    blockSums(v, sm, G.load_part + blockId(), gridDim.x * gridDim.y * gridDim.z);
}

// A block has the faces of one patch alone. Of each the force and the moment of
// the pressure, then of the friction, about the box's centre. Of an open side
// the pressure outside and the momentum that leaves; then in place of friction
// the area's pressure and the area.
extern "C" __global__ void loadFaces() {
    __shared__ double sm[12 * BY];
    const int m = blockIdx.x * BX * BY + threadIdx.x + BX * threadIdx.y;
    double v[12] = {};
    if (m < G.load_faces && G.load_face[m].id >= 0) {
        const Face w = G.load_face[m];
        const int d = w.d, e = (d + 1) % 3, o = (d + 2) % 3;
        const float A = G.load_area[d], side = w.lo - w.hi;
        const Near q = nearWall(w.id, w.n);
        if (w.open) {
            const bool high = w.hi < 0.f;
            const Level &l = G.L[0];
            const int k = w.id / l.s[2], j = (w.id - k * l.s[2]) / l.s[1], i = w.id - k * l.s[2] - j * l.s[1];
            float x[3] = {q.x[0], q.x[1], q.x[2]};
            x[d] += (high ? 0.5f : -0.5f) * G.h[d];
            const float p = openPressure(*G.ctl, d, high, i, j, k, q.al) + q.rho * (potentialAt(*G.ctl, x) - G.ctl->phi0);
            const float f = side * A * p, out = (high ? 1.f : -1.f) * G.U[d][w.id + (high ? l.s[d] : 0)]; // through 1 m2
            const float share = fabsf(side), u = out / share;
            const float carried = (out > 0.f ? q.rho : G.rho2) * out * A;
            v[d] = f + carried * (side > 0.f ? u : -u);
            // what a stream along the side takes with it: the cell's
            if (e != 2 || G.three) v[e] = carried * cellU(e, w.id);
            if (o != 2 || G.three) v[o] = carried * cellU(o, w.id);
            v[6] = share * A * p;
            v[7] = share * A;
        } else {
            const float f = w.cap != 0.f ? onCutWall(q, w) : side * pressureOn(q, d, w.hi < 0.f);
            v[d] = f * A;
            v[3 + e] = (double)(f * A) * q.x[o]; // x cross f, by the cell's middle: see THEORY.md 18.2
            v[3 + o] = -(double)(f * A) * q.x[e];
            // The stress of `predict` at a wall half a cell away.
            const float drag = cellMu(q.al) * 2.f * G.rh[d] * fabsf(side) * A / fmaxf(capAt(w.id), 0.5f);
            const float t[2] = {drag * cellU(e, w.id), drag * cellU(o, w.id)}, y = q.x[d] + (side > 0.f ? 0.5f : -0.5f) * G.h[d];
            v[6 + e] = t[0];
            v[6 + o] = t[1];
            v[9 + d] = (double)q.x[e] * t[1] - (double)q.x[o] * t[0];
            v[9 + e] = -(double)y * t[1];
            v[9 + o] = (double)y * t[0];
        }
    }
    blockSums(v, sm, G.load_part + F_ALL * G.load_blocks + 12 * blockIdx.x, 1);
}

// One block a patch: its blocks' sums.
extern "C" __global__ void loadPatches() {
    __shared__ double sm[BX * BY / 32];
    const int id = threadIdx.x + BX * threadIdx.y, p = blockIdx.x;
    for (int w = 0; w < 12; w++) {
        double v = 0.0;
        for (int b = G.load_first[p] + id; b < G.load_first[p + 1]; b += BX * BY) v += G.load_part[F_ALL * G.load_blocks + 12 * b + w];
        v = blockReduce(v, sm, Add());
        if (id == 0) G.load_sum[12 * p + w] = v;
        __syncthreads();
    }
}

// The step's row: `Raw` of src/loads.rs.
extern "C" __global__ void loadRow() {
    __shared__ double sm[BX * BY / 32];
    const int id = threadIdx.x + BX * threadIdx.y;
    const Ctl &c = *G.ctl;
    double *__restrict__ to = G.load_ring + (size_t)c.n_batch * G.load_len;
    for (int w = 0; w < F_ALL; w++) {
        double v = 0.0;
        for (int b = id; b < G.load_blocks; b += BX * BY) v += G.load_part[b + w * G.load_blocks];
        v = blockReduce(v, sm, Add());
        if (id == 0) to[19 + w] = v;
        __syncthreads();
    }
    constexpr int HEAD = 19 + F_ALL;
    for (int m = id; m < 12 * G.load_patches; m += BX * BY) to[HEAD + m] = G.load_sum[m];
    for (int m = id; m < G.load_points; m += BX * BY) {
        const Point q = G.load_point[m];
        const Near w = nearWall(q.id, q.n);
        to[HEAD + 12 * G.load_patches + m] = pressureAt(w, q.x, 0.f);
    }
    if (id) return;
    to[0] = c.t;
    to[1] = c.dt;
    to[2] = c.kick;
    if constexpr (CLOSED) to[3] = c.gas.p; else to[3] = 0.0;
    for (int a = 0; a < 6; a++) to[4 + a] = c.pose[a];
    for (int d = 0; d < 3; d++) { to[10 + d] = c.geff[d]; to[13 + d] = c.om[d]; to[16 + d] = c.omd[d]; }
}
