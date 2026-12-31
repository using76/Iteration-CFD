// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The twins of the kernels that set a step's pressure up, use it, and add up:
// pressureSetup, project, courant, tankSums, and evaporate where a block is
// asleep. Sums of whole numbers are the same in any order; those of f64 go in
// the card's.
#pragma once
#include "flow_twins.h"

// f(lane) for the lanes in m, whose numbers it returns; none in the others.
template <class R> FROM F eachLane(M m, const R &f) {
    float v[W] = {};
    for (unsigned b = bits(m); b; b &= b - 1) { const int c = __ffs((int)b) - 1; v[c] = f(c); }
    return load(v);
}
// The lanes of a row that are the last cell before an open side, by axis and end.
FROM M atSide(int e, bool high, int i, const int cc[3]) {
    const int last = G.L[0].n[e] - 1;
    if (e == 0) return atPlace(i, high ? last : 0);
    return where(cc[e] == (high ? last : 0));
}
FROM F centreRow(int d, int i, const int cc[3]) {
    return d == 0 ? all(0.5f) * oddInts(2 * i + 1 - G.L[0].n[0]) * all(G.h[0]) : all(centreOf(d, cc[d]));
}
FROM F fluxRow(int d, int id) { return d == 2 && !G.three ? none() : all(0.5f) * (load(G.U[d] + id) + load(G.U[d] + id + G.L[0].s[d])); }
FROM F speedRow(int d, int id) {
    if constexpr (SHAPED) {
        if (d == 2 && !G.three) return none();
        const int m = id + G.L[0].s[d];
        const F a = load(G.open[d] + id) + load(G.open[d] + m);
        return only(a > none(), (load(G.U[d] + id) + load(G.U[d] + m)) / a);
    } else return fluxRow(d, id);
}

// `powerOf` of a row, 2^-30.
FROM void powerRow(long long *to, M in, int id, int i, const int cc[3]) {
    const float thin = G.rho2 / G.rho1;
    const F al = load(liquid(0) + id), one = all(1.f), th = all(thin);
    F weight = al * all(1.f - thin);
    if (G.expand[0] > 0.f) weight = pick(al > none(), weight - al * all(G.expand[0]) * (load(G.th[0][0] + id) - all(G.level[0])), weight);
    if (G.expand[1] > 0.f) weight = pick(al < one, weight - (one - al) * th * all(G.expand[1]) * (load(G.th[0][1] + id) - all(G.level[1])), weight);
    const F mass = al + (one - al) * th;
    const Ctl &c = *G.ctl;
    F r[3], s[3], p[3];
    for (int e = 0; e < 3; e++) r[e] = centreRow(e, i, cc) - all(G.rc[e]);
    for (int e = 0; e < 3; e++) { const int m = (e + 1) % 3, o = (e + 2) % 3; s[e] = all(c.fw[m]) * r[o] - all(c.fw[o]) * r[m]; }
    for (int e = 0; e < 3; e++) {
        const int m = (e + 1) % 3, o = (e + 2) % 3;
        const F turn = (all(c.fw[m]) * s[o] - all(c.fw[o]) * s[m]) + (all(c.fwd[m]) * r[o] - all(c.fwd[o]) * r[m]);
        p[e] = fluxRow(e, id) * (weight * all(c.fg[e]) - mass * turn);
    }
    if constexpr (SHAPED) in = in & (capRow(id) != none());
    storeRounded(to, in, add3(p[0], p[1], p[2]) * all(1073741824.f));
    M opens = where(false);
    for (int e = 0; e < (G.three ? 3 : 2); e++) for (int h = 0; h < 2; h++) if (G.side[2 * e + h] == OPEN) opens = opens | atSide(e, h, i, cc);
    for (unsigned b = bits(opens & in); b; b &= b - 1) {
        const int w = __ffs((int)b) - 1, at[3] = {i + w, cc[1], cc[2]};
        to[w] -= gasOut(id + w, at, liquid(0)[id + w], thin);
    }
}
FROM long long sumOf(const long long *v, int n) { long long s = 0; for (int m = 0; m < n; m++) s += v[m]; return s; }

TWIN(pressureSetupTwin) {
    const Level &l = G.L[0];
    const Ctl &c = *G.ctl;
    const int nd = G.three ? 3 : 2, n = (int)(grid[0] * grid[1] * grid[2]);
    const F scale = all(G.hmin * G.hmin / c.fkick);
    eachBlock(p, grid, first, last, [&](const Place &w) {
        double v[4][LANES + W];
        for (auto &q : v) for (double &x : q) x = 0.0;
        cellRows(l, w, [&](int y, int j, int k, int i0, int i1) {
            const Beside b(l, j, k);
            const int cc[3] = {i0, j, k};
            for (int i = i0; i < i1; i += W) {
                const int id = i + l.s[1] * j + l.s[2] * k, at = BX * y + i - i0;
                const M in = below(i, i1);
                const F D = diagonalRow(l, id), al = load(liquid(0) + id), pr = load(G.p + id);
                store(l.di + id, in, only(D > none(), all(1.f) / D));
                F dv[3] = {none(), none(), none()}, wall = none();
                for (int d = 0; d < nd; d++) {
                    const int up = id + l.s[d];
                    dv[d] = (load(G.q[1][d] + up) * openRow(d, up) - load(G.q[1][d] + id) * openRow(d, id)) * all(G.rh[d]);
                    for (int h = 0; h < 2; h++) {
                        if (G.side[2 * d + h] != OPEN) continue;
                        const M side = in & atSide(d, h, i, cc);
                        if (any(side)) wall = pick(side, wall + eachLane(side, [&](int m) { return l.b[d][(h ? up : id) + m] * openPressure(c, d, h, i + m, j, k, liquid(0)[id + m]); }), wall);
                    }
                }
                F div = add3(dv[0], dv[1], dv[2]);
                if constexpr (CLOSED) {
                    const F cap = capRow(id), room = only((al < all(0.5f)) & (cap > none()), (all(1.f) - al) * cap);
                    const F made = load(G.src + id) * all(c.gas.flow) - all(c.gas.sink) * room;
                    store(G.phi + id, in, made);
                    div = div - made;
                }
                const F rhs = wall - scale * div, r = rhs - outflow(l, b, id, i, pr, [&](int m) { return load(G.p + m); });
                store(l.r + id, in, r);
                storeProduct(v[0] + at, in, r, r);
                storeProduct(v[1] + at, in, rhs, rhs);
                if (G.sealed) { storeProduct(v[2] + at, in, D, pr); storeProduct(v[3] + at, in, D, all(1.f)); }
            }
        });
        for (int q = 0; q < (G.sealed ? 4 : 2); q++) G.part[w.block + q * n] = blockTree(v[q], LANES, Add());
    });
}

TWIN(projectTwin) {
    const Level &l = G.L[0];
    const Ctl &c = *G.ctl;
    const int nd = G.three ? 3 : 2, top = G.three ? l.n[2] : 0;
    const float *a = liquid(0);
    eachBlock(p, grid, first, last, [&](const Place &w) {
        const int i0 = w.bx * BX, k = w.k;
        if (k > top) return;
        for (int y = 0; y < BY && w.by * BY + y <= l.n[1]; y++) {
            const int j = w.by * BY + y, cc[3] = {i0, j, k};
            for (int i = i0; i < min(i0 + BX, l.n[0] + 1); i += W) {
                const int id = i + l.s[1] * j + l.s[2] * k;
                // The faces of the open sides are the source's.
                M open = where(false);
                for (int e = 0; e < nd; e++) {
                    if (G.side[2 * e] == OPEN) open = open | (e == 0 ? atPlace(i, 0) : where(cc[e] == 0));
                    if (G.side[2 * e + 1] == OPEN) open = open | (e == 0 ? atPlace(i, l.n[0]) : where(cc[e] == l.n[e]));
                }
                open = open & below(i, l.n[0] + 1);
                if (any(open)) byLanes<project>(w, i - i0, y, open);
                for (int e = 0; e < nd; e++) {
                    if ((e != 1 && j >= l.n[1]) || (e != 2 && k >= l.n[2])) continue;
                    const M in = below(i, l.n[0] + (e == 0)) & ~open;
                    const int se = l.s[e], ne = l.n[e], at = cc[e];
                    float *half = halfStep(e) + id;
                    const M ends = e == 0 ? atPlace(i, 0) | atPlace(i, ne) : where(at == 0 || at == ne);
                    M flows = in & ~ends;
                    F share = all(1.f);
                    if constexpr (SHAPED) { share = load(G.open[e] + id); flows = flows & (share != none()); }
                    if (!any(flows)) {
                        store(half, in, all(NOT_LIQUID));
                        store(G.q[0][e] + id, in, none());
                        store(G.U[e] + id, in, none());
                        continue;
                    }
                    F b = load(l.b[e] + id);
                    if constexpr (SHAPED) b = b / share;
                    const F u = load(G.q[1][e] + id) - all((c.fkick / (G.hmin * G.hmin)) * G.h[e]) * (b * (load(G.p + id) - load(G.p + id - se)));
                    const F aP = load(a + id - se), aN = load(a + id);
                    F af;
                    if constexpr (SHAPED) { const F cP = load(G.cap + id - se), cN = load(G.cap + id); af = (cP * aP + cN * aN) / (cP + cN); }
                    else af = all(0.5f) * (aP + aN);
                    const M wet = flows & (af >= all(0.5f));
                    const F gain = all((float)(0.5 * c.dt / c.kick)) * (u - load(G.q[0][e] + id));
                    store(half, in, pick(wet, gain, all(NOT_LIQUID)));
                    store(G.q[0][e] + id, in, only(flows, u + only(wet, gain * (af * all(G.rho1) / mixedMass(af)))));
                    store(G.U[e] + id, in, only(flows, u * share));
                }
            }
        }
    });
}

TWIN(courantTwin) {
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, n = (int)(grid[0] * grid[1] * grid[2]);
    eachBlock(p, grid, first, last, [&](const Place &w) {
        double left_[LANES + W] = {};
        F fast = none(), most = none();
        long long power = 0, asked = 0;
        cellRows(l, w, [&](int y, int j, int k, int i0, int i1) {
            const int cc[3] = {i0, j, k};
            for (int i = i0; i < i1; i += W) {
                const int id = i + l.s[1] * j + l.s[2] * k;
                const M in = below(i, i1);
                const F cap = capRow(id), a = load(liquid(0) + id), big = all(1e30f);
                F s[3] = {none(), none(), none()}, dv[3] = {none(), none(), none()}, top = none();
                for (int d = 0; d < nd; d++) {
                    const F lo = load(G.U[d] + id), hi = load(G.U[d] + id + l.s[d]), al = fabsf(lo), ah = fabsf(hi);
                    dv[d] = (hi - lo) * all(G.rh[d]);
                    F m = fmaxf(al, ah), v = m;
                    const M inner = in & (d == 0 ? ~atPlace(i, 0) : where(cc[d] > 0));
                    F af = none();
                    if (d == 0 || cc[d] > 0) {
                        const F below_ = load(liquid(0) + id - l.s[d]);
                        if constexpr (SHAPED) {
                            const F cP = load(G.cap + id - l.s[d]);
                            af = only(inner & (load(G.open[d] + id) > none()), (cP * below_ + cap * a) / (cP + cap));
                        } else af = only(inner, all(0.5f) * (below_ + a));
                    }
                    // what `project` could not lend: next to the liquid
                    for (unsigned b = bits((af > all(MIXED_EPS)) & (af < all(0.5f)) & in); b; b &= b - 1) {
                        const int c = __ffs((int)b) - 1, at[3] = {i + c, j, k};
                        float f[W];
                        store(f, af);
                        if constexpr (SHAPED) G.q[0][d][id + c] = G.U[d][id + c] / G.open[d][id + c] + lent(f[c], at, d, id + c);
                        else G.q[0][d][id + c] = G.U[d][id + c] + lent(f[c], at, d, id + c);
                    }
                    if constexpr (SHAPED) {
                        const F o = load(G.open[d] + id), q = load(G.open[d] + id + l.s[d]);
                        v = fmaxf(only(o > none(), al / o), only(q > none(), ah / q));
                        m = pick(cap < all(1.f), only(cap > none(), all(0.5f) * (al + ah) / cap), m);
                    }
                    s[d] = m * all(G.rh[d]);
                    top = pick(v > top, v, top);
                    top = pick(v < big, top, big);
                }
                F sum = add3(s[0], s[1], s[2]);
                sum = only(in, pick(sum < big, sum, big));
                fast = pick(sum > fast, sum, fast);
                top = only(in, top);
                most = pick(top > most, top, most);
                F pr = load(G.p + id);
                if (G.sealed) pr = pr - all((float)G.ctl->p_level);
                if constexpr (SHAPED) pr = pick(cap == none(), none(), pr);
                if (SHAPED || G.sealed) store(G.p + id, in, pr);
                const F div = add3(dv[0], dv[1], dv[2]), of = CLOSED ? load(G.phi + id) : none();
                storeSquare(left_ + BX * y + (i - i0), in, div, of);
                long long v[W];
                if constexpr (CLOSED) { storeRounded(v, in, of * all(1099511627776.f)); asked += sumOf(v, W); }
                if (G.heat) { powerRow(v, in, id, i, cc); power += sumOf(v, W); }
            }
        });
        float v[W], q[W];
        store(v, fast);
        store(q, most);
        for (int m = 1; m < W; m++) { v[0] = v[m] > v[0] ? v[m] : v[0]; q[0] = q[m] > q[0] ? q[m] : q[0]; }
        G.part[w.block] = v[0];
        G.part[w.block + n] = q[0];
        G.part[w.block + 2 * n] = blockTree(left_, LANES, Add());
        if (!G.heat) return;
        G.ipart[w.block] = power;
        if constexpr (CLOSED) G.ipart[w.block + n] = asked;
    });
}

TWIN(tankSumsTwin) {
    const Level &l = G.L[0];
    const int n = (int)(grid[0] * grid[1] * grid[2]), many = sumsOf();
    eachBlock(p, grid, first, last, [&](const Place &w) {
        long long all_[M_ALL] = {};
        const Frac f = frac(G.a[0]);
        cellRows(l, w, [&](int, int j, int k, int i0, int i1) {
            const int cc[3] = {i0, j, k}, sy = l.s[1], sz = l.s[2];
            const float *a = G.a[0];
            for (int i = i0; i < i1; i += W) {
                const int id = i + sy * j + sz * k;
                const F cap = capRow(id), al = load(liquid(0) + id);
                M in = below(i, i1);
                if constexpr (SHAPED) in = in & (cap > none());
                if (!any(in)) continue;
                long long v[W];
                storeRounded(v, in, al * cap * all(16777216.f));
                long long s0 = 0, s1 = 0;
                for (int m = 0; m < W; m++) { s0 += v[m]; s1 += v[m] * (2 * (i + m) + 1); }
                all_[0] += s0; all_[1] += s1; all_[2] += s0 * (2 * j + 1); all_[3] += s0 * (2 * k + 1);
                if constexpr (SHAPED) {
                    if (!G.heat || G.ctl->step == 0)
                        for (unsigned b = bits(in); b; b &= b - 1) { const int c = __ffs((int)b) - 1; all_[4] += llrintf(shownArea(f, i + c, j, k, id + c) * G.hmin * 1048576.f); }
                    for (unsigned b = bits(in & ~upTo(G.slot + id, -1)); b; b &= b - 1) {
                        const int c = __ffs((int)b) - 1;
                        all_[M_WET] += llrintf(liquid(0)[id + c] * G.wall[G.slot[id + c]].area * G.hmin * 1048576.f);
                    }
                } else {
                    const F gx = (pick(atPlace(i, l.n[0] - 1), load(a + id), load(a + id + 1)) - pick(atPlace(i, 0), load(a + id), load(a + id - 1))) * all(0.5f * G.rh[0]);
                    const F gy = (load(a + id + (j < l.n[1] - 1 ? sy : 0)) - load(a + id - (j > 0 ? sy : 0))) * all(0.5f * G.rh[1]);
                    const F gz = G.three ? (load(a + id + (k < l.n[2] - 1 ? sz : 0)) - load(a + id - (k > 0 ? sz : 0))) * all(0.5f * G.rh[2]) : none();
                    storeRounded(v, in, sqrtf(add3(gx * gx, gy * gy, gz * gz)) * all(G.hmin) * cap * all(1048576.f));
                    all_[4] += sumOf(v, W);
                }
                const F over = fmaxf(fmaxf(-al, al - all(1.f)), none());
                if (any(in & (over > none()))) {
                    storeRounded(v, in, over * all(1.099511627776e12f));
                    for (int m = 0; m < W; m++) all_[5] = max(all_[5], v[m]);
                }
                if (G.heat) {
                    const F u[3] = {speedRow(0, id), speedRow(1, id), speedRow(2, id)}, e = all(0.5f) * add3(u[0] * u[0], u[1] * u[1], u[2] * u[2]);
                    storeRounded(v, in, (al + (all(1.f) - al) * all(G.rho2 / G.rho1)) * cap * e * all(1073741824.f));
                    all_[M_KINETIC] += sumOf(v, W);
                    storeRounded(v, in, al * cap * e * all(1073741824.f));
                    all_[M_LIQUID] += sumOf(v, W);
                    powerRow(v, in, id, i, cc);
                    all_[M_POWER] += sumOf(v, W);
                }
            }
        });
        for (int m = 0; m < many; m++) G.ipart[w.block + m * n] = all_[m];
    });
}

// Where a block is asleep nothing changes and the cells are counted alone.
TWIN(evaporateTwin) {
    const Level &l = G.L[0];
    const int n = (int)(grid[0] * grid[1] * grid[2]);
    const unsigned block[3] = {BX, BY, 1};
    eachBlock(p, grid, first, last, [&](const Place &w) {
        if (G.awake[w.block]) return run<evaporate, LAST_FIRST>(p, grid, block, w.block, w.block + 1);
        long long sum[4] = {};
        cellRows(l, w, [&](int, int j, int k, int i0, int i1) {
            for (int i = i0; i < i1; i += W) {
                const int id = i + l.s[1] * j + l.s[2] * k;
                const F cap = capRow(id), al = load(liquid(0) + id);
                M in = below(i, i1);
                if constexpr (SHAPED) in = in & (cap > none());
                long long v[W];
                for (int ph = 0; ph < 2; ph++) {
                    const F s = shareRow(ph, al), t = load(G.th[0][ph] + id);
                    const M has = in & ~(s <= all(1e-7f));
                    if (any(has)) { storeRounded(v, has, s * cap * t * all(268435456.f)); sum[ph] += sumOf(v, W); }
                    if (ph == 0 && any(in & (al > all(0.5f)))) {
                        storeRounded(v, in & (al > all(0.5f)), (CLOSED ? t - all(G.ctl->gas.surf[0]) : t) * all(268435456.f));
                        for (int m = 0; m < W; m++) sum[3] = max(sum[3], v[m]);
                    }
                }
                if constexpr (CLOSED) { storeRounded(v, in, only((al < all(0.5f)) & (cap > none()), (all(1.f) - al) * cap) * all(16777216.f)); sum[2] += sumOf(v, W); }
            }
        });
        auto put = [&](int part, long long v) { G.ipart[w.block + part * n] = v; };
        put(H_CONTENT1, sum[0]); put(H_CONTENT2, sum[1]);
        put(H_CARRIED1, 0); put(H_CARRIED2, 0); put(H_OWED, 0);
        if constexpr (CLOSED) { put(H_MADE, 0); put(H_ROOM, sum[2]); }
        put(H_WARM, sum[3]);
    });
}
