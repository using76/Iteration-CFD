// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The twins of the flow's own kernels: predictor, liquidFlux, transport and
// transportHeat, as twins.h has those of the pressure. The names are those of
// uf.cu's `predict` and `sweep`, whose far side, a whole cell with nothing but
// whole cells round it, is all that these kernels do.
#pragma once
#include "twins.h"

FROM F mixedMass(F al) { return all(G.rho2) + all(G.rho1 - G.rho2) * al; }
FROM F viscosity(F al) { return all(G.mu2) + all(G.mu1 - G.mu2) * al; }
FROM M isMixed(F al) { return (al > all(MIXED_EPS)) & (al < all(1.f - MIXED_EPS)); }
FROM F capRow(int id) { if constexpr (SHAPED) return load(G.cap + id); else return all(1.f); }
FROM F openRow(int d, int id) { if constexpr (SHAPED) return load(G.open[d] + id); else return all(1.f); }
// isClear of a row's `slot`.
FROM M clearFor(int kernel, const int *slot) { return upTo(slot, WHOLE) & clearBit(slot, kernel); }
// The lanes of a row of faces or cells that a kernel over all cells is to do.
FROM M doneHere(int kernel, int c, int i) {
    const M in = below(i, G.L[0].n[0] + 1);
    if constexpr (SHAPED) return in & clearFor(kernel, G.slot + c);
    else return in;
}
FROM F limited(F a, F b) {
    const F m = fminf(all(2.f) * fminf(fabsf(a), fabsf(b)), all(0.5f) * fabsf(a + b));
    return only(a * b > none(), pick(a > none(), m, -m));
}
FROM F minmod(F a, F b) { return only(a * b > none(), pick(fabsf(a) < fabsf(b), a, b)); }
// `where` for the places x + o along an axis of n: uniform in a row, or along it.
FROM M within(bool along, int x, int o, int n) { return along ? below(x + o, n) & ~below(x, -o) : where(x + o >= 0 && x + o < n); }

// ==========================================================================
//  liquidFlux
// ==========================================================================

TWIN(liquidFluxTwin) {
    const Level &l = G.L[0];
    const int d = *(const int *)p[0], src = *(const int *)p[1], start_ = *(const int *)p[2], s = l.s[d], n = l.n[d];
    const float *a = liquid(src);
    const F rate = all(G.ctl->lam * G.rh[d]);
    eachBlock(p, grid, first, last, [&](const Place &w) {
        const int i0 = w.bx * BX, iN = l.n[0] + (d == 0);
        if (w.k >= l.n[2] + (d == 2) || i0 >= iN) return;
        for (int y = 0; y < BY; y++) {
            const int j = w.by * BY + y, at = d == 1 ? j : w.k;
            if (j >= l.n[1] + (d == 1)) break;
            const bool ends = d != 0 && ((at == 0 && G.side[2 * d] == OPEN) || (at == n && G.side[2 * d + 1] == OPEN));
            for (int i = i0; i < min(i0 + BX, iN); i += W) {
                const int c = i + l.s[1] * j + l.s[2] * w.k;
                const M in = below(i, iN);
                const F lam = load(G.U[d] + c) * rate, v = fabsf(lam);
                const M hi = lam > none(), moves = in & (lam != none());
                // the donor, and whether it is in the mesh
                const M from = d == 0 ? pickMask(hi, ~atPlace(i, 0), below(i, n)) : pickMask(hi, where(at > 0), where(at < n));
                const F al = pick(hi, load(a + c - (d == 0 || at > 0 ? s : 0)), load(a + c));
                M bySource = moves & from & isMixed(al);
                if (d == 0) bySource = bySource | (moves & ((G.side[0] == OPEN ? atPlace(i, 0) : where(false)) | (G.side[1] == OPEN ? atPlace(i, n) : where(false))));
                else if (ends) bySource = moves;
                const F size = only(al >= all(1.f - MIXED_EPS), v);
                const F flux = only(moves & from, pick(hi, size, -size));
                store(G.F + c, in & ~bySource, flux);
                if (start_) { // the phase of the cells
                    const unsigned here = bits(in & (d == 0 ? below(i, n) : where(at < n))), wet = bits(load(a + c) >= all(0.5f));
                    for (int m = 0; m < W; m++) if (here >> m & 1) {
                        unsigned char q = wet >> m & 1;
                        if constexpr (CLOSED) q |= (q && G.phi[c + m] != 0.f ? 2 : 0) | (G.src[c + m] != 0.f ? 4 : 0);
                        G.c[c + m] = q;
                    }
                }
                if (any(bySource)) byLanes<liquidFlux>(w, i - i0, y, bySource);
            }
        }
    });
}

// ==========================================================================
//  predictor
// ==========================================================================

TWIN(predictorTwin) {
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, top = G.three ? l.n[2] : 0;
    const float *__restrict a = liquid(0);
    const Ctl &c = *G.ctl;
    const bool start_ = !(c.dt_prev > 0.0);
    const bool turns = c.fw[0] != 0.f || c.fw[1] != 0.f || c.fw[2] != 0.f || c.fwd[0] != 0.f || c.fwd[1] != 0.f || c.fwd[2] != 0.f;
    eachBlock(p, grid, first, last, [&](const Place &w) {
        const int i0 = w.bx * BX, j0 = w.by * BY, k = w.k;
        if (k > top || i0 > l.n[0]) return;
        // One over the viscosity of the cells round the block, for edgeMu.
        float thin[3][BY + 2][BX + 2 + W];
        for (int kk = 0; kk < 3; kk++) for (int jj = 0; jj < BY + 2; jj++) {
            const int J = j0 + jj - 1, K = k + kk - 1;
            if (J < 0 || J >= l.n[1] || K < 0 || K >= l.n[2]) continue;
            for (int i = 0; i < BX + 2; i += W)
                store(thin[kk][jj] + i, all(1.f) / (all(G.mu2) + all(G.mu1 - G.mu2) * fminf(fmaxf(load(a + i0 - 1 + i + l.s[1] * J + l.s[2] * K), none()), all(1.f))));
        }
        for (int y = 0; y < BY && j0 + y <= l.n[1]; y++) {
            const int j = j0 + y, cc[3] = {i0, j, k};
            for (int e = 0; e < nd; e++) {
                if ((e != 1 && j >= l.n[1]) || (e != 2 && k >= l.n[2])) continue;
                const int se = l.s[e], ne = l.n[e], at = cc[e];
                const float *__restrict u = G.q[0][e];
                float *__restrict b = G.L[0].b[e], *__restrict to = G.q[1][e];
                for (int i = i0; i < min(i0 + BX, l.n[0] + (e == 0)); i += W) {
                    const int id = i + l.s[1] * j + l.s[2] * k, x0 = i - i0 + 1;
                    const M in = doneHere(FORCES, id, i) & below(i, l.n[0] + (e == 0));
                    if (!any(in)) continue;
                    const M low = e == 0 ? atPlace(i, 0) : where(at == 0), high = e == 0 ? atPlace(i, ne) : where(at == ne), inner = ~(low | high);
                    const M wall = (G.side[2 * e] == WALL ? low : where(false)) | (G.side[2 * e + 1] == WALL ? high : where(false));
                    const M open = (G.side[2 * e] == OPEN ? low : where(false)) | (G.side[2 * e + 1] == OPEN ? high : where(false));
                    if (!any(in & ~wall)) { store(b + id, in, none()); store(to + id, in, none()); continue; }
                    // Cells below and above the face; on a side both are the one inside.
                    auto lowCell = [&](const float *f) { return e == 0 ? pick(low, load(f + id), load(f + id - 1)) : load(f + (at > 0 ? id - se : id)); };
                    auto highCell = [&](const float *f) { return e == 0 ? pick(high, load(f + id - 1), load(f + id)) : load(f + (at < ne ? id : id - se)); };
                    const F aP = lowCell(a), aN = highCell(a), beta = all(1.f) / mixedMass(all(0.5f) * (aP + aN));
                    store(b + id, in, only(~wall, all(G.w[e]) * pick(open, all(2.f) * beta, beta)));
                    F x[3];
                    for (int o = 0; o < 3; o++) x[o] = o == 0 ? all(0.5f) * oddInts(2 * i + 1 - l.n[0]) * all(G.h[0]) : all(centreOf(o, cc[o]));
                    x[e] = ((e == 0 ? fromInts(i) : all((float)at)) - all(0.5f * ne)) * all(G.h[e]);
                    F acc = none();
                    const M jumps = in & inner & (aP != aN);
                    if (any(jumps)) {
                        const F wP = only(isMixed(aP), aP * (all(1.f) - aP)), wN = only(isMixed(aN), aN * (all(1.f) - aN)), sum = wP + wN;
                        const F r0 = x[0] - all(G.rc[0]), r1 = x[1] - all(G.rc[1]), r2 = x[2] - all(G.rc[2]);
                        const F f0 = all(c.fw[1]) * r2 - all(c.fw[2]) * r1, f1 = all(c.fw[2]) * r0 - all(c.fw[0]) * r2, f2 = all(c.fw[0]) * r1 - all(c.fw[1]) * r0;
                        const F here = (add3(all(c.fg[0]) * x[0], all(c.fg[1]) * x[1], all(c.fg[2]) * x[2]) + all(0.5f) * add3(f0 * f0, f1 * f1, f2 * f2)) - all(c.phi0);
                        const F mean = (only(wP > none(), wP * lowCell(G.phi)) + only(wN > none(), wN * highCell(G.phi))) / sum;
                        const F jump = pick(sum > none(), mean, here) * (aN - aP);
                        acc = only(jumps, acc - (jump * all(G.rho1 - G.rho2)) * (beta * all(G.rh[e])));
                    }
                    if (turns) {
                        const int f = (e + 1) % 3, g = (e + 2) % 3;
                        auto at4 = [&](int d) {
                            if (d == 2 && !G.three) return none();
                            const float *v = start_ ? G.q[0][d] : midKick(d), *up = v + l.s[d];
                            return all(0.25f) * ((lowCell(v) + lowCell(up)) + (highCell(v) + highCell(up)));
                        };
                        acc = acc - (all(c.fwd[f]) * (x[g] - all(G.rc[g])) - all(c.fwd[g]) * (x[f] - all(G.rc[f])));
                        acc = acc - all(2.f) * (all(c.fw[f]) * at4(g) - all(c.fw[g]) * at4(f));
                    }
                    const F u0 = load(u + id);
                    F visc = none();
                    if (any(in & inner)) {
                        const int kP = 1 - (e == 2), jP = y + 1 - (e == 1), xP = x0 - (e == 0);
                        const F tP = load(thin[kP][jP] + xP), tN = load(thin[1][y + 1] + x0), here = tP + tN;
                        visc = all(2.f * G.rh[e] * G.rh[e]) * (viscosity(aN) * (load(u + id + se) - u0) - viscosity(aP) * (u0 - load(u + id - se)));
                        for (int d = 0; d < nd; d++) {
                            if (d == e) continue;
                            const int sd = l.s[d], ad = cc[d], n = l.n[d], P = id - se;
                            const float *v = G.q[0][d];
                            const F rd = all(G.rh[d]), re = all(G.rh[e]);
                            auto round = [&](int o) { // the two cells beside those of the face, o along d
                                return load(thin[kP + (d == 2 ? o : 0)][jP + (d == 1 ? o : 0)] + xP + (d == 0 ? o : 0)) + load(thin[1 + (d == 2 ? o : 0)][y + 1 + (d == 1 ? o : 0)] + x0 + (d == 0 ? o : 0));
                            };
                            F lo = none(), hi = none();
                            if (d == 0) {
                                const M edge = atPlace(i, 0), end = atPlace(i, n - 1);
                                lo = all(4.f) / (here + pick(edge, here, round(-1))) * ((u0 - pick(edge, -u0, load(u + id - 1))) * rd + (load(v + id) - load(v + P)) * re);
                                hi = all(4.f) / (here + pick(end, here, round(1))) * ((pick(end, -u0, load(u + id + 1)) - u0) * rd + (load(v + id + 1) - load(v + P + 1)) * re);
                                if (G.side[0] != WALL) lo = only(~edge, lo);
                                if (G.side[1] != WALL) hi = only(~end, hi);
                            } else {
                                if (ad > 0 || G.side[2 * d] == WALL)
                                    lo = all(4.f) / (here + (ad > 0 ? round(-1) : here)) * ((u0 - (ad > 0 ? load(u + id - sd) : -u0)) * rd + (load(v + id) - load(v + P)) * re);
                                if (ad < n - 1 || G.side[2 * d + 1] == WALL)
                                    hi = all(4.f) / (here + (ad < n - 1 ? round(1) : here)) * (((ad < n - 1 ? load(u + id + sd) : -u0) - u0) * rd + (load(v + id + sd) - load(v + P + sd)) * re);
                            }
                            visc = visc + rd * (hi - lo);
                        }
                        visc = only(inner, visc);
                    }
                    store(to + id, in, only(~wall, u0 + all(c.fkick) * (acc + visc * beta)));
                }
            }
        }
    });
}

// ==========================================================================
//  transport and transportHeat
// ==========================================================================

// What a sweep along d reads along its rows: the places -2..2 from a lane.
struct Way5 {
    int off[5];
    M has[5]; // is it a cell
    __forceinline Way5(int d, int s, int n, int x, int i) {
        for (int o = -2; o <= 2; o++) {
            has[o + 2] = within(d == 0, d == 0 ? i : x, o, n);
            off[o + 2] = d == 0 || (x + o >= 0 && x + o < n) ? o * s : 0;
        }
    }
};
FROM F shareRow(int ph, F a) {
    if constexpr (CLOSED) if (ph) return fmaxf(all(1.f) - a, none());
    return ph ? all(1.f) - a : a;
}
// `carried`, but for a side that states a T (that is `booked`): through the low (b = -1) or the high (b = 0) face.
struct Column5 { F th[5], in[5], held[3]; }; // T, shareIn; share by capAt at -1, 0, 1
FROM F carriedRow(const Column5 &q, const Way5 &w, int ph, int b, F f) {
    const M fwd = f > none();
    const F t = pick(fwd, q.th[b + 2], q.th[b + 3]), v = pick(fwd, q.held[b + 1], q.held[b + 2]);
    const F co = pick(v > none(), fminf(all(1.f), fabsf(f) / v), all(1.f));
    const F tu = pick(fwd, q.th[b + 1], q.th[b + 4]), td = pick(fwd, q.th[b + 3], q.th[b + 2]);
    const M u = pick(fwd, q.in[b + 1], q.in[b + 4]) > all(MIXED_EPS), d = pick(fwd, q.in[b + 3], q.in[b + 2]) > all(MIXED_EPS);
    const F above = CLOSED ? t - all(G.ctl->gas.surf[ph]) : t;
    const F s = pick(u & d, all(0.5f) * limited(t - tu, td - t), pick(d, minmod(td - t, above), only(u, minmod(t - tu, -above))));
    const M ends = ~(pickMask(fwd, w.has[b + 1], w.has[b + 4]) & pickMask(fwd, w.has[b + 3], w.has[b + 2]));
    // From outside, where nothing is stated there, what is inside comes.
    const M outside = ~pickMask(fwd, w.has[b + 2], w.has[b + 3]);
    return pick(outside, td, pick(ends, t, t + (all(1.f) - co) * s));
}

// The phases' temperatures after a sweep, of the cells in `cells`, whose
// fractions are then `an`. Of the far side, or of cells near a wall.
template <bool far> FROM void put(float *p, M m, F a) { if constexpr (far) store(p, m, a); else storeAlone(p, m, a); }
template <bool far> FROM void heatRow(int d, int src, int start_, int id, int i, int x, M cells, F an) {
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, sd = l.s[d], n = l.n[d];
    const float *__restrict a = liquid(src), *__restrict fl_ = G.F, *__restrict U = G.U[d];
    const float lam0 = G.ctl->lam, each = lam0 / (float)nd;
    const F lam = all(lam0 * G.rh[d]), one = all(1.f);
    const F ac = load(a + id), f0 = load(fl_ + id), f1 = load(fl_ + id + sd), ul = load(U + id) * lam, uh = load(U + id + sd) * lam;
    const M wet = anyBit(G.c + id, CLOSED ? 1 : 255);
    F t0;
    if (start_) {
        t0 = pick(wet, load(G.th[src][0] + id), load(G.th[src][1] + id));
        put<far>(G.th0 + id, cells, t0);
    } else t0 = load(G.th0 + id);
    F gone = none(), fresh = none();
    if constexpr (CLOSED) {
        const M some = anyBit(G.c + id, 4);
        if (any(some)) gone = only(some, (load(G.src + id) * all(G.ctl->gas.flow)) * all(each));
        fresh = fmaxf(gone, none());
    }
    const Way5 way(d, sd, n, x, i);
    for (int ph = 0; ph < 2; ph++) {
        const F v1 = far ? shareRow(ph, an) : shareRow(ph, an) * capRow(id), fl = ph ? ul - f0 : f0, fh = ph ? uh - f1 : f1;
        const M work = cells & ~((v1 <= all(1e-7f)) & (fl == none()) & (fh == none()));
        if (!any(work)) continue;
        const float *__restrict th = G.th[src][ph];
        const M big = ph ? ~wet : wet;
        const F t = load(th + id), own0 = pick(big, t0, t), steam = CLOSED && ph ? fresh : none();
        F dil = only(big, uh - ul);
        if constexpr (CLOSED) dil = only(big, (uh - ul) - gone) + (ph ? gone - fresh : none());
        Column5 q;
        for (int o = 0; o < 5; o++) q.th[o] = load(th + id + way.off[o]);
        M flat = ~(v1 > all(1e-9f)) | (way.has[0] & way.has[4] & (own0 == t) & (q.th[1] == t) & (q.th[3] == t) & (q.th[0] == t) & (q.th[4] == t));
        if constexpr (CLOSED) flat = ~(v1 > all(1e-9f)) | (flat & (steam == none()));
        F to = t;
        if (any(work & ~flat)) {
            for (int o = 0; o < 5; o++) {
                F s = shareRow(ph, load(a + id + way.off[o]));
                if constexpr (SHAPED) {
                    const F cap = load(G.cap + id + way.off[o]);
                    if (o > 0 && o < 4) q.held[o - 1] = s * cap;
                    s = pick(cap == none(), none(), s);
                } else if (o > 0 && o < 4) q.held[o - 1] = s * one;
                q.in[o] = s;
            }
            const F v0 = shareRow(ph, ac), at = all(surfaceT(ph));
            const float g = kdOf(ph) * G.ctl->lam * G.rh[d] * G.rh[d], mixed = g * mixOf(ph);
            F lo = fminf(t, at), hi = fmaxf(t, at), r = none(), gain[2] = {none(), none()};
            auto seen = [&](M m, F q) { lo = pick(m, fminf(lo, q), lo); hi = pick(m, fmaxf(hi, q), hi); };
            for (int e = 0; e < 2; e++) {
                const int o = e ? 3 : 1;
                F b = fminf(q.in[o], v0);
                if constexpr (SHAPED) b = b * load(G.open[d] + id + (e ? sd : 0));
                const M some = way.has[o] & (b > all(MIXED_EPS));
                seen(some, q.th[o]);
                gain[e] = only(some, all(mixed) * b * (q.th[o] - t));
            }
            const M fhs = fh != none(), fls = fl != none(), dils = dil != none();
            { const F c = carriedRow(q, way, ph, 0, fh); seen(fhs, c); r = only(fhs, fh * (c - t)); }
            { const F c = carriedRow(q, way, ph, -1, fl); seen(fls, c); r = pick(fls, r - fl * (c - t), r); }
            seen(dils, own0);
            r = pick(dils, r - dil * (own0 - t), r);
            if constexpr (CLOSED) r = r + steam * (t - at);
            to = pick(flat, t, fminf(fmaxf(t + ((gain[0] + gain[1]) - r) / v1, lo), hi) + none() / v1);
        }
        put<far>(G.th[1 - src][ph] + id, work, to);
    }
}

// `val` of `sweep`, c places from the lane at q, which is place y - c along d.
FROM float placed(const float *q, bool same, int y, int c, int top, int d, int sd) {
    if (y >= 0 && y <= top) return q[c * sd];
    if (same) return q[(c + (y < 0 ? 0 : top) - y) * sd];
    const int m = y < 0 ? -1 - y : 2 * top + 1 - y;
    if (G.side[2 * d + (y > 0)] == OPEN || m < 0 || m > top) return 0.f;
    return -q[(c + m - y) * sd];
}

template <bool HEAT, auto SOURCE> static void sweepTwin(void *const *p, const unsigned *grid, const unsigned *, unsigned first, unsigned last) {
    const int d = *(const int *)p[0], src = *(const int *)p[1], start_ = HEAT ? *(const int *)p[2] : 0, end_ = *(const int *)p[HEAT ? 3 : 2];
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, sd = l.s[d], n = l.n[d];
    const float *__restrict a = liquid(src), *__restrict fl_ = G.F, *__restrict U = G.U[d];
    const float lam0 = G.ctl->lam, lamf = lam0 * G.rh[d], each = lam0 / (float)nd;
    const F lam = all(lamf), r1 = all(G.rho1), r2 = all(G.rho2), dr = all(G.rho1 - G.rho2), one = all(1.f);
    const bool back = end_ && G.ctl->pairs == 1;
    // `after` for the cells from c on, count of them.
    auto after = [&](int c, int count, float *A, float *D) {
        for (int m = 0; m < count; m += W) {
            const int q = c + m;
            const F Fl = load(fl_ + q), Fh = load(fl_ + q + sd), ul = load(U + q) * lam, uh = load(U + q + sd) * lam, ac = load(a + q);
            const M wet = anyBit(G.c + q, CLOSED ? 1 : 255);
            F an = pick(wet, one - ((one - ac) - ((uh - Fh) - (ul - Fl))), ac - (Fh - Fl)), add = (uh - ul) * pick(wet, r1, r2);
            if constexpr (CLOSED) {
                M odd = wet & anyBit(G.c + q, 2);
                if (any(odd)) {
                    const F v = load(G.phi + q) * all(each);
                    odd = odd & (v != none());
                    an = pick(odd, one - ((one - ac) - (((uh - Fh) - (ul - Fl)) - v)), an);
                    add = pick(odd, ((uh - ul) - v) * r1 + v * r2, add);
                }
            }
            store(A + m, an);
            store(D + m, add);
        }
    };
    auto massOf = [&](int c) { return load(fl_ + c) * dr + (load(U + c) * lam) * r2; };
    eachBlock(p, grid, first, last, [&](const Place &w) {
        const int i0 = w.bx * BX, j0 = w.by * BY, k = w.k, iN = min(i0 + BX, l.n[0] + 1);
        if (i0 > l.n[0] || k > (G.three ? l.n[2] : 0)) return;
        // After the sweep, of the cells of this block and of those below it along y and z; from i0 - 1 on.
        constexpr int WIDE = BX + 1 + W;
        float A[BY + 1][WIDE], D[BY + 1][WIDE], Az[BY][WIDE], Dz[BY][WIDE];
        bool made[BY + 1] = {}, below_[BY] = {};
        auto rowOf = [&](int y) { // -1 is the row before the block's
            if (made[y + 1]) return;
            made[y + 1] = true;
            after(i0 - 1 + l.s[1] * (j0 + y) + l.s[2] * k, iN - i0 + 1, A[y + 1], D[y + 1]);
        };
        for (int y = 0; y < BY && j0 + y <= l.n[1]; y++) {
            const int j = j0 + y, cc[3] = {i0, j, k}, x = cc[d], row = l.s[1] * j + l.s[2] * k;
            const bool cells = j < l.n[1] && k < l.n[2];
            // Heat through the ends of the row, for the books, is the source's.
            auto booked = [&](int side) { return HEAT && (G.side[side] == OPEN || G.tbc[side] == 1 || G.tbc[side] == 2); };
            const M ends = d != 0 && cells && ((x == 0 && booked(2 * d)) || (x == n - 1 && booked(2 * d + 1))) ? where(true) : where(false);
            for (int i = i0; i < iN; i += W) {
                const int id = i + row, m = i - i0;
                M in = doneHere(d, id, i);
                if (!any(in)) continue;
                const M cell = cells ? below(i, l.n[0]) : where(false);
                M bySource = ends & cell;
                if (d == 0 && cells) bySource = bySource | (booked(0) ? atPlace(i, 0) : where(false)) | (booked(1) ? atPlace(i, n - 1) : where(false));
                bySource = bySource & in;
                if (any(bySource)) byLanes<SOURCE>(w, m, y, bySource);
                in = in & ~bySource;
                if (!any(in)) continue;
                if (cells) {
                    rowOf(y);
                    const F an = load(A[y + 1] + m + 1);
                    if constexpr (SHAPED) store(G.real[1 - src] + id, in & cell, an);
                    store(G.a[1 - src] + id, in & cell, an);
                }
                if (HEAT && cells) heatRow<true>(d, src, start_, id, i, x, in & cell, load(A[y + 1] + m + 1));
                for (int e = 0; e < nd; e++) {
                    if ((e != 1 && j >= l.n[1]) || (e != 2 && k >= l.n[2])) continue;
                    const int se = l.s[e], ne = l.n[e], at = cc[e], top = e == d ? n : n - 1;
                    const M here = e == 0 ? in : in & below(i, l.n[0]);
                    if (!any(here)) continue;
                    const M low = e == 0 ? atPlace(i, 0) : where(at == 0), high = e == 0 ? atPlace(i, ne) : where(at == ne);
                    const M wall = (G.side[2 * e] == WALL ? low : where(false)) | (G.side[2 * e + 1] == WALL ? high : where(false));
                    float *__restrict to = G.q[1 - src][e] + id;
                    if (!any(here & ~wall)) {
                        store(to, here, none());
                        if (back) store(midKick(e) + id, here, none());
                        continue;
                    }
                    // The cells either side of the face, as they are after the sweep.
                    F aP, aN, dP, dN;
                    if (e == 0) {
                        rowOf(y);
                        const float *v = A[y + 1] + m, *g = D[y + 1] + m;
                        aP = pick(low, load(v + 1), load(v)); aN = pick(high, load(v), load(v + 1));
                        dP = pick(low, load(g + 1), load(g)); dN = pick(high, load(g), load(g + 1));
                    } else {
                        const float *vP, *gP, *vN, *gN;
                        if (at < ne) { rowOf(y); vN = A[y + 1] + m + 1; gN = D[y + 1] + m + 1; }
                        if (at == 0) { vP = vN; gP = gN; }
                        else if (e == 1) { rowOf(y - 1); vP = A[y] + m + 1; gP = D[y] + m + 1; }
                        else {
                            if (!below_[y]) { below_[y] = true; after(i0 + row - se, iN - i0, Az[y], Dz[y]); }
                            vP = Az[y] + m; gP = Dz[y] + m;
                        }
                        if (at == ne) { vN = vP; gN = gP; }
                        aP = load(vP); aN = load(vN); dP = load(gP); dN = load(gN);
                    }
                    F rho;
                    if constexpr (SHAPED) rho = all(0.5f) * (one * mixedMass(aP) + one * mixedMass(aN));
                    else rho = mixedMass(all(0.5f) * (aP + aN));
                    F ml, mh;
                    if (e == d) {
                        const F mid = massOf(id);
                        ml = only(~low, all(0.5f) * ((d == 0 || at > 0 ? massOf(id - sd) : none()) + mid));
                        mh = only(~high, all(0.5f) * (mid + (d == 0 || at < ne ? massOf(id + sd) : none())));
                    } else if (e == 0) {
                        const F m0 = massOf(id), m1 = massOf(id - 1), h0 = massOf(id + sd), h1 = massOf(id - 1 + sd);
                        ml = all(0.5f) * (pick(low, m0, m1) + pick(high, m1, m0));
                        mh = all(0.5f) * (pick(low, h0, h1) + pick(high, h1, h0));
                    } else {
                        const int P = at > 0 ? id - se : id, N = at < ne ? id : id - se;
                        ml = all(0.5f) * (massOf(P) + massOf(N));
                        mh = all(0.5f) * (massOf(P + sd) + massOf(N + sd));
                    }
                    // `val`: the velocities along d; beyond a wall they turn round.
                    const float *q = G.q[src][e] + id;
                    const F v0 = load(q);
                    F v[5];
                    if (d == 0 && (i < 2 || i + W + 2 > top)) {
                        float line[W + 4];
                        for (int c = -2; c < W + 2; c++) line[c + 2] = placed(q, e == d, i + c, c, top, d, 1);
                        for (int o = 0; o < 5; o++) v[o] = load(line + o);
                    } else for (int o = -2; o <= 2; o++) {
                        const int y_ = x + o;
                        if (d == 0 || (y_ >= 0 && y_ <= top)) v[o + 2] = load(q + o * sd);
                        else if (e == d) v[o + 2] = load(q + ((y_ < 0 ? 0 : top) - x) * sd);
                        else {
                            const int t = y_ < 0 ? -1 - y_ : 2 * top + 1 - y_;
                            v[o + 2] = G.side[2 * d + (y_ > 0)] == OPEN || t < 0 || t > top ? none() : -load(q + (t - x) * sd);
                        }
                    }
                    const F cl = all(0.5f) * (one - fminf(one, fabsf(ml) / rho)), ch = all(0.5f) * (one - fminf(one, fabsf(mh) / rho));
                    const F mid = v0 - v[1], up = v[3] - v0, turn = limited(mid, up);
                    const F fl = pick(ml > none(), v[1] + cl * limited(v[1] - v[0], mid), v0 - cl * turn);
                    const F fh = pick(mh > none(), v0 + ch * turn, v[3] - ch * limited(up, v[4] - v[3]));
                    const F r = only(mh != none(), mh * (fh - v0)) - only(ml != none(), ml * (fl - v0));
                    F out = v0 - r / (rho - all(0.25f) * (dP + dN));
                    if (back) {
                        const float *half = halfStep(e) + id;
                        const F af = all(0.5f) * (aP + aN), h = load(half);
                        const M still = h == all(NOT_LIQUID), lends = here & ~(low | high | wall) & (af > all(MIXED_EPS));
                        F loan = only(lends & ~still, h * (af * r1 / mixedMass(af)));
                        if (const unsigned b = bits(lends & still)) {
                            float s[W], f[W];
                            store(s, loan);
                            store(f, af);
                            for (int c = 0; c < W; c++) if (b >> c & 1) { const int at_[3] = {i + c, j, k}; s[c] = lent(f[c], at_, e, id + c); }
                            loan = load(s);
                        }
                        out = pick(low | high, out, out - loan);
                        if (G.mot.kind) store(midKick(e) + id, here, only(~wall, pick(still, out, all(0.5f) * (load(G.U[e] + id) + out) + h)));
                        else if (any(wall & here)) store(midKick(e) + id, here & wall, none());
                    }
                    store(to, here, only(~wall, out));
                }
            }
        }
    });
}

// ==========================================================================
//  transportNear and transportHeatNear
// ==========================================================================

// The cells near a wall are a list, sorted along x: those of it that lie in the
// same W cells of a row are done together, as `sweep`'s near side has them. The
// rest of such a row is another's, who may be at it now: `storeAlone`.
template <bool HEAT, auto SOURCE> static void nearTwin(void *const *p, const unsigned *grid, const unsigned *block, unsigned first, unsigned last) {
    const int d = *(const int *)p[0], src = *(const int *)p[1], start_ = HEAT ? *(const int *)p[2] : 0, end_ = *(const int *)p[HEAT ? 3 : 2];
    const Level &l = G.L[0];
    const int nd = G.three ? 3 : 2, sd = l.s[d], n = l.n[d];
    const float *__restrict a = liquid(src), *__restrict fl_ = G.F, *__restrict U = G.U[d];
    const float lam0 = G.ctl->lam, each = lam0 / (float)nd;
    const F lam = all(lam0 * G.rh[d]), r1 = all(G.rho1), r2 = all(G.rho2), dr = all(G.rho1 - G.rho2), one = all(1.f), half_ = all(0.5f);
    const bool back = end_ && G.ctl->pairs == 1;
    const int size = (int)block[0], begin = G.nears[d] + (int)first * size, stop = min(G.nears[d] + (int)last * size, G.nears[d + 1]);
    auto byList = [&](int m) { // one entry by the source
        lane.size = {block[0], 1, 1};
        lane.grid = {grid[0], 1, 1};
        lane.block = {(unsigned)(m - G.nears[d]) / block[0], 0, 0};
        lane.thread = {(unsigned)(m - G.nears[d]) % block[0], 0, 0};
        Call<SOURCE>::once(p);
    };
    struct After { F a, added; };
    auto after = [&](int q, F v) { // v: the cells' open volume
        const F Fl = load(fl_ + q), Fh = load(fl_ + q + sd), ul = load(U + q) * lam, uh = load(U + q + sd) * lam, ac = load(a + q);
        const M wet = anyBit(G.c + q, CLOSED ? 1 : 255);
        auto over = [&](F x) { return pick(x == none(), none(), x / v); };
        const F part = over(pick(wet, (uh - Fh) - (ul - Fl), Fh - Fl));
        F an = pick(wet, one - ((one - ac) - part), ac - part), add = (uh - ul) * pick(wet, r1, r2);
        if constexpr (CLOSED) {
            M odd = anyBit(G.c + q, 2);
            if (any(odd)) {
                const F m = load(G.phi + q) * all(each);
                odd = odd & (m != none());
                an = pick(odd, one - ((one - ac) - (part - over(m))), an);
                add = pick(odd, ((uh - ul) - m) * r1 + m * r2, add);
            }
        }
        const M solid = v == none();
        return After{pick(solid, none(), an), pick(solid, none(), add)};
    };
    auto massOf = [&](int c) { return load(fl_ + c) * dr + (load(U + c) * lam) * r2; };
    for (int m = begin; m < stop;) {
        // The entries of one stretch of a row.
        const int c0 = G.near[2 * m], k = c0 / l.s[2], j = (c0 - k * l.s[2]) / l.s[1], i = (c0 - k * l.s[2] - j * l.s[1]) / W * W, id = i + l.s[1] * j + l.s[2] * k;
        int shut[W] = {}, entry[W];
        unsigned have = 0;
        for (; m < stop && G.near[2 * m] < id + W; m++) {
            const int w = G.near[2 * m] - id;
            have |= 1u << w;
            shut[w] = G.near[2 * m + 1];
            entry[w] = m;
        }
        const int cc[3] = {i, j, k}, x = cc[d];
        if (j > l.n[1] || k > (G.three ? l.n[2] : 0)) continue;
        M in = maskOf(have) & below(i, l.n[0] + 1);
        const bool cells = j < l.n[1] && k < l.n[2];
        const M cell = cells ? below(i, l.n[0]) : where(false);
        auto booked = [&](int side) { return HEAT && (G.side[side] == OPEN || G.tbc[side] == 1 || G.tbc[side] == 2); };
        M bySource = (booked(2 * d) ? (d == 0 ? atPlace(i, 0) : where(x == 0)) : where(false)) | (booked(2 * d + 1) ? (d == 0 ? atPlace(i, n - 1) : where(x == n - 1)) : where(false));
        bySource = bySource & in & cell;
        for (unsigned b = bits(bySource); b; b &= b - 1) byList(entry[__ffs((int)b) - 1]);
        in = in & ~bySource;
        if (!any(in)) continue;
        const F cap = capRow(id);
        const After own = after(id, cap), mine = {only(cell, own.a), only(cell, own.added)};
        if (any(in & cell)) {
            if constexpr (SHAPED) {
                storeAlone(G.real[1 - src] + id, in & cell, own.a);
                storeAlone(G.a[1 - src] + id, in & cell & upTo(G.slot + id, -1), own.a);
            } else storeAlone(G.a[1 - src] + id, in & cell, own.a);
            if (HEAT) heatRow<false>(d, src, start_, id, i, x, in & cell & (cap > none()), own.a);
        }
        for (int e = 0; e < nd; e++) {
            if ((e != 1 && j >= l.n[1]) || (e != 2 && k >= l.n[2])) continue;
            const int se = l.s[e], ne = l.n[e], at = cc[e], top = e == d ? n : n - 1;
            const M here = e == 0 ? in : in & below(i, l.n[0]);
            if (!any(here)) continue;
            const M low = e == 0 ? atPlace(i, 0) : where(at == 0), high = e == 0 ? atPlace(i, ne) : where(at == ne);
            const F gap = openRow(e, id);
            const M wall = (G.side[2 * e] == WALL ? low : where(false)) | (G.side[2 * e + 1] == WALL ? high : where(false)) | (gap == none());
            float *__restrict to = G.q[1 - src][e] + id;
            if (!any(here & ~wall)) {
                storeAlone(to, here, none());
                if (back) storeAlone(midKick(e) + id, here, none());
                continue;
            }
            const F capB = capRow(e == 0 || at > 0 ? id - se : id); // of the cell before
            const After before = after(e == 0 || at > 0 ? id - se : id, capB);
            const F aP = pick(low, mine.a, before.a), dP = pick(low, mine.added, before.added), cP = pick(low, cap, capB);
            const F aN = pick(high, before.a, mine.a), dN = pick(high, before.added, mine.added), cN = pick(high, capB, cap);
            F rho;
            if constexpr (SHAPED) rho = half_ * (cP * mixedMass(aP) + cN * mixedMass(aN));
            else rho = mixedMass(half_ * (aP + aN));
            F ml, mh;
            if (e == d) {
                const F mid = massOf(id);
                ml = only(~low, half_ * ((d == 0 || at > 0 ? massOf(id - sd) : none()) + mid));
                mh = only(~high, half_ * (mid + (d == 0 || at < ne ? massOf(id + sd) : none())));
            } else {
                const int P = e == 0 || at > 0 ? id - se : id;
                const F m0 = massOf(id), m1 = massOf(P), h0 = massOf(id + sd), h1 = massOf(P + sd);
                ml = half_ * (pick(low, m0, m1) + pick(high, m1, m0));
                mh = half_ * (pick(low, h0, h1) + pick(high, h1, h0));
            }
            const float *q = G.q[src][e] + id;
            const F v0 = load(q);
            F v[5];
            M inside[5];
            if (d == 0 && (i < 2 || i + W + 2 > top)) {
                float line[W + 4];
                for (int c = -2; c < W + 2; c++) line[c + 2] = placed(q, e == d, i + c, c, top, d, 1);
                for (int o = 0; o < 5; o++) { v[o] = load(line + o); inside[o] = within(true, i, o - 2, top + 1); }
            } else for (int o = -2; o <= 2; o++) {
                const int y_ = x + o;
                inside[o + 2] = where(d == 0 || (y_ >= 0 && y_ <= top));
                if (d == 0 || (y_ >= 0 && y_ <= top)) v[o + 2] = load(q + o * sd);
                else if (e == d) v[o + 2] = load(q + ((y_ < 0 ? 0 : top) - x) * sd);
                else {
                    const int t = y_ < 0 ? -1 - y_ : 2 * top + 1 - y_;
                    v[o + 2] = G.side[2 * d + (y_ > 0)] == OPEN || t < 0 || t > top ? none() : -load(q + (t - x) * sd);
                }
            }
            if (e != d) { // a closed face beside this one gives nothing: the one next to it goes on
                const F by[5] = {v[0], v[1], v[2], v[3], v[4]};
                for (int o = -2; o <= 2; o++) {
                    if (o == 0) continue;
                    const int s = o > 0 ? 1 : -1;
                    v[o + 2] = pick(inside[o + 2] & anyBit(shut, 1 << bitOf(e, d, s)), v0, pick(inside[o + 2] & anyBit(shut, 1 << bitOf(e, d, o)), by[2 + s], by[o + 2]));
                }
            }
            const F cl = half_ * (one - fminf(one, fabsf(ml) / rho)), ch = half_ * (one - fminf(one, fabsf(mh) / rho));
            const F mid = v0 - v[1], up = v[3] - v0, turn = limited(mid, up);
            const F fl = pick(ml > none(), v[1] + cl * limited(v[1] - v[0], mid), v0 - cl * turn);
            const F fh = pick(mh > none(), v0 + ch * turn, v[3] - ch * limited(up, v[4] - v[3]));
            const F r = only(mh != none(), mh * (fh - v0)) - only(ml != none(), ml * (fl - v0));
            F out = v0 - r / (rho - all(0.25f) * (dP + dN));
            if (back) {
                const F h = load(halfStep(e) + id);
                F af;
                if constexpr (SHAPED) af = (cP * aP + cN * aN) / (cP + cN);
                else af = half_ * (aP + aN);
                const M still = h == all(NOT_LIQUID), lends = here & ~(low | high | wall) & (af > all(MIXED_EPS));
                F loan = only(lends & ~still, h * (af * r1 / mixedMass(af)));
                if (const unsigned b = bits(lends & still)) {
                    float s[W], f[W];
                    store(s, loan);
                    store(f, af);
                    for (int c = 0; c < W; c++) if (b >> c & 1) { const int at_[3] = {i + c, j, k}; s[c] = lent(f[c], at_, e, id + c); }
                    loan = load(s);
                }
                out = pick(low | high, out, out - loan);
                if (G.mot.kind) storeAlone(midKick(e) + id, here, only(~wall, pick(still, out * gap, half_ * (load(G.U[e] + id) + out * gap) + h * gap)));
                else storeAlone(midKick(e) + id, here & wall, none());
            }
            storeAlone(to, here, only(~wall, out));
        }
    }
}
