// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The library functions that the kernels of rust/ ask for beside those of
// own_math.h, in the same way: nearly all of f64, right to three units in the
// last place (a power to some thirty), and each for f32 too, by way of f64. `any...` are what a kernel
// calls: C++ chooses by the type, as CUDA's do.
#pragma once
#include "own_math.h"

// asin for |x| <= 1/2, mended once by its own sine.
OWN double ownAsinHalf(double x) {
    const double z = x * x, a = x + x * (z * ownAsinTail(z));
    double s, c;
    ownSincos(a, &s, &c);
    return a + (x - s) / c;
}
OWN double ownAsin(double x) {
    const double y = x < 0.0 ? -x : x;
    if (!(y <= 1.0)) return ownNan();
    if (y <= 0.5) return y < 1e-9 ? x : ownAsinHalf(x);
    const double a = 1.5707963267948966 - (2.0 * ownAsinHalf(sqrt(0.5 * (1.0 - y))) - 6.123233995736766e-17);
    return x < 0.0 ? -a : a;
}
OWN double ownAcos(double x) {
    if (!(x <= 1.0 && x >= -1.0)) return ownNan();
    if (x > 0.5) return 2.0 * ownAsinHalf(sqrt(0.5 * (1.0 - x)));
    if (x < -0.5) return 3.141592653589793 - (2.0 * ownAsinHalf(sqrt(0.5 * (1.0 + x))) - 1.2246467991473532e-16);
    return 1.5707963267948966 - (ownAsinHalf(x) - 6.123233995736766e-17);
}
OWN double ownSin(double x) {
    if (x == 0.0) return x;
    double s, c;
    ownSincos(x, &s, &c);
    return s;
}
OWN double ownCos(double x) {
    double s, c;
    ownSincos(x, &s, &c);
    return c;
}
OWN double ownTanh(double x) {
    const double y = x < 0.0 ? -x : x;
    if (!(y > 1e-9)) return x; // or it is no number
    if (y > 22.0) return x < 0.0 ? -1.0 : 1.0;
    const double e = ownExpm1(2.0 * y), t = e / (e + 2.0);
    return x < 0.0 ? -t : t;
}
OWN double ownAtanh(double x) {
    const double y = x < 0.0 ? -x : x;
    if (y < 1e-9) return x;
    if (!(y <= 1.0)) return ownNan();
    const double a = y == 1.0 ? ownInf() : 0.5 * ownLog1p(2.0 * y / (1.0 - y));
    return x < 0.0 ? -a : a;
}
// Halley's step as in ownCbrtf, the last one as what is added.
OWN double ownCbrt(double x) {
    double y = x < 0.0 ? -x : x, back = 1.0;
    if (!(y > 0.0) || !(y < ownInf())) return x;
    if (y < 2.2250738585072014e-308) { y *= 18014398509481984.0; back = 3.814697265625e-06; }
    double t = ownBits(ownBitsOf(y) / 3 + (682ull << 52));
    for (int n = 0; n < 3; n++) { const double c = t * t * t; t = t * ((c + 2.0 * y) / (2.0 * c + y)); }
    const double c = t * t * t;
    t = back * (t + t * ((y - c) / (2.0 * c + y)));
    return x < 0.0 ? -t : t;
}
// x^y with the signs that a whole y gives a negative x.
OWN double ownPowAny(double x, double y) {
    if (!(x < 0.0) || y == 0.0) return ownPow(x, y);
    if (!(y < 9007199254740992.0 && y > -9007199254740992.0)) return ownNan();
    const long long n = (long long)y;
    if ((double)n != y) return ownNan();
    const double p = ownPow(-x, y);
    return n & 1 ? -p : p;
}
// v 2^k where the result is no subnormal number.
OWN double ownLdexp(double v, int k) { return ownScale(v, k < -2000 ? -2000 : k > 2000 ? 2000 : k); }
// erf as in ownErff, to the last places of f64.
OWN double ownErf(double x) {
    static const double at[49] = {0.0, 0.1403162048013338, 0.27632639016823696, 0.4041169094348223, 0.5204998778130465, 0.623240882188418, 0.7111556336535151,
        0.7840750610598597, 0.8427007929497149, 0.8883882317017078, 0.9229001282564583, 0.9481700727820903, 0.9661051464753108, 0.9784437332399837,
        0.9866716712191824, 0.9919900576701199, 0.9953222650189527, 0.9973459706405177, 0.9985372834133188, 0.9992170617821089, 0.999593047982555,
        0.9997946242638588, 0.9998993780778803, 0.9999521451602562, 0.9999779095030014, 0.9999901032653747, 0.9999956972205363, 0.9999981847185726,
        0.9999992569016276, 0.9999997048598075, 0.9999998862727434, 0.999999957486056, 0.9999999845827421, 0.9999999945765992, 0.9999999981494259,
        0.9999999993875167, 0.9999999998033839, 0.9999999999387839, 0.9999999999815149, 0.9999999999945866, 0.9999999999984626, 0.9999999999995766,
        0.9999999999998869, 0.9999999999999707, 0.9999999999999927, 0.9999999999999982, 0.9999999999999996, 0.9999999999999999, 1.0};
    static const double by[49] = {1.1283791670955126, 1.1108852695966625, 1.0600141293761143, 0.9803528095459079, 0.8787825789354448, 0.7634995357606049, 0.6429310691952074,
        0.5247450452901482, 0.4151074974205947, 0.3182739585007693, 0.2365211224472908, 0.1703597736875156, 0.11893028922362937, 0.08047225902251116,
        0.05277499593015037, 0.03354582842421607, 0.020666985354092053, 0.012340820614333696, 0.007142319022017983, 0.004006477861670219, 0.0021782842303527095,
        0.001147875125882675, 0.0005862772470937923, 0.00029022828286249803, 0.00013925305194674786, 6.475868323471298e-05, 2.9189025383581702e-05, 1.2751740799765088e-05,
        5.399426777384783e-06, 2.2159202846331124e-06, 8.814321912318039e-07, 3.398223817809154e-07, 1.2698234671866558e-07, 4.598995828846052e-08, 1.6143993719507412e-08,
        5.492717228853464e-09, 1.81130589590869e-09, 5.789281366587474e-10, 1.7934357034341337e-10, 5.384870492099458e-11, 1.5670866531017336e-11, 4.4201708693385726e-12,
        1.2084074716006755e-12, 3.2019610382476225e-13, 8.223316045262922e-14, 2.046945208423793e-14, 4.938485140964219e-15, 1.154807464350253e-15, 2.617301239249265e-16};
    const double y = x < 0.0 ? -x : x;
    if (!(y < 6.0)) return y >= 6.0 ? (x < 0.0 ? -1.0 : 1.0) : x;
    if (y == 0.0) return x;
    const int m = (int)(8.0 * y + 0.5);
    const double a = 0.125 * m, h = y - a;
    double low = 0.0, u = h, s = h;
    for (int n = 0; n < 18; n++) {
        const double next = (-2.0 * h / (n + 2)) * (a * u + (n > 0 ? h * n / (n + 1) * low : 0.0));
        low = u;
        u = next;
        s += u;
    }
    const double r = at[m] + by[m] * s;
    return x < 0.0 ? -r : r;
}

#define OWN_BOTH(name, of) \
    OWN double name(double x) { return of(x); } \
    OWN float name(float x) { return (float)of((double)x); }
OWN_BOTH(anyExp, ownExp)
OWN_BOTH(anyExpm1, ownExpm1)
OWN_BOTH(anyLog, ownLog)
OWN_BOTH(anyLog1p, ownLog1p)
OWN_BOTH(anySin, ownSin)
OWN_BOTH(anyCos, ownCos)
OWN_BOTH(anyAsin, ownAsin)
OWN_BOTH(anyAcos, ownAcos)
OWN_BOTH(anyTanh, ownTanh)
OWN_BOTH(anyAtanh, ownAtanh)
OWN_BOTH(anyCbrt, ownCbrt)
OWN_BOTH(anyErf, ownErf)
#undef OWN_BOTH
OWN double anyPow(double x, double y) { return ownPowAny(x, y); }
OWN float anyPow(float x, float y) { return (float)ownPowAny(x, y); }
