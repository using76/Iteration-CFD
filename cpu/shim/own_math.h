// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The library functions of the kernels, written in operations that IEEE 754
// rounds in one way: they give the same bits from every compiler, with every
// instruction set, and on a card too (OFGPU_SAME_MATH, see README.md). Those of
// f32 go through f64 and are rounded once, so nearly all are the nearest f32.
// Series and identities only: the constants are computed (mpmath), none copied.
#pragma once
#ifdef __CUDACC__
#define OWN __device__ __forceinline__
#else
#define OWN __forceinline
#endif

OWN double ownBits(unsigned long long u) { union { unsigned long long u; double d; } v; v.u = u; return v.d; }
OWN unsigned long long ownBitsOf(double d) { union { unsigned long long u; double d; } v; v.d = d; return v.u; }
// The nearest whole number, for |x| < 2^51.
OWN double ownRound(double x) { const double big = 6755399441055744.0; return (x + big) - big; }
OWN double ownInf() { return ownBits(0x7ff0000000000000ull); }
OWN double ownNan() { return ownBits(0x7ff8000000000000ull); }

// e^r - 1 for |r| <= ln 2 / 2: the Taylor series less its first term.
OWN double ownExpTail(double r) { // (e^r - 1 - r) / r^2
    double s = 1.1470745597729725e-11;
    s = s * r + 1.6059043836821613e-10;
    s = s * r + 2.08767569878681e-09;
    s = s * r + 2.505210838544172e-08;
    s = s * r + 2.755731922398589e-07;
    s = s * r + 2.7557319223985893e-06;
    s = s * r + 2.48015873015873e-05;
    s = s * r + 0.0001984126984126984;
    s = s * r + 0.001388888888888889;
    s = s * r + 0.008333333333333333;
    s = s * r + 0.041666666666666664;
    s = s * r + 0.16666666666666666;
    s = s * r + 0.5;
    return s;
}
// x = k ln 2 + r + c, c what r lost in rounding.
OWN double ownSplit(double x, double &r, double &c) {
    const double k = ownRound(x * 1.4426950408889634), a = x - k * 0.6931471804855391, b = k * 7.440617110012397e-11;
    r = a - b;
    c = (a - r) - b;
    return k;
}
// v 2^k for a v near 1 and a k down to where the result is 0.
OWN double ownScale(double v, int k) {
    const int half = k / 2;
    return v * ownBits((unsigned long long)(half + 1023) << 52) * ownBits((unsigned long long)(k - half + 1023) << 52);
}
OWN double ownExp(double x) {
    if (!(x < 710.0)) return x > 0.0 ? ownInf() : x; // or it is no number
    if (x < -746.0) return 0.0;
    double r, c;
    const int k = (int)ownSplit(x, r, c);
    return ownScale(1.0 + (r + (r * r * ownExpTail(r) + c)), k);
}
OWN double ownExpm1(double x) {
    if (!(x < 710.0)) return x > 0.0 ? ownInf() : x;
    if (x < -40.0) return -1.0;
    if (x > -0.34 && x < 0.34) return x + x * x * ownExpTail(x);
    double r, c;
    const int k = (int)ownSplit(x, r, c);
    const double e = r + (r * r * ownExpTail(r) + c), p = ownScale(1.0, k);
    return k > 60 ? ownScale(1.0 + e, k) : (p - 1.0) + p * e;
}

// 2 atanh(s) - 2 s = ln((1 + s)/(1 - s)) - 2 s for |s| <= 0.1716.
OWN double ownAtanhTail(double s) {
    const double z = s * s;
    double q = 0.08695652173913043;
    q = q * z + 0.09523809523809523;
    q = q * z + 0.10526315789473684;
    q = q * z + 0.11764705882352941;
    q = q * z + 0.13333333333333333;
    q = q * z + 0.15384615384615385;
    q = q * z + 0.18181818181818182;
    q = q * z + 0.2222222222222222;
    q = q * z + 0.2857142857142857;
    q = q * z + 0.4;
    q = q * z + 0.6666666666666666;
    return q * z * s;
}
OWN double ownLog(double x) {
    if (!(x > 0.0)) return x == 0.0 ? -ownInf() : ownNan();
    if (x == ownInf()) return x;
    int k = 0;
    if (x < 2.2250738585072014e-308) { x *= 18014398509481984.0; k = -54; }
    unsigned long long u = ownBitsOf(x);
    k += (int)(u >> 52) - 1023;
    double v = ownBits((u & 0xfffffffffffffull) | 0x3ff0000000000000ull);
    if (v > 1.4142135623730951) { v *= 0.5; k++; }
    // ln v = f - f^2/2 + s (f^2/2 + tail/s) with f = v - 1: the first two are nearly all of it.
    const double f = v - 1.0, s = f / (2.0 + f), h = 0.5 * f * f;
    return k * 0.6931471804855391 - ((h - (s * h + ownAtanhTail(s) + k * 7.440617110012397e-11)) - f);
}
OWN double ownLog1p(double x) {
    if (x > -0.29 && x < 0.41) {
        const double s = x / (2.0 + x), h = 0.5 * x * x;
        return x - (h - (s * h + ownAtanhTail(s)));
    }
    return ownLog(1.0 + x);
}
OWN double ownPow(double x, double y) { // x >= 0 is all that is asked for here
    if (y == 0.0 || x == 1.0) return 1.0;
    if (x == 0.0) return y > 0.0 ? 0.0 : ownInf();
    return ownExp(y * ownLog(x));
}

// Sine and cosine for |r + c| <= pi/4, c the small part of r.
OWN double ownSinOf(double r, double c) {
    const double z = r * r;
    double s = 2.8114572543455206e-15;
    s = s * z + -7.647163731819816e-13;
    s = s * z + 1.6059043836821613e-10;
    s = s * z + -2.505210838544172e-08;
    s = s * z + 2.7557319223985893e-06;
    s = s * z + -0.0001984126984126984;
    s = s * z + 0.008333333333333333;
    s = s * z + -0.16666666666666666;
    return r + (z * r * s + c * (1.0 - 0.5 * z));
}
OWN double ownCosOf(double r, double c) {
    const double z = r * r;
    double s = -1.5619206968586225e-16;
    s = s * z + 4.779477332387385e-14;
    s = s * z + -1.1470745597729725e-11;
    s = s * z + 2.08767569878681e-09;
    s = s * z + -2.755731922398589e-07;
    s = s * z + 2.48015873015873e-05;
    s = s * z + -0.001388888888888889;
    s = s * z + 0.041666666666666664;
    const double h = 0.5 * z, w = 1.0 - h;
    return w + (((1.0 - w) - h) + (z * z * s - r * c));
}
// x less the nearest quarter turn, in three parts of pi/2: good to the last
// digits up to some 10^6 turns, and no motion of a tank has as many.
OWN void ownSincos(double x, double *sn, double *cs) {
    if (!(x < 1e9 && x > -1e9)) { *sn = *cs = ownNan(); return; }
    const double k = ownRound(x * 0.6366197723675814), a = x - k * 1.5707963267341256, b = k * 6.077100506303966e-11;
    const double y = a - b, e = (a - y) - b, g = k * 2.0222662487111665e-21, r = y - g, c = ((y - r) - g) + e;
    const int q = (int)k & 3;
    const double s = ownSinOf(r, c), t = ownCosOf(r, c);
    *sn = q == 0 ? s : q == 1 ? t : q == 2 ? -s : -t;
    *cs = q == 0 ? t : q == 1 ? -s : q == 2 ? -t : s;
}
// asin x / x - 1 over x^2, for |x| <= 1/2.
OWN double ownAsinTail(double z) {
    double s = 0.0030578216492580306;
    s = s * z + 0.003297059503473485;
    s = s * z + 0.0035692053938259347;
    s = s * z + 0.003880964558837669;
    s = s * z + 0.004240907093679363;
    s = s * z + 0.004660143486915096;
    s = s * z + 0.005153309682319905;
    s = s * z + 0.005740037670841924;
    s = s * z + 0.006447210311889649;
    s = s * z + 0.0073125258735988454;
    s = s * z + 0.008390335809616815;
    s = s * z + 0.009761609529194078;
    s = s * z + 0.011551800896139705;
    s = s * z + 0.01396484375;
    s = s * z + 0.017352764423076924;
    s = s * z + 0.022372159090909092;
    s = s * z + 0.030381944444444444;
    s = s * z + 0.044642857142857144;
    s = s * z + 0.075;
    s = s * z + 0.16666666666666666;
    return s;
}
OWN float ownAsinf(float v) {
    const double x = v, y = x < 0.0 ? -x : x;
    if (!(y <= 1.0)) return (float)ownNan();
    double a;
    if (y <= 0.5) a = y + y * (y * y * ownAsinTail(y * y));
    else {
        const double z = 0.5 * (1.0 - y), w = sqrt(z);
        a = 1.5707963267948966 - 2.0 * (w + w * (z * ownAsinTail(z)));
    }
    return x < 0.0 ? -(float)a : x == 0.0 ? v : (float)a;
}
OWN float ownSinf(float v) {
    if (v == 0.f) return v;
    double s, c;
    ownSincos(v, &s, &c);
    return (float)s;
}
// Halley's step three times from a third of the exponent.
OWN float ownCbrtf(float v) {
    const double x = v, y = x < 0.0 ? -x : x;
    if (!(y > 0.0) || !(y < ownInf())) return v;
    double t = ownBits(ownBitsOf(y) / 3 + (682ull << 52));
    for (int n = 0; n < 3; n++) { const double c = t * t * t; t = t * ((c + 2.0 * y) / (2.0 * c + y)); }
    return x < 0.0 ? -(float)t : (float)t;
}

// erf by Taylor's series round the nearest eighth: its derivatives there are
// Hermite's polynomials times 2/sqrt(pi) e^(-a^2).
OWN float ownErff(float v) {
    static const double at[33] = {0.0, 0.1403162048013338, 0.27632639016823696, 0.4041169094348223, 0.5204998778130465, 0.623240882188418,
        0.7111556336535151, 0.7840750610598597, 0.8427007929497149, 0.8883882317017078, 0.9229001282564583, 0.9481700727820903,
        0.9661051464753108, 0.9784437332399837, 0.9866716712191824, 0.9919900576701199, 0.9953222650189527, 0.9973459706405177,
        0.9985372834133188, 0.9992170617821089, 0.999593047982555, 0.9997946242638588, 0.9998993780778803, 0.9999521451602562,
        0.9999779095030014, 0.9999901032653747, 0.9999956972205363, 0.9999981847185726, 0.9999992569016276, 0.9999997048598075,
        0.9999998862727434, 0.999999957486056, 0.9999999845827421};
    static const double by[33] = {1.1283791670955126, 1.1108852695966625, 1.0600141293761143, 0.9803528095459079, 0.8787825789354448,
        0.7634995357606049, 0.6429310691952074, 0.5247450452901482, 0.4151074974205947, 0.3182739585007693, 0.2365211224472908,
        0.1703597736875156, 0.11893028922362937, 0.08047225902251116, 0.05277499593015037, 0.03354582842421607, 0.020666985354092053,
        0.012340820614333696, 0.007142319022017983, 0.004006477861670219, 0.0021782842303527095, 0.001147875125882675, 0.0005862772470937923,
        0.00029022828286249803, 0.00013925305194674786, 6.475868323471298e-05, 2.9189025383581702e-05, 1.2751740799765088e-05,
        5.399426777384783e-06, 2.2159202846331124e-06, 8.814321912318039e-07, 3.398223817809154e-07, 1.2698234671866558e-07};
    const double x = v, y = x < 0.0 ? -x : x;
    if (!(y < 4.0)) return y >= 4.0 ? (x < 0.0 ? -1.f : 1.f) : v;
    if (y == 0.0) return v;
    const int m = (int)(8.0 * y + 0.5);
    const double a = 0.125 * m, h = y - a;
    // u_n = H_n(a) h^(n+1) (-1)^n / (n+1)!, by H_(n+1) = 2 a H_n - 2 n H_(n-1)
    double low = 0.0, u = h, s = h;
    for (int n = 0; n < 10; n++) {
        const double next = (-2.0 * h / (n + 2)) * (a * u + (n > 0 ? h * n / (n + 1) * low : 0.0));
        low = u;
        u = next;
        s += u;
    }
    const float r = (float)(at[m] + by[m] * s);
    return x < 0.0 ? -r : r;
}

OWN float ownExpf(float x) { return (float)ownExp(x); }
OWN float ownExpm1f(float x) { return x == 0.f ? x : (float)ownExpm1(x); }
OWN float ownLogf(float x) { return (float)ownLog(x); }
OWN float ownLog1pf(float x) { return x == 0.f ? x : (float)ownLog1p(x); }
OWN float ownPowf(float x, float y) { return (float)ownPow(x, y); }
