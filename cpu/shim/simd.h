// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// A row of lanes at once: numbers, masks and what the twins of twins.h do with
// them, 16 wide with AVX-512, 8 with AVX2 and 4 on the baseline. Every operation
// is the scalar one of each lane (cuda_runtime.h), so its bits do not depend on
// the width.
#pragma once

#if defined(__AVX512DQ__)
constexpr int W = 16;
typedef __m512 Raw;
typedef __mmask16 RawMask;
#elif defined(__AVX2__)
constexpr int W = 8;
typedef __m256 Raw;
typedef __m256 RawMask;
#else
constexpr int W = 4;
typedef __m128 Raw;
typedef __m128 RawMask;
#endif
struct F {
    Raw v;
    __forceinline F() {}
    __forceinline F(Raw r) : v(r) {}
    // Written out, for cl.exe copies the whole struct in halves, and a load of
    // both halves waits for them.
    __forceinline F(const F &o) : v(o.v) {}
    __forceinline F &operator=(const F &o) { v = o.v; return *this; }
};
struct M { RawMask v; };

#if defined(__AVX512DQ__)
FROM F all(float x) { return {_mm512_set1_ps(x)}; }
FROM F load(const float *p) { return {_mm512_loadu_ps(p)}; }
FROM void store(float *p, F a) { _mm512_storeu_ps(p, a.v); }
FROM void store(float *p, M m, F a) { _mm512_mask_storeu_ps(p, m.v, a.v); }
FROM F operator+(F a, F b) { return {_mm512_add_ps(a.v, b.v)}; }
FROM F operator-(F a, F b) { return {_mm512_sub_ps(a.v, b.v)}; }
FROM F operator*(F a, F b) { return {_mm512_mul_ps(a.v, b.v)}; }
FROM F operator/(F a, F b) { return {_mm512_div_ps(a.v, b.v)}; }
FROM F operator-(F a) { return {_mm512_xor_ps(a.v, _mm512_set1_ps(-0.f))}; }
FROM F fabsf(F a) { return {_mm512_andnot_ps(_mm512_set1_ps(-0.f), a.v)}; }
FROM F sqrtf(F a) { return {_mm512_sqrt_ps(a.v)}; }
FROM F fminf(F a, F b) { return {_mm512_range_ps(a.v, b.v, 4)}; }
FROM F fmaxf(F a, F b) { return {_mm512_range_ps(a.v, b.v, 5)}; }
FROM F pick(M m, F a, F b) { return {_mm512_mask_blend_ps(m.v, b.v, a.v)}; }
FROM M operator<(F a, F b) { return {_mm512_cmp_ps_mask(a.v, b.v, _CMP_LT_OQ)}; }
FROM M operator<=(F a, F b) { return {_mm512_cmp_ps_mask(a.v, b.v, _CMP_LE_OQ)}; }
FROM M operator==(F a, F b) { return {_mm512_cmp_ps_mask(a.v, b.v, _CMP_EQ_OQ)}; }
FROM M operator!=(F a, F b) { return {_mm512_cmp_ps_mask(a.v, b.v, _CMP_NEQ_UQ)}; }
FROM M operator&(M a, M b) { return {(RawMask)(a.v & b.v)}; }
FROM M operator|(M a, M b) { return {(RawMask)(a.v | b.v)}; }
FROM M operator~(M a) { return {(RawMask)~a.v}; }
FROM unsigned bits(M a) { return a.v; }
FROM M maskOf(unsigned b) { return {(RawMask)b}; }
// Into a row where another thread may write the lanes that are not in m.
FROM void storeAlone(float *p, M m, F a) { store(p, m, a); }
// The lanes whose whole number has, or has not, any of the bits; those at or below a limit.
FROM M anyBit(const int *p, int of) { return {_mm512_test_epi32_mask(_mm512_loadu_si512(p), _mm512_set1_epi32(of))}; }
FROM M upTo(const int *p, int most) { return {_mm512_cmple_epi32_mask(_mm512_loadu_si512(p), _mm512_set1_epi32(most))}; }
FROM M anyBit(const unsigned char *p, int of) { return {_mm512_test_epi32_mask(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p)), _mm512_set1_epi32(of))}; }
FROM M clearBit(const int *slot, int kernel) { return {_mm512_testn_epi32_mask(_mm512_sub_epi32(_mm512_set1_epi32(WHOLE), _mm512_loadu_si512(slot)), _mm512_set1_epi32(1 << kernel))}; } // of WHOLE less it
FROM F fromInts(int first) { return {_mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_set1_epi32(first), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)))}; }
FROM F oddInts(int first) { return {_mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_set1_epi32(first), _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30)))}; }
// (double)a * (double)b of the lanes in m, 0 in the others.
FROM void storeProduct(double *to, M m, F a, F b) {
    const __m512d l = _mm512_maskz_mul_pd((__mmask8)m.v, _mm512_cvtps_pd(_mm512_castps512_ps256(a.v)), _mm512_cvtps_pd(_mm512_castps512_ps256(b.v)));
    const __m512d h = _mm512_maskz_mul_pd((__mmask8)(m.v >> 8), _mm512_cvtps_pd(_mm512_extractf32x8_ps(a.v, 1)), _mm512_cvtps_pd(_mm512_extractf32x8_ps(b.v, 1)));
    _mm512_storeu_pd(to, l);
    _mm512_storeu_pd(to + 8, h);
}
// ((double)a - (double)b)^2, likewise.
FROM void storeSquare(double *to, M m, F a, F b) {
    const __m512d l = _mm512_sub_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(a.v)), _mm512_cvtps_pd(_mm512_castps512_ps256(b.v)));
    const __m512d h = _mm512_sub_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(a.v, 1)), _mm512_cvtps_pd(_mm512_extractf32x8_ps(b.v, 1)));
    _mm512_storeu_pd(to, _mm512_maskz_mul_pd((__mmask8)m.v, l, l));
    _mm512_storeu_pd(to + 8, _mm512_maskz_mul_pd((__mmask8)(m.v >> 8), h, h));
}
#else
#if defined(__AVX2__)
#define OP(name) _mm256_##name
#define BITS_OF(x) _mm256_castsi256_ps(x)
typedef __m256i Ints;
FROM M operator<(F a, F b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ)}; }
FROM M operator<=(F a, F b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_LE_OQ)}; }
FROM M operator==(F a, F b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_EQ_OQ)}; }
FROM M operator!=(F a, F b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_NEQ_UQ)}; }
FROM F pick(M m, F a, F b) { return {_mm256_blendv_ps(b.v, a.v, m.v)}; }
FROM Ints ints(const int *p) { return _mm256_loadu_si256((const Ints *)p); }
FROM Ints ints(const unsigned char *p) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p)); }
FROM Ints andInts(Ints a, Ints b) { return _mm256_and_si256(a, b); }
FROM Ints iota() { return _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7); }
FROM void storeProduct(double *to, M m, F a, F b) {
    const __m256d l = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(a.v)), _mm256_cvtps_pd(_mm256_castps256_ps128(b.v)));
    const __m256d h = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1)), _mm256_cvtps_pd(_mm256_extractf128_ps(b.v, 1)));
    const __m256i w = _mm256_castps_si256(m.v);
    _mm256_storeu_pd(to, _mm256_and_pd(l, _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(w)))));
    _mm256_storeu_pd(to + 4, _mm256_and_pd(h, _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm256_extracti128_si256(w, 1)))));
}
#else
#define OP(name) _mm_##name
#define BITS_OF(x) _mm_castsi128_ps(x)
typedef __m128i Ints;
FROM M operator<(F a, F b) { return {_mm_cmplt_ps(a.v, b.v)}; }
FROM M operator<=(F a, F b) { return {_mm_cmple_ps(a.v, b.v)}; }
FROM M operator==(F a, F b) { return {_mm_cmpeq_ps(a.v, b.v)}; }
FROM M operator!=(F a, F b) { return {_mm_cmpneq_ps(a.v, b.v)}; }
FROM F pick(M m, F a, F b) { return {_mm_or_ps(_mm_and_ps(m.v, a.v), _mm_andnot_ps(m.v, b.v))}; }
FROM Ints ints(const int *p) { return _mm_loadu_si128((const Ints *)p); }
FROM Ints ints(const unsigned char *p) { return _mm_setr_epi32(p[0], p[1], p[2], p[3]); }
FROM Ints andInts(Ints a, Ints b) { return _mm_and_si128(a, b); }
FROM Ints iota() { return _mm_setr_epi32(0, 1, 2, 3); }
FROM void storeProduct(double *to, M m, F a, F b) {
    const __m128d l = _mm_mul_pd(_mm_cvtps_pd(a.v), _mm_cvtps_pd(b.v)), h = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(a.v, a.v)), _mm_cvtps_pd(_mm_movehl_ps(b.v, b.v)));
    _mm_storeu_pd(to, _mm_and_pd(l, _mm_castps_pd(_mm_unpacklo_ps(m.v, m.v))));
    _mm_storeu_pd(to + 2, _mm_and_pd(h, _mm_castps_pd(_mm_unpackhi_ps(m.v, m.v))));
}
#endif
FROM F all(float x) { return {OP(set1_ps)(x)}; }
FROM F load(const float *p) { return {OP(loadu_ps)(p)}; }
FROM void store(float *p, F a) { OP(storeu_ps)(p, a.v); }
FROM void store(float *p, M m, F a) { store(p, pick(m, a, load(p))); } // the row is this block's own
#if defined(__AVX2__)
FROM void storeAlone(float *p, M m, F a) { _mm256_maskstore_ps(p, _mm256_castps_si256(m.v), a.v); }
#else
FROM void storeAlone(float *p, M m, F a) {
    float v[W];
    _mm_storeu_ps(v, a.v);
    for (int w = 0, b = _mm_movemask_ps(m.v); w < W; w++) if (b >> w & 1) p[w] = v[w];
}
#endif
FROM F operator+(F a, F b) { return {OP(add_ps)(a.v, b.v)}; }
FROM F operator-(F a, F b) { return {OP(sub_ps)(a.v, b.v)}; }
FROM F operator*(F a, F b) { return {OP(mul_ps)(a.v, b.v)}; }
FROM F operator/(F a, F b) { return {OP(div_ps)(a.v, b.v)}; }
FROM F operator-(F a) { return {OP(xor_ps)(a.v, OP(set1_ps)(-0.f))}; }
FROM F fabsf(F a) { return {OP(andnot_ps)(OP(set1_ps)(-0.f), a.v)}; }
FROM F sqrtf(F a) { return {OP(sqrt_ps)(a.v)}; }
FROM F fminf(F a, F b) {
    const F m = {OP(or_ps)(OP(min_ps)(a.v, b.v), OP(min_ps)(b.v, a.v))};
    return pick(a != a, b, pick(b != b, a, m));
}
FROM F fmaxf(F a, F b) {
    const F m = {OP(and_ps)(OP(max_ps)(a.v, b.v), OP(max_ps)(b.v, a.v))};
    return pick(a != a, b, pick(b != b, a, m));
}
FROM M operator&(M a, M b) { return {OP(and_ps)(a.v, b.v)}; }
FROM M operator|(M a, M b) { return {OP(or_ps)(a.v, b.v)}; }
FROM M operator~(M a) { return {OP(xor_ps)(a.v, BITS_OF(OP(set1_epi32)(-1)))}; }
FROM unsigned bits(M a) { return (unsigned)OP(movemask_ps)(a.v); }
#if defined(__AVX2__)
FROM M same(Ints a, Ints b) { return {BITS_OF(_mm256_cmpeq_epi32(a, b))}; }
FROM M above(Ints a, Ints b) { return {BITS_OF(_mm256_cmpgt_epi32(a, b))}; }
FROM Ints bitPlaces() { return _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128); }
FROM Ints less(int b, Ints a) { return _mm256_sub_epi32(_mm256_set1_epi32(b), a); }
FROM Ints twice(Ints a) { return _mm256_add_epi32(a, a); }
FROM Ints plus(Ints a, int b) { return _mm256_add_epi32(a, _mm256_set1_epi32(b)); }
#else
FROM M same(Ints a, Ints b) { return {BITS_OF(_mm_cmpeq_epi32(a, b))}; }
FROM M above(Ints a, Ints b) { return {BITS_OF(_mm_cmpgt_epi32(a, b))}; }
FROM Ints bitPlaces() { return _mm_setr_epi32(1, 2, 4, 8); }
FROM Ints less(int b, Ints a) { return _mm_sub_epi32(_mm_set1_epi32(b), a); }
FROM Ints twice(Ints a) { return _mm_add_epi32(a, a); }
FROM Ints plus(Ints a, int b) { return _mm_add_epi32(a, _mm_set1_epi32(b)); }
#endif
FROM M maskOf(unsigned b) { const Ints p = bitPlaces(); return same(andInts(OP(set1_epi32)((int)b), p), p); }
template <class T> FROM M anyBit(const T *p, int of) { return ~same(andInts(ints(p), OP(set1_epi32)(of)), OP(set1_epi32)(0)); }
FROM M upTo(const int *p, int most) { return ~above(ints(p), OP(set1_epi32)(most)); }
FROM M clearBit(const int *slot, int kernel) { return same(andInts(less(WHOLE, ints(slot)), OP(set1_epi32)(1 << kernel)), OP(set1_epi32)(0)); }
FROM F fromInts(int first) { return {OP(cvtepi32_ps)(plus(iota(), first))}; }
FROM F oddInts(int first) { return {OP(cvtepi32_ps)(plus(twice(iota()), first))}; }
#endif

#if !defined(__AVX512DQ__)
FROM void storeSquare(double *to, M m, F a, F b) {
    float x[W], y[W];
    store(x, a);
    store(y, b);
    for (int w = 0; w < W; w++) { const double d = (double)x[w] - (double)y[w]; to[w] = bits(m) >> w & 1 ? d * d : 0.0; }
}
#endif

constexpr unsigned FULL = (1u << W) - 1;
FROM F none() { return all(0.f); }
FROM M operator>(F a, F b) { return b < a; }
FROM M operator>=(F a, F b) { return b <= a; }
FROM M pickMask(M m, M a, M b) { return (m & a) | (~m & b); }
FROM bool any(M a) { return bits(a) != 0; }
FROM M where(bool b) { return maskOf(b ? FULL : 0); }
FROM F only(M m, F a) { return pick(m, a, none()); }
// Of the lanes at first, first + 1...: those below n, and the one at n.
FROM M below(int first, int n) { const int c = n - first; return maskOf(c >= W ? FULL : c <= 0 ? 0 : (1u << c) - 1); }
FROM M atPlace(int first, int n) { const int c = n - first; return maskOf(c >= 0 && c < W ? 1u << c : 0); }
FROM F add3(F a, F b, F c) { return (a + c) + b; }

// llrintf of the lanes in m, 0 in the others.
FROM void storeRounded(long long *to, M m, F a) {
    a = only(m, a);
    if (any(~(fabsf(a) < all(1125899906842624.f)))) { // 2^50; as a run that diverges has them
        float v[W];
        store(v, a);
        for (int w = 0; w < W; w++) to[w] = llrintf(v[w]);
        return;
    }
#if defined(__AVX512DQ__)
    _mm512_storeu_si512(to, _mm512_cvtps_epi64(_mm512_castps512_ps256(a.v)));
    _mm512_storeu_si512(to + 8, _mm512_cvtps_epi64(_mm512_extractf32x8_ps(a.v, 1)));
#elif defined(__AVX2__)
    const __m256d big = _mm256_set1_pd(6755399441055744.0); // the sum has the whole number in its lowest bits
    auto whole = [&](__m128 v) { return _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(_mm256_cvtps_pd(v), big)), _mm256_castpd_si256(big)); };
    _mm256_storeu_si256((__m256i *)to, whole(_mm256_castps256_ps128(a.v)));
    _mm256_storeu_si256((__m256i *)(to + 4), whole(_mm256_extractf128_ps(a.v, 1)));
#else
    const __m128d big = _mm_set1_pd(6755399441055744.0);
    auto whole = [&](__m128 v) { return _mm_sub_epi64(_mm_castpd_si128(_mm_add_pd(_mm_cvtps_pd(v), big)), _mm_castpd_si128(big)); };
    _mm_storeu_si128((__m128i *)to, whole(a.v));
    _mm_storeu_si128((__m128i *)(to + 2), whole(_mm_movehl_ps(a.v, a.v)));
#endif
}
