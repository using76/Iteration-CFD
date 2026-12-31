// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// Stands for NVIDIA's <cuda_runtime.h> where a kernel source is compiled for the
// processor: the words of CUDA C++ the kernels use, by what the CUDA C++
// Programming Guide says they do. A kernel becomes a function that does one
// thread, "lane" here; kernel.h calls it for every lane of a block, one after
// the other. What that means for barriers is in lanes.h.
//
// All of it stands inside the namespace of one build (uf.cpp), so that code of
// AVX-512 can never be linked into the baseline.
#pragma once

#define __device__
#define __host__
#define __constant__
#define __shared__ // lanes.h keeps what the lanes hand each other
#define __forceinline__ __forceinline
#define __restrict__ __restrict
// extern "C" __global__ void f(): an empty block, then a function of this file.
#define __global__ { } static __forceinline
#define FROM static __forceinline

FROM __m128 inSse(float x) { return _mm_set_ss(x); }
FROM __m128d inSse(double x) { return _mm_set_sd(x); }
FROM float sqrtf(float x) { const __m128 v = inSse(x); return _mm_cvtss_f32(_mm_sqrt_ss(v)); }
FROM double sqrt(double x) { const __m128d v = inSse(x); return _mm_cvtsd_f64(_mm_sqrt_sd(v, v)); }
#include "own_math.h"

struct uint3 { unsigned x, y, z; };
// What a thread of the team is at.
struct Lane {
    uint3 thread, block, size, grid;
    int any;   // of __syncthreads_or
    int awake; // of blockAwake; -1: not asked yet
    int asks;  // reductions this lane has come to
    int rooms; // and declarations of shared memory (rust_runtime.h)
    bool probe; // before __syncthreads_or, see kernel.h
};
static thread_local Lane lane;
#define threadIdx lane.thread
#define blockIdx lane.block
#define blockDim lane.size
#define gridDim lane.grid

// Lanes come in turn: whoever waits for the others has them behind it.
FROM void __syncthreads() {}
FROM int __syncthreads_or(int v) {
    lane.any |= v != 0;
    return lane.probe ? 0 : lane.any;
}

// ---- numbers -------------------------------------------------------------

FROM float fabsf(float x) { return _mm_cvtss_f32(_mm_andnot_ps(_mm_set_ss(-0.f), inSse(x))); }
FROM double fabs(double x) { return _mm_cvtsd_f64(_mm_andnot_pd(_mm_set_sd(-0.0), inSse(x))); }
FROM float copysignf(float x, float s) {
    const __m128 m = _mm_set_ss(-0.f);
    return _mm_cvtss_f32(_mm_or_ps(_mm_andnot_ps(m, inSse(x)), _mm_and_ps(m, inSse(s))));
}
FROM bool isnan(float x) { return x != x; }
// Of a number and none the number, and of two zeros the lower (higher) sign, as
// the card has it.
#ifdef __AVX512DQ__ // one instruction, by the same rules
FROM float fminf(float x, float y) { return _mm_cvtss_f32(_mm_range_ss(inSse(x), inSse(y), 4)); }
FROM float fmaxf(float x, float y) { return _mm_cvtss_f32(_mm_range_ss(inSse(x), inSse(y), 5)); }
#else
FROM float fminf(float x, float y) {
    const __m128 a = inSse(x), b = inSse(y), none = _mm_cmpunord_ss(a, b), other = _mm_cmpunord_ss(a, a);
    const __m128 m = _mm_or_ps(_mm_min_ss(a, b), _mm_min_ss(b, a)), n = _mm_or_ps(_mm_and_ps(other, b), _mm_andnot_ps(other, a));
    return _mm_cvtss_f32(_mm_or_ps(_mm_and_ps(none, n), _mm_andnot_ps(none, m)));
}
FROM float fmaxf(float x, float y) {
    const __m128 a = inSse(x), b = inSse(y), none = _mm_cmpunord_ss(a, b), other = _mm_cmpunord_ss(a, a);
    const __m128 m = _mm_and_ps(_mm_max_ss(a, b), _mm_max_ss(b, a)), n = _mm_or_ps(_mm_and_ps(other, b), _mm_andnot_ps(other, a));
    return _mm_cvtss_f32(_mm_or_ps(_mm_and_ps(none, n), _mm_andnot_ps(none, m)));
}
#endif
FROM double fmin(double x, double y) {
    if (x != x) return y;
    if (y != y) return x;
    return x < y ? x : y < x ? y : _mm_cvtsd_f64(_mm_or_pd(inSse(x), inSse(y)));
}
FROM double fmax(double x, double y) {
    if (x != x) return y;
    if (y != y) return x;
    return x > y ? x : y > x ? y : _mm_cvtsd_f64(_mm_and_pd(inSse(x), inSse(y)));
}
FROM int min(int a, int b) { return a < b ? a : b; }
FROM int max(int a, int b) { return a > b ? a : b; }
FROM long long max(long long a, long long b) { return a > b ? a : b; }
FROM long long llabs(long long a) { return a < 0 ? -a : a; }

// To the nearest, to the even one of two; held at the ends of the type.
FROM long long llrint(double x) {
    if (!(x < 9223372036854775808.0)) return x == x ? 0x7fffffffffffffffll : -0x7fffffffffffffffll - 1;
    return _mm_cvtsd_si64(inSse(x));
}
FROM long long llrintf(float x) {
    if (!(x < 9223372036854775808.f)) return x == x ? 0x7fffffffffffffffll : -0x7fffffffffffffffll - 1;
    return _mm_cvtss_si64(inSse(x));
}
FROM int lrintf(float x) {
    if (!(x < 2147483648.f)) return x == x ? 0x7fffffff : 0;
    return _mm_cvtss_si32(inSse(x));
}
FROM float floorf(float x) {
    if (!(fabsf(x) < 8388608.f)) return x;
    const float t = (float)_mm_cvttss_si32(inSse(x));
    return copysignf(t > x ? t - 1.f : t, x);
}
FROM double floor(double x) {
    if (!(fabs(x) < 4503599627370496.0)) return x;
    const double t = (double)_mm_cvttsd_si64(inSse(x));
    return t > x ? t - 1.0 : t;
}
FROM double ceil(double x) { return -floor(-x); }

FROM void sincos(double x, double *s, double *c) { ownSincos(x, s, c); }
FROM double exp(double x) { return ownExp(x); }
FROM double expm1(double x) { return ownExpm1(x); }
FROM double log(double x) { return ownLog(x); }
FROM double pow(double x, double y) { return ownPow(x, y); }
FROM float sinf(float x) { return ownSinf(x); }
FROM float asinf(float x) { return ownAsinf(x); }
FROM float cbrtf(float x) { return ownCbrtf(x); }
FROM float expf(float x) { return ownExpf(x); }
FROM float expm1f(float x) { return ownExpm1f(x); }
FROM float logf(float x) { return ownLogf(x); }
FROM float log1pf(float x) { return ownLog1pf(x); }
FROM float powf(float x, float y) { return ownPowf(x, y); }
FROM float erff(float x) { return ownErff(x); }

// ---- memory that blocks share ----------------------------------------------

#ifdef _MSC_VER
FROM unsigned long long atomicAdd(unsigned long long *p, unsigned long long v) { return (unsigned long long)_InterlockedExchangeAdd64((volatile long long *)p, (long long)v); }
FROM int atomicAdd(int *p, int v) { return _InterlockedExchangeAdd((volatile long *)p, v); }
FROM long long atomicMax(long long *p, long long v) {
    long long was = *(volatile long long *)p;
    while (was < v) {
        const long long seen = _InterlockedCompareExchange64((volatile long long *)p, v, was);
        if (seen == was) break;
        was = seen;
    }
    return was;
}
#else
FROM unsigned long long atomicAdd(unsigned long long *p, unsigned long long v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
FROM int atomicAdd(int *p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
FROM long long atomicMax(long long *p, long long v) {
    long long was = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (was < v && !__atomic_compare_exchange_n(p, &was, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return was;
}
#endif

// The lowest bit that is set, from 1; 0 without one.
FROM int __ffs(int v) {
#ifdef _MSC_VER
    unsigned long at;
    return _BitScanForward(&at, (unsigned long)v) ? (int)at + 1 : 0;
#else
    return __builtin_ffs(v);
#endif
}

// A graph's condition: the engine reads it after the kernel (src/graph.rs).
FROM void cudaGraphSetConditional(unsigned long long handle, unsigned v) { *(unsigned *)handle = v; }
