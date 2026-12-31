// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// What the kernels of rust/ need beside cuda_runtime.h: both precisions by one
// name, more of the library, and shuffles and shared memory as they are written.
//
// A block's lanes come from the last to the first. A sum there goes in halves,
// by __shfl_down_sync or __shfl_xor_sync inside a warp and by an array in
// __shared__ over the warps, and lane 0 has it. What lane 0 takes at each halving
// comes from a higher lane, and that one from a higher one still: they have all
// been, and left what they had at that shuffle. So each kernel runs once through
// as it stands, in the card's order. What a lane is given from a lower one is no
// result, and no kernel here reads it: the comparison with the card holds that.
// The few whose lanes do need the lower ones go by one lane (`ALONE` in kernel.h).
#pragma once
#include "more_math.h"

// An array in __shared__ would keep, for lane 0's first sum, what the higher
// lanes left there in their second. So where a function with such an array is
// called more than once in a kernel, each call has a room of its own: ROOM is
// their number where a constant is wanted, that is in the declaration, and
// which one it is everywhere else.
#undef __shared__
#ifdef _MSC_VER
#define __shared__ laneNow.rooms++; static __declspec(thread)
#else
#define __shared__ laneNow.rooms++; static __thread
#endif
constexpr int ROOMS = 16;
struct Room {
    __forceinline constexpr operator int() const { return __builtin_is_constant_evaluated() ? ROOMS : laneNow.rooms & (ROOMS - 1); }
};
#define ROOM Room()
#define warpAcc warpAcc_[ROOM] // blockSum_, blockMax_ of solver.cu
// ilBlockSum(sm, v) of vof_interface_layer.cu is called in a loop with one
// array. The macro gives the function a third parameter that says nothing, as a
// declaration and as a call; so a call comes here first, for the room.
struct Next {
    typedef Next Call();
    __forceinline operator Call *() const { return nullptr; }
};
#define ilBlockSum(sm, v) ilBlockSum(sm, v, Next())
double(ilBlockSum)(double *sm, double v, Next::Call *);
template <int N> FROM double(ilBlockSum)(double (&)[N], double v, Next) {
#ifdef _MSC_VER
    static __declspec(thread) double rooms[ROOMS][N];
#else
    static __thread double rooms[ROOMS][N];
#endif
    return (ilBlockSum)(rooms[laneNow.rooms++ & (ROOMS - 1)], v, (Next::Call *)nullptr);
}

#undef threadIdx
#undef blockIdx
#undef blockDim
#undef gridDim
#define threadIdx laneNow.thread
#define blockIdx laneNow.block
#define blockDim laneNow.size
#define gridDim laneNow.grid

FROM bool blockAwake() { return true; } // of ASK_FIRST, that no kernel of rust/ is

constexpr int MOST_ASKS = SHUFFLES;
template <class T> FROM T passOn(T v, int from) {
    static_assert(sizeof(T) <= 8, "a value has eight bytes");
    const int me = (int)(threadIdx.x & 31), at = laneNow.asks++;
    unsigned long long *row = ofgpuShuffled[at < MOST_ASKS ? at : MOST_ASKS]; // the last is to spare
    *(T *)&row[me] = v;
    return from > me ? *(const T *)&row[from] : v;
}
template <class T> FROM T __shfl_down_sync(unsigned, T v, int by) {
    const int from = (int)(threadIdx.x & 31) + by;
    return passOn(v, from < 32 ? from : -1);
}
template <class T> FROM T __shfl_xor_sync(unsigned, T v, int by) { return passOn(v, (int)(threadIdx.x & 31) ^ by); }

// ---- numbers -------------------------------------------------------------

FROM float sqrt(float x) { return sqrtf(x); }
FROM float fabs(float x) { return fabsf(x); }
FROM float floor(float x) { return floorf(x); }
FROM float fmin(float x, float y) { return fminf(x, y); }
FROM float fmax(float x, float y) { return fmaxf(x, y); }
FROM double fmin(double x, float y) { return fmin(x, (double)y); }
FROM double fmax(double x, float y) { return fmax(x, (double)y); }
FROM double fmin(float x, double y) { return fmin((double)x, y); }
FROM double fmax(float x, double y) { return fmax((double)x, y); }
FROM bool isnan(double x) { return x != x; }
FROM bool isfinite(double x) { return x - x == 0.0; }
FROM bool isfinite(float x) { return x - x == 0.f; }
FROM bool isinf(double x) { return x == x && !isfinite(x); }
FROM bool isinf(float x) { return x == x && !isfinite(x); }
// Rounded once, which the C library's are too on every processor.
FROM double fma(double x, double y, double z) { return ::fma(x, y, z); }
FROM float fmaf(float x, float y, float z) { return ::fmaf(x, y, z); }
FROM double trunc(double x) { return x < 0.0 ? -floor(-x) : x == 0.0 ? x : floor(x); }
FROM float truncf(float x) { return x < 0.f ? -floorf(-x) : x == 0.f ? x : floorf(x); }
FROM double ldexp(double x, int k) { return ownLdexp(x, k); }
FROM float ldexpf(float x, int k) { return (float)ownLdexp(x, k); }

FROM double __dadd_rn(double a, double b) { return a + b; }
FROM double __dmul_rn(double a, double b) { return a * b; }
FROM double __ddiv_rn(double a, double b) { return a / b; }
FROM double __dsqrt_rn(double a) { return sqrt(a); }
FROM float __fadd_rn(float a, float b) { return a + b; }
FROM float __fmul_rn(float a, float b) { return a * b; }
FROM float __fdiv_rn(float a, float b) { return a / b; }
FROM float __fsqrt_rn(float a) { return sqrtf(a); }
FROM double __longlong_as_double(long long v) { return ownBits((unsigned long long)v); }
FROM long long __double_as_longlong(double v) { return (long long)ownBitsOf(v); }

FROM unsigned long long atomicMax(unsigned long long *p, unsigned long long v) {
#ifdef _MSC_VER
    unsigned long long was = *(volatile unsigned long long *)p;
    while (was < v) {
        const unsigned long long seen = (unsigned long long)_InterlockedCompareExchange64((volatile long long *)p, (long long)v, (long long)was);
        if (seen == was) break;
        was = seen;
    }
    return was;
#else
    unsigned long long was = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (was < v && !__atomic_compare_exchange_n(p, &was, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return was;
#endif
}

// After the shim's own words of these names: the same functions for a card's
// kernels when it is compared (same_math_rust.h).
#include "same_math_rust.h"
