// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The sums over a block, where the kernels have barriers and shuffles on a card.
// common.h, heat.h and loads.h take these in place of their own.
//
// A block's lanes come from the last to the first. Of a reduction every lane
// leaves its value here and goes on; lane 0, whose result alone is read, comes
// last, finds all of them and adds in the card's order: in pairs inside a warp
// of 32, then over the warps. So a kernel runs once through, and a lane must not
// need what a lower one does. The kernels that do have words of their own there.
#pragma once

constexpr int MOST_LANES = 512, MOST_ASKS = 16, WARP = 32;
alignas(64) static thread_local unsigned long long left[MOST_ASKS + 1][MOST_LANES]; // one to spare

// The place of the next value; too many of them all go to the spare one, and the
// kernel is stopped at the end of its block (kernel.h).
FROM unsigned long long *nextPlace() {
    const int at = lane.asks++;
    return left[at < MOST_ASKS ? at : MOST_ASKS];
}
FROM int laneId() { return (int)(threadIdx.x + blockDim.x * threadIdx.y); }
FROM int lanesOf() { return (int)(blockDim.x * blockDim.y); }

// v[0] of a warp after __shfl_xor_sync by 16, 8, 4, 2 and 1.
template <class T, class Op> FROM T warpTree(const T *from, Op op) {
    T v[WARP / 2];
    for (int m = 0; m < 16; m++) v[m] = op(from[m], from[m + 16]);
    for (int m = 0; m < 8; m++) v[m] = op(v[m], v[m + 8]);
    for (int m = 0; m < 4; m++) v[m] = op(v[m], v[m + 4]);
    for (int m = 0; m < 2; m++) v[m] = op(v[m], v[m + 2]);
    return op(v[0], v[1]);
}
template <class T, class Op> FROM T blockTree(const T *from, int lanes, Op op) {
    T v = warpTree(from, op);
    for (int w = WARP; w < lanes; w += WARP) v = op(v, warpTree(from + w, op));
    return v;
}

template <class T, class Op> FROM T blockReduce(T v, T *, Op op) {
    static_assert(sizeof(T) <= 8, "a value has eight bytes");
    T *all = (T *)nextPlace();
    const int id = laneId();
    all[id] = v;
    return id ? v : blockTree(all, lanesOf(), op);
}

struct AddAll { template <class T> __forceinline T operator()(T a, T b) const { return a + b; } };
struct MaxAll { template <class T> __forceinline T operator()(T a, T b) const { return a > b ? a : b; } };

// n values at once; lane 0 has all the results, in v[0] to v[n - 1].
FROM void blockReduceAll(long long *v, int sums, int n, long long *) {
    const int id = laneId();
    for (int w = 0; w < n; w++) {
        long long *all = (long long *)nextPlace();
        all[id] = v[w];
        if (id == 0)
            v[w] = w < sums ? blockTree(all, lanesOf(), AddAll()) : blockTree(all, lanesOf(), MaxAll());
    }
}
#define WITH_SUMS(id, from, to) if (id == 0) for (int id = from; id < to; id++)
#define SUM_OF(v, id) v[id]

template <int N, class T> FROM void blockSums(T (&v)[N], double *, double *to, int stride) {
    static_assert(N <= MOST_ASKS && sizeof(T) <= 8, "room for each");
    const int id = laneId();
    for (int w = 0; w < N; w++) ((T *)left[w])[id] = v[w];
    if (id) return;
    for (int w = 0; w < N; w++) {
        double sum = 0.0;
        for (int b = 0; b < lanesOf(); b += WARP) sum += (double)warpTree((const T *)left[w] + b, AddAll());
        to[w * stride] = sum;
    }
}

// The sums of `tail`, whose one lane does the work of all: each has its own part.
struct LaneSums { double v[MOST_LANES]; };
template <class Op> FROM double blockReduce(const LaneSums &v, double *, Op op) { return blockTree(v.v, lanesOf(), op); }
