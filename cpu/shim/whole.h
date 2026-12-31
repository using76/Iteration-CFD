// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// What a kernel of rust/ stands on when it does its launch as loops, not lane
// by lane. build.rs makes `<name>Whole` from the kernel's own text by moving its
// statements (src/wholes.rs); the first way stays beside it in the table, for
// OFGPU_CPU_PLAIN=1 and for the test that holds the two against each other
// (src/kernels.rs).
#pragma once
namespace KERNELS {

constexpr int MOST_LANES = 512; // of a block, as Launch::new in src/kernels.rs has it

// The blocks to do, and the lanes they have, counted through the launch.
struct Span {
    unsigned first, last;
    long long from, to;
};
FROM int least(long long a, long long b) { return (int)(a < b ? a : b); }

template <auto F, auto PLAIN> struct Whole;
template <class... A, void (*F)(const Span &, A...), auto PLAIN> struct Whole<F, PLAIN> {
    template <unsigned long long... I> static __forceinline void with(const Span &s, void *const *p, std::index_sequence<I...>) { F(s, *(const A *)p[I]...); }
    static void run(void *const *p, const unsigned *grid, const unsigned *block, unsigned first, unsigned last) {
        if (block[1] != 1 || grid[1] != 1 || grid[2] != 1) return PLAIN(p, grid, block, first, last);
        laneNow.size = {block[0], 1, 1};
        laneNow.grid = {grid[0], 1, 1};
        laneNow.thread = laneNow.block = {0, 0, 0};
        with(Span{first, last, (long long)first * block[0], (long long)last * block[0]}, p, std::make_index_sequence<sizeof...(A)>());
    }
};
#define KERNEL_WHOLE(name, way) KERNEL_AND(name, way, (Whole<name##Whole, run<name, way>>::run))
#define KERNEL_TWIN(name, way) KERNEL_AND(name, way, (Whole<name##Twin, run<name, way>>::run)) // by hand

// What lane 0 has after the shuffles of blockSum_ (solver.cu), mgBlockSum
// (cartesian_mg.cu) and blockMax_: each halving adds the upper half of a warp to
// its lower half, and the warps' sums go the same way. The lanes' numbers are
// used up.
template <class OF> FROM double halved(double *v, const OF &of) {
    for (int half = 16; half > 0; half >>= 1) {
        double *__restrict low = v;
        const double *__restrict high = v + half;
        for (int x = 0; x < half; x++) low[x] = of(low[x], high[x]);
    }
    return v[0];
}
FROM double halvedSum(double *v) {
    return halved(v, [](double a, double b) { return a + b; });
}
FROM double halvedMost(double *v) {
    return halved(v, [](double a, double b) { return a > b ? a : b; });
}
template <double (*HALVED)(double *)> FROM double overWarps(double *v, int lanes) {
    double of[32] = {};
    for (int w = 0; w < (lanes + 31) / 32; w++) of[w] = HALVED(v + 32 * w);
    return HALVED(of);
}
static double sumOfLanes(double *v, int lanes) { return overWarps<halvedSum>(v, lanes); }
static double mostOfLanes(double *v, int lanes) { return overWarps<halvedMost>(v, lanes); }
}
