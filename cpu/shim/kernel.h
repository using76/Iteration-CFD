// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// From a kernel, a function of one lane, to a function of the engine: blocks
// `first` to `last` of a launch.
#pragma once

struct KernelRow {
    const char *name;
    void (*run)(void *const *params, const unsigned *grid, const unsigned *block, unsigned first, unsigned last);
    const unsigned *sizes; // of the parameters, bytes
    unsigned params;
    void (*twin)(void *const *params, const unsigned *grid, const unsigned *block, unsigned first, unsigned last); // of twins.h, or null
};
extern "C" void ofgpuCpuTooMany(const char *kernel); // src/kernels.rs: says so and ends the program
// A __device__ variable: the kernels of a module leave it for its next ones.
struct GlobalRow {
    const char *name;
    void *at;
    unsigned long long bytes;
};
struct KernelSet {
    const KernelRow *kernels;
    unsigned count;
    void *constants; // what the kernels read as `G`
    unsigned long long bytes;
    const GlobalRow *globals;
    unsigned long long global_count;
};

namespace KERNELS {

// How a block's lanes run.
enum Way {
    EACH_LANE, // on their own, in the order of memory
    LAST_FIRST, // with sums: lanes.h
    ASK_FIRST,  // __syncthreads_or before anything is written: once to ask, then again
    ONE_LANE,   // the first does all
    ALONE,      // as ONE_LANE, and the block has no other: its loops with a barrier behind each are then loops
};

template <auto F> struct Call;
template <class... A, void (*F)(A...)> struct Call<F> {
    static constexpr unsigned count = sizeof...(A);
    static constexpr unsigned sizes[count + 1] = {sizeof(A)..., 0};
    template <unsigned long long... I> static __forceinline void with(void *const *p, std::index_sequence<I...>) { F(*(const A *)p[I]...); }
    static __forceinline void once(void *const *p) { with(p, std::make_index_sequence<sizeof...(A)>()); }
};

template <auto F> static __forceinline void everyLane(void *const *p, bool back) {
    const int nx = (int)lane.size.x, ny = (int)lane.size.y;
    if (back) {
        for (int y = ny - 1; y >= 0; y--)
            for (int x = nx - 1; x >= 0; x--) {
                lane.thread.x = x; lane.thread.y = y;
                lane.asks = lane.rooms = 0;
                Call<F>::once(p);
            }
    } else {
        for (int y = 0; y < ny; y++)
            for (int x = 0; x < nx; x++) {
                lane.thread.x = x; lane.thread.y = y;
                Call<F>::once(p);
            }
    }
}

template <auto F> static const char *nameOf = "a kernel";
template <auto F, Way HOW> static void run(void *const *p, const unsigned *grid, const unsigned *block, unsigned first, unsigned last) {
    lane.size = {block[0], block[1], block[2]};
    lane.grid = {grid[0], grid[1], grid[2]};
    lane.thread.z = 0;
    for (unsigned b = first; b < last; b++) {
        lane.block = {b % grid[0], b / grid[0] % grid[1], b / grid[0] / grid[1]};
        lane.any = 0;
        lane.awake = -1;
        lane.probe = false;
        if (HOW == ALONE) lane.size = {1, 1, 1};
        if (HOW == ONE_LANE || HOW == ALONE) {
            lane.thread.x = lane.thread.y = 0;
            Call<F>::once(p);
            continue;
        }
        if (HOW == ASK_FIRST && !blockAwake()) {
            lane.probe = true;
            everyLane<F>(p, false);
            lane.probe = false;
            if (!lane.any) continue;
        }
        everyLane<F>(p, HOW == LAST_FIRST);
        if (HOW == LAST_FIRST && lane.asks > MOST_ASKS) ofgpuCpuTooMany(nameOf<F>);
    }
}

#define KERNEL(name, way) {(nameOf<name> = #name), run<name, way>, Call<name>::sizes, Call<name>::count, nullptr}
#define KERNEL_AND(name, way, twin) {(nameOf<name> = #name), run<name, way>, Call<name>::sizes, Call<name>::count, twin}
}
