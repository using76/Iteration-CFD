// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// What every kernel of the ultrafast solver shares: the grid levels, the
// device-resident state of the run, index helpers and the deterministic block
// reductions. src/abi.rs holds the same structs for the host; a field added
// here is added there, and `abiSizes` lets the host check the sizes.
//
// Every sum over a pair of opposite neighbours is written (a + b), so that a
// mirrored case gives the mirrored bits (THEORY.md 8).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

#define FN __device__ __forceinline__
#define BX 32 // threads of a block along x: one warp reads one 128-byte line
#define BY 8

enum { WALL = 0, OPEN = 1, NONE = 2 }; // a side of the box; NONE: no such direction
enum { C_STEP = 0, C_PCG = 1, C_PAIR = 2 };
#define MAX_LEVELS 16
#define MAX_HARMONICS 8

struct Level {
    int n[3];          // cells
    int s[3];          // strides: 1, sx, sx sy
    int mid[3], sh[3]; // children of coarse cell I of THIS level's child: see start()
    int co[3];         // 1 if the next level is coarser along the direction
    int cells;
    float *b[3]; // face coefficients at the low face of a cell
    float *di;   // 1/diagonal, 0 where the diagonal is 0
    float *r, *x, *t;
};

struct Motion {
    int kind, rows; // 0 none, 1 harmonics, 2 table
    int count[6];
    double ramp;
    double amp[6][MAX_HARMONICS], period[6][MAX_HARMONICS], phase[6][MAX_HARMONICS];
    double *table; // t[rows], then y[rows], m[rows] for each coordinate
};

struct Ctl {
    double t, t_stop, t_end, dt, dt_prev, kick, dt_free;
    double geff[3], om[3], omd[3], pose[6];
    double rz, rz_old, rr, rr0, tol2;
    double u_sum, u_max;
    long long step, iters, sums[8]; // sums[7]: liquid gone through the open side, cells 2^-40
    float fg[3], fw[3], fwd[3], phi0, fkick, alpha, beta, lam; // lam: substep length, s
    int cond[4];
    int hold, diverged, n_batch, batch_max, pairs, npairs, it, it_peak, unconverged, warm;
    int pairs_peak, pad;
};

struct Row { double v[25]; };

struct Globals {
    Level L[MAX_LEVELS];
    int nlev, tail; // levels from `tail` on are handled inside one kernel
    int three;      // 0: one cell deep and no z motion
    int side[6];    // xlo xhi ylo yhi zlo zhi
    int it_max;
    float h[3], rh[3], w[3]; // spacing, 1/spacing, (hmin/h)^2
    float hmin;
    float rho1, rho2, mu1, mu2;
    float pfix[6];
    float rc[3], xref[3], xmid[3]; // rotation centre and reference point from the box centre; box centre
    double grav[3], centre[3], mid[3], ref[3];
    double max_co, wave_h, visc_dt, motion_dt, dt_max, tol_rel, tol_abs, u_bound;
    Motion mot;
    float *a[2], *q[2][3], *U[3], *F, *phi, *p, *pd, *Ap;
    unsigned char *c;
    double *part; // one value of a reduction per block
    long long *ipart;
    Ctl *ctl;
    Row *ring;
    unsigned long long handle[4];
};

extern __constant__ Globals G;

FN float sq(float x) { return x * x; }
FN float add3(float a, float b, float c) { return (a + c) + b; } // symmetric under reversal

// First child of coarse index I: pairs from both ends, and for an odd count a
// single or a triple in the middle, so the grouping is its own mirror image.
FN int start(const Level &l, int d, int I) {
    return l.co[d] ? 2 * I + (I > l.mid[d] ? l.sh[d] : 0) : I;
}
FN int parent(const Level &l, int d, int i) {
    if (!l.co[d]) return i;
    const int h = 2 * l.mid[d];
    if (l.sh[d] == 0 || i <= h) return i >> 1;
    return (i - l.sh[d]) >> 1;
}

// The reductions: one value per thread, added in pairs inside each warp, then
// over the block's warps, in f64 or integers; reduceParts adds the blocks. The
// order is fixed, so two runs give the same bits. The result is thread 0's;
// a barrier goes between two uses of the same `sm`.
template <class T, class Op> FN T blockReduce(T v, T *sm, Op op) {
    const int id = threadIdx.x + blockDim.x * threadIdx.y;
    for (int s = 16; s > 0; s >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, s));
    if ((id & 31) == 0) sm[id >> 5] = v;
    __syncthreads();
    if (id == 0) {
        const int warps = (blockDim.x * blockDim.y) >> 5;
        for (int w = 1; w < warps; w++) v = op(v, sm[w]);
    }
    return v;
}
struct Add { template <class T> FN T operator()(T a, T b) const { return a + b; } };
struct Max { template <class T> FN T operator()(T a, T b) const { return a > b ? a : b; } };
FN int blockId() { return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); }

FN void setCond(int which, int v) {
    G.ctl->cond[which] = v;
    if (G.handle[which]) cudaGraphSetConditional(G.handle[which], (unsigned)v);
}
