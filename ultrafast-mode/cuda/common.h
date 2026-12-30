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
#ifdef OFGPU_SAME_MATH // to compare with the processor's build: cpu/README.md
#include "../../cpu/shim/same_math.h"
#endif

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

// The gas of a closed tank (THEORY.md 14), 0 without vof.gasSpace. SI; `mass`
// and `energy` for a cell's volume of 1 m3. Temperatures but `t` from the
// saturation the run starts at.
struct Gas {
    double p, rho, mass, energy, t, t_sat;
    double enthalpy;       // of the saturated vapour at p, J/kg
    double mean;           // of what the gas's cells hold, less `off`
    double side;           // what of Ctl::side[1] is in `energy`
    double exact[2];       // `surf`
    double made, left;     // the volume the surface makes, cells/s; the largest sum of all sources over that
    double vented, vent;   // since the start, and in the last step, as `mass`
    float surf[2], moved[2]; // the surface's T as each phase's cells count it, and its change in the last step
    float off;             // the gas's cells hold T less this
    float thin;            // density at the start over the density
    float kd, vol[2];      // as those of Globals, now
    float flow, sink;      // the divergence of a cell a volume 1 of whose liquid became vapour in the last step; and of the gas, 1/s
    float pad;
};

// A wall with a history (THEORY.md 16). MODES a phase, the FIRST of them the
// slab's own; the sums of a step: the heat into the fluid through each patch,
// J, then the walls' area, that times their T, the heat they hold, and the
// liquid that boiled there, 2^-50 cells.
constexpr int MODES = 16, FIRST = 4, SKIN_AREA = 6, SKIN_T = 7, SKIN_HELD = 8, SKIN_BOILED = 9, SKIN_SUMS = 10;
struct Skin {
    float y[2][MODES];   // the modes beside the liquid and the gas, K
    float t, t0;         // of the wall now and at its start, from the saturation the run starts at, K; NaN: not begun
    float wet;           // the liquid's share of the face; below 0: not begun
    float area;          // 1/m of a cell's volume
    int id, inner, next; // the cell, the one further in where that one is small, and the next; -1: none
    int dir, patch;      // the side the wall is on as `Globals::side`; of `Globals::outside`
};
struct Outside { // what a patch has behind it: the wall held, a flux q, or a film h to the temperature t
    int kind, layer;     // 0, 1, 2; is the fluid's layer by its history, or by the cells
    float q, h, t, cap;  // W/m2, W/(m2 K), K from the start's saturation, J/(m2 K)
};

// The liquid that boiled at an element of the walls in the step, 2^-50 cells, the
// cell it comes off, and the one whose gas the vapour joins (THEORY.md 17.3).
struct Steam { long long y; int to, out; };

// What the fluid does to the tank (THEORY.md 18). An opening `lo` and `hi` of the
// cell's sides along d and the share `cap` of it that is in the tank: the wall
// has what they leave, and a face alone is the side less its own share.
struct Face {
    int id;          // the cell; -1: none, to fill a block
    short d, open;   // the axis; not a wall but an open side
    float lo, hi, cap, n[3];
};
struct Point { int id; float x[3], n[3]; }; // from the box's centre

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
    // Phase change (THEORY.md 9), 0 without it. Volumes in cells of liquid,
    // heats of the last step in K cells, areas in cells/m.
    double evaporated, heat[2], area, age, warm_max, content[2], left_out, out, out_step;
    // The books (THEORY.md 9.5): what the liquid's volume and each phase's heat
    // must be, what is to be mended in the next step, what was so far.
    double p_level; // of the last step's pressure, in a sealed tank
    double volume0, due[2], mend_volume, mend_heat[2], mended_volume, mended_heat[2];
    long long owed, side[2]; // 2^-50 cells; heat out through the sides, 2^-36 K cells
    // The liquid's mechanical energy (THEORY.md 9.4): over the cells, 2^-30, its
    // kinetic energy and the power of the frame's forces on it before and after
    // the transport; then per kg.
    long long energy, power[2], own;        // own: the kinetic energy of the liquid alone
    double kinetic, half_work;              // of the step before
    double kinetic_mean, loss_mean, breaking; // over a natural period, m2/s2 and W/kg; what of the loss is breaking
    double liquid_mean;                     // as kinetic_mean, of the liquid alone
    double lost, broke;                     // since the start: J/kg, and seconds in which the surface broke
    double near;                            // the loss over what a wave that holds may lose; above 1 the surface breaks
    double depth;                           // what conduction may have made of the sum of A sqrt(tau), cells/m s^(1/2): the heat the layer lacks
    int busy;                               // cells of the wall's list with a surface near, after this sweep
    float too_old;                          // by what the ages are to be multiplied, for the books of that heat
    float b_break, exchange;                // the renewal by breaking, 1/s; the share of the surface that exchanges heat
    Gas gas;
    long long skin[SKIN_SUMS];
    double boiled;                          // since the start, cells
    double crest;                           // the surface's mean height along the last step's gravity, m; `crested`: known
    long long crests[2], hottest;           // of the step: the sum of A z, 2^-28, and of A, 2^-24; the warmest liquid against its depth, 2^-28 K
    int crested;
    float mix;                              // the diffusivity of the liquid's layer under a wave over the molecular, 1 or more
};

struct Row { double v[66]; };

// A cell that a wall cuts or a plate touches, or a closed one next to those
// (THEORY.md 12.2): the tank is where m.x < w, x in cells from the centre.
struct Wall {
    float m[3], w, area; // the wall's area, 1/m of the cell's volume
    int id, listed;      // of the 27 cells round it those in the list, a bit each
    short layer, shut;   // 0 in the tank, 1 and 2 beyond it; plates at its faces, two bits an axis
};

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
    // Phase change alone: null and 0 without it. Index 0 the liquid, 1 the gas.
    int heat;
    int sealed;            // the tank has walls all round: its pressure is known but for a constant
    float renew;           // 0.08 pi/sqrt(nu), THEORY.md 9.4; 0: breaking does not renew the surface
    double w1, still;      // first natural frequency, 1/s, 0 without one; area of the still surface, 1/m of a cell
    double whole;          // twice the liquid's kinetic energy, m2/s2, up to which no wave is steep enough to break
    double mixes;          // the liquid's kinetic energy, m2/s2, from which on a wave mixes the layer, THEORY.md 9.10; 0: none does
    float kd[2];           // k/(rho cp), m2/s
    float vol[2];          // liquid evaporated by the heat of 1 K in a cell of the phase, cells
    int tbc[6];            // T on a side: 0 no flux, 1 held, 2 a heat flux, 3 the gas that enters
    float tval[6][2];      // K above saturation, or K m/s for either phase
    float *th[2][2], *th0; // [buffer][phase], K above saturation; the substep's start
    float *tau[2];         // age of the surface in the cell, s; below 0: no surface
    float *area;           // the surface's, 1/m of the cell's volume
    unsigned short *face;  // its direction: see packFace
    int *awake, grid[2];   // a block of cells: is anything of this in it
    int *rate[2];          // share of its heat a cell gives in the step, 2^-30
    long long *owed[2];    // liquid to evaporate, 2^-50 cells: left over, and new
    double counted;        // cells with liquid or gas in them
    // A tank that is not its box (THEORY.md 12): null and 0 without one.
    float *open[3], *cap;  // share of a face that is open; volume of a cell that is
    float *real[2];        // the liquid's share of `cap`; `a` is then that of the whole cell below the surface's plane
    int *slot;             // a cell's place in `wall`; -2 solid far from the tank; else a whole cell: see WHOLE
    Wall *wall;
    float *plane[2];
    float *rimPlane;       // of the whole cells next to the wall's, that of the last sweep, where they are mixed
    int *rim;              // those cells
    int *busy;             // places in `wall`: the first Ctl::busy have a surface near
    int *near;             // the cells whose shares are read, two values each: see `Near`
    int walls, wbc;        // the wall's T as `tbc`
    int cuts;              // the first of `wall` are the cells that a slanted wall cuts and those that lent volume
    int opens, second;     // of `wall`, the first beyond the tank and the first of layer 2
    int rims;              // the length of `rim`
    int nears[5];          // where the parts of `near` begin, of the sweeps along x, y, z and the predictor
    float wval[2];
    int pad[3], user[3];   // the case's mesh in the device's, which has closed cells round every wall
    // A closed tank (THEORY.md 14): null and 0 without vof.gasSpace.
    double *law;           // gas.rs's tables
    double law_p0, law_dp, law_drho, p_low, p_high;
    double t_start, latent, rho_l, rho_g, cp_g, cv_g; // T_sat, latent heat and densities at the start
    double space;          // all of the tank, cells
    double lap;            // sum of 1/h2 that bounds a step of conduction
    float *src;            // liquid that became vapour in the last step, cells, where the vapour goes
    long long *made;       // the same as it is gathered, 2^-50
    float *age[2];         // of the gas's layer; `tau` is the liquid's. Null where `tau` is that of both
    double p_vent;         // the vent keeps the pressure at or below this, Pa; 0: no vent
    // Buoyancy inside the phases (THEORY.md 15); 0 without vof.buoyancy.
    float expand[2];       // thermal expansion, 1/K
    float level[2];        // the temperature, as `th` holds it, at which the phase has its stated density
    // Walls with a history (THEORY.md 16); 0 without them.
    Skin *skin;
    long long *gain[2];    // heat for a cell from its walls, K cells, 2^-44
    int *skin_cell;        // the cells beside them, each once
    int skins, skin_cells;
    Outside outside[6];
    float kappa[2], cell_volume, modes_rest;                           // W/(m K), m3; what the modes leave out of a slab's heat
    float mode_rate[MODES], mode_share[MODES], mode_far[FIRST], pad2;  // see src/wall.rs
    // Boiling at the walls (THEORY.md 17); 0 without it.
    float *boil;           // src/boiling.rs's tables
    Steam *steam;          // one for each of `skin`
    float boil_p0, boil_dp, boil_x0, boil_dx;
    float p_gas, bulk;     // Pa, of a tank whose gas has no pressure of its own; K, how far the liquid may be above saturation at its depth
    // Loads (THEORY.md 18); 0 without vof.loads and vof.pressurePoints.
    Face *load_face;
    Point *load_point;
    double *load_part, *load_sum, *load_ring; // of the blocks, the patches and the steps of a batch
    float *load_phi;       // the surface's potential, `phi` where that is still there
    int *load_first;       // the first block of each patch
    int load_faces, load_patches, load_points, load_len, load_blocks; // the last: of all cells
    float load_area[3];    // of a cell's side across each axis, m2
};

extern __constant__ Globals G;

#ifdef SHAPED_TANK
constexpr bool SHAPED = true;
#else
constexpr bool SHAPED = false;
#endif
#ifdef CLOSED_TANK
constexpr bool CLOSED = true;
#else
constexpr bool CLOSED = false;
#endif
// `slot` of a whole cell is WHOLE less four bits and 16 times one more than its
// place in `rim`, which only those next to the wall's have. A bit for each
// kernel that reads a share other than 1 for it: the sweeps along x, y, z and
// the predictor.
constexpr int WHOLE = -8, FORCES = 3;
FN bool isWhole(int slot) { return slot <= WHOLE; }
FN bool isClear(int kernel, int slot) { return slot <= WHOLE && !((WHOLE - slot) >> kernel & 1); }
FN int rimOf(int slot) { return slot <= WHOLE ? ((WHOLE - slot) >> 4) - 1 : -1; }
// The openings, all 1 in a box.
FN float openAt(int d, int id) { if constexpr (SHAPED) return G.open[d][id]; else return 1.f; }
FN float capAt(int id) { if constexpr (SHAPED) return G.cap[id]; else return 1.f; }
// The liquid's share of what is open of each cell.
FN const float *liquid(int s) { if constexpr (SHAPED) return G.real[s]; else return G.a[s]; }

FN float sq(float x) { return x * x; }
// a/b with b neither 0 nor infinite. The device divides 0 by a slow way round,
// and beside a wall most of what is divided is 0.
FN float over(float a, float b) {
    if (a == 0.f) return 0.f;
    return a / b;
}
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

#ifdef OFGPU_CPU // compiled for the processor (cpu/shim), where a block has no barriers
#include "lanes.h"
#else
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
#endif
struct Add { template <class T> FN T operator()(T a, T b) const { return a + b; } };
struct Max { template <class T> FN T operator()(T a, T b) const { return a > b ? a : b; } };
FN int blockId() { return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); }

FN void setCond(int which, int v) {
    G.ctl->cond[which] = v;
    if (G.handle[which]) cudaGraphSetConditional(G.handle[which], (unsigned)v);
}
