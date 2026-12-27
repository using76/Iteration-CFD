// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  cartesian_mg.cu - conjugate gradients preconditioned by a geometric V-cycle,
  for the assembled symmetric matrix of a Cartesian box, its cells in the
  box's own order (SPD-01, SPEC-LIT section 141.13).

  Written from:
    ofgpu SPEC-LIT.md section 141.13 and ultrafast-mode/THEORY.md section 5,
      this repository's own
    W. L. Briggs, V. E. Henson, S. F. McCormick, A Multigrid Tutorial, 2nd ed.
      (2000) - cited for the V-cycle, NOT read for this file
  No GPL-licensed source was consulted.

  The V-cycle is float in both builds; the conjugate gradients are ofscalar.
  Gather only, no atomic; the sums are f64 and in a fixed order. Compiled as a
  part of krylov.cu, whose stop word its kernels read.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

//- Two damped Jacobi sweeps before the coarse correction, mirrored after it.
#define MG_OM1 1.7f
#define MG_OM2 0.56f
//- Ints of one level in the descriptor; mirrored by LEVEL_INTS.
#define MG_LEVEL 24

struct MgLevel
{
    int n[3];                      // cells a side
    int s[3];                      // strides
    int cells;
    const oflabel* parent[3];      // [n] this level's index -> the coarser one's
    const oflabel* start[3];       // [n + 1] first finer index of each cell
    const float* ratio[3];         // [n + 1] finer distance / this one's across the plane
                                   // below a cell; at a wall, from the centre to it
    float *b[3];                   // coupling to the upper neighbour of an axis, >= 0
    float *ex;                     // the diagonal beyond the couplings' sum
    float *di;                     // 1/diagonal
    float *r, *x, *t;
};

OFGPU_DEV MgLevel mgLevel(const oflabel* __restrict__ lev, const oflabel* maps, float* pool, int v)
{
    const oflabel* __restrict__ d = lev + v*MG_LEVEL;
    MgLevel l;
    for (int a = 0; a < 3; a++)
    {
        l.n[a] = d[a];
        l.parent[a] = maps + d[4 + a];
        l.start[a] = maps + d[7 + a];
        l.ratio[a] = pool + d[10 + a];
        l.b[a] = pool + d[13 + a];
    }
    l.s[0] = 1; l.s[1] = d[0]; l.s[2] = d[0]*d[1];
    l.cells = d[3];
    l.ex = pool + d[16]; l.di = pool + d[17];
    l.r = pool + d[18]; l.x = pool + d[19]; l.t = pool + d[20];
    return l;
}

struct MgCell { int id, c[3]; };

OFGPU_DEV MgCell mgCell(const int n[3], int id)
{
    MgCell q;
    q.id = id;
    const int j = id/n[0];
    q.c[0] = id - j*n[0];
    q.c[2] = j/n[1];
    q.c[1] = j - q.c[2]*n[1];
    return q;
}

//- sum b*psi over the neighbours; val(axis, direction, id).
template<class V>
OFGPU_DEV float mgNeighbours(const MgLevel& l, const MgCell& q, V val)
{
    float s = 0.f;
    for (int a = 0; a < 3; a++)
    {
        if (q.c[a] > 0) s += l.b[a][q.id - l.s[a]]*val(a, -1, q.id - l.s[a]);
        if (q.c[a] + 1 < l.n[a]) s += l.b[a][q.id]*val(a, 1, q.id + l.s[a]);
    }
    return s;
}

//- (A psi)_c by differences, which a constant leaves at ex*psi exactly.
template<class V>
OFGPU_DEV float mgProduct(const MgLevel& l, const MgCell& q, float own, V val)
{
    float s = l.ex[q.id]*own;
    for (int a = 0; a < 3; a++)
    {
        if (q.c[a] > 0) s += l.b[a][q.id - l.s[a]]*(own - val(a, -1, q.id - l.s[a]));
        if (q.c[a] + 1 < l.n[a]) s += l.b[a][q.id]*(own - val(a, 1, q.id + l.s[a]));
    }
    return s;
}

//- Both sweeps before the correction, from zero, in one pass.
OFGPU_DEV void mgDown(const MgLevel& l, int id)
{
    const MgCell q = mgCell(l.n, id);
    const float di = l.di[id], x1 = MG_OM1*di*l.r[id];
    const float s = mgNeighbours(l, q, [&](int, int, int m) { return MG_OM1*l.di[m]*l.r[m]; });
    l.x[id] = x1 + MG_OM2*(di*(l.r[id] + s) - x1);
}

//- The residual of level l summed onto a cell of the coarser level m.
OFGPU_DEV void mgRestrict(const MgLevel& l, const MgLevel& m, int id)
{
    const MgCell q = mgCell(m.n, id);
    float s = 0.f;
    for (int k = m.start[2][q.c[2]]; k < m.start[2][q.c[2] + 1]; k++)
    for (int j = m.start[1][q.c[1]]; j < m.start[1][q.c[1] + 1]; j++)
    for (int i = m.start[0][q.c[0]]; i < m.start[0][q.c[0] + 1]; i++)
    {
        MgCell f;
        f.id = i + l.s[1]*j + l.s[2]*k;
        f.c[0] = i; f.c[1] = j; f.c[2] = k;
        s += l.r[f.id] - mgProduct(l, f, l.x[f.id], [&](int, int, int c) { return l.x[c]; });
    }
    m.r[id] = s;
}

//- The coarser level's answer added, then the first mirrored sweep.
OFGPU_DEV void mgUp(const MgLevel& l, const MgLevel& m, int id)
{
    const MgCell q = mgCell(l.n, id);
    int p[3];
    for (int a = 0; a < 3; a++) p[a] = l.parent[a][q.c[a]];
    const int pid = p[0] + m.s[1]*p[1] + m.s[2]*p[2];
    const float y = l.x[id] + m.x[pid];
    const float Ay = mgProduct(l, q, y, [&](int a, int side, int c)
    {
        return l.x[c] + m.x[pid + (l.parent[a][q.c[a] + side] - p[a])*m.s[a]];
    });
    l.t[id] = y + MG_OM2*l.di[id]*(l.r[id] - Ay);
}

OFGPU_DEV float mgLast(const MgLevel& l, int id)
{
    const MgCell q = mgCell(l.n, id);
    const float t = l.t[id];
    const float At = mgProduct(l, q, t, [&](int, int, int c) { return l.t[c]; });
    return l.x[id] = t + MG_OM1*l.di[id]*(l.r[id] - At);
}

//- The coupling of cell q of level m to its upper neighbour along axis a: the
//  finer couplings through the face between them times the ratio of the
//  centre distances.
OFGPU_DEV float mgFace(const MgLevel& l, const MgLevel& m, const int c[3], int a)
{
    const int o = (a + 1)%3, w = (a + 2)%3;
    const int i = m.start[a][c[a] + 1] - 1;
    float s = 0.f;
    for (int g = m.start[w][c[w]]; g < m.start[w][c[w] + 1]; g++)
    for (int h = m.start[o][c[o]]; h < m.start[o][c[o] + 1]; h++)
        s += l.b[a][i*l.s[a] + h*l.s[o] + g*l.s[w]];
    return s*m.ratio[a][c[a] + 1];
}

//- While the coefficients are made, r, x and t of a level hold what of the
//  excess goes through the box's sides across x, y and z.
OFGPU_DEV float* mgSides(const MgLevel& l, int a) { return a == 0 ? l.r : a == 1 ? l.x : l.t; }

OFGPU_DEV void mgCoarsen(const MgLevel& l, const MgLevel& m, int id)
{
    const MgCell q = mgCell(m.n, id);
    float D = 0.f;
    for (int a = 0; a < 3; a++)
    {
        const float up = q.c[a] + 1 < m.n[a] ? mgFace(l, m, q.c, a) : 0.f;
        m.b[a][id] = up;
        D += up;
        if (q.c[a] > 0)
        {
            int c[3] = {q.c[0], q.c[1], q.c[2]};
            c[a]--;
            D += mgFace(l, m, c, a);
        }
    }
    // An open side is a face like the others, a pinned cell's part is summed.
    float ex = 0.f, side[3] = {0.f, 0.f, 0.f};
    for (int k = m.start[2][q.c[2]]; k < m.start[2][q.c[2] + 1]; k++)
    for (int j = m.start[1][q.c[1]]; j < m.start[1][q.c[1] + 1]; j++)
    for (int i = m.start[0][q.c[0]]; i < m.start[0][q.c[0] + 1]; i++)
    {
        const int c[3] = {i, j, k}, f = i + l.s[1]*j + l.s[2]*k;
        float own = l.ex[f];
        for (int a = 0; a < 3; a++)
        {
            const float v = mgSides(l, a)[f];
            own -= v;
            side[a] += v*m.ratio[a][c[a] == 0 ? 0 : m.n[a]];
        }
        ex += own > 0.f ? own : 0.f;
    }
    for (int a = 0; a < 3; a++)
    {
        mgSides(m, a)[id] = side[a];
        ex += side[a];
    }
    m.ex[id] = ex;
    D += ex;
    m.di[id] = D > 0.f ? 1.f/D : 0.f;
}

// --------------------------------------------------------------------------
//  Per solve: the coefficients
// --------------------------------------------------------------------------

//- The matrix in the box's order (A: diagonal, then the upper coupling of each
//  axis, sign included) and level 0 of the cycle.
//
//  A matrix assembled with a negative diagonal is preconditioned as its
//  negative. An excess within rounding of the diagonal is none: a closed
//  domain's matrix is singular, and must be so on every level. What the
//  patches folded into the diagonal is kept apart, axis by axis.
extern "C" __global__ void cmgGather
(
    ofscalar* __restrict__ A,
    ofscalar* __restrict__ weight,          // the diagonal's magnitude
    const ofscalar* __restrict__ diag,
    const ofscalar* __restrict__ upper,
    const ofscalar* __restrict__ internalCoeffs,
    const oflabel* __restrict__ cellOf,
    const oflabel* __restrict__ faceOf,     // [3*nCells] upper face, -1 none
    const oflabel* __restrict__ outerOf,    // the sides' faces: -x, +x, -y, ...
    const oflabel* lev,
    const oflabel* maps,
    float* pool,
    ofscalar round,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;
    const MgLevel l = mgLevel(lev, maps, pool, 0);
    const MgCell q = mgCell(l.n, c);

    const ofscalar D = diag[cellOf[c]];
    const ofscalar sgn = D < (ofscalar)0 ? (ofscalar)-1 : (ofscalar)1;
    weight[c] = sgn*D;
    ofscalar ex = sgn*D;
    for (int a = 0; a < 3; a++)
    {
        const oflabel f = faceOf[a*nCells + c];
        const ofscalar u = f >= 0 ? upper[f] : (ofscalar)0;
        A[(a + 1)*nCells + c] = u;
        l.b[a][c] = (float)(-sgn*u);
        ex += sgn*u;
        if (q.c[a] > 0) ex += sgn*upper[faceOf[a*nCells + c - l.s[a]]];
    }
    // The iteration's own product is written in the excess and differences, so
    // that a constant has none in either build where the matrix gives it none.
    A[c] = ex > round*sgn*D || ex < -round*sgn*D ? sgn*ex : (ofscalar)0;
    float left = ex > round*sgn*D ? (float)ex : 0.f;
    l.ex[c] = left;
    for (int a = 0, base = 0; a < 3; a++)
    {
        const int o = (a + 1)%3, w = (a + 2)%3, plane = l.n[o]*l.n[w], at = base + q.c[o] + l.n[o]*q.c[w];
        ofscalar g = 0;
        if (q.c[a] == 0) g += sgn*internalCoeffs[outerOf[at]];
        if (q.c[a] + 1 == l.n[a]) g += sgn*internalCoeffs[outerOf[at + plane]];
        const float v = fminf(fmaxf((float)g, 0.f), left);
        mgSides(l, a)[c] = v;
        left -= v;
        base += 2*plane;
    }
    l.di[c] = D != (ofscalar)0 ? (float)((ofscalar)1/(sgn*D)) : 0.f;
}

extern "C" __global__ void cmgCoarsen(const oflabel* lev, const oflabel* maps, float* pool, oflabel v)
{
    const MgLevel m = mgLevel(lev, maps, pool, v);
    const int id = OFGPU_TID;
    if (id < m.cells) mgCoarsen(mgLevel(lev, maps, pool, v - 1), m, id);
}

#define MG_EACH(l, body)                                                     \
    for (int id = threadIdx.x; id < (l).cells; id += blockDim.x) { body; }   \
    __syncthreads();

extern "C" __global__ void cmgCoarsenTail(const oflabel* lev, const oflabel* maps, float* pool, oflabel tail, oflabel nLev)
{
    for (int v = tail; v < nLev; v++)
    {
        const MgLevel l = mgLevel(lev, maps, pool, v - 1), m = mgLevel(lev, maps, pool, v);
        MG_EACH(m, mgCoarsen(l, m, id))
    }
}

// --------------------------------------------------------------------------
//  The V-cycle
// --------------------------------------------------------------------------

extern "C" __global__ void cmgDown(const oflabel* lev, const oflabel* maps, float* pool, oflabel v)
{
    OFGPU_STOP_GATE
    const MgLevel l = mgLevel(lev, maps, pool, v);
    const int id = OFGPU_TID;
    if (id < l.cells) mgDown(l, id);
}

//- Onto level v from level v - 1.
extern "C" __global__ void cmgRestrict(const oflabel* lev, const oflabel* maps, float* pool, oflabel v)
{
    OFGPU_STOP_GATE
    const MgLevel m = mgLevel(lev, maps, pool, v);
    const int id = OFGPU_TID;
    if (id < m.cells) mgRestrict(mgLevel(lev, maps, pool, v - 1), m, id);
}

extern "C" __global__ void cmgUp(const oflabel* lev, const oflabel* maps, float* pool, oflabel v)
{
    OFGPU_STOP_GATE
    const MgLevel l = mgLevel(lev, maps, pool, v);
    const int id = OFGPU_TID;
    if (id < l.cells) mgUp(l, mgLevel(lev, maps, pool, v + 1), id);
}

extern "C" __global__ void cmgLast(const oflabel* lev, const oflabel* maps, float* pool, oflabel v)
{
    OFGPU_STOP_GATE
    const MgLevel l = mgLevel(lev, maps, pool, v);
    const int id = OFGPU_TID;
    if (id < l.cells) mgLast(l, id);
}

//- The levels from `tail` on in one block, a launch each costing more than the
//  work there. The last level is one cell, solved exactly: its diagonal is the
//  matrix's whole excess, and with none there is nothing to correct.
extern "C" __global__ void cmgTail(const oflabel* lev, const oflabel* maps, float* pool, oflabel tail, oflabel nLev)
{
    OFGPU_STOP_GATE
    for (int v = tail; v < nLev; v++)
    {
        const MgLevel l = mgLevel(lev, maps, pool, v - 1), m = mgLevel(lev, maps, pool, v);
        MG_EACH(m, mgRestrict(l, m, id))
        if (v + 1 < nLev) { MG_EACH(m, mgDown(m, id)) }
        else { MG_EACH(m, m.x[id] = m.di[id]*m.r[id]) }
    }
    for (int v = nLev - 2; v >= tail; v--)
    {
        const MgLevel l = mgLevel(lev, maps, pool, v), m = mgLevel(lev, maps, pool, v + 1);
        MG_EACH(l, mgUp(l, m, id))
        MG_EACH(l, mgLast(l, id))
    }
}

// --------------------------------------------------------------------------
//  Conjugate gradients
// --------------------------------------------------------------------------

OFGPU_DEV ofacc mgWarpSum(ofacc v)
{
    for (int k = 16; k > 0; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
    return v;
}

//- Sum over a block of 256; valid in thread 0.
OFGPU_DEV ofacc mgBlockSum(ofacc v)
{
    __shared__ ofacc w[32];
    v = mgWarpSum(v);
    if ((threadIdx.x & 31u) == 0) w[threadIdx.x >> 5] = v;
    __syncthreads();
    v = threadIdx.x < ((blockDim.x + 31u) >> 5) ? w[threadIdx.x] : (ofacc)0;
    return threadIdx.x < 32u ? mgWarpSum(v) : v;
}

//- The last sweep of the finest level, z, with r.z.
extern "C" __global__ void cmgLastDot(ofacc* __restrict__ partials, const oflabel* lev, const oflabel* maps, float* pool)
{
    OFGPU_STOP_GATE
    const MgLevel l = mgLevel(lev, maps, pool, 0);
    ofacc s = 0;
    for (int id = OFGPU_TID; id < l.cells; id += blockDim.x*gridDim.x) s += (ofacc)mgLast(l, id)*(ofacc)l.r[id];
    s = mgBlockSum(s);
    if (threadIdx.x == 0) partials[blockIdx.x] = s;
}

//- The residual into the box's order.
//- Where the matrix is singular (no excess in all the box) a constant is
//  neither in the residual the iteration can remove nor in the answer. The
//  mean is taken off the one, and off the other the mean weighted by the
//  diagonal: a row rounded to f32 has a sum of some part of its diagonal, and
//  the residual gets that times the answer.
OFGPU_DEV ofscalar mgShift(const ofscalar* sum, ofscalar weight, const float* exLast)
{
    return exLast[0] == 0.f && weight > (ofscalar)0 ? sum[0]/weight : (ofscalar)0;
}

extern "C" __global__ void cmgStart
(
    ofscalar* __restrict__ r,
    ofscalar* __restrict__ e,
    float* __restrict__ rf,
    const ofscalar* __restrict__ src,
    const ofscalar* __restrict__ sum,
    const float* exLast,
    const oflabel* __restrict__ cellOf,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c >= nCells) return;
    const ofscalar v = src[cellOf[c]] - mgShift(sum, (ofscalar)nCells, exLast);
    r[c] = v;
    rf[c] = (float)v;
    e[c] = 0;
}

//- p' = z + beta p, q = A p', and p'.q. A holds the diagonal's excess over the
//  row's couplings and the upper couplings.
extern "C" __global__ void cmgDirection
(
    ofacc* __restrict__ partials,
    ofscalar* __restrict__ pNew,
    ofscalar* __restrict__ q,
    const ofscalar* __restrict__ p,
    const float* __restrict__ z,
    const ofscalar* __restrict__ A,
    const ofscalar* __restrict__ betaPtr,
    oflabel nx, oflabel ny, oflabel nz,
    oflabel first
)
{
    OFGPU_STOP_GATE
    const int n[3] = {nx, ny, nz}, s[3] = {1, nx, nx*ny}, cells = nx*ny*nz;
    const ofscalar beta = first ? (ofscalar)0 : betaPtr[0];
    ofacc acc = 0;
    for (int id = OFGPU_TID; id < cells; id += blockDim.x*gridDim.x)
    {
        const MgCell c = mgCell(n, id);
        const ofscalar d = (ofscalar)z[id] + beta*p[id];
        ofscalar Ap = A[id]*d;
        for (int a = 0; a < 3; a++)
        {
            const ofscalar* __restrict__ u = A + (a + 1)*cells;
            if (c.c[a] > 0) { const int m = id - s[a]; Ap += u[m]*((ofscalar)z[m] + beta*p[m] - d); }
            if (c.c[a] + 1 < n[a]) { const int m = id + s[a]; Ap += u[id]*((ofscalar)z[m] + beta*p[m] - d); }
        }
        pNew[id] = d;
        q[id] = Ap;
        acc += (ofacc)d*(ofacc)Ap;
    }
    acc = mgBlockSum(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}

//- e += alpha p, r -= alpha q, and sum|r|.
extern "C" __global__ void cmgUpdate
(
    ofacc* __restrict__ partials,
    ofscalar* __restrict__ e,
    ofscalar* __restrict__ r,
    float* __restrict__ rf,
    const ofscalar* __restrict__ p,
    const ofscalar* __restrict__ q,
    const ofscalar* __restrict__ alphaPtr,
    oflabel nCells
)
{
    OFGPU_STOP_GATE
    const ofscalar alpha = alphaPtr[0];
    ofacc acc = 0;
    for (int id = OFGPU_TID; id < nCells; id += blockDim.x*gridDim.x)
    {
        e[id] += alpha*p[id];
        const ofscalar v = r[id] - alpha*q[id];
        r[id] = v;
        rf[id] = (float)v;
        acc += (ofacc)(v < (ofscalar)0 ? -v : v);
    }
    acc = mgBlockSum(acc);
    if (threadIdx.x == 0) partials[blockIdx.x] = acc;
}

//- psi += e, back in the mesh's order: once, when the solve has stopped after
//  an iteration, or when `last` says that no more will come.
extern "C" __global__ void cmgFinish
(
    ofscalar* __restrict__ psi,
    const ofscalar* __restrict__ e,
    const ofscalar* __restrict__ sum,
    const ofscalar* __restrict__ weight,
    const float* exLast,
    const oflabel* __restrict__ cellOf,
    oflabel nCells,
    oflabel last
)
{
    const oflabel c = OFGPU_TID;
    if (kryStop[0] == 1 ? kryStop[1] == 0 : (kryStop[0] != 0 || !last)) return;
    if (c < nCells) psi[cellOf[c]] += e[c] - mgShift(sum, weight[0], exLast);
}

//- y = z in the mesh's order: the preconditioner alone.
extern "C" __global__ void cmgScatter
(
    ofscalar* __restrict__ y,
    const float* __restrict__ z,
    const oflabel* __restrict__ cellOf,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c < nCells) y[cellOf[c]] = (ofscalar)z[c];
}

// --------------------------------------------------------------------------
//  The cycle as the preconditioner of a method in the mesh's order (SPD-03)
// --------------------------------------------------------------------------

//- Where the matrix is singular, the mean off a residual, which no iteration
//  can remove.
extern "C" __global__ void cmgOffMean
(
    ofscalar* __restrict__ r,
    const ofscalar* __restrict__ sum,
    const float* exLast,
    oflabel nCells
)
{
    const oflabel c = OFGPU_TID;
    if (c < nCells) r[c] -= mgShift(sum, (ofscalar)nCells, exLast);
}

//- The vector to be preconditioned into the box's order.
extern "C" __global__ void cmgTake
(
    float* __restrict__ rf,
    const ofscalar* __restrict__ x,
    const oflabel* __restrict__ cellOf,
    oflabel nCells
)
{
    OFGPU_STOP_GATE
    const oflabel c = OFGPU_TID;
    if (c < nCells) rf[c] = (float)x[cellOf[c]];
}

//- The sum of z weighted by the diagonal, in parts.
extern "C" __global__ void cmgWeigh
(
    ofacc* __restrict__ partials,
    const float* __restrict__ z,
    const ofscalar* __restrict__ weight,
    const float* exLast,
    oflabel nCells
)
{
    OFGPU_STOP_GATE
    if (exLast[0] != 0.f) return;
    ofacc s = 0;
    for (int id = OFGPU_TID; id < nCells; id += blockDim.x*gridDim.x) s += (ofacc)z[id]*(ofacc)weight[id];
    s = mgBlockSum(s);
    if (threadIdx.x == 0) partials[blockIdx.x] = s;
}

//- y = z in the mesh's order, and where the matrix is singular with the
//  weighted mean off it, as cmgFinish takes it off the answer: each direction
//  of the search is then without a constant, and so is their sum.
extern "C" __global__ void cmgGive
(
    ofscalar* __restrict__ y,
    const float* __restrict__ z,
    const ofscalar* __restrict__ sum,
    const ofscalar* __restrict__ weight,
    const float* exLast,
    const oflabel* __restrict__ cellOf,
    oflabel nCells
)
{
    OFGPU_STOP_GATE
    const oflabel c = OFGPU_TID;
    if (c < nCells) y[cellOf[c]] = (ofscalar)z[c] - mgShift(sum, weight[0], exLast);
}
