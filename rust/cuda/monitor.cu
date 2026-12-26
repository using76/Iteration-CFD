// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  monitor.cu - probes, forces on named walls and time averages, SPEC-LIT 166.

  Written from:
    ofgpu SPEC-LIT.md 166.2 - a probe's value, the cell's plus a fixed sum of
      differences to its neighbours (166.3)
    ofgpu SPEC-LIT.md 166.3 - the pressure force, the wall friction and their
      moments about a point (166.4)-(166.6)
    ofgpu SPEC-LIT.md 161.5, 161.12 - the traction and the fixed-order fold
    ofgpu SPEC-LIT.md 166.6 - the weighted running mean and covariance
      (166.8), (166.9)
    D. H. D. West, Comm. ACM 22(9) (1979) 532-535 - updating mean and
      variance estimates

  Provenance: LITERATURE.
  No GPL-licensed source was consulted.

  Every number these kernels form is double in both builds. The probe kernels
  and the averages are per-item maps; monForce folds in a fixed order, a
  block of MON_THREADS threads at a time and then the blocks, whose number the
  host takes from the number of faces, so equal fields give equal bits. Each
  writes into the row `base` of the block on the card.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

#define MON_THREADS 256

/*---------------------------------------------------------------------------*\
  monProbeScalar - one thread per probe of this field (SPEC-LIT 166.2).

  The probe's terms are start[t] .. start[t+1]; idx >= 0 is a cell, idx < 0
  the boundary face -(idx + 1). A probe on a cell's centre has no term, so
  its value is the cell's to the bit.
\*---------------------------------------------------------------------------*/
extern "C" __global__ void monProbeScalar
(
    double* __restrict__ block,
    oflabel base,
    const oflabel* __restrict__ column,
    const oflabel* __restrict__ cells,
    const oflabel* __restrict__ start,
    const oflabel* __restrict__ idx,
    const double* __restrict__ coeff,
    const ofscalar* __restrict__ f,
    const ofscalar* __restrict__ fB,
    oflabel n
)
{
    const oflabel t = OFGPU_TID;
    if (t >= n) return;
    const double c0 = (double)f[cells[t]];
    double v = c0;
    for (oflabel j = start[t]; j < start[t + 1]; ++j)
    {
        const oflabel k = idx[j];
        v += coeff[j]*((double)(k >= 0 ? f[k] : fB[-(k + 1)]) - c0);
    }
    block[base + column[t]] = v;
}

/*---------------------------------------------------------------------------*\
  monProbeVector - monProbeScalar for a vector field: three columns.
\*---------------------------------------------------------------------------*/
extern "C" __global__ void monProbeVector
(
    double* __restrict__ block,
    oflabel base,
    const oflabel* __restrict__ column,
    const oflabel* __restrict__ cells,
    const oflabel* __restrict__ start,
    const oflabel* __restrict__ idx,
    const double* __restrict__ coeff,
    const ofvec3* __restrict__ f,
    const ofvec3* __restrict__ fB,
    oflabel n
)
{
    const oflabel t = OFGPU_TID;
    if (t >= n) return;
    const ofvec3 c0 = f[cells[t]];
    double x = (double)c0.x, y = (double)c0.y, z = (double)c0.z;
    for (oflabel j = start[t]; j < start[t + 1]; ++j)
    {
        const oflabel k = idx[j];
        const ofvec3 q = k >= 0 ? f[k] : fB[-(k + 1)];
        x += coeff[j]*((double)q.x - (double)c0.x);
        y += coeff[j]*((double)q.y - (double)c0.y);
        z += coeff[j]*((double)q.z - (double)c0.z);
    }
    double* o = block + base + column[t];
    o[0] = x;
    o[1] = y;
    o[2] = z;
}

/*---------------------------------------------------------------------------*\
  monForce - the force and moment of the fluid on a list of boundary faces
  (SPEC-LIT 166.3). Blocks of MON_THREADS threads; block b writes its twelve
  numbers 12 b behind the first's: one block writes the row itself.

  The face pressure is
      s (pB + e + c + h.x) + rhoB (q.x),   s = rhoB where MON_P_RHO, else pScale
  with, on a face where the solver's p has a zero gradient, e = b_P . (x_f - x_P),
  b_P the body force of the momentum equation from the cell's own value v:
  (cRef/v - 1) g with MON_COL_RATIO (v floored at cSlope), -cSlope (v - cRef) g
  with MON_COL_LINEAR; e = 0 without either (SPEC-LIT 166.3)
  and the face viscosity
      m + rho nutB   or, with MON_MU_KIN,   rhoB (m + nutB),
  m = muB[i], or mu0 without one; an array the flags do not name is not read.
  Twelve numbers: the pressure's force and moment, the friction's force and
  moment.
\*---------------------------------------------------------------------------*/
#define MON_HAS_P    1
#define MON_HAS_RHO  2
#define MON_P_RHO    4
#define MON_HAS_MU   8
#define MON_MU_KIN  16
#define MON_HAS_NUT 32
#define MON_COL_RATIO  64
#define MON_COL_LINEAR 128

extern "C" __global__ void monForce
(
    double* __restrict__ block,
    oflabel base,
    oflabel column,
    const oflabel* __restrict__ faces,
    const ofvec3* __restrict__ U,
    const ofvec3* __restrict__ UB,
    const ofscalar* __restrict__ pB,
    const ofscalar* __restrict__ rhoB,
    const ofscalar* __restrict__ muB,
    const ofscalar* __restrict__ nutB,
    const ofscalar* __restrict__ cellV,
    const ofscalar* __restrict__ pFr,
    const ofscalar* __restrict__ pRefGrad,
    const ofvec3* __restrict__ C,
    const oflabel* __restrict__ bFaceCells,
    const ofvec3* __restrict__ bSf,
    const ofvec3* __restrict__ bCf,
    const ofscalar* __restrict__ bDeltaCoeffs,
    int flags,
    double pScale, double p0, double mu0,
    double hx, double hy, double hz,
    double qx, double qy, double qz,
    double ax, double ay, double az,
    double gx, double gy, double gz,
    double cRef, double cSlope,
    oflabel nFaces
)
{
    __shared__ double sh[12][MON_THREADS];
    const int t = threadIdx.x;
    double a[12];
    for (int m = 0; m < 12; ++m) a[m] = 0.0;

    const oflabel stride = MON_THREADS*(oflabel)gridDim.x;
    for (oflabel k = MON_THREADS*(oflabel)blockIdx.x + t; k < nFaces; k += stride)
    {
        const oflabel i = faces[k];
        const ofvec3 s = bSf[i];
        const ofvec3 c = bCf[i];
        const double sx = (double)s.x, sy = (double)s.y, sz = (double)s.z;
        const double cx = (double)c.x, cy = (double)c.y, cz = (double)c.z;
        const double rx = cx - ax, ry = cy - ay, rz = cz - az;
        const double rho = (flags & MON_HAS_RHO) ? (double)rhoB[i] : 1.0;

        double fx = 0.0, fy = 0.0, fz = 0.0;
        if (flags & MON_HAS_P)
        {
            const double sc = (flags & MON_P_RHO) ? rho : pScale;
            double e = 0.0;
            if ((flags & (MON_COL_RATIO | MON_COL_LINEAR)) && pFr[i] == 0 && pRefGrad[i] == 0)
            {
                const oflabel P = bFaceCells[i];
                const ofvec3 xp = C[P];
                double v = (double)cellV[P];
                if (flags & MON_COL_RATIO)
                {
                    if (!(v > cSlope)) v = cSlope;
                    v = cRef/v - 1.0;
                }
                else v = -cSlope*(v - cRef);
                e = v*(gx*(cx - (double)xp.x) + gy*(cy - (double)xp.y) + gz*(cz - (double)xp.z));
            }
            const double p =
                sc*((double)pB[i] + e + p0 + (hx*cx + hy*cy + hz*cz))
              + rho*(qx*cx + qy*cy + qz*cz);
            fx = p*sx; fy = p*sy; fz = p*sz;
        }

        const double mag = sqrt(sx*sx + sy*sy + sz*sz);
        double vx = 0.0, vy = 0.0, vz = 0.0;
        if (mag > 0.0)
        {
            const ofvec3 up = U[bFaceCells[i]];
            const ofvec3 ub = UB[i];
            const double nx = sx/mag, ny = sy/mag, nz = sz/mag;
            double dx = (double)up.x - (double)ub.x;
            double dy = (double)up.y - (double)ub.y;
            double dz = (double)up.z - (double)ub.z;
            const double dn = dx*nx + dy*ny + dz*nz;
            dx -= dn*nx; dy -= dn*ny; dz -= dn*nz;
            const double m = (flags & MON_HAS_MU) ? (double)muB[i] : mu0;
            const double nut = (flags & MON_HAS_NUT) ? (double)nutB[i] : 0.0;
            const double mu = (flags & MON_MU_KIN) ? rho*(m + nut) : m + rho*nut;
            const double w = mu*mag*(double)bDeltaCoeffs[i];
            vx = w*dx; vy = w*dy; vz = w*dz;
        }

        a[0] += fx; a[1] += fy; a[2] += fz;
        a[3] += ry*fz - rz*fy;
        a[4] += rz*fx - rx*fz;
        a[5] += rx*fy - ry*fx;
        a[6] += vx; a[7] += vy; a[8] += vz;
        a[9]  += ry*vz - rz*vy;
        a[10] += rz*vx - rx*vz;
        a[11] += rx*vy - ry*vx;
    }

    for (int m = 0; m < 12; ++m) sh[m][t] = a[m];
    __syncthreads();
    for (int h = MON_THREADS/2; h > 0; h >>= 1)
    {
        if (t < h)
        {
            for (int m = 0; m < 12; ++m) sh[m][t] += sh[m][t + h];
        }
        __syncthreads();
    }
    if (t == 0)
    {
        const oflabel at = base + column + 12*(oflabel)blockIdx.x;
        for (int m = 0; m < 12; ++m) block[at + m] = sh[m][0];
    }
}

/*---------------------------------------------------------------------------*\
  monForceFold - the sums of monForce's nParts blocks into the row, one thread
  per number, the blocks in their order.
\*---------------------------------------------------------------------------*/
extern "C" __global__ void monForceFold
(
    double* __restrict__ block,
    oflabel base,
    oflabel column,
    const double* __restrict__ parts,
    oflabel nParts
)
{
    const oflabel m = OFGPU_TID;
    if (m >= 12) return;
    double s = 0.0;
    for (oflabel j = 0; j < nParts; ++j) s += parts[12*j + m];
    block[base + column + m] = s;
}

/*---------------------------------------------------------------------------*\
  The averages (SPEC-LIT 166.6): one thread per value. a = w/W and b = 1 - a
  come from the host, which knows the step. The covariance is updated before
  the mean it is taken about.
\*---------------------------------------------------------------------------*/
extern "C" __global__ void monMeanScalar
(
    double* __restrict__ mean,
    const ofscalar* __restrict__ x,
    double a,
    oflabel n
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n) return;
    mean[i] += a*((double)x[i] - mean[i]);
}

extern "C" __global__ void monVarScalar
(
    double* __restrict__ mean,
    double* __restrict__ var,
    const ofscalar* __restrict__ x,
    double a, double b,
    oflabel n
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n) return;
    const double d = (double)x[i] - mean[i];
    var[i] = b*(var[i] + a*d*d);
    mean[i] += a*d;
}

/*  A vector's mean is three arrays of n one after the other, its covariance
    six: xx, yy, zz, xy, xz, yz. */
extern "C" __global__ void monMeanVector
(
    double* __restrict__ mean,
    const ofvec3* __restrict__ x,
    double a,
    oflabel n
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n) return;
    const ofvec3 u = x[i];
    mean[i] += a*((double)u.x - mean[i]);
    mean[n + i] += a*((double)u.y - mean[n + i]);
    mean[2*n + i] += a*((double)u.z - mean[2*n + i]);
}

extern "C" __global__ void monVarVector
(
    double* __restrict__ mean,
    double* __restrict__ cov,
    const ofvec3* __restrict__ x,
    double a, double b,
    oflabel n
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n) return;
    const ofvec3 u = x[i];
    const double dx = (double)u.x - mean[i];
    const double dy = (double)u.y - mean[n + i];
    const double dz = (double)u.z - mean[2*n + i];
    double* c = cov + i;
    const size_t s = (size_t)n;
    c[0]   = b*(c[0]   + a*dx*dx);
    c[s]   = b*(c[s]   + a*dy*dy);
    c[2*s] = b*(c[2*s] + a*dz*dz);
    c[3*s] = b*(c[3*s] + a*dx*dy);
    c[4*s] = b*(c[4*s] + a*dx*dz);
    c[5*s] = b*(c[5*s] + a*dy*dz);
    mean[i] += a*dx;
    mean[n + i] += a*dy;
    mean[2*n + i] += a*dz;
}
