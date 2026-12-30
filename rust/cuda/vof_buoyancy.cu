// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  vof_buoyancy.cu - warm fluid weighs less, each phase by its own temperature
  (SLO-05, SPEC-LIT section 20.21).

  Written from:
    ofgpu SPEC-LIT.md section 20.21, (20.21m) to (20.21o), and section 20.5,
      whose face force this one is added to
    J. Boussinesq, "Theorie analytique de la chaleur", vol. 2 (1903): the
      density changes where gravity multiplies it, and nowhere else
  No GPL-licensed source was consulted.

  One value per thread, but for vofWarmWork, which reduces in f64. No atomic.
  Loaded by Vof::enable_buoyancy alone.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

//- cuda/field.cu's kind of a velocity whose normal part alone is given.
#define OFGPU_BC_DIRECTION_MIXED 37

//- PatchKind in src/mesh.rs, as cuda/vof.cu defines them.
#define OFPATCH_EMPTY     2
#define OFPATCH_SYMMETRY  3
#define OFPATCH_WEDGE     4

//- What a warm cell weighs more than its phase at the level, kg/m3: below 0.
//  b = rho beta of the liquid and of the gas, l the levels of their T - T_sat.
OFGPU_DEV ofscalar warmDensity
(
    ofscalar alpha, ofscalar tL, ofscalar tG,
    ofscalar bL, ofscalar bG, ofscalar lL, ofscalar lG
)
{
    return -(alpha*bL*(tL - lL) + ((ofscalar)1 - alpha)*bG*(tG - lG));
}

//- g - W' x r - W x (W x r), r = x - c: Coriolis' force is left to the flow
//  itself, and does no work.
OFGPU_DEV ofvec3 warmPull(const ofvec3& x, const ofvec3& g, const ofvec3& c, const ofvec3& W, const ofvec3& dW)
{
    const ofvec3 r = mkvec(x.x - c.x, x.y - c.y, x.z - c.z);
    const ofvec3 s = mkvec(W.y*r.z - W.z*r.y, W.z*r.x - W.x*r.z, W.x*r.y - W.y*r.x);
    return mkvec
    (
        g.x - (dW.y*r.z - dW.z*r.y) - (W.y*s.z - W.z*s.y),
        g.y - (dW.z*r.x - dW.x*r.z) - (W.z*s.x - W.x*s.z),
        g.z - (dW.x*r.y - dW.y*r.x) - (W.x*s.y - W.y*s.x)
    );
}


//- out = rho'_f (f . Sf), rho' the linear interpolate of the cells'.
extern "C" __global__ void vofWarmFlux
(
    ofscalar* __restrict__ out,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofscalar* __restrict__ w,
    const ofvec3* __restrict__ Sf,
    const ofvec3* __restrict__ Cf,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    ofscalar bL, ofscalar bG, ofscalar lL, ofscalar lG,
    ofvec3 g, ofvec3 c, ofvec3 W, ofvec3 dW,
    oflabel n
)
{
    const oflabel f = OFGPU_TID;
    if (f >= n) return;
    const oflabel P = owner[f], N = neighbour[f];
    const ofscalar rho = w[f]*warmDensity(alpha[P], thL[P], thG[P], bL, bG, lL, lG)
        + ((ofscalar)1 - w[f])*warmDensity(alpha[N], thL[N], thG[N], bL, bG, lL, lG);
    out[f] = rho*dot3(warmPull(Cf[f], g, c, W, dW), Sf[f]);
}


//- The same on the boundary, of the cell or of a couple's two; zero wherever
//  the flux is prescribed, as vofBodyForceFluxBoundary is.
extern "C" __global__ void vofWarmFluxBoundary
(
    ofscalar* __restrict__ out,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofscalar* __restrict__ bw,
    const ofvec3* __restrict__ bSf,
    const ofvec3* __restrict__ bCf,
    const oflabel* __restrict__ cells,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bKind,
    const ofscalar* __restrict__ fr,
    const oflabel* __restrict__ uKind,
    ofscalar bL, ofscalar bG, ofscalar lL, ofscalar lG,
    ofvec3 g, ofvec3 c, ofvec3 W, ofvec3 dW,
    oflabel nbf
)
{
    const oflabel i = OFGPU_TID;
    if (i >= nbf) return;
    const oflabel kind = bKind[i];
    if (kind == OFPATCH_EMPTY || kind == OFPATCH_SYMMETRY || kind == OFPATCH_WEDGE
     || uKind[i] == OFGPU_BC_DIRECTION_MIXED || fr[i] >= (ofscalar)1)
    {
        out[i] = 0;
        return;
    }
    const oflabel P = cells[i], N = bNbrCell[i];
    ofscalar rho = warmDensity(alpha[P], thL[P], thG[P], bL, bG, lL, lG);
    if (N >= 0) rho = bw[i]*rho + ((ofscalar)1 - bw[i])*warmDensity(alpha[N], thL[N], thG[N], bL, bG, lL, lG);
    out[i] = rho*dot3(warmPull(bCf[i], g, c, W, dW), bSf[i]);
}


//- The work of that force over a step, by its two ends, over the liquid's
//  density, m5/s2: on what vofIlEnergy left in its row of the work.
extern "C" __global__ void vofWarmWork
(
    double* __restrict__ parts,
    const ofscalar* __restrict__ alpha0,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ thL0,
    const ofscalar* __restrict__ thG0,
    const ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofvec3* __restrict__ U0,
    const ofvec3* __restrict__ U,
    const ofvec3* __restrict__ C,
    const ofscalar* __restrict__ V,
    double dtByRho,
    ofscalar bL, ofscalar bG, ofscalar lL, ofscalar lG,
    ofvec3 g, ofvec3 c, ofvec3 W, ofvec3 dW,
    oflabel row,
    oflabel n
)
{
    __shared__ double sm[256];
    double v = 0;
    for (oflabel i = OFGPU_TID; i < n; i += (oflabel)gridDim.x*(oflabel)blockDim.x)
    {
        const ofvec3 f = warmPull(C[i], g, c, W, dW);
        v += 0.5*(double)V[i]*dtByRho
            *((double)warmDensity(alpha0[i], thL0[i], thG0[i], bL, bG, lL, lG)*dot3(U0[i], f)
            + (double)warmDensity(alpha[i], thL[i], thG[i], bL, bG, lL, lG)*dot3(U[i], f));
    }
    const int t = threadIdx.x;
    sm[t] = v;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s /= 2)
    {
        if (t < s) sm[t] += sm[t + s];
        __syncthreads();
    }
    if (t == 0) parts[row*gridDim.x + blockIdx.x] += sm[0];
}
