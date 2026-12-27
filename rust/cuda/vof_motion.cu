// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  vof_motion.cu - the face force of a rotating tank frame, and the per-cell
  integrands of the tank history (SLO-01, SPEC-LIT section 20.14).

  Written from:
    G. K. Batchelor, "An Introduction to Fluid Dynamics" (1967), S3.2 - the
      equation of motion relative to a moving frame of reference
    H. Goldstein, "Classical Mechanics" - the rate of change of a vector in a
      rotating frame
    O. Kartuzova, M. Kassemi, AIAA SciTech 2024, NTRS 20230017517, eq. (10) -
      the interfacial area per unit volume |grad alpha|
    ofgpu SPEC-LIT.md section 20.14, which states every expression below, and
      section 20.5, whose face force this one is added to
  No GPL-licensed source was consulted.

  One value per thread, no atomic and no reduction. Loaded by Vof::set_motion
  with a rotating frame and by Vof::tank_measure alone, so a run without them
  never loads this unit. A FIELD's bc_kind is asked only against
  OFGPU_BC_DIRECTION_MIXED; every OFPATCH_* is asked of the mesh's b_kind.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

//- PatchKind in src/mesh.rs, as cuda/vof.cu defines them.
#define OFPATCH_EMPTY     2
#define OFPATCH_SYMMETRY  3
#define OFPATCH_WEDGE     7
//- BcKind::DirectionMixed in src/field.rs.
#define OFGPU_BC_DIRECTION_MIXED 37

//- vofFluxIsPrescribed of cuda/vof.cu, term for term: the two must agree about
//  which boundary faces carry a body force at all.
OFGPU_DEV bool frameFluxIsPrescribed(oflabel kind, ofscalar fr, oflabel uKind)
{
    return kind == OFPATCH_EMPTY
        || kind == OFPATCH_SYMMETRY
        || kind == OFPATCH_WEDGE
        || uKind == OFGPU_BC_DIRECTION_MIXED
        || fr >= (ofscalar)1;
}

OFGPU_DEV ofvec3 cross3(const ofvec3& a, const ofvec3& b)
{
    return mkvec(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}

//- f_rot = -W' x r - W x (W x r) - 2 W x u,  r = x - c: Euler, centrifugal and
//  Coriolis acceleration in tank components.
OFGPU_DEV ofvec3 frameAcceleration
(
    const ofvec3& x,
    const ofvec3& c,
    const ofvec3& W,
    const ofvec3& dW,
    const ofvec3& u
)
{
    const ofvec3 r = mkvec(x.x - c.x, x.y - c.y, x.z - c.z);
    const ofvec3 e = cross3(dW, r);
    const ofvec3 n = cross3(W, cross3(W, r));
    const ofvec3 k = cross3(W, u);
    return mkvec
    (
        -e.x - n.x - (ofscalar)2*k.x,
        -e.y - n.y - (ofscalar)2*k.y,
        -e.z - n.z - (ofscalar)2*k.z
    );
}


//- out = rho_f (f_rot(x_f) . Sf) on the internal faces, rho_f and u_f the
//  linear interpolates.
extern "C" __global__ void vofFrameForceFlux
(
    ofscalar* __restrict__ out,
    const ofscalar* __restrict__ rho,
    const ofvec3* __restrict__ U,
    const ofscalar* __restrict__ w,
    const ofvec3* __restrict__ Sf,
    const ofvec3* __restrict__ Cf,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    ofvec3 c,
    ofvec3 W,
    ofvec3 dW,
    oflabel n
)
{
    OFGPU_STEP(c.x); OFGPU_STEP(c.y); OFGPU_STEP(c.z);
    OFGPU_STEP(W.x); OFGPU_STEP(W.y); OFGPU_STEP(W.z);
    OFGPU_STEP(dW.x); OFGPU_STEP(dW.y); OFGPU_STEP(dW.z);
    const oflabel f = OFGPU_TID;
    if (f >= n) return;

    const oflabel P = owner[f];
    const oflabel N = neighbour[f];
    const ofscalar wf = w[f];
    const ofscalar wn = (ofscalar)1 - wf;
    const ofvec3 up = U[P];
    const ofvec3 un = U[N];
    const ofvec3 uf =
        mkvec(wf*up.x + wn*un.x, wf*up.y + wn*un.y, wf*up.z + wn*un.z);

    out[f] = (wf*rho[P] + wn*rho[N])
        *dot3(frameAcceleration(Cf[f], c, W, dW, uf), Sf[f]);
}


//- The same on the boundary from the face's own rho and U, and zero wherever
//  the flux is prescribed, as vofBodyForceFluxBoundary is.
extern "C" __global__ void vofFrameForceFluxBoundary
(
    ofscalar* __restrict__ out,
    const ofscalar* __restrict__ brho,
    const ofvec3* __restrict__ bU,
    const ofvec3* __restrict__ bSf,
    const ofvec3* __restrict__ bCf,
    const oflabel* __restrict__ bKind,
    const ofscalar* __restrict__ fr,
    const oflabel* __restrict__ uKind,
    ofvec3 c,
    ofvec3 W,
    ofvec3 dW,
    oflabel nbf
)
{
    OFGPU_STEP(c.x); OFGPU_STEP(c.y); OFGPU_STEP(c.z);
    OFGPU_STEP(W.x); OFGPU_STEP(W.y); OFGPU_STEP(W.z);
    OFGPU_STEP(dW.x); OFGPU_STEP(dW.y); OFGPU_STEP(dW.z);
    const oflabel i = OFGPU_TID;
    if (i >= nbf) return;

    if (frameFluxIsPrescribed(bKind[i], fr[i], uKind[i]))
    {
        out[i] = 0;
        return;
    }

    out[i] = brho[i]*dot3(frameAcceleration(bCf[i], c, W, dW, bU[i]), bSf[i]);
}


//- alpha V x[cmpt]: summed over the cells, the first moment of the liquid.
extern "C" __global__ void vofTankMoment
(
    ofscalar* __restrict__ out,
    const ofscalar* __restrict__ alpha,
    const ofvec3* __restrict__ C,
    const ofscalar* __restrict__ V,
    oflabel cmpt,
    oflabel n
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n) return;
    const ofscalar x = cmpt == 0 ? C[i].x : (cmpt == 1 ? C[i].y : C[i].z);
    out[i] = alpha[i]*V[i]*x;
}


//- V |grad alpha|: summed over the cells, the interface area.
extern "C" __global__ void vofTankArea
(
    ofscalar* __restrict__ out,
    const ofvec3* __restrict__ gradAlpha,
    const ofscalar* __restrict__ V,
    oflabel n
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n) return;
    out[i] = V[i]*sqrt(dot3(gradAlpha[i], gradAlpha[i]));
}
