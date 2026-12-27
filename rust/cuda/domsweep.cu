// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  domsweep.cu - the fvDOM rows of SPEC-LIT (136.3) solved in the order in
  which each direction's ray meets the cells (SPD-02, SPEC-LIT 136.10).
  Included by radiation.cu; it is no module of its own.

  Written from:
    ofgpu SPEC-LIT.md 136.2, 136.6 to 136.10
    K. R. Koch, R. S. Baker, R. E. Alcouffe, Trans. Am. Nucl. Soc. 65 (1992)
    198: a box swept by columns of cells, plane after plane
    R. S. Baker, K. R. Koch, Nucl. Sci. Eng. 128 (1998) 312: the same
    S. D. Pautz, Nucl. Sci. Eng. 140 (2002) 111: any mesh swept by the graph
    of each direction
  No GPL-licensed source was consulted.

  A launch solves cells of which none needs another: a block never waits for
  a block. An intensity is I[t*stored + slot], t the cell's place in the
  sweep's own order and slot the direction's; its number in the set of
  directions is dirs[d], and its slot is that number less `base`.
\*---------------------------------------------------------------------------*/

//- Omega . S rounded as the host rounds it: the order was made from the sign,
//  and a fused product could turn the sign of one that is nearly nothing.
OFGPU_DEV ofscalar swpDot(const ofvec3& o, const ofvec3& s)
{
#ifdef OFGPU_SINGLE
    return __fadd_rn(__fadd_rn(__fmul_rn(o.x, s.x), __fmul_rn(o.y, s.y)), __fmul_rn(o.z, s.z));
#else
    return __dadd_rn(__dadd_rn(__dmul_rn(o.x, s.x), __dmul_rn(o.y, s.y)), __dmul_rn(o.z, s.z));
#endif
}

//- What comes in through boundary face bf in direction l: the wall's or the
//  ambient's, the same in every direction, or that of the face's seen place.
OFGPU_DEV ofscalar swpIncoming
(
    const ofscalar* ib, const oflabel* seenOf, const ofscalar* seen, int nDirs, int bf, int l
)
{
    const int s = seenOf[bf];
    return s < 0 ? ib[bf] : seen[(long long)s*nDirs + l];
}

// --------------------------------------------------------------------------
//  Before the cells
// --------------------------------------------------------------------------

//- A mirror sees its cell's intensity of the mirrored direction, a cyclic
//  face its pair's of the same one; both as the last sweep left them.
extern "C" __global__ void swpSeen
(
    ofscalar* __restrict__ seen,
    const ofscalar* __restrict__ left,
    const oflabel* __restrict__ from,       // [nSeen] whose value it sees
    const oflabel* __restrict__ axis,       // [nSeen] the mirror's, -1 cyclic
    oflabel nSeen,
    oflabel nDirs
)
{
    const int i = OFGPU_TID;
    if (i >= nSeen*nDirs) return;
    const int s = i/nDirs, l = i%nDirs, No = nDirs/8, a = axis[s];
    const int m = a < 0 ? l : ((l/No) ^ (1 << a))*No + l%No;
    seen[i] = left[(long long)from[s]*nDirs + m];
}

//- The source of (136.3) times the volume: the emission and the isotropic part
//  of what the lagged G scatters in; `qs` its part along the lagged q.
extern "C" __global__ void swpSource
(
    ofscalar* __restrict__ em,
    ofvec3* __restrict__ qs,
    const ofscalar* __restrict__ t,
    const ofscalar* __restrict__ g,
    const ofvec3* __restrict__ q,
    const ofscalar* __restrict__ v,
    const oflabel* __restrict__ place,
    ofscalar kappa,
    ofscalar sigma,
    ofscalar pi,
    ofscalar c0,
    ofscalar c1,
    oflabel nCells
)
{
    const int c = OFGPU_TID;
    if (c >= nCells) return;
    ofscalar s = kappa*sigma*(t[c]*t[c]*t[c]*t[c])/pi;
    if (c0 != (ofscalar)0) s += c0*g[c];
    em[place[c]] = s*v[c];
    if (c1 != (ofscalar)0)
    {
        const ofscalar b = c1*v[c];
        qs[place[c]] = mkvec(b*q[c].x, b*q[c].y, b*q[c].z);
    }
}

// --------------------------------------------------------------------------
//  A box: tiles of cells along x, plane after plane
// --------------------------------------------------------------------------

//- One tile of `len` cells along x in one direction. Its place in the ray's
//  own frame is (ib, jj, kk); tiles with the same ib + jj + kk need nothing
//  of one another. S holds the faces' area vectors, all towards +x, +y or +z.
extern "C" __global__ void swpBox
(
    ofscalar* I,
    const ofscalar* __restrict__ em,
    const ofvec3* __restrict__ qs,
    const ofscalar* __restrict__ vol,       // in the box's order
    const ofvec3* __restrict__ S,
    const oflabel* __restrict__ outerOf,    // the sides' faces: -x, +x, -y, ...
    const ofscalar* __restrict__ ib,
    const oflabel* __restrict__ seenOf,
    const ofscalar* __restrict__ seen,
    const ofvec3* __restrict__ omega,
    const oflabel* __restrict__ dirs,
    ofscalar beta,
    oflabel aniso,
    oflabel nx, oflabel ny, oflabel nz,
    oflabel len,
    oflabel ib0, oflabel nib, oflabel jj0, oflabel njj,
    oflabel wave,
    oflabel nd, oflabel nDirs, oflabel stored, oflabel base
)
{
    const int id = OFGPU_TID;
    if (id >= nd*nib*njj) return;
    const int l = dirs[id%nd], tile = id/nd;
    const int b = ib0 + tile%nib, jj = jj0 + tile/nib, kk = wave - b - jj;
    if (kk < 0 || kk >= nz) return;

    const ofvec3 o = omega[l];
    const int px = o.x > (ofscalar)0, py = o.y > (ofscalar)0, pz = o.z > (ofscalar)0;
    const int j = py ? jj : ny - 1 - jj, k = pz ? kk : nz - 1 - kk;
    const int sx = px ? 1 : -1, sy = py ? nx : -nx, sz = pz ? nx*ny : -nx*ny;
    const int slot = l - base;
    const ofvec3* Sx = S;
    const ofvec3* Sy = Sx + (long long)(nx + 1)*ny*nz;
    const ofvec3* Sz = Sy + (long long)nx*(ny + 1)*nz;
    const ofscalar fx = px ? 1 : -1, fy = py ? 1 : -1, fz = pz ? 1 : -1;

    const int last = b*len + len < nx ? b*len + len : nx;
    int i = px ? b*len : nx - 1 - b*len;
    const int col = nx*(j + ny*k);
    ofscalar Ix = b > 0 ? I[(long long)(col + i - sx)*stored + slot]
                        : swpIncoming(ib, seenOf, seen, nDirs, outerOf[(px ? 0 : ny*nz) + j + ny*k], l);
    const int sidesY = 2*ny*nz + (py ? 0 : nz*nx), sidesZ = 2*(ny*nz + nz*nx) + (pz ? 0 : nx*ny);
    for (int ii = b*len; ii < last; ii++, i += sx)
    {
        const int c = col + i;
        const int cx = i + (nx + 1)*(j + ny*k), cy = i + nx*(j + (ny + 1)*k), cz = c;
        // Upstream and downstream, both positive along the ray.
        const ofscalar xi = fx*swpDot(o, Sx[cx + !px]), xo = fx*swpDot(o, Sx[cx + px]);
        const ofscalar yi = fy*swpDot(o, Sy[cy + (py ? 0 : nx)]), yo = fy*swpDot(o, Sy[cy + (py ? nx : 0)]);
        const ofscalar zi = fz*swpDot(o, Sz[cz + (pz ? 0 : nx*ny)]), zo = fz*swpDot(o, Sz[cz + (pz ? nx*ny : 0)]);
        const ofscalar Iy = jj > 0 ? I[(long long)(c - sy)*stored + slot]
                                   : swpIncoming(ib, seenOf, seen, nDirs, outerOf[sidesY + k + nz*i], l);
        const ofscalar Iz = kk > 0 ? I[(long long)(c - sz)*stored + slot]
                                   : swpIncoming(ib, seenOf, seen, nDirs, outerOf[sidesZ + i + nx*j], l);
        ofscalar s = em[c];
        if (aniso) s += dot3(o, qs[c]);
        Ix = (s + xi*Ix + yi*Iy + zi*Iz)/(beta*vol[c] + xo + yo + zo);
        I[(long long)c*stored + slot] = Ix;
    }
}

// --------------------------------------------------------------------------
//  Any other mesh: level after level of each direction's graph
// --------------------------------------------------------------------------

struct SwpMesh
{
    const oflabel *rfOffset, *rfFace, *rfFlags, *owner, *neighbour;
    const ofvec3 *sf, *bSf;
    const ofscalar* v;
    const oflabel* condKind;
};

OFGPU_DEV void swpCell
(
    const SwpMesh& m, ofscalar* I, const ofscalar* em, const ofvec3* qs,
    const ofscalar* ib, const oflabel* seenOf, const ofscalar* seen,
    const ofvec3& o, ofscalar beta, int aniso, int c, int l, int nDirs, int stored, int slot
)
{
    ofscalar s = em[c], d = beta*m.v[c];
    if (aniso) s += dot3(o, qs[c]);
    for (int e = m.rfOffset[c]; e < m.rfOffset[c + 1]; e++)
    {
        const int f = m.rfFace[e], flags = m.rfFlags[e];
        if (flags & OFGPU_RF_BOUNDARY)
        {
            if (m.condKind[f] == 3) continue;
            const ofscalar phi = swpDot(o, m.bSf[f]);
            if (phi < (ofscalar)0) s -= phi*swpIncoming(ib, seenOf, seen, nDirs, f, l);
            else d += phi;
            continue;
        }
        const int own = flags & OFGPU_RF_OWNS;
        const ofscalar p = swpDot(o, m.sf[f]), phi = own ? p : -p;
        if (phi < (ofscalar)0) s -= phi*I[(long long)(own ? m.neighbour[f] : m.owner[f])*stored + slot];
        else d += phi;
    }
    I[(long long)c*stored + slot] = s/d;
}

//- Item `id` of a level: `before` counts the cells of the directions before
//  each, `at` says where in `cells` a direction's cells of the level start.
#define SWP_ITEM(level, id)                                                   \
    {                                                                         \
        const oflabel* pre = before + (long long)(level)*(nd + 1);            \
        int lo = 0, hi = nd;                                                  \
        while (hi - lo > 1)                                                   \
        {                                                                     \
            const int mid = (lo + hi)/2;                                      \
            if (pre[mid] <= (id)) lo = mid; else hi = mid;                    \
        }                                                                     \
        const int l = dirs[lo];                                               \
        const int c = cells[at[(long long)(level)*nd + lo] + ((id) - pre[lo])]; \
        swpCell(m, I, em, qs, ib, seenOf, seen, omega[l], beta, aniso, c, l, nDirs, stored, l - base); \
    }

#define SWP_ARGS                                                              \
    ofscalar* I,                                                              \
    const ofscalar* __restrict__ em,                                          \
    const ofvec3* __restrict__ qs,                                            \
    const ofscalar* __restrict__ ib,                                          \
    const oflabel* __restrict__ seenOf,                                       \
    const ofscalar* __restrict__ seen,                                        \
    const ofvec3* __restrict__ omega,                                         \
    const oflabel* __restrict__ dirs,                                         \
    const oflabel* __restrict__ cells,                                        \
    const long long* __restrict__ at,                                         \
    const oflabel* __restrict__ before,                                       \
    const oflabel* __restrict__ rfOffset,                                     \
    const oflabel* __restrict__ rfFace,                                       \
    const oflabel* __restrict__ rfFlags,                                      \
    const oflabel* __restrict__ owner,                                        \
    const oflabel* __restrict__ neighbour,                                    \
    const ofvec3* __restrict__ sf,                                            \
    const ofvec3* __restrict__ bSf,                                           \
    const ofscalar* __restrict__ v,                                           \
    const oflabel* __restrict__ condKind,                                     \
    ofscalar beta,                                                            \
    oflabel aniso,                                                            \
    oflabel nd, oflabel nDirs, oflabel stored, oflabel base,                  \
    oflabel level, oflabel end

//- One level, a thread for each of its cells and directions.
extern "C" __global__ void swpLevel(SWP_ARGS)
{
    const int id = OFGPU_TID;
    if (id >= before[(long long)level*(nd + 1) + nd]) return;
    const SwpMesh m = {rfOffset, rfFace, rfFlags, owner, neighbour, sf, bSf, v, condKind};
    SWP_ITEM(level, id)
}

//- The small levels from `level` to `end`, in one block.
extern "C" __global__ void swpLevels(SWP_ARGS)
{
    const SwpMesh m = {rfOffset, rfFace, rfFlags, owner, neighbour, sf, bSf, v, condKind};
    for (int s = level; s < end; s++)
    {
        const int n = before[(long long)s*(nd + 1) + nd];
        for (int id = threadIdx.x; id < n; id += blockDim.x) SWP_ITEM(s, id)
        __syncthreads();
    }
}

//- What a lagged face carries, kept while its direction's place is another's.
extern "C" __global__ void swpLag
(
    ofscalar* __restrict__ I,
    ofscalar* __restrict__ lag,
    const oflabel* __restrict__ lagCell,
    const oflabel* __restrict__ lagDir,
    oflabel from, oflabel to, oflabel stored, oflabel base, oflabel keep
)
{
    const int k = from + OFGPU_TID;
    if (k >= to) return;
    ofscalar& there = I[(long long)lagCell[k]*stored + lagDir[k] - base];
    if (keep) lag[k] = there; else there = lag[k];
}

// --------------------------------------------------------------------------
//  After the cells: (136.4)
// --------------------------------------------------------------------------

//- The wall flux, the reflection sum of the next sweep and what the mirrors
//  and the cyclic faces will see, over the directions `dirs`.
extern "C" __global__ void swpFaces
(
    ofacc* __restrict__ wfAcc,
    ofscalar* __restrict__ reflSum,
    ofscalar* __restrict__ left,
    const ofscalar* __restrict__ I,
    const ofscalar* __restrict__ ib,
    const oflabel* __restrict__ seenOf,
    const ofscalar* __restrict__ seen,
    const ofvec3* __restrict__ omega,
    const ofscalar* __restrict__ weight,
    const oflabel* __restrict__ dirs,
    const ofvec3* __restrict__ bSf,
    const ofscalar* __restrict__ bMagSf,
    const oflabel* __restrict__ bFaceCells,
    const oflabel* __restrict__ place,
    const oflabel* __restrict__ condKind,
    oflabel nd, oflabel nDirs, oflabel stored, oflabel base,
    oflabel nbf
)
{
    const int f = OFGPU_TID;
    if (f >= nbf || condKind[f] == 3) return;
    const int c = place[bFaceCells[f]], s = seenOf[f];
    ofacc wf = wfAcc[f];
    ofscalar refl = reflSum[f];
    for (int d = 0; d < nd; d++)
    {
        const int l = dirs[d];
        const ofscalar w = weight[l], In = I[(long long)c*stored + l - base], dot = swpDot(omega[l], bSf[f]);
        const ofacc on = (ofacc)w*((ofacc)dot/(ofacc)bMagSf[f]);
        if (dot > (ofscalar)0)
        {
            wf += on*(ofacc)In;
            refl += w*In*dot;
        }
        else if (dot < (ofscalar)0) wf += on*(ofacc)swpIncoming(ib, seenOf, seen, nDirs, f, l);
        if (s >= 0) left[(long long)s*nDirs + l] = In;
    }
    wfAcc[f] = wf;
    reflSum[f] = refl;
}

//- G and q over the directions `dirs`, summed in ofacc and rounded once with
//  the last of them; then also the largest |G - G before| and |G|, whose bits
//  as whole numbers have the order of the numbers (a NaN is above all).
extern "C" __global__ void swpCells
(
    ofscalar* __restrict__ g,
    ofvec3* __restrict__ q,
    ofacc* __restrict__ acc,                // [4*nCells], one sum in parts
    unsigned long long* __restrict__ most,
    const ofscalar* __restrict__ I,
    const ofvec3* __restrict__ omega,
    const ofscalar* __restrict__ weight,
    const oflabel* __restrict__ dirs,
    const oflabel* __restrict__ place,
    oflabel nd, oflabel stored, oflabel base,
    oflabel first, oflabel last, oflabel fromZero,
    oflabel nCells
)
{
    static __shared__ unsigned long long m[2];
    if (threadIdx.x == 0) m[0] = m[1] = 0;
    __syncthreads();
    const int c = OFGPU_TID;
    if (c < nCells)
    {
        const long long at = 4LL*c, t = (long long)place[c]*stored - base;
        ofacc s[4] = {0, 0, 0, 0};
        if (!first) for (int e = 0; e < 4; e++) s[e] = acc[at + e];
        for (int d = 0; d < nd; d++)
        {
            const int l = dirs[d];
            const ofvec3 o = omega[l];
            const ofacc wi = (ofacc)weight[l]*(ofacc)I[t + l];
            s[0] += wi;
            s[1] += wi*(ofacc)o.x;
            s[2] += wi*(ofacc)o.y;
            s[3] += wi*(ofacc)o.z;
        }
        if (last)
        {
            const ofscalar G = (ofscalar)s[0];
            const double was = fromZero ? 0.0 : (double)g[c], now = (double)G;
            g[c] = G;
            q[c] = mkvec((ofscalar)s[1], (ofscalar)s[2], (ofscalar)s[3]);
            atomicMax(&m[0], (unsigned long long)__double_as_longlong(fabs(now - was)));
            atomicMax(&m[1], (unsigned long long)__double_as_longlong(fabs(now)));
        }
        else for (int e = 0; e < 4; e++) acc[at + e] = s[e];
    }
    __syncthreads();
    if (last && threadIdx.x == 0)
    {
        atomicMax(&most[0], m[0]);
        atomicMax(&most[1], m[1]);
    }
}
