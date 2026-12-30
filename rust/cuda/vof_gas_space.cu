// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.

/*---------------------------------------------------------------------------*\
  vof_gas_space.cu - the gas of a closed tank, whose pressure follows from its
  mass and its energy, and the evaporation of cuda/vof_interface_heat.cu and
  cuda/vof_interface_layer.cu at the saturation of that pressure (SLO-05,
  SPEC-LIT section 20.21).

  Written from:
    ofgpu SPEC-LIT.md section 20.21, which derives every expression below
    ultrafast-mode/cuda/gas.h, this repository's own: the same law, the same
      vent and the same reading of the same tables
  No GPL-licensed source was consulted.

  The state is the module's own, in f64 in both builds, one tank a module. The
  kernels of the two files included read it through the macros below, so what
  they do without a gas space is untouched. Loaded by Vof::enable_gas_space
  alone. No atomic; the sums are in f64 and in a fixed order.
\*---------------------------------------------------------------------------*/
#include "ofgpu_device.cuh"

//- SI. Temperatures but `t` from T_sat of the start; `mean` and the surface's
//  second as the gas's th has them, which leaves `off` out. src/vof_gas_space.rs
//  has the same order.
struct GasState
{
    double p, rho, mass, energy, t;
    double enthalpy;            // of the saturated vapour at p, J/kg
    double latent;              // J/kg
    double mean, off;
    double surf[2], moved[2];   // the surface's T as each phase's th counts it; its last change
    double held;                // sum over the cells of (1 - alpha) V th, m3 K
    double sink, sink0;         // what the gas's cells give way by, 1/s: now, and in the flux of the step's start
    double vented, vent;        // kg since the start, and in the last step
    double diverged;            // 1: no pressure; 2, 3: beyond the tables
};

//- What does not change.
struct GasLaw
{
    double p0, dp, drho, low, high, set;    // of the tables; the vent's pressure, 0: no vent
    double start, latent, space;            // T_sat and the latent heat of the start; the tank's volume
    double rho1, rho2, cp, cv;              // the densities of the flow; the gas's heat capacities
};

#define GAS_NUMBERS 19
static_assert(sizeof(GasState) == GAS_NUMBERS*sizeof(double), "src/vof_gas_space.rs has it too");

__device__ GasState ihGas;
__device__ GasState ihWas;                  // as the last energy solve had it
__device__ GasLaw ihLaw;

OFGPU_DEV ofscalar ihThin() { return (ofscalar)(ihLaw.rho2/ihGas.rho); }
OFGPU_DEV ofscalar ihWhole() { return (ofscalar)(ihGas.rho/ihLaw.rho2); }

#define IH_CLOSED_TANK
#define IH_ABOVE(gas, t) ((t) - (ofscalar)ihGas.surf[(gas) ? 1 : 0])
#define IH_REF(gas, r) ((r) + (ofscalar)ihGas.surf[(gas) ? 1 : 0])
#define IH_THIN(gas) *((gas) ? ihThin() : (ofscalar)1)
#define IH_WHOLE(gas) *((gas) ? ihWhole() : (ofscalar)1)
#define IH_WIDE *sqrt(ihThin())
#define IH_OFF - (ofscalar)ihGas.off
#define IH_OFF_BACK + (ofscalar)ihGas.off
#define IH_OFF_OF(gas) - ((gas) ? (ofscalar)ihGas.off : (ofscalar)0)
#define IH_BY_LATENT *(ofscalar)(ihLaw.latent/ihGas.latent)
#define IH_GIVEN_UP(source, gives) source += (gives)*(ofscalar)ihGas.surf[gas ? 1 : 0];
#define IH_PHASE_PARAM , oflabel gas
#define IH_LINE_ARG , gas
#define IH_ROOT_PARAMS , ofscalar rgP, ofscalar rgN
#define IH_ROOT_ARGS(P, N) , rootG[P], rootG[N]
#define IH_GAS_ROOT(r, liqP) ((liqP) ? rgP : rgN)
#define IH_START_PARAM , const ofscalar* __restrict__ startG
#define IH_START_ARG , startG
#define IH_GAS_START(r0, l) startG[l]
#define IH_AGE_PARAMS , const ofscalar* __restrict__ rootG, const ofscalar* __restrict__ startG
#define IL_ABOVE(gas, t) ((t) - (ofscalar)ihGas.surf[(gas) ? 1 : 0])
#define IL_WIDE *sqrt(ihThin())
#define IL_SHIFT(root) const ofscalar shifted = root;
#define IL_SHIFTED(area) + (area)*shifted
#define IL_BUDGET(b) fmax(b, 0.0)
#define IL_OWN_AGE(age, liquid, c) (liquid ? age[c] : ageG[c])
#define IL_AGE_PARAM , const ofscalar* __restrict__ ageG
#define IL_GONE(k, own) \
    - fmax((k) - (own), 0.0)*fmin(ihGas.vent/ihGas.mass, fmax(ihGas.sink*dt, 0.0))

#include "vof_interface_heat.cu"
#include "vof_interface_layer.cu"


// ==========================================================================
//  The state, put; vofGasStep hands it on
// ==========================================================================
extern "C" __global__ void vofGasPut(const double* __restrict__ law, const double* __restrict__ state)
{
    if (OFGPU_TID != 0) return;
    double* l = (double*)&ihLaw;
    for (int i = 0; i < (int)(sizeof(GasLaw)/sizeof(double)); ++i) l[i] = law[i];
    double* s = (double*)&ihGas;
    for (int i = 0; i < GAS_NUMBERS; ++i) s[i] = state[i];
    ihWas = ihGas;
    for (int k = 0; k < 2; ++k) ihWas.surf[k] -= ihGas.moved[k];
}

//- The state of now and that of the last energy solve change places: what is
//  measured of that solve is measured with the surface it saw. Twice.
extern "C" __global__ void vofGasLook(void)
{
    if (OFGPU_TID != 0) return;
    const GasState g = ihGas;
    ihGas = ihWas;
    ihWas = g;
}


// ==========================================================================
//  The volume the surface makes and the gas gives way by (20.21g)
// ==========================================================================

//- The gas of a cell that has more of it than liquid, m3: these take up what
//  the vapour brings, all alike.
OFGPU_DEV ofscalar gasRoom(ofscalar alpha, ofscalar V)
{
    return alpha < (ofscalar)0.5 ? ((ofscalar)1 - alpha)*V : (ofscalar)0;
}

//- source -= V div u, of what changed phase in this step.
extern "C" __global__ void vofGasDilate
(
    ofscalar* __restrict__ source,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ mdot,
    const ofscalar* __restrict__ V,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    const ofscalar by = (ofscalar)(1.0/ihGas.rho - 1.0/ihLaw.rho1);
    source[c] += mdot[c]*V[c]*by + (ofscalar)ihGas.sink*gasRoom(alpha[c], V[c]);
}

//- On what a cell's fluxes add up to: the volume of the vapour that came into
//  it in the energy's step, m3/s, below 0 of what condensed. alpha0 is that of
//  the pressure which left the fluxes.
extern "C" __global__ void vofGasFresh
(
    ofscalar* __restrict__ fresh,
    const ofscalar* __restrict__ alpha0,
    const ofscalar* __restrict__ mdot,
    const ofscalar* __restrict__ V,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    fresh[c] += (ofscalar)ihGas.sink*gasRoom(alpha0[c], V[c]) - mdot[c]*V[c]*(ofscalar)(1.0/ihLaw.rho1);
}

//- (20.21h): what changes phase does so at the surface's temperature, and the
//  gas that gives way keeps its own. rc: rho cp of a full cell of the phase.
extern "C" __global__ void vofGasRows
(
    ofscalar* __restrict__ diag,
    ofscalar* __restrict__ source,
    const ofscalar* __restrict__ fresh,
    const ofscalar* __restrict__ alpha0,
    const ofscalar* __restrict__ mdot,
    const ofscalar* __restrict__ V,
    ofscalar rc,
    oflabel gas,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    if (!gas)
    {
        source[c] += rc*(ofscalar)(ihGas.surf[0]/ihLaw.rho1)*(mdot[c]*V[c]);
        return;
    }
    diag[c] += rc*(ofscalar)ihGas.sink*gasRoom(alpha0[c], V[c]);
    source[c] += rc*(ofscalar)ihGas.surf[1]*fresh[c];
}

//- q of a wall with a heat flux, as the gradient of the phase that has the
//  face; the gas's conductances are those of its density of now, `ihThin`.
//  T's reference value holds q, W/m2; kind 31 is src/field.rs's.
extern "C" __global__ void vofGasWallFlux
(
    ofscalar* __restrict__ refGrad,
    const ofscalar* __restrict__ q,
    const oflabel* __restrict__ bcKind,
    const ofscalar* __restrict__ kMagSf,
    const ofscalar* __restrict__ bMagSf,
    oflabel gas,
    oflabel n
)
{
    const oflabel i = OFGPU_TID;
    if (i >= n || bcKind[i] != 31 || !(kMagSf[i] > 0)) return;
    refGrad[i] = (q[i]*bMagSf[i] IH_THIN(gas))/kMagSf[i];
}

//- The flow keeps the gas's density: what gives way takes no momentum along.
extern "C" __global__ void vofGasStill
(
    ofscalar* __restrict__ diag,
    const ofscalar* __restrict__ alpha0,
    const ofscalar* __restrict__ V,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    diag[c] += (ofscalar)(ihLaw.rho2*ihGas.sink0)*gasRoom(alpha0[c], V[c]);
}

//- The continuity measure with the dilatation taken out.
extern "C" __global__ void vofGasContinuity
(
    ofscalar* __restrict__ div,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ mdot,
    const ofscalar* __restrict__ V,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    const ofscalar by = (ofscalar)(1.0/ihGas.rho - 1.0/ihLaw.rho1);
    div[c] += mdot[c]*V[c]*by + (ofscalar)ihGas.sink*gasRoom(alpha[c], V[c]);
}


// ==========================================================================
//  Once a step: the books of the gas, its pressure and saturation at it
// ==========================================================================

//- src/vof_gas_space.rs: nodes over ln p and over the density, three values each.
#define GAS_P 65
#define GAS_RHO 257

struct GasThree { double a, b, c; };

//- Cubics through the four nodes round x, which counts nodes.
OFGPU_DEV GasThree gasRead(const double* v, int n, double x)
{
    int i = (int)floor(x);
    i = i < 1 ? 1 : (i > n - 3 ? n - 3 : i);
    const double b = x - i, a = b + 1.0, c = b - 1.0, d = b - 2.0;
    const double w[4] = { -b*c*d/6.0, 0.5*a*c*d, -0.5*a*b*d, a*b*c/6.0 };
    GasThree s = { 0, 0, 0 };
    for (int m = 0; m < 4; ++m)
    {
        const double* t = v + 3*(i - 1 + m);
        s.a += w[m]*t[0];
        s.b += w[m]*t[1];
        s.c += w[m]*t[2];
    }
    return s;
}

//- T_sat, the latent heat and the saturated vapour's enthalpy.
OFGPU_DEV GasThree gasAtPressure(const double* law, double p)
{
    return gasRead(law, GAS_P, (log(p) - ihLaw.p0)/ihLaw.dp);
}

//- A/rho^2, S/rho and E of p = A + S T and u = cv T + E.
OFGPU_DEV GasThree gasAtDensity(const double* law, double rho)
{
    return gasRead(law + 3*GAS_P, GAS_RHO, rho/ihLaw.drho);
}

//- Gas leaves the whole of the gas space alike until the pressure is the
//  vent's (20.21k), with the enthalpy that is the mean of before and after:
//  the secant from the isentropic guess.
OFGPU_DEV void gasVent(GasState& g, const double* law, double room)
{
    const double set = ihLaw.set;
    g.vent = 0;
    if (!(set > 0) || !(g.p > set)) return;
    const double m = g.mass, U = g.energy, h0 = (U + g.p*room)/m;
    double x0 = 0, f0 = g.p - set, x = m*f0*ihLaw.cv/(g.p*ihLaw.cp);
    for (int k = 0; k < 8; ++k)
    {
        double h = h0, p = g.p;
        for (int o = 0; o < 3; ++o)
        {
            g.mass = m - x;
            g.energy = U - x*0.5*(h0 + h);
            g.rho = g.mass/room;
            const GasThree line = gasAtDensity(law, g.rho);
            g.t = (g.energy/g.mass - line.c)/ihLaw.cv;
            p = g.rho*(g.rho*line.a + g.t*line.b);
            h = (g.energy + p*room)/g.mass;
        }
        g.p = p;
        const double f = p - set;
        if (fabs(f) < 1e-12*set || f == f0) break;
        const double next = x - f*(x - x0)/(f - f0);
        x0 = x;
        f0 = f;
        x = next;
    }
    g.vent = m - g.mass;
    g.vented += g.vent;
}

//- What the gas holds; what came into it; what gave way and at what
//  temperature; what changed phase, + for condensation; the liquid; the gas's
//  room and what it holds, for its mean; the room that gives way next.
enum { GAS_HELD, GAS_FRESH, GAS_GAVE, GAS_MDOT, GAS_LIQUID, GAS_ROOM, GAS_CONTENT, GAS_NEXT, GAS_SUMS };

extern "C" __global__ void vofGasSums
(
    double* __restrict__ parts,
    const ofscalar* __restrict__ alpha0,
    const ofscalar* __restrict__ alpha,
    const ofscalar* __restrict__ mdot,
    const ofscalar* __restrict__ th,
    const ofscalar* __restrict__ rc,
    const ofscalar* __restrict__ fresh,
    const ofscalar* __restrict__ V,
    double rcFull,
    oflabel n
)
{
    __shared__ double sm[256];
    double v[GAS_SUMS] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (oflabel c = OFGPU_TID; c < n; c += (oflabel)gridDim.x*(oflabel)blockDim.x)
    {
        const double t = th[c], vol = V[c], room = fmax(1.0 - (double)alpha[c], 0.0)*vol;
        v[GAS_HELD] += (double)rc[c]/rcFull*vol*t;
        v[GAS_FRESH] += fresh[c];
        v[GAS_GAVE] += (double)gasRoom(alpha0[c], V[c])*t;
        v[GAS_MDOT] += (double)mdot[c]*vol;
        v[GAS_LIQUID] += (double)alpha[c]*vol;
        v[GAS_ROOM] += room;
        v[GAS_CONTENT] += room*t;
        v[GAS_NEXT] += gasRoom(alpha[c], V[c]);
    }
    for (int i = 0; i < GAS_SUMS; ++i)
    {
        const double s = ilBlockSum(sm, v[i]);
        if (threadIdx.x == 0) parts[i*gridDim.x + blockIdx.x] = s;
    }
}

extern "C" __global__ void vofGasStep
(
    const double* __restrict__ parts,
    const double* __restrict__ law,
    double* __restrict__ state,
    oflabel nParts,
    double dt
)
{
    __shared__ double sm[256];
    double v[GAS_SUMS];
    for (int i = 0; i < GAS_SUMS; ++i)
    {
        double s = 0;
        for (oflabel j = threadIdx.x; j < nParts; j += (oflabel)blockDim.x) s += parts[i*nParts + j];
        v[i] = ilBlockSum(sm, s);
    }
    if (threadIdx.x != 0 || ihGas.diverged > 0) return;

    GasState g = ihGas;
    ihWas = g;
    // (20.21i): the heat that came to the gas, of the density it had then, by
    // what its cells hold more than what came and went accounts for.
    const double heat = v[GAS_HELD] - g.held - dt*(g.surf[1]*v[GAS_FRESH] - g.sink*v[GAS_GAVE]);
    const double dm = -dt*v[GAS_MDOT], y = dm/ihLaw.rho1, room = ihLaw.space - v[GAS_LIQUID];
    g.held = v[GAS_HELD];
    g.energy += g.rho*ihLaw.cp*heat + dm*g.enthalpy - g.p*y;
    g.mass += dm;
    g.rho = g.mass/room;
    const GasThree line = gasAtDensity(law, g.rho);
    g.t = (g.energy/g.mass - line.c)/ihLaw.cv;
    g.p = g.rho*(g.rho*line.a + g.t*line.b);
    if (!(g.p > 0)) { ihGas.diverged = state[GAS_NUMBERS - 1] = 1; return; }
    gasVent(g, law, room);
    if (g.p < ihLaw.low) g.diverged = 2;
    if (g.p > ihLaw.high) g.diverged = 3;
    const GasThree at = gasAtPressure(law, g.p);
    g.mean = v[GAS_ROOM] > 0 ? v[GAS_CONTENT]/v[GAS_ROOM] : 0.0;
    g.latent = at.b;
    g.enthalpy = at.c;
    const double sat = at.a - ihLaw.start;
    g.off = g.t - ihLaw.start - g.mean;
    g.moved[0] = sat - g.surf[0];
    g.moved[1] = sat - g.off - g.surf[1];
    g.surf[0] = sat;
    g.surf[1] = sat - g.off;
    // (20.21g): the next flux adds up to nothing over the tank.
    g.sink0 = g.sink;
    g.sink = v[GAS_NEXT] > 0 ? -v[GAS_MDOT]*(1.0/g.rho - 1.0/ihLaw.rho1)/v[GAS_NEXT] : 0.0;
    ihGas = g;
    const double* s = (const double*)&g;
    for (int i = 0; i < GAS_NUMBERS; ++i) state[i] = s[i];
}


// ==========================================================================
//  The age of each phase's layer when the pressure moves (20.21j)
// ==========================================================================

//- How far the phase is from the surface's temperature beyond its layer: of the
//  cell where it has ended, two at least and twelve at most into the phase from
//  the surface's cell c. False where no whole cell of it lies behind.
OFGPU_DEV bool gasBeyond
(
    ofscalar& beyond, const IlFaces& m, oflabel c, ofvec3 to, bool liquid, ofscalar ended,
    const ofscalar* th, const ofscalar* alpha,
    const ofvec3* C, const ofvec3* bCf, const oflabel* bNbrFace
)
{
    auto share = [&](oflabel q) { return liquid ? alpha[q] : (ofscalar)1 - alpha[q]; };
    ofscalar deep = 0;
    oflabel a = c;
    for (int step = 1; step <= IL_REACH; ++step)
    {
        oflabel next = -1;
        ofscalar best = 0, by = 0;
        const oflabel nf = ilCount(m, a);
        for (oflabel j = 0; j < nf; ++j)
        {
            const IlFace g = ilFace(m, a, j);
            ofvec3 d;
            if (g.N >= 0) d = ilLine(g, a, C, bCf, bNbrFace);
            else { const ofvec3 p = bCf[g.f], x = C[a]; d = mkvec(p.x - x.x, p.y - x.y, p.z - x.z); }
            const ofscalar q = dot3(to, d), cosine = q/sqrt(dot3(d, d));
            if (cosine > best) { best = cosine; by = q; next = g.N; }
        }
        // The first two may still be cells of the surface; after them whole ones alone.
        if (next < 0 || !(share(next) >= (step <= 2 ? (ofscalar)0.5 : IL_FULL))) break;
        a = next;
        deep += by;
        if (step >= 2 && deep >= ended) break;
    }
    if (!(share(a) >= IL_FULL)) return false;
    beyond = th[a];
    return true;
}

OFGPU_DEV ofscalar gasMovedAge(ofscalar t0, ofscalar is, double moved)
{
    const ofscalar was = is + (ofscalar)moved;
    if (!(was*is > 0)) return 0;
    const ofscalar r = was/is;
    return ofmin_(t0*r*r, IL_OLDEST);
}

//- tau <- tau (dT before/dT after)^2 of both ages, on the surface's cells.
//  shift: what that did to the root of the liquid's, which vofIlSurface books.
extern "C" __global__ void vofGasMoved
(
    ofscalar* __restrict__ age,
    ofscalar* __restrict__ ageG,
    ofscalar* __restrict__ shift,
    const ofscalar* __restrict__ thL,
    const ofscalar* __restrict__ thG,
    const ofscalar* __restrict__ alpha,
    const ofvec3* __restrict__ normal,
    const ofvec3* __restrict__ C,
    const ofvec3* __restrict__ Sf,
    const ofvec3* __restrict__ bSf,
    const ofvec3* __restrict__ bCf,
    const oflabel* __restrict__ owner,
    const oflabel* __restrict__ neighbour,
    const oflabel* __restrict__ bNbrCell,
    const oflabel* __restrict__ bNbrFace,
    const oflabel* __restrict__ cfOffset,
    const oflabel* __restrict__ cfFace,
    const oflabel* __restrict__ cfOwn,
    const oflabel* __restrict__ bcfOffset,
    const oflabel* __restrict__ bcfFace,
    ofscalar aL, ofscalar aG,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    shift[c] = 0;
    const IlFaces m = { owner, neighbour, bNbrCell, cfOffset, cfFace, cfOwn, bcfOffset, bcfFace };
    ofvec3 to;
    if (!ilSurface(to, m, c, alpha, normal, Sf, bSf)) return;
    const ofscalar tL = age[c], tG = ageG[c];
    ofscalar th;
    if (tG > 0 && ihGas.moved[1] != 0
     && gasBeyond(th, m, c, to, false, IL_ENDED*aG IL_WIDE*sqrt(tG), thG, alpha, C, bCf, bNbrFace))
        ageG[c] = gasMovedAge(tG, IH_ABOVE(1, th), ihGas.moved[1]);
    to = mkvec(-to.x, -to.y, -to.z);
    if (tL > 0 && ihGas.moved[0] != 0
     && gasBeyond(th, m, c, to, true, IL_ENDED*aL*sqrt(tL), thL, alpha, C, bCf, bNbrFace))
    {
        age[c] = gasMovedAge(tL, IH_ABOVE(0, th), ihGas.moved[0]);
        shift[c] = sqrt(age[c]) - sqrt(tL);
    }
}

//- The gas's age over the step by the b of the liquid's, on the cells where
//  vofIlSurface and vofIlGrant left that one.
extern "C" __global__ void vofGasAge
(
    ofscalar* __restrict__ out,
    ofscalar* __restrict__ rootG,
    ofscalar* __restrict__ startG,
    const ofscalar* __restrict__ ageG,
    const ofscalar* __restrict__ age,
    const ofscalar* __restrict__ strain,
    const ofscalar* __restrict__ part,
    ofscalar dt,
    oflabel resolved,
    oflabel n
)
{
    const oflabel c = OFGPU_TID;
    if (c >= n) return;
    out[c] = -1; rootG[c] = 0; startG[c] = 0;
    if (!(age[c] >= 0)) return;
    const ofscalar t0 = ofmax_(ageG[c], (ofscalar)0), b = strain[c], x = (ofscalar)2*b*dt;
    const ofscalar f = x == 0 ? (ofscalar)1 : -expm1(-x)/x;
    ofscalar t1 = ofmin_(t0*exp(-x) + dt*f, IL_OLDEST);
    rootG[c] = ilRoot(sqrt(t0), sqrt(t1), b, dt);
    if (!resolved && part[0] < 1) t1 *= part[0]*part[0];
    out[c] = t1;
    startG[c] = sqrt(t0);
}
