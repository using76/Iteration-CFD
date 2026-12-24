# ofgpu-ultrafast: what it computes

Two incompressible fluids in a box that moves, on a uniform Cartesian mesh, all
of it on the GPU. This file states every formula with its source or its
derivation, in the order in which a step uses them. The code points here by
section number. No GPL-licensed source was consulted.

## 1. Equations

In the frame of the box, with `a` the volume fraction of phase 1,
`rho = rho2 + (rho1 - rho2) a` and `mu` alike:

    div u = 0
    da/dt + div(a u) = 0
    d(rho u)/dt + div(rho u u) = -grad P + div(mu (grad u + grad u^T))
                                 + rho (g_eff - W' x r - 2 W x u - W x (W x r))

`g_eff` is gravity less the acceleration of the box's origin, turned into the
frame of the box. `W` and `W'` are the angular velocity and acceleration, `r`
the distance from the rotation centre. The pose is three translations and three
angles, `R = Rz Ry Rx`, from harmonics under a smooth ramp or from a natural
cubic spline through a table: rust/SPEC-LIT.md 20.14, whose conventions and
formulas `frameAt` keeps. Surface tension is **not** applied; the run says so.
Temperature and evaporation, for a case that asks for them, are section 9.

## 2. Mesh

### 2.1 Why staggered

Pressure and fractions sit at the centres, each velocity component on the faces
it crosses (Harlow and Welch, Phys. Fluids 8 (1965) 2182). Three reasons:

- The projection is exact. The velocity that carries the liquid has a discrete
  divergence as small as the pressure solve makes it, and the split transport
  of section 3 keeps the volume only as far as that divergence is zero.
- A pressure difference across a face acts on the velocity on that same face,
  so a surface at rest can be balanced face by face (section 4.1). A collocated
  mesh needs an interpolation there, with a term against chequerboards that
  jumps with the density.
- One velocity a face instead of a cell velocity and a face flux: less memory.

The price is a momentum volume that straddles two cells (section 3.3).

### 2.2 Coordinates

Positions are measured from the centre of the box and are exactly antisymmetric
in f32. Sums over opposite neighbours are written `(low + high) + middle`, the
compiler may not fuse products and sums (`-fmad=false`), and the coarse meshes
are their own mirror images (5.2). A mirrored case therefore gives the mirrored
result (gate V6). The pressure loop's dot products are the one place where this
is not guaranteed: they add f64 values in the order of the blocks, which has no
mirror symmetry. Their rounding, 1e-16, is far below the f32 to which `alpha`
and `beta` are rounded, so it shows only when it crosses a rounding boundary.
No such case was seen, but one can exist.

## 3. Transport

### 3.1 Splitting

One flow step moves the fraction and the momentum in pairs of substeps with the
frozen, projected velocity `U`. A substep is one sweep per direction; the first
of a pair goes x y z, the second z y x, so a pair is symmetric (Strang, SIAM J.
Numer. Anal. 5 (1968) 506). The number of pairs is `ceil(dt max_cell sum_d
|u_d|/h_d)`, so that the Courant numbers of a substep add up to at most 1/2,
which is the bound under which section 3.2 needs no clipping.

### 3.2 The fraction

The interface in a cell is the plane `n.x = t` that cuts off the fraction `a`.
The normal is the best of the three centred column estimates, or Youngs'
weighted differences where those are flatter (Aulisa et al., J. Comput. Phys.
225 (2007) 2301).

With `|n1| + |n2| + |n3| = 1`, `m1 <= m2 <= m3` and
`P(s) = (s_+^3 - (s - m1)_+^3)/m1`, the volume below the plane is for `t <= 1/2`

    V(t) = (P(t) - P(t - m2) - P(t - m3)) / (6 m2 m3)     where t < m1 + m2 or t > m3
    V(t) = (t - (m1 + m2)/2) / m3                         otherwise

and `1 - V(1 - t)` above 1/2. This is the inclusion-exclusion of Scardovelli and
Zaleski (J. Comput. Phys. 164 (2000) 228) with the division by `m1` done first:
`P(s) = 3 s (s - m1) + m1^2` for `s > m1`, so nothing is lost when `m1` goes to
0 (the term `P(t - m2 - m3)` is absent because `t <= 1/2 <= m2 + m3`). The
inverse is the cancellation-free form of rust/SPEC-LIT.md (20.15d).

The liquid through a face is what the plane leaves in the slab of width
`|u| dt/h` next to it, held between 0, the cell's liquid and the slab, and not
less than what does not fit in the rest of the cell.

A sweep in direction d is (Weymouth and Yue, J. Comput. Phys. 229 (2010) 2853)

    a <- a - (F_hi - F_lo) + c (dt/h) (u_hi - u_lo)

with `c = 1` where `a >= 1/2` at the start of the substep and 0 elsewhere. `c`
does not change over the sweeps, so the last terms add up to `c dt div u`, which
is 0: the liquid's volume is kept as far as the velocity is free of divergence.
Weymouth and Yue show that `a` stays in [0, 1] for Courant numbers up to 1/2.

Where `c = 1` the same formula is applied to the gas, `1 - a`. Written so, a
full cell passes exactly nothing.

Nothing is clipped anywhere. Cells with less than 1e-6 of either phase pass the
other phase's flux whole; the remainder stays where it is until more comes.

### 3.3 The momentum

The mass through a face is `F rho1 + (u dt/h - F) rho2`. The volume of a
velocity component lies half in each of two cells, and its mass and the mass
flux through its faces are the means of the two cells'. The mean of two mass
balances is a mass balance, so the momentum's volume keeps its mass exactly in
every sweep. That is the condition for a uniform velocity to stay uniform across
a density jump (Rudman, Int. J. Numer. Meth. Fluids 28 (1998) 357; Arrufat et
al., Computers & Fluids 215 (2021) 104785). With it the sweep is written for the
velocity:

    u <- u - (m_hi (u_hi - u) - m_lo (u_lo - u)) / m_new

`m_new` has the density after the sweep. The face value is the donor's, plus
`(1 - Co)/2` of a slope limited as in van Leer (J. Comput. Phys. 23 (1977) 276),
the monotonised central one: second order where the velocity is smooth.

## 4. Forces

### 4.1 Gravity at the interface

Let `Phi = g_eff . x + |W x r|^2/2` be the potential of gravity and of the
centrifugal force and `Phi0` its value at one point, the mean place of the
interface at the start. With `p = P - rho (Phi - Phi0)`:

    -grad P + rho grad Phi = -grad p - (Phi - Phi0) grad rho

The force is zero but on faces whose cells differ in density. On such a face it is

    f = -(Phi_i - Phi0) (rho_N - rho_P)/h

with `Phi_i` the potential **at the interface**, not at the face. At rest the
interface is a surface of equal potential, `f` is the gradient of a function of
the fraction alone, and `p` balances it exactly.

`Phi_i` is a mean of the two cells' values with the weights `a (1 - a)`. A
cell's value is taken at the height of the surface over the cell's centre, from
the volumes of its column along the largest component of the normal, up to four
cells each way. The column's volume gives the exact height for a plane, however
it lies. Where the column does not reach clean gas and clean liquid, the foot of
the perpendicular on the cell's own plane is taken.

Four forms were tried before anything was built on one, in a 2-D f64 model of
sections 3 to 5 on 50 cells. V1: largest speed over `sqrt(g h)` in 200 steps,
the surface tilted. V2: period error / amplitude lost over five periods.

| form | V1 0 deg | 10 deg | 30 deg | V2 25 cells | 50 cells | 100 cells |
|---|---|---|---|---|---|---|
| the mixture's weight, `rho_f g` | 1e-8 | 1.1 | 0.46 | +0.13 / 0.00 % | +0.17 / -0.71 % | +0.02 / -0.30 % |
| potential where the plane crosses the line of centres | 0 | 2.9e-4 | 3.8e-3 | +0.63 / -2.36 % | -0.08 / 0.63 % | -0.03 / -0.12 % |
| potential at the foot on the cell's plane | 0 | 2.7e-4 | 4.3e-3 | +0.20 / 0.22 % | +0.01 / 0.21 % | 0.00 / 0.14 % |
| **potential at the column's height** | 0 | 4e-12 | 1e-13 | +0.20 / 0.22 % | +0.02 / 0.21 % | 0.00 / 0.14 % |

The mixture's weight does not hold a tilted surface at all. The last form holds
it to rounding, and loses no wave accuracy to the best of the others.

### 4.2 Euler and Coriolis

`-W' x r - 2 W x u` at the faces, `u` the mean of the four neighbours of the
other components. The centrifugal force is in the potential.

### 4.3 Viscosity

`div(mu (grad u + grad u^T))`, explicit. The normal stresses take the cells'
viscosity and the shear stresses the harmonic mean of the four cells round an
edge: two layers in shear are resistances in series. A wall is a mirror of
opposite sign.

### 4.4 Open sides

The pressure on an open side is the case's `p` (a `p_rgh`) plus the gas's own
hydrostatic pressure there; what is outside is gas at rest in the frame of the
box. In terms of section 4.1, with `x_f` on the side and `rho_b` the cell's
density,

    p_f = p_case + (rho2 - rho_b) g_eff . x_f - rho_b (|W x r|^2/2 - Phi0)

so liquid that reaches the open side feels its weight and falls out or back.
`ofgpu-vof` fixes `p_rgh` itself, which lets a liquid column hang there without
weight; the two solvers differ once liquid reaches an open side. Liquid that
leaves is counted and printed. None comes in.

## 5. Pressure

### 5.1 The system

`div((1/rho) grad p) = div(u*)/kick`, times `hmin^2`, on seven points, with
`1/rho` from the mean fraction of a face's two cells. A wall has the coefficient
0, an open side twice the inner one. Solved by conjugate gradients with one
multigrid V-cycle as preconditioner (Tatebe, NASA CP-3224 (1993) 621), from the
last step's pressure.

### 5.2 The coarse meshes

Cells are joined in pairs **from both ends** of every direction; an odd count
leaves one cell or a group of three in the middle. Any count works, and the
grouping is its own mirror image. A direction is joined only while its coupling
is above 0.3 of the strongest, so flat cells become cubes first.

The prolongation is constant over a group, the restriction its transpose (sum).
A coarse coefficient is the sum of the fine ones on the face times the ratio of
the fine to the coarse distance between centres. The ratio repairs the constant
prolongation's well-known overestimate of the coarse operator by two. Every
coarse operator is symmetric with row sums 0 but for open sides, by
construction. Tried on the way: harmonic (series) coefficients, 9 to 31
iterations, and linear prolongation, 6 to 25, growing with the density ratio;
the form kept takes 5 to 8 at every ratio and size (V0).

### 5.3 The smoother

Two damped Jacobi sweeps before and two after, with the factors 1.7, 0.56 and
0.56, 1.7. For a seven-point operator the Jacobi matrix has eigenvalues in
(0, 2); the pair damps `|(1 - 1.7 s)(1 - 0.56 s)|`, at most 0.34 for `s` in
[0.5, 2], where one sweep's best is 0.6. The mirrored order makes the cycle a
symmetric operator, which conjugate gradients need (tested). The last mesh, 2
cells a side, gets 8 sweeps at 0.8. Levels of 4096 cells and fewer run inside
one kernel, because there a launch costs more than its work.

### 5.4 When to stop

The residual is `hmin^2/kick` times the divergence left. The loop stops when the
root mean square of `dt div u` is below 5e-6, or the residual is below 1e-5 of
the right-hand side. The first is what matters: with section 3.2 the volume
changes by the sum of `c dt div u`, and what the solve leaves is also what
disturbs a surface at rest. At 1e-5 and 2e-5 one row of V1 (3-D, 30 degrees)
goes over its bar. With phase change a step has one iteration at least (9.5).

## 6. Time

### 6.1 The step

Leapfrog. With the fraction at `t_n` and the velocity half a step behind:

1. frame, step and the interface's potential at `t_n`;
2. kick by `(dt_old + dt)/2`: forces and viscosity;
3. projection: `U`, free of divergence, at the middle of the step to come;
4. the fraction and the momentum move over `dt` with `U` (section 3).

Position and velocity are staggered in time, so the wave's exchange of energy is
symplectic: no damping and a phase error of second order, at one pressure solve
a step.

### 6.2 The step's length

The smallest of:

- `maxCo / max_cell sum_d |u_d|/h_d`;
- `min(maxCo/2, 1) / w` with `w = sqrt(g pi/h)`, the frequency of the shortest
  wave the mesh carries in deep liquid. Leapfrog is stable to `w dt = 2`. The
  factor `maxCo/2` makes a quarter of maxCo a quarter of the step also in a wave
  that hardly moves;
- `0.225 / (nu sum_d 1/h_d^2)`, for the explicit viscosity (0.25 is the limit of
  the full stress tensor on one component), with `nu` the largest `mu_edge /
  rho_face` that a scan over the fractions round a face finds;
- the motion's own limit, a fortieth of its shortest period or half its table's
  spacing;
- 1.25 times the last one.

The Courant number is that of the step before, so a sudden jet can pass maxCo
for one step; the number of substeps comes from the velocity itself and keeps
the bound of 3.1 always.

### 6.3 Default

`maxCo 2`. V1, V2 and V3 pass at 2 and at 0.5, and V3 passes at 3 and 4 as well,
where other limits of 6.2 set most steps. On the collapsing column the path of
the centroid moves away from that of the small step by 0.06, 0.11 and 0.16 % of
its excursion at 1, 1.5 and 2 (3.2 million cells). The gain in wall time from 2
to 3 is small, because the substeps grow with the step: hence 2.

### 6.4 When a run has diverged

A velocity that is not finite, or above 340 m/s, the speed of sound in air,
stops the run with a message: an incompressible gas has no meaning beyond it.

## 7. Precision

Fields are f32. Times, poses, reductions and the step's length are f64. The
history's sums are 64-bit integers of the fraction times 2^24, so they do not
depend on the order of adding. Conjugate gradients in f32 stop
gaining at a point that depends on the mesh: the residual they carry along keeps
falling while the true one does not. With one density and a smooth solution the
true residual, taken in f64, levels off at 3e-5, 6e-5 and 1.3e-4 of the
right-hand side on 64^3, 100x81x50 and 128^3, so on the last a tolerance of 1e-4
is not met (V0 shows the row as MISSED); the exact solution rounded to f32 has
4e-5 there, so it is the summing of `p`, not its storage, that costs most. With
two fluids the row is met. In a run every step starts from the true residual, so
this does not add up over steps.

## 8. On the GPU

A batch of steps is one CUDA graph: a WHILE node over the steps, whose body
holds a WHILE node over the pressure's iterations and one over the pairs of
substeps. The kernels set the conditions, so the host waits for nothing inside a
batch. Two batches are always queued; after each, the control block and the ring
of history rows are copied to pinned memory. A batch has up to 64 steps and is
aimed at 0.2 s, because Windows shares the card with the screen. A mesh whose
steps are long gets fewer steps a batch.

Fields go out through a copy on the device, a second stream and a thread of its
own.

Memory: 102 bytes a cell on a large mesh (25.6 million cells take 2.6 GB), 119 on a
small one. On the finest level: 2 fractions, 2 x 3
transported velocities, the projected velocity (3), flux, potential, pressure,
search direction, its product, 3 coefficients, inverse diagonal, residual, 2
work arrays, in f32, and one byte for `c`; the coarse levels add a seventh of
their part. Phase change adds 58 bytes a cell: 5 temperatures, 2 ages, the area
and 2 shares in 4 bytes, the liquid owed twice in 8, the direction in 2 (206
against 129 with the padding of 400,000 cells). Blocks of cells without a
surface skip its kernels.

## 9. Evaporation

With `vof.phaseChange`, model `InterfaceHeat`. The surface is at `T_sat`. Each
phase has its own `th = T - T_sat`, carried by its own volume, and the heat that
reaches the surface evaporates liquid, `m'' = q''/L`. In a cryogenic tank the
layer in the liquid that decides `q''` is 0.1 to 1 mm thick, and cells are 5 to
100 mm. So the layer is not resolved: its exact solution is used, with an age
that each piece of surface carries. A case without phase change runs none of
this and writes the same bytes as before.

### 9.1 Temperature

`th` moves in the split sweeps of section 3 with the volumes `F` (liquid) and
`u - F` (gas), so a phase's heat goes where its volume goes. The value taken
along is the donor's plus a limited slope (van Leer 1977); beside the surface
the slope is the minmod of the difference to the neighbour and that to the
surface's 0. The dilatation of a sweep belongs to one phase of a cell (section
3.1) and comes and goes at the temperature of the substep's start, so over the
sweeps it adds no heat. The result stays between the values that met in the
cell; without that bound a cell nearly emptied divides rounding by nothing.
Conduction inside a phase is explicit, in the same sweeps, over the smaller of
the two cells' shares. Its limit on the step is `0.25/(kappa sum_d 1/h_d^2)`.
Walls: no flux, a held temperature over half a cell, or a flux.

### 9.2 The law of the layer

Near a surface under a flow that stretches it at the rate `b`, with `z` the
depth, the normal velocity is `-b z` in the liquid's frame of the surface and

    dth/dt - b z dth/dz = a d2th/dz2,    th(0) = 0,  th(inf) = th_inf

has the solution `th_inf erf(z / (2 sqrt(a tau)))` for any `b(t)`, if

    dtau/dt = 1 - 2 b tau

(put it in: the terms in `z erf'` cancel). For constant `b` over a step this is
`tau1 = tau0 e^(-x) + dt (1 - e^(-x))/x`, `x = 2 b dt`. The flux is
`k th_inf / sqrt(pi a tau)`. A cell knows not `th_inf` but the mean over a depth
`L`, in which the layer lies. The mean of `erf` gives, with
`xi = L / (2 sqrt(a tau))`,

    q'' = k th_mean / D,   D = sqrt(pi a tau) (erf xi - (1 - e^(-xi^2)) / (xi sqrt pi))

`D` is `sqrt(pi a tau)` for a layer thin against `L`, and `L/2` for one much
thicker, the ordinary conduction of a resolved cell: the law needs no switch
between the two. Below `xi = 0.3` a series replaces the difference of nearly
equal numbers. `1/sqrt(tau)` is singular at a new surface; the step uses the
mean of `sqrt(tau)` at its two ends, which is exact for `b = 0`:
`int dt/sqrt(tau) = 2 (sqrt tau1 - sqrt tau0)`. On the device `D` is within
3.5e-7 and one step of `tau` within 2.4e-7 of f64.

### 9.3 Where the heat is taken from

A cut cell may hold a sliver. Its temperature says little and it cannot give a
step's heat. So the heat comes from the column through the surface cell along
the largest component of the normal, from the far end of the surface to the
first whole cell. With `V` the column's volume and `S` its surface, `L = V/S`,
and every cell of the column gives the same share of its heat,

    e = a dt S / (D V)

A cell in several columns gives `1 - exp(-sum e)`, and each surface cell gets
its `e / sum e` of that, so what is given is what arrives. Evaporating liquid
leaves its own cell at that cell's temperature. The column keeps this part of
its heat, and the heat the liquid takes along is handed to the surface: without
this, a cell being emptied keeps its superheat in ever less liquid.

One step at rest often evaporates less than the last digit of `alpha`. The
liquid due is therefore a 64-bit integer (2^-50 of a cell) in each cell, taken
from `alpha` as far as `alpha` can show it; the rest waits. A cell without
liquid passes what it owes to the neighbour with most.

### 9.4 The age

`b = -n . grad u . n` is taken in the first whole cell of liquid under the
surface. The age comes from the point the surface was at one step before:
linear weights along the surface, and across it whatever surface lay within two
cells. Surface with none near it is new, `tau = 0`. `initialAge` sets the start.

### 9.5 The books

Evaporation lowers the level by about 1e-4 of the depth in the cases below, and
the flow's own errors are not small against that: the drift of the volume
(section 10) was 20 to 57 % of the evaporated volume in tanks at rest, and the
pressure solve, which counts such a step as converged, lifted the surface again.
So:

- a step has at least one iteration of the pressure;
- after each step the liquid's volume is compared with what it should be (the
  start less what evaporated and what left), and the difference is taken from
  the surface cells in the next, in proportion to their area;
- the same for each phase's heat, in the shares of 9.3.

This makes the ledger close; **it is a correction, not a proof that the
transport is exact.** What it took back is measured in every run of the tests:
at most 2.9e-5 of the liquid's volume, and of the heat given 1e-4 to 4e-4 at
rest, 2e-3 to 9e-3 when sloshing (falling with the cell). The cause of the last
is not found; the bound of 9.1 and cells nearly empty are the likely ones.

Sums are 64-bit integers, 2^-28 K cells for what cells hold: 1e8 cells of 300 K
above saturation is about their limit.

### 9.6 What is left out

- **The vapour's volume.** Vapour is not put into the flow. The largest speed
  this neglects, `m''/rho_v`, is printed at the end. A sealed tank is thus held
  at constant pressure with its vapour drawn off: no pressure rise.
- **Turbulence** under the surface. It thins the layer; the age only knows the
  strain that the mesh carries. **So in a violent motion the mass depends on the
  cell.** Nitrogen in a sealed tank of 1.2 x 0.8 x 0.8 m, half full, 2 K above
  saturation, rolling 4 degrees at its first period and swayed by 30 mm, 8 s,
  mass over that at rest: 1.27, 1.98 and 3.2 on cells of 50, 25 and 12.5 mm;
  hydrogen 1.30, 1.80 and 3.0. The area accounts for 1.5, 1.9 and 2.4 of the
  flat one at the end, the rest is the age: its mean falls from 40 to 4 to
  1.4 s, as finer cells carry smaller eddies.
- **The heat an old layer has already given.** `initialAge` ages the layer, but
  the cells start at the temperatures the case states, without the deficit
  `2 sqrt(a tau/pi) th` of that layer. After 5 s at an age of 5 s the mass is
  4.6 to 5.1 % high on 10 mm cells and 0.5 to 0.9 % on 50 mm.
- **Kinetics.** `Tanasawa` and `Schrage` are refused by name: `ofgpu-vof` has
  them. For nitrogen at 1 atm their resistance is far below the layer's.
- `T_sat` is one number: no change with pressure or depth.

### 9.7 Measured

Nitrogen 2 K above saturation (values of rust/SPEC-LIT.md 20.16), f32, default
maxCo. "Half space" is `2 k th sqrt(t/(pi a))/L`.

| gate | bar | largest |
|---|---|---|
| H1 level surface at 0, 0.1, 0.5, 0.9 of a cell, 50 to 5 mm, 2.6 s, against the half space | 2 % | 0.07 % |
| the same, 2 mm | 5 % | 0.48 % |
| spread over the four places | 1 % | 0.30 % |
| H1 tilted 10 and 30 degrees, 50 to 2 mm, 2-D and 3-D, by the true area | 3 % | 0.20 %, 1.3 % |
| H2 a column carried bodily, 5 to 20 mm, up to 30 mm and 20 mm/s | 3 % | 0.69 % |
| H2 a uniform temperature in a sloshing tank, K | 1e-5 | 2.6e-6 |
| H3 age under steady and oscillating strain, slopes 0, 1/2, 1 | 2 % | 0.12 % |
| H4 mass against the liquid's volume; heat given against enthalpy | 1e-3; 1e-4 | 2.7e-4; 6.9e-5 (see 9.5) |
| wall held 1 K warmer, against the half space; wall with a flux | 1 % | 0.17 %; 2e-6 |

At 30 degrees the 1.3 % is the area of the planes, 0.987 of the true one.

H5, the tank of 20.16's E6, 0.2 m wide, five periods, kg on 0.01 m of depth
(half space 1.805e-5):

| cells across | at rest | at resonance | ratio |
|---|---|---|---|
| 25 | 1.8053e-5 | 1.8748e-5 | 1.039 |
| 50 | 1.8059e-5 | 1.8899e-5 | 1.047 |
| 100 | 1.8086e-5 | 1.9156e-5 | 1.059 |
| 200 | 1.8205e-5 | 1.9691e-5 | 1.082 |

At rest within 0.85 % (bar 3 %); at resonance within 4.8 % of the finest (bar
10 %). The resonant mass still rises with the mesh, because finer cells carry
more strain; the ratio is not converged.

H6, no bar, a demonstration: 20 x 15 x 12 m, 9 m deep, sealed, rolling 5 degrees
at its first period (3.956 s), 100 mm cells (3.6 million), ten periods: 40 s of
wall time on a shared card, 10.45 kg, 1.25 of the half space's at rest. **Not a
boil-off rate**: see 9.6. The mean age there, 121 s after 40 s, shows the law
in converging flow, where `tau` grows exponentially; those places pass next to
no heat.

Speed, the column of V7: 19 to 20 % fewer steps a second with phase change (bar
25 %), measured by turns on a card shared with other runs.

## 10. Known limits

- No surface tension or turbulence. Phase change as in 9.6. Laminar walls: the
  boundary layer of water in a tank is thinner than a cell, so its friction and
  the damping it gives are not resolved. V2 loses 0.3 % over five periods where
  the laminar layers would take 1.0 %.
- The force of 4.1 is exact for a surface at rest but is not the gradient of a
  discrete energy, and the scheme damps next to nothing, so rounding and the
  solve's residual grow slowly into short waves on a tilted surface. V1 asks for
  200 steps. Over 2000 steps (90 s) in the 3-D tank of V1 the largest speed over
  `sqrt(g h)` was 7e-5 level, 2e-4 at 10 degrees, 6e-3 at 20 and 1.4e-2 at 30;
  over 270 s at 30 degrees it levelled off at 2.5e-2, with the fractions moved
  by 0.06 of a cell. A smaller step or tolerance does not change it.
- Volume drifts by about 1e-8 a step in a tank at rest (2e-5 after 2000).
- A sheet or drop thinner than about two cells has no proper normal; it moves
  as pieces.
- Gas trapped between water and a wall is incompressible: the jets out of a
  closing gap reach tens of m/s, and the pressure of a wave's impact is not
  that of a cushion of real air.
- Boxes only: no baffles, pumps, curved walls.
- One GPU.
