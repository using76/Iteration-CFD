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

    u <- u - (m_hi (u_hi - u) - m_lo (u_lo - u)) / (m_new - s/2)

`m_new` has the density after the sweep and `s` is the mass that the terms with
`c` of section 3.2 (and the gas's own) add in this sweep, the dilatation of one
direction, which the other directions take back. That mass has to be given a
velocity. With the velocity before the sweep (no `s/2`), which is what stood
here first, the splitting has an error of first order, `dt^2/2 (dU_d/dx_d)
U_d du/dx_d`, and a vortex in a box gained 2.7 % of energy in 5 s once the error
of 3.4 no longer hid it. With the mean of the velocities before and after it is
of second order. At Courant numbers up to 1/2 the new velocity is still a mean
of the old ones and of the face values, with weights that are not negative.

The face value is the donor's, plus
`(1 - Co)/2` of a slope limited as in van Leer (J. Comput. Phys. 23 (1977) 276),
the monotonised central one: second order where the velocity is smooth.

### 3.4 The acceleration goes along

The velocity that is carried must not be the projected one alone. A particle on
a curved path turns because the pressure pushes it all the time. If the momentum
is carried straight on for a whole step and the pressure turns it afterwards,
the projection takes away `(dt grad p/rho)^2/2` of energy a step: first order in
the step, and in a steady vortex it adds up. So half of the step's push comes
before the transport and half after it, as in Strang's splitting:

    q = U + dt/2 A,   transport of q with U over dt,   q <- q - dt/2 A,   kick

`A` is the acceleration of the last kick, all of it: pressure, gravity at the
interface, Coriolis, viscosity, `(U - q)/kick` as `project` finds it. What is
lent comes back whole, so nothing is counted twice. Where nothing is carried the
two cancel and the step is the leapfrog of section 6 exactly: V2, a low wave,
keeps its period to 1e-5 and its damping to 0.05 %. `U`, free of divergence, is what carries, as before. Half of `dt`, not
of the kick `(dt_old + dt)/2`, because it is the transport over `dt` that is
centred so; the two are the same while the step is constant. That the old
pressure belongs in the predictor and only its change in the projection is the
known way to second order (Goda, J. Comput. Phys. 30 (1979) 76; Guermond, Minev
and Shen, Comput. Methods Appl. Mech. Engrg. 195 (2006) 6011); here the
transport alone needs it, since the kick is centred already.

**At the surface** the gas's acceleration is up to `rho1/rho2` times the
liquid's, and a face can change hands within the step. Only the liquid lends:

- faces with at least half liquid keep their own `A`;
- the faces next to them take the mean of those neighbours' `A`, so the liquid's
  acceleration goes on past the surface by one face;
- what is lent is `dt/2 A` times the liquid's share of the face's mass, with the
  fractions before the transport, and what comes back has the share after it.

A face that turns from gas to liquid so gives back what the liquid that came in
had been lent, and never sees the gas's acceleration; nothing is multiplied by
the ratio of the densities. The simpler form, only faces between two whole
cells of liquid, was tried first and is wrong: liquid that ran into a face of
gas kept what it had been lent. That pushed the front of a collapsing column
forward by 2.2 % and V4 missed its bar (6.5 of 5 %).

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

The kick goes from the middle of one step to the middle of the next, and `u` has
to belong to the time between them. The transported velocity `q` alone is half a
kick too old, and then the Coriolis force does work: in a closed square box that
turns at one turn a second the energy of the liquid, which should be constant,
grew to 9.5 times in 20 turns with the transport used before 3.4, and with that of 3.4,
which loses less, the run diverged after 6. So `u = (U + q)/2 + dt/2 A`: the mean of the last
velocity and of what the last acceleration would make of the next. Where the
liquid has less than half the face `u = q`.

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

The loop's own residual is not the last word, because it does not see what
rounding does to `p`. After the projection `div U` is summed anew from the
velocity that goes on. That is the `dt div u` a run prints, and a step counts as
short of the tolerance if the loop stopped above it or if the velocity has more
than twice as much. The sum joins a reduction that is there already: no launch.

### 5.5 A tank with walls all round

Its pressure is known but for a constant, and in f32 the constant matters. The
coefficients are `1/rho`, so in the gas they are some 200 times the liquid's. A
gas at the level `P` leaves an error of `eps P/rho2` in `A p`; the level is
arbitrary, and nothing kept it from being as large as the liquid's pressure.
Then the error can pass the tolerance many times over, conjugate gradients
chase it, `t . A t` comes out as rounding, and the loop stalls or jumps. A tank
of liquid oxygen at rest, 48 x 154 x 48 cells, diverged within 200 steps,
where a cube did not; an open top holds the gas at 0 and hid it.

Three things, no launch more:

1. `A` times a vector is the sum of the faces' `b (v - v_neighbour)`, not `D v`
   less the neighbours' part. A constant then costs nothing beyond the rounding
   of the stored numbers; a face gives its two cells the same amount, so the
   residual's sum stays 0; and it is the difference that the projection takes.
   Every tank has this form.
2. The V-cycle's answer is moved so that its mean, weighted by the diagonal, is
   0. The weight is the gas's for nearly all of it. It is done on the finest of
   the small levels, inside their one kernel. The step of conjugate gradients
   does not change, as the residual's sum is 0.
3. The same mean of `p` is taken off `p` once a step, on the way through the
   reductions of the setup and of the Courant number.

What each is worth, `dt div u` as the velocity has it (tolerance 5e-6, or 1e-5
of the right-hand side) and the change of the volume:

| moving tank | before | 1 alone | 2 alone | 1 and 2 | all |
|---|---|---|---|---|---|
| oxygen, 24 x 77 x 24, largest | diverges | 12 | 2.9e-4 | 2.8e-5 | 7.9e-6 |
| volume | | 3e-3 | 2.8e-4 | 1.5e-6 | 1.8e-6 |
| oxygen, 48 x 154 x 48, largest | diverges | 2.1 | 4.0e-4 | 4.4e-5 | 8.8e-6 |
| volume | | 1.4e-3 | 2.0e-4 | 1.1e-6 | 1.3e-6 |
| nitrogen, 72 x 111 x 72, largest | 9.5e-6 | 4.2e-5 | 1.8e-5 | 8.1e-5 | 9.4e-6 |
| volume | 2.1e-5 | 1.0e-6 | 3.2e-5 | 8.3e-7 | 8.5e-7 |

1 and 3 without 2 still diverge. Taking the mean off the residual, which 9.5 did
before for phase change alone, stops the tanks at rest but not the moving ones
(up to 1611 of 2272 steps short, 3.8 % of the liquid lost), and is no longer
needed. The coarsest level was not to blame: it is one cell in these tanks, and
adds no constant.

P1: 227 tanks at rest for 200 steps, sealed and open, plane and not, 16 to 200
cells a side, sides up to 8 : 1, cells of 0.5 to 200 mm, gas of 1.2 to 45 kg/m3,
upright and at 10 and 30 degrees, with and without phase change. No step is short
of the tolerance. The largest speed is 7.2e-4 of `sqrt(g H)` (bar 1e-3) in the
176 whose surface stays two cells clear of the floor and the top. In 51 it meets
one of them, and there it is up to 4.2e-2, **MISSED**: that is the surface's
normal and not the pressure (section 10).

P2: eleven moving tanks, sealed, 24 to 96 cells wide, among them two that break
their surface and one at maxCo 0.5, 1 and 2: no step short of the tolerance, the
volume at the end within 6.1e-6 (bar 1e-5).

Speed against the version before, by turns: open tanks 0 to 1.2 % slower, sealed
ones 2.2 to 2.9 %. In the tank of K1 the mass over rest is within 4 % of what 9.8
tabulates (measured before this section), as far as two runs of such a tank
differ.

## 6. Time

### 6.1 The step

Leapfrog. With the fraction at `t_n` and the velocity half a step behind:

1. frame, step and the interface's potential at `t_n`;
2. kick by `(dt_old + dt)/2`: forces and viscosity;
3. projection: `U`, free of divergence, at the middle of the step to come;
4. the liquid is lent half a step's acceleration (3.4);
5. the fraction and the momentum move over `dt` with `U` (section 3);
6. what was lent comes back.

Position and velocity are staggered in time, so the wave's exchange of energy is
symplectic: no damping and a phase error of second order, at one pressure solve
a step. What the liquid carries along is of second order too since 4 and 6 were
added. Energy left, without gravity, in liquid of nitrogen's viscosity on 64
cells, after 1 s:

| maxCo | 2-D vortex, before | now | 3-D vortices, before | now |
|---|---|---|---|---|
| 2 | 0.8791 | 0.9949 | 0.8407 | 0.9595 |
| 1 | 0.9388 | 0.9986 | 0.8976 | 0.9597 |
| 0.5 | 0.9679 | 0.9994 | 0.9286 | 0.9589 |
| 0.25 | 0.9836 | 0.9996 | 0.9429 | 0.9583 |

The first is Taylor and Green's vortex, 1 m/s in a box of 1 m, whose exact decay
is 1e-5; what is left is the limiter's. The 3-D flow is not steady: it breaks up
into smaller eddies, and the 4 % is what the mesh takes from those.

A pair of vortices of 0.3 m/s under a surface keeps 80 % over 20 turnovers at
maxCo 2 (35 % before) and 72 % at 0.5 (52 %), and never has more than at the start,
the waves' energy counted. In a box that is set turning the energy is within
0.2 % of the exact one after the start and 3.2 to 3.5 % lower 20 turns later. No row of
W1 and W2 gains energy.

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
the centroid moves away from that of a step at maxCo 0.25 by 0.07, 0.15 and 0.28 %
of its excursion at 1, 1.5 and 2 (3.2 million cells; 0.10, 0.17 and 0.28 % before 3.4). The gain in wall time from 2
to 3 is small, because the substeps grow with the step: hence 2.

### 6.4 When a run has diverged

A velocity that is not finite, or above 340 m/s, the speed of sound in air,
stops the run with a message: an incompressible gas has no meaning beyond it.

## 7. Precision

Fields are f32. Times, poses, reductions and the step's length are f64. The
history's sums are 64-bit integers of the fraction times 2^24, so they do not
depend on the order of adding. Conjugate gradients in f32 stop
gaining at a point that depends on the mesh: the residual they carry along keeps
falling while the true one does not. With one density and a smooth solution on
128^3 the true residual, taken in f64, levels off at 1.04e-4 of the right-hand
side with an open top and 1.15e-4 in a sealed box (1.27e-4 and 1.39e-4 before
5.5), against a tolerance of 1e-4 and a bar of 1.05e-4: V0 shows the second as
MISSED. The exact solution rounded to f32 has 4e-5 there, so it is the summing of
`p`, not its storage, that costs most. With two fluids the row is met. In a run
every step starts from the true residual, so this does not add up over steps.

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
their part. What 3.4 and 4.2 keep over the transport lies in arrays the pressure
does not need until the next solve. Phase change adds 58 bytes a cell: 5 temperatures, 2 ages, the area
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
cells. Surface with none near it is new, `tau = 0`.

**An age at the start.** `initialAge` is the layer's age at `t = 0`, and the
temperatures the case states are those far from the surface. The cells start with
what such a layer has left: a column (9.3) the mean of `erf` over its depth, so
that the first step's flux is `k th / sqrt(pi a tau)`, and the whole cells beyond
it the means over their own depths.

**Eddies below the cell**, `renewal` `"smallEddy"` (default `"none"`). The
smallest eddies renew the surface fastest, and no mesh here carries them. Lamont
and Scott (AIChE J. 16 (1970) 513) give the transfer velocity they make,
`k_L = 0.4 (a/nu)^(1/2) (eps nu)^(1/4)`. A layer under a steady strain `b_t` has
`tau = 1/(2 b_t)` and passes `k_L = sqrt(a/(pi tau))`; the two are the same for

    b_t = 0.08 pi sqrt(eps/nu),   dtau/dt = 1 - 2 (b + b_t) tau

Both phases use the one age. `eps` is the dissipation below the cell,
`(C Delta)^2 |w|^3` with `w` the vorticity, `C = 0.17`,
`Delta = (hx hy hz)^(1/3)` (Mansour, Ferziger and Reynolds 1978: Smagorinsky's
form on the vorticity, equal to it in isotropic turbulence, zero in a potential
flow). `w` is taken in the first whole cell of liquid under the surface, on those
of its edges round which all four cells are liquid. Surface with no whole liquid
within three cells gets `b_t = 0`. A renewal can reach its balance within a step,
so the mean of `tau^(-1/2)` over it is integrated: with `y = sqrt(2 b tau)`,

    int dt/sqrt(tau) = sqrt(2/b) (ln((1 + y1)/(1 + y0)) + b dt)

The constant 0.4 is not settled. Measured values are quoted as 0.17 to 0.63
(Katul et al., Water Resour. Res. 54 (2018), on Tokoro et al. 2008 and Vachon et
al. 2010) and 0.419 +- 0.130 in the field (Zappa et al. 2007, as cited by Esters
et al. 2016); Wang et al. (J. Geophys. Res. Oceans 120 (2015)) find that it
depends on the Reynolds number. In a violent run the mass is proportional to it.
These are read from abstracts and citations, not from the papers in full.

### 9.5 The books

Evaporation lowers the level by about 1e-4 of the depth in the cases below, and
the flow's own errors are not small against that: the drift of the volume
(section 10) was 20 to 57 % of the evaporated volume in tanks at rest, and the
pressure solve, which counts such a step as converged, lifted the surface again.
So:

- a step has at least one iteration of the pressure. Below the tolerance most of
  the residual was rounding of the gas's pressure, whose level is free in a tank
  with walls all round: the pressure jumped by its whole range, and 6 of 60 sealed
  tanks at rest on 5 and 2 mm cells began to move, one until it diverged. 5.5
  mends the cause (at most 8e-5 m/s in the test's 30 now);
- after each step the liquid's volume is compared with what it should be (the
  start less what evaporated and what left), and the difference is taken from
  the surface cells in the next, in proportion to their area;
- the same for each phase's heat, in the shares of 9.3.

This makes the ledger close; **it is a correction, not a proof that the
transport is exact.** What it took back is measured in every run of the tests:
at most 2.9e-5 of the liquid's volume, and of the heat given 1e-4 to 4e-4 at
rest, 2e-3 to 9e-3 when sloshing (falling with the cell and the step). Of the
last, 72 to 98 % (default step) is what the bound of 9.1 cuts off, counted cell by cell (57 to 85 % at a
quarter of the step). The likely reason, not tested apart: in the middle of a substep a cell's dilatation takes heat out at the temperature of
the substep's start, which leaves a cell nearly empty hotter than its neighbours
until the next sweep puts it back. The bound cuts that off, and the books return
it to the columns at the surface, where it was lost.

Sums are 64-bit integers, 2^-28 K cells for what cells hold: 1e8 cells of 300 K
above saturation is about their limit.

### 9.6 What is left out

- **The vapour's volume.** Vapour is not put into the flow. The largest speed
  this neglects, `m''/rho_v`, is printed at the end. A sealed tank is thus held
  at constant pressure with its vapour drawn off: no pressure rise.
- **A mass that does not depend on the cell when the surface breaks.** Neither
  `renewal` gives one: 9.8.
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
| K3 b_t in a shear and in Taylor and Green's eddies, slopes 0 and 1/2, against the value by hand | 2 % | 0.24 % |
| K4 a layer 5 s old at the start, 5 s, three liquids, liquid and gas superheated, 50 to 10 mm | 2 % | 0.54 % |
| the same on 5 mm | 2 % | **2.7 % MISSED**, nitrogen's gas; the others at most 2.0 % |

The 2.7 % is not the start (0.3 % after half a second) but, as it grows with age and with smaller cells, a layer that gets thicker than the cell, here `2 sqrt(a tau)` = 7.6 mm: probably because the column's cells all
give the same share, which flattens their profile and draws too much from below. It
levels off near 5 % (10 s on 2.5 mm cells). It needs a layer older than about
`h^2/(4 a)`, 4 s for the gas on 5 mm cells and 70 s for liquid nitrogen.

At 30 degrees the 1.3 % is the area of the planes, 0.987 of the true one.

H5, the tank of 20.16's E6, 0.2 m wide, five periods, kg on 0.01 m of depth
(half space 1.805e-5):

| cells across | at rest | at resonance | ratio |
|---|---|---|---|
| 25 | 1.8053e-5 | 1.8730e-5 | 1.037 |
| 50 | 1.8059e-5 | 1.8882e-5 | 1.046 |
| 100 | 1.8085e-5 | 1.9166e-5 | 1.060 |
| 200 | 1.8205e-5 | 1.9734e-5 | 1.084 |

At rest within 0.85 % (bar 3 %); at resonance within 5.1 % of the finest (bar
10 %). The resonant mass still rises with the mesh, because finer cells carry
more strain; the ratio is not converged.

Speed, the column of V7 on an idle card: 1164 steps
a second without phase change, 969 with it and 965 with `smallEddy` at maxCo 0.4
(17 % fewer), 608, 516 and 514 at maxCo 2 (15 % fewer; bar 25 %).

What 3.3 and 3.4 added costs, without phase change, by turns on an idle card
against the program before them (medians of six pairs; the bar was 3 %):
400,000 cells 2.1 % at maxCo 0.4 and 1.8 % at 2; 3.2 million cells **3.6 % MISSED**
at 0.4, and 2.1 % at 2. With phase change the 400,000 cells run 2 to 5 % faster than
before.

### 9.8 What a violent run is worth

K1: a sealed tank of 1.2 x 0.8 x 0.8 m, half full, 2 K above saturation, rolling
4 degrees at 1.403 s and swayed by 30 mm at 1.1 s, 8 s. The surface breaks. Mass
over that at rest:

| cells along x | nitrogen, none | smallEddy | hydrogen, none | smallEddy |
|---|---|---|---|---|
| 24 | 1.44 | 6.61 | 1.27 | 6.94 |
| 48 | 1.92 | 9.03 | 1.72 | 8.86 |
| 96 | 3.12 | 12.7 | 3.01 | 12.1 |
| 144 | 4.52 | 16.4 | 4.33 | 15.1 |

The bar was 25 % between neighbours and 40 % over all: **MISSED**, with
`smallEddy` by 37, 40 and 29 % and by 147 % for nitrogen. It is less than with
`none` over all (33, 63 and 45 %; 214 %), and it is not convergence. What moves, from 24 to
144 cells, nitrogen, 4 to 8 s, with `smallEddy`:

- **The surface**, 1.66 to 3.22 of the flat one. Without surface tension nothing
  stops drops and bubbles from breaking down to the cell. The part of the surface
  with no whole cell of liquid under it, which gets no `b_t`, grows from 26 to
  34 %.
- **`eps`** under the surface, 5.7e-4 to 6.9e-3 m2/s3, 1.86 times in
  `eps^(1/4)`. The flow itself agrees (seen before 3.4 was added): the run on 96 cells, averaged onto 48,
  has the 48-cell run's `eps` (0.0010 under the surface), and averaged onto 24
  the 24-cell run's (0.0002). But the estimate from the cell's own scale is
  higher on every finer mesh, so these cells are not yet in the range of scales
  where it would be the same.

K2: with the wave of H5, which does not break and should have no eddies,
`smallEddy` evaporates 14.7, 21.2, 25.0 and 20.9 % more than `none` on 25 to 200
cells (bar 5 %): **MISSED**. The vorticity is the scheme's own, and the
transport of 3.4 does not remove it (15.7, 21.5, 23.1 and 17.9 % before; the
rest of this paragraph was measured then). It is largest
beside the cut cells, 1.2 to 3.2 1/s, falls over some 10 to 20 mm below them, and is
15 to 25 % lower at a quarter of the step; a true wave of this size has it
only in a layer of a fraction of a millimetre. Sampling a few cells deeper was not
tried: by these profiles it would help on coarse cells and little on 1 mm ones. In a linear flow
without vorticity the formula itself gives 1e-8 (K3).

**Hence `none` is the default**: it is the better of the two where the
surface holds together, and too low, by an unknown factor, where it breaks. `smallEddy` is a second estimate.
The two together say how much of an answer is the model.

H6, no bar: a tank of 20 x 15 x 12 m, 9 m deep, sealed, rolling 5 degrees at its
first period (3.956 s), ten periods, mass over a half space's at rest (8.38 kg):

| cells | none | smallEddy | surface over the flat one | wall time |
|---|---|---|---|---|
| 200 mm, 0.45 million | 1.34 | 9.34 | 1.04 | 1.4 s |
| 100 mm, 3.6 million | 1.25 | 8.17 | 1.06 | 20 s |
| 67 mm, 12 million | 1.32 | 8.61 | 1.09 | 115 to 116 s |

Here the surface hardly breaks, and `smallEddy` stays within 15 %. That is
no proof of its level: K2's vorticity is in it, and the constant of 9.4 is open by a
factor of two either way. **Not a boil-off rate.** In all six runs
the books close at the last step: the mass against the liquid's loss of volume
within 6.8e-4 (H4's bar 1e-3), the enthalpy within 5.0e-5 of the heat (bar 1e-4).
Before 5.5 four of them missed the first bar by up to 19 times and one the
second, for which no cause was known. Only the last step was read again, not how
the error scatters over the run.

**Where the energy goes.** The renewal could take `eps` not from the vorticity
but from the energy the scheme itself loses, if that settled. It was counted in
the tank of K1, nitrogen, `none`, 4 to 8 s, cell by cell and sweep by sweep,
before 3.4 and with it:

| cells along x | 24 | 48 | 96 | 144 | settles |
|---|---|---|---|---|---|
| all the liquid loses, W/kg, before | 0.363 | 0.406 | 0.422 | 0.430 | yes |
| now | 0.352 | 0.395 | 0.414 | 0.428 | yes |
| lost in the first 25 mm under the cut cells, W/kg, before | 0.22 | 0.42 | 0.40 | 0.42 | from 48 |
| now | 0.27 | 0.38 | 0.41 | 0.42 | from 48 |
| lost in a surface cell, mean of `eps^(1/4)`, W/kg, before | 0.29 | 0.37 | 0.50 | 0.59 | no |
| now | 0.30 | 0.36 | 0.50 | 0.60 | no |
| surface, of the flat one, cell by cell, before | 1.71 | 2.00 | 2.74 | 3.31 | no |
| now | 1.68 | 2.07 | 2.77 | 3.29 | no |
| of the liquid averaged onto 25 mm, before | | 1.75 | 1.81 | 1.76 | yes |
| now | | 1.79 | 1.82 | 1.74 | yes |
| of the liquid averaged onto 50 mm, before | 1.48 | 1.44 | 1.40 | 1.35 | nearly |
| now | 1.48 | 1.45 | 1.40 | 1.35 | nearly |

So the total settles, but the loss in the surface cells and the area do not, and
the area alone would miss K1's bar. **A renewal from the loss at the surface was
therefore not built.** The new transport changes this table little: in a tank as
violent as this the loss is of the breaking, not of the step. What is wanted is a
law that uses the numbers that settle: the area at a fixed length and the loss
of the liquid as a whole.

What would be tried next: that; surface tension, or a smallest drop, so that the
area can settle; and the source of the vorticity beside the cut cells.

## 10. Known limits

- No surface tension or turbulence. Phase change as in 9.6. Laminar walls: the
  boundary layer of water in a tank is thinner than a cell, so its friction and
  the damping it gives are not resolved. V2 loses 0.3 % over five periods where
  the laminar layers would take 1.0 %.
- The force of 4.1 is exact for a surface at rest but is not the gradient of a
  discrete energy, and the scheme damps next to nothing, so rounding and the
  solve's residual grow slowly into short waves on a tilted surface. V1 asks for
  200 steps. Over 90 s (some 3600 steps) in the 3-D tank of V1 the largest speed over
  `sqrt(g h)` is 1.6e-4 level, 1.8e-3 at 10 degrees, 7e-3 at 20 and 2.3e-2 at 30,
  and 3.9e-2 over 270 s at 30 degrees (1.7e-4, 2.3e-3, 8e-3, 2.6e-2 and 2.8e-2
  before 3.4). A smaller step or tolerance does not change it (tried before 3.4).
- Where a slanted surface meets the floor or the top, or comes within two cells of
  it, the cells beyond that wall are taken as copies of the last ones. The normal
  there is wrong, and so is the potential of 4.1: a tank tilted by 10 degrees
  keeps ripples of 1 to 4 % of `sqrt(g H)` at that edge (P1, 5.5). Older than 5.5
  and the same to four digits before it.
- Volume drifts by about 1e-8 a step in a tank at rest (2e-5 after 2000).
- A sheet or drop thinner than about two cells has no proper normal; it moves
  as pieces.
- Gas trapped between water and a wall is incompressible: the jets out of a
  closing gap reach tens of m/s, and the pressure of a wave's impact is not
  that of a cushion of real air.
- Boxes only: no baffles, pumps, curved walls.
- One GPU.
