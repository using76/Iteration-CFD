# ofgpu-ultrafast: what it computes

Two incompressible fluids in a tank that moves, on a uniform Cartesian mesh, all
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
ones 2.2 to 2.9 %. In the tank of K1 the mass over rest was within 4 % of what 9.8
tabulated then, as far as two runs of such a tank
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
- the motion's own limit, a fortieth of its shortest period (a harmonic of size 0
  has none) or half its table's spacing;
- 1.25 times the last one.

The Courant number is that of the step before, so a sudden jet can pass maxCo
for one step; the number of substeps comes from the velocity itself and keeps
the bound of 3.1 always.

The last two steps before a stop share what is left, so neither is much shorter than the ones before. A
write (`-write`) that falls less than a step before the end is the end's. Before that, `-write 0.333333` to 10 s
left a step of 1e-5 s, and `liquidMassRate` came out as 0.55 kg/s where its neighbours had 0.035. The layer law is
not the cause: the heat over the latent heat was 0.035 kg/s in that step too. The rate is what left
the liquid's volume, which is that and the change of what is owed. The latter was 5e-6 kg of 310 kg, below what an
f32 fraction resolves, over 1e-5 s: rounding is the same in every step, whatever its length.

### 6.3 Default

`maxCo 2`. V1, V2 and V3 pass at 2 and at 0.5, and V3 passes at 3 and 4 as well,
where other limits of 6.2 set most steps. On the collapsing column the path of
the centroid moves away from that of a step at maxCo 0.25 by 0.07, 0.15 and 0.28 %
of its excursion at 1, 1.5 and 2 (3.2 million cells; 0.10, 0.17 and 0.28 % before 3.4). The gain in wall time from 2
to 3 is small, because the substeps grow with the step: hence 2.

### 6.4 When a run has diverged

A velocity that is not finite, or above 340 m/s, the speed of sound in air,
stops the run with a message: an incompressible gas has no meaning beyond it.

### 6.5 The numerics' number

Every run says which program it is, `ofgpu-ultrafast 0.1.0 numerics 15`: on its first line, in `program.json` beside the history, in `map.md` beside the command that made it, in the last column of `map.csv`, and in the fast side's version in `verify.md`. The number goes up when an unchanged case gives other results.
Files without it are of an earlier program.

| numerics | since | what changed |
|---|---|---|
| 10 | UF-10 | breaking is judged by the energy of both fluids (9.4); the gas beside a slanted wall (12.2) |
| 11 | UF-11, 11b | traces of gas are no surface; the area shown in a round tank (12.2) |
| 12 | UF-12 | no wave breaks that is not steep (9.4) |
| 13 | UF-13, 13b | no cell gives more than it has (12.2); the steepness by the liquid's energy alone, and gas that leaves takes its motion along (9.4); a harmonic of size 0 does not bound the step (6.2) |
| 14 | UF-15 | with `mixing` in a tank that is no box, the wave's height at the wall is that of the tank's first mode (9.10, 12.4). Without `mixing`, and in a box, the bytes are those of 13 |
| 15 | UF-17 | in a closed tank a cell over full of liquid has no gas and not less than none, and a film without a whole cell behind it keeps its age when the pressure moves (14.7). Without `vof.gasSpace` the bytes are those of 14 |

Programs up to 12, and those of UF-13 before 13b, did not write it.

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

### 8.1 Where a run is

On stderr, in the form that the programs of `rust/` have (`rust/SPEC-LIT.md` 31.5):

    progress: 1200 steps, t = 0.6 of 2 s

The first line comes after 2 s of the time loop, then one in 2 s at most, and one at its end if any came before. The numbers are those of the last history row read, so nothing is asked of the card. How many steps
there will be is not known and not said. A run that is a part of more ends the line with which: `the fast solver`, `the finer cells`, `the accurate solver` of `verify`, with `check 1 of 2` before it in `map`; and in `map` itself `run 3 of 12`,
of those side by side the one that began first, counted among those this command has to solve (its last word is the line `[12/12]` on stdout). stdout is what it was.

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
Walls: no flux, a held temperature over half a cell, or a flux. A wall whose rule states
no `T` has no flux; `ofgpu-vof` holds it at the temperature it starts with (11.2).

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

**A diffusivity that changes in time.** Let it be `N(t) a` with `N >= 1`, the same at every depth (9.10). On the
clock `ds = N dt` the equation above is itself again, with `a` constant and the rate `b/N`, and so is its solution. Written in `t`:

    dtau/dt = N - 2 b tau,    flux = N k th_inf / sqrt(pi a tau)

`a tau` is a quarter of the square of the layer's thickness, whatever `N` made it. **So when `N` jumps the thickness and `tau` stay, and the
flux jumps by the ratio of the two `N`.** (Taking `sqrt(pi N a tau)` with `tau` the time gone by would be wrong: it gives a
layer that has grown for long without mixing the thickness of one that was mixed all along.) A half space at rest gives
`2 k th sqrt(s/(pi a))/L`, `s = int N dt`. In the device `N dt` stands where `dt` stood in the liquid's `e` of 9.3, in the growth of its
`tau` and in the conduction `P` of 9.5; `N` is 1 wherever `b` is not 0 (9.10), so the two never meet in a step. With `N = 1` every product is exact.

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

**No more than the liquid far below allows.** The law of 9.2 reads the column's mean
as `th_inf` times the mean of `erf`. In a wave the transport spreads the layer over
more cells than the column has; the column then looks as if the liquid far below
were warmer than any is, and gives too much. So its share is cut, if need be, to
what the cell furthest from saturation allows, of the column's and of those met on
the way into the phase, two at least and on to `erf(4)` of the layer. If a side, the
surface or a thirteenth cell comes first, nothing is cut. It also cured the miss of
K4 on 5 mm cells, 2.7 % before and 0.03 % now, whose cause was the same: all cells of
a column give the same share, which flattens their profile.

One step at rest often evaporates less than the last digit of `alpha`. The
liquid due is therefore a 64-bit integer (2^-50 of a cell) in each cell, taken
from `alpha` as far as `alpha` can show it; the rest waits. A cell without
liquid passes what it owes to the neighbour with most.

### 9.4 The age

The age comes from the point the surface was at one step before:
linear weights along the surface, and across it whatever surface lay within two
cells. Along the surface that is one cell, and where it meets a slanted wall its edge runs further in a step: such a cell beside the wall takes
the mean of whatever surface lies within two cells every way. Surface with none near it is new, `tau = 0`. Over the step it grows by the
law of 9.2 with `b = b_t`, the renewal by breaking below.

**The strain of the resolved flow is left out.** A wave strains its surface to and
fro and gives it back: for a piece stretched to `s` times its length at the start,
`s^2 tau` is the integral of `s^2 dt`, and the mass over that at rest is 1.001 to
1.012 in W3's waves (9.7). Until then `b = -n . grad u . n` was read in the first whole cell under the surface and gave
1.08 to 1.25 there, more on finer cells: its mean over the whole surface was
+0.04 1/s where it is 0. Whether that is an error of the reading or a drift in the
flow itself is not known. Where the surface breaks, `b_t` is far larger. **What is
lost:** a steady upwelling, as in filling or in the drift of a swirling wave, does
not thin the layer here.

**The line on the wall.** Until that was so the edge of a rolling surface was born new again and again, and its youth spread inwards with the ages'
interpolation. A ship's tank of hydrogen (a lying cylinder 8.8 m across and 22 m long, 0.7 full, 0.3 K above boiling, 5 degrees at 10 s, 60 s; 0.2703 kg at rest on every mesh), kg:

| cells | before | with the traces of 12.2 no surface | and no age lost at the line |
|---|---|---|---|
| 100 x 40 x 40 | 0.2822 | 0.2736 | 0.2720 |
| 160 x 64 x 64 | 0.2941 | 0.2776 | 0.2711 |
| 200 x 80 x 80 | 0.3007 | 0.2729 | 0.2711 |

On 160 cells the pieces within six cells of the wall were 23 to 31 s old in the median after 60 s, and are now as old as the rest. A roll this gentle, far from the
tank's own period, adds 0.3 to 0.6 %.

**An age at the start.** `initialAge` is the layer's age at `t = 0`, and the
temperatures the case states are those far from the surface. The cells start with
what such a layer has left: a column (9.3) the mean of `erf` over its depth, so
that the first step's flux is `k th / sqrt(pi a tau)`, and the whole cells beyond
it the means over their own depths.

**Breaking**, `renewal` `"breaking"` (the default) or `"none"`. Eddies too small for any
mesh here renew the surface fastest. Lamont and Scott (AIChE J. 16 (1970) 513)
give the transfer velocity they make, `k = 0.4 (a/nu)^(1/2) (eps nu)^(1/4)`, from
the energy `eps` that is lost under the surface. A layer under a steady strain
`b_t` has `tau = 1/(2 b_t)` and passes `k = sqrt(a/(pi tau))`; the two are the
same for

    b_t = 0.08 pi sqrt(eps/nu)

Which `eps`? The loss in the cells at the surface does not settle with the mesh,
that of the whole liquid does (9.8). And experiments say that not all of it
counts. From the fastest fall of the pressure after sloshing began, `k = q/(rho cp dT)`
per area of the tank's plan, `q = rho_v L uv`, `uv = (LU/p0)|dp/dt|`:

| experiment | motion | k, m/s |
|---|---|---|
| Arndt, LN2, cylinder of 0.145 m radius, 0.29 m deep, 0.78 of resonance, 10 mm | planar, does not break | 0.8e-4 to 1.7e-4 |
| Moran, LH2, sphere of 0.75 m radius, half full, 0.95 of resonance, 38.1 mm | chaotic | 2.1e-3, 3.5e-3 |
| Lacapere, LOX, cylinder of 0.095 m radius, 0.95 of resonance, 3 mm | chaotic | 1.4e-3 |

(T. Arndt, Sloshing of Cryogenic Liquids in a Cylindrical Tank under normal
Gravity Conditions, thesis, U. Bremen 2011, Cuvillier 2012, tables A.45 to A.51
and section 4.3.5, read; Moran, McNelis, Kudlac, Haberbusch and Santornino,
AIAA-94-3259 (1994) and Lacapere, Vieille and Legrand, 2nd EUCASS (2007), not
read by us, both as quoted there; Moran's report was read later, 9.9.) From a planar wave to a chaotic one `k` grows
10 to 30 times. By the law a planar one needs an `eps` of 1e-7 to 1e-6 m2/s3,
far less than the wave itself loses (6e-5 by Arndt's damping), a chaotic one 4e-3
to 6e-2, about what the liquid as a whole loses here. So the loss of a wave
that keeps its shape is not turbulence under the surface; that of breaking is:

    eps_t = max(0, eps_tank - r0 w1 E),   r0 = 0.03

`w1` is the first natural frequency along the longest horizontal side at the depth
of the start, `E` twice the kinetic energy, and `eps_tank` the loss of mechanical
energy: the work of the frame's forces, all of them, less the change of kinetic
energy. Both are of liquid and gas together, per kg of the liquid, and means with a memory of one
period `T1 = 2 pi/w1`. A wave that loses less than 3 % of its energy in a radian is
taken not to break. In runs of the tanks above `eps/(w1 E)` was about 0.01 planar
and 0.1 or more chaotic (but below 0.03 in the box that stands for Lacapere's tank, 9.8); `r0` lies between, and is not fitted to any gate (9.8 has
what 0.015 and 0.06 give). `eps_t` is 0 in the first period, before there is a mean,
and while the motion is too small for any wave to break, next.

**No wave breaks that is not steep.** The gas over a still liquid stirs itself where it is unevenly warm, and walls rub: small losses, but large against the energy of a liquid
that hardly moves. Test 869 of NASA's K-Site tank (hydrogen, shaken gently), its layer 32 s old, was told that it broke from 2.1 to 3.5 s, the liquid's centre moved by less than 3 mm: the layer was 3.7 s old then and passed three times the heat.
So `eps_t` is 0 up to a steepness that no wave breaks at. In records from lakes to the open sea Banner, Babanin and Young (J. Phys. Oceanogr. 30 (2000) 3145) found next to no dominant wave
breaking below `eps_p = H_p k_p/2 = 0.055`, `H_p = 4 sqrt(m0)`. (The paper was not to be had; the number and the definitions are as appendix A1 of arXiv:2101.11904 quotes them, which was read,
and the threshold itself is in the paper's abstract.) That is the least onset found: a regular wave holds up to `k a = 0.44 tanh(k d)`, Miche's limit. A standing wave of amplitude `a` has the energy
`rho g a^2/4` per area, the sea `rho g m0`; at the same energy `eps_p = k a`. Half of the onset, a quarter of its energy, is on the safe side, and `tanh(k d)` takes it to finite depth as Miche's limit does:

    k a <= 0.0275 tanh(k d):   2K <= g a^2/(4 d)

with `K` the kinetic energy of the liquid alone, per kg and in the same mean over a period as in the rule of `r0`, `d` the liquid's volume over its still surface and `k` from `w1^2 = g k tanh(k d)`. In units of `g/w1` the speed `sqrt(2K)` is then
`0.0138 tanh(k d)^1.5/sqrt(k d)`, 9.5e-3 in test 869, where 1e-3 stood before for a liquid at rest; both fluids had 1e-3 to 4.5e-3 there while it "broke". No constant was fitted to that test.

What it changes, worked out from the 378 histories behind the next table (some conditions by two builds): 228 broke, 225 of them break as before and at the same time. The three others had one short spell at 1.2 to 1.4 s,
while the roll was still growing, at `k a/tanh(k d)` of 0.011 to 0.020; they hold now, with 4 to 5 % less evaporated. Of 52 runs done again, 24 conditions picked by their order and those three, the other 49 gave the same bytes. The least at which any other broke is 0.038.

**The liquid's energy, not the gas's.** `K` in this bound was that of both fluids at first, and a gas far more unevenly warm than that of 869, one half of the tank at 40 K and the other at 24 K, passed it by itself
over a liquid that a sway of 1 mm hardly moved: it "broke" for 7 of 8 s, whichever half was the warm one (X7). `E` and the loss in the rule of `r0` stay those of both.
Of 56 histories done again, 28 of them of runs that break, 52 have the same bytes; in the other four, none of which breaks, a few steps close to the bound have the ratio 0 now, and nothing else differs.

**Near to breaking.** The rule is a threshold, and where a motion lies close to it the mass jumps three to six times with the
mesh, with nothing in the coarse run to show it. So the history has `breakingRatio = eps_tank/(r0 w1 E)`, 0 until there is a mean and below that steepness, and its largest value
is told at the end and in a map. How well does it warn? Rolls of a box (1.2 x 0.8 x 0.8 m; 36, 54 and 72 cells), a sphere (1 m; 32, 48, 64) and a lying cylinder with
round ends (1 m; 48, 72, 96), four fluids and pressures, 0.3 to 0.7 full, 1 to 7 degrees near resonance and some off it, 12 s, in three sets: A of 52 conditions, B of 22, C of 20.
Counted are the runs on the two coarser meshes that did not break; those that break on a finer one should be told.

| set | runs that held | of these break on a finer mesh, at a ratio of | bar 0.5: hits, misses, false alarms | 0.6 | 0.8 |
|---|---|---|---|---|---|
| A | 42 | 5, 0.65 to 0.96 | 5, 0, 22 | 5, 0, 20 | 2, 3, 7 |
| B | 19 | 3, 0.54 to 0.89 | 3, 0, 11 | 2, 1, 10 | 1, 2, 4 |
| C | 30 | 2, 0.60 and 0.66 | 2, 0, 24 | 1, 1, 19 | 0, 2, 7 |
| all | 91 | 10 | 10, 0, 57 | 8, 2, 49 | 3, 7, 18 |

**No bar parts the two.** Runs that hold on every mesh reach 0.99, and runs that go on to break lie as low as 0.54. The bar is therefore one that misses none, 0.5, and it cries
wolf 57 times out of 67. (With the bound on the steepness, worked out anew from the same histories; it was 58 of 68 before.) A alone would have allowed 0.6; B, which was to test that, had a miss at 0.54, so the bar was moved once, and C was run after it was fixed.
Where a run holds on all three meshes the mass of the finest is at most 7 % more than that of the coarsest. All ten that went on to break are boxes. The next mesh, with cells
1/1.5 the size, finds six of the ten: the others break only on the one after.

The kick at a step's start works half on the velocity `u` before it and half on
the one after, so the work is `dt/2` times the power of the forces at either end of
the step, each with the liquid as it lies then,

    sum (alpha (1 - rho2/rho1) u . g - (alpha + (1 - alpha) rho2/rho1) u . a)

with `g` the gravity the frame feels (gravity less the acceleration of its origin), `a` the
acceleration of its turning, and warm fluid the lighter by its expansion. The gas's own weight in `g` is left out: it is a pressure, and does no work but on what flows out at the top.

**The gas belongs in it.** The balance was once the liquid's alone. What the liquid gave the gas, as
motion and as the weight it displaces, then stood in it as lost, in proportion to the gas's density:
subcooled nitrogen in a gentle roll (0.6 full, 3 degrees at 1.0 s) lost 18, 25, 32, 45 and 57e-5 W/kg at
1.01, 1.5, 2, 3 and 4 bar, and from 3 bar on it "broke" for 3 to 6 steps. The mass that condenses had no part
in it: with none, the history of the loss is the same. With both fluids in the balance the loss at 3 bar is
7 to 30e-5 and falls with the mesh, and no gentle roll tried breaks, up to 10 bar.

**What leaves with its motion is not lost.** Through an open side gas goes in and out, and what goes out takes its kinetic energy along, `rho2/rho1` times its flux times `|u|^2/2`; what comes in brings that of its speed
through the side. Both belong to the power of a step's ends, at the open faces, the gas there being its share of the cell it leaves. A vent (14.6) takes from the whole gas alike, so of the gas's kinetic energy the share that went out.
Without this 0.3 full, rolled 3 degrees in 1 s for 10 s on 36 cells under an open top, "broke" for 0.15 s with a gas of 40 kg/m3 and for 8.2 s with 80; now for 0 and 2.0 s (X8). What stays with 80 is the mesh's own loss: with walls all round it breaks for 8.0 s, and on 54 cells
neither does. A tank without opening or vent has the same bytes. Of violent rolls (12 s, 36 cells, each four times with amplitudes 1.5e-5 apart) those with a vent, and those
under an open top that keep their liquid, have their mass within the scatter. **Where liquid spills it is not so, MISSED:** 0.5 full of nitrogen at 3 bar, 6 degrees at 1.25 s, 23 % of it spilt, evaporates 26 % more than before (scatter 2 to 9 %), and hydrogen, 0.7 full, 5 degrees at 1.025 s, 9 % spilt, 42 % more: the
gas that rushes in to take the liquid's place brings energy, for the side's pressure is held whatever the speed through it, and loses it in the tank, which counts as breaking.

The two powers are two
sums of whole numbers and the kinetic energy a third, in passes that a step makes
anyway. The way of the centroid gives another figure, 6 to 12 % more in K1's tank,
since the transport misplaces the liquid a little; in a tank at rest that way
counts the level's fall by evaporation as a loss.

Every column takes `b_t` in the law of 9.2:

    dtau/dt = 1 - 2 b_t tau

A renewal can reach its balance within a step, so the mean of `tau^(-1/2)` over it
is integrated: with `y = sqrt(2 b tau)`,

    int dt/sqrt(tau) = sqrt(2/b) (ln((1 + y1)/(1 + y0)) + b dt)

The cells' area grows with the mesh and `k` is per area of the plan. So the heat
of 9.3 is taken from the share `1 - s (1 - min(1, A_still/A_cells))` of the surface,
`s = eps_t/eps_tank`, `A_still` the level surface's area. Without breaking nothing
changes. Both phases use the one age: the gas's own turbulence is not in it.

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

**The heat the layer lacks.** Against liquid of `th_inf` right up to the surface
the layer lacks heat in proportion to `S = sum A sqrt(tau)`, and it lost it by
conduction, `sum A/(2 sqrt tau)` a second. Stretching makes none: it trades area for
depth. The cells' area grows without the layer growing thinner, for new surface
takes its neighbours' age whole. So after each step `S` is compared with all that was
ever conducted, `P`, and what is beyond comes off `sqrt(tau)` of the whole surface, by
one factor, in the next step; with `"none"` too. Being a step late, `S` can be above
`P` for a moment: S/P in 9.8. Holding `S` to its own last value and the
step's conduction was tried and is wrong: what the area's flicker takes never comes
back, and the waves of W3 gave 1.24 to 1.49.

Sums are 64-bit integers, 2^-28 K cells for what cells hold: 1e8 cells of 300 K
above saturation is about their limit.

### 9.6 What is left out

- **The vapour's volume**, without `vof.gasSpace` (14). Vapour is not put into the flow. The largest speed
  this neglects, `m''/rho_v`, is printed at the end. A sealed tank is thus held
  at constant pressure with its vapour drawn off: no pressure rise.
- **Turbulence that is not of breaking**, unless `mixing` is `"waves"` (9.10). A planar wave's measured `k`, a renewal
  every 4 to 17 s, is not in the model otherwise: over long gentle motion it gives too
  little. In the gas it is never there. Nor is a steady upwelling (9.4). Nor is there any renewal by breaking in the first natural period, and with
  `"none"` never: the mass is then far too low where the surface breaks, and grows
  with the mesh (9.8).
- **Liquid that spills.** The loss is per kg of what is in the tank. Liquid that
  leaves through an open side faster than the mean lowers that mean, which counts as
  a loss and may count as breaking, and so does what the gas that rushes in brings (9.4): what evaporates after the spill
  is too high rather than too low. A run in which liquid left says so.
- **Kinetics.** `Tanasawa` and `Schrage` are refused by name: `ofgpu-vof` has
  them. For nitrogen at 1 atm their resistance is far below the layer's.
- `T_sat` is one number: no change with depth, nor with pressure but in a closed tank (14).

### 9.7 Measured

Nitrogen 2 K above saturation (values of rust/SPEC-LIT.md 20.16), f32, default
maxCo. "Half space" is `2 k th sqrt(t/(pi a))/L`.

| gate | bar | largest |
|---|---|---|
| H1 level surface at 0, 0.1, 0.5, 0.9 of a cell, 50 to 5 mm, 2.6 s, against the half space | 2 % | 0.10 % |
| the same, 2 mm | 5 % | 0.14 % |
| spread over the four places | 1 % | 0.05 % |
| H1 tilted 10 and 30 degrees, 50 to 2 mm, 2-D and 3-D, by the true area | 3 % | 0.26 %, 1.4 % |
| H2 a column carried bodily, 5 to 20 mm, up to 30 mm and 20 mm/s | 3 % | 0.28 % |
| H2 a uniform temperature in a sloshing tank, K | 1e-5 | 2.4e-6 |
| H3 age under a steady and an oscillating renewal, slopes 0, 1/2, 1 | 2 % | 0.12 % |
| H4 mass against the liquid's volume; heat given against enthalpy | 1e-3; 1e-4 | 3.4e-4; 4.2e-5 (see 9.5) |
| wall held 1 K warmer, against the half space; wall with a flux | 1 % | 0.17 %; 2e-6 |
| X4 the liquid's loss of energy in K1's tank, 24 and 48 cells, against f64 sums over the faces | 5 % | 1.5 % |
| K4 a layer 5 s old at the start, 5 s, three liquids, liquid and gas superheated, 50 to 5 mm | 2 % | 0.54 % |

At 30 degrees the 1.4 % is the area of the planes, 0.987 of the true one.

W3, a standing wave that does not break: nitrogen, 0.2 m wide, 0.12 m deep, swayed at 0.8 of
its first frequency for 20 periods. Exact is the law of 9.2 followed on 400 pieces of
the surface, in the wave of the run's own centroid; mass over that at rest, bar 5 %:

| wave | exact | 25 cells | 50 | 100 |
|---|---|---|---|---|
| 5 mm (`k a` 0.08) | 1.001 | 0.997 | 0.994 | 0.988 |
| 20 mm (`k a` 0.31) | 1.012 | 0.998 | 0.992 | 0.988 |

At most 2.5 % off, and further off on finer cells. At rest within 0.12 % of the half
space.

H5, the tank of 20.16's E6, 0.2 m wide, five periods, kg on 0.01 m of depth
(half space 1.805e-5):

| cells across | at rest | at resonance | ratio | exact ratio, as in W3 |
|---|---|---|---|---|
| 25 | 1.8039e-5 | 1.8178e-5 | 1.008 | 1.028 |
| 50 | 1.8038e-5 | 1.8157e-5 | 1.007 | 1.029 |
| 100 | 1.8035e-5 | 1.8095e-5 | 1.003 | 1.030 |
| 200 | 1.8021e-5 | 1.7973e-5 | 0.997 | 1.030 |

At rest within 0.18 % (bar 3 %); at resonance within 1.2 % of the finest (bar 10 %)
and within 3.2 % of the exact ratio (bar 5 %), too low and slowly falling with the
cell. With the resolved strain it had been 1.04 to 1.08, rising with the mesh. K2:
`"breaking"` gives the same to every digit, for this wave does not break (bar 5 %).

Speed with phase change, against 4087b3c, before `"breaking"` and the budget of 9.5,
by turns, best of five each, while another program used the card (bar 5 %):

| cells | maxCo | none, slower by | breaking, slower by |
|---|---|---|---|
| 393,000 | 0.4 | 3.6 % | 3.7 % |
| 393,000 | 2 | 1.0 % | 0.8 % |
| 3.1 million | 0.4 | 2.3 % | 2.4 % |
| 3.1 million | 2 | 1.5 % | 1.7 % |

What phase change itself costs was measured before that on an idle card, 400,000
cells: 17 % fewer steps a second at maxCo 0.4 and 15 % at 2 (bar 25 %).

What 3.3 and 3.4 added costs, without phase change, by turns on an idle card
against the program before them (medians of six pairs; the bar was 3 %):
400,000 cells 2.1 % at maxCo 0.4 and 1.8 % at 2; 3.2 million cells **3.6 % MISSED**
at 0.4, and 2.1 % at 2. With phase change the 400,000 cells run 2 to 5 % faster than
before.

### 9.8 What a violent run is worth

K1: a sealed tank of 1.2 x 0.8 x 0.8 m, half full, 2 K above saturation, rolling
4 degrees at 1.403 s and swayed by 30 mm at 1.1 s, 8 s. The surface breaks. Mass
over that at rest:

| cells along x | nitrogen, none | breaking | hydrogen, none | breaking |
|---|---|---|---|---|
| 24 | 1.38 | 18.9 | 1.39 | 17.8 |
| 48 | 1.59 | 20.2 | 1.59 | 19.2 |
| 96 | 2.06 | 22.0 | 2.02 | 20.3 |
| 144 | 2.50 | 23.7 | 2.52 | 21.8 |

With `"breaking"` neighbours lie within 9 % (bar 25 %) and all within 25 and 22 %
(bar 40 %); the mass still rises with the mesh, because the cells' area does (1.50
to 2.75 of the flat one) and its share `1 - s` is not scaled. With `"none"` the mass
is some 10 times lower and still grows with the mesh. The surface breaks for 4.4 to
4.7 of the 8 s, and 71 to 73 % of the loss is taken for breaking.

S/P of 9.5, bar 1.10: met at the end of every run and, at its largest after the first
second, in K1 with `"breaking"` (1.10) and in X3 (1.02). **MISSED** at its largest in K1
with `"none"` (1.13 to 1.17) and with `"breaking"` in hydrogen on 144 cells (1.11), in X1 (1.13, 1.13, 1.17) and in X2 on 72 cells (1.11): the limit is a
step late.

Against the experiments of 9.4, as boxes (sway along x; `k` the mean while the
surface breaks, or if it never does after the first period; "law" is Lamont and Scott's
with the whole loss and with that by breaking):

| | cells | k, m/s | law, all | law, breaking | breaks | bar for k |
|---|---|---|---|---|---|---|
| X1 Moran, 1.18 m, 0.60 deep, 24 s | 24 | 3.1e-3 | 3.9e-3 | 2.7e-3 | 4.4 s | 1.5e-3 to 5e-3 |
| | 48 | 3.7e-3 | 4.0e-3 | 3.0e-3 | 4.4 s | |
| | 72 | 3.2e-3 | 3.9e-3 | 2.5e-3 | 5.0 s | |
| X2 Lacapere, 0.162 m, 0.36 deep, 10 s | 24 | 1.0e-4 | 9.0e-4 | 0 | never | 0.7e-3 to 2.8e-3, **MISSED** |
| | 48 | 1.1e-4 | 8.6e-4 | 0 | never | **MISSED** |
| | 72 | 1.2e-4 | 8.8e-4 | 0 | never | **MISSED** |
| X3 Arndt, 0.247 m, 0.29 deep, 14.4 s | 24 | 0.8e-4 | 7.4e-4 | 0 | never | at most 3.4e-4 |
| | 48 | 0.8e-4 | 7.8e-4 | 0 | never | |
| | 72 | 0.8e-4 | 7.8e-4 | 0 | never | |

X1 is a box that stands for that tank; the tank itself, with the pressure as measured, is in 9.9. X1's meshes lie within 19 % (bar 25 %) in `k`, and it breaks for 4.4 to 5.0 s on all three. The motion
is chaotic: with the liquid's balance alone (9.4) it broke for 4.4, 7.7 and 8.8 s, the meshes 5 % apart,
and an earlier build gave 8.9, 10.4 and 11.0 s and 30 %. X3's `k` is that of conduction
into still liquid, at or below the least measured. X2 is
what `r0` takes away: with the whole loss the law gives 9e-4, within the bar, but
the motion loses less than 3 % of its energy a radian and is taken for a wave that holds.
What else `r0` would give, from runs with the liquid's balance alone, before 9.4 counted the gas:

| r0 | K1 nitrogen, 24, 48, 96 | X1, k | X2, k | X3 |
|---|---|---|---|---|
| 0.015 | 20.0, 20.7, 21.6 | 2.9e-3, 3.0e-3, 3.2e-3 | 2.4e-4, 4.8e-4, 7.3e-4, breaking 0.3 to 0.4 of 10 s | does not break |
| **0.03** | 19.1, 20.5, 22.2 | 3.1e-3, 3.2e-3, 3.1e-3 | 1.0e-4, 1.1e-4, 1.2e-4, never | does not break |
| 0.06 | 17.1, 19.0, 22.3 | 2.3e-3, 4.0e-3, 3.6e-3, breaking 1 to 2 of 24 s | as 0.03 | does not break |

`r0` was set before these runs; to choose it by them would leave nothing to test it with.

X6: a sealed sphere of hydrogen, 1 m, its gas at 24.2 K on one side and 24 K on the other, swayed by 1 mm for 8 s, does not break and its layer grows old; by the bound of 1e-3 it broke for 7 s.
X7: the same with one half of the gas at 40 K, at x-, x+ and y-: it does not break; by the energy of both fluids it broke for 7 s.

X8: the rolls of 3 degrees at 1 s below, 10 s under an open top with a gas of 12.7, 40 and 80 kg/m3 (bar: 0 s): five of six do not break, **0.3 full with 80 kg/m3 does, for 2.0 s, MISSED** (9.4).

X5: three gentle rolls of a box of 1.2 x 0.8 x 0.8 m, with a gas of 1.15, 4.6, 12.7 and 40 kg/m3, do not break
(bar: 0 s). With the liquid's balance alone six of the twelve did.

What counting the gas changed, on 36 x 24 x 24 cells over 12 s. Of 20 rolls the 17 gentle ones have the
mass of `"none"` to every digit, where three had 5 to 6 % too much. The ones that break, 11 runs each with the
amplitude changed by up to 5e-5 of itself:

| roll, pressure | first breaks, before and now | mass, before | now | scatter |
|---|---|---|---|---|
| 5 degrees at 2.2 s, 3 bar | 3.65, 3.95 s | 0.793 | 0.701 | 1.0 % |
| 5 degrees at 2.2 s, 1 bar | 3.61, 3.67 s | 0.150 | 0.141 | 7 to 12 % |
| 2 degrees at 1.55 s, 1 bar | 10.65, 10.86 s | 0.0487 | 0.0466 | 5 to 6 % |

At 3 bar 12 % less is not scatter: about 1.5e-3 W/kg went to the gas and had been taken for breaking. The
bars set for it, the same first step and the same mass to 1 %, are **MISSED**.

**`"breaking"` is the default.** Where nothing breaks it gives the same as `"none"`, and
where the surface breaks it is much the better of the two. It is worth about a factor
of two on chaotic waves, and is too low, by 12 to 14 times in X2, for a surface that breaks
weakly. Without gravity or a viscosity of the liquid the default is `"none"`, and the
run says so.

What the comparison does not show: the experiments condense vapour on a colder
liquid, whose layer is stable, and evaporation cools the surface, which is not; boxes
stand for a sphere and cylinders; the measured `k` is that of the pressure's steepest
fall.

H6, no bar on the mass: a tank of 20 x 15 x 12 m, 9 m deep, sealed, rolling 5 degrees
at its first period (3.956 s), ten periods, mass over a half space's at rest (8.38 kg):

| cells | mass | surface over the flat one |
|---|---|---|
| 200 mm, 0.45 million | 1.06 | 1.04 |
| 100 mm, 3.6 million | 1.09 | 1.06 |
| 67 mm, 12 million | 1.13 | 1.09 |

The motion is not taken to break on any mesh, so `"breaking"` and `"none"` give the
same. With the resolved strain it had been 1.34, 1.25 and 1.32. **Not a boil-off
rate**: what such a wave's own weak turbulence adds is not in the model. The enthalpy is within
1.7e-5 of the heat (bar 1e-4). The mass against the liquid's loss of volume is, at the last step, 6.3e-4
and 5.6e-4 on 200 and 100 mm and 1.36e-3 on 67 mm (H4's bar 1e-3): **MISSED**. This is a draw from a scatter:
the books of one step are mended in the next, so a step's own drift, some 1e-8 of a
volume of which only 4e-6 evaporates, always stands in them. Over all steps after the first period
the median is 6e-4 to 1e-3, nine tenths are below 2.3e-3 to 3.8e-3, and the mean with
its sign is 1e-4 to 4e-4 of the end's mass: nothing adds up.

**Where the energy goes.** The ground of 9.4: the energy the scheme itself loses was counted in
the tank of K1, nitrogen, `none`, 4 to 8 s, cell by cell and sweep by sweep,
before 3.4 and with it (the liquid's own energy, without the gas):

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
the area alone would miss K1's bar. Hence a renewal from the total, and an area at
rest. The new transport changes this table little: in a tank as violent as this the
loss is of the breaking, not of the step.

What would be tried next: surface tension, or a smallest drop, so that the area can
settle; an experiment to set `r0` by, between X1 and X2.

### 9.9 Two published experiments

Case files, read-off curves and what the reports leave open: `experiments/`; run by `tests/experiments.rs`. No constant was changed for them, and what was chosen where a report
is silent was written down before the first run; one choice, the growth of the sway in B, was made anew after it. A's nine readings and its bars are of numerics 15, which moved them by 0.1 psi and a point at most but for 887; the rest is of 13, but for the table of choices (12). Bars were set beforehand.

**A. Hydrogen, pressed up, shut and shaken** (Moran, McNelis, Kudlac, Haberbusch and Satornino, NASA TM-106625, 1994, read; the paper of X1, now with its own tank): a near-sphere of 1.76 m3 with aluminium walls.
These are the nine tests of its Table I pressed to 35 or 36 psia with cold hydrogen, 71 to 111 R as it enters; the others with hydrogen, warm gas or 20 psia, were not run.
The liquid boils at 15 psia, cold hydrogen gas presses it up to 36, the valve is shut and the tank is swayed by 0.5 in at 0.95 Hz or 1.5 in at 0.74 Hz.
"Collapse" is the share of the pressing up that is lost again, at most. 48 cells across, 40 to 380 s of computing each. Solver, then measured:

| reading | inch | gas, % | lowest, psia | collapse, % | steepest fall, psi/s |
|---|---|---|---|---|---|
| 877 | 0.5 | 13 | 27.3, 22.1 | 41, 65 | 0.08, 1.11 |
| 869 | 0.5 | 33 | 33.9, 29.5 | 8, 29 | 0.02, 0.11 |
| 886 | 0.5 | 51 | 35.1, 31.2 | 3, 21 | 0.01, 0.08 |
| 892 | 1.5 | 13 | 16.3, 18.9 | 95, 80 | 1.60, 1.04 |
| 878 | 1.5 | 15 | 15.5, 18.1 | 96, 83 | 1.79, 1.57 |
| 893 | 1.5 | 31 | 16.4, 18.2 | 93, 83 | 1.82, 2.49 |
| 870 | 1.5 | 36 | 16.2, 18.0 | 93, 84 | 1.71, 2.55 |
| 895 | 1.5 | 51 | 17.2, 19.4 | 88, 77 | 0.96, 0.48 |
| 887 | 1.5 | 54 | 17.3 (21.5), 19.4 | 88 (68), 78 | 0.91 (0.86), 0.34 |

| bar | came out |
|---|---|
| A1: 870, lowest pressure within 2 psi; steepest fall within a factor of 2 | 1.8; 1.5 |
| A2: 869, 100 and 250 s after the valve closed, within 1.5 psi | 2.7 and 3.9, **MISSED** |
| A2: 869, steepest fall within a factor of 2 | 6.7, **MISSED** |
| A3: collapse within 20 points in seven of nine | seven (877 is 24 off, 869 is 21) |
| A3: with like gas every 1.5 in falls further than every 0.5 in | yes |
| A4: 32, 48 and 64 cells within 10 points | 870: 93, 93, 92; 869: 11, 8, 6 |

*Violent shaking is right to 9 to 15 points, on the high side in all six, gentle shaking falls far too little.* 887 depends on when the surface first breaks, and that moment is chance: 97 s here, 134 s with numerics 13 and 14 (68 %, the brackets), 110 s with 12 (86 %). That it is on the high side like the others now says nothing.

Where the energy of the gas goes, kJ since the valve closed; what the vapour brings (less than 0: it condenses), what goes to the surface by conduction, what the walls give, the work being below 0.5:

| | gas's energy | vapour | to the surface | walls |
|---|---|---|---|---|
| 869, 10 s | -0.9 | -0.6 | -0.2 | -0.1 |
| 869, 100 s | -6.4 | -4.1 | -1.6 | -0.7 |
| 869, 250 s | -9.7 | -7.3 | -3.5 | +1.0 |
| 870, 10 s | -15.4 | -5.2 | -9.3 | -1.0 |
| 870, 20 s | -82.6 | -20.7 | -59.0 | -3.2 |
| 870, 50 s | -126.0 | -28.4 | -92.7 | -5.2 |
| 870, 150 s | -132.9 | -23.7 | -106.2 | -3.4 |

In 869 the measured fall needs some 35 kJ in 250 s: about 25 kJ, 100 W, leave the real tank's gas on a way that is not here. None of the choices makes up for it (869 at 250 s, measured 29.95; 870's lowest, measured 18.0; psia):

| choice (numerics 12) | 869 | 870 |
|---|---|---|
| as run | 33.9 | 16.2 |
| layer of age 0; three times as old | 33.2; 34.2 | 16.1; 16.2 |
| wall of 300; 3000 J/(m2 K), against 1000 | 35.1; 33.2 | 16.0; 16.8 |
| no heat from outside, against 45 W/m2 | 32.7 | 15.9 |
| wall at one temperature at the start, that of the gas low in the tank | 33.5 | 16.4 |
| wall as the gas beside it, height by height (a build for this trial alone) | 33.3 | |
| growth of the sway 30 s, against 10 | 33.9 | 16.2 |
| a sphere, against the tank's own shape | 33.8 | 16.2 |
| `maxCo` 1 | 34.0 | 16.2 |
| `renewal` none | 33.9 | 24.0 |

The last row is what breaking is worth: without it 870 loses 55 %, not 92. What 869 lacks is mostly what 9.6 names, the turbulence of a wave that does not break: with the law of 9.10 it ends at 30.8 psia, and 877 and 886 fall within 20 points too. All of 9.9 is without it, for it is off unless asked for.
What is left may be pipes, lid and probes that lead heat past the gas. That was not tested.

**B. Water in a lying cylinder** (Kirar, Ruffini and others, Computers and Fluids 324 (2027) 107351, CC BY 4.0; the measurements are Martin's at UPM), 438 mm across, 500 mm long, swayed across by 10 mm. Sideways force over the liquid's mass times the largest acceleration, rms from the sixth period on; 72 cells across.

*How the sway grows.* The report gives no figures for it. Its Fig. 2 draws three periods of 1 s, but the peaks lie on `A (1 - exp(-0.3 t))` to three figures: a sketch and not a record. Two periods were chosen before the first run, and gave seven of twelve within the bars.
But with them the force of the first six periods, which is not judged, is too large in all twelve, by 16 to 122 %: the measured curves refute that choice themselves. **So the growth was chosen anew, after the first result was known,** by those six periods alone: the rms of the difference over the measured rms, the mean of the twelve,
is 1.06 with two periods, 0.64 with 3 s, 0.55 with 4 s, 0.59 with 5 s and 0.60 with six periods (on 48 cells 0.57 with 3.5 s, 0.54 with 4 s, 0.56 with 4.5 s). The best is one time in seconds and not one number of periods. It is 4 s for all twelve, and what is judged is the part that had no say in it.

| Hz | full, % | measured | off by, %, with 4 s | bar | `breakingRatio`, mean and largest | off by with two periods, not judged | the same, the first six periods |
|---|---|---|---|---|---|---|---|
| 0.8 | 25 | 1.057 | +17 | 10, **MISSED** | 0.11, 0.16 | +45 | +46 |
| 0.8 | 50 | 0.939 | +6 | 10 | 0.01, 0.02 | +16 | +32 |
| 0.8 | 75 | 0.770 | +8 | 10 | 0.00, 0.00 | +9 | +16 |
| 1.2 | 25 | 3.417 | +6 | 20 | 0.80, 1.04 | +4 | +25 |
| 1.2 | 50 | 3.070 | +9 | 20 | 2.85, 3.43 | +10 | +22 |
| 1.2 | 75 | 1.221 | +17 | 20 | 0.52, 0.86 | +15 | +38 |
| 1.6 | 25 | 0.345 | +5 | 10 | 0.29, 0.32 | +21 | +61 |
| 1.6 | 50 | 0.250 | +3 | 10 | 0.11, 0.15 | +50 | +76 |
| 1.6 | 75 | 0.217 | +16 | 10, **MISSED** | 0.70, 1.25 | +14 | +36 |
| 2.4 | 25 | 0.028 | -2 | 20 | 1.01, 1.30 | +1 | +84 |
| 2.4 | 50 | 0.164 | -19 | 20 | 0.57, 0.87 | -13 | +69 |
| 2.4 | 75 | 0.299 | +11 | 20 | 2.64, 3.80 | +13 | +122 |

**Ten of twelve are met with 4 s.** Half full, on 48, 72 and 96 cells: +6, +6, +6 % at 0.8 Hz; +9, +10, +11 at 1.2; +3, +3, +3 at 1.6; -17, -19, -20 at 2.4.
With two periods a free wave beats with the sway, and next to nothing here damps it (10): at 1.6 Hz, half full, the force swings by 49 % of its mean from the sixth period on (standard deviation of the amplitude, period by period), measured 4, with 4 s 11; at 25 % 24, 7 and 0.1; at 0.8 Hz and 25 % 7, 0.6 and 1. So most of what was off there was the start.
At 1.6 Hz and 75 % it is not: the force still swings by 17 %, measured 8.
What is left at 0.8 Hz does not beat: a steady force 9 to 15 % too large in its amplitude on all three fillings. Its cause was not found.

The report's own measure, its equation 7, is the rms of the difference over the whole signal divided by the measured range. Beside it the medians of the report's seven codes, read off its Fig. 17. With one shift of the clock for each case, always the same way, the solver being late, it is much smaller. **That shift is free**, fitted to the curve it is judged by, and where it comes from was not looked into: of the two columns the first is the comparison.

| Hz | full, % | with 4 s | with the shift | shift, s | median of seven codes |
|---|---|---|---|---|---|
| 0.8 | 25 | 0.13 | 0.10 | 0.04 | 0.045 |
| 0.8 | 50 | 0.10 | 0.07 | 0.04 | 0.050 |
| 0.8 | 75 | 0.14 | 0.05 | 0.09 | 0.060 |
| 1.2 | 25 | 0.14 | 0.05 | 0.06 | 0.065 |
| 1.2 | 50 | 0.24 | 0.06 | 0.09 | 0.205 |
| 1.2 | 75 | 0.22 | 0.13 | 0.08 | 0.080 |
| 1.6 | 25 | 0.10 | 0.05 | 0.03 | 0.045 |
| 1.6 | 50 | 0.13 | 0.10 | 0.03 | 0.040 |
| 1.6 | 75 | 0.14 | 0.09 | 0.04 | 0.070 |
| 2.4 | 25 | 0.10 | 0.08 | 0.03 | 0.130 |
| 2.4 | 50 | 0.11 | 0.09 | 0.02 | 0.130 |
| 2.4 | 75 | 0.22 | 0.07 | 0.04 | 0.090 |

As they stand the solver's figures are larger than the codes' median in ten of twelve, up to 3.3 times it. The surface is taken to break where the ratio passes 1.

### 9.10 Waves that mix without breaking

`vof.phaseChange.mixing` `"waves"`, off unless asked for. Under a wave that keeps its shape a weak turbulence still mixes the layer. Ludwig, Dreyer and
Hopfinger (Int. J. Heat Mass Transfer 66 (2013) 223) put it into one number, the layer's diffusivity over the molecular one:

    N = (Re/Re_c)^0.69 Pr^(1/3),    Re = omega b^2/nu,    Re_c = 4.0e3 +- 20 %

with `b` the wave's amplitude at the wall, from nine measurements of the literature. **Their paper was not read**, only four that quote it. A poster of Wang, Hughes and
Webley (CERN, Indico event 1296489, contribution 455) writes `Re` as above, and names 869 and 870 of 9.9 as two of the nine. arXiv:2508.21802 (17, 18) and arXiv:2310.11399 (16) write, for a cylinder of radius `R`,
`(b/R)^2 (g R^3)^(1/2)/nu` times the root of 1.8 or 1.841 and the frequency over the first natural one: the same number wherever the liquid is deep, for there
`w1^2 = 1.841 g/R`. So does arXiv:2212.12246 (7), but the numbers of its Table 2 follow only with `b/R` to the first power. `omega b^2/nu` is taken.

`N` is a factor on `a` in the liquid's layer and between the liquid's cells, 9.2 with `N(t)`. It is 1 where the law gives less, and 1 in every step in which the surface breaks:
there 9.4 renews it, and nothing is counted twice. At a wall the liquid's layer stays as it was (16.1), and so does the gas's side everywhere.

**What the run knows of the wave.** `b` comes from the energy, `b^2 = 4 q d K/g`: `q` the square of the first mode's height at the wall over its mean on the surface (12.4; 2 for the cosine along a box, and then this is the relation 9.4 bounds the steepness with), `K` the liquid's kinetic energy per kg in the mean
over a period, `d` its volume over its still surface. It needs no search for a crest and no pass over the mesh. The frequency is `w1`, not the motion's. Every run has a `w1`,
also one in a sea, from a table or left to itself; and the energy wants it so. A wave driven at `W` has the kinetic energy `(W/w1)^2` of one of the same height at `w1`, so `w1 b^2` out of `K` is
`W/w1` times the true `W b^2`; with `W` in place of `w1` it would be the square of that. In a box of 1 m, 0.4 m deep, nitrogen, `N` against the law with the true height and frequency:

| wave | cells across | height at the wall | N | the law's |
|---|---|---|---|---|
| left to itself | 25, 50, 100 | 24 mm | 3.29, 3.35, 3.41 | 3.30, 3.36, 3.42 |
| driven at 0.8 `w1` | 50 | 21 mm | 2.48 | 2.43 |
| driven at 1.25 `w1` | 50 | 21 mm | 3.67 | 3.26 |

(The driven ones carry a free wave with them, so they are not off by the full `0.8^0.69` and `1.25^0.69`.) The mass is that of `N(t)` in the half space's formula of 9.2 to 1 %, and within 0.5 % on the three meshes.

*Where this is off.*
- **Another wave than the first.** `q` is that of the first mode, whatever moves. In a round tank it is found with it (12.4), and `N` against the law with the height measured at the wall, a free wave of 24 mm, is 3.42 against 3.46 in an upright cylinder (1 m across, 32 cells) and 2.79 against
  2.70 in a lying one along its axis (48 cells). Before, `q` was 2 in every tank: 2.70 in the first, 22 % low, and 2.73 in the second.
- **A slow roll, far below `w1`: too low** by `(W/w1)^0.69`, 0.5 for 10 s in a tank of 4 s.
- **Any motion of the liquid counts as a wave**: a swirl, which has two of them, or a current. The mean over a period begins at 0, and so does what waves mix.
- **All of the liquid is mixed alike**, for its cells conduct `N` times as well too: the turbulence of a wave fades with depth, and once the layer is as deep as a wave's motion reaches this mixes too much. The law itself is for the first stage of the shaking.
- **The step into breaking.** `N` is as high as it gets just before the surface is found to break and 1 the step after. In 870, 887 and 893 the heat through the surface falls to a fiftieth then, and in the first and the last is back within 0.5 s, when the renewal of 9.4 has made the layer thin; 887 goes in and out of breaking at first and takes longer.
- `Re_c` is known to 20 %, which is 15 % of `N`.

**What it gives** (numerics 14; "without" is `"none"`, the default). The still layer whose `N` is given by hand and jumps from 1 to 8 or 50 and back is within 1.4 % of the exact flux and 0.4 % of the exact heat on 5, 10, 20 and 50 mm cells (bar 2 %). A
liquid mixed at a constant `N` evaporates what one with `N` times the conductivity does to 1.4e-6, in a box and a sphere, shut or not. W3's waves are too low to mix anything, and give the same to every digit. S/P (9.5), with `P` on the layer's clock, is at most 1.02 in X3.

*K-Site* (9.9), 48 cells across. **869 and 870 are among the nine points the law was made from. They cannot test it, only show whether it is used rightly here.** The others are not named by those who quote it. Collapse, % of the pressing up that is lost again (in brackets with `b^2 = 8 d K/g`, as it was before the height of 12.4; numerics 15, which moved the first seven rows by a point at most):

| reading | inch | gas, % | without | with | measured | steepest fall, psi/s: without, with, measured | N, mean of time |
|---|---|---|---|---|---|---|---|
| 877 | 0.5 | 13 | 41 | 70 (68) | 65 | 0.08, 0.43 (0.39), 1.11 | 21.9 (18.5) |
| **869** | 0.5 | 33 | 8 | 23 (20) | 29 | 0.02, 0.08 (0.06), 0.11 | 8.5 (6.9) |
| 886 | 0.5 | 51 | 3 | 11 (10) | 21 | 0.01, 0.04, 0.08 | 6.1 (4.7) |
| 892 | 1.5 | 13 | 95 | 95 | 80 | 1.60, 1.53 (1.54), 1.04 | 1.2 |
| 878 | 1.5 | 15 | 96 | 96 | 83 | 1.79, 1.70, 1.57 | 1.2 |
| 893 | 1.5 | 31 | 93 | 93 | 83 | 1.82, 1.71 (1.62), 2.49 | 1.6 (1.5) |
| **870** | 1.5 | 36 | 93 | 93 | 84 | 1.71, 1.58 (1.48), 2.55 | 1.9 (1.7) |
| 895 | 1.5 | 51 | 88 | 89 | 77 | 0.96, 0.87 (0.83; numerics 14: 0.71), 0.48 | 41 (31.7; 14: 51) |
| 887 | 1.5 | 54 | 88 (14: 68) | 81 (79; 14: 66) | 78 | 0.91, 0.38 (0.67; 14: 0.63), 0.34 | 60.6 (46.8; 14: 67.4) |

| bar | came out |
|---|---|
| 869 on 32, 48 and 64 cells: collapse within 5 points | 25.9, 22.9 and 20.2: 5.7 apart, **MISSED** (numerics 14 25.5, 22.6 and 20.0: 5.5; before 12.4 23.4, 20.5 and 18.0: 5.5; without mixing 5.0) |
| 869: mean `N` between 5.7 and 9.7 | 8.5 (6.9 before) |
| 869: at 100 and 250 s within 1.5 psi; steepest fall within a factor of 2 | 32.27 and 30.82 psia against 31.71 and 29.95: 0.6 and 0.9 off; a factor of 1.5 (before: 0.9 and 1.3 off, 1.7) |
| 877 and 886: collapse within 20 points | 5.0 and 9.5 off (2.6 and 11.3 before); the steepest fall of 877, for which no bar was set, is 0.43 psi/s against 1.11 |
| the six at 1.5 in: none further off than without by more than 3 points | 895 is 1.0 further off, 887 6.4 nearer, the others at most 0.1 further off (numerics 14: 887 1.3 further off) |

*Gentle shaking comes much nearer: a little further than measured in 877, three quarters as far in 869, half as far in 886. The violent runs are as they were.* In 887 the surface breaks late, and when is chance: with mixing after 135 s before 12.4's height, 149 with numerics 14 and 132 now; without it after 134 and now 97 s. So its fall is cut short by the run's end or not, and the share it loses says little. Until it breaks it is lower with mixing: after 90 s 26.0 psia against 32.3 without.
The spread over the meshes is not the layer's (looked into before 12.4's height): on 32, 48 and 64 cells the surface gives the liquid 51.9, 51.8 and 50.2 kJ in 250 s. It is the gas that ends 1.15 K colder on the coarsest than on the finest, some 6.5 kJ by its mass and temperature.
Of these 2.4 went from the gas to the surface by conduction (7.7, 5.8 and 5.3 kJ, over half of a cell of 47, 31 and 24 mm), and most of the rest is how the walls' 52 kJ divide between gas and liquid, reckoned by hand from the mean temperatures. That
part is as large without mixing; the first was 1.1 there. Neither is touched by this law.

How much hangs on what is not known, 869 on 48 cells, with `b^2 = 8 d K/g`:

| trial | N | collapse, % | psia after 250 s |
|---|---|---|---|
| as it is | 6.9 | 20.5 | 31.29 |
| `Re_c` 20 % lower | 8.0 | 22.1 | 30.99 |
| `Re_c` 20 % higher | 6.1 | 19.4 | 31.52 |
| `b^2` 1/0.7 as large | 8.8 | 23.0 | 30.80 |
| the same law on the gas's side too, with the gas's `nu` and `Pr` | 6.9, in the gas 3.4 | 20.9 | 31.21 |

(measured 29, 29.95). **So the gas's side, if this law held there, is worth 0.08 psi of the 1.3 that are left**: 7.2 kJ in place of 5.8 go from the gas to the surface, and 3.7 g less vapour condenses for it. That is not where the rest is. The
poster's own simulation of 869 has 12 in the mean and at most 17 for the liquid from 5 to 10 s, and 236 for the gas; it is a computation and not a measurement.

*Other measurements*, as the boxes of 9.8, `k` in m/s after the first periods, on 24, 48 and 72 cells:

| | without | with | N | measured |
|---|---|---|---|---|
| X3 Arndt, planar, 0.78 of resonance | 0.7, 0.7, 0.7e-4 | 2.1, 2.3, 2.4e-4 | 8.6, 9.8, 10.3 | 0.8e-4 to 1.7e-4 |
| the same in an upright cylinder | 0.7, 0.7, 0.8e-4 | 2.2, 2.5, 2.7e-4 | 8.6, 9.4, 9.6 | |
| X2 Lacapere, near resonance, not found to break here | 1.0, 1.1, 1.2e-4 | 4.6, 5.1, 5.7e-4 | 15, 14, 14 | 1.4e-3 |

(The cylinder's are with `b^2 = 8 d K/g`; by the height of 12.4 `N` is 1.27 times that and `k` 1.13 times, up to 3.0e-4. Not run again.) Arndt's come out at up to 1.4 times the largest measured, in the cylinder 1.8, where without it they lie below the least; the bar of 9.8, twice the largest, is met by both. Whether they are among the nine points is not known to us. Lacapere's were called chaotic: the law is not for them, but
its surface is not found to break, and with the law it is a third of what was measured in place of a twelfth.

*A measurement that speaks against it.* arXiv:2212.12246 shakes a cylinder of 80 mm with HFE-7200 without breaking. By `b^2` its planar cases have `Re` near 2.7e3, below the critical number, `N = 1`; yet the
heat transfer it finds on the liquid's side is some 25 times that at rest. It could not be made a test here: its gas is air with a little vapour while a closed tank's is pure vapour (14), and the surface's temperature, which that alone sets, the liquid's
properties and the age of the layer, which had an hour to grow, are not in the paper.

*Ships' tanks*, evaporated in the time given, kg; no bar, and nothing to compare with. Boxes give this still; the lying cylinder was not run again, its `N` is some 2 % higher now. The roll is about the long axis; the sea is one of 1.5 m and 10 s from abeam with the response of README's example, which is no ship's:

| tank | motion | without | with | | N, mean and largest |
|---|---|---|---|---|---|
| 1.2 x 0.8 x 0.8 m, nitrogen, open (`cases/nitrogenTank.jsonc`) | 1 degree at 2 s, 60 s | 0.0409 | 0.0570 | 1.39 | 1.9, 2.8 |
| the same, closed (`sealedNitrogenTank`) | the same | 0.0376 | 0.0506 | 1.35 | 1.9, 2.8 |
| the first with its own motion, at its natural period, not broken | 2 degrees at 1.4 s, 20 s | 0.0345 | 0.2515 | 7.3 | 53, 85 |
| the second with its own motion, broken from 10 s on for a quarter of the time | the same | 0.146 (numerics 14: 0.145) | 0.223 (0.225) | 1.5 | 32, 80 |
| the same with hydrogen below saturation, warm walls (`warmHydrogenTank`) | the same | 0.01142 | 0.01136 | 0.99 | 1.6, 2.4 |
| 20 x 15 x 12 m, 9 m deep, nitrogen 2 K above saturation, 200 mm | 2 degrees at 10 s, 100 s | 13.3 | 43.9 | 3.3 | 10.9, 13.3 |
| | the sea, 100 s | 13.3 | 57.6 | 4.3 | 19, 34 |
| the same on 100 mm | the roll; the sea | 13.3; 13.3 | 43.9; 57.6 | 3.3; 4.3 | 10.9, 13.4; 19, 34 |
| lying cylinder 8.8 x 22 m with flat heads, 0.7 full, hydrogen 0.3 K above saturation | 2 degrees at 10 s, 100 s | 0.367 | 0.667 | 1.8 | 3.3, 4.0 |
| | the sea, 100 s | 0.367 | 0.487 | 1.3 | 1.8, 2.8 |

The closed ones are of numerics 15; for the one that breaks 1e-5 of the angle changes the mass by up to 9 %. The walls of the large two are insulated and their pressure is constant. The nearer to resonance, the more hangs on the law: from 10 to 14 s the first tank with its own motion evaporates 1.7e-2 kg/s, its wave just holding, and 1.8e-3 without the law; the second, broken then, 2.0e-2 and 2.7e-2.

**So in a ship's tank it is not a correction but most of the answer.** In 869 and 870 `Re` is 5e4 and 5e6, and here 1e4 to 4e5, so it is not that number that is out of reach; but their tank is 1.5 m across and was shaken for minutes. Whether a wave of
centimetres in a tank of 20 m mixes its layer by this law nobody has measured, as far as we know.

*Cost.* One number a step from sums that the step makes anyway: no kernel more (56 and 93 nodes in the graph of an open box and of 869, as before), nothing read back, and 12 bytes a cell more in an open tank, for the gas's layer then has an age of its own.
In time it could not be told from nothing, and no better than that: eight pairs by turns on a card that other programs kept at 98 % gave, for the program before this against now with the law off, medians of 9.5 and -7.6 % slower in a box of 1.3 million cells and
0.6 and 5.3 % in 869 on 64 cells, single pairs from -45 to 52 %; for the law on against off 2.7 and -11.7 %, 1.8 and -1.4 %. On an idle card it is still to be measured. Off, a box, a sphere, two shut boxes and two of the K-Site cases leave the same bytes as before.

### 9.11 A test the law was not made from

H. T. Grotle and V. Aesoy, Energies 10 (2017) 1338 (CC BY 4.0), four years younger than the law: a lying steel cylinder, 0.3473 m across inside, 0.89 m long between its heads, half full of water under its own steam, insulated, turned by 3 degrees about the
middle of its lowest line, end over end, at 0.29, 0.40 and 0.57 Hz, and not at all. Only the five pages with the experiment were read. Cases: `experiments/grotle_*.jsonc`; the curves: `tests/data/grotle2017_*.csv`; run by `tests/experiments.rs`.

**Chosen, and written here, before any shaken case was run,** by the tank at rest and by their Fig. 5, the temperatures over the height at the start, alone:

- *Water and steam*: saturation by NIST's Chemistry WebBook (SRD 69), read 2026-12-27: the liquid at 120 C (943.1 kg/m3, 2.320e-4 Pa s, 4243 J/(kg K), 0.6822 W/(m K)), the steam at 132.6 C, one latent heat of 2.179e6 J/kg so that Clapeyron's curve meets both.
- *Air in the steam.* Their gas has 132.6 C, and steam boils at 133.75 C under the 3.02 bar measured. So 2.92 bar are taken as steam's, what boils at 132.6, and 0.10 bar as air's, which stay as they are. The pressure compared is the sum. That air hinders the steam on its way to the surface is not in it.
- *The wall*: 4.15 mm of steel, for 355.6 mm is a usual pipe's outside: 16 kJ/(m2 K), nothing from outside, at the start as warm as the fluid beside it.
- *The heads*: half ellipsoids 0.0868 m deep, a quarter of the diameter, the usual ones; the pages do not give it.
- *The motion* grows in one period of its own.
- *The liquid at the start*: Fig. 5 up to 124.0 C at the surface, and over it a layer whose age is the one the tank at rest asks for: 5000 s, by least squares over the 30 s of that curve (5000 s on 64 cells, 6000 on 96).

*The two sources of that last choice do not agree.* A layer of 5000 s is 58 mm thick and makes the water 35 mm under the surface 4.6 K warmer than the thermocouple there has it. Fig. 5's two sensors in the water, 121.2 C at 35 mm and 120.1 C at 69 mm, are those of a layer 1280 s old over water
of 120 C, and that layer passes so much heat that the tank at rest loses 2.3 % of its pressure in 30 s where 0.8 % were measured. So a **second start** is run beside the first: 120 C and 1280 s. The gates are judged with the first.

*What came out.* Lost of the pressure, %, on 64 and 96 cells along the tank, numerics 15; in brackets what 14 gave where it is off by more than 0.1. `mixing` is with the height of 12.4; with that before it (`b^2 = 8 d K/g`, numerics 14) the first start gave the same within 0.5 points, for the waves run along the tank:

| | after s | measured | first start: without | with | second start: without | with |
|---|---|---|---|---|---|---|
| at rest | 30 | 0.8 | 0.9, 1.0 | the same | 2.3, 2.3 | the same |
| 0.29 Hz | 10 | 4.6 | 0.4, 0.4 | 0.6 (0.9), 0.6 | 0.9, 1.0 | 1.2, 1.3 |
| | 30 | 10.1 | 1.4, 1.4 | 2.1 (4.4), 2.1 | 2.6, 2.8 | 3.8, 4.2 |
| | 60 | 14.9 | 2.8, 2.8 | 3.9 (6.8), 4.0 | 4.8, 5.1 (5.3) | 6.7, 7.4 |
| 0.40 Hz | 10 | 15.6 | 13.0, 11.2 (10.9) | 13.0 (12.8), 11.3 (10.9) | 20.3 (20.1), 18.7 | 20.2, 18.6 |
| | 30 | 24.7 | 19.5 (19.7), 18.9 (stopped) | 19.6, 18.9 (18.5) | 25.9 (26.1), 25.6 (25.2) | 25.9, 25.6 (26.3) |
| | 60 | 28.1 | 22.0 (21.6), 19.8 (stopped) | 21.9, 19.9 | 26.5, 25.7 | 26.7, 25.7 |
| 0.57 Hz | 5 | 17.5 | 8.2, 6.7 | 8.4, 6.9 (6.7) | 14.6, 12.9 | 14.7, 12.9 |
| | 10 | 26.3 | 20.2 (20.8), 20.8 | 21.0 (20.7), 21.3 (20.8) | 25.6, 25.9 (26.4) | 25.1, 25.6 (25.8) |

A tank that breaks gives another 0.2 to 0.7 points for the least change of anything: the brackets there are chance, but for the run that stopped.

| bar, first start | came out |
|---|---|
| at rest: `P/P0` after 30 s within 0.01 | 0.0015 off; this was fitted and proves nothing |
| 0.29 Hz: with, within a factor of 1.5 at 10, 30, 60 s | 8.1, 4.9, 3.8 too little, **MISSED** (4.8, 2.3, 2.2 with numerics 14, by the fault described below) |
| 0.29 Hz: nearer with than without | met at each time |
| 0.40 Hz: with, within a factor of 1.5 | 1.2, 1.3, 1.3 |
| 0.40 Hz: nearer with than without | **MISSED** at 10 s by 0.04 points and at 60 s by 0.1, met at 30 s by 0.1: chance, for here the surface breaks and the law is not in force |
| 0.57 Hz: within a factor of 1.5 at 5 and 10 s, with and without | 2.1 at 5 s, **MISSED**, 1.3 at 10 s; both the same |
| two meshes within 15 % at 30 s | 0.29 Hz 0.2 % both; 0.40 Hz 3 % without, 4 % with (numerics 14: 0.29 Hz with 107 % and 0.40 Hz without, where the finer run stopped, **MISSED**) |
| the first mode of this tank against the time between crests of a wave left to itself in it, 3 % | 0.5456 against 0.5444 Hz, 0.2 % |

**In plain words.** At 0.29 Hz nothing breaks, neither there nor here, and this is where the law is needed. It goes the right way and closes 8 to 20 % of the gap: `N` is 1.5 in the mean and 2.1 at most. If the heat goes as the root of `N`, some 15 would be needed with the second start and
55 with the first. It does not go too far. At 0.40 Hz this solver finds the surface breaking from 4.7 s on and at 0.57 Hz from 3.5 s on; there 9.4 is at work, it gives most of the fall, and `mixing` does next to nothing. The paper calls the first "oscillating waves"
and says of the second that the liquid's surface is broken up. (It gives 0.427, 0.495 and 0.840 of the first frequency of a box as long as the straight part; the second does not go with the other two, 0.40 Hz would be 0.59.)

*Why it is short.* `N` depends on the frequency as 9.10 says: at 0.53 of the first one the law with the true frequency would give 1.5 times the `N`, which is a fifth to a quarter more heat and not enough. The law's `Re_c` is not it either (table). What this program has not:
the wall above the liquid is wetted by each wave and by condensate, and gives its heat to that film. 9.6 kJ/K are stored in the steel beside the gas against 4.5 in the steam itself. Held at the saturation temperature it would give back the more the faster the pressure falls. That works against a fall, so it does not explain the gap; it may
explain why the tank at rest lost so little while the temperatures of Fig. 5 ask for three times as much. With the start uncertain by that factor, 0.29 Hz decides that the law is too weak here, but not by how much.

*How much hangs on each choice*, 64 cells, with `mixing` as it was before 12.4's height, % lost (measured 10.1, 14.9 and 24.7, 28.1):

| trial | 0.29 Hz: `N` | 30 s | 60 s | 0.40 Hz: 30 s | 60 s |
|---|---|---|---|---|---|
| as it is, first start | 1.5 | 2.1 | 3.9 | 19.7 | 21.6 |
| second start: 120 C, 1280 s | 1.5 | 3.8 | 6.6 | 25.9 | 26.7 |
| layer 1700 s | 1.5 | 3.1 | 5.5 | 23.8 | 24.9 |
| layer 15000 s | 1.5 | 1.3 | 2.5 | 14.7 | 16.9 |
| Fig. 5 as drawn, layer 100 s (at rest 5.2 % in 30 s, measured 0.8) | 1.5 | 7.3 | 10.9 | 27.6 | 27.6 |
| the same without `mixing` | 1 | 5.3 | 8.5 | | |
| no air, steam at 3.02 bar | 1.5 | 2.3 | 4.3 | 21.8 | 24.1 |
| no heat in the wall | 1.5 | 2.1 | 4.1 | 20.3 | 22.2 |
| heads half spheres | 2.2 | 3.5 | 6.2 | | |
| the motion full from the start | 1.7 | 2.5 | 4.6 | | |
| the motion grows in 3 periods | 1.1 | 1.2 | 2.5 | 18.8 | 22.3 |
| the paper's Table 2, water of 20 C | 1.05 | 1.6 | 3.1 | 24.1 | 23.6 |
| `Re_c` 20 % lower | 1.8 | 2.4 | 4.4 | | |
| `-maxCo 1` | 1.5 | 1.9 | 3.6 | 18.5 | 21.0 |

The age of the layer matters most, then the shape of the heads. With the paper's own properties, water of 20 C in a tank of 120 C, the law gives next to nothing: the viscosity is four times too high.

**Two faults of the program that this case showed**, mended with numerics 15. How each came about is in 14.7; neither was the law's.

- *A surface that forgets its age.* One of the seven runs above that differ by nothing but 1e-5 of the angle or 1 % of `N` lost 2.1 times what its neighbours did in 30 s. It was laid here to a patch of young surface whose youth spreads with the ages' interpolation. That was wrong: a wisp of liquid in a corner at the wall
  was given an age without end, and the books then made the *whole* surface younger, step after step. The run gives 2.1 % in 30 s now, like its neighbours: 4.40 % before.
- *A pressure that runs away.* At 0.40 Hz on 96 cells without `mixing` the run stopped at 9.74 s: the pressure went from 3.04 to 36 bar in one step, after jumps up to 7.9 bar from 8.5 to 8.9 s. One element of the wall did it, whose gas was a trace beside a cell a hair over full.

**The default stays off.** Against turning it on: here it gives a tenth of what is missing, in the K-Site tank half to all of it, in a tank of a ship's size it is most of the answer (9.10) with no measurement behind it, and it cannot be told beforehand which of these a tank is like. For it: in every gentle run of a closed tank with a measurement
it is nearer than without. So both values are to be shown, and **the two are no bounds: here the truth lies far above both.**

## 10. Known limits

- No surface tension. No turbulence but what 9.4 and 9.10 put into the heat at the surface. Phase change as in 9.6. Laminar walls: the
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
  that of a cushion of real air. The jet is as narrow as a cell, so its speed
  does not settle as the mesh is refined; it says nothing of the liquid (12.5).
- With phase change a mirrored case is not the mirrored result bit for bit; repeated
  and `-noGraph` runs are. The flow alone is exact both ways (V6). The likely cause,
  not tested apart, is the age: the place it is brought from (9.4) is rounded, and that rounding
  is not its own mirror image. Older than `"breaking"`, but not looked for before.
- On cells finer than about a quarter of the surface's thermal layer the law of 9.2
  gives too much: nitrogen at rest for 1 s, layer 0.53 mm, evaporates 0.997, 0.996,
  1.052, 1.043 and 1.028 of a half space's on cells of 0.4, 0.2, 0.1, 0.05 and 0.025 mm.
  The excess comes once the layer has grown over some four cells. The meshes this
  program is for are 10 to 100 times coarser.
- Tanks are the box, a sphere or a cylinder with heads (12); no pumps, pipes or other
  shapes. Curved walls have the friction of the box's, first order (12.3), and a plate no
  thickness; it lies on the mesh's faces.
- A tilted surface that touches the roof of a plain box does not stay at rest: in a tank of
  14.1 x 9.0 x 14.6 m, 7 degrees, filled to 0.88 to 0.94, the speed is 1.5e-2 to 4.4e-2 of
  `sqrt(g H)`. The same box given as `"tank": { "shape": "box" }` has 3e-4 to 9e-4, for there
  the surface goes on into the wall as a plane (12.2). The plain path was left as it was.
- One GPU.

## 11. Verification against `ofgpu-vof`

`ofgpu-ultrafast verify` runs this solver, then `ofgpu-vof` on the same case in a
process of its own, and compares the two `tankHistory.csv`. Neither run is changed by
it. With `-fine` the second run is this solver's own on cells of 1/1.5 the size: a mesh
check, no verification.

### 11.1 The figures

`T` is the shorter of the time asked for and what both histories cover. In a tank with
an open side it ends when more than 1e-3 of the liquid, what evaporated not counted,
has left either run: from then on the two solve different problems. Both histories are
read, straight between their rows, at 4001 equal times. With `a` this solver's and `b`
the other's value, the difference is `|a - b|/S`:

| quantity | figure in the table | `S` |
|---|---|---|
| centroid's path | largest distance from its start | the same of `b` |
| along each axis | largest excursion | the same of `b` |
| volume | at `T` | `b`'s at the start |
| interface's area | mean | the same of `b` |
| evaporated mass | at `T` | the same of `b` |
| rate of evaporation | mean | the same of `b` |
| `p0` of a closed tank's gas | at `T` | the largest change of `b`'s |
| vented mass, if any | at `T` | the same of `b` |

The rate is compared as means over 20 equal parts of the time, for one step's is
noise. RMS and largest are over the times; two runs part when the difference first
passes 5 %. An axis along which the centroid moves less than 1 % of its path is
shown against the path and not judged.

**A tank with a shape** (12). `ofgpu-vof` does not know `vof.tank`; it has the tank from
a mesh whose cells the wall cuts. `-accurateCase` names its own case for it. The two
volumes then differ by what the two meshes do, so the starts may be apart by 2 % of the
excursion and 5e-3 of the volume where 11.2 has 1 % and 1e-3; the report gives how far they were.
That the two files state the same problem is checked by volume, centroid and motion
alone, not by the liquid's values or the walls', and the report says so. `wettedWallArea` is in this solver's history alone.

### 11.2 What is not judged

A verdict is withheld from everything where the second run stopped, died or did not name
itself `ofgpu-vof`, a history is damaged or short, the starts differ by over 1 % of the
excursion or 1e-3 of the volume, or the tanks were not moved alike. A column that one
history alone has is "not compared", never a zero: `energyLoss`, `breakingLoss` and
`renewalVelocity` where `ofgpu-vof` has no law for a breaking surface.

The evaporated mass and its rate are not judged in three cases more:

- **The surface broke** in the fast run (`breakingLoss` above 0 by `T`) with
  `"breaking"` on, and the accurate run has no such law: its history has no
  `breakingLoss`. So with a build older than the law, without `"layer": "age"`, or beside a
  turbulence model. Or the law is off here and the surface broke by it there. The
  difference is one of models. The motion is judged.
- **Waves mix the layer here** (`mixing` `"waves"`, 9.10). `ofgpu-vof` has no such law, and the copy it gets leaves the
  key out. The report names it as what the two do not share; the motion is judged.
- **The accurate run does not resolve the layer.** Without a law for the layer
  `ofgpu-vof` finds the heat by its cells. For a column of nitrogen at rest it then gives,
  of a half space's mass (rust/SPEC-LIT.md 20.16; the layer is `sqrt(pi a t)`, 0.86 mm there):

| cell, mm | 1 | 0.5 | 0.25 | 0.125 |
|---|---|---|---|---|
| cells in the layer | 0.86 | 1.7 | 3.4 | 6.9 |
| mass | 0.70 | 0.93 | 0.99 | 1.01 |

  One cell in the layer still loses 30 %, so four are asked for, by the smallest cell and
  the layer's thickness at `T`, `initialAge` counted. A run whose history has
  `meanLayerAge` has a law and is judged on any mesh.

With four cells or more the mass is right. A film of nitrogen 6 mm deep and 1.6 mm wide
at rest for 1 s, insulated walls, 0.53 mm of layer, against a half space:

| cells across x up | 4 x 60 | 4 x 120 | 4 x 240 | 1 x 120 | 16 x 120 |
|---|---|---|---|---|---|
| cells in the layer | 2.6 | 5.3 | 11 | 5.3 | 5.3 |
| `ofgpu-vof` | 0.98 | 1.00 | 1.01 | 1.00 | 1.00 |

This solver gives 0.996 on 4 x 60. While the layer is still young no mesh holds four cells in it,
so on 5.3 cells the two are at one time 6.4 % of the end's mass apart, from 5 ms on past 5 %, and
the verdict is that they part, though the masses at the end differ by 0.5 %; on 11 they agree within 3.4 %.

**After the surface broke, with the law in both.** `ofgpu-vof` has the law of 9.4 beside
`"layer": "age"` (rust/SPEC-LIT.md 20.17), and the copy it gets states the `renewal` that
this solver uses; a build that has no `breakingLoss` in its text does not know the key and is
not given it. The mass, and with it the mean rate, is then judged by its difference at `T` alone, against 25 %
of `ofgpu-vof`'s (the bar of 9.8's K1) and not 5 % at all times: once a surface breaks two runs part by
chance, and most of the mass comes after it breaks, so it is off by as much as the
times in which it breaks are. The report gives when it first broke in either run, one step
counted, and for how long in all. In `verify.csv` the verdicts are `agreesAtEnd` and `partsAtEnd`.
Agreement here is one law stated twice. It says that two programs work it out alike on
two flows, not that the law is right: 9.8 has what it is worth against measurements.

`strain` `"resolved"`, a layer thinned by the strain of the cells' velocity, is in
`ofgpu-vof` alone and refused by name; `"none"` is taken.

**A wall without `T`.** Here it is insulated. `ofgpu-vof` makes it a wall function, which in
a laminar run holds the wall at the temperature it starts with, so that heat comes in as
the liquid cools: one file, two problems. In the copy that `ofgpu-vof` gets, every `wall` rule
without `T` therefore has `"T": { "type": "zeroGradient" }`, which is what this solver solved,
and the report names the walls. A side takes the first rule that matches its name, so
one that is open is not touched by a wall's rule whose pattern covers it as well.

### 11.3 What both assume

On these, agreement says nothing. The report's list is `Report::shared` in
`src/report.rs`, the only one: a rigid tank that moves as stated; an incompressible gas;
friction as far as the cells resolve it; no turbulence model; and with phase change
constant pressure, one saturation temperature at the surface, constant properties, and
nothing for the weak turbulence under waves that hold, unless `mixing` is on here. Where both take the layer from its law,
that too, and the law of a breaking surface likewise.

### 11.4 Reusing a run

A finished accurate run is used again if `ofgpu-vof`'s file, the case's bytes, the copy
it was given, the motion table and the history it wrote all have the same hash, and it
went as far as is asked. A run that died or was stopped is not kept. The copy differs
from the case by `-accurateCells`, by the full path of a motion table, by the `T` of
walls that state none (11.2), by the full path of a mesh in files, whose hash is asked too, and by `renewal` and `mixing` (11.2).

What `ofgpu-vof` says on its stderr is kept as the reason if it gives up. The lines there that say where it is (8.1) are none: they are passed on, one in 2 s at most, and stand in neither the log nor the report.

### 11.5 Measured

2026-12-25, RTX 5070 Ti, another program on the card part of the time; the same mesh for both.

| case | this solver, s | `ofgpu-vof`, s | largest difference of the centroid's path |
|---|---|---|---|
| `sloshingTank`, 1 s, 50 x 40 | 0.011 | 3.1 | 0.22 %; its height, 0.2 mm, 5.9 % |
| `sloshingTank`, 3 s | 0.11 | 41 | 0.53 % |
| K1's nitrogen tank, no phase change, 8 s, 24 x 16 x 16 | 0.23 | 128 | parts at 3.4 s, up to 23 % |
| K1's tank open at the top, with phase change, until it spills at 2.1 s | 0.22 (to 8 s) | 16 | 0.85 %; mass not judged: 50 mm cells |
| the same, 2.4 m tall, until 4.7 s | 0.16 | 106 | parts at 3.9 s, up to 9.4 %; mass not judged: it breaks at 3.9 s |

With the law of a breaking surface in both (`"layer": "age"`, nitrogen, 1.2 x 0.8 m, 0.4 m deep,
open at the top, 50 mm cells; other programs on the card and the processor):

| motion | to, s | this solver, s | `ofgpu-vof`, s | broke: this solver; `ofgpu-vof` | mass at the end |
|---|---|---|---|---|---|
| K1's, 3.2 m tall, until it spills | 6.3 | 0.55 | 772 | from 3.9 s for 2.3 s; from 3.7 s for 2.5 s | 11 % less, agrees |
| 6 degrees at 1.4 s, 2.4 m tall | 8 | 0.35 | 667 | from 3.1 s for 1.0 s; from 6.0 s for 2.0 s | 52 % less, **parts** |
| the same | 5 | 0.15 | 354 | from 3.1 s, briefly; not at all | 9 % more, agrees |

The second hardly breaks, and whether it does is decided by little: this solver has a short
break at 3.1 s and none that lasts before 7 s, `ofgpu-vof` one that lasts from 6 s. For such a motion
neither mass at 8 s is to be quoted.

After a surface breaks the motion is chaotic, and two runs part whichever is better: `-fine` on
K1's tank without phase change parts as well, at 3.8 s.

Gates, `tests/verify.rs`: V1, every figure of a report again from the two files by a script that
follows 11.1 alone, within 1e-6. V3, a centroid shifted by 3 %, histories cut in three ways, another version,
a solver that exits with 1 at once and half way, another program, another motion: none
passes as agreement. The mass against a run without a law, with one, on thin cells, and after the
surface broke, with the law there and without. Walls without `T`, as the other program was given them. V4, a plain run writes the same bytes as before `verify` was added.

## 12. Tanks that are not boxes

### 12.1 The method

The mesh stays the box; the tank is a region of it. Every cell has the share V
of its volume that lies in the tank and every face the share A of its area
(Hirt & Sicilian 1985). They are worked out once, on the host, in f64.

- **Fluxes.** U holds A u, the volume that goes through a face, so the
  divergence, the liquid's flux and the Courant sum read as in a box. The fraction
  alpha is the liquid's share of what is open of a cell.
- **Pressure.** A face carries the mass of half of either cell,
  W = (V1 + V2)/2. The work of the pressure on it is A dp, so its velocity
  changes by dt (A/W) dp/(rho h) and the matrix has A^2/W: the form that keeps
  the kinetic energy of the momentum below, 1/2 rho W u^2 a face. Every force of
  the frame is a difference of potential between the two cells and gets the
  same A/W, so a liquid at rest stays at rest whatever the openings.
- **Transport.** The split sweeps of section 3 with V in the balance of a cell;
  the momentum goes with the mass, in volumes W.
- **The surface next to the wall.** alpha alone does not say where a level surface
  is in a cell that a slanted wall cuts. So the surface is continued as a plane
  into the solid: the array the normals and column heights read holds, in a cut
  or closed cell, the share of the *whole* cell that lies below that plane. The
  plane's direction comes from the cells around, its height from the liquid
  the cell really has. A level surface is then level through the wall.
- **Small cells.** The step must not be set by a sliver, and closing slivers
  costs too much: a cylinder's first mode was 1 to 2.5 % off on 32 cells when
  cells under 0.3 to 0.45 were closed, 0.1 % when not. So the openings stay, and
  a cell whose volume is below half the mean opening of its faces along any
  direction borrows the difference from its neighbours. The Courant sum
  of such a cell is at most twice that of a whole one with the same velocity.
  In a cell that the wall cuts the sum is that of half of what crosses its faces,
  (|U_lo| + |U_hi|)/2 along each axis over V, and not of the larger face: the two
  openings differ, and the larger face counts up to twice what passes through. A
  cell without divergence takes in as much as it gives, which is that half, so the
  bound of 3.2 is on this very number. Nothing is clipped. Whole cells and the box
  keep the sum of 3.1.
  What is lent is a strip of the neighbour, so the openings across it go with it;
  without that a narrow column of liquid would stand on a cell wider than itself
  and swing by itself. Volume is moved between neighbours and none is made: the
  liquid's volume, momentum and heat are balanced over the volumes so found. Only
  a cell under a hundredth is closed, and its volume too goes to its neighbours.
  The cost is the place of what is lent: 0.2 to 0.3 % of the tank's volume on 32
  cells across lies one cell from where the shape has it.

Second order are the volume and the wall's area of the shape and, away from the
wall, all that is second order in a box. At the wall the momentum and the
pressure are first order in the cell's size, as the centre of an open share is not
the centre of the cell or the face.

A plate has no thickness. It lies on the nearest faces of the mesh, whose opening is
what the plate's holes leave, and the run prints how far it was moved.

### 12.2 The surface at the wall

Two arrays, then: alpha, the liquid's share of what is open, which is what is
transported and summed; and E, the share of the whole cell below the surface's
plane continued into the solid, which the normals and heights read. Away from the
wall they are the same.

**The plane.** The normal in a cell on the wall's list comes from columns of E that
end where they are clean, up to three cells off, and where there are none from
the differences of a box (3.2). Its level is the one that leaves the liquid the
cell has: the cell's open part, a cube cut by the wall's plane, is taken as 6 x 6
columns along the normal's largest part, and the liquid below a level is then a
function of straight pieces that Newton's method inverts. A closed cell has the
mean of its neighbours' planes, the wider and the nearer counting more. The closed
cells are renewed after every sweep, two layers of them.

Five rules came from tanks that went wrong without them:

- A share under a thousandth, of liquid or of gas, says only that the plane touches a
  corner. Such a cell takes its neighbours' plane, moved until it no more than touches
  what is open there. The potential is then taken where that plane passes the cell's
  middle, not at the cell's centre.
- Where no plane is known, the solid is wet or dry as the cells beside it at the same
  height are. The majority of all neighbours is the gas where a tank widens upwards.
- Beside a wall along the mesh a surface more than 45 degrees from level is
  copied into the solid as in a box. A plane there leaves films of liquid
  on the wall, which doubled the surface's area in a tank in violent motion.
  A surface nearer to level has the plane, which keeps it at rest under a roof it
  touches; the copy does not (10).
- A sweep that empties or fills a cell by the columns' own count does so to the last.
- A drop in a cut cell that has nothing of its phase above or below it lies on the low side of
  its cell, a bubble on the high side. The differences around it are the solid's; by them
  a drop could be drawn at the top of its cell, where the slab that leaves below holds none of
  it: it was pushed at 0.9 m/s for ten steps and stayed.

**The flux** through a face is the share of liquid in the slab that leaves, by the
plane and the wall, held to what the cell has.

**No cell gives more than it has.** The fraction then stays in 0 to 1, and the density of a cell or a face positive. That matters more the lighter the gas: a cell
of water and air with 0.12 % less than no liquid has no mass, and what divides by its mass has no bound. Two kinds of cell gave more. Both are whole ones beside the wall's, and the program
stopped with a speed of hundreds of m/s and no sign of it before:

- A whole cell that has lent volume to a small neighbour (12.1) holds less than its box, 0.926 of it say, but was emptied by the box's own flux, which takes 1. An upright cylinder of
  0.3 m with water, 59 cells across: 5.1 % of liquid, 0.0470 of a cell, gave 0.0501 through the face below and had -0.33 % left, -2.1 kg/m3. A velocity of 6 mm/s beside it became 1.1 m/s in that sweep, and the next
  projection made 440 m/s of it. Such cells are now done with those that a wall cuts, their flux and their weight both.
- A whole cell between a cut and a whole one loses liquid by the rule of the wall on one side and of the box on the other. The first was held to the cell's part for that face, the second was not: 0.61 % of
  liquid gave 0.61 % to one side and 0.28 % to the other. The wall's face now takes at most what the box's leaves; the box's flux is as it was.

Nothing is cut from the result: what one cell gives the next one gets, so volume, momentum and heat are balanced as before.
Neither depends on the step, and a smaller one did not help.

This holds without `vof.gasSpace`. In a closed tank that condenses its gas a cell can still end over full, by up to 2 to 10 % in tanks that break: the gas that is to
vanish in a cell (14.2) may have left it, pushed out by the liquid, before the step is over, and liquid comes in its place. No volume is lost by it. What reads the gas of such a cell takes it as none (14.7).

**Gravity.** The force of 4.1 is a potential at the surface times the step of alpha.
In a cell that the wall cuts the potential is taken where the surface's level
does not change when its plane is turned and the liquid below it kept: the
middle of the columns it cuts. And the step from P to N is taken in two, from
alpha_P to the face's share a_f at P's potential, and from a_f to alpha_N at N's:

    phi_P (a_f - alpha_P) + phi_N (alpha_N - a_f)

Over a small step the liquid that crosses the face is a_f U, so the work of this force
is the change of the potential energy that the cells' own liquid has, whatever the
openings. At rest all potentials are one and the force is a gradient. Between
two whole cells the force and the flux are those of a box. a_f is held between
the shares of the two cells, as it is in a box. The plane of a small share is a guess: a face
between a drop of 3 % and a trace was called 8 % wet where the mass on it had 1.4 % liquid,
so it had the weight of a liquid that was not there, 8 to 9 g on the gas. Held only where both cells have a trace,
as it once was, the gas beside the wall of a rolling cylinder ran at 3 to 4 times its speed in a box, and with a plate at 14 to 40 times (S10).

A column may have liquid beyond a face while the cell before it is not full.
It would then stand at two levels, and a narrow one swing between them with a period of
some steps. So the level of a column counts what the next cells along it have beyond what
this cell's plane leaves them. Where that plane runs on into the next cell the term
is left out: the slope of a plane is never exact, and there it would be read as
a level.

**Traces are no surface.** A wave leaves gas in the cells along the wall as it goes up and down, mostly under a tenth of a cell. A cell counts as
surface only if the next one along the normal holds enough of the other phase, and that was read from E: along a curved wall a cell 0.57 open with 0.6 % of
gas has E = 0.62, for the gas's plane runs on into the solid, and where the solid itself is next E is its guess. So the traces deep under the liquid were surface. In a sealed sphere of hydrogen, 1 m,
half full, 2 degrees at 1.6 s, 80 cells across, 6100 of them, 6 cells and more below the level, had 0.15 of 1.00 m2 after 12 s and, being young, a quarter of
the heat. The vapour they made went into the same cells and kept them there. If their gas lay as a film along the wall it would be 1 um to 1 mm thick, on cells of 12.5 mm. The next cell is
now asked for its alpha, and where it is closed the open cells around decide, the most or the least of them. Nothing is cut from the
flow or from the result. Each change alone, sphere, 80 cells (at rest 2.744 g, 0.785 m2, and 2.732 g with the last):

| | mass, g | area, m2 |
|---|---|---|
| as it was | 3.63 | 0.999 |
| the open cells beside the solid asked | 3.41 | 0.902 |
| and alpha instead of E | 2.742 | 0.789 |
| and no age lost at the line (9.4) | 2.733 | 0.791 |

**The area shown.** `interfaceArea` was the sum of |grad E| in every tank, as `ofgpu-vof` has it, and counted the traces: a ship's tank of hydrogen, 22 x 8.8 m,
rolling 5 degrees at 10 s and pitching 1 degree at 8 s, went from 174.3 to 241.7 m2 in 60 s while the heat passed through 171.4 to 177.0. In a tank that is not its box it is now
the area of 9.3, the plane's piece in every surface cell and one surface a column. With phase change it is the sum the heat has already, so that the columns
`interfaceArea` and `interfaceAreaLinks` are the same but for the first row, where the latter is 0; without, the same is found from the fractions. In a box it is |grad alpha| as before, for the comparison with `ofgpu-vof`.
Both ways miss up to 2 % while a level that sinks as it evaporates lies within a trace of a face of the mesh (S12). In a violent roll, 10 degrees at 1.3 s in a sphere,
the most is 2.72 m2 where the gradient gave 3.09, for a level of 0.785 m2: splashes and bubbles have a surface, their traces along the wall have none.

**Age.** The place an age is brought from (9.4) is read from open cells alone. The
surface's area in a cell is that of the plane's piece inside the tank, and a column of
9.3 ends at the wall.

### 12.3 The wall

Free of friction along its normal, no slip along it, as the box's walls: the
stress on the closed part of a face's volume is that of a layer half the volume's
width thick. It is first order, and it does not resolve a laminar layer any more
than a box's wall does (10).

A wall of the tank with a stated temperature or flux conducts over its own area in the
cell, for a stated temperature over half the depth that the cell holds, by the
exponential of its rate. The wetted wall of the history is the sum of the wall's
area in a cell times alpha.

**On the GPU.** `cuda/uf.cu` is compiled twice, and a box uses the build that knows no
shares. In the other the kernels over all cells are the box's own, and pass over the
cells that need more. Those are done from lists, made once at the start:

- `near`: for the predictor and for the sweep along each axis, the cells for which that
  kernel reads a share other than 1 (`predictorNear`, `transportNear`, `transportHeatNear`),
  with the closed faces beside each as bits.
- the wall's cells, the cut ones first (`cutWet`, `cutFlux`), then those of one and of two
  layers beyond the wall (`continueSurface`).
- after each sweep, those of the wall's cells that have a surface within one cell
  (`rimPlanes`), appended by an atomic counter. A tenth to a quarter of them have. The order
  of this list changes from run to run, and no result depends on it.
- the whole cells next to the wall's, whose planes several cells of the wall ask for: each is
  found once.

These lists are short, so what takes the time is not arithmetic but one load that waits for
another. The kernels over them read all they may need first and ask questions afterwards.

### 12.4 The first mode

9.4 needs the area of the still surface and the first natural period at the
filling. The area is the shape's own section at the level that holds the volume,
both by quadrature. The frequency is the smallest K = w^2/g > 0 of

    Laplace phi = 0 in the liquid,  d phi/dn = 0 on the wall,  d phi/dy = K phi on the surface

found once on the host by inverse iteration on six functions, on a mesh of its own of 32
cells along the longest side, with the shares of 12.1. Plates are in it.
It is found at the start of a run, for the liquid then in the tank. No table is used.

**Its height at the wall.** With `phi` go the surface's heights, and 9.10 asks for `q = max(phi^2)/mean(phi^2)`, both over the surface. For a standing wave the mean energy of motion per area is `rho g <h^2>/4` with `<h^2>` the mean of the amplitude's square over
the surface, and the same number is `rho d K`; so `<h^2> = 4 d K/g` and `b^2 = 4 q d K/g`. Nothing is fitted. `q` is 2 for the cosine along a box; in an upright cylinder the mode is `J1(k r) cos` with `k R = 1.8412` and

    q = 2/(1 - 1/(k R)^2) = 2.837

for the mean square of `J1(k r)` over the disc is `J1(k R)^2 (1 - 1/(k R)^2)`. The program finds 2.822 (0.5 % off, bar 2 %, the outermost cells' middles being short of the wall), 1.995 in a square box, 2.92 in a sphere half full, 2.02 in a lying cylinder half full.

**Two modes of one frequency.** In an upright cylinder, a sphere or a square box any mixture of the two is a first mode, and which one the iteration ends on is chance. In a round tank all have the same `q`; in a square box it goes from 2, along a side, to 4, along the diagonal.
So of all mixtures `cos(a) phi_1 + sin(a) phi_2` the one with the least `q` is taken, over modes within 1 % of the first frequency. It does not depend on the two one begins with: twelve pairs turned against each other give 1.9952 each time in the square box and 3.0385 on a made-up disc, where one of the two alone gives 1.995 to 3.990 and 3.039 to 3.080.
Of a wave along the diagonal of a square box `N` is thus low by up to `2^0.69`; the least is chosen for it goes over into that of a box with unequal sides. The bound of 9.4 on the steepness keeps the relation of the box, for it holds without `mixing` too and what it gave was to stay.

**Along and across.** The run uses the lowest wave of all; a motion meets that of its own direction. The first wave of the axis `x` is the lowest that a push along `x` starts. Such a push holds the level aslant, `s = x - mean(x)` on the
surface, and each mode has the share `<s phi>^2/(<s^2> <phi^2>)` of it, <> over the surface; the shares add up to 1. Lanczos' steps on `(A + B/L)^-1 B` from `s` give the modes that `s` is made of, and their shares are the squares of the
first entries of the small matrix' eigenvectors. Of those above 0.05 the lowest is taken. No other mode comes in, however many lie lower: a tank ten times as long as wide has ten along it before the first across it. In a plain box the first wave has 0.986 of the push. In twelve boxes
with plates across one way, both, half the width, with slits or a hole, the waves of the other way had less than 1e-4, and those taken 0.28 and more; the bound decides nothing there.
Two waves that a plate makes run aslant are started by a push along either axis, and both axes then have the lower.

The cells are 32 along the axis in question, for the short side would have six by the rule above, and at most 96 in the depth. Where the wave is the one a run uses (1e-4 apart on that run's mesh), it has that number, on that mesh. A plate lies on the nearest face of these cells, and a gap
narrower than one is not told well. `map -check` prints both, `Case::ways`; no run uses the second.

### 12.5 Measured

2026-12-25, RTX 5070 Ti, other solvers on the card. `tests/tank.rs`; f32. H is the
height of the tank, r its radius.

| gate | bar | measured |
|---|---|---|
| S1 volume of five shapes, 32 cells across | 1e-3 | 2e-7 |
| S1 area of the wall, 32 across | 1e-3 | 0.8e-5 to 3.9e-4 |
| S1 order of the wall's error, 16 to 64 | 1.8 | 1.9, 2.0; **1.6, 1.8 (just under), 1.7: missed** |
| S2 30 tanks at rest, drawn at random, 200 steps: speed over sqrt(g H) | 1e-3 | **1.24e-3: missed**, by 2 of 30 |
| S2 200 more, `--ignored` | 1e-3 | **3.4e-3: missed**, by 21 of 200 |
| S2 volume, 30 and 200 tanks | 1e-5 | 2.3e-6; **2.2e-5: missed** |
| S3 first frequency over the exact one, 32 across: vertical, lying cylinder, sphere | 2 % | 0.02, 0.13, 0.08 % |
| S3 the same by 12.4 | 2 % | 0.05, 0.04, 0.08 % |
| S3 of each direction by 12.4: eight boxes, a plate over half the depth across x or z, one side up to ten times the other; upright and lying cylinders without a plate and with one across x; where a number is known | 1 % | 0.8 % the way the plate stands across, 0.1 % the other |
| S3 the same against a free wave, box and upright cylinder with a plate, along and across | 2 % | 0.16, 0.24, 0.15, 0.03 % |
| S4 a vertical cylinder that sways, 0.7 and 1.4 of the first frequency | 5 % | 4.2, 2.9 % |
| S5 20 violent sealed runs: volume; steps short of the tolerance | 1e-5; 0 | 2.6e-6; 0 |
| S5 energy above that at the start, of rho g r V | 0 | none; at least 2.4e-3 below it |
| S5 energy gained within sqrt(r/g)/5 | 1e-3 | **3.5e-3: missed** |
| S6 volume through a plate from wall to wall | 1e-6 | 8.0e-7 |
| S6 first frequency with a plate over half the depth, 32 and 64 cells | 3 % | 1.0, 0.5 % |
| S7 evaporation at rest, vertical cylinder and sphere, 10, 50, 90 % full | 1 % | 0.24 % |
| S7 a wave of 5 and 20 mm in the first mode, 24, 32, 48 cells across | 5 % | 1.2 % |
| S7 the same, 64 cells | 5 % | 5 mm: 0.2 %; 20 mm: 0.1 % (nitrogen), 0.4 % (hydrogen) |
| S11 a sealed sphere rolling gently, 24, 40, 60, 80 cells: mass over that at rest | 10 % | 0.6, 0.6, 0.4, 0.2 % |
| S11 the four masses among each other; area over that at rest | 5 %; 1.05 | 0.4 %; 1.011 |
| S11 a ship's tank of hydrogen in a gentle roll (9.4), 100 against 160 cells | 1 % | 0.48 % |
| S12 the area shown at rest over the exact one: sphere, lying cylinder, with a plate; 30 to 64 cells across | 1 % | 0.03 %; **1.2 % with phase change and the level on a face: missed** |
| S12 the same in a roll of 2 degrees, which stretches the surface; against the heat's | 5 %; 2 % | 2.6 %; the same number |
| S8 a box by this path, to 1 s: centroid, mass | 1e-3 | 1.2e-5, 4e-6 |
| S8 to 4 s, after it breaks | 2e-2 | 5.1e-3, **3.3e-2: missed** |
| S13 ten tanks of water and air drawn at random, 5 periods: runs that diverge; a cell's liquid outside 0 to 1 | 0; 1e-5 | 0; 1.5e-8 |
| S10 a rolling cylinder: fastest over that in a box, 40, 80, 120 cells | 2 | 1.0, 1.5, 1.2 |
| S10 the same with a level plate | 2 | **5.5, 6.1, 6.0: missed** |

S2: what is left comes from cells with a trace of one phase where the surface lies on a face
of the mesh or meets the wall in a thin wedge: about a thousandth is where a cell begins to
have a plane of its own, and it goes over that bound and back. S5: the gain is that of single
samples between losses; no run ends with more than it had. It was 2.5e-3 with the shorter steps of
the Courant sum that took the larger face of a cut cell.

The volume over a long run: ten of the tanks of S5, all shaken, five times as long, 800 to 1600 steps.
At the end it had changed by 6e-8 to 1.0e-5. In seven it goes to and fro and stays under 4e-6; in three it
grows with the steps, by up to 8e-9 a step.

S10, the gas beside the slanted wall: 2 degrees at 1.2 s, the largest speed at a face at any 0.05 s. Before the
fifth rule of 12.2 and the hold on a_f it was 4.1, 3.1 and 4.0 times that in a box, with the plate 13.9, 40 and 17.8.
What each change does alone, the median of the fastest in seven runs whose amplitude differs by 1e-5 (m/s; a box 0.72, 0.32, 0.29):

| | no plate | plate with a gap | level plate |
|---|---|---|---|
| as it was | 1.30 | 3.50 | 3.39 |
| no transport of momentum in light cut faces | 1.30 | 3.47 | 4.52 |
| nothing lent to small cells | 0.88 | 3.58 | 3.15 |
| gravity in the cut cells as in a box | 1.00 | 1.94 | 1.28 |
| a_f held between the two cells | 0.94 | 2.13 | 1.80 |

So neither the transport nor the small cells' rule makes it: the weight does. (Gravity as in a box would undo S2.)
The figures with a plate were 4.5, 5.1 and 6.2 before no cell gave more than it has (12.2). The rise on the two coarser meshes is no more than one sample's scatter: in nine runs whose amplitude differs by 1e-5 the fastest
was 1.19 to 1.59 m/s before and 1.35 to 1.59 after on 40 cells, median 1.43 both; on 80 cells 1.45 to 1.89 and 1.60 to 2.28, medians 1.67 and 1.81, which may be a rise of a tenth or chance.
What is left with a plate, measured before that, is mostly liquid: in the cells' means the gas reaches 1.05, 1.55 and 1.55 m/s and the liquid beside it 0.75, 0.74 and
0.86, where a box has 0.27 and 0.25. Drops run down the wall and off the plate's ends.

What it does to the evaporation: a cylinder of 0.4 m radius and 1.2 m with nitrogen, 8 s, two rolls and
three levels, 36 x 24 x 24 and 72 x 48 x 48 cells. The gas held under 0.5 m/s by hand changed the mass by up to 2.6 %.
The cure changes it by -2.5 to +2.0 % and -4.5 to +1.1 %, and the two meshes lie 0.0 to 1.9 % apart where they
lay 1.0 to 3.5 %; one of the six breaks on the fine mesh (0.3 full, 3 degrees at 2.2 s) and has 15 % less there. It takes 0 to 17 % fewer steps
on the coarse mesh and 0 to 25 % on the fine one.

S7, the wave: by 9.2 an element of the surface stretched by J passes sqrt(mean J^2) times what
one at rest does. For y = a J1(k r)/J1(k R) cos(angle) cos(w t), k R = 1.8412, the mass over rest is

    1 + (k a)^2/4 (coth^2(k d) + 1) (1 - 1/1.8412^2)/2,

1.0001 for 5 mm and 1.0010 for 20 mm in a cylinder 1 m across, half full. Before traces were kept from being surface (12.2) the excess grew from 32 cells on, to 9.6 and 10.2 % on 64. S11 gave 3.03, 3.17, 3.34 and 3.63 g then.

S6: K = w^2/g = 2.5263 1/m for a box 1 m long and 0.5 m deep with the plate on the floor, against 2.8813
without. It is this project's own solution of the potential problem on 64 to 512 cells, extrapolated,
not a figure of Evans and McIver (1987), whose paper was not at hand. The values of S3 for the
lying cylinder and the sphere, K r = 1.3557 and 1.5602, are the known ones and agree with 12.4.

**S9**, once, against `ofgpu-vof` on a mesh whose cells the wall cuts, 18652 cells: a lying tank of
hydrogen, 1 m across, hemispheres, half full, roll 3 degrees and sway 20 mm for 1 s, here 50 x 26 x 26.

| | RMS | largest |
|---|---|---|
| centroid's path | 0.87 % | 1.2 % |
| along x, z | 0.40, 0.37 % | 0.76, 0.79 % |
| along y, 2.4 mm in all | 16 % | **19 %: parts** |
| area of the surface | 0.66 % | 2.6 % |
| evaporated mass | 0.54 % | 3.2 % |
| rate of evaporation | 0.86 % | 2.7 % |

Of 2026-12-25, before S10's changes. The two begin 0.33 mm apart in y, for the meshes cut the first surface differently: that is the difference along y.
0.08 s of solving, 34 steps, against 241 s and 500 steps. The two take the layer from the same law.

**S13 and more.** 185 runs of tanks drawn at random: spheres, cylinders and boxes 0.25 to 10 m deep, 28 to 76 cells across, 20 to 80 % full, swayed or rolled at 0.7 to 1.4 of
their own frequency for eight periods; 105 with water and air, 60 with nitrogen, 20 with densities 20 to 1000 to 1. None diverges, where before 12.2's rule 9 of the first 24 round ones of water did.
The volume changes by at most 8.8e-6, a cell's liquid lies at most 6e-7 outside 0 to 1 (2.4e-3 before).

The gas is fast in 28 of them, over 8 sqrt(g D) at some moment, D the depth of the tank, and up to 38. That is another matter, and no fault of the wall: four of the 28 are plain boxes.
It is the gas squeezed out between a crest and the roof, or between two bodies of liquid, through a gap one cell wide. It runs 4 to 7.5 times as fast as the liquid that drives it; the liquid's pressure could drive it
sqrt(rho1/rho2) = 29 times as fast. The thinner the gap that the mesh can show, the faster:

| tank, water | cells | fastest gas, liquid / sqrt(g D) | time with gas over 5 |
|---|---|---|---|
| r12, a box | 26, 39, 58 | 5.8, 11.2, 9.9; 1.42, 1.76, 1.70 | 0.1, 0.6, 1.4 % |
| r5, round | 50, 74, 111 | 9.1, 11.8, 18.2; 2.17, 2.90, 2.72 | 0.6, 2.9, 5.3 % |
| r23, round | 37, 55, 82 | 7.2, 15.1, 15.8; 1.81, 2.03, 2.79 | 0.4, 2.1, 4.0 % |

Real air would be pressed together there and would push the liquid back before it touched.

What 12.2's rule does to evaporation: 26 runs of 9.4's kind, spheres, lying cylinders and a ship's tank, nitrogen, hydrogen and CO2, on 32 to 100 cells. The mass changes by -1.5 to +0.9 % in 25 of them (a ship's tank of hydrogen
+0.3 % gently, +0.9 % at 3.27 s). One, a breaking sphere of hydrogen on 48 cells, has 4.4 % more, which brings it nearer to the same on 32. Whether a run breaks changed in none.
A step costs what it did, as far as a shared card tells: a lying cylinder of nitrogen in 128^3 cells, fifteen runs each by turns, median 46.3 ms before and 47.6 after, single runs 32 to 65.

**Speed.** A cylinder that fills its box against the box, moved alike, by turns, best of four, three
times over with nothing else on the card; the three agree to 0.5 %. Bar 1.3 a step: **missed on the
small mesh, and by a little on the large one without phase change.**

| cells | phase change | steps, box and cylinder | a step, ms | ratio |
|---|---|---|---|---|
| 409,600 | no | 69, 78 to 1.5 s | 1.77, 3.07 | **1.73** |
| 409,600 | yes | 69, 70 | 1.95, 3.21 | **1.65** |
| 3,276,800 | no | 54, 67 to 0.75 s | 12.7, 16.9 | **1.33** |
| 3,276,800 | yes | 51, 50 | 13.6, 17.5 | 1.29 |

What is left, microseconds a sweep on the small and the large mesh: `continueSurface` 38 and 45,
`cutFlux` 22 and 26, `rimPlanes` 16 and 41, `transportNear` 13 and 96. They come 13 to 15 times a step.
On the small mesh each lasts little longer than a few loads that wait for each other, so a shorter
list does not help it, and the ratio falls as the mesh grows.

**Steps.** A dozen cells beside the wall set the step: cut cells of gas, or with a trace of liquid,
behind a drop that slides along the wall. On the large mesh the largest sum of 3.1 was 480 to 814 1/s there, the
tenth 182 to 233, the hundredth 100; in the box the largest is 130. By the sum of 12.1 the cylinder needs 78 and 67
steps where it needed 90 and 93. The shares take 45 to 65 bytes a cell of the box more. A box
without `vof.tank` costs what it did, and ten such cases gave the same bytes as before.

### 12.6 Rooms

A plate from wall to wall without a hole parts the tank. The rooms are found at set-up, by a fill through the open
faces, whether they hold gas or liquid. Everything that sums over the tank then sums over all of them: the one level
that is taken off the pressure (5.5), and in a closed tank the one pressure of the gas and the balance of the volume
it makes (14.2). The pressure has a constant of its own in each room, and the volumes balance in none.

**A closed tank (`vof.gasSpace`) of more than one room is refused.** A lying cylinder with a plate along it came to
3.5e11 Pa after 0.6 s on 30 x 20 x 20 cells, and ran through on 45 x 30 x 30.

**A tank whose pressure is held is refused too**, unless each of its rooms has an open side, which sets that room's
level. Without a source each room's volume does balance; the level does not. Before the refusal a box parted into a
third and two thirds, swayed for 8 s, was compared with each room alone: 48 steps stopped short of the tolerance,
where the rooms alone had none, and 1.2e-4 of a room's liquid had gone to the other. Two halves came out right to
3e-7, by luck.

A hole or a gap of one cell in the plate joins the rooms. S6 of `tests/tank.rs`, whose plates were whole, has such a
gap under the roof, in the gas, and lower levels and a slower roll that keep the liquid away from it; its bar is the
old one, 1e-6 of the volume, met with 8.0e-7. With liquid at the gap (the old levels in a lying cylinder) 0.4 % went
through it, as it should.

R2: 60 boxes, spheres and cylinders with plates and holes at random; the rooms are those of a count worked out in the
test, and the refusal comes exactly when there is more than one (28 and 32), with the pressure held or not.

## 13. Fluids by name

### 13.1 What the name gives

`vof.fluid` and `vof.pressure` (absolute) stand for the numbers of a liquid and its vapour at
saturation at that pressure: rho, mu, cp and kappa of both, sigma, the saturation temperature and
the latent heat. They are worked out once, on the host, and written into the case where it states
no number of its own, rounded to nine digits; the solver sees a case with its numbers typed in.
They stay constant during the run. The start of the run prints each number and where it comes from.
`verify` gives `ofgpu-vof` the numbers, sigma among them, which this solver does not apply.

The range is the triple point to 0.9 Tc. Outside it, and for a name it does not know, the program
refuses and prints the range. Carbon dioxide at 1 atm is such a case: no liquid below 5.18 bar.

### 13.2 Saturation

`src/saturation.rs` has one equation a fluid for the Helmholtz energy, a = a0(T, rho) + ar(delta, tau),
delta = rho/rhoc, tau = Tc/T. The derivatives of ar up to the second are carried along as numbers,
not written out by hand. With them

    p     = rho R T (1 + delta ar_d)
    cv/R  = cp0/R - 1 - tau^2 ar_tt
    cp/R  = cv/R + (1 + delta ar_d - delta tau ar_dt)^2 / (1 + 2 delta ar_d + delta^2 ar_dd)

Saturation is p and the Gibbs energy equal in both phases, by Newton's method on p with
dg_v - dg_l = (1/rho_v - 1/rho_l) dp; the latent heat is the difference of the enthalpies, in which
the ideal gas's part cancels. The saturation temperature is Newton's method on ln p over 1/T with
Clapeyron's slope. No curve is fitted to saturation, so p, the densities and the latent heat agree
with one another.

`Fluid::vapour(p, T)` gives the vapour above saturation to 300 K: rho and cp by the equation,
mu and kappa of the dilute gas. The flow does not use it; a closed tank's gas has its own law (14.1).

### 13.3 Sources

All opened on 2026-12-25; JPCRD is J. Phys. Chem. Ref. Data. Nothing was taken from a program.

| | nitrogen | hydrogen, para and normal | carbon dioxide | methane | oxygen |
|---|---|---|---|---|---|
| equation of state | Span et al. 2000, JPCRD 29, 1361 | Leachman et al. 2009, JPCRD 38, 721 | Span & Wagner 1996, JPCRD 25, 1509 | Setzmann & Wagner 1991, JPCRD 20, 1061 | Schmidt & Wagner 1985 as printed by Stewart et al. 1991, JPCRD 20, 917 |
| its range, K | 63.151 to 1000 | triple point to 1000 | 216.592 to 1100 | 90.6941 to 625 | 54.361 to 300 |
| mu | Lemmon & Jacobsen 2004, Int. J. Thermophys. 25, 21 | dilute: Assael et al. 1986, JPCRD 15, 1315 (20 to 2200 K); dense: McCarty & Weber 1972, NBS TN 617 (under 100 K) | Fenghour et al. 1998, JPCRD 27, 31 (200 to 1500 K) | Friend et al. 1989, JPCRD 18, 583 (91 to 600 K) | as nitrogen |
| kappa | as mu | Assael et al. 2011, JPCRD 40, 033101 | Huber et al. 2016, JPCRD 45, 013102 | as mu | as nitrogen |
| sigma | own fit | Corruccini 1965, NBS TN 322 | Jasper 1972, JPCRD 1, 841 (243 to 303 K) | own fit | own fit |

The own fits are A (1 - T/Tc)^n to measured points in NIST's ThermoML archive: nitrogen 80 to 120 K
and oxygen 80 to 132 K (Baidakov et al. 2008, Fluid Phase Equilib. 270, 116), methane 95 to 170 K
(Baidakov et al. 2011, the same 301, 67). They lie within 0.7, 0.3 and 1.1 % of the points.

Not opened: Muzny et al. 2013 (viscosity of hydrogen), Mulero et al. 2012 (surface tensions),
Schmidt & Wagner 1985, Laesecke & Muzny 2017 (viscosity of carbon dioxide). The table names what
stands in their place.

**Two numbers differ from what the papers print**, because the paper's own table contradicts them:

- TN 617, Eq. 15, prints 3868.092 for the third coefficient. With it the viscosity of the liquid is
  32 to 72 % below the note's table of saturated states. The missing part goes as the cube of the
  density and is ten times the coefficient: 38680.92 gives the table within 0.4 % from 25 to 30 K,
  1.2 % at 20 K and 2.1 % at 14.4 K, and stands in the code. What is left at the cold end is not explained.
- Friend et al., Eq. 16, print 11 for the liquid's delta_sigma. With it kappa of the liquid is a
  third below their Table A2 at 144 K; with 1 it is within 0.5 % from 92 to 170 K, and 1 stands in the code.

Continued beyond the range of the source: the dilute viscosity of hydrogen from 20 K to the triple
point, sigma of carbon dioxide from 243 to 217 K, sigma of hydrogen above the boiling point.
Normal hydrogen's dense part of mu is parahydrogen's.

### 13.4 Gates

`tests/saturation.rs`. The web book is NIST's (SRD 69), read 2026-12-25, six or seven temperatures a
fluid from the triple point to 0.9 Tc. It rests on the same equations of state, so for p, rho, cp and
the latent heat F1 and F2 check the coefficients and the solution, not the equations.

| | bar | largest |
|---|---|---|
| F1 triple point, boiling point (carbon dioxide: at 1 MPa) | 0.05 K | 0.0014 K |
| F1 latent heat there | 0.5 % | 0.0003 % |
| F2 p, rho of both phases, latent heat | 0.5, 0.2 and 1, 0.5 % | 0.001 % |
| F2 cp of both phases | 3 % | 0.001 % |
| F2 kappa of both phases | 3 % | 0.7 % |
| F2 mu: nitrogen, oxygen; carbon dioxide | 3 % | 0.001 %; 1.5 % |
| F2 mu of hydrogen, liquid | 3 % | **3.2 % at 17 K** |
| F2 mu of hydrogen, vapour | 3 % | **10.7 % at 26 K** |
| F2 mu of methane, liquid and vapour | 3 % | **4.6 % at 92 K, 8.4 % at 170 K** |
| F2 sigma: nitrogen, oxygen, parahydrogen, methane | 3 % | 1.7 % |
| F2 sigma of carbon dioxide | 3 % | **4.0 % at 217 K** |
| F2 sigma of normal hydrogen | 3 % | **21 % at 29 K** |
| F3 Clapeyron's relation | 0.5 % | 3e-5 % |
| F4 p_sat(T_sat(p)) = p | 1e-10 | 3.4e-14 |
| F5 by name, and by the numbers it prints; `ofgpu-vof` on the copies that `verify` makes of the two, 0.3 s | the same bytes | the same |

The bold rows are missed. For them the web book takes later correlations that could not be opened;
the older ones here come back with their own papers' tables as said above. The solver has no surface
tension, and the vapour's viscosity hardly moves a tank.

F6: the nitrogen (1 atm), parahydrogen (1 atm) and carbon dioxide (223 K) typed into the tests before
there was a table differ from it by 4.4 % at most: kappa of the vapour, nitrogen +4.4 %, carbon dioxide
+4.2 %; mu of liquid carbon dioxide -4.3 %; kappa of liquid hydrogen +2.8 %; every other by 1.7 % or less.

## 14. A closed tank

`vof.gasSpace` closes the tank: every side is a wall, and the gas has a pressure of its own that
follows from its mass and heat. Without the key nothing of this is compiled into the kernels that
run (`CLOSED_TANK`, `build.rs`), and the results are the same to the byte.

### 14.1 The gas

One density `rho = m/V` and one pressure for the whole gas space, `V` what the liquid leaves of the
tank. An ideal gas with a constant `Z0` is not enough. Fixed at the lower pressure and followed along
saturation it is off by 24 % for parahydrogen from 1 to 5 bar, 16 % for carbon dioxide from 5.2 to
20 bar, 10, 8 and 8 % for nitrogen, methane and oxygen from 1 to 5 bar. So

    p = A(rho) + S(rho) T,    u = cv T + E(rho),    dE/drho = A/rho^2

with `A` and `S` from the fluid's equation (13.2): the straight line through saturation and through
1.2 of its temperature, at 257 densities. `E` is not a choice, it follows from `p`. `cv` is one
number, that of the saturated vapour at the start. The line is off by 0.07 to 0.31 % between its ends
over the ranges above. A second table over `ln p`, 65 nodes, has `T_sat`, the latent heat and the
enthalpy of the saturated vapour; read by cubics it is off by 5e-5 K at most.

A case without `vof.fluid` states the pressure in `vof.gasSpace.pressure`. Its gas keeps the
`p/(rho T)` of the vapour it states, and saturation follows Clausius and Clapeyron with one latent
heat, from 0.8 to 1.2 of `TSat`.

Once a step, in f64 on the device, with `dm` the mass that left the liquid's volume, `y` that volume
and `Q` the heat that the gas's cells took up:

    m += dm,    U += Q + dm h_v(p) - p y,    T = (U/m - E)/cv,    p = A + S T

so mass and energy are kept by the books, not by a correction. The cells hold the gas's temperature
less one number for all of it: compression warms all the gas alike, and a millionth of a kelvin a
step would be lost in f32. The difference between the cells' mean and the books goes into that number
and is printed (1.7e-2 J of some 2000 J in the example).

A run stops by name when the pressure leaves the tables: below the triple point's or above that of
0.9 Tc.

### 14.2 The volume of the vapour

    div u = (rho_l/rho - 1) y''' where vapour is made,    div u = -K in the gas

`y'''` is the volume of liquid that evaporates there, per time and volume. It is put into the surface
cell, or the next one outwards if that cell is mostly liquid. `K` is one number, over the cells more
than half gas by their gas. It is the sum of the first over the volume of the second, both summed as
integers, so the right-hand side adds up to 0 by construction; what rounding leaves is printed (8e-8
of what the surface makes).

What is owed (9.5) has given up its latent heat and is still in the volume, or the other way round
when vapour condenses. It belongs to neither phase; the column `owedMass` has it. In the first
step of a condensing case it is all of the heat, 5 % of what 10 s exchange.

The liquid's volume carries one step's f32 rounding, some 1e-8 of it, which the next step mends. The
liquid weighs some 45 to 175 times the gas, so against the gas's mass that is up to 2.1e-5. A tank
held at constant pressure has the same rounding.

### 14.3 The layer under a surface whose temperature moves

What the layer lacks of heat goes as `E = dT sqrt(tau)`, `dT` from the surface to far below. It obeys
`dE/dt = dT/(2 sqrt(tau)) - b E`, `b` the renewal of 9.4, so that

    d tau/dt = 1 - 2 b tau - 2 tau (d dT/dt)/dT

with `N` in place of 1 for the liquid where waves mix it (9.10).
A step of the program does the last term first: `tau <- tau (dT_before/dT_after)^2`. `dT` is read
where the layer has ended, two to twelve cells below the surface cell's column. The gas's layer has
an age of its own, for its temperature moves by another amount.

- A step at the start is exact.
- A ramp from zero gives `tau = t/3` and `sqrt(3)/2` of the exact `2 k c sqrt(t/(pi a))`: 13.4 % low,
  against 50 % low with the age alone.
- A sine gives, by the law itself in its first half period, 0.73 of the exact amplitude and leads the
  temperature by 22 degrees, not 45. The law has one number for the layer's past, and a sine needs more.
- Where `dT` changes its sign a new layer begins, of age 0. What the old one lacked stays in the cells;
  no heat is made or lost by the change.
- A film, a drop or a corner that no whole cell of the phase lies behind has nothing far below it, so no `dT` there, and its age
  goes on without the last term (14.7).

That last rule has a price where the cells are finer than the layer. There they still hold the old
layer, which the new age of 0 then conducts far too fast: with cells of 0.4 mm the heat jumps to 13
times the exact amplitude after each change of sign and stays more than 15 % above it for some 50
steps of 1.25 ms.
The mean over a period hides that (0.88 of the exact amplitude). With cells of 5 mm there is no
jump. The heat stays conserved.

### 14.4 Measured

`tests/closed.rs`.

| gate | bar | largest |
|---|---|---|
| P1 gas alone, heated through a wall, against the balance: nitrogen, parahydrogen, carbon dioxide | 0.5 % of p | 0.17 % |
| P2 mass at the end over the gas's: at rest, violent, domed cylinder, condensing | 1e-6 | 2.7e-8, 1.0e-6, **4.2e-6**, 3.7e-7 (numerics 14: 2.7e-8, **1.5e-6**, 3.9e-7, 1.5e-7) |
| P2 mass at any step | 1e-6 | **7.5e-6, 2.1e-5, 8.2e-6, 1.3e-5** |
| P2 energy over the heat exchanged, with `owedMass` | 1 % | 0.09, 0.08, 0.17, 0.41 % |
| P2 the same of the two phases alone | 1 % | 0.12, 0.08, 0.17, **5.0 %** |
| P3 end state from 2 K (hydrogen 1 K) above and 2 K below saturation, five cases | 1 % of p | 0.011 % |
| P5 ramp of 10 s, against the law's own -13.4 % | 1 % | 0.4 % |
| P5 ramp against the exact heat, 5 and 0.4 mm | 2 % | **13.0, 13.2 %** |
| P5 sine of 10 s, amplitude, 5 and 0.4 mm | 15 % | **25 %**, 12 % |
| P5 the same, peak | 15 % | 5 %, **13 times the exact** |
| T1 a trace of gas beside a wall with a history, the next cell a hair over full: its temperature after a step stays between those there were | 1e-3 K | met (62 K below the coldest before 14.7) |
| T2 a film at saturation beside a pool that condenses the gas, 100 s old at the start, after 0.5 s | 95 to 105 s | 98.7 s (0.1 s before 14.7) |
| P7 graph against `-noGraph` | the bits | the same |
| P7 ten cases without the key against the build before | the bytes | the same |
| P8 a step of 0.39 M cells over one with an open top | 5 % | **8 %** |

The bold ones are missed. Of the 8 %, 3 are the closed box's own (5.5), without `gasSpace`.
The mass at the end is what the last step happened to leave: over the last 200 steps the median of the domed cylinder is 9.4e-7 (numerics 14: 9.3e-7) and the largest 7.8e-6 (7.2e-6), so none of the four is worse than before.

### 14.5 What is left out

The flow keeps the gas's density of the start for its inertia. The liquid's density and heat capacity
stay those of the start. The gas has one density; its warm and cold parts differ in weight alone, and that
with `vof.buoyancy` only (15). `ofgpu-vof` holds the pressure constant, so `verify` compares such a case with `-fine` only.

### 14.6 The vent

`"vent": { "setPressure": p, "mode": "hold" }` keeps the pressure at or below `p`. Gas leaves from the
whole gas space alike and at its mean state: there is no opening and no flow towards one. After
the books of 14.1 a step whose pressure is above `p` finds the mass `x` for which

    m - x,    U - x h,    h = cv T + E + p/rho,    p(m - x, U - x h) = p

with `h` the mean of before and after, by the secant method in f64 on the device. The rest of the step
is unchanged: at a held density the sink of 14.2 is the volume that leaves, and the sum of the sources
stays 0.

What left since the start is `ventedMass`, the rate `ventRate`. The end of a run prints it as a share of
the starting liquid a day, the figure a ship reports, with the length of the run. It holds for this
motion and this age of the layer: a young layer evaporates as `1/sqrt(t)`, so ten seconds scaled to a
day say nothing of a day. If the surface broke the line says that the figure depends on the cells and
the step as well (9.8).

| P4 | bar | largest |
|---|---|---|
| nitrogen at rest and in violent motion: pressure above the set one, and while the vent is open | 1e-4 | 8e-13 |
| vented mass against evaporated less what the gas gained, from the file | 1e-5 | 1e-14 |
| gas alone, heated at a held pressure, against the tables' law | 0.1 % | 0.002 % |
| the same against the fluid's equation: nitrogen, parahydrogen, carbon dioxide | 1 % | 0.51, 0.99, **1.16 %** |

The first two are kept by construction. The last row is the price of one `cv` for all temperatures
(14.1); the bold one is missed.

### 14.7 Traces and films

Two faults that the tank of 9.11 showed, C557 and C556 of docs/17. Each came from a number read off next to nothing of a phase. They are two causes, not one.

**A pressure that ran away.** Where a wall cuts a small cell, the slab of 16.1 is that cell and the next one inward, and its gas has the mean temperature

    T_m = (w1 T1 + w2 T2)/(w1 + w2),    w = (1 - alpha) V

A cell over full by a hair (12.2) has `w < 0`. Then `T_m` is no mean: it lies outside `T1` and `T2` by `|w2| |T1 - T2|/(w1 + w2)`, which has no bound as the sum goes to 0. At 0.40 Hz on 96 cells one element of the wall
had `w1 = 9.67e-5` and `w2 = -9.27e-5` at 6.49 s: the sum is 4.0e-6, 24 times less than either. The gas of 20 K below the start's saturation at the wall then counted as 472 K below, the wall warmed it by 114 K, in the next step it counted as 2234 K above, and so on, five to six times more each step with the other sign.
That trace was gone after some steps. Another, at 7.98 s, went from -1.6e5 through 3.5e6 and -9.2e7 to 1.5e9 K in four steps. There the heat passed 2^19 K cells, the end of the whole numbers it is counted in, and was cut off at that: the pressure moved by the same 1.2e4 Pa and the gas's mean by the same 18 K, up or down, in each of the next steps, and
came to rest 34 K under its own saturation. The surface then met gas of 1e7 K, and in one step 0.03 kg went from the liquid's account to the gas's that no heat had evaporated: it stood as owed, below 0. So:

- one element of the wall did it, a cell or two at a time, not the surface;
- no heat of the liquid's layer was in it, and no change of sign of `dT`: the liquid took part only in answer to the pressure;
- the pressure, read once a step, and the flux did not swing against each other. No step bounds this, for the step is not in the formula. That the run went well on other meshes, with `-maxCo 1` or with `mixing` was luck: a small one is in the run on 80 cells, 477 Pa in one step at 12.4 s.

The cure: a cell over full has no gas, `w = max(1 - alpha, 0) V`, wherever a closed tank reads the share of a phase. Then `T_m` lies between `T1` and `T2` whatever they weigh, the slab relaxes towards the wall as 16.1 says, and nothing is left that grows.
The volume, the mass and the heat are booked as before: gas that is not there had none.

**A surface that forgot its age.** 14.3 moves the age of a layer by `(dT before/dT after)^2`, `dT` read where the layer has ended. In a corner between a wall and the surface lay a wisp of liquid, 1.5e-6 of a cell with 1.3e-3 of a cell's surface, with no whole cell behind it.
So it read its own temperature. It had condensed at saturation, `dT` was rounding, and its age went from 5159 s to the largest number there is, 1e10 s, in one step. The pieces of surface beside it took a share of that over (9.4), and the sum `S` of 9.5 with them, by 8 % in a step. The books
found a layer that lacked more heat than was ever conducted and took the excess off *every* age, by factors down to 0.8 and again in each step. So it was not a patch alone that was young: all of the surface became younger. With the other sign of the rounding the wisp would have been born new.
The cure: where no whole cell of the phase is met there is no `dT`, and the age is left as 9.4 brings it. In such a film the layer is as deep as the film, `D` of 9.2 is `L/2` whatever the age, so nothing of the film's own heat hangs on it.

**How far a step can move the pressure.** Not used by the program; the tests hold every step of 9.11's runs against it. The most a surface can pass in a step is what a layer of age 0 at its start does, with the liquid's coldest temperature right up to it:

    Q <= k dT A/sqrt(pi a) J,    J = int dt/sqrt(tau) from tau = 0 = sqrt(2/b) (ln(1 + sqrt(1 - e^(-2 b dt))) + b dt),   2 sqrt(dt) for b = 0

times `sqrt(N)` where waves mix (9.10), and the same with the gas's `k`, `a` and `dT` for the gas at the surface and at the wall, `Q_g`. For an ideal gas in a room `V` that the liquid's change of volume does not alter

    V dp/(gamma - 1) = Q_g + cp T_sat dm,   |dm| <= Q/L:    |dp| <= (gamma - 1)/V (Q_g + cp T_sat Q/L)

In the four cases of 9.11 on 64, 80, 96 and 104 cells along the tank, with `mixing` and without, 30 s, none stops now, and the largest step of the pressure is 0.24 of that, 211 Pa in the tank's 3 bar at most. Before, on 96 cells at 0.40 Hz, it was 201 times that, 3.3e6 Pa, and on 80 cells 477 Pa, half of it.
Seven runs at 0.29 Hz with `mixing` whose angle differs by 1e-5 to 6e-5 of itself lose 3.85 to 3.94 % in 60 s; before, six lost 3.83 to 3.94 and one 6.76.

*What it costs and moves.* Eight pairs by turns with the program before this, on a card that others kept at 99 %: the median 1 % faster in a box of 1.0 million cells and 16 % faster in 869 on 64 cells, single pairs from 25 % faster to 12 % slower. So nothing could be told; no kernel and no pass was added. A closed tank with phase change gives other
digits; where it does not break and no film is there, the same (`sealedNitrogenTank` rolled by 1 degree at 2 s). In K-Site only 887 moved by more than a point (9.9).

*What stays.* The cells over full themselves: 12.2. An age is still carried on by interpolation, and one of a whole cell behind which `dT` goes to 0 may still become very long; the books are one number for all the surface, so they would take it off the rest. No run here shows it.

## 15. Buoyancy

`"buoyancy": true` lets warm liquid and warm gas rise (Boussinesq). After the predictor, at every inner
face,

    u += -dt g_e (a rho_l beta_l (T_l - T0_l) + (1 - a) rho_g beta_g (T_g - T0_g))/rho

`g_e` is the frame's whole acceleration there, with the centrifugal and Euler parts, `a` and `rho` those
of the face, the bracket the mean of its two cells. `T0` is the phase's mean at the start; `beta_g` is
`1/T0_g`. For a fluid by its name `beta_l` is that of the saturated liquid at the starting pressure,
`(dp/dT)_rho/(rho (dp/d rho)_T)` of the equation of 13.2; else the case states `vof.phases[0].beta`. The volume does not
change: `beta` acts on the weight alone. The power of 9.4 counts it, so that liquid that sinks is not
taken for a surface that breaks. It is a kernel of its own, launched with the key alone.

A pressure that depends on the height alone balances layers of liquid at rest: 1 K warmer above than
below, nitrogen 0.2 m deep on 12.5 mm cells moves at 0.3 % of `sqrt(g beta dT H)` at most in 4 s. The same
halves side by side reach 0.7 of it.

| P6, a square of liquid, warm and cold side, Pr 0.71: mean Nusselt number | de Vahl Davis | 32 cells | 64 cells | bar at 64 |
|---|---|---|---|---|
| Ra 1e4 | 2.243 | 2.269 | 2.251 (0.3 %) | 3 % |
| Ra 1e5 | 4.519 | 4.693 | 4.561 (0.9 %) | 3 % |

The two walls agree to every digit printed: the runs are steady. In a ship's tank `Ra` is above 1e12 and
the layers at its walls are far thinner than a cell. There this gives the direction of the flow and
layers of temperature, not the heat that a wall passes: there is no wall law and no turbulence (10).
`ofgpu-vof` has no such force, so `verify` takes such a case with `-fine` only.

## 16. Walls that pass heat

`patches.<wall>.T` of the type `externalConvection` (`h`, `TInf`), the key `wall` (the wall's own heat,
`rhoCpDelta`, J/(m2 K), and `TStart`) and the key `"layer": "age"` make a wall one with a history. Once a
case has such a wall, every wall of it through which heat passes is solved here, once a step, after the
transport and before phase change, and the sweeps' own conduction to it is off. Without one nothing
is launched and nothing changes. Everything below is derived from the heat equation; nothing is fitted.

### 16.1 The layer

The fluid within a depth `L` of the wall, the cell beside it (with the next one inward if it is a cut cell
less than half full), is a slab with one wall at `T_w` and the far side insulated. What passes the far side
is known from the cells and is put in below. The slab's modes are `sin(x_n z/L)`, `x_n = pi (n + 1/2)`,
and what its mean lacks is

    T_w - mean = sum s_n y_n,   s_n = 2/x_n^2,   sum s_n = 1
    dy_n/dt = -(a x_n^2/L^2) y_n + dT_w/dt

so over a step with the wall moving by `dw`, evenly, and `z_n = a x_n^2 dt/L^2`, the slab takes per area

    rho cp L [ sum s_n y_n (1 - e^-z_n) + dw sum s_n (1 - (1 - e^-z_n)/z_n) ]

It is exact for any step and any past. An age alone, as at the free surface (9.2), would not do: a wall
that cools gives less than one held at its present temperature for as long. In a sketch of the scheme in one
dimension the age gave some 18 % too much by the time the wall had lost 57 % of its heat.

Sixteen modes a phase are kept (`src/wall.rs`). The first 4 are themselves. The other 12 are lumps; the
lump from `n = m` takes the modes `m` to `2 m - 1`, `m` = 4, 8, ... 8192:

    S = sum s_n over the lump,   x = 2 ln 2/(pi S),   its rate a x^2/L^2

That `x` makes a row of lumps give the half space's `2 sqrt(a t/pi)` in the mean over `ln t`; the error
swings about it by 1.04 %. The rest, 1.2e-5 of the slab, follows the wall at once.

| cell, liquid nitrogen (a = 8.8e-8 m2/s) | fastest lump, `L^2/(a x^2)` | slowest mode |
|---|---|---|
| 10 mm | 0.9 us | 460 s |
| 25 mm | 6 us | 48 min |
| 50 mm | 22 us | 3.2 h |

Below the first the heat of a step is too small by the missing modes, far under any step of this program.
Beyond the second the slab is at rest with its wall and the cells conduct as they would without a history,
so there is no longest time.

### 16.2 Counted once

The cells hold the heat; the modes only say how it lies in the slab. Before each step the modes are made to
agree with the cells: `sum s_n y_n = T_w - mean`.

- What the cell beyond conducted, a rise `f` of the slab's mean, went in at the far side: `y_n -= x_n (-1)^n f`
  for the four exact modes; a lump has as many of one sign as of the other. That is the flux the cells had
  already, taken from the same two temperatures.
- All else that moved the mean (flow, phase change) moved all of the slab alike: every `y_n` by one amount.

So a wall's flux is what the history says and nothing on top: the by-cell conduction to that wall is off,
and what the walls gave is the tank's gain to 0.15 % at worst (W5).

Conduction and the wall take turns in a step. After a change of the step the flux of a wall settles within
some steps: 4.4, 2.3 and 1.2 % at once on halving steps with `a dt/L^2` = 0.1, 0.05 and 0.025, with
`"layer": "none"` too. In a tank `a dt/L^2` is some 1e-5, and nothing is seen of it.

### 16.3 Wetting

Each phase has its modes on its share of the wall's face. Where the share grows, the new part has met fluid
of the mean temperature with no layer, `y_n = T_w - mean`, and the modes are the mean of the two by area. The
equations are linear, so that is exact for the sum of patches of any age. Where it shrinks the rest keeps
its own. A wall that is left forgets the phase.

### 16.4 The wall and what is outside

    C dT_w = q_out dt - (what the fluid takes),   q_out = q  or  h (T_inf - T_w)

`C` is `rhoCpDelta`: one temperature through the wall, none along it. The fluid's part is linear in `dw`, so the
step is solved, not iterated. The film sees the mean of an exponential over the step, so a wall alone is exact
for any step. Without `wall`, `C = 0`: the wall has the temperature at which it passes on what it gets.
A cut cell's wall has the cut's area.

Memory: 164 bytes an element (a cell's side on a wall; a cell in a corner of a box has three), 4 a cell beside
a wall and 16 a cell of the mesh; at 96 x 64 x 64 36 bytes a cell of the mesh in all.

### 16.5 Limits

- **The history stays on the wall while the liquid slides past.** Liquid that streams along a wall without
  uncovering it is taken as resting: too little heat where the stream brings new liquid.
- **No natural convection in the layer.** A real one stops growing once the flow along the wall has crossed
  it: in the exact solution of a layer that grows on an endless vertical wall the fluid moves at most at
  `u = c g beta dT t`, `c` = 0.130 at nitrogen's Prandtl number of 2.27 (worked out from
  the two equations, both of similarity form), and has gone the wall's height `H` after

      t = sqrt(2 H/(c g beta dT))

  Nitrogen at 1 atm (`beta` = 5.67e-3 1/K): **17 s** for 1 m and 1 K, 5 s for 1 m and 10 K, 53 s for 10 m and
  1 K, the layer then 1 to 4 mm. From then on a wall *held* at a temperature gives too little here, by about
  `sqrt(t_c/t)`: a fifteenth part after an hour for 1 m and 1 K. `"buoyancy": true` does not mend it on cells
  thicker than the layer. **This is an estimate of the size; it was not measured.**
- With a small `h` that does not matter under liquid: after an hour the resting layer still passes
  4.6 W/(m2 K), against an `h` of 0.05. In the gas it passes 0.057, no more than such an `h` itself, so there the
  heat of a dry wall is too small as well.
- **No boiling unless it is asked for** (17). Liquid nitrogen or hydrogen on a wall some kelvin above saturation
  boils and takes far more.
- One temperature through the wall: no foam with a history of its own, no conduction along the wall from its
  dry to its wet part.

### 16.6 Measured

`tests/wall.rs` and `w5` of `tests/closed.rs`.

| gate | bar | largest |
|---|---|---|
| W1, slab between a film (Biot 2) and a cold wall: flux at Fourier 0.02 to 2, both layers | 1 % | 0.09 % |
| W1, steady: what comes against what leaves, 20 steps before the end | 1 % | 0.12 % |
| the same in the last step, half as long as those before (16.2), not judged | - | 4.0 % |
| W2, wall alone, steps of 2 and 5 s | 0.1 % | 0.002 % |
| W3, wall held, 10, 25 and 50 mm, from 20 ms to 20 s | 3 % | 1.04 % |
| W3, the same from 2.5 s to an hour | 3 % | 1.04 %; at the hour -0.25, +0.91, -0.31 % |
| W3, wall with a heat of its own, both spans | 3 % | 1.01 %; at the hour -0.18, +0.41, -0.07 % |
| W3, the first step, 2 ms | - | held 0.08 %, own heat 0.35 % |
| W3, gas for 2 s, then liquid | 3 % | 0.94 % |
| W3, a full lying cylinder, R 0.1 m, cells of 22 and 11 mm, to 20 s | 3 % | 1.6 % |
| the same on 5.5 and 2.8 mm, after 20 s | 3 % | **4.4 and 3.9 %, missed** |
| W5, sealed tank rolling 4 degrees, 6 s (nitrogen, hydrogen; box, cylinder): energy against the walls' heat | 1 % | 0.15 % |
| W6, the graph against the kernels one by one | every bit | met |
| W6, speed without the keys, 393 thousand cells | 5 % | 0.2 % |
| W6, all six walls with a history against insulated ones | 5 % | 4.6 % by the least, **5.9 % by the median of 7, missed** |

**Waves up and down a warm wall.** The reviewer's runs, no gate: a slice of nitrogen 0.1 m wide and 0.05 m
deep, swayed at its first period of 0.374 s, both side walls held 1 K above the liquid. The reference has cells
of 0.1 mm, `"layer": "none"`, about a fifth of the thermal layer after 1 s and two
thirds of the viscous one. Heat of the walls, mJ, at 5, 10 and 20 s:

| sway | the reference | this layer on 5 mm cells | apart |
|---|---|---|---|
| none | 127, 181, 260 | 125, 177, 250 | -1, -3, -4 % |
| 0.2 mm | 146, 282, 527 | 168, 324, 574 | +15, +15, +9 % |
| 0.4 mm | 174, 378, 664 | 203, 394, 700 | +17, +4, +5 % |

The waves give the walls 2.0 and 2.6 times the heat of the liquid at rest, and the layer finds that on cells
ten times as thick as it is. Much of what is left is the reference's own error: on cells of 0.05 mm, a run that
got to 3 s, the 0.4 mm sway gives 85.5 and 124.6 mJ at 2 and 3 s, the reference 83.3 and 109.9, this layer 91.5
and 126.2 (+7 and +1 %). Some excess is to be expected: a strip that is covered again meets liquid from beside the
wall, warm already, and not the mean of the cells.

**In a fluid that conducts far better than it is viscous
the distance is large:** 58 % after 8 s at a Prandtl number of 0.02, where the warm layer slides with the liquid.
The cryogens have 1 to 3.

The round wall's reference is the heat equation's own expansion short of the axis,
`q = k dT (1/sqrt(pi a t) - 1/(2 R))`. Its misses come where the layer is as thick as a third of a cell and
more, and the cut cells have to conduct it on; the likely cause is their conduction, of first order (12.3). It
was not tested apart.

## 17. Boiling at the walls

`vof.phaseChange.boiling` `"poolBoiling"`; `"none"` is the default and launches nothing. It needs `vof.fluid` by its
name, gravity, some gas, and a wall that passes heat. Every such wall is then one with a history (16).

### 17.1 The curve

The flux of a wall whose temperature is `x` above saturation at its depth. From E. G. Brentari, P. J.
Giarratano and R. V. Smith, *Boiling Heat Transfer for Oxygen, Nitrogen, Hydrogen, and Helium*, NBS Technical
Note 317 (1965), pp. 16 to 19, who chose these from several against the measurements of the cryogens:

- nucleate, their 2.1 (Kutateladze), which comes to `q = A x^2.5`. `A` is taken at 9.80 m/s2 always: they find its
  changes with gravity small;
- critical, their 2.2 (Kutateladze): `0.16 lambda rho_v^(1/2) (sigma g (rho_l - rho_v))^(1/4)`;
- film, their 2.3 and 2.4 (Breen and Westwater) for a wall large against the bubbles, the vapour's properties at
  the film's mean temperature, no radiation;
- the least flux of film boiling, `0.09 lambda rho_v (sigma g (rho_l - rho_v)/(rho_l + rho_v)^2)^(1/4)`: Berenson's,
  as J. H. Lienhard and V. K. Dhir give it, J. Heat Transfer 102 (1980) 457, equation 3;
- between the critical and the least flux a straight line in `ln q` against `ln x`, after Berenson. **Only the abstract of
  his report was read** (MIT Heat Transfer Laboratory Technical Report 17, 1960), which says so.

Rohsenow (1952), Cooper (1984), Zuber (1959), Berenson's paper and the originals of Kutateladze and of Breen and
Westwater could not be opened. What is theirs here is as the two sources above print it.

**The least flux was a choice.** The Technical Note's own equation 2.6 has 0.16 and the vapour's density at the
film's temperature. Both were worked out and set beside the lines the Note draws before one was taken:

| least flux and its superheat, 1 atm | nitrogen | parahydrogen |
|---|---|---|
| drawn in the Note's figures 2.2 and 2.3 (read off, some 5 %) | 7.3 kW/m2 at 44 K | 6.8 kW/m2 at 23.5 K |
| 0.09, saturated vapour: used here | 8.4 kW/m2 at 68 K | 6.8 kW/m2 at 35 K |
| 0.16, vapour at the film's temperature: 2.6 as printed | 9.6 kW/m2 at 79 K | 6.2 kW/m2 at 32 K |
| 0.09, vapour at the film's temperature | 6.2 kW/m2 at 48 K | 4.2 kW/m2 at 21 K |

None meets the figures in all. The second is the one whose source defines both its constant and its densities. So
**the superheat at which a film collapses is uncertain by half**, and it is higher here than the Note draws it.

A later source puts much of that spread down to the wall's metal. F. Ahmad et al., Int. J. Heat Mass Transfer 263
(2026) 128625, equation 16 and figures 11 and 12, fit it to measurements of cryogens (the factor of the metal is read
off figure 12):

| superheat of the least flux, 1 atm | copper | aluminium | stainless steel | here |
|---|---|---|---|---|
| nitrogen, their fit | 35 K | 50 K | 71 K | 68 K |
| nitrogen, measured points of their figure 11 | 20 to 53 K, metals together | | | |
| parahydrogen, their fit | 13 K | 23 K | 31 K | 35 K |

So the curve here is that of a wall of stainless steel. On aluminium or copper the film lasts longer as the wall
cools, and a wall between the two superheats gives less heat than here. Their equation 21 gives 7.9 kW/m2 for the
least flux of nitrogen on a large copper wall, against 8.4 here.

The rest against the same figures, 1 atm:

| | nitrogen | parahydrogen |
|---|---|---|
| critical flux, W/m2 | 1.98e5 (figure 2.0e5; the usual range is given as 1.6e5 to 2.0e5) | 8.84e4 (8.8e4) |
| critical fluxes measured, marked there | 2.2, 2.0, 1.55, 1.25, 0.83e5 | 9.8, 5.0e4 |
| nucleate line | 11 % low | 24 % low |
| film at 100 K | **26 % low** | **31 % low** |
| film at 300 K | **23 % low** | 4 % high |

The film's line was worked out here and again by hand, for hydrogen at 30 K from round values of its properties:
5 % apart. The Note's line is
for a heater of 1 cm, whose own term adds 8 and 13 %; the rest was not explained. The Note itself calls the
curves perhaps good enough for many design studies. Measurements lie a factor of two or three apart, more in
nucleate boiling, where the surface's roughness alone can change `h` fourfold.

The device reads tables (`src/boiling.rs`): 65 nodes over `ln p` with cubics between, 64 over `ln x` for the film.

### 17.2 With the wall's history

Saturation at the wall is that at `p + rho g d`: `p` the gas's, `g` the effective gravity of the moment, `d` the liquid
above, found on the way of 17.3.

- **Up to the critical superheat** the liquid touches the wall and takes the larger of what its layer conducts (16.1) and
  the curve, and no more than the critical flux. The two are not added: a bubble takes its heat out of the
  layer.
- **Beyond it** the curve alone: in transition and film boiling vapour lies between.

If at no time of the step the curve was the larger, the step is that of 16, to the bit.

The wall's temperature goes through the step by exponential steps, each exact for a straight line, in which the
superheat moves by 3 % at most; so a small `rhoCpDelta` on the steep branch is stable, and a wall goes from
film to nucleate boiling within one step of the flow if it has to. A wall without heat of its own goes to
its balance on the branch it is on.

What the liquid takes is one number, out of the wall's own heat and what comes from outside. It first brings
the cells of the slab to saturation at their depth; the rest is vapour. So nothing is counted twice, and the modes
get none of it:

- while liquid touches, they go on as if conduction alone ran, and the next step fits them to the cells
  (16.2). When boiling ends the layer has the age since the wall was wetted, though bubbles have stirred it: too
  little heat then, for a time;
- under a film they are 0, no layer at all. Liquid that comes back to the wall starts anew.

### 17.3 Where the vapour goes

From the wall's cell a march goes up against the effective gravity, cell by cell, and slides along what is in its
way, to the last cell of liquid under the gas. There the liquid is taken off, and the gas gets the vapour, in
the same step. Bubbles cross a tank in a second or so and a step is some 10 ms, so **the vapour comes that much too
early**, does not stir the liquid on its way, and does not condense in liquid that is colder.

Under a roof with no gas above, the march ends at the highest cell it can reach, and the vapour makes a pocket there.
None is lost. A tank with no gas at all is refused at the start.

Mass and heat are carried as whole numbers (2^-50 cell). The vapour counts in `evaporatedMass` and in `borPerDay`;
`wallBoiled` is its part.

### 17.4 Limits

- One curve for every wall: the Note finds the measurements on orientation at odds, with far less heat from a wall
  that faces down. Here a roof under liquid boils like a floor.
- Saturated liquid at rest: no effect of colder liquid or of the flow on the critical flux and the film.
- The curve below a hundredth of 9.80 m/s2 stays that at a hundredth.
- **In liquid colder than saturation the amount that boils depends on the cells**: the heat first brings the cells at the
  wall to saturation (17.2), and larger cells hold more cold liquid. A closed tank whose pressure rises has such
  liquid. Nitrogen in a box of 1.2 x 0.8 x 0.8 m, rolling 6 degrees for 5 s, its walls at 120 K at the start: 403,
  511 and 592 g on 24, 48 and 96 cells, the pressure up by 0.33, 0.41 and 0.46 bar, while the heat from the walls is
  the same to 2 %. With the pressure held by a vent it is 1891 and 1877 g on 24 and 48 cells.
- Measured for oxygen, nitrogen, hydrogen and helium. For methane and carbon dioxide it is the same formulas and
  no comparison.

### 17.5 Liquid hotter than saturation

Liquid above saturation at its depth boils by itself from some superheat on; that is not solved.
`vof.phaseChange.bulkSuperheat` (2 K) is how far this may go: **a limit of use, not a property of a liquid**. More
is refused at the start. In a run it is told once, at the first step in which it is found; the depth is then that
below the mean height of the surface of the step before.

### 17.6 Measured

`tests/boiling.rs`, and `b3` of `tests/closed.rs`.

| gate | bar | largest |
|---|---|---|
| W4, the device's curve against the formulas worked out in the test: 5 superheats, 101325 and 150000 Pa, 3 to 20 m/s2, nitrogen and hydrogen | 1 % | 0.97 % (hydrogen, 1.5e5 Pa); at the start's pressure 0.06 % |
| W4, against the Note's figures | 10 to 25 % | six of twelve **missed**, 17.1 |
| B2, wall that cools from 30, 60 and 100 K above through the branches, 300 to 20000 J/(m2 K): T against the curve integrated in the test, over the start's superheat | 1 % | 0.20 % |
| B3, sealed tank rolling 4 degrees, 6 s, walls that start in nucleate or film boiling (nitrogen, hydrogen; box, cylinder): energy | 1 % | 0.13 % |
| B3, its mass at the end, over the gas's | 1e-6 | **1.5e-6 to 8.1e-6, missed** |
| the same tank without boiling | 1e-6 | **7.3e-6, missed** |
| B4, open tank: the walls' heat against the vapour's and what the phases hold | 1 % | 0.0003 % |
| B4, liquid under a roof, 5.8 kg over 3.7 g of gas: mass at the end, over the gas's | 1e-6 | **6.2e-6, missed**; 7.8e-6 without boiling |
| B5, superheat of the liquid at its depth | 5 mK | 1 mK |
| the graph against the kernels one by one | every bit | met |
| 19 cases without the key against the version before | every byte | met |

The misses of mass are the liquid's f32 rounding (14.2), which weighs on a gas a hundred to a thousand times
lighter: 4e-8 of what is in the tank at most.

Speed, 393 thousand cells, another program on the card throughout: without the key within 1.2 % of the version
before, both ways. With it, in a hydrogen tank whose walls start 2.8 K above, a step takes 31 % longer. The burst of
vapour needs up to 24 substeps of the transport in place of 4; with walls near saturation the two
could not be told apart.

## 18. Loads on the tank

`vof.loads` and `vof.pressurePoints`. Everything is summed on the device, and a row a step goes into a ring of its own
beside the history's. Without the keys no kernel is launched and every byte is the same.

### 18.1 The time of a row

The pressure that a step solves for belongs to the surface, the frame and the pose at the step's start (6.1), so `t` is
that time and `dt` the length of the step that follows. Velocities are those the projection has just left.

### 18.2 The pressure at a wall

The solver's p lacks the weight: the total pressure is P = p + rho (Phi - Phi0), with Phi the potential of gravity and
of the frame's acceleration and spin. In a cell with a surface P is known on the surface, p + rho phi_i.

**Flat walls, the sides of a box and plates.** From the cell's middle P goes to the wall's face with its gradient: the
potential's, that of the Euler and Coriolis forces (4.2), and -rho Du/Dt from the change that the last kick made. The
speed along the normal falls to nothing at the wall, so half of that part counts. In a cell with a surface the weight is
the liquid's below the surface and the gas's above, a mean over the face.

**Walls that cut cells.** The force of a cell on the wall along d is A [a_lo P_lo - a_hi P_hi + cap (dP/dx)_forces h], a
the closed shares of its two sides, cap the open part of its volume. P at the two sides is what the predictor and the
projection took it for, the density of the surface's force included. Then the sum over the cells is exactly what the
fluid's momentum did not get, and nothing is lost at the wall. With a straight line from the cell's middle in its place
the balance of 18.4 was off by 3.6 % in a round tank, falling only with the cell's size; it is now 0.7 %.

**Plates.** The load is the difference of the two faces, by plate.

**Moments** are the sum of r x f with r from `about`. In a cut cell r goes to the cell's middle, not to the wall in it.
For one cell the arm is up to half a cell off, of either sign; in the sum these cancel. About the centre of a sphere, and about
a cylinder's axis, the pressure has no moment at all: what is found in violent rolling is, rms, 0.03 to 0.16 % of the mean force times the
radius, on 48 to 16 cells across.

**Friction** is the stress that the predictor itself uses at the wall, 2 mu u/h. The layer at a wall is thinner than a
cell in any tank of use, so this is too small, and **no figure for the friction in a real tank**.

**Gauge.** The level is the mean pressure on the open sides; without one, the mean over the cells of gas alone; in a tank
quite full, the mean over all cells. In a closed tank the gas's pressure pushes on all walls alike, sums to nothing on a
whole tank, and is left out by patch too; the column `gasPressureLeftOut` has it, to add it times a patch's area.

### 18.3 The impact of a wave

**The pressure of an impact depends on the step and on the cells.** A crest that meets a wall loses its speed within a step,
and the pressure is its momentum over that time; on finer cells the crest is sharper and the peak higher, without a limit. What
holds is the impulse. The model has neither of the two things that bound the peak in a tank: **a pocket of gas that is
pressed together, and sound in the liquid**. The end of a run therefore tells for each point how many steps in a row were above
half of the largest value: with one or two the figure is the step's, not the wave's.

### 18.4 The force against the momentum

A check that needs no other program. In the tank's axes, with m the mass, S its first moment, M the momentum:

    F = m g_eff - om' x S - om x (om x S) - 2 om x M - dM/dt - what leaves through open sides

The left side is summed over walls, the right over cells. `forceBalance` is the largest size of the mean of the
difference over a window of one natural period, over the mean size of F in the run; then the same for the run as one
window. Single steps differ by more, since the transport moves momentum between the two times of a step.

### 18.5 Measured

`tests/loads.rs`.

| gate | bar | largest |
|---|---|---|
| L1, box at rest, closed or open, level on a face or in a cell: force and moment against the weight | 1e-6 | 2.9e-7 |
| L1, lying cylinder with round heads, with a plate and without | 1e-6 | **1.2e-6, missed** |
| L1, pressure at points of a box | 1e-5 | 2.3e-6 |
| L2, box that stands 15 degrees aslant, box that speeds up at 2 m/s2: force | 1e-4 | 2.9e-8 |
| L2, pressure at a point of the wall | 0.5 % | 0.06 % |
| L3, sway of 2 mm at 0.6, 1.2 and 1.4 of the first frequency against linear theory of the two layers: size of the force, phase | 5 %, 0.05 rad | 50 cells: 0.01, 1.9, 2.7 %, at most 0.038 rad; 100: 0.03, 0.7, 1.2 %, 0.012 rad |
| L3, moment of the same about a point off the middle | 5 %, 0.05 rad | 50 cells: 0.02, 1.6, 2.1 %, at most 0.014 rad; 100: 0.03, 0.5, 0.7 %, 0.004 rad |
| L4, `forceBalance` in a box, a round tank, a box with a plate, rolling 8 degrees | 1 % | 0.95 %, 0.53 %, 0.63 % |
| L9, moment of the pressure about the centre of a sphere and about a cylinder's axis, rolling in two axes, 24 cells: rms over the mean force times the radius | 0.2 % | 0.067 %, 0.043 % |
| L6, the graph against the kernels one by one; the history with the keys and without | every bit | met |

L1: the loads follow 18.4 to 1e-7. The rest is the motion of the resting liquid in f32, 1e-6 of g; it stays there, 6e-7
after 20 s.

L3: with rho1, h of the liquid and rho2, H - h of the gas, a mode k is b'' = -k (rho1 - rho2) (g b + c x'') / (rho1 coth(k h) +
rho2 coth(k (H - h))). The gas counts. At 1.4 the waves' push and the ground's nearly cancel, what is left is 0.09 of the force
of the liquid frozen, and a theory of the liquid alone is 9 % off there. The first reference of this gate was that one, and missed
the bar by it (11 and 9.9 %): the fault was the reference's, not the solver's.

L5, SPHERIC benchmark 10, lateral impact of water (A. Souto-Iglesias, E. Botia-Vera; https://www.spheric-sph.org/tests/test-10):
a tank of 0.9 m rolling at 0.85 of the first period, the first four peaks at one sensor in 102 runs. The archive can be
downloaded by all and states no licence, so nothing of it is in this repository; `UF_SPHERIC10` tells the test
where it is. Five runs on each mesh, maxCo 0.5 to 2, mean and deviation, kPa:

| peak | measured | 48 cells | 96 | 192 |
|---|---|---|---|---|
| 1 | 3.71 +- 0.73 | 3.29 +- 0.03 | **7.49 +- 0.91** | **10.4 +- 0.9** |
| 2 | 4.82 +- 1.50 | 4.82 +- 0.32 | 7.81 +- 3.31 | 7.20 +- 5.98 |
| 3 | 4.69 +- 1.71 | 5.06 +- 1.35 | 6.77 +- 3.79 | **10.1 +- 11.1** |
| 4 | 4.64 +- 1.32 | **8.02 +- 2.17** | 3.54 +- 1.03 | 6.70 +- 7.04 |

The bold ones are more than two measured deviations off: **missed**. The 48 cells are no better: a coarse mesh blunts the
peak, and it grows with the cells as 18.3 says. The pressure summed over the first impact (2.3 to 2.6 s) is 1.05 to 1.06, 1.05 to 1.06 and
0.89 to 0.95 of the measured. **Do not quote a peak pressure from this solver.**

Speed, 393 thousand cells, bar 5 %: **no difference could be found** with the keys on, in 44 pairs of runs with and without them,
taken in two series on an open and a held box while other programs used the card. The medians of the pairs were 0.97 to 1.04.
Single pairs scatter, the middle half of one series from 0.64 to 1.43. Twenty launches more of `loadFluid`, the one kernel that reads every
cell, took 0.03 ms each of a step of some 4 ms. Without the keys the step has the same kernels as before; eight pairs
against that version gave 1.00.

## 19. A map of many voyages

`map` (`src/map.rs`) solves a case at every combination of ranges of its numbers. No equation is added: a row is a run of the case
with its numbers changed in the JSON, and gives the same bytes as that case run by itself (M1).

### 19.1 Side by side

What a run costs beyond its steps, one of 48 x 32 x 32 cells on a quiet card:

| | a process of its own | in the map |
|---|---|---|
| CUDA and its context | 0.2 to 0.4 s | once |
| the kernels, the memory, the fields | 0.05 s | 0.05 s |
| a tank that is not its box: its shares, on the host | 0.07 s | 0.07 s |
| its first natural frequency and its surface at rest, on the host, twice | 0.3 to 0.5 s | once for each fill |
| 10 s of a voyage in a box, 350 steps | 0.25 s | 0.25 s |

So the runs share one process and one context. Each has a stream, a copy of the kernels' module (its constants are the run's) and
a graph of its own, and a thread of the host that sleeps while the card works. What is asked of the tank's shape alone (`Tank::still`,
`Tank::filled`) is kept for the process. Side by side the runs fill the gaps that the short kernels of a small mesh leave.

Rows an hour, 12 runs of 10 s each, on an RTX 5070 Ti that other work shared (no window long enough to measure all of it on
a card at rest; the load is what the card showed just before, where it was read):

| tank, cells, load | processes 1 / 2 / 4 | map 1 / 2 / 4 / 8 |
|---|---|---|
| box 24 x 16 x 16, 0 to 10 % | 4908 / 5148 / 7909 | 9526 / 12367 / 13584 / 11377 |
| box 48 x 32 x 32, light | 2542 / 3857 / 5566 | 5542 / 6195 / 6164 / 6338 |
| box 64 x 40 x 40, light | 1545 / 3144 / 4242 | 4293 / 5444 / 4913 / 6513 |
| box 48 x 32 x 32, 95 % | 1149 / - / 3492 | 2203 / 2421 / 2497 / 2682 |
| cylinder 48 x 32 x 32, 90 to 98 % | 398 / - / 906 | 471 / 587 / 817 / 674 |

Again by the gate's own runs (M3: a rolling box, 9 s, the card shared), map 1 / 2 / 4 / 8 and one process after another:
24 x 16 x 16 cells, 6394 / 7211 / 7273 / 7476 and 1863; 48 x 32 x 32, 3635 / 4579 / 4964 / 5115 and 1623; 64 x 40 x 40,
2449 / 3015 / 2871 / 3959 and 1788.

One process with 8 side by side is the default. Up to 48 x 32 x 32 cells 8 were between 17 % slower and 44 % faster than 4, in the
middle 3 % faster; on 64 x 40 x 40 they were 33 % to 46 % faster every time. Against one process after another that is 2.2 to 4.2 times on a
lightly loaded or shared card. On a card that is full of other work four processes got 1.3 to 1.4 times the rows of the map, probably
since the card is shared out by process; the map is not made for that.

A run for which there is no room on the card beside the others is put back, and one fewer goes on.

**A tank in which nothing moves is solved once.** Rows whose harmonics all have the size 0 and that differ in nothing but periods, phases or `rampTime` are one run: the first of them is solved, and the others take its figures, and with
`-histories` its files. `sameRunAs` in `map.csv` has the number of its row. `-check` counts the runs, not the rows. That is the same as solving each: a harmonic of size 0 adds nothing to the motion, and since numerics 13 its period no longer bounds the step. `-verify` takes none of the others.

### 19.2 The figures

- `fill` is a share of the tank's volume; its height is found by halving with the quadrature of 12.1, and written into the case with nine
  digits as the top of the liquid's box.
- `meanRate` is the mass that left the liquid over the time of the run. `borPerDay` is 100 x 86400 s times that rate over the mass at
  the start; in a closed tank with a vent it is of what the vent let out, and in one without there is none.
- `peakRate` is the largest of (m(t) - m(t - T))/T over all rows t >= T, T the first natural period (the longest, mostly that of the longer way), m straight between rows. The rate of a
  single step is no figure: it carries the rounding of the volume.
- `largestAreaRatio` is the largest area through which heat passes (9.2) over the area at rest; without phase change the
  area of the gradient of the fraction.
- `brokenShare` is the time for which 9.4 finds breaking over the time of the run.
- `breakingRatio` is the largest value of that of 9.4, and `liquidHeight` how high the liquid stands at the start above the tank's lowest point.
- `layerMixing` is the mean of time of the `N` of 9.10; without `mixing` there is none.
- `largestForce`, `largestMoment` and `forceBalance` are those of 18; no peak of a pressure, which has no limit as the cells shrink (18.3).

`trust` is `no` where one of these holds: the surface broke (9.4: a factor of two at best); a closed tank boiled at its walls while
its pressure rose (17.4); the run is shorter than five natural periods; liquid passed saturation at its depth by more than
`bulkSuperheat` (17.5); more than 0.1 % of the liquid spilled; a step ended short of the pressure's tolerance. It speaks of the evaporation.
A `yes` says that none of these was seen, not that the figure was compared with an experiment. `nearBreaking`, where the surface did not break but `breakingRatio` passed 0.5, stands in
`warnings` and leaves `trust` as it is: most such rows hold on finer cells too (9.4), and a mark on all of them would soon be read by nobody.

### 19.3 Which rows are checked

By the figure the map is about, `borPerDay`, else `evaporatedMass`, else `largestForce`, else `largestAreaRatio`: the largest, the middle one of
the order, then the row nearest to breaking, then the next largest. Nearest to breaking is the row with the largest `breakingRatio` among
those that did not break; where all broke, the one that broke for the shortest time. Without phase change there is no such ratio, and it is the row with the largest `largestAreaRatio`.

### 19.4 What a start refuses

A start's refusals that need no card stand before the card is touched (`solver::check`), and `-check` gives them: rooms that
share no opening (12.6), a tank with no gas for its pressure or its vapour, liquid too warm at its depth (17.5), a pressure point far from any wall. It also gives the natural period at each fill, by 12.4 with the plates
in it as a run has it, and how many of them the run is long; then the period along and across the ship, and which is the longest. A slice has one.

### 19.5 Measured

| gate | result |
|---|---|
| M1, 24 combinations on 24 x 16 x 16 cells against 24 cases written by hand: `tankHistory.csv` and `tankLoads.csv` | every byte |
| M1, the figures of the rows worked out again from those files | mass, steps equal; the others to 1e-9, `borPerDay` 1e-4 (the density's digits in the test) |
| M2, killed after some rows, a line cut short put at the journal's end, started again: `map.csv`, `map.md` | every byte |
| `fill` 0.15, 0.5, 0.85 of a box and of a cylinder with round heads, against the closed forms | 7.9e-5 of the tank at most (a box: exact) |

## 20. A sea

`vof.motion.spectrum` (`src/sea.rs`) makes the tank's motion from a sea state and the ship's response. All of it is done on the host before
the run and becomes the rows of a motion table; the device has its splines (2.2) and knows nothing of a sea.

### 20.1 The spectrum

JONSWAP (Hasselmann and others 1973), with `x = f/f_p`, `f_p = 1/Tp`:

    S(f) ~ x^-5 exp(-1.25 x^-4) gamma^r,   r = exp(-(x - 1)^2/(2 s^2)),   s = 0.07 for x <= 1, 0.09 above

scaled so that its integral is `Hs^2/16`. `gamma` is 3.3 unless stated. The integrals are Simpson's, in parts at `x = 1`.

### 20.2 The harmonics

    zeta(t) = sum a_n cos(2 pi n t/R + e_n),    a_n^2/2 = the integral of S over the frequencies nearest to n/R

- **`R`, the time after which the series comes again**, is `duration` (`run.endTime` unless stated), so nothing repeats within a run. The
  band of the harmonics has 64 of them at least: where `duration` is too short for that, `R` is `64/(f_high - f_low)`, longer than the run.
- The band is that of the ship's table, within `0.4 f_p` and `10 f_p`, beyond which lies 0.01 % of the energy. The outermost harmonics take
  what is left up to its ends. The energy outside the table moves nothing; its share is printed, and above 5 % the case is refused.
- `e_n = 2 pi u(seed, n)`, `u` the n-th number of SplitMix64. The phase belongs to `n`, so one seed at two heights is one sea scaled; another
  `duration` or `Tp` gives another sea.
- **The amplitudes are not drawn.** Every seed then has the stated `Hs` over a whole `R`, and what differs between seeds is how the waves
  meet. In a real record of that length `Hs` itself would vary too, by some percent at 100 `Tp`: the spread over seeds is a little too small.

### 20.3 The ship

The table has for periods and headings the amplitude `A_j` and phase `p_j` of the six motions, a metre of wave amplitude. A wave
`a cos(w t + e)` at the point the table speaks of, `vof.motion.centre`, gives

    q_j = a A_j cos(w t + e + p_j)

so a positive phase leads the wave's crest. The ship's axes are forward, port, up; rotations follow the right hand (roll: port up;
pitch: bow down; yaw: bow to port). The heading is the direction the waves go to, from forward towards port: 180 is head seas, as in ITTC
7.5-02-07-02.1. In the case x is forward and

| gravity along | port | up | ry, rz of the table |
|---|---|---|---|
| -z | y | z | pitch, yaw |
| -y | -z | y | yaw, -pitch |
| -y, 2-D: a slice across, seen from ahead | x | y | -, roll |

Between rows the response is linear in period and heading in its parts `A cos p` and `A sin p`. A phase that passes 360 degrees or a response that
passes zero makes no jump that way; between rows whose phases are `d` apart the middle one is low by `1 - cos(d/2)`, 3 % for 30 degrees.
The three angles are taken as those of 2.2, whose order matters to second order alone.

What this leaves out: way on the ship (the table's period is both the wave's and the encounter's), a spread of directions, and
any response that is not proportional to the wave, such as the damping of a large roll. The tank's fluid does not act back on the ship.

### 20.4 The table

20 rows a shortest period of the harmonics, times a start of `10 s^3 - 15 s^4 + 6 s^5` over `rampTime` (`Tp` unless stated), and eight rows
more than `duration`, for a natural spline errs at its end. The second derivative of the spline is low by `(w dt)^2/12`, 0.8 % at the shortest
period and 0.05 % at four times that. A step of the run is half a row at most, a fortieth of the shortest period, as for harmonics (6).
A table of a ship that goes down to very short periods therefore costs steps.

Three hours of sea with a ship's table down to 1 s are 216,000 rows of 10,000 harmonics.

### 20.5 What is printed

Twice the standard deviation of each motion, from the harmonics, `2 sqrt(sum a_n^2 A^2/2)`; the largest acceleration of the middle of the tank until the run ends
at the rows of the table, in the tank's frame, `R^T s'' + w' x r + w x (w x r)`, without gravity; and the run's length in `Tp`.

The largest value in a sea of N waves grows as `sqrt(2 ln N)` times the standard deviation (narrow band, Gaussian): 3.0 at 100, 3.7 at
1000. Below 100 `Tp` the run is marked (`underHundredTp`, and `trust` is `no`): ITTC 7.5-02-07-02.1, section 2.13, has 50 encounters as the
lower limit of a test in irregular waves, 100 as the standard and 200 as excellent. That a peak period stands for an encounter is this
project's reading. A sloshing load is not linear in the wave and its largest value settles later still: use seeds.

### 20.6 Measured (`tests/sea.rs`)

| gate | bar | result |
|---|---|---|
| S1, the wave of the table (a ship that follows it), four seas of 60 to 100 `Tp`: variance | 3 % | 0.01 to 0.23 % |
| S1, its peak period; and by the mean over S^4 | 3 % | 0 to 0.8 %; 0.03 % at most |
| S1, energy period of gamma 3.3 against 0.903 `Tp` | 1 % | 0.12 % at most |
| S2, variance of the roll of three ships against the integral of `S A^2`, 200 `Tp` | 3 % | 0.3 to 1.2 % |
| S3, one harmonic against a table by hand, all six motions, the three lies of the axes | 1e-9 | 1e-14 |
| S4, a run in a sea and that of its table; the same seed again | bytes | the same |
| the largest acceleration against second differences of the point's path | 2 % | 1.0 % |

The variance falls short by what lies outside the table; the roll by the straight lines between the ship's rows.
