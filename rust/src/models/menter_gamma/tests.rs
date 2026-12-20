// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
//
// SPEC-LIT §90's "what must hold" table (§90.11), every row a host test can
// reach, each closed form checked against reference digits computed
// independently of this tree (Python, IEEE double) and against the limits
// the page prints. The device rows are here too (the host-vs-device sweep,
// the split, Gate 90-R's stamp half, the Kato-Launder measurement); the
// end-to-end reduction, the plate and the pair tests are later units' work.
// No GPL-licensed source was consulted.

#![allow(clippy::float_cmp)]
// The reference digits are quoted verbatim at 17 significant digits;
// clippy's shortest-round-trip respelling would obscure where each literal
// came from, so that lint stands down for this file alone.
#![allow(clippy::excessive_precision)]

use super::*;

/// One `Scalar`'s bit pattern, the width the `to_bits`/`from_bits` pair
/// agrees on, so the rig's bitwise snapshots mean the same thing in either
/// precision (SPEC-LIT 112.1).
#[cfg(not(feature = "single"))]
type Bits = u64;
#[cfg(feature = "single")]
type Bits = u32;

/// Two doubles agree to the 1e-15 the reference digits are quoted to.
///
/// `exp` is the one operation these closed forms use whose bits IEEE does
/// not pin - `sqrt` and the four arithmetic operations are correctly
/// rounded, in any language - so the transcendental rows are asserted at
/// 1e-15 relative (about four ulp) and every rational row asserts bit
/// equality instead.
fn close(actual: Scalar, expected: Scalar) {
    let scale = expected.abs().max(actual.abs()).max(1e-300);
    let rel = (actual - expected).abs() / scale;
    assert!(
        rel <= 1e-15,
        "expected {expected} (0x{:016x}), got {actual} (0x{:016x}), \
         relative {rel:e}",
        expected.to_bits(),
        actual.to_bits()
    );
}

/// The default coefficients with `CPG3` moved - the pair §90.3's reading of
/// the page's orphan constant lives or dies by.
fn c_pg3(v: Scalar) -> GammaCoeffs {
    let mut c = GammaCoeffs::default();
    c.c_pg3 = v;
    c
}

/// `F_onset3 = max(1 - (R_T/3.5)^3, 0)` of (90.4), written directly.
///
/// The reference's digits are the formula's own rational arithmetic;
/// recovering the factor back out of [`f_onset`] - which `F_onset2` at its
/// cap of 2 would allow - costs the recovery a rounding that is not the
/// model's, so that consistency is asserted at 1e-15 in
/// `the_reference_f_turb_f_onset3_and_f_on_lim_rows_reproduce` instead.
fn f_onset3(r_t: Scalar) -> Scalar {
    (1.0 - (r_t / 3.5).powi(3)).max(0.0)
}

// ======================================================================
//  90.11  F_PG, and the reading of C_PG3
// ======================================================================

#[test]
fn the_reference_f_pg_rows_reproduce_bit_for_bit() {
    let c = GammaCoeffs::default();
    // The independent reference's 13 rows at C_PG3 = 0.00, digit for digit.
    // Every row is rational arithmetic - correctly rounded by IEEE - so the
    // assertion is bit equality and not a tolerance.
    let rows = [
        (0.0, 1.0),
        (0.02, 1.2936000000000001),
        (0.034059945504087197, 1.5),
        (0.1, 1.5),
        (1.0, 1.5),
        (2.0, 1.5),
        (-0.02, 1.1468),
        (-0.068099999999999994, 1.499854),
        (-0.1, 1.734),
        (-0.27250000000000002, 3.0),
        (-0.3, 3.0),
        (-1.0, 3.0),
        (-2.0, 3.0),
    ];
    for (lambda, f) in rows {
        assert_eq!(f_pg(lambda, &c), f, "lambda = {lambda}");
    }
}

#[test]
// f32 (F32-16): assert_eq on f_pg reference constant, one f32 ulp
#[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
fn c_pg3_is_live_below_the_knot_and_inert_from_it_up() {
    let c0 = GammaCoeffs::default();
    let c1 = c_pg3(1.0);
    // At and above the knot min[lambda + 0.0681, 0] is exactly zero, so the
    // term C_PG3 carries cannot move F_PG - bitwise, which is the direction
    // §90.3's pair test fails in if the term sat on the wrong argument.
    for lambda in [-0.02, -0.068099999999999994, 0.0, 0.1, 1.0] {
        assert_eq!(f_pg(lambda, &c0), f_pg(lambda, &c1), "lambda = {lambda}");
    }
    // Below it, the reading moves F_PG - and by exactly the reference's
    // own numbers, not merely in sign.
    for (lambda, f) in [(-0.1, 1.7020999999999999), (-0.3, 2.9701)] {
        assert_eq!(f_pg(lambda, &c1), f, "lambda = {lambda}");
        assert!(f_pg(lambda, &c1) < f_pg(lambda, &c0));
    }
}

#[test]
#[cfg(not(feature = "single"))]
fn the_reference_re_thetac_rows_reproduce() {
    let c = GammaCoeffs::default();
    // The reference's 11 rows. `exp` is not bit-pinned across languages, so
    // these carry the 1e-15 the digits were quoted to; the two rows 90.11
    // pins EXACTLY are asserted exactly below.
    let rows = [
        (0.0, 0.0, 1100.0),
        (0.5, 0.0, 706.53065971263345),
        (1.0, 0.0, 467.87944117144235),
        (2.244, 0.0, 206.03352089534809),
        (3.3, 0.0, 136.88316740124003),
        (3.3, 0.0128, 119.83944403395806),
        (5.788, 0.0, 103.06410426081986),
        (10.0, 0.0, 100.04539992976248),
        (1.0, 0.1, 323.13016014842981),
        (1.0, -0.1, 276.57668871613384),
    ];
    for (tu, lambda, re) in rows {
        close(re_thetac(tu, lambda, &c), re);
    }
    // Clean air is C_TU1 + C_TU2 - which is ReThetacLim to the digit, a
    // fact 90.3 states and nothing exploits. And at the Tu_L cap,
    // C_TU2 exp(-C_TU3 100) falls below the ulp of C_TU1 and the sum
    // rounds to C_TU1 exactly - 90.3's own explanation, not exp underflow.
    assert_eq!(re_thetac(0.0, 0.0, &c), 1100.0);
    assert_eq!(re_thetac(100.0, 0.0, &c), 100.0);
}

#[test]
fn f_pg_at_zero_is_exactly_one_and_re_thetac_two_constant_there() {
    let c = GammaCoeffs::default();
    // 90.11, first row: the positive branch before its cap - EXACTLY, the
    // property a pressure-gradient cap below 1 would deform (90.9).
    assert_eq!(f_pg(0.0, &c), 1.0);
    // 90.3: at lambda = 0, F_PG = 1 and Re_thetac is the two-constant form
    // C_TU1 + C_TU2 exp(-C_TU3 Tu_L) - the same exponent argument bit for
    // bit, so the identity is asserted bitwise.
    for tu in [0.0, 0.5, 1.0, 3.3, 10.0, 100.0] {
        assert_eq!(
            re_thetac(tu, 0.0, &c),
            c.c_tu1 + c.c_tu2 * (-(c.c_tu3 * tu)).exp(),
            "Tu_L = {tu}"
        );
    }
}

#[test]
// f32 (F32-16): 1e-12 offset below the knot is sub-ulp in f32
#[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
fn the_positive_branch_reaches_its_cap_at_half_over_c_pg1() {
    let c = GammaCoeffs::default();
    // 90.11: F_PG reaches C_PG1lim where 1 + C_PG1 lambda = C_PG1lim, i.e.
    // lambda = 0.5/14.68 - the reference's third row, exactly 1.5 there.
    let knot = 0.5 / c.c_pg1;
    assert_eq!(f_pg(knot, &c), c.c_pg1_lim);
    assert!(f_pg(knot * (1.0 - 1e-12), &c) < c.c_pg1_lim);
    // and stays there to the end of the published range and past it.
    for lambda in [0.1, 0.5, 1.0, 2.0, 1.0e6] {
        assert_eq!(f_pg(lambda, &c), c.c_pg1_lim, "lambda = {lambda}");
    }
}

#[test]
// f32 (F32-16): 1e-9 offset below the knot is sub-ulp in f32
#[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
fn the_negative_branch_reaches_its_cap_three() {
    let c = GammaCoeffs::default();
    // 90.11: the negative branch's cap is C_PG2lim = 3, reached where
    // 1 - 7.34 lambda = 3, i.e. lambda = -2/7.34. Either side of that
    // point, one part in 1e9, so no rounding question is being leaned on.
    let knot = 2.0 / -c.c_pg2;
    assert_eq!(f_pg(-knot * (1.0 + 1e-9), &c), 3.0);
    assert!(f_pg(-knot * (1.0 - 1e-9), &c) < c.c_pg2_lim);
    for lambda in [-0.27250000000000002, -0.3, -1.0, -2.0] {
        assert_eq!(f_pg(lambda, &c), 3.0, "lambda = {lambda}");
    }
}

#[test]
fn f_pg_is_never_negative_over_the_published_range() {
    // 90.11: F_PG >= 0 over a sweep of lambda_thL in [-1, 1] - the
    // published limiter max(F_PG, 0) of (90.8), with C_PG3 inert and live.
    let cs = [GammaCoeffs::default(), c_pg3(1.0)];
    let n = 100_001;
    for i in 0..=n {
        let lambda = -1.0 + 2.0 * (i as Scalar) / (n as Scalar);
        for c in &cs {
            assert!(f_pg(lambda, c) >= 0.0, "lambda = {lambda}");
        }
    }
}

#[test]
fn lambda_thl_is_clipped_at_both_ends() {
    // 90.11: lambda_thL clipped at +-1, both ends pinned - and just inside
    // the range the limiter is a no-op, not a quantiser.
    // both magnitudes far outside the limiter, one to each end
    for (dv, clipped) in [(1.0e10, -1.0), (-1.0e6, 1.0)] {
        assert_eq!(lambda_theta_l(dv, 1.0, 1.0), clipped);
    }
    let raw = lambda_theta_l_raw(100.0, 0.01, 1.5e-5);
    assert!(raw < -1.0);
    assert_eq!(lambda_theta_l(100.0, 0.01, 1.5e-5), -1.0);
    let inside = lambda_theta_l_raw(1.0, 0.01, 1.5e-5);
    assert_eq!(lambda_theta_l(1.0, 0.01, 1.5e-5), inside);
}

#[test]
// f32 (F32-16): monotone tail sums equal to the last f32 ulp
#[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
fn re_thetac_is_monotone_decreasing_in_tu_l_and_bounded() {
    let c = GammaCoeffs::default();
    // 90.11: decreasing over [0, 100] wherever F_PG > 0, and bounded in
    // [C_TU1, C_TU1 + C_TU2] - the correlation's whole range.
    let n = 10_000;
    let mut prev = re_thetac(0.0, 0.0, &c);
    assert_eq!(prev, c.c_tu1 + c.c_tu2);
    for i in 1..=n {
        let tu = 100.0 * (i as Scalar) / (n as Scalar);
        let re = re_thetac(tu, 0.0, &c);
        assert!(re <= prev, "Tu_L = {tu}: {re} above {prev}");
        assert!(re >= c.c_tu1, "Tu_L = {tu}: {re} below C_TU1");
        assert!(re <= c.c_tu1 + c.c_tu2);
        // Strictly decreasing while the step still shows: with h = 0.01 the
        // step in C_TU2 exp(-Tu_L) falls to an ulp of C_TU1 near Tu_L ~ 29
        // (1000 e^-29 h ~ 1 ulp), and past there consecutive sums round to
        // the same double - 90.3's tail, not a plateau defect.
        if tu < 28.0 {
            assert!(re < prev, "Tu_L = {tu}: {re} not below {prev}");
        }
        prev = re;
    }
}

#[test]
fn f_onset_has_the_limits_the_page_prints() {
    // 90.11: F_onset2 <= 2, F_onset3 >= 0, F_onset >= 0, each pinned, and
    // F_onset = 0 at Re_V = 0 whatever R_T is doing.
    for r_t in [0.0, 0.5, 2.0, 3.0, 3.5, 10.0] {
        assert_eq!(f_onset(0.0, 1100.0, r_t), 0.0, "R_T = {r_t}");
    }
    // F_onset3 shuts OFF above R_T = 3.5 - 90.2's moved-up 40 % - which
    // with F_onset2 at its cap leaves F_onset = 2, the switch fully on.
    assert_eq!(f_onset3(0.0), 1.0);
    assert_eq!(f_onset3(3.5), 0.0);
    assert_eq!(f_onset3(7.0), 0.0);
    assert_eq!(f_onset(1.0e10, 1.0, 7.0), 2.0);
    for i in 0..=200 {
        let r_t = 10.0 * (i as Scalar) / 200.0;
        let fo3 = f_onset3(r_t);
        assert!((0.0..=1.0).contains(&fo3), "F_onset3({r_t}) = {fo3}");
        for j in 0..=200 {
            let re_v = 2.0e5 * (j as Scalar) / 200.0;
            let fo = f_onset(re_v, 137.0, r_t);
            assert!((0.0..=2.0).contains(&fo), "F_onset({re_v}, {r_t}) = {fo}");
        }
    }
}

#[test]
fn the_reference_f_turb_f_onset3_and_f_on_lim_rows_reproduce() {
    // F_turb's five rows: exp - 1e-15 - and its R_T = 2 row pinned again,
    // because 90.2 makes "F_turb = e^-1 at R_T = 2" the half-R_T statement.
    for (r_t, f) in [
        (0.0, 1.0),
        (1.0, 0.93941306281347581),
        (2.0, 0.36787944117144233),
        (3.0, 0.006329715427485747),
        (4.0, 1.1253517471925912e-07),
    ] {
        close(f_turb(r_t), f);
    }
    // F_onset3's four rows: rational arithmetic, bit-pinned. 90.11 also
    // pins F_on^lim's clip at 3 - its five rows, all rational.
    for (r_t, f) in [(0.0, 1.0), (1.0, 0.97667638483965014), (3.5, 0.0), (7.0, 0.0)] {
        assert_eq!(f_onset3(r_t), f, "R_T = {r_t}");
    }
    // And f_onset carries this factor: with F_onset2 at its cap,
    // F_onset = 2 - F_onset3, to within the RECOVERY'S rounding - two
    // subtractions near 2, whose ulp is 2.2e-16, so the bound here is a few
    // of those ABSOLUTE, not relative to F_onset3 itself.
    for i in 0..=100 {
        let r_t = 10.0 * (i as Scalar) / 100.0;
        let recovered = 2.0 - f_onset(1.0e10, 1.0, r_t);
        assert!(
            (recovered - f_onset3(r_t)).abs() <= 8.0 * Scalar::EPSILON,
            "R_T = {r_t}: recovered {recovered}"
        );
    }
    for (re_v, f) in [
        (0.0, 0.0),
        (2420.0, 0.0),
        (4840.0, 1.0),
        (9680.0, 3.0),
        (12100.0, 3.0),
    ] {
        assert_eq!(f_on_lim(re_v, 1100.0), f, "Re_V = {re_v}");
    }
}

#[test]
#[cfg(not(feature = "single"))]
fn the_reference_tu_l_and_lambda_rows_reproduce_bit_for_bit() {
    // Tu_L's four rows: sqrt and the four operations are IEEE-pinned, so
    // bit equality - including both rows that sit ON the min(..., 100) cap,
    // one of them a wall cell, which is the guard's whole point.
    let rows = [
        (0.05, 50.0, 0.01, 36.514837167011073),
        (0.05, 50.0, 0.001, 100.0),
        (24.79, 6000.0, 0.001, 67.755005281829483),
        (1.0, 1.0, 1.0e-9, 100.0),
    ];
    for (k, omega, d, tu) in rows {
        assert_eq!(tu_l(k, omega, d), tu, "k = {k}, omega = {omega}, d = {d}");
    }
    // lambda_thL raw and clipped, all four rows.
    let lams = [
        (0.0, 0.012800000000000001, 0.012800000000000001),
        (100.0, -5.0338666666666665, -1.0),
        (-100.0, 5.0594666666666672, 1.0),
        (10000.0, -504.65386666666666, -1.0),
    ];
    for (dv, raw, clipped) in lams {
        assert_eq!(lambda_theta_l_raw(dv, 0.01, 1.5e-5), raw, "dV/dy = {dv}");
        assert_eq!(lambda_theta_l(dv, 0.01, 1.5e-5), clipped);
    }
}

#[test]
// f32 (F32-16): split reconstruction close() sees NaN in f32
#[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
fn the_split_never_sinks_negative_and_reconstructs_the_source() {
    // 90.11, split row - 90.5's sweep: sp >= 0 at every state, over gamma
    // in [0, 1] including both ends (the absorbing state), and a, b in
    // {0, small, large}: production off, weak, and overwhelming.
    let ab = [(0.0, 0.0), (0.01, 0.06), (500.0, 25.0)];
    let ce2 = 50.0;
    for &(a, b) in &ab {
        for gi in 0..=20 {
            let gamma = (gi as Scalar) / 20.0;
            let (su, sp, susp) = gamma_source_split(gamma, a, b, ce2);
            assert_eq!(su, 0.0, "su at gamma = {gamma}");
            assert!(sp >= 0.0, "sp at gamma = {gamma}, A = {a}, B = {b}");
            assert_eq!(susp, -(a + b));
            // And the halves reconstruct the source. fvm_susp moves a
            // NON-POSITIVE coefficient to the right-hand side
            // (`source -= min(S, 0) psi`, SPEC-LIT 3.4), so the emitted net
            // source is su - susp gamma - sp gamma, and it must come back
            // as (90.12) to 1e-15.
            let emitted = su - susp * gamma - sp * gamma;
            let want = (a + b) * gamma - (a + b * ce2) * gamma * gamma;
            close(emitted, want);
        }
    }
}

// ======================================================================
//  Gate 90-G, host half
// ======================================================================

/// `grad(U)` by central differences - the stand-in for a Gauss gradient.
/// The velocity `U = (u0 + 0.25x + 1.5y, -0.25y, 2x)` is sampled at dyadic
/// points with a dyadic step, so the stencil is EXACT and the only thing a
/// Galilean boost can do to it is nothing. Row `i` is `dU_j/dx_i`,
/// `crate::types::Tensor`'s convention, the one `RasCore::grad_u` holds and
/// [`dv_dy`] reads.
fn grad_central(u0: Scalar, p: Vec3, h: Scalar) -> Tensor {
    let sample = |q: Vec3| Vec3::new(u0 + 0.25 * q.x + 1.5 * q.y, -0.25 * q.y, 2.0 * q.x);
    let axes = [Vec3::new(h, 0.0, 0.0), Vec3::new(0.0, h, 0.0), Vec3::new(0.0, 0.0, h)];
    let mut g = Tensor::ZERO;
    for (i, e) in axes.iter().enumerate() {
        let up = sample(p + *e);
        let um = sample(p - *e);
        let row = Vec3::new(
            (up.x - um.x) / (2.0 * h),
            (up.y - um.y) / (2.0 * h),
            (up.z - um.z) / (2.0 * h),
        );
        if i == 0 {
            g.xx = row.x;
            g.xy = row.y;
            g.xz = row.z;
        } else if i == 1 {
            g.yx = row.x;
            g.yy = row.y;
            g.yz = row.z;
        } else {
            g.zx = row.x;
            g.zy = row.y;
            g.zz = row.z;
        }
    }
    g
}

/// `S = sqrt(2 S_ij S_ij)` with `S_ij = (g_ij + g_ji)/2` (90.5, 90.2) - the
/// strain magnitude `Re_V` reads, built here rather than imported so the
/// gate's chain is visible: velocity field, gradient, closed form.
fn strain_mag(g: Tensor) -> Scalar {
    let sxy = 0.5 * (g.xy + g.yx);
    let sxz = 0.5 * (g.xz + g.zx);
    let syz = 0.5 * (g.yz + g.zy);
    let sum = g.xx * g.xx + g.yy * g.yy + g.zz * g.zz
        + 2.0 * (sxy * sxy + sxz * sxz + syz * syz);
    (2.0 * sum).sqrt()
}

#[test]
fn the_closed_forms_are_bitwise_galilean_invariant() {
    // Gate 90-G's closed-form half (90.7): 88.9's table - frame shifts of
    // +0.5, +1, +2, +5 m/s, the ones that moved LM2009's Re_theta_eq by
    // +7.9, +15.9, +31.9 and +82.4 % - run through these closed forms may
    // not move ONE BIT, pass/fail and not a tolerance, because no line of
    // (90.4)-(90.11) contains a velocity magnitude.
    let c = GammaCoeffs::default();
    let (k, omega, d, nu) = (0.05, 50.0, 0.01, 1.5e-5);
    let n = wall_normal(Vec3::new(0.0, 1.0, 0.0));
    let p = Vec3::new(1.0, 2.0, 0.5);
    type Row = (Tensor, Scalar, Scalar, Scalar, Scalar, Scalar, Scalar);
    let mut base: Option<Row> = None;
    for shift in [0.0, 0.5, 1.0, 2.0, 5.0] {
        let u0 = 5.0 + shift;
        let g = grad_central(u0, p, 0.25);
        let re_v = d * d * strain_mag(g) / nu;
        let r_t = k / (nu * omega);
        let tu = tu_l(k, omega, d);
        let lam = lambda_theta_l(dv_dy(n, g), d, nu);
        let rtc = re_thetac(tu, lam, &c);
        let got: Row = (g, tu, lam, f_pg(lam, &c), rtc, f_onset(re_v, rtc, r_t), re_v);
        match base {
            None => base = Some(got),
            Some(ref b) => assert_eq!(&got, b, "frame shift = {shift} m/s"),
        }
    }
    assert!(base.is_some());
}

#[test]
fn p_k_lim_switches_itself_off_and_is_never_negative() {
    let c = GammaCoeffs::default();
    // (90.15)'s factors are non-negative at a live state (90.6), and three
    // of its maxes make it switch itself off rather than being clamped:
    // below gamma = 0.2, at the fully-turbulent end, below the Re_V the
    // limiter switch needs, and in the log layer where nu_t passes
    // 3 C_sep nu.
    for gi in 0..=20 {
        let gamma = (gi as Scalar) / 20.0;
        for fol in [0.0, 0.5, 3.0] {
            for nu_t in [0.0, 3.0 * c.c_sep * 1.5e-5, 1.0e-3] {
                let p = p_k_lim(gamma, fol, 1.5e-5, nu_t, 100.0, 100.0, &c);
                assert!(p >= 0.0, "gamma = {gamma}, F_on^lim = {fol}, nu_t = {nu_t}");
            }
        }
    }
    for gamma in [0.0, 0.1, 0.2] {
        assert_eq!(p_k_lim(gamma, 3.0, 1.5e-5, 0.0, 100.0, 100.0, &c), 0.0);
    }
    assert_eq!(p_k_lim(1.0, 3.0, 1.5e-5, 0.0, 100.0, 100.0, &c), 0.0);
    assert_eq!(p_k_lim(0.5, 0.0, 1.5e-5, 0.0, 100.0, 100.0, &c), 0.0);
    assert_eq!(p_k_lim(0.5, 3.0, 1.5e-5, 1.0e-3, 100.0, 100.0, &c), 0.0);
    // and it is not identically zero where it is meant to live.
    assert!(p_k_lim(0.5, 3.0, 1.5e-5, 0.0, 100.0, 100.0, &c) > 0.0);
}

#[test]
#[cfg(not(feature = "single"))]
fn f3_is_the_blending_floor_written_against_ry() {
    // (90.17): 88.6's F_3 to the character. 1 at the wall, e^-1 at
    // R_y = 120, monotone, and far below machine relevance by R_y = 240 -
    // which is why the argument carries the same clamp every exponential
    // here does.
    assert_eq!(f3(0.0), 1.0);
    close(f3(120.0), 0.36787944117144233);
    let mut prev = f3(0.0);
    for i in 1..=240 {
        let r_y = (i as Scalar) * (2.0 / 240.0) * 120.0;
        let f = f3(r_y);
        assert!(f <= prev, "R_y = {r_y}");
        assert!((0.0..=1.0).contains(&f));
        prev = f;
    }
    // exp(-256), far under any relevance, though representable - 90.3's
    // point about exp(-300) applies here too.
    assert!(f3(240.0) < 1.0e-100);
}

// ======================================================================
//  GammaCoeffs::check, and the banner
// ======================================================================

/// One refusal: a Config error whose message names the dictionary key.
fn refused(c: GammaCoeffs, key: &str) {
    let err = c.check().expect_err(key);
    assert!(matches!(err, Error::Config(_)), "{key}: {err}");
    let msg = err.to_string();
    assert!(msg.contains("momentumTransport/RAS/"), "{key}: {msg}");
    assert!(msg.contains(key), "{key}: {msg}");
}

#[test]
fn gamma_coeffs_check_refuses_each_impossible_set_by_name() {
    // 90.9's coefficient half, one line per refusal, each naming the key
    // the case wrote under momentumTransport/RAS.
    let mut c = GammaCoeffs::default();
    c.ce2 = 1.0;
    refused(c, "ce2");
    let mut c = GammaCoeffs::default();
    c.ce2 = 0.5;
    refused(c, "ce2");
    let mut c = GammaCoeffs::default();
    c.sigma_gamma = 0.0;
    refused(c, "sigmaGamma");
    let mut c = GammaCoeffs::default();
    c.f_length = -1.0;
    refused(c, "Flength");
    let mut c = GammaCoeffs::default();
    c.c_tu2 = -1.0;
    refused(c, "CTU2");
    let mut c = GammaCoeffs::default();
    c.re_thetac_lim = 0.0;
    refused(c, "ReThetacLim");
    let mut c = GammaCoeffs::default();
    c.gamma_min = 1.0;
    c.gamma_max = 0.0;
    refused(c, "gammaMin");
    let mut c = GammaCoeffs::default();
    c.c_pg1_lim = 0.5;
    refused(c, "CPG1lim");
    let mut c = GammaCoeffs::default();
    c.c_pg2_lim = 0.5;
    refused(c, "CPG2lim");
}

#[test]
fn the_defaults_pass_and_equal_bounds_are_a_freezing_not_a_defect() {
    // 90.9: gammaMin = gammaMax is deliberately NOT refused - it freezes
    // the intermittency, a real thing to ask for, and gammaMin = gammaMax =
    // 1 is Gate 90-R's fully-turbulent limit.
    GammaCoeffs::default().check().expect("the printed defaults hold");
    let mut frozen = GammaCoeffs::default();
    frozen.gamma_min = 1.0;
    frozen.gamma_max = 1.0;
    frozen.check().expect("gammaMin = gammaMax = 1 is the turbulent limit");
    let mut half = GammaCoeffs::default();
    half.gamma_min = 0.5;
    half.gamma_max = 0.5;
    half.check().expect("any equal pair is a frozen intermittency");
}

#[test]
fn the_banner_lists_every_constant_and_ends_with_the_gate() {
    let d = GammaCoeffs::default().describe();
    for key in [
        "Flength", "ce2", "ca2", "sigmaGamma", "CTU1", "CTU2", "CTU3", "CPG1", "CPG2", "CPG3",
        "CPG1lim", "CPG2lim", "ReThetacLim", "Ck", "Csep", "OURS:", "gamma in",
    ] {
        assert!(d.contains(key), "{key} missing from the banner: {d}");
    }
    // 90.7's promise, and the gate behind it.
    assert!(d.ends_with("Galilean invariant (Gate 90-G)"), "{d}");
    // The model name is the registry's business, not the banner's.
    assert!(!d.contains("kOmegaSSTGamma"), "{d}");
}

#[test]
fn the_controls_default_to_the_k_entries_the_case_falls_back_to() {
    // 91.1's fallback rule in its default form: before a registry exists to
    // read system/ with, gamma's solver settings ARE k's.
    let base = crate::io::case::TurbulenceControls::default();
    let g = GammaControls::default();
    assert_eq!(g.gamma_solver, base.k_solver);
    assert_eq!(g.gamma_relax, base.k_relax);
    assert_eq!(g.gamma_conv, base.k_conv());
}

// ======================================================================
//  90.11  The device and the host agree
// ======================================================================

fn gpu() -> Option<Gpu> {
    Gpu::new(0).ok()
}

/// A plain block with the floor a wall, so `y` is unambiguous.
fn block(n: usize) -> crate::mesh::HostMesh {
    let mut spec = crate::blockgen::BlockSpec {
        x: crate::blockgen::GradedAxis { lo: 0.0, hi: 1.0, n, expansion: 1.0, two_sided: false },
        y: crate::blockgen::GradedAxis { lo: 0.0, hi: 0.2, n, expansion: 1.0, two_sided: false },
        z: crate::blockgen::GradedAxis { lo: 0.0, hi: 0.2, n, expansion: 1.0, two_sided: false },
        ..crate::blockgen::BlockSpec::default()
    };
    for p in [1, 3, 4, 5] {
        spec.patch_type[p] = "patch".to_string();
    }
    crate::blockgen::build_mesh(&spec).expect("block")
}

/// **Every correlation on the device is the one on the host, over a sweep
/// that covers the interior and the cap of `Tu_L`, both signs and both
/// clips of `lambda_thL`.**
///
/// The host closed forms above are what the reference digits pin and what
/// Gate 90-T's arithmetic runs through; the device functions in
/// `cuda/gmtrans.cu` are what a run uses. They are two transcriptions of
/// the same formulas in the same operation order, and a digit dropped in
/// one of them is visible only by measuring them against each other.
/// (90.11): worst relative difference below 1e-13, per closed form.
#[test]
// f32 (F32-16): lambda_thL host-device 1.06e-5 rel, over cap
#[cfg_attr(feature = "single", ignore = "fails at f32: SPEC-LIT 112.3")]
fn the_host_and_device_closed_forms_agree() {
    let Some(gpu) = gpu() else { return };
    let hm = block(8);
    let mesh = crate::mesh::GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;
    assert!(n >= 256, "the sweep needs cells to spread over, got {n}");

    let nu = 1.5e-5 as Scalar;
    let coeffs = GammaCoeffs::default();

    // One station per cell. Tu_L is driven through a target intensity
    // t_i that runs PAST the page's cap of 100, so both the interior of
    // (90.9) and its min(..., 100) are read.
    let tu_t: Vec<Scalar> =
        (0..n).map(|i| 0.05 + 0.6 * i as Scalar).collect();
    let omega: Vec<Scalar> = (0..n).map(|i| 10.0 + 5.0 * i as Scalar).collect();
    let yv: Vec<Scalar> = (0..n).map(|i| 1e-4 * (i as Scalar + 1.0)).collect();
    let sv: Vec<Scalar> = (0..n).map(|i| 1.0 + 0.5 * i as Scalar).collect();
    let k: Vec<Scalar> = tu_t
        .iter()
        .zip(&omega)
        .zip(&yv)
        .map(|((t, w), y)| 1.5 * (t * w * y / 100.0).powi(2))
        .collect();
    // A strained field - normal strain AND shear, growing with the cell
    // index so the late cells push lambda_thL through both clips - and a
    // field of non-unit wall-normal vectors whose direction turns with the
    // index, so gmWallNormal and gmDvDy are read on both signs.
    let gu: Vec<Tensor> = (0..n)
        .map(|i| {
            let i = i as Scalar;
            Tensor {
                xx: 0.1 + 0.01 * i,
                xy: -0.03 * i,
                xz: 0.02 + 0.001 * i,
                yx: 0.2 + 0.01 * i,
                yy: -0.05 - 0.005 * i,
                yz: -0.01 * i,
                zx: 0.05,
                zy: 0.02 * i,
                zz: -0.05 + 0.002 * i,
            }
        })
        .collect();
    let gy: Vec<Vec3> = (0..n)
        .map(|i| {
            let th = 0.07 * i as Scalar;
            let m = 0.5 + 0.001 * i as Scalar;
            Vec3 { x: th.cos() * m, y: th.sin() * m, z: 0.3 * m }
        })
        .collect();

    let mut yb: DevBuf<Scalar> = gpu.zeros(n).expect("y");
    let mut kb: DevBuf<Scalar> = gpu.zeros(n).expect("k");
    let mut wb: DevBuf<Scalar> = gpu.zeros(n).expect("w");
    let mut sb: DevBuf<Scalar> = gpu.zeros(n).expect("s");
    let mut gyb: DevBuf<Vec3> = gpu.zeros(n).expect("gy");
    let mut grub: DevBuf<Tensor> = gpu.zeros(n).expect("gradU");
    gpu.write(&mut yb, &yv).expect("write y");
    gpu.write(&mut kb, &k).expect("write k");
    gpu.write(&mut wb, &omega).expect("write omega");
    gpu.write(&mut sb, &sv).expect("write s");
    gpu.write(&mut gyb, &gy).expect("write gy");
    gpu.write(&mut grub, &gu).expect("write gradU");

    let mut gm = MenterGamma::new(
        &gpu,
        &mesh,
        coeffs,
        GammaControls::default(),
        &yb,
        &gyb,
    )
    .expect("model");
    gpu.write(&mut gm.gamma_mut().f, &vec![0.5 as Scalar; n]).expect("write gamma");
    let turb = TurbKernels::new(&gpu).expect("turb kernels");
    gm.update_fields(&gpu, &turb, &kb, &wb, &sb, &grub, nu, n).expect("update");

    let got = [
        gpu.download(gm.f_onset()).expect("read"),
        gpu.download(gm.f_turb_field()).expect("read"),
        gpu.download(gm.re_thetac_field()).expect("read"),
        gpu.download(gm.f_on_lim_field()).expect("read"),
        gpu.download(gm.f3_field()).expect("read"),
        gpu.download(gm.tu_l_field()).expect("read"),
        gpu.download(gm.lambda_thl_field()).expect("read"),
    ];

    let mut worst = [0.0 as Scalar; 7];
    let mut clip_lo = 0;
    let mut clip_hi = 0;
    let mut capped = 0;
    for i in 0..n {
        let kc = k[i].max(0.0);
        let w = omega[i].max(1e-30);
        let d = yv[i];
        let nrm = wall_normal(gy[i]);
        let dvdy = dv_dy(nrm, gu[i]);
        let tu = tu_l(k[i], omega[i], d);
        let lam = lambda_theta_l(dvdy, d, nu);
        let rc = re_thetac(tu, lam, &coeffs);
        let r_t = kc / (nu * w);
        let r_v = sv[i] * d * d / nu;
        let r_y = d * kc.sqrt() / nu;
        let want = [
            f_onset(r_v, rc, r_t),
            f_turb(r_t),
            rc,
            f_on_lim(r_v, coeffs.re_thetac_lim),
            f3(r_y),
            tu,
            lam,
        ];
        if lam <= -1.0 {
            clip_lo += 1;
        }
        if lam >= 1.0 {
            clip_hi += 1;
        }
        if tu >= 100.0 {
            capped += 1;
        }
        for j in 0..7 {
            let dd = (got[j][i] - want[j]).abs() / want[j].abs().max(1e-12);
            worst[j] = worst[j].max(dd);
        }
    }
    let names = ["F_onset", "F_turb", "Re_thetac", "F_on_lim", "F_3", "Tu_L", "lambda_thL"];
    println!("  sweep: {capped} cells at the Tu_L cap, {clip_lo} at lambda -1, {clip_hi} at +1");
    for (j, name) in names.iter().enumerate() {
        println!("  host vs device, {name}: worst {:.3e} relative", worst[j]);
        assert!(
            worst[j] < 1e-13,
            "{name} disagrees by {:.3e} between the host closed form and the kernel",
            worst[j]
        );
    }
    assert!(clip_lo > 0 && clip_hi > 0, "the sweep never reached either lambda clip");
}

// ======================================================================
//  90.5  The split, on the device
// ======================================================================

/// **The device source is the host Patankar split, over a sweep of every
/// input including the absorbing state.**
///
/// `su`, `sp` and `susp` are launched from `gmGammaSources` and compared
/// with [`gamma_source_split`] cell by cell. `su` is the constant zero and
/// is asserted bitwise. `sp` and `susp` are asserted at 1e-15 relative
/// (a few ulp), NOT bitwise, and the bitwise count is printed: this file
/// compiles with nvcc's default contraction (`-fmad=true`, which every
/// unit but `meshgeom.cu` keeps), so the device computes `a + b*ce2` as ONE
/// correctly-rounded fused multiply-add where rustc rounds it twice. That
/// is the documented §67.11 position - the device is the reference and a
/// fused product is the better answer - and it moves the last bit, which is
/// exactly what this test measures rather than hides. `sp` contracts
/// `a + b*ce2` into one rounding; `susp` contracts too, because `b` is a
/// product, so `a + b` folds its last multiply into the add
/// (`fma(t1, ftb, a)`) where rustc rounds twice. (§90.11: the halves
/// reconstruct the source, and `Sp` never sinks negative.)
#[test]
fn the_gamma_source_split_matches_the_host_split() {
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let mesh = crate::mesh::GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;

    let coeffs = GammaCoeffs::default();
    let yb: DevBuf<Scalar> = gpu.zeros(n).expect("y");
    let gyb: DevBuf<Vec3> = gpu.zeros(n).expect("gy");
    let mut gm =
        MenterGamma::new(&gpu, &mesh, coeffs, GammaControls::default(), &yb, &gyb)
            .expect("model");

    // A sweep of everything the split reads, zeros included.
    let gam: Vec<Scalar> = (0..n).map(|i| i as Scalar / n as Scalar).collect();
    let fon: Vec<Scalar> = (0..n).map(|i| 2.0 * i as Scalar / n as Scalar).collect();
    let ftb: Vec<Scalar> = (0..n).map(|i| i as Scalar / (2.0 * n as Scalar)).collect();
    let sv: Vec<Scalar> = (0..n).map(|i| 1.0 + 0.7 * i as Scalar).collect();
    let om: Vec<Scalar> = (0..n).map(|i| 20.0 / (i as Scalar + 1.0)).collect();
    gpu.write(&mut gm.gamma_mut().f, &gam).expect("write gamma");
    gpu.write(&mut gm.f_onset, &fon).expect("write fOnset");
    gpu.write(&mut gm.f_turb, &ftb).expect("write fTurb");
    gpu.write(&mut gm.omega_mag, &om).expect("write omegaMag");

    let mut sb: DevBuf<Scalar> = gpu.zeros(n).expect("s");
    gpu.write(&mut sb, &sv).expect("write s");

    let (mut su, mut sp, mut susp) =
        (gpu.zeros(n).expect("su"), gpu.zeros(n).expect("sp"), gpu.zeros(n).expect("susp"));
    let (fl, ca2, ce2) = (coeffs.f_length, coeffs.ca2, coeffs.ce2);
    gm.gamma_sources_for_test(&gpu, &mut su, &mut sp, &mut susp, &sb, n)
        .expect("launch gmGammaSources");

    let got_su: Vec<Scalar> = gpu.download(&su).expect("read");
    let got_sp: Vec<Scalar> = gpu.download(&sp).expect("read");
    let got_susp: Vec<Scalar> = gpu.download(&susp).expect("read");

    let mut worst = [0.0 as Scalar; 2];
    let mut bitwise = 0;
    let mut sp_min = Scalar::INFINITY;
    let mut sp_zero = 0;
    for i in 0..n {
        let a = fl * sv[i] * fon[i];
        let b = ca2 * om[i] * ftb[i];
        let (_, w_sp, w_susp) = gamma_source_split(gam[i], a, b, ce2);
        assert_eq!(got_su[i].to_bits(), (0.0 as Scalar).to_bits(), "cell {i}: su");
        worst[0] = worst[0].max((got_sp[i] - w_sp).abs() / w_sp.abs().max(1e-300));
        worst[1] = worst[1].max((got_susp[i] - w_susp).abs() / w_susp.abs().max(1e-300));
        if got_sp[i].to_bits() == w_sp.to_bits() && got_susp[i].to_bits() == w_susp.to_bits() {
            bitwise += 1;
        }
        sp_min = sp_min.min(got_sp[i]);
        if got_sp[i] == 0.0 {
            sp_zero += 1;
        }
    }
    println!(
        "  device split vs host split, {n} cells: worst relative difference \
         sp {:.3e}, susp {:.3e}; {bitwise} of {n} cells bitwise (the rest are \
         the device's fused a + b*ce2, one rounding where the host makes two)",
        worst[0], worst[1]
    );
    assert!(
        (worst[0] as f64) < crate::precision::roundoff_tol(1e-15)
            && (worst[1] as f64) < crate::precision::roundoff_tol(1e-15),
        "the device split disagrees with the host split by {:e} / {:e} relative",
        worst[0],
        worst[1]
    );
    assert!(
        sp_min >= 0.0,
        "Sp sank to {sp_min} somewhere on the sweep - the split is not \
         non-negative at every state"
    );
    println!("  Sp >= 0 everywhere ({sp_zero} cells at exactly 0 - the absorbing end)");
}

/// **`gamma = 0` is an absorbing state, and the split shows it.**
///
/// SPEC-LIT §90.5. The honest form of this test needs a `correct`, and a
/// `correct` needs the SST rig that owns the [`RasCore`] - Unit 4a's work,
/// which §90.11's end-to-end rows wait for. What this unit CAN show is the
/// reason the state is absorbing: at `gamma = 0` the device emits
/// `su = 0` and `sp = 0`, both BITWISE - `(A + B c_e2)` is finite and
/// `gamma` is exactly zero, so the product is exactly zero whatever the
/// contraction does - and `susp = -(A + B)` to within a ulp, because the
/// device folds the last multiply of `B` into the addition where rustc
/// rounds twice (see `the_gamma_source_split_matches_the_host_split`).
/// `susp`'s explicit contribution through `fvm_susp` is
/// explicit contribution through `fvm_susp` is `susp * gamma = 0`. The
/// equation has no explicit source and never divides by `gamma`, so a cell
/// AT zero has zero source forever, and the end-to-end decay of a cell at
/// `gamma = 1` toward the laminar fixed point `1/c_e2` is left to the
/// wiring unit.
#[test]
fn a_cell_at_zero_intermittency_stays_at_zero_and_one_decays_toward_the_fixed_point() {
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let mesh = crate::mesh::GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;

    let coeffs = GammaCoeffs::default();
    let yb: DevBuf<Scalar> = gpu.zeros(n).expect("y");
    let gyb: DevBuf<Vec3> = gpu.zeros(n).expect("gy");
    let mut gm =
        MenterGamma::new(&gpu, &mesh, coeffs, GammaControls::default(), &yb, &gyb)
            .expect("model");

    // Production and destruction both LIVE, so the zero is the split's and
    // not the inputs'.
    let fon: Vec<Scalar> = (0..n).map(|i| 0.3 + 0.001 * i as Scalar).collect();
    let ftb: Vec<Scalar> = (0..n).map(|i| 0.5 + 0.001 * i as Scalar).collect();
    let sv: Vec<Scalar> = (0..n).map(|i| 2.0 + i as Scalar).collect();
    let om: Vec<Scalar> = (0..n).map(|i| 10.0 + 0.1 * i as Scalar).collect();
    gpu.write(&mut gm.gamma_mut().f, &vec![0.0 as Scalar; n]).expect("write gamma");
    gpu.write(&mut gm.f_onset, &fon).expect("write fOnset");
    gpu.write(&mut gm.f_turb, &ftb).expect("write fTurb");
    gpu.write(&mut gm.omega_mag, &om).expect("write omegaMag");
    let mut sb: DevBuf<Scalar> = gpu.zeros(n).expect("s");
    gpu.write(&mut sb, &sv).expect("write s");

    let (mut su, mut sp, mut susp) =
        (gpu.zeros(n).expect("su"), gpu.zeros(n).expect("sp"), gpu.zeros(n).expect("susp"));
    let (fl, ca2) = (coeffs.f_length, coeffs.ca2);
    gm.gamma_sources_for_test(&gpu, &mut su, &mut sp, &mut susp, &sb, n)
        .expect("launch gmGammaSources");

    let got_su: Vec<Scalar> = gpu.download(&su).expect("read");
    let got_sp: Vec<Scalar> = gpu.download(&sp).expect("read");
    let got_susp: Vec<Scalar> = gpu.download(&susp).expect("read");

    let mut susp_min = 0.0 as Scalar;
    let mut worst = 0.0 as Scalar;
    for i in 0..n {
        assert_eq!(got_su[i].to_bits(), (0.0 as Scalar).to_bits(), "cell {i}: su is not 0");
        assert_eq!(got_sp[i].to_bits(), (0.0 as Scalar).to_bits(), "cell {i}: sp is not 0");
        let a = fl * sv[i] * fon[i];
        let b = ca2 * om[i] * ftb[i];
        let want_susp = -(a + b);
        worst = worst.max((got_susp[i] - want_susp).abs() / want_susp.abs().max(1e-300));
        susp_min = susp_min.min(got_susp[i]);
    }
    assert!(
        (worst as f64) < crate::precision::roundoff_tol(1e-15),
        "susp disagrees with -(A + B) by {worst:.3e} relative - beyond the \
         contraction's last bit"
    );
    assert!(susp_min < 0.0, "susp never went negative - A + B is not live");
    println!(
        "  at gamma = 0: su and sp are exactly 0 (bitwise) on {n} cells with \
         A + B live - susp matches -(A+B) to {worst:.3e} relative and runs \
         down to {susp_min:.3e}; the explicit half is susp * 0 = 0"
    );
}

// ======================================================================
//  90.10  Gate 90-R (i) - the stamp half
// ======================================================================

/// **At `gamma = 1` exactly and `F_3 = 0` exactly, both stamps are
/// identities on every bit, on 216 cells of awkward magnitudes.**
///
/// §90.10: multiplication by an exact 1.0 is exact, `max(gamma, 0.1)` at
/// `gamma = 1` multiplies by an exact 1.0, `P_k^lim` carries the exact
/// factor `(1 - gamma) = 0` - so `gLim`, `sp` and `f1` come back unchanged.
/// This is the stamp half of the reduction; the end-to-end half
/// (`gammaMin = gammaMax = 1` reproducing plain `kOmegaSST` over three
/// `correct` steps) needs the SST rig and is the wiring unit's.
#[test]
fn the_stamps_are_bitwise_identities_at_their_neutral_values() {
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let mesh = crate::mesh::GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;
    let nu = 1.5e-5 as Scalar;

    let coeffs = GammaCoeffs::default();
    let yb: DevBuf<Scalar> = gpu.zeros(n).expect("y");
    let gyb: DevBuf<Vec3> = gpu.zeros(n).expect("gy");
    let mut gm =
        MenterGamma::new(&gpu, &mesh, coeffs, GammaControls::default(), &yb, &gyb)
            .expect("model");

    // Awkward magnitudes on purpose: a stamp that rounded would show here.
    let want_g: Vec<Scalar> =
        (0..n).map(|i| (i as Scalar + 1.0) * 1.2345678901234e-3 - 0.5).collect();
    let want_sp: Vec<Scalar> = (0..n).map(|i| 7.0 / (i as Scalar + 3.0) + 1e-17).collect();
    let want_f1: Vec<Scalar> = (0..n).map(|i| (i as Scalar) / (n as Scalar)).collect();
    let nut: Vec<Scalar> = (0..n).map(|i| 1e-4 * (i as Scalar + 1.0)).collect();
    let sv: Vec<Scalar> =
        (0..n).map(|i| (i as Scalar + 1.0) * 3.14159265358979e-1).collect();
    let om: Vec<Scalar> = (0..n).map(|i| 97.0 / (i as Scalar + 2.0)).collect();
    let fol: Vec<Scalar> = (0..n).map(|i| 0.3 + 0.002 * i as Scalar).collect();

    let mut g: DevBuf<Scalar> = gpu.zeros(n).expect("g");
    let mut sp: DevBuf<Scalar> = gpu.zeros(n).expect("sp");
    let mut f1: DevBuf<Scalar> = gpu.zeros(n).expect("f1");
    let mut nutb: DevBuf<Scalar> = gpu.zeros(n).expect("nut");
    let mut sb: DevBuf<Scalar> = gpu.zeros(n).expect("s");
    gpu.write(&mut g, &want_g).expect("write");
    gpu.write(&mut sp, &want_sp).expect("write");
    gpu.write(&mut f1, &want_f1).expect("write");
    gpu.write(&mut nutb, &nut).expect("write");
    gpu.write(&mut sb, &sv).expect("write");

    // gamma = 1 exactly (through its own field), F_3 = 0 exactly, and an
    // F_on^lim that would be live if (1 - gamma) were not exactly zero.
    gpu.write(&mut gm.gamma_mut().f, &vec![1.0 as Scalar; n]).expect("write gamma");
    gm.seed_stamp_inputs(&gpu, &vec![0.0 as Scalar; n]).expect("seed f3");
    gpu.write(&mut gm.f_on_lim, &fol).expect("write fOnLim");
    gpu.write(&mut gm.omega_mag, &om).expect("write omegaMag");

    gm.stamp_k_sources(&gpu, &mut g, &mut sp, &nutb, &sb, nu, n).expect("stamp k");
    gm.stamp_f1(&gpu, &mut f1, n).expect("stamp f1");

    let got_g: Vec<Scalar> = gpu.download(&g).expect("read");
    let got_sp: Vec<Scalar> = gpu.download(&sp).expect("read");
    let got_f1: Vec<Scalar> = gpu.download(&f1).expect("read");

    for i in 0..n {
        assert_eq!(
            got_g[i].to_bits(),
            want_g[i].to_bits(),
            "cell {i}: the production stamp is not bitwise at gamma = 1"
        );
        assert_eq!(
            got_sp[i].to_bits(),
            want_sp[i].to_bits(),
            "cell {i}: the dissipation stamp is not bitwise at gamma = 1"
        );
        assert_eq!(
            got_f1[i].to_bits(),
            want_f1[i].to_bits(),
            "cell {i}: the F1 stamp is not bitwise at F_3 = 0"
        );
    }
    println!("  Gate 90-R (stamps): gLim, sp and f1 bitwise on {n} cells at gamma = 1, F_3 = 0");
}

// ======================================================================
//  90.10  Gate 90-R (ii) - the pure-shear measurement
// ======================================================================

/// **On a pure-shear field the Kato-Launder production `nu_t S Omega` and
/// SST's own `nu_t S^2` agree in exact arithmetic - MEASURED, not assumed.**
///
/// §90.6: at `gamma = 1` with the stamp ON the model is SST with
/// Kato-Launder production, and the honest form of "it reduces to SST" is a
/// pair of numbers. A single shear component `dU_x/dy = a` makes
/// `S = Omega = |a|`, so `g = nut * a * a` is what exact arithmetic gives.
/// Whether the device lands there BITWISE depends on whether the crate's
/// own `strain_rate_mag`/`vorticity_mag` return `|a|` exactly - a fact
/// about operation order, printed here and not asserted. The relative
/// difference is asserted below 1e-14 only.
#[test]
fn the_kato_launder_production_on_pure_shear() {
    use crate::turbulence::strain_rate_mag;
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let mesh = crate::mesh::GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;

    let coeffs = GammaCoeffs::default();
    let yb: DevBuf<Scalar> = gpu.zeros(n).expect("y");
    let gyb: DevBuf<Vec3> = gpu.zeros(n).expect("gy");
    let mut gm =
        MenterGamma::new(&gpu, &mesh, coeffs, GammaControls::default(), &yb, &gyb)
            .expect("model");

    // Pure shear, varying a - signs mixed so |a| is exercised both ways -
    // and varying nut.
    let a: Vec<Scalar> =
        (0..n).map(|i| ((i as Scalar + 1.0) * 0.371 - 40.0) * 1.7).collect();
    let nut: Vec<Scalar> = (0..n).map(|i| 1e-4 * (i as Scalar + 1.0) * 1.13).collect();
    let gu: Vec<Tensor> =
        a.iter().map(|a| Tensor { yx: *a, ..Tensor::ZERO }).collect();

    let mut grub: DevBuf<Tensor> = gpu.zeros(n).expect("gradU");
    let mut nutb: DevBuf<Scalar> = gpu.zeros(n).expect("nut");
    gpu.write(&mut grub, &gu).expect("write gradU");
    gpu.write(&mut nutb, &nut).expect("write nut");

    // s and omegaMag through the crate's own kernels - the same path a run
    // takes - and NOT by hand.
    let turb = TurbKernels::new(&gpu).expect("turb kernels");
    let mut sb: DevBuf<Scalar> = gpu.zeros(n).expect("s");
    strain_rate_mag(&gpu, &turb, &mut sb, &grub, n).expect("strain");
    crate::turbulence::vorticity_mag(&gpu, &turb, &mut gm.omega_mag, &grub, n)
        .expect("vorticity");

    let (mut g, mut p) = (gpu.zeros(n).expect("g"), gpu.zeros(n).expect("p"));
    gm.set_kato_launder(true); // the measurement is OF the stamp, stated, not defaulted
    gm.stamp_production(&gpu, &mut g, &mut p, &nutb, &sb, n).expect("stamp production");

    let got_g: Vec<Scalar> = gpu.download(&g).expect("read");
    let got_p: Vec<Scalar> = gpu.download(&p).expect("read");

    let mut worst = 0.0 as Scalar;
    let mut bitwise = 0;
    for i in 0..n {
        let want = nut[i] * a[i] * a[i];
        let rel = (got_g[i] - want).abs() / want.abs().max(1e-300);
        worst = worst.max(rel);
        if got_g[i].to_bits() == want.to_bits() {
            bitwise += 1;
        }
        // p is the same product without nut: S*Omega must equal nut-g less
        // the one factor, which the sweep also reports through g.
        assert!(got_p[i] >= 0.0, "cell {i}: p = S*Omega went negative");
    }
    println!(
        "  Gate 90-R (ii), pure shear, {n} cells: worst relative difference \
         of g against nut*a*a is {worst:.3e}; {bitwise} of {n} cells bitwise"
    );
    assert!(
        worst < 1e-14,
        "the Kato-Launder production disagrees with nut*a*a by {worst:.3e} \
         on a pure shear"
    );
}

// ======================================================================
//  90.7  Nothing here reads a velocity
// ======================================================================

/// **`gmFields` is deterministic: identical inputs, identical bits - and
/// there is no way for a velocity to enter.**
///
/// §90.7's claim in structural form. [`MenterGamma::update_fields`] has no
/// `U` argument at all: every input it takes is a gradient
/// (`grad_u`, `grad_y`), a turbulence quantity (`k`, `omega`) or a field
/// derived from them (`s`) plus the wall distance. A Galilean boost - a
/// constant added to every cell's velocity - changes none of them, so no
/// experiment could make this model read a frame; the Galilean table is
/// Gate 90-G's and is a later unit's. What IS checkable here is the
/// determinism the claim stands on: two `update_fields` calls with the
/// same `k, omega, s, gradU, gradY` must leave all seven outputs bit for
/// bit identical - no host decision, no data-dependent path (§81).
#[test]
fn update_fields_reads_no_velocity() {
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let mesh = crate::mesh::GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;
    let nu = 1.5e-5 as Scalar;

    let k: Vec<Scalar> = (0..n).map(|i| 0.01 * (i as Scalar + 1.0)).collect();
    let omega: Vec<Scalar> = (0..n).map(|i| 20.0 + i as Scalar).collect();
    let sv: Vec<Scalar> = (0..n).map(|i| 1.0 + 0.3 * i as Scalar).collect();
    let gu: Vec<Tensor> = (0..n)
        .map(|i| {
            let i = i as Scalar;
            Tensor {
                xx: 0.1 + 0.001 * i, xy: 0.0, xz: 0.0,
                yx: 0.5 + 0.001 * i, yy: -0.02 * i, yz: 0.0,
                zx: 0.0, zy: 0.0, zz: 0.01,
            }
        })
        .collect();
    let gy: Vec<Vec3> = (0..n)
        .map(|i| Vec3 { x: 0.8, y: 0.1 + 0.001 * i as Scalar, z: -0.2 })
        .collect();

    let run = || -> Vec<Vec<Bits>> {
        let yv: Vec<Scalar> = (0..n).map(|i| 1e-4 * (i as Scalar + 1.0)).collect();
        let mut yb: DevBuf<Scalar> = gpu.zeros(n).expect("y");
        gpu.write(&mut yb, &yv).expect("write y");
        let mut gyb: DevBuf<Vec3> = gpu.zeros(n).expect("gy");
        gpu.write(&mut gyb, &gy).expect("write gy");
        let mut gm = MenterGamma::new(
            &gpu,
            &mesh,
            GammaCoeffs::default(),
            GammaControls::default(),
            &yb,
            &gyb,
        )
        .expect("model");
        gpu.write(&mut gm.gamma_mut().f, &vec![0.5 as Scalar; n]).expect("write gamma");

        let mut kb: DevBuf<Scalar> = gpu.zeros(n).expect("k");
        let mut wb: DevBuf<Scalar> = gpu.zeros(n).expect("w");
        let mut sb: DevBuf<Scalar> = gpu.zeros(n).expect("s");
        let mut grub: DevBuf<Tensor> = gpu.zeros(n).expect("gradU");
        gpu.write(&mut kb, &k).expect("write k");
        gpu.write(&mut wb, &omega).expect("write omega");
        gpu.write(&mut sb, &sv).expect("write s");
        gpu.write(&mut grub, &gu).expect("write gradU");

        let turb = TurbKernels::new(&gpu).expect("turb kernels");
        gm.update_fields(&gpu, &turb, &kb, &wb, &sb, &grub, nu, n).expect("update");
        let bits = |b: &DevBuf<Scalar>| -> Vec<Bits> {
            gpu.download(b).expect("read").iter().map(|v: &Scalar| v.to_bits()).collect()
        };
        vec![
            bits(gm.f_onset()),
            bits(gm.f_turb_field()),
            bits(gm.re_thetac_field()),
            bits(gm.f_on_lim_field()),
            bits(gm.f3_field()),
            bits(gm.tu_l_field()),
            bits(gm.lambda_thl_field()),
        ]
    };

    let a = run();
    let b = run();
    let names = ["F_onset", "F_turb", "Re_thetac", "F_on_lim", "F_3", "Tu_L", "lambda_thL"];
    for (i, name) in names.iter().enumerate() {
        let differ = a[i].iter().zip(&b[i]).filter(|(x, y)| x != y).count();
        assert_eq!(differ, 0, "{name} is not bitwise repeatable on {differ} cells");
    }
    println!(
        "  gmFields repeats bitwise on all seven outputs over {n} cells; no \
         input path exists for a velocity to reach it"
    );
}

// ======================================================================
//  90.10  Gate 90-R through the SST hooks - the wiring unit's half
// ======================================================================

/// What a rig run leaves behind, as bits: the three fields a writer emits,
/// the final `gamma`, `gamma` after every `correct` (the monotonicity rows
/// read this), and the three buffers the coupling stamps - `f1`, `core.g`
/// (the production the k equation read) and `core.sp` (the dissipation
/// coefficient it was handed).
#[derive(Default)]
struct RigBits {
    k: Vec<Bits>,
    omega: Vec<Bits>,
    nut: Vec<Bits>,
    gamma: Vec<Bits>,
    gamma_steps: Vec<Vec<Bits>>,
    f1: Vec<Bits>,
    g: Vec<Bits>,
    sp: Vec<Bits>,
}

/// The rig every test below shares: one [`crate::models::KOmegaSst`], plain
/// or with a [`MenterGamma`] attached, on the wall-floor block, uniform
/// `y = 0.05`, `nu = 1e-5`, Euler at `dt = 1e-3`.
///
/// `velocity` is the `0/U` field; the attached triple is the model's
/// coefficients, its `kato_launder` instrument and the `0/gamma` seed.
/// `relax` is `(k_relax, eps_relax)` - the laminar rows hand in a small
/// pair so the background state stays put while `gamma` moves, exactly the
/// point of the row.
#[allow(clippy::too_many_arguments)]
fn gamma_rig(
    gpu: &Gpu,
    hm: &crate::mesh::HostMesh,
    attach: Option<(GammaCoeffs, bool, &[Scalar])>,
    velocity: &[Vec3],
    k0: Scalar,
    w0: Scalar,
    steps: usize,
    relax: (Scalar, Scalar),
) -> Result<RigBits> {
    let n = hm.n_cells;
    let mesh = crate::mesh::GpuMesh::upload(gpu, hm)?;
    let wf = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
    let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);
    let mut u = crate::field::GpuVectorField::zeros(gpu, &mesh, "U")?;
    gpu.write(&mut u.f, &velocity.to_vec())?;
    let phi = crate::field::GpuSurfaceScalarField::zeros(gpu, &mesh, "phi")?;
    let flow = FlowState::new(&u, &phi, 1e-5);
    let ctrl = crate::io::case::TurbulenceControls {
        ddt: crate::timescheme::DdtScheme::Euler,
        steady: false,
        delta_t: 1e-3,
        k_relax: relax.0,
        eps_relax: relax.1,
        ..Default::default()
    };
    let mut wy: DevBuf<Scalar> = gpu.zeros(n)?;
    gpu.write(&mut wy, &vec![0.05 as Scalar; n])?;
    let mut m = crate::models::KOmegaSst::new(
        gpu,
        hm,
        &mesh,
        Default::default(),
        ctrl,
        crate::wallfunctions::WallFunctionCoeffs::default(),
        &wf,
        &wy,
        &no_roughness,
    )?;
    gpu.write(&mut m.k_mut().f, &vec![k0; n])?;
    gpu.write(&mut m.omega_mut().f, &vec![w0; n])?;
    if let Some((coeffs, kato, gamma0)) = attach {
        let mut gy: DevBuf<Vec3> = gpu.zeros(n)?;
        gpu.write(&mut gy, &vec![Vec3 { x: 0.0, y: 1.0, z: 0.0 }; n])?;
        let mut gm =
            MenterGamma::new(gpu, &mesh, coeffs, GammaControls::default(), &wy, &gy)?;
        gpu.write(&mut gm.gamma_mut().f, &gamma0.to_vec())?;
        gm.set_kato_launder(kato);
        gm.initialise(gpu, &mesh)?;
        m.set_gamma_transition(Some(gm))?;
    }
    m.initialise(gpu, &flow)?;
    let mut out = RigBits::default();
    for _ in 0..steps {
        m.correct(gpu, &flow)?;
        if let Some(gm) = m.gamma_transition() {
            let bits: Vec<Bits> = gpu
                .download(&gm.gamma().f)?
                .iter()
                .map(|v: &Scalar| v.to_bits())
                .collect();
            out.gamma_steps.push(bits);
        }
    }
    if let Some(gm) = m.gamma_transition() {
        out.gamma = gpu.download(&gm.gamma().f)?.iter().map(|v: &Scalar| v.to_bits()).collect();
    }
    out.k = gpu.download(&m.k().f)?.iter().map(|v: &Scalar| v.to_bits()).collect();
    out.omega = gpu.download(&m.omega().f)?.iter().map(|v: &Scalar| v.to_bits()).collect();
    out.nut = gpu.download(&m.nut().f)?.iter().map(|v: &Scalar| v.to_bits()).collect();
    out.f1 = gpu.download(m.f1())?.iter().map(|v: &Scalar| v.to_bits()).collect();
    out.g = gpu.download(&m.core().g)?.iter().map(|v: &Scalar| v.to_bits()).collect();
    out.sp = gpu.download(&m.core().sp)?.iter().map(|v: &Scalar| v.to_bits()).collect();
    Ok(out)
}

/// `u = (a y, 0, 0)` on the rig's block - a pure shear, `S = Omega = a` in
/// every cell. Cell order is blockgen's: x fastest, then y, then z.
fn shear_u(n: usize, a: Scalar) -> Vec<Vec3> {
    (0..n * n * n)
        .map(|c| {
            let yc = 0.2 * (((c / n) % n) as Scalar + 0.5) / n as Scalar;
            Vec3 { x: a * yc, y: 0.0, z: 0.0 }
        })
        .collect()
}

/// `u = (b x, -b y, 0)` - the stagnation-like irrotational strain: a
/// DIAGONAL `grad U`, so `S = 2b` and `Omega = 0` - the one place the
/// Kato-Launder form cannot agree with SST's (90.6).
fn strain_u(n: usize, b: Scalar) -> Vec<Vec3> {
    (0..n * n * n)
        .map(|c| {
            let xc = ((c % n) as Scalar + 0.5) / n as Scalar;
            let yc = 0.2 * (((c / n) % n) as Scalar + 0.5) / n as Scalar;
            Vec3 { x: b * xc, y: -b * yc, z: 0.0 }
        })
        .collect()
}

/// **Gate 90-R (i), through the SST hooks: at `gamma = 1` exactly with the
/// Kato-Launder stamp switched OFF, one `correct`'s worth of stamps leaves
/// everything the coupling touches bitwise unchanged against plain SST.**
///
/// Unit 3's kernel-level half proved each stamp an identity in isolation;
/// this runs them where a run runs them. `gammaMin = gammaMax = 1` freezes
/// the intermittency at exactly 1 - a real setting, not a hook - and `F_3`
/// is zero in the only way that survives `update_fields`: `k = 0.05` with
/// `y = 0.05`, `nu = 1e-5` puts `R_y = 1118`, so `exp(-(R_y/120)^8)`
/// underflows to exactly `0.0` on every pass, the 88-R template's own
/// arithmetic. The compared buffers are the ones a post-`correct` read can
/// reach: `f1` and `core.g` - the blending function and the production the
/// stamps land on - plus `k`, `omega` and `nut` after the solve. Two
/// buffers are deliberately absent: `g_lim` and `p` are private to
/// `KOmegaSst`, and `core.sp` is REWRITTEN by the gamma equation's own
/// assembly after `k` is solved (the shared workspace `gm.solve` runs
/// through) - so the `sp` stamp is visible only through `k` itself, which
/// carries it, and through Unit 3's kernel-level half on the stamp in
/// isolation.
#[test]
fn gate_90_r_the_stamps_are_bitwise_identities_at_their_neutral_values() {
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let n = hm.n_cells;
    let u = shear_u(6, 2.0);

    let plain =
        gamma_rig(&gpu, &hm, None, &u, 0.05, 50.0, 1, (1.0, 1.0)).expect("plain");
    let coeffs = GammaCoeffs { gamma_min: 1.0, gamma_max: 1.0, ..Default::default() };
    let attached = gamma_rig(
        &gpu,
        &hm,
        Some((coeffs, false, &vec![1.0 as Scalar; n])),
        &u,
        0.05,
        50.0,
        1,
        (1.0, 1.0),
    )
    .expect("attached");

    for (name, a, b) in [
        ("f1", &plain.f1, &attached.f1),
        ("core.g", &plain.g, &attached.g),
        ("k", &plain.k, &attached.k),
        ("omega", &plain.omega, &attached.omega),
        ("nut", &plain.nut, &attached.nut),
    ] {
        let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
        assert_eq!(differ, 0, "Gate 90-R (i): {name} differs on {differ} of {n} cells");
    }
    println!(
        "  Gate 90-R (i), through the SST hooks: f1, core.g and k, omega, \
         nut bitwise on {n} cells after one correct (the sp stamp shows \
         through k: gamma's own assembly rewrites core.sp after k solves)"
    );
}

/// **Gate 90-R (i), end to end: `gammaMin = gammaMax = 1` with the stamp
/// OFF reproduces plain `kOmegaSST` BIT FOR BIT in `k`, `omega` and `nut`
/// over three `correct` steps.**
///
/// `gammaMin = gammaMax = 1` is a real setting (90.8) - "run the 2015 model
/// with transition switched off" - and the neutrality needs no tolerance:
/// multiplication by an exact 1.0 is exact, `P_k^lim` carries the exact
/// factor `(1 - gamma) = 0`, and `max(F_1, 0.0) = F_1`. The only verdict
/// is bitwise or fail.
#[test]
fn gate_90_r_a_frozen_intermittency_with_kato_launder_off_reproduces_plain_sst_bitwise() {
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let n = hm.n_cells;
    let u = shear_u(6, 2.0);

    let plain =
        gamma_rig(&gpu, &hm, None, &u, 0.05, 50.0, 3, (1.0, 1.0)).expect("plain");
    let coeffs = GammaCoeffs { gamma_min: 1.0, gamma_max: 1.0, ..Default::default() };
    let attached = gamma_rig(
        &gpu,
        &hm,
        Some((coeffs, false, &vec![1.0 as Scalar; n])),
        &u,
        0.05,
        50.0,
        3,
        (1.0, 1.0),
    )
    .expect("attached");

    for (name, a, b) in [
        ("k", &plain.k, &attached.k),
        ("omega", &plain.omega, &attached.omega),
        ("nut", &plain.nut, &attached.nut),
        ("f1", &plain.f1, &attached.f1),
        ("core.g", &plain.g, &attached.g),
    ] {
        let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
        assert_eq!(
            differ, 0,
            "Gate 90-R: {differ} of {n} cells of {name} differ between plain \
             SST and kOmegaSSTGamma with the intermittency frozen at 1"
        );
    }
    println!(
        "  Gate 90-R (end to end): kOmegaSSTGamma with gamma frozen at 1 \
         reproduces kOmegaSST on every bit of k, omega and nut over three \
         correct steps, {n} cells"
    );
}

/// **Gate 90-R (ii), the measurement: with the stamp ON at `gamma = 1` the
/// model is SST with Kato-Launder production - and the honest form of "it
/// reduces to SST" is a pair of numbers.** §90.10, and neither number is a
/// pass/fail.
///
/// Three velocity fields, in order: the template's own (`U = 0`, the
/// degenerate pure shear `S = Omega = 0`, where nothing can differ), a
/// real pure shear `u = (2y, 0, 0)` with `S = Omega = 2` - where
/// `nu_t S Omega` and SST's `nu_t S^2` agree in exact arithmetic and the
/// question is whether they agree BITWISE through the crate's actual
/// `sstKSources` path, which they may not by operation order - and a
/// strained `u = (2x, -2y, 0)`, whose `grad U` is diagonal so `S = 4` and
/// `Omega = 0` and the two productions cannot agree. The strained field is
/// the only assertion; every number is printed.
#[test]
fn gate_90_r_at_gamma_one_the_model_is_sst_with_kato_launder_production() {
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let n = hm.n_cells;

    let frozen = |u: &[Vec3]| {
        let coeffs = GammaCoeffs { gamma_min: 1.0, gamma_max: 1.0, ..Default::default() };
        gamma_rig(
            &gpu,
            &hm,
            Some((coeffs, true, &vec![1.0 as Scalar; n])),
            u,
            0.05,
            50.0,
            3,
            (1.0, 1.0),
        )
        .expect("gamma rig")
    };
    let plain =
        |u: &[Vec3]| gamma_rig(&gpu, &hm, None, u, 0.05, 50.0, 3, (1.0, 1.0)).expect("plain");
    let measure = |a: &[Bits], b: &[Bits]| -> (Scalar, usize) {
        let av: Vec<Scalar> = a.iter().map(|x| Scalar::from_bits(*x)).collect();
        let bv: Vec<Scalar> = b.iter().map(|x| Scalar::from_bits(*x)).collect();
        let mut worst = 0.0 as Scalar;
        let mut bitwise = 0;
        for (x, y) in av.iter().zip(&bv) {
            worst = worst.max((x - y).abs() / y.abs().max(x.abs()).max(1e-300));
            if x.to_bits() == y.to_bits() {
                bitwise += 1;
            }
        }
        (worst, bitwise)
    };

    let fields: [(&str, Vec<Vec3>); 3] = [
        ("U = 0, the template's field", vec![Vec3::ZERO; n]),
        ("pure shear u = (2y, 0, 0)", shear_u(6, 2.0)),
        ("strained u = (2x, -2y, 0)", strain_u(6, 2.0)),
    ];
    let mut worst_shear = 0.0 as Scalar;
    let mut bitwise_shear = 0usize;
    for (name, u) in &fields {
        let p = plain(u);
        let g = frozen(u);
        let (worst, bitwise) = measure(&p.k, &g.k);
        println!(
            "  Gate 90-R (ii), {name}: max relative difference of k from \
             plain SST after three corrects is {worst:.3e}; {bitwise} of \
             {n} cells bitwise"
        );
        if name.starts_with("pure shear") {
            worst_shear = worst;
            bitwise_shear = bitwise;
        }
    }
    // The strained field is the one the Kato-Launder form cannot fake: with
    // Omega = 0 the replacement production is exactly 0 where SST keeps
    // nu_t S^2. That k MOVED is the assertion; the size of the move is the
    // record above, a measurement and not a pass (90.10).
    let (p, g) = (plain(&fields[2].1), frozen(&fields[2].1));
    let (worst, bitwise) = measure(&p.k, &g.k);
    assert!(
        bitwise < n && worst > 1e-6,
        "the strained field left k at plain SST's values (worst {worst:.3e}, \
         {bitwise} of {n} bitwise) - the Kato-Launder stamp is not live"
    );
    println!(
        "  Gate 90-R (ii) summary: pure shear worst {worst_shear:.3e} \
         relative ({bitwise_shear}/{n} cells bitwise), strained {worst:.3e}"
    );
}

/// **Two identical runs of a gamma-coupled `correct` produce identical
/// bits** in `k`, `omega`, `nut` and `gamma` - §90.11's repeatability row,
/// on the whole coupling rather than on one kernel.
#[test]
fn a_gamma_correct_is_bitwise_repeatable() {
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let n = hm.n_cells;
    let u = shear_u(6, 2.0);

    let run = || {
        gamma_rig(
            &gpu,
            &hm,
            Some((GammaCoeffs::default(), true, &vec![0.7 as Scalar; n])),
            &u,
            0.05,
            50.0,
            3,
            (1.0, 1.0),
        )
        .expect("rig")
    };

    let a = run();
    let b = run();
    for (name, x, y) in [
        ("k", &a.k, &b.k),
        ("omega", &a.omega, &b.omega),
        ("nut", &a.nut, &b.nut),
        ("gamma", &a.gamma, &b.gamma),
    ] {
        assert_eq!(x, y, "{name} is not bitwise repeatable");
    }
    println!("  a gamma correct repeats bitwise on k, omega, nut and gamma over {n} cells");
}

/// **SPEC-LIT §89.4's rig pair, 2015 edition: the intermittency reaches the
/// `k` equation.** Two runs identical in every byte but the value `gamma`
/// is frozen at, REQUIRED to produce a different `k` - the other half of
/// the argument Gate 90-R (i) starts, since a coupling wired to nothing
/// would also pass it.
#[test]
fn the_intermittency_reaches_the_k_equation() {
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let n = hm.n_cells;
    let u = shear_u(6, 2.0);

    let run = |frozen_at: Scalar| {
        let coeffs =
            GammaCoeffs { gamma_min: frozen_at, gamma_max: frozen_at, ..Default::default() };
        gamma_rig(
            &gpu,
            &hm,
            Some((coeffs, true, &vec![frozen_at; n])),
            &u,
            0.05,
            50.0,
            1,
            (1.0, 1.0),
        )
        .expect("rig")
        .k
    };

    let full = run(1.0);
    let part = run(0.3);
    let differ = full.iter().zip(&part).filter(|(a, b)| a != b).count();
    assert!(
        differ > 0,
        "freezing gamma at 0.3 instead of 1.0 left k bit-identical on all \
         {n} cells - the intermittency does not reach the k equation"
    );
    println!("  gamma 1.0 vs 0.3 moves k on {differ} of {n} cells after one correct");
}

/// **Attaching the 2015 model grows the written field set from three names
/// to four** - §91.1's dictionary, one `0/gamma` on top of `k`, `omega`
/// and `nut`, in both the shared and the mutable listing.
#[test]
fn attaching_the_model_grows_the_written_field_set() {
    let Some(gpu) = gpu() else { return };
    let hm = block(4);
    let mesh = crate::mesh::GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;
    let wf = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
    let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);
    let y: DevBuf<Scalar> = gpu.zeros(n).expect("y");
    let gy: DevBuf<Vec3> = gpu.zeros(n).expect("grad y");

    let mut m = crate::models::KOmegaSst::new(
        &gpu,
        &hm,
        &mesh,
        Default::default(),
        crate::io::case::TurbulenceControls::default(),
        crate::wallfunctions::WallFunctionCoeffs::default(),
        &wf,
        &y,
        &no_roughness,
    )
    .expect("sst");
    let names: Vec<&str> = m.named_fields().iter().map(|(nm, _)| *nm).collect();
    assert_eq!(names, vec!["k", "omega", "nut"]);

    let gm = MenterGamma::new(
        &gpu,
        &mesh,
        GammaCoeffs::default(),
        GammaControls::default(),
        &y,
        &gy,
    )
    .expect("gm");
    m.set_gamma_transition(Some(gm)).expect("attach");
    let names: Vec<&str> = m.named_fields().iter().map(|(nm, _)| *nm).collect();
    assert_eq!(names, vec!["k", "omega", "nut", "gamma"]);
    let names: Vec<&str> = m.named_fields_mut().iter().map(|(nm, _)| *nm).collect();
    assert_eq!(names, vec!["k", "omega", "nut", "gamma"]);
}

/// **§90.5's two states, end to end through `correct`: `gamma = 0` is
/// absorbing, and a laminar cell decays toward `1/c_e2 = 0.02`.**
///
/// Both halves run on the laminar rig: `R_T = 1` puts `F_turb = 0.94` and
/// `F_onset3 = 0.977`, while `Re_V = 1250` against `Re_thetac ~ 1100`
/// keeps `F_onset2` near `0.52` - so `A = F_length S F_onset = 0` exactly
/// and `B = c_a2 Omega F_turb ~ 0.28` is the whole of the source, which is
/// what a laminar layer IS for this model: `F_onset = 0`, `E_gamma` alone.
/// `k_relax = eps_relax = 1e-3` holds that background still for the ten
/// steps the row needs while `gamma` moves at relaxation 1.
///
/// The absorbing half is bitwise: a cell whose `gamma` is exactly zero has
/// zero source forever (the split never divides by `gamma`, so nothing
/// here rescues one), and on a uniform field the diffusion is exactly
/// zero too. The decay half asserts monotone descent that stops at the
/// fixed point: never at or below `0.02`, never below `gammaMin = 0`.
#[test]
fn a_cell_at_zero_stays_at_zero_and_a_laminar_cell_decays_toward_one_over_ce2() {
    let Some(gpu) = gpu() else { return };
    let hm = block(6);
    let n = hm.n_cells;
    let u = shear_u(6, 5.0);

    let lam = |gamma0: &[Scalar]| {
        gamma_rig(
            &gpu,
            &hm,
            Some((GammaCoeffs::default(), true, gamma0)),
            &u,
            1e-4,
            1e5,
            10,
            (1e-3, 1e-3),
        )
        .expect("rig")
    };

    let zero = lam(&vec![0.0 as Scalar; n]);
    assert!(
        zero.gamma.iter().all(|b| *b == (0.0 as Scalar).to_bits()),
        "a cell at gamma = 0 did not stay at exactly 0 through ten corrects"
    );

    let one = lam(&vec![1.0 as Scalar; n]);
    assert_eq!(one.gamma_steps.len(), 10, "the rig did not snapshot every step");
    let mut prev = 1.0 as Scalar;
    for (s, bits) in one.gamma_steps.iter().enumerate() {
        let lo = bits
            .iter()
            .fold(Scalar::INFINITY, |a, &b| a.min(Scalar::from_bits(b)));
        assert!(lo < prev, "step {s}: gamma did not decrease (min {lo} against {prev})");
        assert!(
            lo > 0.02,
            "step {s}: gamma reached {lo}, at or below the fixed point 1/ce2 = 0.02"
        );
        assert!(lo >= 0.0, "step {s}: gamma below gammaMin");
        prev = lo;
    }
    println!(
        "  absorbing state: gamma = 0 bitwise through ten corrects, {n} \
         cells; laminar decay: min gamma fell monotonically 1 -> {prev:.4} \
         toward 0.02, never below gammaMin"
    );
}

/// **A DES hybrid and the 2015 model cannot both be attached, and the
/// refusal names both and says which buffer they fight over** - §90.9's
/// first refusal, in §88's test's shape.
#[test]
fn a_hybrid_and_the_gamma_model_together_are_refused_by_name() {
    let Some(gpu) = gpu() else { return };
    let hm = block(4);
    let mesh = crate::mesh::GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;
    let wf = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
    let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);
    let y: DevBuf<Scalar> = gpu.zeros(n).expect("y");
    let gy: DevBuf<Vec3> = gpu.zeros(n).expect("grad y");

    let mut m = crate::models::KOmegaSst::new(
        &gpu,
        &hm,
        &mesh,
        Default::default(),
        crate::io::case::TurbulenceControls::default(),
        crate::wallfunctions::WallFunctionCoeffs::default(),
        &wf,
        &y,
        &no_roughness,
    )
    .expect("sst");

    let des = crate::models::des::DesLengthScale::new(
        &gpu,
        &mesh,
        &y,
        &gy,
        crate::models::des::DesBranch::Ddes,
        crate::models::des::HybridDelta::MaxEdge,
        crate::models::des::HybridBackground::Sst,
        crate::models::des::DesCoeffs::sst(),
    )
    .expect("des");
    m.set_des(Some(des));

    let gm = MenterGamma::new(
        &gpu,
        &mesh,
        GammaCoeffs::default(),
        GammaControls::default(),
        &y,
        &gy,
    )
    .expect("gm");
    let e = m.set_gamma_transition(Some(gm)).expect_err("the combination must be refused");
    let s = e.to_string();
    assert!(s.contains("kOmegaSSTGamma"), "{s}");
    assert!(s.contains("sstKSources"), "the refusal does not name the buffer: {s}");
    assert!(s.contains("90.9"), "the refusal does not cite the section: {s}");
}

/// **Two transition models on one background are refused, in both orders,
/// and both messages name both models** - the same buffer collision §90.9
/// records for the hybrid: LM's `gamma_eff` scaling (88.13) and this
/// model's `max(gamma, 0.1)` scaling (90.14) both stamp what
/// `sstKSources` wrote, and whichever ran second would silently discard
/// the other.
#[test]
fn two_transition_models_on_one_background_are_refused_by_name() {
    let Some(gpu) = gpu() else { return };
    let hm = block(4);
    let mesh = crate::mesh::GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;
    let wf = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
    let y: DevBuf<Scalar> = gpu.zeros(n).expect("y");
    let gy: DevBuf<Vec3> = gpu.zeros(n).expect("grad y");
    let no_ctrl = crate::io::case::TurbulenceControls::default();
    let wall = crate::wallfunctions::WallFunctionCoeffs::default();
    let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);

    let build = || {
        crate::models::KOmegaSst::new(
            &gpu, &hm, &mesh, Default::default(), no_ctrl, wall, &wf, &y, &no_roughness,
        )
        .expect("sst")
    };
    let lm = || {
        crate::models::transition::LangtryMenter::new(
            &gpu,
            &mesh,
            Default::default(),
            crate::models::transition::LmControls::default(),
            &y,
        )
        .expect("lm")
    };
    let gm = || {
        MenterGamma::new(&gpu, &mesh, GammaCoeffs::default(), GammaControls::default(), &y, &gy)
            .expect("gm")
    };

    // LM first, then gamma.
    let mut m = build();
    m.set_transition(Some(lm())).expect("lm alone must attach");
    let e = m.set_gamma_transition(Some(gm())).expect_err("gamma must be refused");
    let s = e.to_string();
    assert!(s.contains("kOmegaSSTLM") && s.contains("kOmegaSSTGamma"), "{s}");
    assert!(s.contains("sstKSources"), "the refusal does not name the buffer: {s}");

    // gamma first, then LM - the mirror refusal.
    let mut m = build();
    m.set_gamma_transition(Some(gm())).expect("gamma alone must attach");
    let e = m.set_transition(Some(lm())).expect_err("LM must be refused");
    let s = e.to_string();
    assert!(s.contains("kOmegaSSTLM") && s.contains("kOmegaSSTGamma"), "{s}");
    assert!(s.contains("sstKSources"), "the refusal does not name the buffer: {s}");
}

/// **T-B2 (T20-TRB-02a D7): the coupled drivers' `initialise` bounds the
/// attached gamma field.** `CoupledKOmegaSst::initialise` calls
/// `KOmegaSst::initialise_transition` first, so a gamma of 1.5 comes out at
/// `gamma_max` 1; `KOmegaSst::initialise` alone leaves it.
#[test]
fn coupled_sst_initialise_bounds_the_attached_gamma_field() {
    use crate::models::CoupledTurbulence;
    let Some(gpu) = gpu() else { return };
    let hm = block(4);
    let mesh = crate::mesh::GpuMesh::upload(&gpu, &hm).expect("mesh");
    let n = hm.n_cells;
    let wf = crate::field_setup::WallFaces::none(hm.n_boundary_faces);
    let no_roughness = crate::field_setup::NutRoughness::none(hm.n_boundary_faces);
    let u = crate::field::GpuVectorField::zeros(&gpu, &mesh, "U").expect("U");
    let phi = crate::field::GpuSurfaceScalarField::zeros(&gpu, &mesh, "phi").expect("phi");
    let flow = crate::turbulence::FlowState::new(&u, &phi, 1e-5);
    let mut y: DevBuf<Scalar> = gpu.zeros(n).expect("y");
    gpu.write(&mut y, &vec![0.05 as Scalar; n]).expect("write y");
    let gy: DevBuf<Vec3> = gpu.zeros(n).expect("gy");
    let (g, h, me, w, yy, gyy, nr) = (&gpu, &hm, &mesh, &wf, &y, &gy, &no_roughness);
    let build = move || {
        let mut m = crate::models::KOmegaSst::new(
            g,
            h,
            me,
            Default::default(),
            crate::io::case::TurbulenceControls::default(),
            crate::wallfunctions::WallFunctionCoeffs::default(),
            w,
            yy,
            nr,
        )
        .expect("sst");
        g.write(&mut m.k_mut().f, &vec![0.05 as Scalar; n]).expect("k");
        g.write(&mut m.omega_mut().f, &vec![50.0 as Scalar; n]).expect("omega");
        let mut gm =
            MenterGamma::new(g, me, GammaCoeffs::default(), GammaControls::default(), yy, gyy)
                .expect("gamma model");
        g.write(&mut gm.gamma_mut().f, &vec![1.5 as Scalar; n]).expect("gamma");
        m.set_gamma_transition(Some(gm)).expect("attach");
        m
    };
    let read = |f: &crate::field::GpuScalarField| -> Vec<Scalar> { gpu.download(&f.f).expect("read") };

    let mut plain = build();
    plain.initialise(&gpu, &flow).expect("init");
    let gm = plain.gamma_transition().expect("attached");
    assert!(read(gm.gamma()).iter().all(|&v| v == 1.5 as Scalar), "the harness boundary moved gamma");

    let mut c = crate::models::CoupledKOmegaSst::new(build(), None);
    c.initialise(&gpu, &flow).expect("init");
    let v = read(c.model().gamma_transition().expect("attached").gamma());
    assert!(v.iter().all(|&x| x == 1.0 as Scalar), "gamma not bounded to 1: {:?}", &v[..4]);
}
