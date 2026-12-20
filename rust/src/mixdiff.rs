// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Informed by a review of Cantera 3.2.0 (BSD-3-Clause) src/transport/GasTransport.cpp and Foehncraft v2.1.0 (MIT)
// crates/foehncraft-flow/src/species.rs; no code was copied. The Neufeld-Janzen-Aziz coefficients are read from
// FDS (NIST) Source/data.f90 at ecef8d4. No GPL-licensed source was consulted.

//! Mixture-averaged diffusion coefficients on the device - SPEC-LIT §133.17
//! (T20-SPC-06a): the launchers of `cuda/mixdiff.cu`.
//!
//! * [`mixture_diffusivity`] - every member's `D_km` of (133.44), from the
//!   binary coefficients (133.43) with the collision integral (133.42), plus
//!   `ln Wbar` and the closed inert `Y_N = clamp(1 - Σ_i Y_i, 0, 1)`, over
//!   `n` entries (cells, or boundary faces). Everything is formed in
//!   [`Acc`] and rounded once to [`Scalar`]; the f64 host twin is
//!   [`LennardJonesSet::mixture_diffusivities`]. A `T` below the 200 K floor
//!   of SPEC-LIT 133.7 T1, or not finite, gets status 10
//!   ([`crate::chem::device::status::OUTSIDE_TRANSPORT_RANGE`]) and NaN in
//!   every output of that entry.
//! * [`max_status`] - the one host read: the largest status of the last
//!   call, and the first entry carrying it when it is not zero.
//! * [`gamma_lam`] - `turbulence::face_diffusivity` with the constant `nu`
//!   replaced by a per-cell laminar field: the hook of
//!   [`crate::scalar_transport::ScalarTransport::use_laminar_diffusivity`].
//!
//! Everything is allocated by [`MixDiffTable::new`] and [`MixDiffOut::new`];
//! the launchers allocate nothing (SPEC-LIT §81).
//!
//! No GPL-licensed source was consulted.

use cudarc::driver::{CudaFunction, CudaView, PushKernelArg};

use crate::chem::transport::LennardJonesSet;
use crate::device::{cfg_for, DevBuf, Gpu, KernelSet};
use crate::error::{Error, Result};
use crate::field::GpuScalarField;
use crate::mesh::GpuMesh;
use crate::{Acc, Label, Scalar};

/// Every entry point in `cuda/mixdiff.cu`, resolved once.
pub struct MixDiffKernels {
    gamma_internal: CudaFunction,
    gamma_boundary: CudaFunction,
    stage_y: CudaFunction,
    coefficients: CudaFunction,
    status_reset: CudaFunction,
    status_max: CudaFunction,
    status_first: CudaFunction,
}

impl MixDiffKernels {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let k = KernelSet::new(gpu, crate::kernels::MIXDIFF)?;
        Ok(Self {
            gamma_internal: k.func("mdGammaInternal")?,
            gamma_boundary: k.func("mdGammaBoundary")?,
            stage_y: k.func("mdStageY")?,
            coefficients: k.func("mdCoefficients")?,
            status_reset: k.func("mdStatusReset")?,
            status_max: k.func("mdStatusMax")?,
            status_first: k.func("mdStatusFirst")?,
        })
    }
}

fn expect_len<T>(buf: &DevBuf<T>, want: usize, what: &str) -> Result<()> {
    if buf.len() == want {
        Ok(())
    } else {
        Err(Error::Config(format!(
            "mixdiff: `{what}` has {} elements, expected {want}",
            buf.len()
        )))
    }
}

fn expect_at_least<T>(buf: &DevBuf<T>, want: usize, what: &str) -> Result<()> {
    if buf.len() >= want {
        Ok(())
    } else {
        Err(Error::Config(format!(
            "mixdiff: `{what}` has {} elements, at least {want} expected",
            buf.len()
        )))
    }
}

/// A cell array: the bare `n_cells` buffer, or the halo-carrying `n_local`
/// one every [`GpuScalarField`] has (SPEC-LIT 139.1) - the rule
/// `turbulence::face_diffusivity` applies to `nut.f`.
fn expect_cells(buf: &DevBuf<Scalar>, m: &GpuMesh, what: &str) -> Result<()> {
    if buf.len() == m.n_local() {
        return Ok(());
    }
    expect_len(buf, m.n_cells, what)
}

// ==========================================================================
//  The hook's face diffusivity
// ==========================================================================

/// `Gamma·|Sf| = (lam + r_sigma nu_t)·|Sf|` on every face: [`
/// crate::turbulence::face_diffusivity`] with `nu` replaced by `lam.f[P]`,
/// `lam.f[N]` on an internal face and `lam.bf[i]` on a boundary face
/// (SPEC-LIT §133.17). The kernels are `turbGammaInternal` and
/// `turbGammaBoundary`'s expressions character for character, so a `lam`
/// filled with the constant gives the constant path's bits.
#[allow(clippy::too_many_arguments)]
pub fn gamma_lam(
    gpu: &Gpu,
    k: &MixDiffKernels,
    gamma: &mut DevBuf<Scalar>,
    b_gamma: &mut DevBuf<Scalar>,
    nut: &GpuScalarField,
    lam: &GpuScalarField,
    m: &GpuMesh,
    r_sigma: Scalar,
) -> Result<()> {
    expect_len(gamma, m.n_internal_faces, "gamma")?;
    expect_len(b_gamma, m.n_boundary_faces, "b_gamma")?;
    expect_cells(&nut.f, m, "nut.f")?;
    expect_len(&nut.bf, m.n_boundary_faces, "nut.bf")?;
    expect_cells(&lam.f, m, "lam.f")?;
    expect_len(&lam.bf, m.n_boundary_faces, "lam.bf")?;

    if m.n_internal_faces > 0 {
        let n = m.n_internal_faces;
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&k.gamma_internal)
                .arg(gamma)
                .arg(&nut.f)
                .arg(&lam.f)
                .arg(&m.weights)
                .arg(&m.mag_sf)
                .arg(&m.owner)
                .arg(&m.neighbour)
                .arg(&r_sigma)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
    }
    if m.n_boundary_faces > 0 {
        let n = m.n_boundary_faces;
        let nl = n as Label;
        unsafe {
            gpu.stream()
                .launch_builder(&k.gamma_boundary)
                .arg(b_gamma)
                .arg(&nut.bf)
                .arg(&lam.bf)
                .arg(&m.b_mag_sf)
                .arg(&r_sigma)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
    }
    Ok(())
}

// ==========================================================================
//  The coefficients (133.42)-(133.44)
// ==========================================================================

/// A [`LennardJonesSet`] on the device: `N`, the molar masses (kg/mol) and
/// [`LennardJonesSet::pair_constants`], as [`Acc`], uploaded once.
pub struct MixDiffTable {
    n: usize,
    w: DevBuf<Acc>,
    pair: DevBuf<Acc>,
}

impl MixDiffTable {
    pub fn new(gpu: &Gpu, set: &LennardJonesSet) -> Result<Self> {
        let n = set.names().len();
        let pair: Vec<Acc> = set.pair_constants().iter().flatten().copied().collect();
        Ok(Self { n, w: gpu.upload(set.molar_masses())?, pair: gpu.upload(&pair)? })
    }

    /// `N`, every member counted, the inert's included.
    pub fn n_members(&self) -> usize {
        self.n
    }
}

/// What [`mixture_diffusivity`] writes, for up to `capacity` entries: every
/// member's `D_km` (m2/s), `ln Wbar` (`Wbar` in kg/mol), the closed inert and
/// the status, with the staging arrays. Allocated once, here.
pub struct MixDiffOut {
    cap: usize,
    n: usize,
    /// `[N * cap]`, member `k` at `k * cap`.
    d: DevBuf<Scalar>,
    ln_wbar: DevBuf<Scalar>,
    y_inert: DevBuf<Scalar>,
    status: DevBuf<i32>,
    /// `[(N - 1) * cap]`: the solved Y as staged.
    y_acc: DevBuf<Acc>,
    /// `[cap]`: their sum, in member order.
    sum: DevBuf<Scalar>,
    red_max: DevBuf<i32>,
    red_first: DevBuf<i32>,
}

impl MixDiffOut {
    pub fn new(gpu: &Gpu, table: &MixDiffTable, capacity: usize) -> Result<Self> {
        let cap = capacity.max(1);
        let n = table.n;
        Ok(Self {
            cap,
            n,
            d: gpu.zeros(n * cap)?,
            ln_wbar: gpu.zeros(cap)?,
            y_inert: gpu.zeros(cap)?,
            status: gpu.zeros(cap)?,
            y_acc: gpu.zeros((n - 1) * cap)?,
            sum: gpu.zeros(cap)?,
            red_max: gpu.zeros(1)?,
            red_first: gpu.zeros(1)?,
        })
    }

    /// The most entries one call may cover.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Member `k`'s `D_km` over the first `n` entries (GasMixture order: the
    /// solved members, then the inert).
    pub fn d(&self, k: usize, n: usize) -> Result<CudaView<'_, Scalar>> {
        if k >= self.n || n > self.cap {
            return Err(Error::Config(format!(
                "mixdiff: member {k} of {} over {n} entries (capacity {})",
                self.n, self.cap
            )));
        }
        Ok(self.d.slice(k * self.cap..k * self.cap + n))
    }

    /// `ln Wbar`, `[capacity]`.
    pub fn ln_wbar(&self) -> &DevBuf<Scalar> {
        &self.ln_wbar
    }

    /// The closed inert `clamp(1 - Σ_i Y_i, 0, 1)`, `[capacity]`.
    pub fn y_inert(&self) -> &DevBuf<Scalar> {
        &self.y_inert
    }

    /// The per-entry status of the last call, `[capacity]`.
    pub fn status(&self) -> &DevBuf<i32> {
        &self.status
    }
}

/// (133.42)-(133.44) over `n` entries: `t[..n]` (K), the solved members'
/// `y_solved[i][..n]` in GasMixture order, and `p0` (Pa). Writes every
/// member's `D_km`, `ln Wbar`, the closed inert and the status into `out`.
#[allow(clippy::too_many_arguments)]
pub fn mixture_diffusivity(
    gpu: &Gpu,
    k: &MixDiffKernels,
    table: &MixDiffTable,
    t: &DevBuf<Scalar>,
    y_solved: &[&DevBuf<Scalar>],
    p0: Scalar,
    n: usize,
    out: &mut MixDiffOut,
) -> Result<()> {
    if out.n != table.n || y_solved.len() + 1 != table.n {
        return Err(Error::Config(format!(
            "mixdiff: the table has {} members, the output {} and the call {} solved",
            table.n,
            out.n,
            y_solved.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    if n > out.cap {
        return Err(Error::Config(format!(
            "mixdiff: {n} entries, capacity {}",
            out.cap
        )));
    }
    expect_at_least(t, n, "T")?;
    for y in y_solved {
        expect_at_least(y, n, "Y")?;
    }

    let nl = n as Label;
    let cap = out.cap;
    for (i, y) in y_solved.iter().enumerate() {
        let first = Label::from(i == 0);
        let mut stage = out.y_acc.slice_mut(i * cap..i * cap + n);
        unsafe {
            gpu.stream()
                .launch_builder(&k.stage_y)
                .arg(&mut stage)
                .arg(&mut out.sum)
                .arg(*y)
                .arg(&first)
                .arg(&nl)
                .launch(cfg_for(n))?;
        }
    }

    let p0 = Acc::from(p0);
    let nm = table.n as Label;
    let stride = cap as Label;
    unsafe {
        gpu.stream()
            .launch_builder(&k.coefficients)
            .arg(&mut out.d)
            .arg(&mut out.ln_wbar)
            .arg(&mut out.y_inert)
            .arg(&mut out.status)
            .arg(t)
            .arg(&out.y_acc)
            .arg(&out.sum)
            .arg(&table.w)
            .arg(&table.pair)
            .arg(&p0)
            .arg(&nm)
            .arg(&stride)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    Ok(())
}

/// The last [`mixture_diffusivity`] call's largest status over its first
/// `n` entries, and the first entry carrying it; `(0, 0)` when every entry
/// is 0. One 4-byte read, and a second one only when the maximum is not 0.
pub fn max_status(gpu: &Gpu, k: &MixDiffKernels, out: &mut MixDiffOut, n: usize) -> Result<(i32, usize)> {
    if n == 0 {
        return Ok((0, 0));
    }
    if n > out.cap {
        return Err(Error::Config(format!("mixdiff: {n} entries, capacity {}", out.cap)));
    }
    let nl = n as Label;
    unsafe {
        gpu.stream()
            .launch_builder(&k.status_reset)
            .arg(&mut out.red_max)
            .arg(&mut out.red_first)
            .arg(&nl)
            .launch(cfg_for(1))?;
        gpu.stream()
            .launch_builder(&k.status_max)
            .arg(&mut out.red_max)
            .arg(&out.status)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    let max = gpu.download(&out.red_max)?[0];
    if max == 0 {
        return Ok((0, 0));
    }
    unsafe {
        gpu.stream()
            .launch_builder(&k.status_first)
            .arg(&mut out.red_first)
            .arg(&out.status)
            .arg(&max)
            .arg(&nl)
            .launch(cfg_for(n))?;
    }
    let first = gpu.download(&out.red_first)?[0];
    Ok((max, first as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::transport::LennardJones;

    fn gpu() -> Option<Gpu> {
        Gpu::new(0).ok()
    }

    /// SplitMix64; `u()` is uniform on [0, 1) as (x >> 11) 2^-53.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn u(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
        }
    }

    /// [NH3, N2, O2] solved, AR inert: Svehla 1962 Table I(a).
    fn quaternary() -> LennardJonesSet {
        let names: Vec<String> = ["NH3", "N2", "O2", "AR"].iter().map(|s| s.to_string()).collect();
        let lj = [(2.900, 558.3), (3.798, 71.4), (3.467, 106.7), (3.542, 93.3)]
            .map(|(s, e)| LennardJones { sigma_angstrom: s, epsilon_over_k: e });
        LennardJonesSet::new(&names, &[0.017031, 0.028014, 0.031998, 0.03995], &lj)
            .expect("Svehla's constants are valid")
    }

    /// **K1 (SPEC-LIT §133.17).** `mdCoefficients` against the f64 host twin
    /// `LennardJonesSet::mixture_diffusivities` on the same inputs: 4096
    /// entries from SplitMix64 seed `0x5EED_06A1` - T uniform on [200, 1500)
    /// K, the four Y uniform on [0.05, 1.05) normalised, the first three
    /// solved; every 7th entry with one solved Y zero, every 31st pure NH3 -
    /// then three refused entries, T = 150 K, NaN and 199.999 K. f64 build:
    /// every D_km within 1e-12 relative, `ln Wbar` within 1e-14 absolute, the
    /// inert bitwise. Single build: the host on the f32-rounded inputs, 1e-6
    /// relative (`ln Wbar` likewise), the inert bitwise to its f32 closure.
    #[test]
    fn the_device_coefficients_match_the_host() -> Result<()> {
        let Some(g) = gpu() else { return Ok(()) };
        let set = quaternary();
        let w = set.molar_masses().to_vec();
        let p0: Scalar = 101325.0;
        let n_good = 4096usize;
        let n = n_good + 3;

        let mut rng = SplitMix64(0x5EED_06A1);
        let mut t = Vec::with_capacity(n);
        let mut y: [Vec<Scalar>; 3] = Default::default();
        for e in 0..n {
            let te = 200.0 + 1300.0 * rng.u();
            let raw: Vec<f64> = (0..4).map(|_| 0.05 + rng.u()).collect();
            let s: f64 = raw.iter().sum();
            let mut ys: Vec<f64> = raw[..3].iter().map(|v| v / s).collect();
            if e % 7 == 0 {
                ys[(e / 7) % 3] = 0.0;
            }
            if e % 31 == 0 {
                ys = vec![1.0, 0.0, 0.0];
            }
            t.push(if e < n_good {
                te as Scalar
            } else {
                [150.0, Scalar::NAN, 199.999][e - n_good]
            });
            for i in 0..3 {
                y[i].push(ys[i] as Scalar);
            }
        }

        let k = MixDiffKernels::new(&g)?;
        let table = MixDiffTable::new(&g, &set)?;
        let mut out = MixDiffOut::new(&g, &table, n)?;
        let t_d = g.upload(&t)?;
        let y_d: Vec<DevBuf<Scalar>> = y.iter().map(|v| g.upload(v)).collect::<Result<_>>()?;
        let y_refs: Vec<&DevBuf<Scalar>> = y_d.iter().collect();
        mixture_diffusivity(&g, &k, &table, &t_d, &y_refs, p0, n, &mut out)?;
        let d: Vec<Vec<Scalar>> =
            (0..4).map(|m| Ok(g.stream().clone_dtoh(&out.d(m, n)?)?)).collect::<Result<_>>()?;
        let ln_wbar = g.download(out.ln_wbar())?;
        let y_inert = g.download(out.y_inert())?;
        let status = g.download(out.status())?;

        let single = cfg!(feature = "single");
        let (tol_d, tol_ln) = if single { (1e-6, 1e-6) } else { (1e-12, 1e-14) };
        let (mut worst_d, mut worst_ln) = (0.0f64, 0.0f64);
        for e in 0..n {
            if e >= n_good {
                assert_eq!(status[e], 10, "entry {e} (T {}) must be refused", t[e]);
                for (m, dm) in d.iter().enumerate() {
                    assert!(dm[e].is_nan(), "entry {e} member {m}: D {} not NaN", dm[e]);
                }
                assert!(ln_wbar[e].is_nan() && y_inert[e].is_nan(), "entry {e}: outputs not NaN");
                continue;
            }
            assert_eq!(status[e], 0, "entry {e} (T {})", t[e]);
            // The inert as the device closes it: the Scalar sum in member
            // order, then clamp(1 - sum, 0, 1).
            let sum: Scalar = (0.0 as Scalar) + y[0][e] + y[1][e] + y[2][e];
            let yn = (1.0 - sum).clamp(0.0, 1.0);
            assert_eq!(y_inert[e].to_bits(), yn.to_bits(), "entry {e}: the inert");
            let ye = [f64::from(y[0][e]), f64::from(y[1][e]), f64::from(y[2][e]), f64::from(yn)];
            let host = set
                .mixture_diffusivities(f64::from(t[e]), f64::from(p0), &ye)
                .expect("a valid entry");
            for m in 0..4 {
                let r = (f64::from(d[m][e]) / host[m] - 1.0).abs();
                worst_d = worst_d.max(r);
                assert!(r <= tol_d, "entry {e} member {m}: device {} host {} rel {r:e}", d[m][e], host[m]);
            }
            let s: f64 = (0..4).map(|i| ye[i] / w[i]).sum();
            let ln = (1.0 / s).ln();
            let a = (f64::from(ln_wbar[e]) - ln).abs();
            let a = if single { a / ln.abs() } else { a };
            worst_ln = worst_ln.max(a);
            assert!(a <= tol_ln, "entry {e}: ln Wbar device {} host {ln} diff {a:e}", ln_wbar[e]);
        }
        println!(
            "  K1: {n_good} entries, worst D_km rel {worst_d:.4e} (tol {tol_d:e}), worst ln Wbar {} {worst_ln:.4e} (tol {tol_ln:e})",
            if single { "rel" } else { "abs" }
        );
        assert_eq!(max_status(&g, &k, &mut out, n)?, (10, n_good));
        assert_eq!(max_status(&g, &k, &mut out, n_good)?, (0, 0));
        Ok(())
    }
}
