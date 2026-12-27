// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Which modules are gated for CUDA-graph capture, checked against the tree.
//!
//! `SPEC-LIT` 81.6-81.8. The registry below has one row per module that puts
//! work on the device, and the population it must cover is **read off disk**,
//! not written here. A module that launches a kernel or exposes a
//! per-iteration entry point and has no row fails
//! [`every_device_module_is_classified`]; a row naming a file that is not in
//! the population fails it too, so the table cannot go stale in either
//! direction.
//!
//! That is the `SPEC-LIT` 69 move: the run already knows the answer, so stop
//! writing it down beside the run.
//!
//! Provenance: ORIGINAL. No GPL-licensed source was consulted.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

// ==========================================================================
//  81.6  The stances
// ==========================================================================

/// Where a module stands with respect to graph capture.
///
/// There is no "not applicable". Every module that reaches the device is in
/// one of these five, and four of the five carry a reason in prose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stance {
    /// Proved capturable **and bitwise on replay** by the named `#[test]`,
    /// which must exist in the tree and must run the
    /// [`crate::capture::capture_replays_bitwise`] protocol.
    Gate(&'static str),

    /// No iteration of its own. Its kernels run inside a region another
    /// module owns, and that module's gate is what proves them. The named
    /// owner must itself be in the population, and the chain must terminate.
    Via(&'static str),

    /// Runs outside the time loop - setup, mesh generation, post-processing,
    /// file output. Nothing captures it because nothing replays it.
    Outside(&'static str),

    /// Cannot be captured, and this says why. A refusal is a finding, not a
    /// failure: `SPEC-LIT` 13.4 asks for the name and the alternative.
    Refused(&'static str),

    /// In the iteration, capturable as far as anyone knows, **and not gated**.
    /// This is a debt, it is counted, and [`UNGATED_CEILING`] only ever goes
    /// down.
    ///
    /// No row constructs it today - the debt is zero - and it stays here
    /// anyway, because deleting the stance a ratchet counts would make the
    /// next ungated module a compile error instead of a defended diff.
    #[allow(dead_code)]
    Ungated(&'static str),
}

/// What a `Via` chain ends at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminal {
    Gated,
    Outside,
    Refused,
    Ungated,
}

// ==========================================================================
//  81.7  The registry
// ==========================================================================

/// Every module that reaches the device, and where it stands.
///
/// Paths are `/`-separated and relative to `rust/`. Sorted, because the
/// population is sorted and a reader should be able to diff the two by eye.
pub const REGISTRY: &[(&str, Stance)] = &[
    // ---- adaptive mesh refinement: the one honest refusal ----------------
    (
        "src/adapt.rs",
        Stance::Refused(
            "AMR changes the mesh. Refining or coarsening reallocates every \
             cell-sized buffer to a new length, and a captured graph holds \
             the OLD device pointers - replaying it after a refinement would \
             write through freed memory. It is not a host round-trip that \
             stops capture here, it is that the thing being replayed no \
             longer exists. AMR therefore runs BETWEEN captured regions, and \
             SPEC-LIT 74 requires the graph to be re-captured after every \
             mesh change. Alternative: capture the iteration, not the \
             adaptation",
        ),
    ),
    ("src/adapt/rebuild.rs", Stance::Via("src/adapt.rs")),
    ("src/adapt/transfer.rs", Stance::Via("src/adapt.rs")),
    (
        "src/amg/coarse.rs",
        Stance::Gate("coarse_solve_replays_under_capture"),
    ),
    (
        "src/amg/cycle.rs",
        Stance::Gate("vcycle_replays_under_capture"),
    ),
    (
        "src/amg/distcycle.rs",
        Stance::Refused(
            "the distributed V-cycle fills every level's halo through \
             SpmdHalo and allgathervs the coarsest right-hand side on every \
             cycle - host round trips by construction; DistGamg::cycle \
             refuses a capture by name (SPEC-LIT 141.11, \
             a_distributed_gamg_request_that_cannot_be_served_is_refused_by_name). \
             Alternative: the one-process V-cycle amg::Gamg, gated by \
             vcycle_replays_under_capture",
        ),
    ),
    (
        "src/amg/galerkin.rs",
        Stance::Gate("galerkin_replays_under_capture"),
    ),
    (
        "src/amg/single.rs",
        Stance::Gate("single_cycle_replays_under_capture"),
    ),
    (
        "src/amg/smooth.rs",
        Stance::Gate("smoothers_replay_under_capture"),
    ),
    ("src/cartesian_mg.rs", Stance::Via("src/vof.rs")),
    (
        "src/chem/device.rs",
        Stance::Gate("chem_device_replays_under_capture"),
    ),
    (
        "src/chem/reactor.rs",
        Stance::Outside(
            "the constant-pressure reactor is the f64 host twin of SPEC-LIT \
             132.8; it launches nothing, and its device counterpart is \
             src/chem/device.rs",
        ),
    ),
    (
        "src/chem/source.rs",
        Stance::Gate("chem_source_replays_under_capture"),
    ),
    (
        "src/chem/tci.rs",
        Stance::Gate("tci_replays_under_capture"),
    ),
    (
        "src/compressible/energy.rs",
        Stance::Gate("the_compressible_energy_equation_replays_bitwise"),
    ),
    (
        "src/compressible/momentum.rs",
        Stance::Gate("the_compressible_momentum_predictor_replays_bitwise"),
    ),
    (
        "src/compressible/pressure.rs",
        Stance::Gate("the_compressible_pressure_corrector_replays_bitwise"),
    ),
    (
        "src/compressible/thermo.rs",
        Stance::Gate("the_compressible_thermo_update_replays_bitwise"),
    ),
    (
        "src/dust/device.rs",
        Stance::Gate("dust_fsc_replays_under_capture"),
    ),
    (
        "src/dust/particle.rs",
        Stance::Outside(
            "the reacting dust parcel's step is the f64 host twin of SPEC-LIT \
             159.7; it launches nothing, and its device counterpart \
             particle_step in src/dust/device.rs is gated there by \
             dust_particle_step_replays_under_capture",
        ),
    ),
    (
        "src/dust/progress.rs",
        Stance::Refused(
            "`ProgressEquation::solve` is one outer iteration of the c~ equation \
             of SPEC-LIT 155.2, and it READS BACK the bounds counter after every \
             solve: 155.2 reports each cell outside [0, 1] and clips none, so the \
             count must reach the host. The linear solve's residual check reads \
             back too. Its kernels' launchers in src/dust/device.rs are gated \
             there by dust_progress_kernels_replay_under_capture",
        ),
    ),
    (
        "src/dust/source.rs",
        Stance::Refused(
            "one dust step calls ProgressEquation::solve, which reads the bounds \
             counter back after every solve (SPEC-LIT 155.2 reports each cell \
             outside [0, 1] and clips none, so the count must reach the host), \
             and its predicted_courant downloads the closures' U_t,ISP. Its \
             three thermo kernels are gated in src/dust/device.rs by \
             dust_source_kernels_replay_under_capture",
        ),
    ),
    (
        "src/dust/vent.rs",
        Stance::Refused(
            "the one-domain vent's trigger (SPEC-LIT 158.1) gathers the \
             membrane's cell pressures with presGather and DOWNLOADS them after \
             every step, because the opening is a host decision that swaps the \
             mesh the run steps on (SPEC-LIT §158.8); the opening itself is a host round \
             trip of every field. Nothing in it belongs inside a captured step",
        ),
    ),
    // ---- physics with an iteration of its own -----------------------------
    (
        "src/cht.rs",
        Stance::Gate("the_solid_side_iteration_replays_bitwise"),
    ),
    (
        "src/cht/reaction.rs",
        Stance::Refused(
            "the thermal-runaway source (SPEC-LIT 163.7) is host arithmetic \
             at the head of a transient conduction step: the step's start \
             temperature is DOWNLOADED, every reacting cell (or, under \
             regionMean, its region) is integrated adiabatically on the host \
             with a data-dependent sub-step count, and the heat goes back as \
             the solid's source, between two corrections and never inside a \
             captured region. Its `advance` launches no kernel. Alternative: \
             the sub-stepped integration as a device kernel; not implemented",
        ),
    ),
    (
        "src/compressible/mod.rs",
        Stance::Refused(
            "`Compressible::step` is the outer loop of SPEC-LIT 125.3, and its \
             step 8 READS BACK `T`, `p`, `rho`, `u` and `mdot` after every outer \
             iteration: SPEC-LIT 122.3 counts the out-of-bounds cells on the \
             host and stops the run on a nonzero count, and residualControl \
             stops a steady run on the solvers' residuals. A data-dependent \
             stop is the one thing a graph cannot hold. Its equations are each \
             gated on their own (thermo, momentum, pressure, energy). \
             Alternative: a captured inner region per outer iteration with the \
             count reduced on the device; not implemented",
        ),
    ),
    // SPEC-LIT 125.7: the local step is formed at the top of each pseudo
    // step of `Compressible::step`, and its three time-term kernels run only
    // in the equations `Compressible::new` attached it to.
    ("src/compressible/lts.rs", Stance::Via("src/compressible/mod.rs")),
    // SPEC-LIT 126.8: the inlets are rewritten at the top of each outer
    // iteration of `Compressible::step`, so they live inside its loop.
    ("src/compressible/bc.rs", Stance::Via("src/compressible/mod.rs")),
    (
        "src/compressible/exact/riemann.rs",
        Stance::Outside(
            "the exact Riemann solution is a host answer key in f64 - a \
             bisection for the star pressure and a sampler at (x, t) - that a \
             gate compares a computed field against after the run. It launches \
             no kernel and no time loop calls it, so there is nothing to \
             capture or replay. SPEC-LIT 127.2",
        ),
    ),
    ("src/contact_angle.rs", Stance::Via("src/vof.rs")),
    (
        "src/dcmetrics.rs",
        Stance::Outside(
            "data-centre metrics (RCI, ASHRAE class, rack inlet spans) are \
             read out when a result is written, not inside the iteration",
        ),
    ),
    (
        "src/distsolve.rs",
        Stance::Refused(
            "the distributed Krylov solve reads its convergence flag and its \
             residual norms back to the host, and a rank cannot decide to \
             stop without telling the other ranks - the decision is host-side \
             by construction. This is the same reason the adaptive \
             single-rank solver is not capturable and `fixed_iters` exists. \
             Alternative: a fixed sweep count, which removes the read-back; \
             it is not gated here because nothing in the tree yet runs \
             distributed and fixed at once",
        ),
    ),
    (
        "src/distsolve/spmd.rs",
        Stance::Refused(
            "the SPMD PCG and PBiCGStab fill their halos through SpmdHalo \
             and reduce through SpmdReduction, and both copy to the host \
             and hand the bytes to a Comm on every step - host round trips \
             by construction; both are refused by name at run time \
             (an_spmd_pcg_refuses_by_name, an_spmd_pbicgstab_refuses_by_name). \
             Alternative: dist_pcg or dist_pbicgstab in one process, whose \
             exchange and gather are device-only, or a fixed sweep count \
             between exchanges",
        ),
    ),
    (
        "src/energy.rs",
        Stance::Gate("the_energy_correction_replays_bitwise"),
    ),
    ("src/exactsum.rs", Stance::Via("src/distsolve.rs")),
    (
        "src/exactsum/spmd.rs",
        Stance::Refused(
            "the SPMD exact reduction copies the rank's maximum, limbs or \
             gathered partial to the host and hands the bytes to a \
             Comm::allgather on EVERY collective - host round trips by \
             construction; it is refused by name at run time \
             (an_spmd_reduction_refuses_by_name). Alternative: \
             ExactReduction, whose gather is a device-to-device copy and \
             is the one-process form",
        ),
    ),
    (
        "src/fan.rs",
        Stance::Gate("the_fan_source_replays_bitwise"),
    ),
    (
        "src/field/advective.rs",
        Stance::Via("src/field_ops.rs"),
    ),
    ("src/field_ops.rs", Stance::Via("src/momentum.rs")),
    (
        "src/function1/device.rs",
        Stance::Gate("the_ramped_inlet_replays_bitwise"),
    ),
    ("src/fv.rs", Stance::Via("src/momentum.rs")),
    ("src/halo.rs", Stance::Via("src/distsolve.rs")),
    (
        "src/halo/spmd.rs",
        Stance::Refused(
            "the SPMD exchange copies the packed cells to the host, hands \
             them to a Comm and copies the halo back, synchronising the \
             stream twice - host round trips by construction; it is refused \
             by name at run time (an_spmd_halo_refuses_by_name). \
             Alternative: capture the device work BETWEEN two exchanges, or, \
             in one process, use HaloExchange, whose pack and copy are \
             device-only",
        ),
    ),
    ("src/krylov.rs", Stance::Via("src/solver.rs")),
    ("src/ldu_ops.rs", Stance::Via("src/solver.rs")),
    ("src/les.rs", Stance::Via("src/models/les.rs")),
    ("src/marangoni.rs", Stance::Via("src/vof.rs")),
    ("src/mixdiff.rs", Stance::Via("src/species.rs")),
    (
        "src/models/des.rs",
        Stance::Gate("the_des_correction_replays_bitwise"),
    ),
    (
        "src/models/k_epsilon.rs",
        Stance::Gate("a_fixed_iteration_correct_captures_into_a_cuda_graph"),
    ),
    (
        "src/models/k_omega.rs",
        Stance::Gate("the_k_omega_correction_replays_bitwise"),
    ),
    (
        "src/models/k_omega_2006.rs",
        Stance::Gate("the_k_omega_2006_correction_replays_bitwise"),
    ),
    (
        "src/models/k_omega_sst.rs",
        Stance::Gate("the_sst_correction_replays_bitwise"),
    ),
    (
        "src/models/k_omega_sst/kernels.rs",
        Stance::Via("src/models/k_omega_sst.rs"),
    ),
    (
        "src/models/ke_variants.rs",
        Stance::Gate("both_ke_variants_replay_bitwise"),
    ),
    (
        "src/models/launder_sharma.rs",
        Stance::Gate("the_launder_sharma_correction_replays_bitwise"),
    ),
    (
        "src/models/les.rs",
        Stance::Gate("the_les_correction_replays_bitwise"),
    ),
    (
        "src/models/les_keqn.rs",
        Stance::Gate("the_les_keqn_correction_replays_bitwise"),
    ),
    (
        "src/models/menter_gamma.rs",
        Stance::Gate("the_gamma_transition_correction_replays_bitwise"),
    ),
    (
        "src/models/sas.rs",
        Stance::Gate("the_sas_correction_replays_bitwise"),
    ),
    (
        "src/models/spalart_allmaras.rs",
        Stance::Gate("the_spalart_allmaras_correction_replays_bitwise"),
    ),
    (
        "src/models/spalart_allmaras/conservative.rs",
        Stance::Via("src/models/spalart_allmaras.rs"),
    ),
    (
        "src/models/transition.rs",
        Stance::Gate("the_transition_correction_replays_bitwise"),
    ),
    (
        "src/mesh/ale.rs",
        Stance::Gate("the_ale_step_replays_bitwise"),
    ),
    (
        "src/mesh/gpuemit.rs",
        Stance::Outside(
            "the polyMesh emitter runs when a mesh is BUILT - at setup, or at \
             an adapt - and never inside an iteration, for exactly the reason \
             src/mesh/gpugeom.rs is Outside: the mesh it produces is the one a \
             captured graph would have to be recaptured against. It also \
             downloads four times mid-sequence, because sizing an allocation \
             is a host act, and SPEC-LIT 81.3's capture guard refuses a host \
             round trip by name while a capture is recording - so it could \
             not be captured even if someone wanted it to be. SPEC-LIT 84.8",
        ),
    ),
    (
        "src/mesh/gpugeom.rs",
        Stance::Outside(
            "the finite-volume geometry sweep runs when a mesh is BUILT - at \
             setup, or at an adapt - and never inside an iteration. There is \
             nothing here for a time loop to lose: a captured graph bakes the \
             device pointers of the mesh it was captured on, so a mesh that \
             has just been rebuilt is by definition on the far side of a \
             recapture, which is the same argument src/adapt.rs is refused \
             under. SPEC-LIT 82.8. The same four kernels also run INSIDE a \
             time step since SPEC-LIT 105.2, launched by src/mesh/ale.rs against \
             resident inputs, and that module carries its own Gate row",
        ),
    ),
    (
        "src/momentum.rs",
        Stance::Gate("the_momentum_predictor_replays_bitwise"),
    ),
    (
        "src/monitor.rs",
        Stance::Refused(
            "the values at points, the forces and the averages are taken AFTER \
             a step, outside whatever region a driver captures: which columns \
             are due and where a row goes in the block are the host's to say, \
             and every few rows one copy to pinned memory starts. Monitor::step \
             refuses a capture by name. Alternative: a run captures its step as \
             before and calls the monitor between replays. SPEC-LIT 166.5",
        ),
    ),
    (
        "src/parcels.rs",
        Stance::Gate("the_graph_is_captured_once_and_replayed"),
    ),
    (
        "src/parcels/couple.rs",
        Stance::Gate("the_coupling_captures_once_and_replays"),
    ),
    (
        "src/parcels/deposit.rs",
        Stance::Gate("the_sort_and_the_gather_capture_once_and_replay"),
    ),
    ("src/precon.rs", Stance::Via("src/solver.rs")),
    (
        "src/pressure/amgx.rs",
        Stance::Refused(
            "AMGX is a third-party library whose solve is opaque to this \
             crate: it owns its own streams and its own allocation. The \
             feature is off by default and the backend is not built, so \
             there is nothing here to capture. Alternative: the crate's own \
             PCG/PBiCGStab, which is gated by src/solver.rs",
        ),
    ),
    (
        "src/pressure/fft.rs",
        Stance::Refused(
            "FftBackend::solve DOWNLOADS the matrix to the host on every \
             call - `upper` always, `diag` and `lower` under the default \
             EverySolve - and re-derives the whole operator on the host, \
             then WRITES the three eigenvalue tables from the host; both \
             calls are refused inside a capture, by name. Measured, not \
             asserted: `the_cufft_solve_is_not_capturable_and_says_which_call`. \
             Alternative: a frozen mode - eigenvalue tables resident, plans \
             fixed, the structure trusted instead of re-read - which would \
             remove the per-solve operator check this backend exists to \
             make; not implemented",
        ),
    ),
    ("src/pressure/mod.rs", Stance::Gate("the_pressure_backend_dispatch_replays_bitwise")),
    ("src/properties.rs", Stance::Gate("the_property_evaluation_replays_bitwise")),
    (
        "src/psychro.rs",
        Stance::Gate("the_psychrometric_update_replays_bitwise"),
    ),
    (
        "src/radiation/dom.rs",
        Stance::Gate("dom_replays_under_capture"),
    ),
    (
        "src/radiation/dom_sweep.rs",
        Stance::Gate("the_sweep_replays_under_capture"),
    ),
    (
        "src/radiation/p1.rs",
        Stance::Gate("p1_solve_replays_under_capture"),
    ),
    (
        "src/radiation/wsgg.rs",
        Stance::Gate("wsgg_p1_replays_under_capture"),
    ),
    ("src/rheology.rs", Stance::Via("src/momentum.rs")),
    (
        "src/rigid_body.rs",
        Stance::Refused(
            "the rigid body is loosely coupled through the HOST: every time \
             step downloads the twelve numbers of the force reduction, \
             integrates Euler's equations on the host, and writes the jets' \
             world velocities with Gpu::write - a host round trip and a host \
             write, both refused inside a capture by name (SPEC-LIT 81.3, \
             SPEC-LIT 161.6). The point map and the wall condition are pure \
             device maps and the step that moves the mesh is \
             src/mesh/ale.rs's, which is gated. Alternative: integrate the \
             body on the device from the resident force and pass the state \
             through device memory; not implemented",
        ),
    ),
    (
        "src/s2s.rs",
        Stance::Gate("the_s2s_exchange_replays_bitwise"),
    ),
    ("src/scalar_transport.rs", Stance::Via("src/species.rs")),
    ("src/simple.rs", Stance::Gate("the_simple_outer_corrector_replays_bitwise")),
    (
        "src/solid/block.rs",
        Stance::Gate("the_block_assembly_replays_bitwise"),
    ),
    (
        "src/solid/coupled.rs",
        Stance::Gate("the_block_coupled_solve_replays_bitwise"),
    ),
    (
        "src/solid/displacement.rs",
        Stance::Gate("the_displacement_iteration_replays_bitwise"),
    ),
    (
        "src/solid/outer.rs",
        Stance::Refused(
            "the Aitken outer loop reads ||r|| and two dot products back to the \
             host every iteration to choose omega and to stop; the region inside \
             one iteration - one Picard application - is what the displacement \
             module's capture gate replays bitwise (src/solid/displacement.rs). \
             Alternative: the device reduction - the norm, both dot products and \
             the update as kernels, omega chosen without a download; not \
             implemented",
        ),
    ),
    (
        "src/solid/stress.rs",
        Stance::Outside("stress, von Mises, principal stresses, the hydrostatic/deviatoric split and |u| are read out from the converged displacement when a result is written, not inside the outer iteration; the fixtures are host-only"),
    ),
    (
        "src/solver.rs",
        Stance::Gate("the_fixed_iteration_solve_replays_bitwise"),
    ),
    ("src/sources.rs", Stance::Via("src/energy.rs")),
    (
        "src/species.rs",
        Stance::Gate("the_species_correction_replays_bitwise"),
    ),
    ("src/timescheme.rs", Stance::Via("src/momentum.rs")),
    ("src/turbulence.rs", Stance::Via("src/models/k_epsilon.rs")),
    (
        "src/vof.rs",
        Stance::Refused(
            "`Vof::step` computes the alpha Courant number on the device, \
             DOWNLOADS it, and derives from it the MULES sub-cycle count it \
             then loops over on the host. A data-dependent trip count is the \
             one thing a graph cannot hold: it would record the count the \
             capture happened to see and replay that count for ever, on every \
             flux field. Everything else in the step - the momentum \
             predictor, the pressure correctors - is capturable and is gated \
             through src/momentum.rs and src/solver.rs. Measured, not \
             asserted: `the_refusal_is_measured_and_not_asserted`. \
             A PRESCRIBED nAlphaSubCycles is now read (T20-VOF-01, SPEC-LIT \
             20.2), but the step still downloads the alpha Courant number to \
             guard that count against maxAlphaCo and to drive the adaptive \
             step, so the read-back and this refusal stand. Remaining \
             alternative: drop the download under a prescribed count with a \
             fixed step",
        ),
    ),
    ("src/vof_interface_heat.rs", Stance::Via("src/vof.rs")),
    ("src/vof_interface_layer.rs", Stance::Via("src/vof.rs")),
    (
        "src/vv/rans1d.rs",
        Stance::Outside(
            "the 1-D RANS pipe oracle is a host answer key in f64 - its sweeps \
             are its own fixed-point iteration on the radial cell set, run \
             before or after a solve for a gate to compare against. It launches \
             no kernel and no time loop calls it, so there is nothing to \
             capture or replay. SPEC-LIT 143.1",
        ),
    ),
    ("src/wallfunctions.rs", Stance::Via("src/models/k_epsilon.rs")),
];

/// How many rows may resolve to [`Terminal::Ungated`].
///
/// A ratchet, in the sense of `SPEC-LIT` 80.4: it is allowed to fall and never
/// to rise. The debt is ZERO: the three modules that carried it stand as two
/// gates - `the_simple_outer_corrector_replays_bitwise` and
/// `the_pressure_backend_dispatch_replays_bitwise` - and one measured
/// refusal, `src/pressure/fft.rs`. A module that lands tomorrow without a
/// gate does not quietly join a list: it has to defend a rise from zero in
/// its own diff, and raising this ceiling is exactly that edit.
///
/// The rise to 4 was defended in the diff that made it, for
/// `src/models/menter_gamma.rs` (SPEC-LIT 90) before anything could ATTACH
/// the model; the wiring has since landed, the model rides inside the SST
/// `correct`, and `the_gamma_transition_correction_replays_bitwise` gates
/// it - which is the fall the ratchet exists to record.
pub const UNGATED_CEILING: usize = 0;

// ==========================================================================
//  81.8  The population, read off disk
// ==========================================================================

/// The two files that implement the registry itself. They are not physics and
/// they launch nothing; they are excluded by name so that the predicate below
/// does not match the source code of the predicate.
const NOT_PHYSICS: &[&str] = &["src/capture.rs", "src/capture/registry.rs"];

/// Method names that mean "advance this module by one iteration". The dust
/// step's entry is `before_flow` (SPEC-LIT 157.4): it drives other modules'
/// kernels and has none of its own, and the population must see it for the
/// same reason the four turbulence names are here.
const ITERATION_ENTRIES: &[&str] =
    &["before_flow", "correct", "step", "update", "solve", "advance"];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn rel(p: &Path) -> String {
    p.strip_prefix(root())
        .unwrap_or(p)
        .display()
        .to_string()
        .replace(std::path::MAIN_SEPARATOR, "/")
}

/// Does this source text put work on the device, or drive an iteration?
///
/// Two predicates, both deliberately syntactic:
///
/// * it contains a kernel launch. `launch_builder` is the **only** way a
///   `CudaFunction` is executed anywhere in this crate - `no_other_launch_path`
///   holds that - so this catches every kernel owner;
/// * or it declares `pub fn correct/step/update/solve/advance(`, which is what
///   a module that orchestrates other modules' kernels looks like. Four
///   turbulence models own no kernels at all and would be invisible without
///   this half.
fn is_device_module(text: &str) -> bool {
    let launch = ["launch", "_builder("].concat();
    if text.contains(&launch) {
        return true;
    }
    text.lines().any(|l| {
        let l = l.trim_start();
        ITERATION_ENTRIES.iter().any(|e| {
            l.starts_with(&format!("pub fn {e}("))
        })
    })
}

/// Every `.rs` under `src/`, excluding `src/bin/` (binaries are drivers, not
/// modules) and the registry's own two files.
fn population() -> BTreeSet<String> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(&root().join("src"), &mut files);

    let mut out = BTreeSet::new();
    for p in files {
        let r = rel(&p);
        if r.starts_with("src/bin/") || NOT_PHYSICS.contains(&r.as_str()) {
            continue;
        }
        if is_device_module(&fs::read_to_string(&p).unwrap_or_default()) {
            out.insert(r);
        }
    }
    out
}

/// Follow `Via` to whatever it ends at. Cycles and dangling owners are errors,
/// not silent `Ungated`.
fn terminal(file: &str, by_path: &BTreeMap<&str, Stance>) -> Result<Terminal, String> {
    let mut seen = Vec::new();
    let mut cur = file;
    loop {
        if seen.contains(&cur) {
            seen.push(cur);
            return Err(format!("Via cycle: {}", seen.join(" -> ")));
        }
        seen.push(cur);
        match by_path.get(cur) {
            None => {
                return Err(format!(
                    "{} names owner '{cur}', which has no row",
                    seen[0]
                ))
            }
            Some(Stance::Gate(_)) => return Ok(Terminal::Gated),
            Some(Stance::Outside(_)) => return Ok(Terminal::Outside),
            Some(Stance::Refused(_)) => return Ok(Terminal::Refused),
            Some(Stance::Ungated(_)) => return Ok(Terminal::Ungated),
            Some(Stance::Via(owner)) => cur = owner,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn by_path() -> BTreeMap<&'static str, Stance> {
        REGISTRY.iter().copied().collect()
    }

    /// Every source file in the tree, so a gate can be looked up by name.
    fn all_sources() -> Vec<(String, String)> {
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            let Ok(rd) = fs::read_dir(dir) else { return };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
                    out.push(p);
                }
            }
        }
        let mut files = Vec::new();
        walk(&root().join("src"), &mut files);
        files.sort();
        files
            .into_iter()
            .map(|p| (rel(&p), fs::read_to_string(&p).unwrap_or_default()))
            .collect()
    }

    /// **The whole point.** The table covers the tree exactly: nothing on disk
    /// is missing from it, nothing in it is missing from disk.
    #[test]
    fn every_device_module_is_classified() {
        let on_disk = population();
        let in_table: BTreeSet<String> =
            REGISTRY.iter().map(|(p, _)| (*p).to_string()).collect();

        let unclassified: Vec<&String> = on_disk.difference(&in_table).collect();
        assert!(
            unclassified.is_empty(),
            "{} module(s) launch a kernel or drive an iteration and have no \
             row in the capture registry. A module is gated, or excused by \
             name, or it stops here - SPEC-LIT 81.6:\n  {}",
            unclassified.len(),
            unclassified
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join("\n  ")
        );

        let stale: Vec<&String> = in_table.difference(&on_disk).collect();
        assert!(
            stale.is_empty(),
            "{} row(s) in the capture registry name a file that is not in the \
             population - it was renamed, deleted, or it no longer touches \
             the device:\n  {}",
            stale.len(),
            stale
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join("\n  ")
        );

        assert_eq!(REGISTRY.len(), on_disk.len(), "one row per module");
    }

    /// The registry has no duplicate rows, and the paths are the normal form
    /// the population produces.
    #[test]
    fn the_registry_is_a_map() {
        let mut seen = BTreeSet::new();
        for (p, _) in REGISTRY {
            assert!(seen.insert(*p), "'{p}' appears twice in the registry");
            assert!(!p.contains('\\'), "'{p}': use forward slashes");
            assert!(p.starts_with("src/"), "'{p}': paths are relative to rust/");
        }
    }

    /// A `Via` row must end somewhere. A chain that loops, or that names an
    /// owner with no row, is the way a hand-kept table pretends to coverage
    /// it does not have.
    #[test]
    fn every_via_chain_terminates() {
        let map = by_path();
        for (p, s) in REGISTRY {
            if !matches!(s, Stance::Via(_)) {
                continue;
            }
            match terminal(p, &map) {
                Ok(_) => {}
                Err(e) => panic!("{p}: {e}"),
            }
        }
    }

    /// A `Gate` row must name a test that exists, exactly once, and that test
    /// must actually run the protocol. A gate that names a function that does
    /// not capture anything is the same defect as no gate, wearing a name.
    #[test]
    fn every_gate_names_a_test_that_runs_the_protocol() {
        let sources = all_sources();
        for (p, s) in REGISTRY {
            let Stance::Gate(name) = s else { continue };
            let needle = format!("fn {name}(");

            let hits: Vec<&(String, String)> =
                sources.iter().filter(|(_, t)| t.contains(&needle)).collect();
            assert_eq!(
                hits.len(),
                1,
                "'{p}' is gated by `{name}`, and that function is defined in \
                 {} place(s) in the tree, not one: {:?}",
                hits.len(),
                hits.iter().map(|(f, _)| f.as_str()).collect::<Vec<_>>()
            );

            let (file, text) = hits[0];
            let at = text.find(&needle).expect("just matched");

            // The body: from the definition to whichever comes first of the
            // next `#[test]` at either nesting this crate uses. Taking a
            // fixed slab instead would let a gate borrow the word `capture`
            // from the test AFTER it, which is the whole check gone.
            let rest = &text[at..];
            let end = ["\n#[test]", "\n    #[test]"]
                .iter()
                .filter_map(|marker| rest[1..].find(marker).map(|i| i + 1))
                .min()
                .unwrap_or(rest.len());
            let body = &rest[..end];

            assert!(
                body.contains("capture_replays_bitwise") || body.contains(".capture("),
                "'{p}' is gated by `{name}` in {file}, but that function \
                 neither calls capture_replays_bitwise nor captures a graph \
                 itself. A gate that does not capture is not a gate - \
                 SPEC-LIT 81.6"
            );

            // It has to be a test, or nothing runs it. Everything between the
            // nearest `#[test]` above and the definition must be attributes,
            // doc comments or blank - anything else means that attribute
            // belongs to some other item and this one is unmarked.
            let before = &text[..at];
            let marked = before.rfind("#[test]").is_some_and(|i| {
                text[i + "#[test]".len()..at].lines().all(|l| {
                    let l = l.trim();
                    l.is_empty()
                        || l.starts_with("#[")
                        || l.starts_with("//")
                        || l.starts_with("pub ")
                        || l.starts_with("async ")
                })
            });
            assert!(
                marked,
                "'{p}': `{name}` in {file} is not marked #[test] - the nearest \
                 #[test] above it belongs to something else - so nothing runs \
                 it, and the gate is a name"
            );
        }
    }

    /// The ungated debt is counted and capped. `Via` rows count against the
    /// same ceiling as the modules they point at, so a new module cannot
    /// borrow coverage from an owner that has none.
    #[test]
    fn the_ungated_debt_is_within_the_published_ceiling() {
        let map = by_path();
        let mut ungated = Vec::new();
        let mut tally: BTreeMap<&str, usize> = BTreeMap::new();

        for (p, _) in REGISTRY {
            let t = terminal(p, &map).unwrap_or_else(|e| panic!("{p}: {e}"));
            *tally.entry(match t {
                Terminal::Gated => "gated",
                Terminal::Outside => "outside the iteration",
                Terminal::Refused => "refused, by name",
                Terminal::Ungated => "UNGATED",
            })
            .or_default() += 1;
            if t == Terminal::Ungated {
                ungated.push(*p);
            }
        }

        println!("\n  CUDA-graph capture registry ({} modules)", REGISTRY.len());
        for (k, v) in &tally {
            println!("    {v:>3}  {k}");
        }
        if !ungated.is_empty() {
            println!("    ungated: {}", ungated.join(", "));
        }

        assert!(
            ungated.len() <= UNGATED_CEILING,
            "{} module(s) resolve to UNGATED and the published ceiling is \
             {UNGATED_CEILING}. The ceiling falls, it does not rise - gate \
             one, or say in the diff why the ceiling had to go up:\n  {}",
            ungated.len(),
            ungated.join("\n  ")
        );
    }

    /// The population predicate rests on `launch_builder` being the only way
    /// this crate runs a kernel. If that stops being true the predicate stops
    /// finding modules, and the registry silently covers a smaller tree.
    #[test]
    fn no_other_launch_path() {
        // Assembled rather than spelled, for the reason SPEC-LIT 69.3 gives:
        // a file that lists a forbidden token must not itself trip on it.
        let banned = [
            ["cuLaunch", "Kernel"].concat(),
            ["launch", "_async"].concat(),
            ["cuGraphAdd", "KernelNode"].concat(),
            ["launch", "_on_stream"].concat(),
        ];
        for (f, t) in all_sources() {
            if NOT_PHYSICS.contains(&f.as_str()) {
                continue;
            }
            for b in &banned {
                assert!(
                    !t.contains(b.as_str()),
                    "{f} launches a kernel through `{b}`. The capture \
                     registry finds device modules by looking for \
                     launch_builder; another launch path makes a module \
                     invisible to it - SPEC-LIT 81.8"
                );
            }
        }
    }

    /// The two excluded files really are excluded for the stated reason:
    /// they exist, and they launch nothing.
    #[test]
    fn the_excluded_files_launch_nothing() {
        for f in NOT_PHYSICS {
            let p = root().join(f);
            let t = fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("{f} is excluded but missing: {e}"));
            let launch = ["launch", "_builder(&"].concat();
            assert!(
                !t.contains(&launch),
                "{f} is excluded from the capture population but it launches \
                 a kernel"
            );
        }
    }
}
