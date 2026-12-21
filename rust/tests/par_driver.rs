// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! SPEC-LIT §138.8's gates - the parallel driver `ofgpu-par`, in BOTH builds.
//!
//! An integration test because the library's own test target does not
//! compile under `--features single`, and because the driver is a binary:
//! each test runs `ofgpu-par` as a child process and reads its exit status,
//! its gate lines and its refusals. The refusals run before any device is
//! opened. The GPU test runs the threads transport on a reduced copy of
//! `cases/plume.jsonc` and counts the gate lines, so a gate that stopped
//! running would fail here as surely as a gate that failed. It also covers
//! `ofgpu-decompose`'s SPEC-LIT 138.9 notice (T20-PAR-03b).
//!
//! Class D of docs/17 §5.1: exact bytes and exact counts.
//!
//! Provenance: ORIGINAL - the driver under test is this project's own design
//! (SPEC-LIT §138.8, PAR-07). No external source. No GPL-licensed source was
//! consulted.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn exe() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ofgpu-par"));
    for var in ["PMI_RANK", "PMI_SIZE", "OFGPU_DEVICES"] {
        c.env_remove(var);
    }
    c
}

fn plume() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../cases/plume.jsonc")
}

fn text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

/// Runs `ofgpu-par` and returns its stderr, asserting a non-zero exit and
/// that every word in `names` is in the message.
fn refused(cmd: &mut Command, names: &[&str]) -> String {
    let o = cmd.output().expect("run ofgpu-par");
    let (out, err) = text(&o);
    assert!(!o.status.success(), "accepted: {out}{err}");
    assert!(err.starts_with("ofgpu-par: "), "the message: {err}");
    for n in names {
        assert!(err.contains(n), "the refusal does not name `{n}`: {err}");
    }
    assert!(!out.contains("PASS"), "a refused run printed a gate: {out}");
    err
}

/// `-comm mpi` is refused by name: the transport is PAR-06, deferred.
#[test]
fn par_refuses_mpi_by_name() {
    let p = plume();
    refused(
        exe().arg(&p).args(["-np", "2", "-comm", "mpi"]),
        &["-comm mpi", "deferred", "PAR-06", "-comm threads"],
    );
}

/// A PMI launcher's environment is refused by name whatever `-comm` says:
/// `PMI_RANK` and `PMI_SIZE` together, and each alone.
#[test]
fn par_refuses_mpiexec_environment() {
    let p = plume();
    let want = ["mpiexec", "deferred", "PAR-06", "-comm threads"];
    let err = refused(
        exe()
            .arg(&p)
            .args(["-np", "2", "-comm", "threads"])
            .env("PMI_RANK", "0")
            .env("PMI_SIZE", "2"),
        &want,
    );
    assert!(err.contains("PMI_RANK"), "{err}");
    let err = refused(exe().arg(&p).env("PMI_SIZE", "4"), &want);
    assert!(err.contains("PMI_SIZE"), "{err}");
    let err = refused(exe().arg(&p).env("PMI_RANK", "1"), &want);
    assert!(err.contains("PMI_RANK"), "{err}");
}

/// An unknown transport, a zero or malformed rank count and an unknown
/// partitioner are refused by name.
#[test]
fn par_refuses_bad_options() {
    let p = plume();
    refused(exe().arg(&p).args(["-comm", "tcp"]), &["-comm 'tcp'", "threads"]);
    refused(exe().arg(&p).args(["-np", "2,0"]), &["-np '2,0'", "at least 1"]);
    refused(exe().arg(&p).args(["-np", "x"]), &["-np 'x'"]);
    refused(exe().arg(&p).args(["-method", "metis"]), &["'metis'", "hilbert"]);
    refused(exe().arg(&p).arg("-frobnicate"), &["unknown option '-frobnicate'"]);
}

/// **The gate.** `cases/plume.jsonc` at 28 x 12 x 5 cells, `-np 2,3,4
/// -comm threads`: 3 partitioners x (2 + 3 + 4) rotations = 27 rotations,
/// each with a MAP, HALO and REDUCTION line and a PCG and PBiCGStab line,
/// every one PASS, and the verdict PASS with exit status 0.
///
/// SPEC-LIT 138.9 (T20-PAR-03): the run names the case's unused settings in
/// ONE notice on stderr - the six JSONC blocks - and its stdout is unchanged.
#[test]
fn par_threads_gates_pass_on_a_small_plume() {
    let case = small_plume("gates");
    let o = exe()
        .arg(&case)
        .args(["-np", "2,3,4", "-comm", "threads", "-quiet"])
        .output()
        .expect("run ofgpu-par");
    if let Some(dir) = case.parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
    let (out, err) = text(&o);
    assert!(o.status.success(), "ofgpu-par failed:\n{out}\n{err}");
    assert_eq!(notice_groups(&err), PLUME_GROUPS, "the notice: {err}");

    let count = |gate: &str| {
        out.lines()
            .filter(|l| l.contains(&format!(" {gate} PASS - ")))
            .count()
    };
    assert_eq!(count("MAP      "), 27, "{out}");
    assert_eq!(count("HALO     "), 27, "{out}");
    assert_eq!(count("REDUCTION"), 27, "{out}");
    assert_eq!(count("PCG      "), 27, "{out}");
    assert_eq!(count("PBiCGStab"), 27, "{out}");
    assert!(!out.contains("FAIL"), "{out}");
    let last = out.lines().last().unwrap_or("");
    assert!(
        last.starts_with("ofgpu-par: PASS - 9 worlds, 27 rotations"),
        "the verdict: {last}"
    );
    // Every HALO line compared ghost cells: a cut with no halo proves nothing.
    for l in out.lines().filter(|l| l.contains(" HALO      PASS")) {
        assert!(!l.contains(" + 0 ghost"), "no ghost cells: {l}");
    }
}

/// SPEC-LIT 139.10 (PAR-14)'s fixtures: a fresh generated cavity case under
/// the temp dir, removed first - the BASE side of every one-setting pair.
fn base_case(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ofgpu-par14-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    ofgpu::blockgen::write_case(&dir, ofgpu::blockgen::CaseKind::Cavity, 8, 8, 1)
        .expect("write the base case");
    dir
}

/// SPEC-LIT 138.9 (T20-PAR-03): the generated cavity of [`base_case`] with
/// `system/`, `0/` and every regular file directly in `constant/` removed -
/// `constant/polyMesh/` alone, a case that states nothing but its mesh.
fn mesh_only_case(tag: &str) -> PathBuf {
    let dir = base_case(tag);
    std::fs::remove_dir_all(dir.join("system")).expect("remove system/");
    std::fs::remove_dir_all(dir.join("0")).expect("remove 0/");
    for e in std::fs::read_dir(dir.join("constant")).expect("read constant/") {
        let p = e.expect("constant/ entry").path();
        if p.is_file() {
            std::fs::remove_file(&p).expect("remove a constant/ file");
        }
    }
    assert!(dir.join("constant/polyMesh/owner").is_file(), "the mesh is gone");
    dir
}

/// `cases/plume.jsonc` at 28 x 12 x 5 cells, written to its own temp dir.
fn small_plume(tag: &str) -> PathBuf {
    let src = std::fs::read_to_string(plume()).expect("read cases/plume.jsonc");
    let full = "\"cells\":  [98, 42, 20]";
    assert_eq!(src.matches(full).count(), 1, "the plume case's cell line moved");
    let small = src.replace(full, "\"cells\":  [28, 12, 5]");
    let dir = std::env::temp_dir().join(format!("ofgpu-par-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let case = dir.join("plume_small.jsonc");
    std::fs::write(&case, small).expect("write the case");
    case
}

/// SPEC-LIT 138.9's C1: the `-check` stdout line for `case`.
fn check_line(case: &Path, n: usize, names: &str) -> String {
    format!(
        "ofgpu-par -check: {}: the case mode runs the MAP, HALO, REDUCTION and KRYLOV ({names}) \
         gates of SPEC-LIT 138.8 on this mesh of {n} cells with the gates' own systems; it solves \
         none of the case's equations (SPEC-LIT 138.9)",
        case.display()
    )
}

/// SPEC-LIT 138.9's N1 for a case directory, its group lines given.
fn notice_for(case: &Path, groups: &[&str]) -> String {
    let lines: Vec<String> = groups.iter().map(|g| format!("  {g}")).collect();
    format!(
        "ofgpu-par: note: {}: the case mode runs the MAP, HALO, REDUCTION and KRYLOV gates of \
         SPEC-LIT 138.8 on the case's mesh with the gates' own systems and controls, and uses \
         nothing else the case states (SPEC-LIT 138.9). Not used:\n{}\n  (the gates run the same \
         with or without them; ofgpu-par solves a flow decomposed only in -solve simple, the \
         lid-driven cavity of SPEC-LIT 139.4)",
        case.display(),
        lines.join("\n")
    )
}

/// The group lines of `err`, which must be exactly ONE N1 notice and nothing
/// else (blank lines aside), each without its two leading spaces.
fn notice_groups(err: &str) -> Vec<String> {
    let lines: Vec<&str> = err.lines().filter(|l| !l.is_empty()).collect();
    assert!(lines.len() >= 3, "not a notice: {err}");
    assert!(
        lines[0].starts_with("ofgpu-par: note: ") && lines[0].ends_with(" Not used:"),
        "the notice's first line: {err}"
    );
    assert!(
        lines[lines.len() - 1].starts_with("  (the gates run the same with or without them;"),
        "the notice's last line: {err}"
    );
    assert_eq!(err.matches("Not used:").count(), 1, "one notice: {err}");
    let body = &lines[1..lines.len() - 1];
    for l in body {
        assert!(l.starts_with("  ") && !l.starts_with("   "), "a group line: {l:?} in {err}");
    }
    body.iter().map(|l| l[2..].to_string()).collect()
}

/// The six groups a JSONC plume states outside its mesh (SPEC-LIT 138.9).
const PLUME_GROUPS: [&str; 6] = [
    "physics",
    "turbulence",
    "patches (T, U, epsilon, k, nut, omega, p)",
    "initial",
    "numerics",
    "run",
];

/// `-check` accepts `dir`: exit 0 and its `-check:` line (SPEC-LIT 138.9's
/// C1; a case's unused settings are named on stderr, which this ignores).
fn accepted(cmd: &mut Command) {
    let o = cmd.output().expect("run ofgpu-par -check");
    let (out, err) = text(&o);
    assert!(o.status.success(), "refused:\n{out}\n{err}");
    assert!(
        out.contains("ofgpu-par -check:"),
        "no -check line:\n{out}\n{err}"
    );
    assert!(!out.contains("PASS"), "a -check run printed a gate: {out}");
}

/// SPEC-LIT 13.4.1's shape, on SPEC-LIT 139.10's refusal list: for every
/// unconverted path the BASE case is accepted by `ofgpu-par <dir> -check`,
/// ONE setting is turned, and the same command is refused naming the row's
/// name and `139.10`. No GPU is needed - the refusals and the loader run
/// before any device is opened.
#[test]
fn par_check_refuses_every_unconverted_path_by_name() {
    // VOF: `0/alpha.water` exists.
    let d = base_case("vof");
    accepted(exe().arg(&d).arg("-check"));
    std::fs::write(d.join("0/alpha.water"), "internalField uniform 0;\n").expect("write");
    refused(exe().arg(&d).arg("-check"), &["VOF", "139.10"]);

    // The dust model: cloudProperties stating `dustCloud`.
    let d = base_case("dust");
    accepted(exe().arg(&d).arg("-check"));
    std::fs::write(d.join("constant/cloudProperties"), "dustCloud { }\n").expect("write");
    refused(exe().arg(&d).arg("-check"), &["dust model", "139.10"]);

    // Parcels: cloudProperties without `dustCloud`.
    let d = base_case("parcels");
    accepted(exe().arg(&d).arg("-check"));
    std::fs::write(d.join("constant/cloudProperties"), "capacity 4;\n").expect("write");
    refused(exe().arg(&d).arg("-check"), &["parcels", "139.10"]);

    // LTS: `ddtSchemes/default localEuler` in the generated fvSchemes.
    let d = base_case("lts");
    accepted(exe().arg(&d).arg("-check"));
    let p = d.join("system/fvSchemes");
    let src = std::fs::read_to_string(&p).expect("read fvSchemes");
    let steady = "default         steadyState;";
    assert_eq!(src.matches(steady).count(), 1, "the generated fvSchemes moved");
    std::fs::write(&p, src.replacen(steady, "default         localEuler;", 1)).expect("write");
    refused(exe().arg(&d).arg("-check"), &["LTS", "139.10"]);

    // AMR: `dynamicFvMesh dynamicRefineFvMesh`.
    let d = base_case("amr");
    accepted(exe().arg(&d).arg("-check"));
    std::fs::write(d.join("constant/dynamicMeshDict"), "dynamicFvMesh dynamicRefineFvMesh;\n")
        .expect("write");
    refused(exe().arg(&d).arg("-check"), &["AMR", "139.10"]);

    // ALE: `dynamicFvMesh` anything else; the static base side is accepted.
    let d = base_case("ale");
    std::fs::write(d.join("constant/dynamicMeshDict"), "dynamicFvMesh staticFvMesh;\n")
        .expect("write");
    accepted(exe().arg(&d).arg("-check"));
    std::fs::write(
        d.join("constant/dynamicMeshDict"),
        "dynamicFvMesh dynamicMotionSolverFvMesh;\n",
    )
    .expect("write");
    refused(exe().arg(&d).arg("-check"), &["ALE", "139.10"]);

    // CHT multi-region.
    let d = base_case("cht");
    accepted(exe().arg(&d).arg("-check"));
    std::fs::write(
        d.join("constant/regionProperties"),
        "regions ( fluid (air) solid (wall) );\n",
    )
    .expect("write");
    refused(exe().arg(&d).arg("-check"), &["CHT multi-region", "139.10"]);

    // Reacting chemistry.
    let d = base_case("chem");
    accepted(exe().arg(&d).arg("-check"));
    std::fs::write(d.join("constant/chemistryProperties"), "chemistry on;\n").expect("write");
    refused(exe().arg(&d).arg("-check"), &["reacting chemistry", "139.10"]);

    // ofgpu-compressible.
    let d = base_case("compressible");
    accepted(exe().arg(&d).arg("-check"));
    std::fs::write(
        d.join("constant/thermophysicalProperties"),
        "thermoType { type hePsiThermo; }\n",
    )
    .expect("write");
    refused(exe().arg(&d).arg("-check"), &["ofgpu-compressible", "139.10"]);

    // Radiation: the model's own name; the `none` base side is accepted.
    let d = base_case("rad-p1");
    std::fs::write(d.join("constant/radiationProperties"), "radiationModel none;\n")
        .expect("write");
    accepted(exe().arg(&d).arg("-check"));
    std::fs::write(d.join("constant/radiationProperties"), "radiationModel P1;\n").expect("write");
    refused(exe().arg(&d).arg("-check"), &["P1", "139.10"]);

    let d = base_case("rad-fvdom");
    accepted(exe().arg(&d).arg("-check"));
    std::fs::write(d.join("constant/radiationProperties"), "radiationModel fvDOM;\n")
        .expect("write");
    refused(exe().arg(&d).arg("-check"), &["fvDOM", "139.10"]);

    // The flags: the pbicgstab base side is accepted, fft refused; the
    // no-flag base side is accepted, -graph refused.
    let d = base_case("backend");
    accepted(exe().arg(&d).arg("-check").args(["-backend", "pbicgstab"]));
    refused(
        exe().arg(&d).arg("-check").args(["-backend", "fft"]),
        &["FFT backend", "139.10"],
    );

    let d = base_case("graph");
    accepted(exe().arg(&d).arg("-check"));
    refused(exe().arg(&d).arg("-check").arg("-graph"), &["CUDA-graph capture", "139.10"]);
}

/// Runs `ofgpu-par <case> -check [extra]` and returns (exit 0?, stdout, stderr).
fn check_run(case: &Path, extra: &[&str]) -> (bool, String, String) {
    let o = exe().arg(case).arg("-check").args(extra).output().expect("run ofgpu-par -check");
    let (out, err) = text(&o);
    (o.status.success(), out, err)
}

/// SPEC-LIT 138.9 (T20-PAR-03, ADDENDUM 1), contract C-H on the case mode:
/// every setting a case states outside its mesh is NAMED in one notice on
/// stderr (N1), after every refusal and before any device; `-check` prints
/// C1 and the exit code is the run's. Host only: every command is `-check`.
#[test]
fn par_case_mode_names_every_setting_it_does_not_use() {
    let both = "PCG, PBiCGStab";
    let fv = "solvers\n{\n    p { solver PCG; preconditioner DIC; tolerance 1e-06; relTol 0; }\n    \
              U { solver PBiCGStab; preconditioner diagonal; tolerance 1e-06; relTol 0; }\n}\n\
              SIMPLE { nNonOrthogonalCorrectors 0; }\n";
    let dpd = "numberOfSubdomains 4;\nmethod scotch;\n";
    let write = |d: &Path, rel: &str, body: &str| {
        let p = d.join(rel);
        std::fs::create_dir_all(p.parent().expect("a parent")).expect("mkdir");
        std::fs::write(p, body).expect("write");
    };

    // (a) The exact text: three files on a mesh-only case.
    let f = mesh_only_case("r1");
    write(&f, "system/fvSolution", fv);
    write(&f, "system/decomposeParDict", dpd);
    write(&f, "0/U", "internalField uniform (0 0 0);\n");
    let (ok, out, err) = check_run(&f, &[]);
    assert!(ok, "refused:\n{out}\n{err}");
    assert_eq!(out, check_line(&f, 64, both) + "\n");
    let want = notice_for(
        &f,
        &[
            "system/decomposeParDict (method, numberOfSubdomains)",
            "system/fvSolution (SIMPLE, solvers/U, solvers/p)",
            "0/ (U)",
        ],
    );
    assert_eq!(err, want + "\n");

    // (b) The mesh-only case: C1 and nothing on stderr.
    let f0 = mesh_only_case("r1-base");
    let (ok, out, err) = check_run(&f0, &[]);
    assert!(ok, "refused:\n{out}\n{err}");
    assert_eq!(out, check_line(&f0, 64, both) + "\n");
    assert_eq!(err, "");

    // (c) One file on a fresh mesh-only case, five times.
    let rows = [
        ("system/fvSolution", fv, "system/fvSolution (SIMPLE, solvers/U, solvers/p)"),
        ("system/controlDict", "endTime 1;\ndeltaT 1;\n", "system/controlDict (deltaT, endTime)"),
        ("system/decomposeParDict", dpd, "system/decomposeParDict (method, numberOfSubdomains)"),
        ("constant/momentumTransport", "simulationType laminar;\n", "constant/momentumTransport (simulationType)"),
        ("0/p", "internalField uniform 0;\n", "0/ (p)"),
    ];
    for (k, (rel, body, line)) in rows.into_iter().enumerate() {
        let d = mesh_only_case(&format!("r1-c{k}"));
        write(&d, rel, body);
        let (ok, out, err) = check_run(&d, &[]);
        assert!(ok, "{rel}: refused:\n{out}\n{err}");
        assert_eq!(out, check_line(&d, 64, both) + "\n", "{rel}");
        assert_eq!(notice_groups(&err), [line], "{rel}");
    }

    // (d) Honoured trivially: a static dynamicMeshDict, radiationModel none.
    for (k, (rel, body)) in [
        ("constant/dynamicMeshDict", "dynamicFvMesh staticFvMesh;\n"),
        ("constant/radiationProperties", "radiationModel none;\n"),
    ]
    .into_iter()
    .enumerate()
    {
        let d = mesh_only_case(&format!("r1-d{k}"));
        write(&d, rel, body);
        let (ok, out, err) = check_run(&d, &[]);
        assert!(ok, "{rel}: refused:\n{out}\n{err}");
        assert_eq!(out, check_line(&d, 64, both) + "\n", "{rel}");
        assert_eq!(err, "", "{rel}");
    }

    // (e) The generated case: one notice, six groups.
    let full = base_case("full");
    let (ok, out, err) = check_run(&full, &[]);
    assert!(ok, "refused:\n{out}\n{err}");
    assert_eq!(out, check_line(&full, 64, both) + "\n");
    let g = notice_groups(&err);
    assert_eq!(g.len(), 6, "{err}");
    for want in [
        "constant/momentumTransport (RAS, simulationType)",
        "constant/physicalProperties (nu, viscosityModel)",
        "0/ (T, U, epsilon, k, nuTilda, nut, omega, p)",
    ] {
        assert!(g.iter().any(|l| l == want), "no `{want}`: {err}");
    }
    for head in ["system/controlDict (", "system/fvSchemes (", "system/fvSolution ("] {
        assert!(g.iter().any(|l| l.starts_with(head)), "no `{head}`: {err}");
    }
    assert!(err.contains("solvers/p"), "{err}");

    // (g) JSONC: the six blocks, never `mesh`.
    let plume_case = small_plume("r1-jsonc");
    let (ok, out, err) = check_run(&plume_case, &[]);
    if let Some(dir) = plume_case.parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
    assert!(ok, "refused:\n{out}\n{err}");
    assert_eq!(out, check_line(&plume_case, 1680, both) + "\n");
    assert_eq!(notice_groups(&err), PLUME_GROUPS);

    // (h) D3's order: the value checks run before the notice and refuse.
    let err = refused(
        exe().arg(&full).arg("-check").args(["-np", "100000"]),
        &["-np 100000", "only 64 cells"],
    );
    assert!(!err.contains("Not used:") && !err.contains("138.9"), "{err}");
    let err = refused(exe().arg(&full).arg("-check").args(["-method", "metis"]), &["'metis'"]);
    assert!(!err.contains("Not used:") && !err.contains("138.9"), "{err}");
}

/// SPEC-LIT 138.9 (D4): `-backend pcg|pbicgstab` selects the KRYLOV gate's
/// solver; without it both run. The kept solver's lines equal the no-flag
/// run's, string for string. GPU, both builds.
#[test]
fn par_backend_selects_the_krylov_gate() {
    let f0 = mesh_only_case("backend-run");
    let run = |extra: &[&str]| -> String {
        let o = exe()
            .arg(&f0)
            .args(["-np", "2", "-method", "hilbert", "-quiet"])
            .args(extra)
            .output()
            .expect("run ofgpu-par");
        let (out, err) = text(&o);
        assert!(o.status.success(), "ofgpu-par {extra:?} failed:\n{out}\n{err}");
        assert_eq!(err, "", "{extra:?}: stderr");
        let last = out.lines().last().unwrap_or("");
        assert!(last.starts_with("ofgpu-par: PASS - 1 worlds, 2 rotations"), "{extra:?}: {last}");
        out
    };
    let lines = |out: &str, label: &str| -> Vec<String> {
        out.lines()
            .filter(|l| l.contains(&format!(" {label} PASS - ")))
            .map(str::to_string)
            .collect()
    };
    let both = run(&[]);
    let (pcg, bicg) = (lines(&both, "PCG      "), lines(&both, "PBiCGStab"));
    assert_eq!((pcg.len(), bicg.len()), (2, 2), "{both}");
    for l in pcg.iter().chain(&bicg) {
        println!("{l}");
    }

    let only_pcg = run(&["-backend", "pcg"]);
    assert_eq!(lines(&only_pcg, "PBiCGStab").len(), 0, "{only_pcg}");
    assert_eq!(lines(&only_pcg, "PCG      "), pcg, "{only_pcg}");

    let only_bicg = run(&["-backend", "pbicgstab"]);
    assert_eq!(lines(&only_bicg, "PCG      ").len(), 0, "{only_bicg}");
    assert_eq!(lines(&only_bicg, "PBiCGStab"), bicg, "{only_bicg}");

    for (flag, names) in [("pcg", "PCG"), ("pbicgstab", "PBiCGStab")] {
        let (ok, out, err) = check_run(&f0, &["-backend", flag]);
        assert!(ok, "refused:\n{out}\n{err}");
        assert_eq!(out, check_line(&f0, 64, names) + "\n");
        assert_eq!(err, "");
    }
}

/// SPEC-LIT 138.9 (D8, R4): `-solve simple -method` takes hilbert, linear or
/// roundrobin only; `all` and an unknown name are refused at parse, before
/// any device. Host.
#[test]
fn par_solve_simple_refuses_an_unknown_method_by_name() {
    refused(
        exe().args(["-solve", "simple", "-n", "4", "-np", "1", "-method", "all"]),
        &["-method 'all'", "known for -solve simple", "hilbert, linear, roundrobin", "139.4"],
    );
    refused(
        exe().args(["-solve", "simple", "-n", "4", "-np", "1", "-method", "metis"]),
        &["-method 'metis'", "known for -solve simple"],
    );
}

/// `ofgpu-decompose`, run as a child process like [`exe`].
fn dec_exe() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ofgpu-decompose"));
    for var in ["PMI_RANK", "PMI_SIZE", "OFGPU_DEVICES"] {
        c.env_remove(var);
    }
    c
}

/// SPEC-LIT 138.9's N1d (T20-PAR-03b): `ofgpu-decompose`'s notice for `case`,
/// its group lines given.
fn dec_notice_for(case: &Path, groups: &[&str]) -> String {
    let lines: Vec<String> = groups.iter().map(|g| format!("  {g}")).collect();
    format!(
        "ofgpu-decompose: note: {}: ofgpu-decompose runs the sweep, reduction and Krylov gates \
         of SPEC-LIT 71.8, 72.8 and 73.8 on the case's mesh with the gates' own systems and \
         controls, and uses nothing else the case states (SPEC-LIT 138.9). Not used:\n{}\n  \
         (the gates run the same with or without them)",
        case.display(),
        lines.join("\n")
    )
}

/// Runs `ofgpu-decompose <case> -parts 2 -sweeps 2 -quiet`; asserts exit 0
/// and the gates' verdict line, and returns stderr.
fn dec_run(case: &Path) -> String {
    let o = dec_exe()
        .arg(case)
        .args(["-parts", "2", "-sweeps", "2", "-quiet"])
        .output()
        .expect("run ofgpu-decompose");
    let (out, err) = text(&o);
    assert!(o.status.success(), "ofgpu-decompose failed:\n{out}\n{err}");
    assert!(
        out.contains("decompositions bitwise identical to the whole mesh"),
        "no verdict line:\n{out}\n{err}"
    );
    err
}

/// SPEC-LIT 138.9 (T20-PAR-03b), contract C-H on `ofgpu-decompose <case>`:
/// the case supplies its mesh only, and every other setting it states is
/// named in ONE notice on stderr (N1d), stdout and the exit code unchanged.
/// GPU: each run is `-parts 2 -sweeps 2 -quiet`.
#[test]
fn decompose_names_every_setting_it_does_not_use() {
    let fv = "solvers\n{\n    p { solver PCG; preconditioner DIC; tolerance 1e-06; relTol 0; }\n    \
              U { solver PBiCGStab; preconditioner diagonal; tolerance 1e-06; relTol 0; }\n}\n\
              SIMPLE { nNonOrthogonalCorrectors 0; }\n";
    let write = |d: &Path, rel: &str, body: &str| {
        let p = d.join(rel);
        std::fs::create_dir_all(p.parent().expect("a parent")).expect("mkdir");
        std::fs::write(p, body).expect("write");
    };

    // (a) The exact text: T20-PAR-03 T1(a)'s three files on a mesh-only case.
    let f = mesh_only_case("dec-r1");
    write(&f, "system/fvSolution", fv);
    write(&f, "system/decomposeParDict", "numberOfSubdomains 4;\nmethod scotch;\n");
    write(&f, "0/U", "internalField uniform (0 0 0);\n");
    let want = dec_notice_for(
        &f,
        &[
            "system/decomposeParDict (method, numberOfSubdomains)",
            "system/fvSolution (SIMPLE, solvers/U, solvers/p)",
            "0/ (U)",
        ],
    );
    assert_eq!(dec_run(&f), want + "\n");

    // (b) The mesh-only case: nothing on stderr (the guard).
    assert_eq!(dec_run(&mesh_only_case("dec-base")), "");

    // (c) The small JSONC plume: one N1d with its six groups.
    let p = small_plume("dec-jsonc");
    assert_eq!(dec_run(&p), dec_notice_for(&p, &PLUME_GROUPS) + "\n");
}
