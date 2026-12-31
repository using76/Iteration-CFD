// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Reading and writing OpenFOAM ASCII case files.
//!
//! ofgpu links against no part of OpenFOAM: it reads `constant/polyMesh` and
//! the `0/` directory itself so a case can be run on a machine that has never
//! had a FOAM installation. Everything needed for that lives here.
//!
//! * [`tokenizer`] — the `ISstream`-compatible lexer, and the source-text
//!   helpers ([`slurp`], [`check_ascii_format`]) every reader below starts with
//! * [`dict`] — any dictionary, flattened to `"a/b/c"` keys
//! * [`polymesh`] — `constant/polyMesh` and the `HostMesh` built from it
//! * [`fields`] — `volScalarField` / `volVectorField`, in and out
//! * [`regex`] — the POSIX ERE matcher a quoted dictionary key needs
//! * [`contract`] — what happens when a case asks for something this solver
//!   does not have (SPEC-LIT §13.4)
//! * [`schemes`] — `system/fvSchemes`, read one equation at a time
//! * [`case`] — pulling a whole case directory together
//! * [`boundary_data`] — `constant/boundaryData/<patch>`, the inflow database
//!   of `timeVaryingMappedFixedValue` (SPEC-LIT 120.11)
//!
//! Binary-format files are refused up front, before tokenising, with the
//! `foamFormatConvert` incantation that fixes them.
//!
//! Provenance: FORMAT, and carried across from this project's own earlier C++
//! I/O layer when the crate moved to Rust. That C++ was written from the case
//! format as it appears in DATA FILES - not from any CFD code's source - and
//! the format itself, not another program, is the specification here. A file
//! format is not a work of authorship and interoperability is the whole
//! purpose. See `PROVENANCE.md`, *Case format interoperability - format*, and
//! its note on what "carried over" means. No GPL-licensed source was
//! consulted.

pub mod case;
pub mod contract;
pub mod dict;
pub mod fields;
pub mod polymesh;
pub mod regex;
pub mod schemes;
pub mod tokenizer;

pub use contract::{permissive, set_permissive, unreadable, unsupported};
pub use dict::FoamDict;
pub use schemes::{DivEntry, FvSchemes};
pub use regex::Regex;
pub use tokenizer::{check_ascii_format, slurp, Tok, Tokenizer};

// polymesh, fields and case are owned by another module author; re-exported
// wholesale so this file does not have to guess at their type names, and does
// not have to be edited every time one is added.
pub use case::*;
pub use fields::*;
pub use polymesh::*;
pub mod vtu;
pub mod usda;
pub mod msh;
pub mod nvdb;
pub mod vdb;
pub mod case_json;
pub mod case_cht;
pub mod regions;
pub mod case_dc;
pub mod output_types;
pub mod pointfield;
pub mod boundary_data;
pub mod writer;
pub mod background;
pub mod replace;
pub mod output_plan;
pub mod voxelmap;
pub mod thermo_dict;
pub mod case_parcels;
pub mod case_chem;
pub mod case_rad;
pub mod case_dust;
pub mod case_vof;
pub mod decomposed;

pub use writer::{
    cartesian_info, CartesianInfo, FoamField, FoamPayload, FoamWriter, NvdbWriter, ResultWriter,
    UsdaWriter, VdbWriter, VtuWriter, WriteCtx,
};
pub use background::{HostImage, Piece, Results, Snapshot, Target};
pub use output_types::{FieldValues, OutputField};
pub use output_plan::{
    build_writers, build_writers_isaac, has_volume_format, isaac_formats,
    parse_output_formats, refuse_output_named_twice, volume_target,
    ExactSpec, FieldSelection, OutputFormat, OutputPipeline, OutputPlan, RestartSpec, VisSpec,
    VolumeTarget, OUTPUT_FORMAT_NAMES,
};

/// Writes `bytes` to `path` so that a reader running at the same time sees
/// the old file or the new one, never an empty or partial one: the bytes go
/// to a sibling temporary file in `path`'s own directory, which is then
/// renamed over `path` (T18-TEST-01, SPEC-LIT §112.3). For the tests that
/// regenerate a shipped schema while its drift test may be reading it.
///
/// The temporary file is `<file name>.<process id>.<n>.tmp`, created with
/// `create_new` so a stale one is never clobbered. A rename refused with
/// `PermissionDenied` (a reader holding the target open under the classic
/// Windows replace) is retried every 5 ms, at most 200 times; any other
/// error, or exhaustion, removes the temporary file and is returned. A
/// missing directory fails at the temporary write with `NotFound`, and
/// nothing is created. No fsync: visibility is the subject, not durability.
pub fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = path.file_name().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "write_atomically: no file name")
    })?;
    let mut tmp_name = name.to_os_string();
    tmp_name.push(format!(".{}.{n}.tmp", std::process::id()));
    let tmp = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(&tmp_name),
        _ => std::path::PathBuf::from(&tmp_name),
    };
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    if let Err(e) = file.write_all(bytes) {
        drop(file);
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    drop(file);
    let mut attempts = 0;
    loop {
        attempts += 1;
        match std::fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied && attempts < 200 => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }
    }
}

#[cfg(test)]
mod write_atomically_tests {
    use super::write_atomically;
    use std::io::ErrorKind;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn fresh_dir() -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ofgpu_write_atomically_{}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the test directory");
        dir
    }

    /// T1: 10 000 reads during 200 rewrites alternating two lengths; every
    /// read must be the old file or the new one.
    #[test]
    fn a_reader_never_sees_a_torn_rewrite() {
        let dir = fresh_dir();
        let path = dir.join("target.json");
        let a = vec![b'a'; 65_536];
        let b = vec![b'b'; 98_304];
        std::fs::write(&path, &a).expect("write A");
        let t0 = std::time::Instant::now();
        let reader = {
            let (path, a, b) = (path.clone(), a.clone(), b.clone());
            std::thread::spawn(move || {
                let (mut empty, mut torn, mut open_err) = (0u32, 0u32, 0u32);
                let mut first_err: Option<ErrorKind> = None;
                for _ in 0..10_000 {
                    match std::fs::read(&path) {
                        Err(e) => {
                            open_err += 1;
                            first_err.get_or_insert(e.kind());
                        }
                        Ok(got) if got.is_empty() => empty += 1,
                        Ok(got) if got != a && got != b => torn += 1,
                        Ok(_) => {}
                    }
                }
                (empty, torn, open_err, first_err)
            })
        };
        for i in 0..200 {
            let bytes = if i % 2 == 0 { &b } else { &a };
            write_atomically(&path, bytes).expect("write_atomically");
        }
        let (e, t, o, kind) = reader.join().expect("the reader thread");
        println!(
            "reads 10000 empty {e} torn {t} open_err {o} in {:.3} s{}",
            t0.elapsed().as_secs_f64(),
            kind.map(|k| format!(" (first error {k:?})")).unwrap_or_default()
        );
        let _ = std::fs::remove_dir_all(&dir);
        assert!(e == 0 && t == 0 && o == 0, "empty {e} torn {t} open_err {o}");
    }

    /// T2: the helper's plain-file properties (a guard; the stub passes it).
    #[test]
    fn it_creates_replaces_and_leaves_no_temporary_file() {
        let dir = fresh_dir();
        let path = dir.join("target.json");
        // (a) absent: created with the input's bytes
        write_atomically(&path, b"first").expect("(a) create");
        assert_eq!(std::fs::read(&path).unwrap(), b"first");
        // (b) present: replaced by input of another length
        write_atomically(&path, b"second, longer").expect("(b) replace");
        assert_eq!(std::fs::read(&path).unwrap(), b"second, longer");
        // (c) after 50 more rewrites only the target is left
        for i in 0..50 {
            write_atomically(&path, format!("rewrite {i}").as_bytes()).expect("(c) rewrite");
        }
        let names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("target.json")], "(c)");
        // (d) a missing directory is NotFound and is not created
        let missing = dir.join("no_such_dir");
        let err = write_atomically(&missing.join("x.json"), b"x").expect_err("(d) must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound, "(d) {err}");
        assert!(!missing.exists(), "(d) the directory was created");
        // (e) zero bytes give an existing empty file
        write_atomically(&path, b"").expect("(e) empty");
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0, "(e)");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
