// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Stands in for `ofgpu-vof` in tests/verify.rs, which compiles it: it hands
//! over a history made beforehand, or fails the way `STAND_IN` says.

use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let how = std::env::var("STAND_IN").unwrap_or_default();
    let has = |w: &str| args.iter().any(|a| a == w);
    assert!(has("-tankHistory") && has("-endTime"), "the options verify is to pass on: {args:?}");
    // Every run leaves a mark, so that a run used again is known by its lack.
    let runs = std::env::var("STAND_IN_RUNS").expect("STAND_IN_RUNS");
    let n: usize = std::fs::read_to_string(&runs).ok().and_then(|t| t.parse().ok()).unwrap_or(0);
    std::fs::write(&runs, (n + 1).to_string()).expect("the mark");
    // And the case as it reached this program.
    std::fs::copy(&args[1], format!("{runs}.case")).expect("the case");
    if how == "stranger" {
        println!("some other program");
    } else {
        println!("ofgpu vof | a card | 1 MiB | precision double");
    }
    if how == "refuses" {
        eprintln!("ofgpu-vof: this case is not for me");
        std::process::exit(1);
    }
    let dir = Path::new(&args[1]).with_extension("").with_file_name("case_jsonc");
    std::fs::create_dir_all(&dir).expect("the folder");
    let text = std::fs::read_to_string(std::env::var("STAND_IN_HISTORY").expect("STAND_IN_HISTORY")).expect("the history");
    let keep = if how == "dies" { text.lines().take(text.lines().count() / 2).map(|l| format!("{l}\n")).collect() } else { text };
    std::fs::write(dir.join("tankHistory.csv"), keep).expect("the history");
    // Where it is, as ofgpu-vof says it (rust/SPEC-LIT.md 31.5), oftener than it does.
    if how.starts_with("tells") {
        for k in 1..=25 {
            eprintln!("progress: {k} of 25 steps, t = {} of 1 s", f64::from(k) / 25.0);
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    if how == "tellsAndDies" {
        eprintln!("ofgpu-vof: a planted fault");
        eprintln!("progress: 25 of 25 steps, t = 1 of 1 s");
        eprint!("progress: 25 of 2");
        std::process::exit(1);
    }
    println!("step     1  t =      0.001  dt      0.001  alphaCo 0  x1 sub");
    if how == "dies" {
        eprintln!("ofgpu-vof: a planted fault");
        std::process::exit(1);
    }
    println!("20 steps to t = 1 in 2.50 s (8.0 steps/s)");
}
