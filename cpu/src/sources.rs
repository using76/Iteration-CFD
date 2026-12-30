// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// Included by build.rs here and by ultrafast-mode/build.rs, so that a program
// and the engine know whether they were built from the same kernels.

/// FNV-1a over the names and the contents of the files of a folder, in the order
/// of their names, without carriage returns.
fn hash_of(dir: &std::path::Path) -> u64 {
    let mut files: Vec<_> = std::fs::read_dir(dir).expect("the kernels' folder").map(|f| f.unwrap().path()).filter(|p| p.is_file()).collect();
    files.sort();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for f in files {
        let name = f.file_name().unwrap().to_string_lossy().into_owned();
        let text = std::fs::read(&f).unwrap();
        for b in name.bytes().chain(text).filter(|b| *b != b'\r') {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}
