// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! Results that are whole or not there (SPEC-LIT 44.11).
//!
//! A file or a time folder is made under another name beside its place and
//! renamed when it is whole. The other names are `.<name>.part` while it is
//! made and `.<name>.old` for the few microseconds in which a folder that was
//! there gives way. No reader takes either for a time: a time folder's name
//! is a number, and these begin with a dot and end in a word.
//!
//! No fsync: a program that is killed is the subject, not a power cut.
//!
//! No GPL-licensed source was consulted.

use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::error::{Error, Result};

/// `.<name of path>.<word>` beside `path`.
fn beside(path: &Path, word: &str) -> Result<PathBuf> {
    let name = path
        .file_name()
        .ok_or_else(|| Error::Config(format!("{}: a result needs a name", path.display())))?;
    Ok(path.with_file_name(format!(".{}.{word}", name.to_string_lossy())))
}

fn at(path: &Path) -> impl FnOnce(io::Error) -> Error + '_ {
    |source| Error::Io { path: path.display().to_string(), source }
}

/// How often a refused rename is tried again, 5 ms apart: one second.
const TRIES: usize = 200;

/// Rename, trying again while another program holds one of the two open -
/// a reader, the indexer, a virus scanner (Windows: access denied 5, sharing
/// violation 32, lock violation 33).
fn rename(from: &Path, to: &Path) -> io::Result<()> {
    let mut left = TRIES;
    loop {
        match std::fs::rename(from, to) {
            Err(e) if left > 0 && cfg!(windows) && matches!(e.raw_os_error(), Some(5 | 32 | 33)) => {
                left -= 1;
                std::thread::sleep(Duration::from_millis(5));
            }
            done => return done,
        }
    }
}

/// [`rename`] for one file. Where a reader still holds the old one and lets no
/// one rename it, the bytes go into the old one as they did before 44.11: a
/// program that shows a result must not end the run that makes it.
fn place(from: &Path, to: &Path) -> io::Result<()> {
    rename(from, to).or_else(|refused| {
        let over = || io::copy(&mut std::fs::File::open(from)?, &mut std::fs::File::create(to)?);
        over().map_err(|_| refused)?;
        let _ = std::fs::remove_file(from);
        Ok(())
    })
}

/// `write` makes the file at another name, which then takes `path`'s place.
/// What stood there before stands until then, and stays if `write` fails.
pub fn file(path: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let part = beside(path, "part")?;
    let made = write(&part).and_then(|()| place(&part, path).map_err(at(path)));
    if made.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    made
}

/// `fill` makes the folder at another name, which then takes `dir`'s place.
///
/// Where `dir` is there already, its files that `fill` did not write are kept
/// (as links, no byte is copied), so the folder ends as if `fill` had written
/// into it. The old folder is renamed away, the new one renamed in, and only
/// then the old one deleted. If a reader keeps the old folder from being
/// renamed for a second, the new files take the old ones' places one by one,
/// each whole unless a reader holds that very file ([`place`]).
pub fn folder(dir: &Path, fill: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let (part, old) = (beside(dir, "part")?, beside(dir, "old")?);
    // What a run that was killed here left.
    if old.exists() {
        if dir.exists() {
            std::fs::remove_dir_all(&old).map_err(at(&old))?;
        } else {
            rename(&old, dir).map_err(at(dir))?;
        }
    }
    if part.exists() {
        std::fs::remove_dir_all(&part).map_err(at(&part))?;
    }
    std::fs::create_dir_all(&part).map_err(at(&part))?;
    let made = fill(&part).and_then(|()| take_place(&part, dir, &old));
    if made.is_err() {
        let _ = std::fs::remove_dir_all(&part);
    }
    made
}

fn take_place(part: &Path, dir: &Path, old: &Path) -> Result<()> {
    if !dir.exists() {
        return rename(part, dir).map_err(at(dir));
    }
    if keep_others(dir, part).is_ok() && rename(dir, old).is_ok() {
        if let Err(e) = rename(part, dir) {
            // Back to what was there.
            rename(old, dir).map_err(at(dir))?;
            return Err(at(dir)(e));
        }
        // The new one stands. A leftover is no error; the next write of this
        // time clears it.
        let _ = std::fs::remove_dir_all(old);
        return Ok(());
    }
    one_by_one(part, dir)?;
    let _ = std::fs::remove_dir_all(part);
    Ok(())
}

/// Every file of `from` that `to` lacks, linked into `to`.
fn keep_others(from: &Path, to: &Path) -> io::Result<()> {
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let (source, target) = (entry.path(), to.join(entry.file_name()));
        if entry.file_type()?.is_dir() {
            if !target.exists() {
                std::fs::create_dir(&target)?;
            }
            keep_others(&source, &target)?;
        } else if !target.exists() {
            std::fs::hard_link(&source, &target).or_else(|_| std::fs::copy(&source, &target).map(|_| ()))?;
        }
    }
    Ok(())
}

fn one_by_one(from: &Path, to: &Path) -> Result<()> {
    for entry in std::fs::read_dir(from).map_err(at(from))? {
        let entry = entry.map_err(at(from))?;
        let (source, target) = (entry.path(), to.join(entry.file_name()));
        if source.is_dir() {
            std::fs::create_dir_all(&target).map_err(at(&target))?;
            one_by_one(&source, &target)?;
        } else {
            place(&source, &target).map_err(at(&target))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ofgpu_replace_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("a scratch folder");
        d
    }

    fn put(p: &Path, text: &str) -> Result<()> {
        std::fs::write(p, text).map_err(at(p))
    }

    /// Every file under `d` as `name=text`, sorted.
    fn tree(d: &Path) -> Vec<String> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(d).expect("read").flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if e.path().is_dir() {
                out.extend(tree(&e.path()).iter().map(|f| format!("{name}/{f}")));
            } else {
                out.push(format!("{name}={}", std::fs::read_to_string(e.path()).expect("text")));
            }
        }
        out.sort();
        out
    }

    /// SPEC-LIT 44.11: while a folder is made its place is empty or holds the
    /// one before; two writes of one time leave the second, with the files
    /// that only the first or someone else wrote; one that fails leaves the
    /// first as it was, and nothing else.
    #[test]
    fn a_folder_is_whole_or_not_there() {
        let root = scratch("folder");
        let t = root.join("0.5");
        folder(&t, |d| {
            assert!(!t.exists(), "the time is there before it is whole");
            put(&d.join("U"), "u1")?;
            put(&d.join("T"), "t1")
        })
        .expect("the first write");
        std::fs::create_dir(t.join("sets")).expect("a folder of someone else");
        put(&t.join("sets").join("line"), "l").expect("a file of someone else");
        assert_eq!(tree(&root), ["0.5/T=t1", "0.5/U=u1", "0.5/sets/line=l"]);

        let full = |d: &Path| {
            put(&d.join("U"), "u2")?;
            assert_eq!(tree(&t), ["T=t1", "U=u1", "sets/line=l"], "the old one while the new is made");
            Err(Error::Config("the disk is full".into()))
        };
        assert!(folder(&t, full).expect_err("a full disk").to_string().contains("full"));
        assert_eq!(tree(&root), ["0.5/T=t1", "0.5/U=u1", "0.5/sets/line=l"]);

        folder(&t, |d| put(&d.join("U"), "u2")).expect("the second write");
        assert_eq!(tree(&root), ["0.5/T=t1", "0.5/U=u2", "0.5/sets/line=l"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// What a kill can leave is mended by the next write of that time: a part
    /// is thrown away, and an old folder whose successor never came returns.
    #[test]
    fn what_a_kill_left_is_cleared() {
        let root = scratch("kill");
        let t = root.join("0.5");
        for d in [".0.5.part", ".0.5.old"] {
            std::fs::create_dir(root.join(d)).expect("a leftover");
        }
        put(&root.join(".0.5.part").join("half"), "h").expect("half a file");
        put(&root.join(".0.5.old").join("T"), "t1").expect("the old one");
        folder(&t, |d| put(&d.join("U"), "u2")).expect("write");
        assert_eq!(tree(&root), ["0.5/T=t1", "0.5/U=u2"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A reader that holds a file of the old folder open neither stops the
    /// write nor loses what it reads.
    #[test]
    fn a_reader_in_the_old_folder_is_no_error() {
        use std::io::Read;
        let root = scratch("reader");
        let t = root.join("0.5");
        folder(&t, |d| put(&d.join("U"), "u1")).expect("the first write");
        let mut open = std::fs::File::open(t.join("U")).expect("a reader");
        folder(&t, |d| put(&d.join("U"), "u2")).expect("the second write, beside a reader");
        let mut seen = String::new();
        open.read_to_string(&mut seen).expect("the reader goes on");
        assert_eq!(seen, "u1");
        assert_eq!(tree(&t), ["U=u2"]);
        drop(open);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A reader that shares a file for reading and writing alone, as the C
    /// library opens one: no rename while it is open, and the write is made.
    #[cfg(windows)]
    #[test]
    fn a_reader_that_allows_no_rename_does_not_stop_the_run() {
        use std::os::windows::fs::OpenOptionsExt;
        let root = scratch("held");
        let (p, t) = (root.join("a.vtu"), root.join("0.5"));
        let hold = |p: &Path| std::fs::OpenOptions::new().read(true).share_mode(3).open(p).expect("a reader");
        file(&p, |to| put(to, "one")).expect("the first file");
        folder(&t, |d| put(&d.join("U"), "u1")).expect("the first folder");
        let held = [hold(&p), hold(&t.join("U"))];
        assert!(std::fs::rename(&p, root.join("b")).is_err(), "the reader allows a rename");
        file(&p, |to| put(to, "two")).expect("the second file");
        folder(&t, |d| put(&d.join("U"), "u2").and_then(|()| put(&d.join("p"), "p2"))).expect("the second folder");
        assert_eq!(tree(&root), ["0.5/U=u2", "0.5/p=p2", "a.vtu=two"]);
        drop(held);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_file_is_the_old_one_until_the_new_is_whole() {
        let root = scratch("file");
        let p = root.join("a.vtu");
        file(&p, |to| put(to, "one")).expect("the first");
        let fails = file(&p, |to| {
            put(to, "tw")?;
            assert_eq!(std::fs::read_to_string(&p).expect("read"), "one");
            Err(Error::Config("the disk is full".into()))
        });
        assert!(fails.is_err());
        assert_eq!(tree(&root), ["a.vtu=one"]);
        file(&p, |to| put(to, "two")).expect("the second");
        assert_eq!(tree(&root), ["a.vtu=two"]);
        let _ = std::fs::remove_dir_all(&root);
    }
}
