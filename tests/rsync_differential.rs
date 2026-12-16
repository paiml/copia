//! Differential harness: copia against rsync, on the shapes that matter.
//!
//! copia claims to replace rsync for archival — move a tree, prove it landed,
//! delete the original. A claim that large is not settled by copia agreeing with
//! itself. So every case here runs BOTH tools over the same fixture and requires
//! the results to agree, with rsync as the oracle:
//!
//! * `rsync -a src/ dst/` vs `copia sync -r src dst` — the destinations must be
//!   indistinguishable in structure, content, symlink-ness, and link targets.
//! * `rsync -a --checksum --dry-run --itemize-changes` vs `copia verify` — the
//!   two must agree on whether the trees match, because that verdict is what
//!   authorises deleting 755 GB.
//!
//! # Why rsync must be PRESENT, not skipped around
//!
//! An absent oracle makes every case here vacuously green. That failure has
//! already been paid for downstream: forjar's `nas_archive` suite reported PASS
//! on seven tests while none of them ran, because rsync was missing and each
//! test skipped with an `eprintln!` that nextest hides for passing tests. So
//! `the_oracle_is_present` FAILS rather than skips, and CI must install rsync.
//!
//! # Shapes chosen because they have broken something
//!
//! Symlink-to-directory is first for a reason: `copia sync -r` silently DROPPED
//! it (the walk excluded it from directories and it was not a file), and because
//! `copia verify` shared that walk, the path was absent from both scans and the
//! trees compared IDENTICAL. copia reported success over data it had just lost.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::similar_names
)]
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn copia_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_copia"))
}

fn have_rsync() -> bool {
    Command::new("rsync")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn tmp(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "copia-diff-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    fs::create_dir_all(&p).expect("mkdir");
    p
}

fn write(root: &Path, rel: &str, body: &[u8]) {
    let p = root.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).expect("mkdir -p");
    }
    fs::write(p, body).expect("write");
}

/// A comparable description of one tree: every entry, its kind, and either its
/// content hash or its link target. Deliberately NOT a byte-for-byte metadata
/// dump — mtimes and owners are a separate concern and would make every case
/// fail for reasons unrelated to what it is testing.
fn describe(root: &Path) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let mut items: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        items.sort();
        for p in items {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .to_string();
            let Ok(md) = fs::symlink_metadata(&p) else {
                continue;
            };
            if md.file_type().is_symlink() {
                let target = fs::read_link(&p).unwrap_or_default();
                out.push(format!("symlink\t{rel}\t{}", target.display()));
            } else if md.is_dir() {
                out.push(format!("dir\t{rel}"));
                walk(root, &p, out);
            } else {
                let body = fs::read(&p).unwrap_or_default();
                out.push(format!("file\t{rel}\t{}", blake3::hash(&body).to_hex()));
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out
}

fn rsync_to(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("mkdir dst");
    let out = Command::new("rsync")
        .arg("-a")
        .arg(format!("{}/", src.display()))
        .arg(format!("{}/", dst.display()))
        .output()
        .expect("spawn rsync");
    assert!(
        out.status.success(),
        "rsync failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn copia_to(src: &Path, dst: &Path) {
    let out = Command::new(copia_bin())
        .args(["sync", "-r"])
        .arg(src)
        .arg(dst)
        .output()
        .expect("spawn copia");
    assert!(
        out.status.success(),
        "copia sync failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// rsync's verdict on whether two trees already match, by CONTENT.
/// Empty itemised output means nothing would change — the trees agree.
fn rsync_says_identical(src: &Path, dst: &Path) -> bool {
    let out = Command::new("rsync")
        .args(["-a", "--checksum", "--dry-run", "--itemize-changes"])
        .arg(format!("{}/", src.display()))
        .arg(format!("{}/", dst.display()))
        .output()
        .expect("spawn rsync");
    String::from_utf8_lossy(&out.stdout).trim().is_empty()
}

fn copia_says_identical(src: &Path, dst: &Path) -> bool {
    let out = Command::new(copia_bin())
        .args(["verify", "-q"])
        .arg(src)
        .arg(dst)
        .output()
        .expect("spawn copia verify");
    out.status.code() == Some(0)
}

/// Build one fixture shape into `root`.
fn build_fixture(shape: &str, root: &Path) {
    match shape {
        "plain-files" => {
            write(root, "a.txt", b"alpha");
            write(root, "b.bin", &[7u8; 10_000]);
        }
        "nested-dirs" => {
            write(root, "one/two/three/deep.txt", b"deep");
            write(root, "one/sibling.txt", b"sib");
        }
        "symlink-to-file" => {
            write(root, "real.txt", b"real");
            #[cfg(unix)]
            std::os::unix::fs::symlink("real.txt", root.join("link.txt")).expect("symlink");
        }
        // FIRST because it is the one that silently lost data.
        "symlink-to-dir" => {
            write(root, "realdir/inside.txt", b"inside");
            #[cfg(unix)]
            std::os::unix::fs::symlink("realdir", root.join("dirlink")).expect("symlink");
        }
        "dangling-symlink" => {
            #[cfg(unix)]
            std::os::unix::fs::symlink("nowhere.txt", root.join("dangling")).expect("symlink");
            write(root, "present.txt", b"present");
        }
        "empty-dir" => {
            fs::create_dir_all(root.join("hollow")).expect("mkdir");
            write(root, "beside.txt", b"beside");
        }
        "awkward-names" => {
            write(root, "with space.txt", b"space");
            write(root, "unicode-\u{00e9}\u{4e2d}.txt", b"unicode");
            write(root, "dash-leading/-weird.txt", b"dash");
        }
        "large-file" => {
            // > 2x the 256 KiB streaming chunk and non-aligned; exercises multi-chunk
            // sync and full-content hashing without allocating 3 MiB per fixture/read.
            write(root, "big.bin", &vec![3u8; 512 * 1024 + 123]);
        }
        other => panic!("unknown fixture shape: {other}"),
    }
}

const SHAPES: &[&str] = &[
    "symlink-to-dir",
    "symlink-to-file",
    "dangling-symlink",
    "plain-files",
    "nested-dirs",
    "empty-dir",
    "awkward-names",
    "large-file",
];

/// The oracle must exist. An absent rsync makes every case below vacuous, and
/// this suite would report PASS while proving nothing — the exact failure that
/// has already happened in this fleet.
#[test]
fn the_oracle_is_present() {
    assert!(
        have_rsync(),
        "rsync is not installed, so every differential case in this file would \
         compare copia against nothing and pass. Install rsync in CI; do not \
         convert these into skips."
    );
}

/// copia sync must produce what rsync -a produces.
#[test]
fn copia_sync_matches_rsync_on_every_shape() {
    if !have_rsync() {
        return; // the_oracle_is_present already fails; do not double-report
    }
    let mut failures = Vec::new();
    for shape in SHAPES {
        let base = tmp(shape);
        let (src, r, c) = (base.join("src"), base.join("rsync"), base.join("copia"));
        fs::create_dir_all(&src).expect("mkdir src");
        build_fixture(shape, &src);

        rsync_to(&src, &r);
        copia_to(&src, &c);

        let (dr, dc) = (describe(&r), describe(&c));
        if dr != dc {
            failures.push(format!(
                "shape `{shape}`:\n     rsync -> {dr:?}\n     copia -> {dc:?}"
            ));
        }
        fs::remove_dir_all(&base).ok();
    }
    assert!(
        failures.is_empty(),
        "copia sync diverged from rsync -a on {} shape(s):\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

/// copia verify must agree with rsync's own content comparison — in BOTH
/// directions. Agreeing only when trees match would be satisfied by a verifier
/// that always says "identical".
#[test]
fn copia_verify_agrees_with_rsync_checksum_both_ways() {
    if !have_rsync() {
        return;
    }
    let mut failures = Vec::new();
    for shape in SHAPES {
        let base = tmp(&format!("v-{shape}"));
        let (src, dst) = (base.join("src"), base.join("dst"));
        fs::create_dir_all(&src).expect("mkdir src");
        build_fixture(shape, &src);
        rsync_to(&src, &dst);

        // 1. After a faithful copy, both must say identical.
        let (r_same, c_same) = (
            rsync_says_identical(&src, &dst),
            copia_says_identical(&src, &dst),
        );
        if !(r_same && c_same) {
            failures.push(format!(
                "shape `{shape}` after rsync -a: rsync_identical={r_same} copia_identical={c_same}"
            ));
        }

        // 2. Perturb one byte WITHOUT changing size, and both must say differ.
        //    Equal size is the point: a size+mtime check would miss it.
        let victim = fs::read_dir(&dst)
            .expect("read dst")
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                fs::symlink_metadata(p)
                    .map(|m| m.is_file())
                    .unwrap_or(false)
                    && fs::metadata(p).map(|m| m.len() > 0).unwrap_or(false)
            });
        if let Some(v) = victim {
            let mut body = fs::read(&v).expect("read victim");
            let before = body.len();
            body[0] ^= 0xFF;
            fs::write(&v, &body).expect("write victim");
            assert_eq!(
                before as u64,
                fs::metadata(&v).expect("stat").len(),
                "the edit must preserve size or it proves nothing about content comparison"
            );

            let (r_diff, c_diff) = (
                !rsync_says_identical(&src, &dst),
                !copia_says_identical(&src, &dst),
            );
            if !(r_diff && c_diff) {
                failures.push(format!(
                    "shape `{shape}` after a 1-byte same-size edit: rsync_differs={r_diff} \
                     copia_differs={c_diff} — a verifier that misses this authorises \
                     deleting a corrupted source"
                ));
            }
        }
        fs::remove_dir_all(&base).ok();
    }
    assert!(
        failures.is_empty(),
        "copia verify disagreed with rsync on {} case(s):\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

/// Falsification: the harness must be able to SEE a divergence. If `describe`
/// cannot distinguish a symlink from a regular file, `copia_sync_matches_rsync`
/// passes over the exact defect this file was written for.
#[test]
fn the_harness_can_see_a_symlink_divergence() {
    let base = tmp("falsify");
    let (a, b) = (base.join("a"), base.join("b"));
    write(&a, "real.txt", b"same");
    write(&b, "real.txt", b"same");
    #[cfg(unix)]
    std::os::unix::fs::symlink("real.txt", a.join("link")).expect("symlink");
    // b gets a COPY where a has a link — byte-identical content, different tree.
    write(&b, "link", b"same");

    let (da, db) = (describe(&a), describe(&b));
    assert_ne!(
        da, db,
        "describe() cannot tell a symlink from a regular file with the same \
         content, so every comparison in this file is blind to the defect it exists to catch"
    );
    fs::remove_dir_all(&base).ok();
}

/// Transports the matrix runs. `local` copies to a local path. The two ssh
/// lanes spell the destination or source as `host:path` and run the remote
/// side through the `COPIA_REMOTE_SHELL` shim below, so no sshd is needed.
const TRANSPORTS: &[&str] = &["local", "ssh-push", "ssh-pull"];

/// Executed-case count, written as a literal on purpose: `3 * SHAPES.len()`
/// would follow a removed shape and stay green. Change it only with the lists.
const EXPECTED_CASES: usize = 3 * 8;

/// (transport, shape) pairs where copia does NOT match rsync today. Each row is
/// a defect. A fix must delete its row, and a new divergence must add one.
/// Measured on main; see the PR body for the reason per row.
const KNOWN_DIVERGENCES: &[(&str, &str)] = &[
    ("ssh-push", "symlink-to-file"),
    ("ssh-push", "symlink-to-dir"),
    ("ssh-push", "dangling-symlink"),
    ("ssh-push", "empty-dir"),
    ("ssh-pull", "symlink-to-file"),
    ("ssh-pull", "symlink-to-dir"),
    ("ssh-pull", "dangling-symlink"),
    ("ssh-pull", "empty-dir"),
];

/// A stand-in for ssh: drops the host argument and runs the rest with bash.
/// copia's remote commands use bash's `$'...'` quoting, and sshd runs the
/// login shell (bash on the CI runners), so dash would not run them.
fn write_shim(dir: &Path) -> PathBuf {
    let shim = dir.join("shim.sh");
    fs::write(&shim, "#!/bin/sh\nshift\nexec bash -c \"$*\"\n").expect("write shim");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&shim, fs::Permissions::from_mode(0o755)).expect("chmod shim");
    }
    shim
}

/// Run copia and rsync over one (transport, shape). `Ok(true)` means copia's
/// tree equals rsync's; `Ok(false)` is a divergence, including copia exiting
/// non-zero where rsync succeeded. `Err` means the harness itself failed: rsync
/// (the oracle) did not run, and that is never a known divergence.
fn case_matches(transport: &str, shape: &str, shim: &Path) -> Result<bool, String> {
    let base = tmp(&format!("m-{transport}-{shape}"));
    let (src, c, r) = (base.join("src"), base.join("copia"), base.join("rsync"));
    fs::create_dir_all(&src).expect("mkdir src");
    fs::create_dir_all(&c).expect("mkdir copia dst");
    fs::create_dir_all(&r).expect("mkdir rsync dst");
    build_fixture(shape, &src);

    let shim_s = shim.display().to_string();
    let (src_s, c_s, r_s) = (
        src.display().to_string(),
        c.display().to_string(),
        r.display().to_string(),
    );
    let mut copia = Command::new(copia_bin());
    copia.arg("sync").arg("-r");
    let mut rsync = Command::new("rsync");
    rsync.arg("-a");
    match transport {
        "local" => {
            copia.arg(&src_s).arg(&c_s);
            rsync.arg(format!("{src_s}/")).arg(format!("{r_s}/"));
        }
        "ssh-push" => {
            copia.env("COPIA_REMOTE_SHELL", shim).arg(&src_s);
            copia.arg(format!("shimhost:{c_s}"));
            rsync.args(["-e", shim_s.as_str()]);
            rsync
                .arg(format!("{src_s}/"))
                .arg(format!("shimhost:{r_s}/"));
        }
        "ssh-pull" => {
            copia
                .env("COPIA_REMOTE_SHELL", shim)
                .arg(format!("shimhost:{src_s}"));
            copia.arg(&c_s);
            rsync.args(["-e", shim_s.as_str()]);
            rsync
                .arg(format!("shimhost:{src_s}/"))
                .arg(format!("{r_s}/"));
        }
        other => panic!("unknown transport: {other}"),
    }

    let oracle = rsync.output().expect("spawn rsync");
    let verdict = if oracle.status.success() {
        let copied = copia.output().expect("spawn copia");
        Ok(copied.status.success() && describe(&c) == describe(&r))
    } else {
        Err(format!(
            "rsync failed: {}",
            String::from_utf8_lossy(&oracle.stderr).trim()
        ))
    };
    fs::remove_dir_all(&base).ok();
    verdict
}

/// Matrix: copia must match rsync on every (transport, shape) pair, except the
/// rows of `KNOWN_DIVERGENCES`. Both directions are asserted exactly.
#[test]
fn copia_matches_rsync_over_every_transport_and_shape() {
    if !have_rsync() {
        return; // the_oracle_is_present already fails; do not double-report
    }
    let shim_dir = tmp("shim");
    fs::create_dir_all(&shim_dir).expect("mkdir shim dir");
    let shim = write_shim(&shim_dir);

    let mut cases = 0usize;
    let mut failures = Vec::new();
    for &transport in TRANSPORTS {
        for &shape in SHAPES {
            cases += 1;
            let known = KNOWN_DIVERGENCES.contains(&(transport, shape));
            match case_matches(transport, shape, &shim) {
                Err(e) => failures.push(format!("{transport} x {shape}: harness error: {e}")),
                Ok(true) if known => failures.push(format!(
                    "{transport} x {shape} now MATCHES rsync: delete its KNOWN_DIVERGENCES row"
                )),
                Ok(false) if !known => failures.push(format!(
                    "{transport} x {shape} DIFFERS from rsync and is not in KNOWN_DIVERGENCES"
                )),
                Ok(_) => {}
            }
        }
    }
    fs::remove_dir_all(&shim_dir).ok();
    assert_eq!(
        cases, EXPECTED_CASES,
        "executed {cases} cases, expected {EXPECTED_CASES}: a lane or shape was removed"
    );
    assert!(
        failures.is_empty(),
        "transport matrix failed on {} case(s):\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}
