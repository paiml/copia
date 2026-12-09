//! End-to-end falsification tests for rsync-style omission delete veto (GH #50).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::similar_names
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn copia() -> Command {
    Command::new(env!("CARGO_BIN_EXE_copia"))
}

fn tmp(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "copia-omit-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("mkdir");
    p
}

fn write_file(root: &Path, rel: &str, data: &[u8]) {
    let p = root.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).expect("mkdir -p");
    }
    fs::write(p, data).expect("write");
}

/// GH #50 acceptance: an unreadable subdirectory with `--delete` must delete
/// nothing (neither inside the unreadable subtree nor elsewhere on dst),
/// report the omission in the summary, and exit non-zero.
#[test]
#[cfg(unix)]
fn unreadable_subdir_vetoes_delete_and_exits_nonzero() {
    use std::os::unix::fs::PermissionsExt;

    let base = tmp("unreadable-dir");
    let src = base.join("src");
    let dst = base.join("dst");

    write_file(&src, "good.txt", b"fresh");
    write_file(&src, "secret/important.txt", b"precious");
    write_file(&dst, "secret/important.txt", b"precious");
    write_file(&dst, "stale.txt", b"stale");

    let secret = src.join("secret");
    fs::set_permissions(&secret, fs::Permissions::from_mode(0o000)).unwrap();

    // Running as root (CAP_DAC_OVERRIDE) can still read mode-000 dirs; skip
    // only this chmod-based test in that environment (the FIFO E2E test below
    // always runs even as root).
    if fs::read_dir(&secret).is_ok() {
        fs::set_permissions(&secret, fs::Permissions::from_mode(0o755)).ok();
        fs::remove_dir_all(&base).ok();
        return;
    }

    let out = copia()
        .args(["sync", "-r", "--delete"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run copia sync");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);

    assert!(
        !out.status.success(),
        "sync with unreadable subdir must exit non-zero\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        fs::read(dst.join("good.txt")).unwrap(),
        b"fresh",
        "readable files must still be transferred"
    );
    assert!(
        dst.join("secret/important.txt").exists(),
        "omitted subtree destination copy was DELETED!"
    );
    assert!(
        dst.join("stale.txt").exists(),
        "any omission must veto ALL deletions (including unrelated stale files)"
    );
    assert!(
        stdout.contains("1 omitted"),
        "run summary must surface omitted count, got stdout:\n{stdout}"
    );
    assert!(
        stderr.contains("skipping file deletion"),
        "stderr must report delete veto, got stderr:\n{stderr}"
    );

    // Positive control: once the subdir is readable again, --delete removes
    // stale.txt, keeps secret/important.txt, and exits 0.
    fs::set_permissions(&secret, fs::Permissions::from_mode(0o755)).unwrap();
    let clean = copia()
        .args(["sync", "-r", "--delete"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run clean copia sync");
    assert!(
        clean.status.success(),
        "clean sync must exit 0: {}",
        String::from_utf8_lossy(&clean.stderr)
    );
    assert!(dst.join("secret/important.txt").exists());
    assert!(
        !dst.join("stale.txt").exists(),
        "clean --delete must remove stale.txt once omissions are gone"
    );

    fs::remove_dir_all(&base).ok();
}

/// Uncarriable entry kind (FIFO) sets `omitted`, vetoes `--delete`, reports in
/// summary, and exits non-zero — even when running as root.
#[test]
#[cfg(unix)]
fn fifo_omission_vetoes_delete_and_exits_nonzero() {
    let base = tmp("fifo-veto");
    let src = base.join("src");
    let dst = base.join("dst");

    write_file(&src, "good.txt", b"payload");
    write_file(&dst, "stale.txt", b"keep-until-clean");

    let fifo = src.join("pipe");
    let made = Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(made, "mkfifo must succeed to run FIFO omission test");

    // 1. Live sync with --delete: FIFO omitted -> stale.txt preserved, exit != 0.
    let out = copia()
        .args(["sync", "-r", "--delete"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run copia sync");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);

    assert!(
        !out.status.success(),
        "sync with omitted FIFO must exit non-zero\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(fs::read(dst.join("good.txt")).unwrap(), b"payload");
    assert!(
        dst.join("stale.txt").exists(),
        "FIFO omission must veto --delete on stale.txt"
    );
    assert!(
        stdout.contains("0 deleted, 0 failed, 1 omitted"),
        "summary must show 0 deleted and 1 omitted, got:\n{stdout}"
    );
    assert!(stderr.contains("skipping file deletion"));

    // 2. Second run (good.txt already up to date): must NOT short-circuit
    // "Already up to date" with exit 0 while FIFO is still omitted.
    let up_to_date = copia()
        .args(["sync", "-r", "--delete"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run second copia sync");
    let utd_stdout = String::from_utf8_lossy(&up_to_date.stdout);
    assert!(
        !up_to_date.status.success(),
        "up-to-date tree with omission must still exit non-zero"
    );
    assert!(utd_stdout.contains("1 omitted"), "stdout:\n{utd_stdout}");
    assert!(dst.join("stale.txt").exists());

    // 3. Dry-run with --delete and omission: never prints `delete stale.txt`,
    // announces veto, and exits non-zero.
    let dry = copia()
        .args(["sync", "-r", "-n", "--delete"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run dry-run copia sync");
    let dry_stdout = String::from_utf8_lossy(&dry.stdout);
    let dry_stderr = String::from_utf8_lossy(&dry.stderr);
    assert!(
        !dry.status.success(),
        "dry-run with omission must exit non-zero"
    );
    assert!(
        !dry_stdout.contains("delete stale.txt"),
        "dry-run must not plan a vetoed delete:\n{dry_stdout}"
    );
    assert!(
        dry_stderr.contains("vetoed: 1 omitted"),
        "dry-run plan must report veto:\n{dry_stderr}"
    );

    // 4. Only-omission tree without --delete: must NOT short-circuit "No files found." with exit 0.
    fs::remove_file(src.join("good.txt")).unwrap();
    let only_omit = copia()
        .args(["sync", "-r"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run only-omission sync");
    let oo_stdout = String::from_utf8_lossy(&only_omit.stdout);
    let oo_stderr = String::from_utf8_lossy(&only_omit.stderr);
    assert!(
        !only_omit.status.success(),
        "only-omission tree without --delete must exit non-zero\nstdout:\n{oo_stdout}\nstderr:\n{oo_stderr}"
    );
    assert!(oo_stdout.contains("1 omitted"), "stdout:\n{oo_stdout}");
    assert!(
        !oo_stderr.contains("deletions vetoed"),
        "error message must not claim deletions were vetoed when --delete was not passed:\n{oo_stderr}"
    );
    write_file(&src, "good.txt", b"payload");

    // 5. Positive control: remove FIFO -> clean --delete removes stale.txt and exits 0.
    fs::remove_file(&fifo).unwrap();
    let clean = copia()
        .args(["sync", "-r", "--delete"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run clean copia sync");
    assert!(
        clean.status.success(),
        "clean sync after removing FIFO must exit 0: {}",
        String::from_utf8_lossy(&clean.stderr)
    );
    assert!(!dst.join("stale.txt").exists());

    fs::remove_dir_all(&base).ok();
}
