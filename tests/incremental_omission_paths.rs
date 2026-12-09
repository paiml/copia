//! Coverage for the incremental-sync omission and remote paths in
//! `src/bin/copia/incremental.rs` (GH #50).
//!
//! The helpers in `incremental.rs` are private to the binary, so every
//! assertion here drives the real `copia` binary and checks an observable
//! outcome: exit status, the printed omission count, the `delete` lines of a
//! dry run, the veto message, and what is left on disk.
//!
//! Remote paths (`host:/path`) are exercised WITHOUT a real ssh: a fake `ssh`
//! is placed first on `PATH` for the child process. It ignores the host and
//! runs the remote command with `bash -c` on this machine, so the remote
//! root is a plain local directory. Discovery (`find -printf`), `cat`,
//! `mkdir` and `xargs rm` run for real; only the transport is replaced.
#![cfg(unix)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::similar_names
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn copia_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_copia"))
}

fn tmp(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "copia-omit-paths-{tag}-{}-{}",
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

/// Install the fake `ssh` (a bash loopback) in `dir` and return `dir`.
fn fake_ssh_dir(base: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let dir = base.join("fake-bin");
    fs::create_dir_all(&dir).expect("mkdir fake-bin");
    let ssh = dir.join("ssh");
    // The host (first argument) is ignored. The remote command is the last
    // argument; it runs locally so the "remote" root is a local directory.
    fs::write(
        &ssh,
        b"#!/bin/bash\n# Test double for ssh: run the remote command locally.\nexec bash -c \"${@: -1}\"\n",
    )
    .expect("write fake ssh");
    fs::set_permissions(&ssh, fs::Permissions::from_mode(0o755)).expect("chmod fake ssh");
    dir
}

/// Run copia with `args`. When `fake_bin` is set, that directory is first on
/// `PATH`, so any `ssh` the binary spawns is the fake.
///
/// ETXTBSY (errno 26) can occur when a sibling test thread forks while the
/// freshly written fake `ssh` (or copia copy) is still open for writing; the
/// spawn is retried briefly and any other error fails the test.
fn run_copia(args: &[String], fake_bin: Option<&Path>) -> Output {
    let mut cmd = Command::new(copia_bin());
    cmd.args(args);
    if let Some(bin) = fake_bin {
        let path = std::env::var("PATH").unwrap_or_default();
        cmd.env("PATH", format!("{}:{path}", bin.display()));
    }
    let mut attempts = 0;
    loop {
        match cmd.output() {
            Ok(out) => return out,
            Err(e) if e.raw_os_error() == Some(26) && attempts < 100 => {
                attempts += 1;
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => panic!("run copia: {e:?}"),
        }
    }
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Make a FIFO at `path`. A FIFO is an entry copia cannot carry, so it is
/// counted as an omission on whichever side it sits.
fn mkfifo(path: &Path) {
    let made = Command::new("mkfifo")
        .arg(path)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(made, "mkfifo must succeed");
}

// ---------------------------------------------------------------------------
// check_early_exit: dry-run branch (local -> local)
// ---------------------------------------------------------------------------

/// Dry run with NO omission: `check_early_exit` must return `Ok` (exit 0),
/// must not veto deletion, must list the planned delete, and must not touch
/// the destination.
#[test]
fn dry_run_without_omission_exits_zero_and_does_not_veto() {
    let base = tmp("dry-clean");
    let src = base.join("src");
    let dst = base.join("dst");
    write_file(&src, "good.txt", b"fresh");
    write_file(&dst, "stale.txt", b"stale");

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "-n".into(),
            "--delete".into(),
            src.display().to_string(),
            dst.display().to_string(),
        ],
        None,
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);

    assert!(
        out.status.success(),
        "dry run with no omission must exit 0\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("vetoed") && !stderr.contains("omitted"),
        "no omission means no veto and no omitted count\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("1 to delete"),
        "the planned delete must be counted, not vetoed\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("delete stale.txt"),
        "the dry run must list the planned delete\nstdout:\n{stdout}"
    );
    assert!(stdout.contains("(dry run) nothing was modified"));
    // Dry run returns before any transfer or deletion.
    assert!(dst.join("stale.txt").exists(), "dry run deleted a file");
    assert!(!dst.join("good.txt").exists(), "dry run transferred a file");

    fs::remove_dir_all(&base).ok();
}

/// Dry run on an identical tree: the dry-run branch returns `Ok` BEFORE the
/// "Already up to date" short-circuit, so the run is a plan, not a skip.
#[test]
fn dry_run_on_identical_tree_skips_the_up_to_date_short_circuit() {
    let base = tmp("dry-utd");
    let src = base.join("src");
    let dst = base.join("dst");
    write_file(&src, "same.txt", b"payload");
    let first = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            src.display().to_string(),
            dst.display().to_string(),
        ],
        None,
    );
    assert!(first.status.success(), "seed sync: {}", stderr_of(&first));
    assert_eq!(fs::read(dst.join("same.txt")).unwrap(), b"payload");

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "-n".into(),
            src.display().to_string(),
            dst.display().to_string(),
        ],
        None,
    );
    let stdout = stdout_of(&out);
    assert!(out.status.success(), "stderr:\n{}", stderr_of(&out));
    assert!(
        stdout.contains("(dry run) nothing was modified"),
        "{stdout}"
    );
    assert!(
        !stdout.contains("Already up to date"),
        "a dry run must not take the up-to-date exit path\nstdout:\n{stdout}"
    );

    fs::remove_dir_all(&base).ok();
}

/// Dry run WITH omission is the contrasting arm: `check_early_exit` returns
/// the omission error, so the run exits non-zero and says deletions are
/// vetoed, and the planned delete is not printed.
#[test]
fn dry_run_with_omission_is_refused_and_vetoes_delete() {
    let base = tmp("dry-omit");
    let src = base.join("src");
    let dst = base.join("dst");
    write_file(&src, "good.txt", b"payload");
    write_file(&dst, "stale.txt", b"stale");
    mkfifo(&src.join("pipe"));

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "-n".into(),
            "--delete".into(),
            src.display().to_string(),
            dst.display().to_string(),
        ],
        None,
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(
        !out.status.success(),
        "dry run with omission must exit non-zero"
    );
    assert!(
        stderr.contains("vetoed: 1 omitted"),
        "the veto must be reported\nstderr:\n{stderr}"
    );
    assert!(
        !stdout.contains("delete stale.txt"),
        "a vetoed delete must not be listed\nstdout:\n{stdout}"
    );
    assert!(dst.join("stale.txt").exists());

    fs::remove_dir_all(&base).ok();
}

// ---------------------------------------------------------------------------
// run_remote / discover_both / extract_dst_meta via the fake ssh transport
// ---------------------------------------------------------------------------

/// Pull from a remote root with one readable file and an empty local
/// destination. The local scan of the missing destination is absorbed by
/// `extract_dst_meta` ("treating as empty"), the file is copied, and the
/// report counts one sent file and no failures or omissions.
#[test]
fn pull_copies_remote_files_and_reports_success() {
    let base = tmp("pull-ok");
    let remote = base.join("remote");
    let local = base.join("local");
    write_file(&remote, "good.txt", b"from-remote");
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            format!("fakehost:{}", remote.display()),
            local.display().to_string(),
        ],
        Some(&fake),
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert_eq!(fs::read(local.join("good.txt")).unwrap(), b"from-remote");
    assert!(
        stdout.contains("Complete: 1 sent, 0 skipped, 0 deleted, 0 failed, 0 omitted"),
        "stdout:\n{stdout}"
    );
    assert!(stderr.contains("treating as empty"), "stderr:\n{stderr}");

    fs::remove_dir_all(&base).ok();
}

/// Pull where the REMOTE side has an entry copia cannot carry (a FIFO). The
/// remote listing reports it as an omission, so `--delete` is vetoed: the
/// local stale file survives, the run exits non-zero, and the omission is
/// counted in the summary.
#[test]
fn pull_with_remote_omission_vetoes_local_delete() {
    let base = tmp("pull-omit");
    let remote = base.join("remote");
    let local = base.join("local");
    write_file(&remote, "good.txt", b"fresh");
    mkfifo(&remote.join("pipe"));
    write_file(&local, "stale.txt", b"stale");
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "--delete".into(),
            format!("fakehost:{}", remote.display()),
            local.display().to_string(),
        ],
        Some(&fake),
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(
        !out.status.success(),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("0 deleted, 0 failed, 1 omitted"),
        "stdout:\n{stdout}"
    );
    assert!(
        stderr.contains("skipping file deletion"),
        "stderr:\n{stderr}"
    );
    assert!(
        local.join("stale.txt").exists(),
        "a vetoed pull must not delete the local stale file"
    );
    assert_eq!(fs::read(local.join("good.txt")).unwrap(), b"fresh");

    fs::remove_dir_all(&base).ok();
}

/// Pull from an empty remote root with no omission: `run_remote` takes the
/// "No files found." early return and exits 0 without touching the destination.
#[test]
fn pull_from_empty_remote_short_circuits_without_writing() {
    let base = tmp("pull-empty");
    let remote = base.join("remote");
    let local = base.join("local");
    fs::create_dir_all(&remote).unwrap();
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            format!("fakehost:{}", remote.display()),
            local.display().to_string(),
        ],
        Some(&fake),
    );
    assert!(out.status.success(), "stderr:\n{}", stderr_of(&out));
    assert!(stderr_of(&out).contains("No files found."));
    assert!(!local.join("good.txt").exists());

    fs::remove_dir_all(&base).ok();
}

/// Push to a remote root, with an omission on the LOCAL source (a FIFO).
/// The source scan reports the omission, so the remote stale file is kept,
/// the run exits non-zero, and the summary counts the omission.
#[test]
fn push_with_local_omission_vetoes_remote_delete() {
    let base = tmp("push-omit");
    let src = base.join("src");
    let remote = base.join("remote");
    write_file(&src, "good.txt", b"fresh");
    mkfifo(&src.join("pipe"));
    write_file(&remote, "stale.txt", b"stale");
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "--delete".into(),
            src.display().to_string(),
            format!("fakehost:{}", remote.display()),
        ],
        Some(&fake),
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(
        !out.status.success(),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("0 deleted, 0 failed, 1 omitted"),
        "stdout:\n{stdout}"
    );
    assert!(
        stderr.contains("skipping file deletion"),
        "stderr:\n{stderr}"
    );
    assert!(
        remote.join("stale.txt").exists(),
        "a vetoed push must not delete the remote stale file"
    );
    assert_eq!(fs::read(remote.join("good.txt")).unwrap(), b"fresh");

    fs::remove_dir_all(&base).ok();
}

/// Push a clean tree to an existing remote root: the destination listing is
/// read over the transport, the file is delivered, and the report shows one
/// sent and no failures or omissions.
#[test]
fn push_copies_local_files_and_reports_success() {
    let base = tmp("push-ok");
    let src = base.join("src");
    let remote = base.join("remote");
    write_file(&src, "good.txt", b"from-local");
    fs::create_dir_all(&remote).unwrap();
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            src.display().to_string(),
            format!("fakehost:{}", remote.display()),
        ],
        Some(&fake),
    );
    let stdout = stdout_of(&out);
    assert!(
        out.status.success(),
        "stdout:\n{stdout}\nstderr:\n{}",
        stderr_of(&out)
    );
    assert_eq!(fs::read(remote.join("good.txt")).unwrap(), b"from-local");
    assert!(
        stdout.contains("Complete: 1 sent, 0 skipped, 0 deleted, 0 failed, 0 omitted"),
        "stdout:\n{stdout}"
    );

    fs::remove_dir_all(&base).ok();
}

/// Push where the remote root does not exist yet: the destination scan fails
/// (`cd` exits 2), `extract_dst_meta` names the failure and treats the
/// destination as empty, so every source file is new. The first delivery
/// creates the root, so the copy lands and the run exits 0.
#[test]
fn push_with_missing_remote_root_treats_destination_as_empty() {
    let base = tmp("push-noroot");
    let src = base.join("src");
    let remote = base.join("no-such-remote-root");
    write_file(&src, "good.txt", b"fresh");
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "--delete".into(),
            src.display().to_string(),
            format!("fakehost:{}", remote.display()),
        ],
        Some(&fake),
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stderr.contains("destination scan of") && stderr.contains("treating as empty"),
        "the failed destination scan must be named\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("Complete: 1 sent, 0 skipped, 0 deleted, 0 failed, 0 omitted"),
        "stdout:\n{stdout}"
    );
    assert_eq!(fs::read(remote.join("good.txt")).unwrap(), b"fresh");

    fs::remove_dir_all(&base).ok();
}

// ---------------------------------------------------------------------------
// Remote `--delete` without omission, remote early exits, transfer failures,
// verbose report. Each drives the real binary through the fake ssh transport.
// ---------------------------------------------------------------------------

/// Push `--delete` with a clean source: `apply_remote_deletes` (Push arm) runs
/// `xargs rm` over the transport, the stale remote file is removed, the fresh
/// file arrives, and the summary counts one deleted and no omissions.
#[test]
fn push_delete_without_omission_removes_remote_stale_file() {
    let base = tmp("push-delete");
    let src = base.join("src");
    let remote = base.join("remote");
    write_file(&src, "good.txt", b"fresh");
    write_file(&remote, "stale.txt", b"stale");
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "--delete".into(),
            src.display().to_string(),
            format!("fakehost:{}", remote.display()),
        ],
        Some(&fake),
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        !remote.join("stale.txt").exists(),
        "the remote stale file must be deleted over the transport"
    );
    assert_eq!(fs::read(remote.join("good.txt")).unwrap(), b"fresh");
    assert!(
        stdout.contains("Complete: 1 sent, 0 skipped, 1 deleted, 0 failed, 0 omitted"),
        "stdout:\n{stdout}"
    );
    assert!(
        stderr.contains("Deleted 1 stale file(s) on the destination"),
        "stderr:\n{stderr}"
    );

    fs::remove_dir_all(&base).ok();
}

/// Pull `--delete` with a clean remote: the Pull arm of `apply_remote_deletes`
/// removes the local stale file and the summary counts it as deleted.
#[test]
fn pull_delete_without_omission_removes_local_stale_file() {
    let base = tmp("pull-delete");
    let remote = base.join("remote");
    let local = base.join("local");
    write_file(&remote, "good.txt", b"from-remote");
    write_file(&local, "stale.txt", b"stale");
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "--delete".into(),
            format!("fakehost:{}", remote.display()),
            local.display().to_string(),
        ],
        Some(&fake),
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        !local.join("stale.txt").exists(),
        "the local stale file must be deleted"
    );
    assert_eq!(fs::read(local.join("good.txt")).unwrap(), b"from-remote");
    assert!(
        stdout.contains("Complete: 1 sent, 0 skipped, 1 deleted, 0 failed, 0 omitted"),
        "stdout:\n{stdout}"
    );
    assert!(
        stderr.contains("Deleted 1 stale file(s) on the destination"),
        "stderr:\n{stderr}"
    );

    fs::remove_dir_all(&base).ok();
}

/// Push dry run with no omission: `run_remote` returns from `check_early_exit`
/// with `Ok`, lists the planned remote delete, and touches nothing remotely.
#[test]
fn push_dry_run_without_omission_lists_delete_and_leaves_remote_alone() {
    let base = tmp("push-dry");
    let src = base.join("src");
    let remote = base.join("remote");
    write_file(&src, "good.txt", b"fresh");
    write_file(&remote, "stale.txt", b"stale");
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "-n".into(),
            "--delete".into(),
            src.display().to_string(),
            format!("fakehost:{}", remote.display()),
        ],
        Some(&fake),
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stdout.contains("delete stale.txt") && stdout.contains("(dry run) nothing was modified"),
        "stdout:\n{stdout}"
    );
    assert!(
        stderr.contains("1 to delete"),
        "the planned delete must be counted\nstderr:\n{stderr}"
    );
    assert!(
        remote.join("stale.txt").exists(),
        "a remote dry run must not delete"
    );
    assert!(
        !remote.join("good.txt").exists(),
        "a remote dry run must not transfer"
    );

    fs::remove_dir_all(&base).ok();
}

/// Pull dry run with no omission: the remote-side early return lists the
/// planned local delete and leaves the local tree as it was.
#[test]
fn pull_dry_run_without_omission_lists_delete_and_leaves_local_alone() {
    let base = tmp("pull-dry");
    let remote = base.join("remote");
    let local = base.join("local");
    write_file(&remote, "good.txt", b"from-remote");
    write_file(&local, "stale.txt", b"stale");
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "-n".into(),
            "--delete".into(),
            format!("fakehost:{}", remote.display()),
            local.display().to_string(),
        ],
        Some(&fake),
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stdout.contains("delete stale.txt") && stdout.contains("(dry run) nothing was modified"),
        "stdout:\n{stdout}"
    );
    assert!(local.join("stale.txt").exists(), "a pull dry run deleted");
    assert!(
        !local.join("good.txt").exists(),
        "a pull dry run transferred"
    );

    fs::remove_dir_all(&base).ok();
}

/// Push twice: the second run finds identical metadata on both sides, so
/// `check_early_exit` takes the "Already up to date" branch for a remote pair.
#[test]
fn push_to_identical_remote_reports_already_up_to_date() {
    let base = tmp("push-utd");
    let src = base.join("src");
    let remote = base.join("remote");
    write_file(&src, "same.txt", b"payload");
    fs::create_dir_all(&remote).unwrap();
    let fake = fake_ssh_dir(&base);
    let args = [
        "sync".to_string(),
        "-r".to_string(),
        src.display().to_string(),
        format!("fakehost:{}", remote.display()),
    ];

    let first = run_copia(&args, Some(&fake));
    assert!(first.status.success(), "seed: {}", stderr_of(&first));

    let second = run_copia(&args, Some(&fake));
    let stdout = stdout_of(&second);
    assert!(second.status.success(), "stderr:\n{}", stderr_of(&second));
    assert!(
        stdout.contains("Already up to date (1 files)."),
        "stdout:\n{stdout}"
    );
    assert_eq!(fs::read(remote.join("same.txt")).unwrap(), b"payload");

    fs::remove_dir_all(&base).ok();
}

/// Pull twice: the second pull sees identical metadata on both sides and
/// takes the remote "Already up to date" early exit.
#[test]
fn pull_from_identical_remote_reports_already_up_to_date() {
    let base = tmp("pull-utd");
    let remote = base.join("remote");
    let local = base.join("local");
    write_file(&remote, "same.txt", b"payload");
    let fake = fake_ssh_dir(&base);
    let args = [
        "sync".to_string(),
        "-r".to_string(),
        format!("fakehost:{}", remote.display()),
        local.display().to_string(),
    ];

    let first = run_copia(&args, Some(&fake));
    assert!(first.status.success(), "seed: {}", stderr_of(&first));

    let second = run_copia(&args, Some(&fake));
    let stdout = stdout_of(&second);
    assert!(second.status.success(), "stderr:\n{}", stderr_of(&second));
    assert!(
        stdout.contains("Already up to date (1 files)."),
        "stdout:\n{stdout}"
    );
    assert_eq!(fs::read(local.join("same.txt")).unwrap(), b"payload");

    fs::remove_dir_all(&base).ok();
}

/// Push where one file cannot be delivered: the remote path
/// `good.txt.copia-tmp` is a DIRECTORY, so the transport's `cat > tmp` fails.
/// `spawn_transfers` records the failure (the `record_err` arm), the run
/// counts it, exits non-zero, and never installs the file.
#[test]
fn push_transfer_failure_is_counted_and_fails_the_run() {
    let base = tmp("push-fail");
    let src = base.join("src");
    let remote = base.join("remote");
    write_file(&src, "good.txt", b"fresh");
    fs::create_dir_all(remote.join("good.txt.copia-tmp")).unwrap();
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            src.display().to_string(),
            format!("fakehost:{}", remote.display()),
        ],
        Some(&fake),
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(
        !out.status.success(),
        "a failed remote transfer must exit non-zero\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("Complete: 0 sent, 0 skipped, 0 deleted, 1 failed, 0 omitted"),
        "stdout:\n{stdout}"
    );
    assert!(
        stderr.contains("1 file(s) failed to transfer"),
        "stderr:\n{stderr}"
    );
    assert!(
        !remote.join("good.txt").exists(),
        "a failed transfer must not install the destination file"
    );

    fs::remove_dir_all(&base).ok();
}

/// Local->local transfer where the staging path `good.txt.copia-tmp` is a
/// DIRECTORY: `deliver_local` fails at the copy, `run_local` records the
/// failure (the `record_err` arm), and the run exits non-zero.
#[test]
fn local_transfer_failure_is_counted_and_fails_the_run() {
    let base = tmp("local-fail");
    let src = base.join("src");
    let dst = base.join("dst");
    write_file(&src, "good.txt", b"fresh");
    fs::create_dir_all(dst.join("good.txt.copia-tmp")).unwrap();

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            src.display().to_string(),
            dst.display().to_string(),
        ],
        None,
    );
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(
        !out.status.success(),
        "a failed local transfer must exit non-zero\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("Complete: 0 sent, 0 skipped, 0 deleted, 1 failed, 0 omitted"),
        "stdout:\n{stdout}"
    );
    assert!(
        stderr.contains("1 file(s) failed to transfer"),
        "stderr:\n{stderr}"
    );
    assert!(!dst.join("good.txt").exists());

    fs::remove_dir_all(&base).ok();
}

/// `--verbose` adds the `source -> destination` line to stderr after the
/// summary (the verbose arm of `report`).
#[test]
fn verbose_report_names_both_endpoints() {
    let base = tmp("verbose");
    let src = base.join("src");
    let dst = base.join("dst");
    write_file(&src, "good.txt", b"fresh");

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "-v".into(),
            src.display().to_string(),
            dst.display().to_string(),
        ],
        None,
    );
    let stderr = stderr_of(&out);
    assert!(out.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains(&format!("{} -> {}", src.display(), dst.display())),
        "the verbose report must name both endpoints\nstderr:\n{stderr}"
    );

    fs::remove_dir_all(&base).ok();
}

// ---------------------------------------------------------------------------
// Destination-side fail-safe (`extract_dst_meta`, doc on `Discovery` in
// `src/bin/copia/meta.rs`): an omitted destination entry is logged, never
// deleted, and does not by itself fail the run.
// ---------------------------------------------------------------------------

/// Source holds `good.txt`. The destination holds `sub/stale.txt` (a file
/// copia should delete) and `sub/pipe` (a FIFO that copia counts as an omitted
/// destination entry).
fn dest_omission_fixture(base: &Path) -> (PathBuf, PathBuf) {
    let src = base.join("src");
    let dst = base.join("dst");
    write_file(&src, "good.txt", b"fresh");
    write_file(&dst, "sub/stale.txt", b"stale");
    mkfifo(&dst.join("sub/pipe"));
    (src, dst)
}

/// Shared assertions for the destination-omission run: the warning names the
/// fail-safe, the stale file is deleted, the omitted FIFO is still there, and
/// the run exits 0 with `0 omitted` (the omission is on the destination only).
fn assert_dest_omission_fail_safe(out: &Output, stale: &Path, pipe: &Path, label: &str) {
    use std::os::unix::fs::FileTypeExt;
    let stdout = stdout_of(out);
    let stderr = stderr_of(out);
    assert!(
        out.status.success(),
        "{label}: a destination-only omission must exit 0\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("destination scan of")
            && stderr.contains("omitted 1 entry/entries")
            && stderr.contains("omitted destination paths are never deleted"),
        "{label}: the destination omission must be logged as a fail-safe warning\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("Complete: 1 sent, 0 skipped, 1 deleted, 0 failed, 0 omitted"),
        "{label}: summary must count the stale delete and no source omission\nstdout:\n{stdout}"
    );
    assert!(
        !stale.exists(),
        "{label}: the stale destination file must be deleted"
    );
    let meta = fs::symlink_metadata(pipe).unwrap_or_else(|e| {
        panic!("{label}: the omitted destination FIFO must survive the run: {e}")
    });
    assert!(
        meta.file_type().is_fifo(),
        "{label}: the omitted destination entry must remain a FIFO, untouched"
    );
}

/// Local -> local `sync --delete` with an omitted destination FIFO beside a
/// stale destination file: the stale file goes, the FIFO is never deleted, and
/// the run exits 0 with the fail-safe warning.
#[test]
fn local_delete_never_removes_omitted_destination_entry() {
    let base = tmp("dest-omit-local");
    let (src, dst) = dest_omission_fixture(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "--delete".into(),
            src.display().to_string(),
            dst.display().to_string(),
        ],
        None,
    );
    assert_dest_omission_fail_safe(
        &out,
        &dst.join("sub/stale.txt"),
        &dst.join("sub/pipe"),
        "local",
    );
    assert_eq!(fs::read(dst.join("good.txt")).unwrap(), b"fresh");

    fs::remove_dir_all(&base).ok();
}

/// Push `sync --delete` over the fake-ssh transport with the same destination
/// layout: the remote stale file is deleted through `apply_remote_deletes`, the
/// remote FIFO is never deleted, and the run exits 0 with the fail-safe warning.
#[test]
fn push_delete_never_removes_omitted_remote_entry() {
    let base = tmp("dest-omit-push");
    let (src, remote) = dest_omission_fixture(&base);
    let fake = fake_ssh_dir(&base);

    let out = run_copia(
        &[
            "sync".into(),
            "-r".into(),
            "--delete".into(),
            src.display().to_string(),
            format!("fakehost:{}", remote.display()),
        ],
        Some(&fake),
    );
    assert_dest_omission_fail_safe(
        &out,
        &remote.join("sub/stale.txt"),
        &remote.join("sub/pipe"),
        "push",
    );
    assert_eq!(fs::read(remote.join("good.txt")).unwrap(), b"fresh");

    fs::remove_dir_all(&base).ok();
}

// ---------------------------------------------------------------------------
// GH #113: a failed remote delete must not be reported as a success.
// ---------------------------------------------------------------------------

/// Install a fake `ssh` in `base/fake-bin` that behaves like `fake_ssh_dir`,
/// except that it first runs `hook` (bash) with the remote command in `$cmd`,
/// and, when `COPIA_TEST_VANISH` is set, deletes itself after the transfer.
fn fake_ssh_with_hook(base: &Path, hook: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let dir = base.join("fake-bin");
    fs::create_dir_all(&dir).expect("mkdir fake-bin");
    let ssh = dir.join("ssh");
    let after =
        "if [[ \"$cmd\" == *good.txt* && -n \"$COPIA_TEST_VANISH\" ]]; then rm -f -- \"$0\"; fi";
    let script = format!(
        "#!/bin/bash\ncmd=\"${{@: -1}}\"\nPATH=\"$COPIA_TEST_REAL_PATH\"\n{hook}\nbash -c \"$cmd\"\nstatus=$?\n{after}\nexit $status\n"
    );
    fs::write(&ssh, script.as_bytes()).expect("write fake ssh");
    fs::set_permissions(&ssh, fs::Permissions::from_mode(0o755)).expect("chmod fake ssh");
    dir
}

/// Run copia with `PATH` set to exactly `fake_bin` (so a vanished fake `ssh`
/// means no `ssh` can be spawned at all); the fake restores the real `PATH`.
fn run_copia_only_fake(args: &[String], fake_bin: &Path, vanish: bool) -> Output {
    let mut cmd = Command::new(copia_bin());
    cmd.args(args)
        .env(
            "COPIA_TEST_REAL_PATH",
            std::env::var("PATH").unwrap_or_default(),
        )
        .env("PATH", fake_bin);
    if vanish {
        cmd.env("COPIA_TEST_VANISH", "1");
    }
    let mut attempts = 0;
    loop {
        match cmd.output() {
            Ok(out) => return out,
            Err(e) if e.raw_os_error() == Some(26) && attempts < 100 => {
                attempts += 1;
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => panic!("run copia: {e:?}"),
        }
    }
}

fn push_delete_args(src: &Path, remote: &Path) -> Vec<String> {
    vec![
        "sync".into(),
        "-r".into(),
        "--delete".into(),
        src.display().to_string(),
        format!("fakehost:{}", remote.display()),
    ]
}

/// The remote `xargs rm` exits non-zero: the stale file survives, so copia must
/// not print "Deleted", must not count it as deleted, and must exit non-zero.
#[test]
fn push_delete_nonzero_ssh_exit_is_a_failure() {
    let base = tmp("push-delete-nonzero");
    let src = base.join("src");
    let remote = base.join("remote");
    write_file(&src, "good.txt", b"fresh");
    write_file(&remote, "stale.txt", b"stale");
    let fake = fake_ssh_with_hook(
        &base,
        "if [[ \"$cmd\" == *'rm -f --'* ]]; then cat >/dev/null; echo 'denied' >&2; exit 3; fi",
    );

    let out = run_copia_only_fake(&push_delete_args(&src, &remote), &fake, false);
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(
        !out.status.success(),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(remote.join("stale.txt").exists(), "the stale file survives");
    assert!(
        !stderr.contains("Deleted 1 stale file(s)"),
        "no success line after a failed delete; stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("Delete failed on the destination") && stderr.contains("denied"),
        "stderr:\n{stderr}"
    );
    // rm -f may have removed some files before failing, so the count is unknown.
    assert!(
        stdout.contains("Complete: 1 sent, 0 skipped, delete count unknown, 0 failed, 0 omitted"),
        "stdout:\n{stdout}"
    );
    assert!(!stdout.contains("0 deleted"), "stdout:\n{stdout}");

    fs::remove_dir_all(&base).ok();
}

/// `ssh` cannot be spawned for the delete step (it vanishes after the transfer):
/// copia must report the spawn failure and exit non-zero.
#[test]
fn push_delete_ssh_spawn_failure_is_a_failure() {
    let base = tmp("push-delete-spawn");
    let src = base.join("src");
    let remote = base.join("remote");
    write_file(&src, "good.txt", b"fresh");
    write_file(&remote, "stale.txt", b"stale");
    let fake = fake_ssh_with_hook(&base, "");

    let out = run_copia_only_fake(&push_delete_args(&src, &remote), &fake, true);
    let stdout = stdout_of(&out);
    let stderr = stderr_of(&out);
    assert!(
        !out.status.success(),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(remote.join("stale.txt").exists(), "the stale file survives");
    assert!(
        stderr.contains("could not spawn ssh for remote delete"),
        "stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("Deleted 1 stale file(s)"),
        "stderr:\n{stderr}"
    );
    assert!(stdout.contains("delete count unknown"), "stdout:\n{stdout}");
    assert!(!stdout.contains("0 deleted"), "stdout:\n{stdout}");

    fs::remove_dir_all(&base).ok();
}
