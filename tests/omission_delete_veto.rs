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

#[cfg(unix)]
struct ModeGuard {
    path: PathBuf,
    mode: u32,
}

#[cfg(unix)]
impl Drop for ModeGuard {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&self.path, fs::Permissions::from_mode(self.mode));
    }
}

#[cfg(unix)]
fn stage_unpriv_fixture(base: &Path, src: &Path, dst: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(base, fs::Permissions::from_mode(0o755)).unwrap();
    fs::set_permissions(src, fs::Permissions::from_mode(0o755)).unwrap();
    fs::set_permissions(src.join("good.txt"), fs::Permissions::from_mode(0o644)).unwrap();
    fs::set_permissions(dst, fs::Permissions::from_mode(0o777)).unwrap();
    fs::set_permissions(dst.join("secret"), fs::Permissions::from_mode(0o777)).unwrap();
    fs::set_permissions(
        dst.join("secret/important.txt"),
        fs::Permissions::from_mode(0o666),
    )
    .unwrap();
    fs::set_permissions(dst.join("stale.txt"), fs::Permissions::from_mode(0o666)).unwrap();
    let copy = base.join("copia-unpriv");
    fs::copy(env!("CARGO_BIN_EXE_copia"), &copy).expect("copy copia binary");
    fs::set_permissions(&copy, fs::Permissions::from_mode(0o755)).unwrap();
    copy
}

/// GH #50 acceptance: an unreadable subdirectory with `--delete` must delete
/// nothing (neither inside the unreadable subtree nor elsewhere on dst),
/// report the omission in the summary, and exit non-zero.
///
/// Runs non-vacuously even under `uid == 0` (`CAP_DAC_OVERRIDE`) by executing
/// the child process as `uid/gid 65534` (`nobody`) against the root-owned
/// mode-000 directory.
#[test]
#[cfg(unix)]
fn unreadable_subdir_vetoes_delete_and_exits_nonzero() {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::process::CommandExt;

    let base = tmp("unreadable-dir");
    let src = base.join("src");
    let dst = base.join("dst");

    write_file(&src, "good.txt", b"fresh");
    write_file(&src, "secret/important.txt", b"precious");
    write_file(&dst, "secret/important.txt", b"precious");
    write_file(&dst, "stale.txt", b"stale");

    let secret = src.join("secret");
    fs::set_permissions(&secret, fs::Permissions::from_mode(0o000)).unwrap();
    let restore_secret = ModeGuard {
        path: secret.clone(),
        mode: 0o755,
    };

    let drop_to_nobody = fs::read_dir(&secret).is_ok();
    let bin_path = if drop_to_nobody {
        stage_unpriv_fixture(&base, &src, &dst)
    } else {
        PathBuf::from(env!("CARGO_BIN_EXE_copia"))
    };

    let run_sync = |args: &[&str]| {
        let mut cmd = Command::new(&bin_path);
        cmd.args(args).arg(&src).arg(&dst);
        if drop_to_nobody {
            cmd.uid(65534).gid(65534);
        }
        // ETXTBSY (errno 26): a sibling test thread may fork while this thread's
        // write fd on the freshly staged binary copy is still open, so the child
        // inherits it and exec fails transiently. Retry briefly; any other error
        // (or exhausting the retries) still fails the test.
        let mut attempts = 0;
        loop {
            match cmd.output() {
                Ok(out) => break out,
                Err(e) if e.raw_os_error() == Some(26) && attempts < 100 => {
                    attempts += 1;
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("run copia sync: {e:?}"),
            }
        }
    };

    let out = run_sync(&["sync", "-r", "--delete"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "sync with unreadable subdir must exit non-zero\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(fs::read(dst.join("good.txt")).unwrap(), b"fresh");
    assert!(dst.join("secret/important.txt").exists());
    assert!(dst.join("stale.txt").exists());
    assert!(stdout.contains("1 omitted"), "stdout:\n{stdout}");
    assert!(
        stderr.contains("skipping file deletion"),
        "stderr:\n{stderr}"
    );

    // Positive control: once readable again, --delete removes stale.txt and exits 0.
    drop(restore_secret);
    let clean = run_sync(&["sync", "-r", "--delete"]);
    assert!(
        clean.status.success(),
        "clean sync must exit 0: {}",
        String::from_utf8_lossy(&clean.stderr)
    );
    assert!(dst.join("secret/important.txt").exists());
    assert!(!dst.join("stale.txt").exists());

    fs::remove_dir_all(&base).ok();
}

/// Uncarriable entry kind (FIFO) sets `omitted`, vetoes `--delete`, blocks
/// clean short-circuits, reports in summary, and exits non-zero.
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
    assert!(made, "mkfifo must succeed");

    let out = copia()
        .args(["sync", "-r", "--delete"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run copia sync");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert_eq!(fs::read(dst.join("good.txt")).unwrap(), b"payload");
    assert!(dst.join("stale.txt").exists());
    assert!(
        stdout.contains("0 deleted, 0 failed, 1 omitted"),
        "{stdout}"
    );
    assert!(stderr.contains("skipping file deletion"), "{stderr}");

    // Up-to-date tree with omission must still exit non-zero.
    let utd = copia()
        .args(["sync", "-r", "--delete"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run up-to-date copia sync");
    assert!(!utd.status.success());
    assert!(dst.join("stale.txt").exists());

    // Dry-run with omission never prints `delete stale.txt`, reports veto, exits non-zero.
    let dry = copia()
        .args(["sync", "-r", "-n", "--delete"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run dry-run copia sync");
    assert!(!dry.status.success());
    assert!(!String::from_utf8_lossy(&dry.stdout).contains("delete stale.txt"));
    assert!(String::from_utf8_lossy(&dry.stderr).contains("vetoed: 1 omitted"));

    // Only-omission tree without --delete must not short-circuit "No files found." with exit 0.
    fs::remove_file(src.join("good.txt")).unwrap();
    let only_omit = copia()
        .args(["sync", "-r"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run only-omission sync");
    assert!(!only_omit.status.success());
    assert!(String::from_utf8_lossy(&only_omit.stdout).contains("1 omitted"));
    assert!(!String::from_utf8_lossy(&only_omit.stderr).contains("deletions vetoed"));

    // Positive control: remove FIFO -> clean --delete removes stale.txt and exits 0.
    write_file(&src, "good.txt", b"payload");
    fs::remove_file(&fifo).unwrap();
    let clean = copia()
        .args(["sync", "-r", "--delete"])
        .arg(&src)
        .arg(&dst)
        .output()
        .expect("run clean copia sync");
    assert!(clean.status.success());
    assert!(!dst.join("stale.txt").exists());

    fs::remove_dir_all(&base).ok();
}
