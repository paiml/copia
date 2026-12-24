//! End-to-end tests that drive the `copia` CLI binary against real SSH
//! (localhost), so main.rs + the SSH transfer shims get covered by integration
//! (they are not unit-testable). Without a working `ssh localhost` the SSH cases
//! fail when `CI` is set; elsewhere they do not run and the tests still pass.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreadable_literal,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::unnecessary_literal_unwrap
)]
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

fn copia() -> Command {
    Command::new(env!("CARGO_BIN_EXE_copia"))
}

fn ssh_probe() -> bool {
    Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ConnectTimeout=5",
            "localhost",
            "true",
        ])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// The setup below writes SSH configuration and keys for a throw-away machine, so
/// it runs only as root in a container. No variable switches it on anywhere else.
fn may_provision(dockerenv: bool, containerenv: bool, uid: &str) -> bool {
    (dockerenv || containerenv) && uid == "0"
}

/// Sets up `sshd` and a `localhost` key where [`may_provision`] allows it. In the
/// CI container openssh is installed but `sshd` isn't running and no key exists.
/// Three subtleties, all verified against the sovereign-ci container: keys and
/// `authorized_keys` must live in the login user's passwd home (from `getent`),
/// not `$HOME` — GitHub Actions sets `$HOME` to `/github/home` for container jobs
/// but `sshd` and bare `ssh` resolve `~` from the passwd database (`/root`); the
/// stock image may ship `PermitRootLogin no`, so a drop-in enables key-only root
/// login; and a system-wide client config under `/etc/ssh/ssh_config.d` relaxes
/// host-key checking and pins the identity for `localhost`, so copia's bare
/// `ssh localhost` runs non-interactively.
fn provision() {
    let uid = Command::new("id")
        .arg("-u")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_default();
    if !may_provision(
        Path::new("/.dockerenv").exists(),
        Path::new("/run/.containerenv").exists(),
        &uid,
    ) {
        return;
    }
    let script = r#"
# Another test process may have finished the setup while this one waited.
ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ConnectTimeout=5 localhost true 2>/dev/null && exit 0
RH=$(getent passwd "$(id -un)" | cut -d: -f6); [ -n "$RH" ] || RH="${HOME:-/root}"
mkdir -p /etc/ssh/sshd_config.d /etc/ssh/ssh_config.d 2>/dev/null
printf 'PermitRootLogin prohibit-password\nPubkeyAuthentication yes\n' \
  > /etc/ssh/sshd_config.d/99-ci-localhost.conf 2>/dev/null
printf 'Host localhost\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n  IdentityFile %s/.ssh/id_ed25519\n  LogLevel ERROR\n' "$RH" \
  > /etc/ssh/ssh_config.d/99-ci-localhost.conf 2>/dev/null
grep -q 'ssh_config.d/' /etc/ssh/ssh_config 2>/dev/null \
  || echo 'Include /etc/ssh/ssh_config.d/*.conf' >> /etc/ssh/ssh_config 2>/dev/null
ssh-keygen -A 2>/dev/null
mkdir -p /run/sshd 2>/dev/null
pgrep -x sshd >/dev/null 2>&1 || /usr/sbin/sshd 2>/dev/null
mkdir -p "$RH/.ssh" && chmod 700 "$RH/.ssh"
[ -f "$RH/.ssh/id_ed25519" ] || ssh-keygen -t ed25519 -N '' -f "$RH/.ssh/id_ed25519" 2>/dev/null
cat "$RH/.ssh/id_ed25519.pub" >> "$RH/.ssh/authorized_keys" 2>/dev/null
chmod 600 "$RH/.ssh/authorized_keys" 2>/dev/null
"#;
    // nextest runs each test in its own process, so the lock is a file. `-o`
    // keeps the lock from being inherited by the `sshd` the script starts.
    let _ = Command::new("flock")
        .args(["-o", "/run/copia-ssh-setup.lock", "sh", "-c", script])
        .status();
    std::thread::sleep(std::time::Duration::from_millis(800));
}

/// True if passwordless `ssh localhost` works, after [`provision`] if it did not.
///
/// # Panics
/// If it does not work and `CI` is set: CI must not pass without the SSH cases.
fn ssh_localhost_ok() -> bool {
    static READY: OnceLock<bool> = OnceLock::new();
    let in_ci = std::env::var_os("CI").is_some();
    let ready = *READY.get_or_init(|| {
        if ssh_probe() {
            return true;
        }
        provision();
        let ready = ssh_probe();
        if !ready && !in_ci {
            // Not `eprintln!`: the test harness captures that for passing tests.
            let _ = writeln!(
                std::io::stderr(),
                "\nSSH cases did NOT run: `ssh localhost` does not work here. To run them, \
                 run the tests as root in a throw-away container with openssh installed, \
                 or on a machine where `ssh localhost` already works without a password."
            );
        }
        ready
    });
    assert!(
        ready || !in_ci,
        "CI is set but `ssh localhost` does not work, so the SSH cases cannot run"
    );
    ready
}

#[test]
fn provisioning_needs_a_container_and_root() {
    for dockerenv in [false, true] {
        for containerenv in [false, true] {
            for uid in ["0", "1000", ""] {
                assert_eq!(
                    may_provision(dockerenv, containerenv, uid),
                    (dockerenv || containerenv) && uid == "0",
                    "dockerenv={dockerenv} containerenv={containerenv} uid={uid:?}"
                );
            }
        }
    }
}

fn tmp(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("copia-e2e-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

fn seed_tree(root: &Path) {
    std::fs::create_dir_all(root.join("sub/deep")).unwrap();
    std::fs::write(root.join("a.txt"), b"alpha\n").unwrap();
    std::fs::write(root.join("sub/b.txt"), b"beta\n").unwrap();
    std::fs::write(root.join("sub/deep/c.bin"), vec![0xABu8; 8192]).unwrap();
}

fn assert_tree(root: &Path) {
    assert_eq!(std::fs::read(root.join("a.txt")).unwrap(), b"alpha\n");
    assert_eq!(std::fs::read(root.join("sub/b.txt")).unwrap(), b"beta\n");
    assert_eq!(
        std::fs::read(root.join("sub/deep/c.bin")).unwrap(),
        vec![0xABu8; 8192]
    );
}

#[test]
fn e2e_cli_version_and_help() {
    assert!(copia().arg("--version").output().unwrap().status.success());
    assert!(copia().arg("--help").output().unwrap().status.success());
    // unknown args exit non-zero (covers clap error path)
    assert!(!copia().arg("--nope").output().unwrap().status.success());
}

#[test]
fn e2e_recursive_pull_via_ssh_localhost() {
    if !ssh_localhost_ok() {
        return;
    }
    let base = tmp("pull");
    let src = base.join("src");
    let dst = base.join("dst");
    seed_tree(&src);
    let out = copia()
        .args([
            "sync",
            "-r",
            "-j",
            "4",
            &format!("localhost:{}/", src.display()),
            &format!("{}/", dst.display()),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pull: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_tree(&dst);
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn e2e_recursive_push_via_ssh_localhost() {
    if !ssh_localhost_ok() {
        return;
    }
    let base = tmp("push");
    let src = base.join("src");
    let dst = base.join("dst");
    seed_tree(&src);
    let out = copia()
        .args([
            "sync",
            "-r",
            "-j",
            "4",
            &format!("{}/", src.display()),
            &format!("localhost:{}/", dst.display()),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "push: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_tree(&dst);
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn e2e_recursive_local_to_local() {
    let base = tmp("l2l");
    let src = base.join("src");
    let dst = base.join("dst");
    seed_tree(&src);
    let out = copia()
        .args([
            "sync",
            "-r",
            &format!("{}/", src.display()),
            &format!("{}/", dst.display()),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "l2l: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_tree(&dst);
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn e2e_single_file_local_and_ssh() {
    let base = tmp("single");
    std::fs::create_dir_all(&base).unwrap();
    let a = base.join("a");
    let b = base.join("b");
    std::fs::write(&a, b"single-file-body").unwrap();
    // local -> local single file
    assert!(copia()
        .args(["sync", a.to_str().unwrap(), b.to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());
    assert_eq!(std::fs::read(&b).unwrap(), b"single-file-body");
    // remote -> local single file (covers run_sync_remote_to_local)
    if ssh_localhost_ok() {
        let c = base.join("c");
        let ok = copia()
            .args([
                "sync",
                &format!("localhost:{}", a.display()),
                c.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            ok.status.success(),
            "ssh single: {}",
            String::from_utf8_lossy(&ok.stderr)
        );
        assert_eq!(std::fs::read(&c).unwrap(), b"single-file-body");
    }
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn e2e_signature_delta_patch_cli_roundtrip() {
    let base = tmp("sdp");
    std::fs::create_dir_all(&base).unwrap();
    let basis = base.join("basis");
    let source = base.join("source");
    let sig = base.join("sig");
    let delta = base.join("delta");
    let out = base.join("out");
    std::fs::write(
        &basis,
        b"the quick brown fox jumps over the lazy dog".repeat(50),
    )
    .unwrap();
    std::fs::write(
        &source,
        b"the quick brown cat jumps over the lazy dog".repeat(50),
    )
    .unwrap();
    assert!(copia()
        .args([
            "signature",
            basis.to_str().unwrap(),
            "-o",
            sig.to_str().unwrap()
        ])
        .output()
        .unwrap()
        .status
        .success());
    assert!(copia()
        .args([
            "delta",
            source.to_str().unwrap(),
            sig.to_str().unwrap(),
            "-o",
            delta.to_str().unwrap()
        ])
        .output()
        .unwrap()
        .status
        .success());
    assert!(copia()
        .args([
            "patch",
            basis.to_str().unwrap(),
            delta.to_str().unwrap(),
            "-o",
            out.to_str().unwrap()
        ])
        .output()
        .unwrap()
        .status
        .success());
    assert_eq!(
        std::fs::read(&out).unwrap(),
        std::fs::read(&source).unwrap(),
        "patch reconstructs source"
    );
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn e2e_empty_and_error_paths() {
    let base = tmp("err");
    std::fs::create_dir_all(base.join("empty")).unwrap();
    // empty recursive source -> Ok, no-op
    assert!(copia()
        .args([
            "sync",
            "-r",
            &format!("{}/", base.join("empty").display()),
            &format!("{}/", base.join("out").display())
        ])
        .output()
        .unwrap()
        .status
        .success());
    // nonexistent source -> error exit
    assert!(!copia()
        .args(["sync", "/no/such/path/x", base.join("y").to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn e2e_single_file_local_to_remote_ssh() {
    if !ssh_localhost_ok() {
        return;
    }
    let base = tmp("l2r");
    std::fs::create_dir_all(&base).unwrap();
    let a = base.join("a");
    let dest = base.join("remote_dest");
    std::fs::write(&a, b"push-one-file").unwrap();
    // covers run_sync_local_to_remote (single file, local -> remote)
    let out = copia()
        .args([
            "sync",
            a.to_str().unwrap(),
            &format!("localhost:{}", dest.display()),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "l2r single: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(std::fs::read(&dest).unwrap(), b"push-one-file");
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn e2e_signature_delta_patch_default_output_paths() {
    let base = tmp("defout");
    std::fs::create_dir_all(&base).unwrap();
    let basis = base.join("basis");
    let source = base.join("source");
    std::fs::write(
        &basis,
        b"content for default-output derivation test".repeat(30),
    )
    .unwrap();
    std::fs::write(
        &source,
        b"content for DEFAULT-output derivation test".repeat(30),
    )
    .unwrap();
    // No -o: signature -> basis.sig, delta -> source.delta (covers the default paths)
    assert!(copia()
        .args(["signature", basis.to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());
    assert!(base.join("basis.sig").exists(), "default .sig path");
    assert!(copia()
        .args([
            "delta",
            source.to_str().unwrap(),
            base.join("basis.sig").to_str().unwrap()
        ])
        .output()
        .unwrap()
        .status
        .success());
    assert!(base.join("source.delta").exists(), "default .delta path");
    let out = base.join("recon");
    assert!(copia()
        .args([
            "patch",
            basis.to_str().unwrap(),
            base.join("source.delta").to_str().unwrap(),
            "-o",
            out.to_str().unwrap()
        ])
        .output()
        .unwrap()
        .status
        .success());
    assert_eq!(
        std::fs::read(&out).unwrap(),
        std::fs::read(&source).unwrap()
    );
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn e2e_incremental_push_idempotent_delete_verbose() {
    if !ssh_localhost_ok() {
        return;
    }
    let base = tmp("incr-push");
    let src = base.join("src");
    seed_tree(&src);
    let rdst = base.join("rdst");
    let remote = format!("localhost:{}/", rdst.display());
    let src_arg = format!("{}/", src.display());
    assert!(copia()
        .args(["sync", "-r", &src_arg, &remote])
        .output()
        .unwrap()
        .status
        .success());
    // 2nd push, verbose → covers the run_remote skip path + verbose report
    let out = copia()
        .args(["sync", "-r", "-v", &src_arg, &remote])
        .output()
        .unwrap();
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && (log.contains("up to date") || log.contains("0 to transfer")),
        "push must be idempotent: {log}"
    );
    // push --delete removes a remote file no longer in source
    std::fs::remove_file(src.join("a.txt")).unwrap();
    assert!(copia()
        .args(["sync", "-r", "--delete", &src_arg, &remote])
        .output()
        .unwrap()
        .status
        .success());
    assert!(
        !rdst.join("a.txt").exists(),
        "push --delete must remove the remote stale file"
    );
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn e2e_incremental_pull_delete() {
    if !ssh_localhost_ok() {
        return;
    }
    let base = tmp("incr-pull");
    let rsrc = base.join("rsrc");
    seed_tree(&rsrc);
    let local = base.join("ldst");
    let rsrc_arg = format!("localhost:{}/", rsrc.display());
    let local_arg = format!("{}/", local.display());
    assert!(copia()
        .args(["sync", "-r", &rsrc_arg, &local_arg])
        .output()
        .unwrap()
        .status
        .success());
    std::fs::remove_file(rsrc.join("a.txt")).unwrap();
    assert!(copia()
        .args(["sync", "-r", "--delete", &rsrc_arg, &local_arg])
        .output()
        .unwrap()
        .status
        .success());
    assert!(
        !local.join("a.txt").exists(),
        "pull --delete must remove the local stale file"
    );
    std::fs::remove_dir_all(&base).ok();
}

#[test]
#[cfg(unix)]
fn e2e_pull_fifo_omission_vetoes_delete() {
    if !ssh_localhost_ok() {
        return;
    }
    let base = tmp("pull-omit");
    let rsrc = base.join("rsrc");
    seed_tree(&rsrc);
    let local = base.join("ldst");
    let rsrc_arg = format!("localhost:{}/", rsrc.display());
    let local_arg = format!("{}/", local.display());
    assert!(copia()
        .args(["sync", "-r", &rsrc_arg, &local_arg])
        .output()
        .unwrap()
        .status
        .success());
    std::fs::remove_file(rsrc.join("a.txt")).unwrap();
    let made = Command::new("mkfifo")
        .arg(rsrc.join("pipe"))
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(made, "mkfifo must succeed");
    let out = copia()
        .args(["sync", "-r", "--delete", &rsrc_arg, &local_arg])
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "pull with remote FIFO omission must exit non-zero"
    );
    assert!(
        local.join("a.txt").exists(),
        "remote FIFO omission must veto pull --delete"
    );
    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn e2e_recursive_remote_to_remote_rejected() {
    // Reaches the reject branch before any SSH — safe offline.
    let out = copia()
        .args(["sync", "-r", "h1:/a", "h2:/b"])
        .env("PATH", "/nonexistent-copia-path")
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "recursive remote->remote must be rejected"
    );
}
