//! The one funnel for every remote-shell spawn copia makes.
//!
//! Each remote operation (hub, single-file sync, directory transfer, metadata
//! listing, remote delete) starts the same program with `host` as its first
//! argument. They all build that command here, so the program can be swapped
//! with `COPIA_REMOTE_SHELL` (default `ssh`). A test can then point it at a
//! small shim script instead of a real sshd. An empty value is treated as
//! unset. The value is a single program name or path, with no argument
//! splitting: a value with spaces is looked up as one program name and fails
//! with the OS error.

use std::process::Command;

/// Environment variable naming the program that stands in for `ssh`.
pub const REMOTE_SHELL_ENV: &str = "COPIA_REMOTE_SHELL";

/// Start the remote shell for `host`, with `options` placed before the host
/// (for example `-T`). The caller appends the remote arguments: the command
/// line `ssh` would receive is `[options..] host [args..]`, unchanged.
/// An empty `COPIA_REMOTE_SHELL` counts as unset.
pub fn remote_exec(options: &[&str], host: &str) -> Command {
    let program = std::env::var_os(REMOTE_SHELL_ENV)
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "ssh".into());
    let mut cmd = Command::new(program);
    cmd.args(options).arg(host);
    cmd
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// The variable is process-global; the tests that touch it hold this lock.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn argv(cmd: &Command) -> Vec<String> {
        cmd.get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn unset_variable_builds_an_ssh_command() {
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::remove_var(REMOTE_SHELL_ENV);
        let cmd = remote_exec(&["-T"], "example-host");
        assert_eq!(cmd.get_program(), "ssh");
        assert_eq!(argv(&cmd), vec!["-T", "example-host"]);
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn empty_variable_builds_an_ssh_command() {
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::set_var(REMOTE_SHELL_ENV, "");
        let cmd = remote_exec(&["-T"], "example-host");
        std::env::remove_var(REMOTE_SHELL_ENV);
        assert_eq!(cmd.get_program(), "ssh");
        assert_eq!(argv(&cmd), vec!["-T", "example-host"]);
    }

    #[test]
    #[cfg(unix)]
    #[allow(clippy::disallowed_methods)]
    fn configured_shim_receives_host_and_command() {
        use std::os::unix::fs::PermissionsExt;
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("argv.log");
        let shim = dir.path().join("shim.sh");
        // Two lines: record argv, then run the command locally (drop the host).
        let body = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nexec sh -c \"$2\"\n",
            log.display()
        );
        std::fs::write(&shim, body).unwrap();
        std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();

        std::env::set_var(REMOTE_SHELL_ENV, &shim);
        let out = remote_exec(&[], "example-host")
            .arg("printf shim-ran")
            .output();
        std::env::remove_var(REMOTE_SHELL_ENV);

        let out = out.unwrap();
        assert!(out.status.success());
        assert_eq!(out.stdout, b"shim-ran");
        assert_eq!(
            std::fs::read_to_string(&log).unwrap(),
            "example-host\nprintf shim-ran\n"
        );
    }
}
