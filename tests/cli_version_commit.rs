//! Verification tests for issue #74: `copia --version` embeds the git commit SHA.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "../build_support/git_sha.rs"]
mod git_sha;

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

fn run_isolated_git(dir: &Path, args: &[&str]) {
    let mut cmd = Command::new("git");
    cmd.args(args)
        .current_dir(dir)
        .env("GIT_AUTHOR_NAME", "test")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "test")
        .env("GIT_COMMITTER_EMAIL", "test@example.com");
    for var in git_sha::GIT_ENV_VARS {
        cmd.env_remove(var);
    }
    let st = cmd.status().expect("run git");
    assert!(st.success(), "git {args:?} failed");
}

#[test]
fn normalize_sha_accepts_7_to_64_hex_and_lowercases() {
    assert_eq!(
        git_sha::normalize_sha("b80bdcc"),
        Some("b80bdcc".to_string())
    );
    assert_eq!(
        git_sha::normalize_sha("  B80BDCC51D31E70F8E3C8F6BE8B2C1BBA1003875\n"),
        Some("b80bdcc51d31e70f8e3c8f6be8b2c1bba1003875".to_string())
    );
    let sha256 = "a".repeat(64);
    assert_eq!(git_sha::normalize_sha(&sha256.to_uppercase()), Some(sha256));
}

#[test]
fn normalize_sha_rejects_short_overlong_and_non_hex() {
    assert_eq!(git_sha::normalize_sha(""), None);
    assert_eq!(git_sha::normalize_sha("   "), None);
    assert_eq!(git_sha::normalize_sha("123456"), None);
    assert_eq!(git_sha::normalize_sha(&"a".repeat(65)), None);
    assert_eq!(git_sha::normalize_sha("unknown"), None);
    assert_eq!(git_sha::normalize_sha("v0.3.0+no-git"), None);
    assert_eq!(git_sha::normalize_sha("b80bdcg"), None);
}

#[test]
fn parse_cargo_vcs_info_extracts_sha1_and_falls_through_to_sha256() {
    let sha1 = r#"{"git":{"sha1":"b80bdcc51d31e70f8e3c8f6be8b2c1bba1003875"},"path_in_vcs":""}"#;
    assert_eq!(
        git_sha::parse_cargo_vcs_info(sha1),
        Some("b80bdcc51d31e70f8e3c8f6be8b2c1bba1003875".to_string())
    );
    let sha256_val = "0123456789abcdef".repeat(4);
    let sha256_json = format!(r#"{{"git":{{"sha256":"{sha256_val}"}}}}"#);
    assert_eq!(
        git_sha::parse_cargo_vcs_info(&sha256_json),
        Some(sha256_val.clone())
    );

    // Malformed/null "sha1" must fall through to "sha256" rather than aborting.
    let fallthrough = format!(r#"{{"git":{{"sha1":null,"sha256":"{sha256_val}"}}}}"#);
    assert_eq!(
        git_sha::parse_cargo_vcs_info(&fallthrough),
        Some(sha256_val)
    );

    assert_eq!(
        git_sha::parse_cargo_vcs_info(r#"{"git":{"sha1":"not-hex"}}"#),
        None
    );
    assert_eq!(git_sha::parse_cargo_vcs_info("{}"), None);
}

#[test]
fn resolve_git_sha_respects_priority_and_ignores_generic_or_foreign_env() {
    let env_all = HashMap::from([
        ("COPIA_GIT_COMMIT", "1111111"),
        ("COPIA_GIT_SHA", "2222222"),
        ("GIT_SHA", "5555555"),
        ("GITHUB_SHA", "6666666"),
        ("GITHUB_REPOSITORY", "paiml/copia"),
    ]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_all.get(k).map(|s| (*s).to_string()),
            || Some("3333333".to_string()),
            || Some("4444444".to_string()),
        ),
        Ok("1111111".to_string())
    );

    let env_copia_sha = HashMap::from([("COPIA_GIT_SHA", "2222222")]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_copia_sha.get(k).map(|s| (*s).to_string()),
            || Some("3333333".to_string()),
            || Some("4444444".to_string()),
        ),
        Ok("2222222".to_string())
    );

    // Local repo HEAD beats .cargo_vcs_info.json and ambient CI env.
    let env_ci = HashMap::from([
        ("GIT_SHA", "5555555"),
        ("GIT_COMMIT", "7777777"),
        ("GITHUB_SHA", "6666666"),
        ("GITHUB_REPOSITORY", "paiml/copia"),
    ]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_ci.get(k).map(|s| (*s).to_string()),
            || Some("3333333".to_string()),
            || Some("4444444".to_string()),
        ),
        Ok("3333333".to_string())
    );

    // .cargo_vcs_info.json beats GITHUB_SHA in tarball installs.
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_ci.get(k).map(|s| (*s).to_string()),
            || None,
            || Some("4444444".to_string()),
        ),
        Ok("4444444".to_string())
    );

    // Generic GIT_SHA / GIT_COMMIT alone are ignored (never stamp foreign builds).
    let env_generic_only = HashMap::from([("GIT_SHA", "5555555"), ("GIT_COMMIT", "7777777")]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_generic_only.get(k).map(|s| (*s).to_string()),
            || None,
            || None,
        ),
        Ok("unknown".to_string())
    );

    // GITHUB_SHA is accepted ONLY when GITHUB_REPOSITORY == paiml/copia.
    let env_copia_ci = HashMap::from([
        ("GITHUB_SHA", "6666666"),
        ("GITHUB_REPOSITORY", "paiml/copia"),
    ]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_copia_ci.get(k).map(|s| (*s).to_string()),
            || None,
            || None,
        ),
        Ok("6666666".to_string())
    );

    let env_foreign_ci = HashMap::from([
        ("GITHUB_SHA", "6666666"),
        ("GITHUB_REPOSITORY", "other-org/unrelated-project"),
    ]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_foreign_ci.get(k).map(|s| (*s).to_string()),
            || None,
            || None,
        ),
        Ok("unknown".to_string())
    );
}

#[test]
fn resolve_git_sha_skips_invalid_env_values_and_enforces_require_commit() {
    let env = HashMap::from([
        ("COPIA_GIT_COMMIT", "not-a-sha"),
        ("COPIA_GIT_SHA", "ABCDEF9"),
    ]);
    assert_eq!(
        git_sha::resolve_git_sha(|k| env.get(k).map(|s| (*s).to_string()), || None, || None),
        Ok("abcdef9".to_string())
    );

    let req = HashMap::from([("COPIA_REQUIRE_COMMIT", "1")]);
    let err = git_sha::resolve_git_sha(|k| req.get(k).map(|s| (*s).to_string()), || None, || None)
        .expect_err("COPIA_REQUIRE_COMMIT=1 must fail closed when no commit is available");
    assert!(
        err.contains("COPIA_REQUIRE_COMMIT=1"),
        "unexpected err: {err}"
    );
}

#[test]
fn git_head_sha_refuses_enclosing_parent_repo_and_reads_vcs_info() {
    let dir = tempfile::tempdir().expect("tempdir");
    run_isolated_git(dir.path(), &["init", "-q"]);
    std::fs::write(dir.path().join("README.md"), "root\n").expect("write");
    run_isolated_git(dir.path(), &["add", "README.md"]);
    run_isolated_git(dir.path(), &["commit", "-q", "-m", "initial"]);

    // Root directory resolves its own commit (40-char SHA-1 or 64-char SHA-256).
    let root_sha = git_sha::git_head_sha(dir.path()).expect("root repo has HEAD");
    assert!(
        root_sha.len() == 40 || root_sha.len() == 64,
        "unexpected git commit hash length: {root_sha}"
    );

    // Nested subdirectory MUST NOT inherit parent HEAD.
    let nested = dir.path().join("vendor").join("copia-unpacked");
    std::fs::create_dir_all(&nested).expect("mkdir nested");
    assert_eq!(
        git_sha::git_head_sha(&nested),
        None,
        "non-root subdirectory must not inherit parent repository SHA"
    );
    assert!(
        git_sha::collect_rerun_paths(&nested).is_empty(),
        "non-root subdirectory without .cargo_vcs_info.json must emit no parent git rerun paths"
    );

    // Adding .cargo_vcs_info.json in the nested dir provides exact crate provenance.
    let vcs_sha = "deadbeefcafebabe0123456789abcdef01234567";
    std::fs::write(
        nested.join(".cargo_vcs_info.json"),
        format!(r#"{{"git":{{"sha1":"{vcs_sha}"}}}}"#),
    )
    .expect("write vcs info");
    assert_eq!(
        git_sha::read_cargo_vcs_info(&nested),
        Some(vcs_sha.to_string())
    );
    assert!(
        git_sha::collect_rerun_paths(&nested)
            .iter()
            .any(|p| p.ends_with(".cargo_vcs_info.json")),
        "rerun paths must watch .cargo_vcs_info.json when present"
    );
}

#[test]
fn git_head_sha_ignores_inherited_git_dir_env_in_subprocess() {
    if let Ok(target) = std::env::var("COPIA_TEST_GIT_DIR_TARGET") {
        assert!(
            std::env::var_os("GIT_DIR").is_some(),
            "child test must run with GIT_DIR inherited"
        );
        assert_eq!(
            git_sha::git_head_sha(Path::new(&target)),
            None,
            "git_head_sha must ignore inherited GIT_DIR for non-git manifest dir"
        );
        return;
    }

    let parent = tempfile::tempdir().expect("parent tempdir");
    run_isolated_git(parent.path(), &["init", "-q"]);
    std::fs::write(parent.path().join("a.txt"), "1\n").expect("write");
    run_isolated_git(parent.path(), &["add", "a.txt"]);
    run_isolated_git(parent.path(), &["commit", "-q", "-m", "c1"]);

    let standalone = tempfile::tempdir().expect("standalone non-git tempdir");
    // Prove raw `git --show-toplevel` WITH `GIT_DIR=<parent>/.git` is fooled
    // into succeeding on `standalone`, confirming the hazard is real.
    let poisoned = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .current_dir(standalone.path())
        .env("GIT_DIR", parent.path().join(".git"))
        .env_remove("GIT_WORK_TREE")
        .output()
        .expect("run poisoned git");
    assert!(
        poisoned.status.success(),
        "expected poisoned GIT_DIR probe to succeed to prove test validity"
    );

    // Spawn a child copy of this test carrying `GIT_DIR=<parent>/.git` in its
    // real process environment and prove `git_head_sha` strips it and returns None.
    let child = Command::new(std::env::current_exe().expect("test exe"))
        .args([
            "--exact",
            "git_head_sha_ignores_inherited_git_dir_env_in_subprocess",
        ])
        .env("COPIA_TEST_GIT_DIR_TARGET", standalone.path())
        .env("GIT_DIR", parent.path().join(".git"))
        .env_remove("GIT_WORK_TREE")
        .output()
        .expect("spawn child test");
    assert!(
        child.status.success(),
        "child test with inherited GIT_DIR failed:\n{}\n{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr),
    );
}

#[test]
fn collect_rerun_paths_covers_packed_refs_and_detached_head() {
    let dir = tempfile::tempdir().expect("tempdir");
    run_isolated_git(dir.path(), &["init", "-q"]);
    run_isolated_git(dir.path(), &["checkout", "-q", "-b", "feat/packed-branch"]);
    std::fs::write(dir.path().join("a.txt"), "1\n").expect("write");
    run_isolated_git(dir.path(), &["add", "a.txt"]);
    run_isolated_git(dir.path(), &["commit", "-q", "-m", "c1"]);
    run_isolated_git(dir.path(), &["pack-refs", "--all", "--prune"]);

    // After pack-refs --all --prune, the loose ref file does NOT exist.
    let loose_ref = dir.path().join(".git/refs/heads/feat/packed-branch");
    assert!(
        !loose_ref.exists(),
        "expected loose ref to be pruned by pack-refs"
    );

    let paths = git_sha::collect_rerun_paths(dir.path());
    assert!(
        paths
            .iter()
            .any(|p| p.ends_with("HEAD") && !p.to_string_lossy().contains("logs")),
        "must watch HEAD: {paths:?}"
    );
    assert!(
        paths.iter().any(|p| p.ends_with("packed-refs")),
        "must watch packed-refs: {paths:?}"
    );
    assert!(
        paths.iter().any(|p| p.ends_with("logs/HEAD")),
        "must watch logs/HEAD: {paths:?}"
    );
    assert!(
        paths
            .iter()
            .any(|p| p.ends_with("refs/heads") || p.ends_with("refs/heads/feat")),
        "must watch existing ancestor dir of packed ref so new loose ref triggers rerun: {paths:?}"
    );
    assert!(
        paths.iter().all(|p| p.exists()),
        "every emitted rerun-if-changed path must exist to avoid perpetual rebuilds: {paths:?}"
    );

    // Detached HEAD (e.g. tag checkout in CI release builds): HEAD contains raw SHA, no symbolic ref.
    run_isolated_git(dir.path(), &["checkout", "-q", "--detach", "HEAD"]);
    let detached_paths = git_sha::collect_rerun_paths(dir.path());
    assert!(
        detached_paths
            .iter()
            .any(|p| p.ends_with("HEAD") && !p.to_string_lossy().contains("logs")),
        "detached HEAD must watch HEAD: {detached_paths:?}"
    );
    assert!(
        detached_paths.iter().all(|p| p.exists()),
        "every detached-HEAD rerun path must exist: {detached_paths:?}"
    );
}

#[test]
fn build_rs_enforces_require_commit_and_emits_expected_directives() {
    let dir = tempfile::tempdir().expect("tempdir");
    let build_bin = dir.path().join("copia_build_script");
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));

    let non_git = dir.path().join("non_git_pkg");
    std::fs::create_dir_all(&non_git).expect("mkdir non_git");

    let compile = Command::new("rustc")
        .args(["--edition", "2021"])
        .env("CARGO_MANIFEST_DIR", &non_git)
        .arg(manifest_dir.join("build.rs"))
        .arg("-o")
        .arg(&build_bin)
        .output()
        .expect("compile build.rs with rustc");
    assert!(
        compile.status.success(),
        "rustc failed to compile build.rs:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run_build = |extra_env: &[(&str, &str)]| {
        let mut cmd = Command::new(&build_bin);
        cmd.env("CARGO_MANIFEST_DIR", &non_git);
        for var in [
            "COPIA_GIT_COMMIT",
            "COPIA_GIT_SHA",
            "GIT_SHA",
            "GIT_COMMIT",
            "GITHUB_SHA",
            "GITHUB_REPOSITORY",
            "COPIA_REQUIRE_COMMIT",
        ] {
            cmd.env_remove(var);
        }
        for var in git_sha::GIT_ENV_VARS {
            cmd.env_remove(var);
        }
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.output().expect("execute compiled build.rs")
    };

    // 1. COPIA_REQUIRE_COMMIT=1 with no commit source exits non-zero (fail closed).
    let fail = run_build(&[("COPIA_REQUIRE_COMMIT", "1")]);
    assert_eq!(
        fail.status.code(),
        Some(1),
        "build.rs must exit 1 when COPIA_REQUIRE_COMMIT=1 and no commit is available"
    );
    let fail_err = String::from_utf8_lossy(&fail.stderr);
    assert!(
        fail_err.contains("COPIA_REQUIRE_COMMIT=1"),
        "expected COPIA_REQUIRE_COMMIT=1 diagnostic in stderr, got: {fail_err}"
    );

    // 2. Without COPIA_REQUIRE_COMMIT, bare non-git copy emits unknown.
    let fallback = run_build(&[]);
    assert!(
        fallback.status.success(),
        "bare non-git build.rs must succeed"
    );
    let fallback_out = String::from_utf8_lossy(&fallback.stdout);
    assert!(
        fallback_out.contains("cargo:rustc-env=COPIA_BUILD_GIT_SHA=unknown\n"),
        "expected unknown fallback in stdout:\n{fallback_out}"
    );

    // 3. COPIA_GIT_COMMIT override reaches COPIA_BUILD_GIT_SHA normalized lowercase.
    let overridden = run_build(&[("COPIA_GIT_COMMIT", "ABCDEF123456")]);
    assert!(
        overridden.status.success(),
        "COPIA_GIT_COMMIT build.rs must succeed"
    );
    let overridden_out = String::from_utf8_lossy(&overridden.stdout);
    assert!(
        overridden_out.contains("cargo:rustc-env=COPIA_BUILD_GIT_SHA=abcdef123456\n"),
        "expected normalized override in stdout:\n{overridden_out}"
    );
}

#[cfg(feature = "cli")]
#[test]
fn cli_version_embeds_independent_head_commit_sha() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));

    // Compute expected SHA independently of build.rs's COPIA_BUILD_GIT_SHA
    // output (never reading COPIA_BUILD_GIT_SHA from the test environment!).
    let independent_expected = std::env::var("COPIA_GIT_COMMIT")
        .ok()
        .or_else(|| std::env::var("COPIA_GIT_SHA").ok())
        .and_then(|v| git_sha::normalize_sha(&v))
        .or_else(|| {
            if git_sha::is_manifest_git_root(manifest_dir) {
                let mut cmd = Command::new("git");
                cmd.args(["rev-parse", "HEAD"]).current_dir(manifest_dir);
                for var in git_sha::GIT_ENV_VARS {
                    cmd.env_remove(var);
                }
                let out = cmd.output().expect("run git rev-parse HEAD directly");
                assert!(out.status.success(), "git rev-parse HEAD failed");
                let sha = String::from_utf8(out.stdout)
                    .expect("utf8 git SHA")
                    .trim()
                    .to_ascii_lowercase();
                assert!(
                    sha.len() == 40 || sha.len() == 64,
                    "unexpected git HEAD sha: {sha}"
                );
                Some(sha)
            } else {
                git_sha::read_cargo_vcs_info(manifest_dir).or_else(|| {
                    let is_copia_ci = std::env::var("GITHUB_REPOSITORY")
                        .ok()
                        .is_some_and(|r| r.trim().eq_ignore_ascii_case("paiml/copia"));
                    if is_copia_ci {
                        std::env::var("GITHUB_SHA")
                            .ok()
                            .and_then(|v| git_sha::normalize_sha(&v))
                    } else {
                        None
                    }
                })
            }
        });

    for flag in ["--version", "-V"] {
        let out = Command::new(env!("CARGO_BIN_EXE_copia"))
            .arg(flag)
            .output()
            .expect("invoke copia binary");
        assert!(
            out.status.success(),
            "copia {flag} exited non-zero: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
        let expected_sha = independent_expected.as_deref().unwrap_or("unknown");
        let expected_line = format!(
            "copia {} (commit: {expected_sha})",
            env!("CARGO_PKG_VERSION")
        );
        assert_eq!(
            stdout.trim(),
            expected_line,
            "copia {flag} must report package version and independently resolved commit SHA"
        );
        if let Some(ref real_sha) = independent_expected {
            let short7 = &real_sha[..7];
            assert!(
                stdout.contains(short7) && !stdout.contains("unknown"),
                "copia {flag} must contain 7-char prefix {short7}: {stdout}"
            );
        }
    }
}
