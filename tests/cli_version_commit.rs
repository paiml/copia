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
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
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
    let ok_clean = |sha: &str| {
        Ok(git_sha::ResolvedSha {
            sha: sha.to_string(),
            warnings: Vec::new(),
        })
    };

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
        ok_clean("1111111")
    );

    let env_copia_sha = HashMap::from([("COPIA_GIT_SHA", "2222222")]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_copia_sha.get(k).map(|s| (*s).to_string()),
            || Some("3333333".to_string()),
            || Some("4444444".to_string()),
        ),
        ok_clean("2222222")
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
        ok_clean("3333333")
    );

    // .cargo_vcs_info.json beats GITHUB_SHA in tarball installs.
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_ci.get(k).map(|s| (*s).to_string()),
            || None,
            || Some("4444444".to_string()),
        ),
        ok_clean("4444444")
    );

    // Generic GIT_SHA / GIT_COMMIT alone are ignored (never stamp foreign builds).
    let env_generic_only = HashMap::from([("GIT_SHA", "5555555"), ("GIT_COMMIT", "7777777")]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_generic_only.get(k).map(|s| (*s).to_string()),
            || None,
            || None,
        ),
        ok_clean("unknown")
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
        ok_clean("6666666")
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
        ok_clean("unknown")
    );
}

#[test]
fn resolve_git_sha_warns_on_invalid_override_and_enforces_require_commit() {
    let env = HashMap::from([
        ("COPIA_GIT_COMMIT", "not-a-sha"),
        ("COPIA_GIT_SHA", "ABCDEF9"),
    ]);
    let resolved =
        git_sha::resolve_git_sha(|k| env.get(k).map(|s| (*s).to_string()), || None, || None)
            .expect("valid COPIA_GIT_SHA fallback");
    assert_eq!(resolved.sha, "abcdef9");
    assert!(
        resolved
            .warnings
            .iter()
            .any(|w| w.contains("COPIA_GIT_COMMIT")),
        "malformed COPIA_GIT_COMMIT must emit a warning: {:?}",
        resolved.warnings
    );

    let req = HashMap::from([("COPIA_REQUIRE_COMMIT", "1")]);
    let err = git_sha::resolve_git_sha(|k| req.get(k).map(|s| (*s).to_string()), || None, || None)
        .expect_err("COPIA_REQUIRE_COMMIT=1 must fail closed when no commit is available");
    assert!(
        err.contains("COPIA_REQUIRE_COMMIT=1"),
        "unexpected err: {err}"
    );

    // Tagged paiml/copia GitHub Actions releases automatically fail closed without a commit.
    let tag_ref = HashMap::from([
        ("GITHUB_REPOSITORY", "paiml/copia"),
        ("GITHUB_REF", "refs/tags/v0.3.0"),
    ]);
    assert!(
        git_sha::resolve_git_sha(
            |k| tag_ref.get(k).map(|s| (*s).to_string()),
            || None,
            || None
        )
        .is_err(),
        "paiml/copia refs/tags/* build must fail closed when no commit is available"
    );

    let tag_type = HashMap::from([
        ("GITHUB_REPOSITORY", "paiml/copia"),
        ("GITHUB_REF_TYPE", "tag"),
    ]);
    assert!(
        git_sha::resolve_git_sha(
            |k| tag_type.get(k).map(|s| (*s).to_string()),
            || None,
            || None
        )
        .is_err(),
        "paiml/copia GITHUB_REF_TYPE=tag build must fail closed when no commit is available"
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
        let foreign_sha =
            std::env::var("COPIA_TEST_FOREIGN_SHA").expect("COPIA_TEST_FOREIGN_SHA in child");
        let target_path = Path::new(&target);
        assert!(
            std::env::var_os("GIT_DIR").is_some(),
            "child test must run with GIT_DIR inherited"
        );
        // Without clearing GIT_DIR, raw `git rev-parse HEAD` inside `target`
        // is hijacked by the inherited GIT_DIR and returns the foreign commit.
        let unguarded = Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(target_path)
            .output()
            .expect("run unguarded git rev-parse HEAD");
        assert!(
            unguarded.status.success(),
            "unguarded git must be hijacked by inherited GIT_DIR"
        );
        assert_eq!(
            String::from_utf8_lossy(&unguarded.stdout).trim(),
            foreign_sha,
            "unguarded git must resolve foreign repo HEAD via inherited GIT_DIR"
        );
        // With `git_sha::git_head_sha`, GIT_DIR is stripped so `target` resolves its own HEAD.
        let expected_target = std::env::var("COPIA_TEST_TARGET_SHA").ok();
        assert_eq!(
            git_sha::git_head_sha(target_path),
            expected_target,
            "git_head_sha must strip inherited GIT_DIR and resolve target repo directly"
        );
        return;
    }

    let foreign = tempfile::tempdir().expect("foreign tempdir");
    run_isolated_git(foreign.path(), &["init", "-q"]);
    std::fs::write(foreign.path().join("f.txt"), "foreign\n").expect("write");
    run_isolated_git(foreign.path(), &["add", "f.txt"]);
    run_isolated_git(foreign.path(), &["commit", "-q", "-m", "foreign"]);
    let foreign_sha = git_sha::git_head_sha(foreign.path()).expect("foreign HEAD");

    let target = tempfile::tempdir().expect("target tempdir");
    run_isolated_git(target.path(), &["init", "-q"]);
    std::fs::write(target.path().join("t.txt"), "target\n").expect("write");
    run_isolated_git(target.path(), &["add", "t.txt"]);
    run_isolated_git(target.path(), &["commit", "-q", "-m", "target"]);
    let target_sha = git_sha::git_head_sha(target.path()).expect("target HEAD");
    assert_ne!(foreign_sha, target_sha);

    // Spawn a child copy of this test carrying `GIT_DIR=<foreign>/.git` in its
    // real process environment: raw `git` returns `foreign_sha`, while
    // `git_head_sha` clears `GIT_DIR` and returns `target_sha`.
    let child = Command::new(std::env::current_exe().expect("test exe"))
        .args([
            "--exact",
            "git_head_sha_ignores_inherited_git_dir_env_in_subprocess",
        ])
        .env("COPIA_TEST_GIT_DIR_TARGET", target.path())
        .env("COPIA_TEST_FOREIGN_SHA", &foreign_sha)
        .env("COPIA_TEST_TARGET_SHA", &target_sha)
        .env("GIT_DIR", foreign.path().join(".git"))
        .env_remove("GIT_WORK_TREE")
        .output()
        .expect("spawn child test");
    let child_stdout = String::from_utf8_lossy(&child.stdout);
    let child_stderr = String::from_utf8_lossy(&child.stderr);
    assert!(
        child.status.success(),
        "child test with inherited GIT_DIR failed:\n{child_stdout}\n{child_stderr}"
    );
    assert!(
        child_stdout.contains("1 passed"),
        "expected child harness to execute 1 test, got:\n{child_stdout}"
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

    // Reftable backend support: when `.git/reftable/tables.list` exists, watch it.
    let reftable_dir = dir.path().join(".git/reftable");
    std::fs::create_dir_all(&reftable_dir).expect("mkdir reftable");
    std::fs::write(reftable_dir.join("tables.list"), "0x0-0x1.ref\n").expect("write tables.list");
    let reftable_paths = git_sha::collect_rerun_paths(dir.path());
    assert!(
        reftable_paths
            .iter()
            .any(|p| p.ends_with("reftable/tables.list")),
        "reftable repo must watch reftable/tables.list: {reftable_paths:?}"
    );
}

fn run_compiled_build_script(
    build_bin: &Path,
    non_git: &Path,
    extra_env: &[(&str, &str)],
) -> std::process::Output {
    let mut cmd = Command::new(build_bin);
    cmd.env("CARGO_MANIFEST_DIR", non_git);
    for var in [
        "COPIA_GIT_COMMIT",
        "COPIA_GIT_SHA",
        "GIT_SHA",
        "GIT_COMMIT",
        "GITHUB_SHA",
        "GITHUB_REPOSITORY",
        "GITHUB_REF",
        "GITHUB_REF_TYPE",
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

    // 1. COPIA_REQUIRE_COMMIT=1 with no commit source exits non-zero (fail closed).
    let fail = run_compiled_build_script(&build_bin, &non_git, &[("COPIA_REQUIRE_COMMIT", "1")]);
    assert_eq!(
        fail.status.code(),
        Some(1),
        "build.rs must exit 1 when COPIA_REQUIRE_COMMIT=1 and no commit is available"
    );
    assert!(
        String::from_utf8_lossy(&fail.stderr).contains("COPIA_REQUIRE_COMMIT=1"),
        "expected COPIA_REQUIRE_COMMIT=1 diagnostic in stderr"
    );

    // 2. Tagged paiml/copia release CI build also fails closed when no commit is available.
    let tag_fail = run_compiled_build_script(
        &build_bin,
        &non_git,
        &[
            ("GITHUB_REPOSITORY", "paiml/copia"),
            ("GITHUB_REF", "refs/tags/v0.3.0"),
        ],
    );
    assert_eq!(
        tag_fail.status.code(),
        Some(1),
        "build.rs must exit 1 on paiml/copia tag release when no commit is available"
    );

    // 3. Without COPIA_REQUIRE_COMMIT, bare non-git copy emits unknown and all env rerun directives.
    let fallback = run_compiled_build_script(&build_bin, &non_git, &[]);
    assert!(
        fallback.status.success(),
        "bare non-git build.rs must succeed"
    );
    let fallback_out = String::from_utf8_lossy(&fallback.stdout);
    assert!(
        fallback_out.contains("cargo:rustc-env=COPIA_BUILD_GIT_SHA=unknown\n"),
        "expected unknown fallback in stdout:\n{fallback_out}"
    );
    for var in [
        "COPIA_GIT_COMMIT",
        "COPIA_GIT_SHA",
        "GITHUB_SHA",
        "GITHUB_REPOSITORY",
        "GITHUB_REF",
        "GITHUB_REF_TYPE",
        "COPIA_REQUIRE_COMMIT",
    ] {
        let expected_line = format!("cargo:rerun-if-env-changed={var}\n");
        assert!(
            fallback_out.contains(&expected_line),
            "missing {expected_line:?} in stdout:\n{fallback_out}"
        );
    }

    // 4. Malformed COPIA_GIT_COMMIT emits cargo:warning= and falls back to valid COPIA_GIT_SHA.
    let warned = run_compiled_build_script(
        &build_bin,
        &non_git,
        &[
            ("COPIA_GIT_COMMIT", "not-a-valid-sha"),
            ("COPIA_GIT_SHA", "ABCDEF123456"),
        ],
    );
    assert!(warned.status.success(), "fallback build.rs must succeed");
    let warned_out = String::from_utf8_lossy(&warned.stdout);
    assert!(
        warned_out.contains("cargo:warning=") && warned_out.contains("COPIA_GIT_COMMIT"),
        "expected cargo:warning for malformed COPIA_GIT_COMMIT:\n{warned_out}"
    );
    assert!(
        warned_out.contains("cargo:rustc-env=COPIA_BUILD_GIT_SHA=abcdef123456\n"),
        "expected normalized fallback SHA in stdout:\n{warned_out}"
    );

    // 5. Adding .cargo_vcs_info.json emits cargo:rerun-if-changed and embeds its SHA.
    let vcs_sha = "0123456789abcdef0123456789abcdef01234567";
    let vcs_path = non_git.join(".cargo_vcs_info.json");
    std::fs::write(&vcs_path, format!(r#"{{"git":{{"sha1":"{vcs_sha}"}}}}"#))
        .expect("write vcs info");
    let from_vcs = run_compiled_build_script(&build_bin, &non_git, &[]);
    assert!(from_vcs.status.success(), "vcs info build.rs must succeed");
    let from_vcs_out = String::from_utf8_lossy(&from_vcs.stdout);
    assert!(
        from_vcs_out.contains(&format!("cargo:rerun-if-changed={}\n", vcs_path.display())),
        "expected rerun-if-changed for .cargo_vcs_info.json:\n{from_vcs_out}"
    );
    assert!(
        from_vcs_out.contains(&format!("cargo:rustc-env=COPIA_BUILD_GIT_SHA={vcs_sha}\n")),
        "expected vcs SHA in stdout:\n{from_vcs_out}"
    );
}

#[cfg(feature = "cli")]
fn independent_hex_sha(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if (7..=64).contains(&trimmed.len()) && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(trimmed.to_ascii_lowercase())
    } else {
        None
    }
}

#[cfg(feature = "cli")]
#[test]
fn cli_version_embeds_independent_head_commit_sha() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));

    // Compute the expected SHA without calling ANY `build_support::git_sha`
    // helper or reading `COPIA_BUILD_GIT_SHA`, so a shared helper bug cannot
    // mask a failure on both sides.
    let override_sha = std::env::var("COPIA_GIT_COMMIT")
        .ok()
        .and_then(|v| independent_hex_sha(&v))
        .or_else(|| {
            std::env::var("COPIA_GIT_SHA")
                .ok()
                .and_then(|v| independent_hex_sha(&v))
        });

    let independent_expected = override_sha.or_else(|| {
        if manifest_dir.join(".git").exists() {
            // Inside a git checkout (`.git` dir or worktree file), HEAD MUST resolve
            // to a real commit SHA — never silently accept `"unknown"`.
            let mut cmd = Command::new("git");
            cmd.args(["rev-parse", "HEAD"]).current_dir(manifest_dir);
            for var in [
                "GIT_DIR",
                "GIT_WORK_TREE",
                "GIT_INDEX_FILE",
                "GIT_COMMON_DIR",
                "GIT_OBJECT_DIRECTORY",
                "GIT_ALTERNATE_OBJECT_DIRECTORIES",
            ] {
                cmd.env_remove(var);
            }
            let out = cmd.output().expect("run git rev-parse HEAD directly");
            assert!(out.status.success(), "git rev-parse HEAD failed");
            let sha = String::from_utf8(out.stdout)
                .expect("utf8 git SHA")
                .trim()
                .to_ascii_lowercase();
            assert!(
                (sha.len() == 40 || sha.len() == 64) && sha.bytes().all(|b| b.is_ascii_hexdigit()),
                "unexpected git HEAD sha: {sha}"
            );
            Some(sha)
        } else {
            // Non-git source checkout (e.g. extracted crates.io tarball): parse
            // `.cargo_vcs_info.json` independently or fall back to paiml/copia CI SHA.
            std::fs::read_to_string(manifest_dir.join(".cargo_vcs_info.json"))
                .ok()
                .and_then(|json| {
                    ["\"sha1\"", "\"sha256\""].into_iter().find_map(|key| {
                        let idx = json.find(key)?;
                        let rest = json[idx + key.len()..].trim_start().strip_prefix(':')?;
                        let quoted = rest.trim_start().strip_prefix('"')?;
                        let end = quoted.find('"')?;
                        independent_hex_sha(&quoted[..end])
                    })
                })
                .or_else(|| {
                    let is_copia_ci = std::env::var("GITHUB_REPOSITORY")
                        .ok()
                        .is_some_and(|r| r.trim().eq_ignore_ascii_case("paiml/copia"));
                    if is_copia_ci {
                        std::env::var("GITHUB_SHA")
                            .ok()
                            .and_then(|v| independent_hex_sha(&v))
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
