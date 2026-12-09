//! Verification tests for issue #74: `copia --version` embeds the git commit SHA.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "../build_support/git_sha.rs"]
mod git_sha;

use std::collections::HashMap;
use std::process::Command;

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
fn parse_cargo_vcs_info_extracts_sha1_and_sha256() {
    let sha1 = r#"{"git":{"sha1":"b80bdcc51d31e70f8e3c8f6be8b2c1bba1003875"},"path_in_vcs":""}"#;
    assert_eq!(
        git_sha::parse_cargo_vcs_info(sha1),
        Some("b80bdcc51d31e70f8e3c8f6be8b2c1bba1003875".to_string())
    );
    let sha256_val = "0123456789abcdef".repeat(4);
    let sha256_json = format!(r#"{{"git":{{"sha256":"{sha256_val}"}}}}"#);
    assert_eq!(
        git_sha::parse_cargo_vcs_info(&sha256_json),
        Some(sha256_val)
    );
    assert_eq!(
        git_sha::parse_cargo_vcs_info(r#"{"git":{"sha1":"not-hex"}}"#),
        None
    );
    assert_eq!(git_sha::parse_cargo_vcs_info("{}"), None);
}

#[test]
fn resolve_git_sha_respects_priority_and_blocks_foreign_ci_sha() {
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

    // Local repo HEAD beats generic GIT_SHA and GITHUB_SHA.
    let env_generic = HashMap::from([
        ("GIT_SHA", "5555555"),
        ("GITHUB_SHA", "6666666"),
        ("GITHUB_REPOSITORY", "paiml/copia"),
    ]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_generic.get(k).map(|s| (*s).to_string()),
            || Some("3333333".to_string()),
            || Some("4444444".to_string()),
        ),
        Ok("3333333".to_string())
    );

    // .cargo_vcs_info.json beats generic GIT_SHA and GITHUB_SHA in tarball installs.
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_generic.get(k).map(|s| (*s).to_string()),
            || None,
            || Some("4444444".to_string()),
        ),
        Ok("4444444".to_string())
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
            || None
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
        ("COPIA_GIT_SHA", "123"),
        ("GIT_SHA", "ABCDEF9"),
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
    let run_git = |args: &[&str]| {
        let st = Command::new("git")
            .args(args)
            .current_dir(dir.path())
            .env("GIT_AUTHOR_NAME", "test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .expect("run git");
        assert!(st.success(), "git {args:?} failed");
    };
    run_git(&["init", "-q"]);
    std::fs::write(dir.path().join("README.md"), "root\n").expect("write");
    run_git(&["add", "README.md"]);
    run_git(&["commit", "-q", "-m", "initial"]);

    // Root directory resolves its own commit.
    let root_sha = git_sha::git_head_sha(dir.path()).expect("root repo has HEAD");
    assert_eq!(root_sha.len(), 40);

    // A nested subdirectory (e.g. vendored crate inside another repo) MUST NOT inherit parent HEAD.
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
fn collect_rerun_paths_covers_packed_refs_and_new_commit_after_pack_refs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let run_git = |args: &[&str]| {
        let st = Command::new("git")
            .args(args)
            .current_dir(dir.path())
            .env("GIT_AUTHOR_NAME", "test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .expect("run git");
        assert!(st.success(), "git {args:?} failed");
    };
    run_git(&["init", "-q", "-b", "feat/packed-branch"]);
    std::fs::write(dir.path().join("a.txt"), "1\n").expect("write");
    run_git(&["add", "a.txt"]);
    run_git(&["commit", "-q", "-m", "c1"]);
    run_git(&["pack-refs", "--all", "--prune"]);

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
}

#[cfg(feature = "cli")]
#[test]
fn cli_version_embeds_expected_commit_sha() {
    use std::path::Path;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let expected_sha = git_sha::resolve_git_sha(
        |k| std::env::var(k).ok(),
        || git_sha::git_head_sha(manifest_dir),
        || git_sha::read_cargo_vcs_info(manifest_dir),
    )
    .expect("resolve expected git SHA");

    let in_git_or_vcs = git_sha::is_manifest_git_root(manifest_dir)
        || manifest_dir.join(".cargo_vcs_info.json").exists();
    if in_git_or_vcs {
        assert!(
            (7..=64).contains(&expected_sha.len())
                && expected_sha.bytes().all(|b| b.is_ascii_hexdigit()),
            "git/vcs checkout must resolve a real hex SHA, got: {expected_sha}"
        );
    }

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
        let expected_line = format!(
            "copia {} (commit: {expected_sha})",
            env!("CARGO_PKG_VERSION")
        );
        assert_eq!(
            stdout.trim(),
            expected_line,
            "copia {flag} must report package version and commit SHA"
        );
        if in_git_or_vcs {
            let short7 = &expected_sha[..7];
            assert!(
                stdout.contains(short7) && !stdout.contains("unknown"),
                "copia {flag} must contain 7-char prefix {short7}: {stdout}"
            );
        }
    }
}
