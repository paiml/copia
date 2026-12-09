//! Verification tests for issue #74: `copia --version` embeds the git commit SHA.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "../build_support/git_sha.rs"]
mod git_sha;

use std::collections::HashMap;

#[test]
fn normalize_sha_accepts_7_to_40_hex_and_lowercases() {
    assert_eq!(
        git_sha::normalize_sha("b80bdcc"),
        Some("b80bdcc".to_string())
    );
    assert_eq!(
        git_sha::normalize_sha("  B80BDCC51D31E70F8E3C8F6BE8B2C1BBA1003875\n"),
        Some("b80bdcc51d31e70f8e3c8f6be8b2c1bba1003875".to_string())
    );
}

#[test]
fn normalize_sha_rejects_short_overlong_and_non_hex() {
    assert_eq!(git_sha::normalize_sha(""), None);
    assert_eq!(git_sha::normalize_sha("   "), None);
    assert_eq!(git_sha::normalize_sha("123456"), None);
    assert_eq!(git_sha::normalize_sha(&"a".repeat(41)), None);
    assert_eq!(git_sha::normalize_sha("unknown"), None);
    assert_eq!(git_sha::normalize_sha("v0.3.0+no-git"), None);
    assert_eq!(git_sha::normalize_sha("b80bdcg"), None);
}

#[test]
fn resolve_git_sha_respects_priority_order() {
    let env_all = HashMap::from([
        ("GIT_COMMIT", "1111111"),
        ("GIT_SHA", "2222222"),
        ("GITHUB_SHA", "3333333"),
    ]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_all.get(k).map(|s| (*s).to_string()),
            || Some("4444444".to_string())
        ),
        Ok("1111111".to_string())
    );

    let env_sha = HashMap::from([("GIT_SHA", "2222222"), ("GITHUB_SHA", "3333333")]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_sha.get(k).map(|s| (*s).to_string()),
            || Some("4444444".to_string())
        ),
        Ok("2222222".to_string())
    );

    let env_gh = HashMap::from([("GITHUB_SHA", "3333333")]);
    assert_eq!(
        git_sha::resolve_git_sha(
            |k| env_gh.get(k).map(|s| (*s).to_string()),
            || Some("4444444".to_string())
        ),
        Ok("4444444".to_string())
    );

    assert_eq!(
        git_sha::resolve_git_sha(|k| env_gh.get(k).map(|s| (*s).to_string()), || None),
        Ok("3333333".to_string())
    );
}

#[test]
fn resolve_git_sha_skips_invalid_env_values_to_valid_fallback() {
    let env = HashMap::from([
        ("GIT_COMMIT", "not-a-sha"),
        ("GIT_SHA", "123"),
        ("GITHUB_SHA", "ABCDEF9"),
    ]);
    assert_eq!(
        git_sha::resolve_git_sha(|k| env.get(k).map(|s| (*s).to_string()), || None),
        Ok("abcdef9".to_string())
    );
}

#[test]
fn resolve_git_sha_falls_back_to_unknown_or_fails_when_required() {
    assert_eq!(
        git_sha::resolve_git_sha(|_| None, || None),
        Ok("unknown".to_string())
    );

    let req = HashMap::from([("COPIA_REQUIRE_COMMIT", "1")]);
    let err = git_sha::resolve_git_sha(|k| req.get(k).map(|s| (*s).to_string()), || None)
        .expect_err("COPIA_REQUIRE_COMMIT=1 must fail closed when no commit is available");
    assert!(
        err.contains("COPIA_REQUIRE_COMMIT=1"),
        "unexpected err: {err}"
    );
}

#[cfg(feature = "cli")]
#[test]
fn cli_version_embeds_head_commit_sha() {
    use std::process::Command;

    let head = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("run git rev-parse HEAD");
    assert!(head.status.success(), "git rev-parse HEAD failed");
    let head_sha = String::from_utf8(head.stdout)
        .expect("utf8 git SHA")
        .trim()
        .to_ascii_lowercase();
    let expected_sha =
        git_sha::resolve_git_sha(|k| std::env::var(k).ok(), || Some(head_sha.clone()))
            .expect("resolve expected git SHA");
    assert!(
        (7..=40).contains(&expected_sha.len())
            && expected_sha.bytes().all(|b| b.is_ascii_hexdigit()),
        "unexpected resolved git sha: {expected_sha}"
    );
    let short7 = &expected_sha[..7];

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
        assert!(
            stdout.contains(short7) && !stdout.contains("unknown"),
            "copia {flag} must contain 7-char prefix {short7}: {stdout}"
        );
    }
}
