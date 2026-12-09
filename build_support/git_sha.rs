//! Pure git commit SHA resolution, `.cargo_vcs_info.json` parsing, and Cargo
//! rerun-hint collection shared by `build.rs` and integration tests (issue #74).
//!
//! Note on working-tree cleanliness: this module reports the commit SHA of
//! `HEAD` (or `.cargo_vcs_info.json`) without a `-dirty` suffix; clean-tree
//! verification is enforced by the release pipeline.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Git environment variables cleared before invoking `git` so an enclosing
/// repository's hook environment cannot redirect `--show-toplevel` or `HEAD`.
pub const GIT_ENV_VARS: &[&str] = &[
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
];

/// Normalize a candidate git commit SHA.
///
/// Accepts 7 to 64 ASCII hexadecimal characters (after trimming whitespace,
/// covering both 40-char SHA-1 and 64-char SHA-256 repositories) and returns
/// the lowercased value. Rejects empty strings, short prefixes, non-hex tokens
/// (such as `"unknown"` or `"v0.3.0+no-git"`), and overlong values.
#[must_use]
pub fn normalize_sha(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if (7..=64).contains(&trimmed.len()) && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(trimmed.to_ascii_lowercase())
    } else {
        None
    }
}

fn extract_json_string_field<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let idx = json.find(key)?;
    let after_key = &json[idx + key.len()..];
    let after_colon = after_key.trim_start().strip_prefix(':')?;
    let after_quote = after_colon.trim_start().strip_prefix('"')?;
    let end = after_quote.find('"')?;
    Some(&after_quote[..end])
}

/// Extract `git.sha1` or `git.sha256` from Cargo's `.cargo_vcs_info.json`
/// without requiring external JSON build dependencies.
#[must_use]
pub fn parse_cargo_vcs_info(json: &str) -> Option<String> {
    for key in ["\"sha1\"", "\"sha256\""] {
        if let Some(sha) = extract_json_string_field(json, key).and_then(normalize_sha) {
            return Some(sha);
        }
    }
    None
}

/// Read `.cargo_vcs_info.json` from `manifest_dir` if present.
#[must_use]
pub fn read_cargo_vcs_info(manifest_dir: &Path) -> Option<String> {
    let content = std::fs::read_to_string(manifest_dir.join(".cargo_vcs_info.json")).ok()?;
    parse_cargo_vcs_info(&content)
}

/// Output of [`resolve_git_sha`]: the resolved commit SHA (or `"unknown"`)
/// together with any non-fatal build warnings (e.g. malformed explicit override
/// environment variables).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedSha {
    /// Resolved lowercase hex commit SHA, or `"unknown"` when permitted.
    pub sha: String,
    /// Non-fatal diagnostics for `build.rs` to surface via `cargo:warning=`.
    pub warnings: Vec<String>,
}

/// Resolve the build commit SHA in priority order:
/// 1. `COPIA_GIT_COMMIT` / `COPIA_GIT_SHA` (explicit copia-namespaced overrides)
/// 2. `get_git()` (`git rev-parse HEAD` verified to have `manifest_dir` as toplevel)
/// 3. `get_vcs_info()` (`.cargo_vcs_info.json` from published crates.io tarballs)
/// 4. `GITHUB_SHA` ONLY when `GITHUB_REPOSITORY` matches `paiml/copia`
///
/// Generic unguarded environment variables (such as `GIT_COMMIT`, `GIT_SHA`,
/// or `GITHUB_SHA` from another repository) are intentionally ignored so builds
/// of `copia` inside another project's CI never embed a foreign commit SHA.
///
/// Non-empty malformed `COPIA_GIT_COMMIT` / `COPIA_GIT_SHA` values record a
/// warning in [`ResolvedSha::warnings`] before falling through.
///
/// When none yields a valid hex SHA, returns `Err` if `COPIA_REQUIRE_COMMIT=1`
/// or if building a `paiml/copia` GitHub Actions release tag (`GITHUB_REF_TYPE=tag`
/// or `GITHUB_REF=refs/tags/*`); otherwise falls back to `Ok("unknown")`.
///
/// # Errors
///
/// Returns an error message when a commit SHA is required (explicitly via
/// `COPIA_REQUIRE_COMMIT=1` or on a `paiml/copia` tag release build) and no
/// valid commit SHA could be resolved.
fn resolve_explicit_override<FEnv>(get_env: &mut FEnv, warnings: &mut Vec<String>) -> Option<String>
where
    FEnv: FnMut(&str) -> Option<String>,
{
    for var in ["COPIA_GIT_COMMIT", "COPIA_GIT_SHA"] {
        let Some(raw) = get_env(var) else {
            continue;
        };
        if let Some(sha) = normalize_sha(&raw) {
            return Some(sha);
        }
        if !raw.trim().is_empty() {
            warnings.push(format!(
                "copia: ignoring malformed {var} override (expected 7..=64 ASCII hex chars)"
            ));
        }
    }
    None
}

fn is_copia_tag_release<FEnv>(get_env: &mut FEnv, is_copia_ci: bool) -> bool
where
    FEnv: FnMut(&str) -> Option<String>,
{
    if !is_copia_ci {
        return false;
    }
    let ref_type_tag =
        get_env("GITHUB_REF_TYPE").is_some_and(|t| t.trim().eq_ignore_ascii_case("tag"));
    let ref_tags = get_env("GITHUB_REF").is_some_and(|r| r.trim().starts_with("refs/tags/"));
    ref_type_tag || ref_tags
}

pub fn resolve_git_sha<FEnv, FGit, FVcs>(
    mut get_env: FEnv,
    get_git: FGit,
    get_vcs_info: FVcs,
) -> Result<ResolvedSha, &'static str>
where
    FEnv: FnMut(&str) -> Option<String>,
    FGit: FnOnce() -> Option<String>,
    FVcs: FnOnce() -> Option<String>,
{
    let mut warnings = Vec::new();
    if let Some(sha) = resolve_explicit_override(&mut get_env, &mut warnings) {
        return Ok(ResolvedSha { sha, warnings });
    }
    if let Some(sha) = get_git().and_then(|v| normalize_sha(&v)) {
        return Ok(ResolvedSha { sha, warnings });
    }
    if let Some(sha) = get_vcs_info().and_then(|v| normalize_sha(&v)) {
        return Ok(ResolvedSha { sha, warnings });
    }
    let is_copia_ci = get_env("GITHUB_REPOSITORY")
        .is_some_and(|repo| repo.trim().eq_ignore_ascii_case("paiml/copia"));
    if is_copia_ci {
        if let Some(sha) = get_env("GITHUB_SHA").and_then(|v| normalize_sha(&v)) {
            return Ok(ResolvedSha { sha, warnings });
        }
    }
    let require_commit = get_env("COPIA_REQUIRE_COMMIT").as_deref() == Some("1")
        || is_copia_tag_release(&mut get_env, is_copia_ci);
    if require_commit {
        return Err(
            "COPIA_REQUIRE_COMMIT=1 (or paiml/copia tag release) but no valid git commit SHA found via COPIA_GIT_COMMIT, COPIA_GIT_SHA, local git HEAD, .cargo_vcs_info.json, or paiml/copia GITHUB_SHA",
        );
    }
    Ok(ResolvedSha {
        sha: "unknown".to_string(),
        warnings,
    })
}

fn git_stdout(dir: &Path, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new("git");
    cmd.args(args).current_dir(dir);
    for var in GIT_ENV_VARS {
        cmd.env_remove(var);
    }
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

/// Return `true` only when `manifest_dir` itself is the git repository root
/// (`git rev-parse --show-toplevel` canonicalizes to `manifest_dir`), with
/// inherited `GIT_DIR` / `GIT_WORK_TREE` variables cleared.
#[must_use]
pub fn is_manifest_git_root(manifest_dir: &Path) -> bool {
    let Some(top_raw) = git_stdout(manifest_dir, &["rev-parse", "--show-toplevel"]) else {
        return false;
    };
    let top_trimmed = top_raw.trim();
    if top_trimmed.is_empty() {
        return false;
    }
    let Ok(top_canon) = std::fs::canonicalize(top_trimmed) else {
        return false;
    };
    let Ok(manifest_canon) = std::fs::canonicalize(manifest_dir) else {
        return false;
    };
    top_canon == manifest_canon
}

/// Return `git rev-parse HEAD` only if `manifest_dir` is the git repository root.
#[must_use]
pub fn git_head_sha(manifest_dir: &Path) -> Option<String> {
    if !is_manifest_git_root(manifest_dir) {
        return None;
    }
    git_stdout(manifest_dir, &["rev-parse", "HEAD"]).and_then(|s| normalize_sha(&s))
}

fn git_path(dir: &Path, rel: &str) -> Option<PathBuf> {
    let raw = git_stdout(dir, &["rev-parse", "--git-path", rel])?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(dir.join(trimmed))
}

fn push_unique_existing(out: &mut Vec<PathBuf>, path: PathBuf) {
    if path.exists() && !out.contains(&path) {
        out.push(path);
    }
}

fn push_existing_ancestor_dir(out: &mut Vec<PathBuf>, path: &Path) {
    let mut cur = path.parent();
    while let Some(parent) = cur {
        if parent.exists() {
            push_unique_existing(out, parent.to_path_buf());
            return;
        }
        cur = parent.parent();
    }
}

fn push_symbolic_ref_hints(manifest_dir: &Path, head_path: &Path, paths: &mut Vec<PathBuf>) {
    let Ok(head_contents) = std::fs::read_to_string(head_path) else {
        return;
    };
    let Some(ref_name) = head_contents.trim().strip_prefix("ref:") else {
        return;
    };
    let Some(ref_path) = git_path(manifest_dir, ref_name.trim()) else {
        return;
    };
    push_unique_existing(paths, ref_path.clone());
    // Watch nearest existing ancestor dir (e.g. `refs/heads`) so creating a
    // loose ref after `git pack-refs --all` invalidates build.rs.
    push_existing_ancestor_dir(paths, &ref_path);
}

/// Collect existing paths that Cargo should watch via `cargo:rerun-if-changed=`.
///
/// Always includes `.cargo_vcs_info.json` if present. When `manifest_dir` is a
/// git root, watches `HEAD`, `packed-refs`, `logs/HEAD`, `reftable/tables.list`
/// (and `reftable` dir for reftable-backed repos), the loose symbolic ref (if
/// present), and the nearest existing ancestor directory of the symbolic ref
/// (so a commit made after `git pack-refs --all` still triggers a rebuild when
/// git creates a new loose ref file).
#[must_use]
pub fn collect_rerun_paths(manifest_dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    push_unique_existing(&mut paths, manifest_dir.join(".cargo_vcs_info.json"));

    if !is_manifest_git_root(manifest_dir) {
        return paths;
    }

    let Some(head_path) = git_path(manifest_dir, "HEAD") else {
        return paths;
    };
    push_unique_existing(&mut paths, head_path.clone());

    for rel in [
        "packed-refs",
        "logs/HEAD",
        "reftable/tables.list",
        "reftable",
    ] {
        if let Some(p) = git_path(manifest_dir, rel) {
            push_unique_existing(&mut paths, p);
        }
    }

    push_symbolic_ref_hints(manifest_dir, &head_path, &mut paths);
    paths
}
