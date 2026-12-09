//! Pure git commit SHA resolution and validation for `build.rs`.

/// Normalize a candidate git commit SHA.
///
/// Accepts 7 to 40 ASCII hexadecimal characters (after trimming whitespace)
/// and returns the lowercased value. Rejects empty strings, short prefixes,
/// non-hex tokens (such as `"unknown"` or `"v0.3.0+no-git"`), and overlong values.
#[must_use]
pub fn normalize_sha(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if (7..=40).contains(&trimmed.len()) && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(trimmed.to_ascii_lowercase())
    } else {
        None
    }
}

/// Resolve the build commit SHA in priority order:
/// 1. `GIT_COMMIT` (explicit override)
/// 2. `GIT_SHA` (explicit override)
/// 3. `git rev-parse HEAD` (supplied by `get_git`, the actual checked-out commit)
/// 4. `GITHUB_SHA` (CI fallback when `.git` metadata is absent)
///
/// When none yields a valid hex SHA, returns `Err` if `COPIA_REQUIRE_COMMIT=1`,
/// otherwise falls back to `Ok("unknown")`.
///
/// # Errors
///
/// Returns an error message when `COPIA_REQUIRE_COMMIT=1` and no valid commit
/// SHA could be resolved from the environment or git.
pub fn resolve_git_sha<FEnv, FGit>(mut get_env: FEnv, get_git: FGit) -> Result<String, &'static str>
where
    FEnv: FnMut(&str) -> Option<String>,
    FGit: FnOnce() -> Option<String>,
{
    for var in ["GIT_COMMIT", "GIT_SHA"] {
        if let Some(sha) = get_env(var).and_then(|v| normalize_sha(&v)) {
            return Ok(sha);
        }
    }
    if let Some(sha) = get_git().and_then(|v| normalize_sha(&v)) {
        return Ok(sha);
    }
    if let Some(sha) = get_env("GITHUB_SHA").and_then(|v| normalize_sha(&v)) {
        return Ok(sha);
    }
    if get_env("COPIA_REQUIRE_COMMIT").as_deref() == Some("1") {
        return Err(
            "COPIA_REQUIRE_COMMIT=1 but no valid git commit SHA found via GIT_COMMIT, GIT_SHA, git rev-parse HEAD, or GITHUB_SHA",
        );
    }
    Ok("unknown".to_string())
}
