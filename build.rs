//! Build script for `copia`: embeds the git commit SHA as `COPIA_GIT_SHA`
//! so `copia --version` identifies the exact build commit (issue #74).

#[path = "build_support/git_sha.rs"]
mod git_sha;

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    for var in [
        "GIT_COMMIT",
        "GIT_SHA",
        "GITHUB_SHA",
        "COPIA_REQUIRE_COMMIT",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    emit_git_rerun_hints(manifest_dir);

    match git_sha::resolve_git_sha(|k| std::env::var(k).ok(), || git_head_sha(manifest_dir)) {
        Ok(sha) => println!("cargo:rustc-env=COPIA_GIT_SHA={sha}"),
        Err(msg) => {
            eprintln!("error: {msg}");
            std::process::exit(1);
        }
    }
}

fn git_stdout(dir: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

fn git_head_sha(dir: &Path) -> Option<String> {
    git_stdout(dir, &["rev-parse", "HEAD"])
}

fn git_path(dir: &Path, rel: &str) -> Option<PathBuf> {
    let raw = git_stdout(dir, &["rev-parse", "--git-path", rel])?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(dir.join(trimmed))
}

fn emit_git_rerun_hints(dir: &Path) {
    let Some(head_path) = git_path(dir, "HEAD") else {
        return;
    };
    if head_path.exists() {
        println!("cargo:rerun-if-changed={}", head_path.display());
    }
    if let Some(packed_refs) = git_path(dir, "packed-refs") {
        if packed_refs.exists() {
            println!("cargo:rerun-if-changed={}", packed_refs.display());
        }
    }
    if let Ok(head_contents) = std::fs::read_to_string(&head_path) {
        if let Some(ref_name) = head_contents.trim().strip_prefix("ref:") {
            let ref_name = ref_name.trim();
            if let Some(ref_path) = git_path(dir, ref_name) {
                if ref_path.exists() {
                    println!("cargo:rerun-if-changed={}", ref_path.display());
                }
            }
        }
    }
}
