//! Build script for `copia`: embeds the git commit SHA as `COPIA_GIT_SHA`
//! so `copia --version` identifies the exact build commit (issue #74).

#[path = "build_support/git_sha.rs"]
mod git_sha;

use std::path::Path;

fn main() {
    for var in [
        "COPIA_GIT_COMMIT",
        "COPIA_GIT_SHA",
        "GIT_SHA",
        "GITHUB_SHA",
        "GITHUB_REPOSITORY",
        "COPIA_REQUIRE_COMMIT",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for path in git_sha::collect_rerun_paths(manifest_dir) {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    match git_sha::resolve_git_sha(
        |k| std::env::var(k).ok(),
        || git_sha::git_head_sha(manifest_dir),
        || git_sha::read_cargo_vcs_info(manifest_dir),
    ) {
        Ok(sha) => println!("cargo:rustc-env=COPIA_GIT_SHA={sha}"),
        Err(msg) => {
            eprintln!("error: {msg}");
            std::process::exit(1);
        }
    }
}
