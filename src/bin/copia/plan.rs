//! Pure sync-planning — the rsync-style quick check, exclude globbing, and
//! delete-set computation. Deliberately free of I/O so it is exhaustively
//! unit-testable; `incremental.rs` supplies the metadata and executes the plan.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

/// Minimal per-file metadata driving the quick check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileMeta {
    pub size: u64,
    /// mtime as whole epoch seconds. Sub-second precision is unreliable across
    /// `find -printf %T@` vs `SystemTime` and across filesystems, so the quick
    /// check compares at 1-second granularity — exactly rsync's default posture.
    pub mtime: i64,
}

/// A tree of relative paths to their metadata (sorted, for deterministic plans).
pub type MetaMap = BTreeMap<PathBuf, FileMeta>;

/// The diff of source vs destination that drives one sync run.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SyncPlan {
    /// New or changed files to transfer (sorted).
    pub transfer: Vec<PathBuf>,
    /// Count of files skipped because size AND mtime matched the destination.
    pub skipped: usize,
    /// Destination files to remove (present on dest, absent from filtered
    /// source) — populated only when delete is requested AND no source entries
    /// were omitted. Sorted.
    pub delete: Vec<PathBuf>,
    /// True when `--delete` was requested but vetoed because source discovery
    /// omitted at least one entry (rsync's `IOERR_GENERAL` delete veto).
    pub delete_vetoed: bool,
}

fn compute_delete_set(src: &MetaMap, dst: &MetaMap, excludes: &[String]) -> Vec<PathBuf> {
    let mut dels: Vec<PathBuf> = dst
        .keys()
        .filter(|path| !src.contains_key(*path) && !is_excluded(path, excludes))
        .cloned()
        .collect();
    dels.sort();
    dels
}

/// Quick check: a source file needs transfer when the destination lacks it, or
/// its size or mtime differ. Excluded source paths are dropped entirely — never
/// transferred, and (critically) never counted toward the delete set, so an
/// `--exclude`d path on the destination is left untouched rather than deleted.
///
/// Mirrors rsync's `io_error` delete veto: when `source_omitted > 0`, `--delete`
/// becomes a no-op (`delete` stays empty and `delete_vetoed` is set) so an
/// incomplete source walk can never delete destination files.
pub fn build_plan(
    src: &MetaMap,
    dst: &MetaMap,
    excludes: &[String],
    with_delete: bool,
    source_omitted: usize,
) -> SyncPlan {
    let mut plan = SyncPlan::default();
    for (path, smeta) in src {
        if is_excluded(path, excludes) {
            continue;
        }
        if needs_transfer(*smeta, dst.get(path).copied()) {
            plan.transfer.push(path.clone());
        } else {
            plan.skipped += 1;
        }
    }
    if with_delete && source_omitted > 0 {
        plan.delete_vetoed = true;
    } else if with_delete {
        plan.delete = compute_delete_set(src, dst, excludes);
    }
    plan.transfer.sort();
    plan
}

/// The per-file quick-check decision, factored out so it can be exhaustively
/// model-checked (Kani, `plan-kani-001`): a source file must be transferred iff
/// the destination lacks it, or its size or mtime differ. This is the single
/// invariant the whole incremental engine rests on.
#[must_use]
pub fn needs_transfer(src: FileMeta, dst: Option<FileMeta>) -> bool {
    dst.map_or(true, |d| src.size != d.size || src.mtime != d.mtime)
}

/// True if any exclude pattern matches the relative path. gitignore-style: a
/// pattern with no `/` matches any single path *component* (so `target` or
/// `*.tmp` prune anywhere in the tree, and a trailing slash like `target/` is
/// accepted as the same); a pattern containing `/` matches the whole relative
/// path as a glob.
pub fn is_excluded(rel: &Path, excludes: &[String]) -> bool {
    excludes
        .iter()
        .any(|pat| pattern_matches(pat.trim_end_matches('/'), rel))
}

/// One pattern against one path. Split out of `is_excluded` because cognitive
/// complexity punishes NESTING, not branch count: the original was
/// `for -> if -> if/else -> for -> if -> if`, six levels deep, scoring 33
/// against a threshold of 25 and blocking the v0.3.0 release gate. The branches
/// are all still here — they are just no longer stacked inside one another.
fn pattern_matches(pat: &str, rel: &Path) -> bool {
    if pat.is_empty() {
        return false;
    }
    if pat.contains('/') {
        // A pattern with a slash is matched against the WHOLE relative path.
        return glob_match(pat, &rel.to_string_lossy());
    }
    matches_any_component(pat, rel)
}

/// A slashless pattern prunes anywhere in the tree, so it is matched against
/// each path COMPONENT. Non-`Normal` components (`.`, `..`, root, prefix) can
/// never match a user pattern and are skipped rather than stringified.
fn matches_any_component(pat: &str, rel: &Path) -> bool {
    rel.components().any(|comp| match comp {
        Component::Normal(c) => glob_match(pat, &c.to_string_lossy()),
        _ => false,
    })
}

/// Classic wildcard match with backtracking: `*` matches any run of characters,
/// `?` matches exactly one. O(n·m) worst case, which is fine for path-length
/// inputs. Slash-awareness is handled by the caller (per-component vs whole-path).
pub fn glob_match(pat: &str, text: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// L3 proof harnesses (Kani) for the pure quick-check decision. Run with
/// `cargo kani`. These bound the `incremental-sync-v1` proof obligations to
/// machine-checked proofs rather than tests alone.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// plan-kani-001: a file is transferred iff it is new (no dest) or differs
    /// in size or mtime; an identical file is NEVER re-transferred. Exhaustive
    /// over all (size, mtime) pairs — the core skip guarantee.
    #[kani::proof]
    fn needs_transfer_iff_new_or_differing() {
        let s = FileMeta {
            size: kani::any(),
            mtime: kani::any(),
        };
        // New destination (absent) always transfers.
        assert!(needs_transfer(s, None));
        // An identical destination is never re-transferred (the skip guarantee).
        assert!(!needs_transfer(s, Some(s)));
        // A present destination transfers iff size or mtime differ.
        let d = FileMeta {
            size: kani::any(),
            mtime: kani::any(),
        };
        assert_eq!(
            needs_transfer(s, Some(d)),
            s.size != d.size || s.mtime != d.mtime
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn m(size: u64, mtime: i64) -> FileMeta {
        FileMeta { size, mtime }
    }

    #[test]
    fn needs_transfer_matches_the_quick_check_rule() {
        assert!(needs_transfer(m(1, 1), None)); // new
        assert!(!needs_transfer(m(1, 1), Some(m(1, 1)))); // identical -> skip
        assert!(needs_transfer(m(2, 1), Some(m(1, 1)))); // size differs
        assert!(needs_transfer(m(1, 2), Some(m(1, 1)))); // mtime differs
    }
    fn map(entries: &[(&str, u64, i64)]) -> MetaMap {
        entries
            .iter()
            .map(|(p, s, t)| (PathBuf::from(p), m(*s, *t)))
            .collect()
    }

    #[test]
    fn glob_star_question_and_literal() {
        assert!(glob_match("*.tmp", "foo.tmp"));
        assert!(glob_match("*.tmp", ".tmp"));
        assert!(!glob_match("*.tmp", "foo.txt"));
        assert!(glob_match("a?c", "abc"));
        assert!(!glob_match("a?c", "ac"));
        assert!(glob_match("target", "target"));
        assert!(glob_match("*", "anything"));
        assert!(glob_match("a*b*c", "axxbyyc"));
        assert!(!glob_match("a*b*c", "axxbyy"));
        assert!(glob_match("", ""));
        assert!(!glob_match("", "x"));
    }

    #[test]
    fn exclude_matches_any_component_when_slashless() {
        let ex = vec!["target".to_string(), "*.tmp".to_string()];
        assert!(is_excluded(Path::new("target/debug/app"), &ex));
        assert!(is_excluded(Path::new("crate/target/x"), &ex));
        assert!(is_excluded(Path::new("build/out.tmp"), &ex));
        assert!(!is_excluded(Path::new("src/main.rs"), &ex));
    }

    #[test]
    fn exclude_trailing_slash_and_full_path_pattern() {
        assert!(is_excluded(
            Path::new("node_modules/x/y"),
            &["node_modules/".to_string()]
        ));
        // slash-bearing pattern matches the whole relative path as a glob
        assert!(is_excluded(
            Path::new("a/b/c.log"),
            &["a/*/c.log".to_string()]
        ));
        assert!(!is_excluded(
            Path::new("a/b/c.log"),
            &["a/c.log".to_string()]
        ));
        // empty patterns are ignored
        assert!(!is_excluded(
            Path::new("x"),
            &[String::new(), "/".to_string()]
        ));
    }

    #[test]
    fn quick_check_skips_identical_transfers_changed_and_new() {
        let src = map(&[
            ("same", 10, 100),
            ("changed_size", 20, 100),
            ("changed_mtime", 10, 200),
            ("new", 5, 100),
        ]);
        let dst = map(&[
            ("same", 10, 100),
            ("changed_size", 10, 100),
            ("changed_mtime", 10, 100),
        ]);
        let plan = build_plan(&src, &dst, &[], false, 0);
        assert_eq!(plan.skipped, 1); // "same"
        assert_eq!(
            plan.transfer,
            vec![
                PathBuf::from("changed_mtime"),
                PathBuf::from("changed_size"),
                PathBuf::from("new")
            ]
        );
        assert!(plan.delete.is_empty()); // delete not requested
    }

    #[test]
    fn delete_set_is_dest_minus_source_and_honors_excludes() {
        let src = map(&[("keep", 1, 1)]);
        let dst = map(&[("keep", 1, 1), ("stale", 1, 1), ("target", 1, 1)]);
        // without delete: nothing removed
        assert!(build_plan(&src, &dst, &[], false, 0).delete.is_empty());
        // with delete: "stale" removed, but "target" is excluded => NOT deleted
        let plan = build_plan(&src, &dst, &["target".to_string()], true, 0);
        assert_eq!(plan.delete, vec![PathBuf::from("stale")]);
        assert_eq!(plan.skipped, 1); // "keep"
    }

    #[test]
    fn excluded_source_file_is_never_transferred() {
        let src = map(&[("keep.rs", 1, 1), ("junk.tmp", 1, 1)]);
        let plan = build_plan(&src, &MetaMap::new(), &["*.tmp".to_string()], false, 0);
        assert_eq!(plan.transfer, vec![PathBuf::from("keep.rs")]);
    }

    #[test]
    fn omission_vetoes_all_deletes_and_clearing_flag_restores_them() {
        // Source is missing both `secret/important.txt` (from an omitted dir)
        // and `stale.txt` (genuinely absent from source).
        let src = map(&[("keep.txt", 1, 1), ("new.txt", 2, 1)]);
        let dst = map(&[
            ("keep.txt", 1, 1),
            ("secret/important.txt", 9, 1),
            ("stale.txt", 5, 1),
        ]);

        // With omission flag set: EVERY delete is vetoed, while transfers still proceed.
        let vetoed = build_plan(&src, &dst, &[], true, 1);
        assert!(vetoed.delete.is_empty());
        assert!(vetoed.delete_vetoed);
        assert_eq!(vetoed.transfer, vec![PathBuf::from("new.txt")]);
        assert_eq!(vetoed.skipped, 1);

        // Fault-injection proof: clearing the flag (omitted = 0) on the exact
        // same partial map schedules both destination files for deletion.
        let unguarded = build_plan(&src, &dst, &[], true, 0);
        assert!(!unguarded.delete_vetoed);
        assert_eq!(
            unguarded.delete,
            vec![
                PathBuf::from("secret/important.txt"),
                PathBuf::from("stale.txt"),
            ]
        );

        // Without --delete, omission does not mark delete_vetoed.
        let no_delete = build_plan(&src, &dst, &[], false, 1);
        assert!(no_delete.delete.is_empty());
        assert!(!no_delete.delete_vetoed);
    }
}
