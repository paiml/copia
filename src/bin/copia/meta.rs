//! Filesystem + remote metadata discovery for the quick check, plus the mtime
//! preservation helpers that keep it stable across runs.

use super::plan::{glob_match, is_excluded, FileMeta, MetaMap};
use super::reconcile::{FileType, Fingerprint, FpMap};
use super::transfer::discover_local_files;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

/// blake3-fingerprint one local path (streaming — never loads a >1GiB file into
/// memory). A symlink hashes its target string; a regular file hashes its bytes.
pub fn fingerprint_path(full: &Path) -> std::io::Result<Fingerprint> {
    let meta = std::fs::symlink_metadata(full)?;
    if meta.file_type().is_symlink() {
        let target = std::fs::read_link(full)?;
        let h = blake3::hash(target.as_os_str().as_encoded_bytes());
        Ok(Fingerprint {
            blake3: *h.as_bytes(),
            ftype: FileType::Symlink,
        })
    } else if meta.file_type().is_file() {
        let mut hasher = blake3::Hasher::new();
        let mut f = std::fs::File::open(full)?;
        std::io::copy(&mut f, &mut hasher)?;
        Ok(Fingerprint {
            blake3: *hasher.finalize().as_bytes(),
            ftype: FileType::File,
        })
    } else {
        // A FIFO, socket, or device. NEVER OPEN IT: opening a FIFO for reading
        // BLOCKS until a writer appears, which would hang the walk indefinitely
        // on an ordinary tree. That hazard is why these were skipped, and
        // skipping them is what made them invisible to every comparison.
        //
        // Fingerprint the KIND instead. It cannot detect a change in what flows
        // through a pipe — nothing can — but it makes the entry EXIST, so a
        // destination missing it reads as `missing` rather than as agreement.
        let tag = kind_tag(meta.file_type());
        Ok(Fingerprint {
            blake3: *blake3::hash(tag.as_bytes()).as_bytes(),
            ftype: FileType::Other,
        })
    }
}

/// A stable name for a non-regular, non-symlink entry kind.
fn kind_tag(ft: std::fs::FileType) -> &'static str {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if ft.is_fifo() {
            return "fifo";
        }
        if ft.is_socket() {
            return "socket";
        }
        if ft.is_block_device() {
            return "block-device";
        }
        if ft.is_char_device() {
            return "char-device";
        }
    }
    "unknown"
}

/// Walk a local tree and content-fingerprint every file into an `FpMap`. Files
/// whose fingerprint can't be read (permission/race) are skipped, never guessed.
pub fn discover_local_fingerprints(root: &Path) -> Result<FpMap, Box<dyn std::error::Error>> {
    let mut out = FpMap::new();
    for rel in discover_local_files(root)? {
        if let Ok(fp) = fingerprint_path(&root.join(&rel)) {
            out.insert(rel, fp);
        }
    }
    Ok(out)
}

/// A std file mtime as whole epoch seconds (the quick-check granularity).
fn mtime_secs(meta: &std::fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(0))
}

/// Result of scanning a tree for sync planning.
///
/// `omitted` is copia's equivalent of rsync's `io_error` bit: any non-excluded
/// walk error, stat failure, entry kind that cannot be carried
/// (FIFO/socket/device), malformed/non-UTF-8 remote listing record, or non-zero
/// remote `find` exit increments `omitted`.
///
/// On the **source** side, any non-zero count poisons `--delete` for the entire
/// run, appears in the summary, and forces a non-zero exit code. On the
/// **destination** side, omissions are logged and fail safe (an omitted
/// destination path is never deleted because deletions only target paths
/// observed on the destination).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Discovery {
    pub meta: MetaMap,
    pub omitted: usize,
}

fn read_dir_paths(dir: &Path) -> std::io::Result<Vec<std::io::Result<PathBuf>>> {
    let rd = std::fs::read_dir(dir)?;
    Ok(rd.map(|e| e.map(|de| de.path())).collect())
}

fn classify_local_entry(root: &Path, path: &Path, meta: &std::fs::Metadata, out: &mut Discovery) {
    let ft = meta.file_type();
    // `symlink_metadata` does not follow symlinks, so a symlink-to-directory
    // reports `is_symlink() == true` and `is_dir() == false` and is recorded as
    // a link entry rather than walked into.
    if ft.is_symlink() || ft.is_file() {
        match path.strip_prefix(root) {
            Ok(rel) => {
                out.meta.insert(
                    rel.to_path_buf(),
                    FileMeta {
                        size: meta.len(),
                        mtime: mtime_secs(meta),
                    },
                );
            }
            Err(e) => {
                eprintln!("Warning: cannot relativize {}: {e}", path.display());
                out.omitted = out.omitted.saturating_add(1);
            }
        }
    } else {
        eprintln!(
            "Warning: omitting unsupported entry kind ({}) at {}",
            kind_tag(ft),
            path.display()
        );
        out.omitted = out.omitted.saturating_add(1);
    }
}

fn component_matches(pat: &str, rel: &Path) -> bool {
    rel.components().any(|comp| match comp {
        Component::Normal(c) => glob_match(pat, &c.to_string_lossy()),
        _ => false,
    })
}

/// True only when a slash-free exclude pattern (after stripping trailing `/`)
/// matches a `Component::Normal` of `rel`. Slash-bearing patterns such as
/// `sub/skip` do NOT match `sub/skip/x.txt` in `plan::is_excluded`, so
/// directories must never be pruned on slash-bearing patterns.
fn is_dir_prunable(rel: &Path, excludes: &[String]) -> bool {
    excludes.iter().any(|raw| {
        let pat = raw.trim_end_matches('/');
        !pat.is_empty() && !pat.contains('/') && component_matches(pat, rel)
    })
}

fn process_one_entry<S>(
    root: &Path,
    path: PathBuf,
    excludes: &[String],
    stat_path: &mut S,
    dirs: &mut Vec<PathBuf>,
    out: &mut Discovery,
) where
    S: FnMut(&Path) -> std::io::Result<std::fs::Metadata>,
{
    let rel = path.strip_prefix(root).ok();
    if rel.is_some_and(|r| is_dir_prunable(r, excludes)) {
        return;
    }
    let meta = match stat_path(&path) {
        Ok(m) => m,
        Err(e) => {
            if !rel.is_some_and(|r| is_excluded(r, excludes)) {
                eprintln!("Warning: cannot stat {}: {e}", path.display());
                out.omitted = out.omitted.saturating_add(1);
            }
            return;
        }
    };
    if meta.file_type().is_dir() {
        dirs.push(path);
    } else if !rel.is_some_and(|r| is_excluded(r, excludes)) {
        classify_local_entry(root, &path, &meta, out);
    }
}

fn process_dir_entries<S>(
    root: &Path,
    dir: &Path,
    entries: Vec<std::io::Result<PathBuf>>,
    excludes: &[String],
    stat_path: &mut S,
    dirs: &mut Vec<PathBuf>,
    out: &mut Discovery,
) where
    S: FnMut(&Path) -> std::io::Result<std::fs::Metadata>,
{
    for entry in entries {
        match entry {
            Ok(path) => process_one_entry(root, path, excludes, stat_path, dirs, out),
            Err(e) => {
                eprintln!("Warning: directory entry error in {}: {e}", dir.display());
                out.omitted = out.omitted.saturating_add(1);
            }
        }
    }
}

fn walk_local_meta_with<R, S>(
    root: &Path,
    excludes: &[String],
    mut read_entries: R,
    mut stat_path: S,
) -> Result<Discovery, Box<dyn std::error::Error>>
where
    R: FnMut(&Path) -> std::io::Result<Vec<std::io::Result<PathBuf>>>,
    S: FnMut(&Path) -> std::io::Result<std::fs::Metadata>,
{
    let mut out = Discovery::default();
    let mut dirs = vec![root.to_path_buf()];

    while let Some(dir) = dirs.pop() {
        if dir != root
            && dir
                .strip_prefix(root)
                .ok()
                .is_some_and(|rel| is_dir_prunable(rel, excludes))
        {
            continue;
        }
        let entries = match read_entries(&dir) {
            Ok(e) => e,
            Err(e) if dir == root => return Err(e.into()),
            Err(e) => {
                eprintln!("Warning: cannot read directory {}: {e}", dir.display());
                out.omitted = out.omitted.saturating_add(1);
                continue;
            }
        };
        process_dir_entries(
            root,
            &dir,
            entries,
            excludes,
            &mut stat_path,
            &mut dirs,
            &mut out,
        );
    }
    Ok(out)
}

/// Walk a local tree and stat every non-excluded entry into a [`Discovery`],
/// counting any subdirectory walk error, stat failure, or unsupported entry
/// kind as omitted. Paths matching `excludes` are skipped before stat/descent
/// so excluded unreadable directories or FIFOs do not trigger omissions.
pub fn discover_local_with_meta(
    root: &Path,
    excludes: &[String],
) -> Result<Discovery, Box<dyn std::error::Error>> {
    walk_local_meta_with(root, excludes, read_dir_paths, |p| {
        std::fs::symlink_metadata(p)
    })
}

fn stderr_indicates_walk_error(stderr: &[u8]) -> bool {
    let lower = String::from_utf8_lossy(stderr).to_ascii_lowercase();
    lower.contains("permission denied")
        || lower.contains("operation not permitted")
        || lower.contains("input/output error")
}

/// Interpret the exit status and output of a remote `find` listing.
///
/// The remote command runs `cd <root> || exit 2; find . ! -type d -printf ...`:
/// - `Some(0)`: clean walk; parse stdout (malformed/unsupported non-excluded
///   entries still increment `omitted`).
/// - `Some(1)` with non-empty stdout or a walk/permission stderr diagnostic:
///   GNU `find` encountered a walk/stat error (e.g., unreadable subdirectory)
///   and emitted a partial listing; preserve readable entries and increment
///   `omitted` so `--delete` is vetoed and the run exits non-zero.
/// - `Some(1)` with empty stdout and no walk error (e.g., non-GNU BSD/BusyBox
///   `find` rejecting `-printf`) or any other status (`Some(2)` from `cd`,
///   `Some(255)` from SSH, signal `None`): fatal error.
pub fn interpret_remote_listing(
    host: &str,
    remote_root: &str,
    status_code: Option<i32>,
    stdout: &[u8],
    stderr: &[u8],
    excludes: &[String],
) -> Result<Discovery, Box<dyn std::error::Error>> {
    match status_code {
        Some(0) => Ok(parse_remote_meta_output(stdout, excludes)),
        Some(1) if !stdout.is_empty() || stderr_indicates_walk_error(stderr) => {
            let stderr_str = String::from_utf8_lossy(stderr);
            eprintln!("Warning: partial listing for {host}:{remote_root} (exit 1): {stderr_str}");
            let mut disc = parse_remote_meta_output(stdout, excludes);
            disc.omitted = disc.omitted.saturating_add(1);
            Ok(disc)
        }
        _ => {
            let stderr_str = String::from_utf8_lossy(stderr);
            Err(format!("Failed to list {host}:{remote_root}: {stderr_str}").into())
        }
    }
}

fn shell_escape_dollar_single(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\'', "\\'")
}

fn is_find_name_prunable(pat: &str) -> bool {
    !pat.is_empty() && !pat.contains('/') && !pat.contains('[') && !pat.contains('\\')
}

/// Build the remote `find` shell command with `LC_ALL=C` (for deterministic
/// English diagnostics) and `-prune` clauses for slash-free `--exclude`
/// patterns without `[` or `\` (so `find -name` semantics match
/// `plan::glob_match`). Slash-bearing and bracket/backslash patterns are
/// filtered in `parse_remote_meta_output` via `plan::is_excluded`.
pub fn build_remote_find_cmd(remote_root: &str, excludes: &[String]) -> String {
    let escaped_root = shell_escape_dollar_single(remote_root);
    let clauses: Vec<String> = excludes
        .iter()
        .map(|raw| raw.trim_end_matches('/'))
        .filter(|pat| is_find_name_prunable(pat))
        .map(|pat| format!("-name $'{}'", shell_escape_dollar_single(pat)))
        .collect();
    let prune = if clauses.is_empty() {
        String::new()
    } else {
        format!(
            "! -path . -type d \\( {} \\) -prune -o ",
            clauses.join(" -o ")
        )
    };
    format!(
        "cd $'{escaped_root}' || exit 2; LC_ALL=C find . {prune}! -type d -printf '%y\\t%s\\t%T@\\t%p\\0'"
    )
}

/// List a remote tree with entry kind+size+mtime in one `find -printf` over SSH.
pub async fn discover_remote_with_meta(
    host: &str,
    remote_root: &str,
    excludes: &[String],
) -> Result<Discovery, Box<dyn std::error::Error>> {
    // `! -type d`, NOT `-type f`: symlinks, FIFOs, sockets, and devices must be
    // surfaced with `%y` so unsupported kinds increment `omitted` instead of
    // silently disappearing. `LC_ALL=C` guarantees deterministic diagnostics
    // for `stderr_indicates_walk_error`, `-prune` skips excluded directories
    // before descent (matching local walk + rsync), and `cd ... || exit 2`
    // separates missing/unreadable root (exit 2, fatal) from partial `find`
    // traversal errors (exit 1).
    let cmd = build_remote_find_cmd(remote_root, excludes);
    let output = tokio::process::Command::new("ssh")
        .arg(host)
        .arg(cmd)
        .output()
        .await?;
    interpret_remote_listing(
        host,
        remote_root,
        output.status.code(),
        &output.stdout,
        &output.stderr,
        excludes,
    )
}

enum RemoteRecord {
    Entry(PathBuf, FileMeta),
    Excluded,
    Omitted,
}

fn parse_size_mtime_path(size: &str, mtime: &str, path: &str) -> Option<(PathBuf, FileMeta)> {
    let size = size.parse::<u64>().ok()?;
    // %T@ is "secs.nanos" — truncate to whole seconds.
    let mtime = mtime.split('.').next()?.parse::<i64>().ok()?;
    let rel = path.strip_prefix("./").unwrap_or(path);
    if rel.is_empty() {
        return None;
    }
    Some((PathBuf::from(rel), FileMeta { size, mtime }))
}

fn parse_typed_remote_record(kind: &str, tail: &str, excludes: &[String]) -> RemoteRecord {
    let mut rest = tail.splitn(3, '\t');
    let (Some(size), Some(mtime), Some(path)) = (rest.next(), rest.next(), rest.next()) else {
        return RemoteRecord::Omitted;
    };
    let rel = path.strip_prefix("./").unwrap_or(path);
    if !rel.is_empty() && is_excluded(Path::new(rel), excludes) {
        return RemoteRecord::Excluded;
    }
    if kind != "f" && kind != "l" {
        return RemoteRecord::Omitted;
    }
    match parse_size_mtime_path(size, mtime, path) {
        Some((p, m)) => RemoteRecord::Entry(p, m),
        None => RemoteRecord::Omitted,
    }
}

fn parse_legacy_remote_record(size: &str, tail: &str, excludes: &[String]) -> RemoteRecord {
    let mut rest = tail.splitn(2, '\t');
    let (Some(mtime), Some(path)) = (rest.next(), rest.next()) else {
        return RemoteRecord::Omitted;
    };
    match parse_size_mtime_path(size, mtime, path) {
        Some((p, _)) if is_excluded(&p, excludes) => RemoteRecord::Excluded,
        Some((p, m)) => RemoteRecord::Entry(p, m),
        None => RemoteRecord::Omitted,
    }
}

fn parse_remote_record(entry: &[u8], excludes: &[String]) -> RemoteRecord {
    let Ok(s) = std::str::from_utf8(entry) else {
        return RemoteRecord::Omitted;
    };
    let mut probe = s.splitn(2, '\t');
    let (Some(first), Some(tail)) = (probe.next(), probe.next()) else {
        return RemoteRecord::Omitted;
    };
    if first.len() == 1 && !first.as_bytes()[0].is_ascii_digit() {
        parse_typed_remote_record(first, tail, excludes)
    } else {
        parse_legacy_remote_record(first, tail, excludes)
    }
}

/// Parse NUL-terminated `[kind\t]size\tmtime\t./path` records into a [`Discovery`].
/// Non-UTF-8 records fail closed as `omitted` (because `--exclude` glob patterns
/// cannot be evaluated safely against invalid UTF-8 bytes), and every malformed
/// non-empty record or non-excluded unsupported entry kind increments `omitted`.
pub fn parse_remote_meta_output(stdout: &[u8], excludes: &[String]) -> Discovery {
    let mut out = Discovery::default();
    for entry in stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        match parse_remote_record(entry, excludes) {
            RemoteRecord::Entry(path, meta) => {
                out.meta.insert(path, meta);
            }
            RemoteRecord::Excluded => {}
            RemoteRecord::Omitted => {
                out.omitted = out.omitted.saturating_add(1);
            }
        }
    }
    out
}

/// Set a local file's mtime to `secs` epoch seconds (best-effort).
pub fn set_local_mtime(path: &Path, secs: i64) -> std::io::Result<()> {
    let t = UNIX_EPOCH + Duration::from_secs(u64::try_from(secs.max(0)).unwrap_or(0));
    std::fs::File::options()
        .write(true)
        .open(path)?
        .set_modified(t)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn parse_meta_reads_size_mtime_path_and_truncates_subsecond() {
        let raw = b"1024\t1700000000.500\t./a.txt\x00\t\t\x00512\t1699999999\t./sub/b.bin\0";
        let d = parse_remote_meta_output(raw, &[]);
        assert_eq!(d.meta.len(), 2);
        assert_eq!(
            d.omitted, 1,
            "the malformed `\\t\\t` record must set omitted"
        );
        assert_eq!(
            d.meta[&PathBuf::from("a.txt")],
            FileMeta {
                size: 1024,
                mtime: 1_700_000_000
            }
        );
        assert_eq!(
            d.meta[&PathBuf::from("sub/b.bin")],
            FileMeta {
                size: 512,
                mtime: 1_699_999_999
            }
        );
    }

    #[test]
    fn parse_meta_counts_malformed_and_unsupported_records_as_omitted() {
        // missing fields, non-numeric size, non-numeric mtime, invalid UTF-8,
        // empty relative path (`./`), and unsupported entry kinds (FIFO `p`,
        // socket `s`) all increment omitted.
        let raw = b"notanumber\t123\t./x\0\0only-one-field\0f\t10\tbadtime\t./t\0f\t1\t1700000000\t./\0p\t0\t1700000000\t./fifo\0s\t0\t1700000000\t./sock\0\xff\xfe\0f\t42\t1700000001.9\t./ok\ttab.txt\0l\t3\t1700000002\t./lnk\0";
        let d = parse_remote_meta_output(raw, &[]);
        assert_eq!(d.meta.len(), 2);
        assert_eq!(
            d.meta[&PathBuf::from("ok\ttab.txt")],
            FileMeta {
                size: 42,
                mtime: 1_700_000_001
            }
        );
        assert_eq!(
            d.meta[&PathBuf::from("lnk")],
            FileMeta {
                size: 3,
                mtime: 1_700_000_002
            }
        );
        assert_eq!(d.omitted, 7);

        // Excluded unsupported entries (FIFO/socket) and excluded files do NOT set omitted.
        let excludes = vec!["ignored".to_string(), "*.fifo".to_string()];
        let excl_raw = b"p\t0\t1700000000\t./ignored/pipe\0s\t0\t1700000000\t./a.fifo\0f\t5\t1700000000\t./keep.txt\x0010\t1700000000\t./ignored/legacy.txt\0";
        let excl = parse_remote_meta_output(excl_raw, &excludes);
        assert_eq!(excl.omitted, 0);
        assert_eq!(excl.meta.len(), 1);
        assert!(excl.meta.contains_key(&PathBuf::from("keep.txt")));
    }

    #[test]
    fn interpret_remote_listing_handles_clean_partial_and_fatal_exit_codes() {
        let good = b"f\t12\t1700000000.0\t./a.txt\0";
        let ok = interpret_remote_listing("h", "/r", Some(0), good, b"", &[]).unwrap();
        assert_eq!(ok.meta.len(), 1);
        assert_eq!(ok.omitted, 0);

        // GNU find exit 1: partial listing sets omitted >= 1 while keeping readable entries.
        let partial = interpret_remote_listing(
            "h",
            "/r",
            Some(1),
            good,
            b"find: './secret': Permission denied",
            &[],
        )
        .unwrap();
        assert_eq!(partial.meta.len(), 1);
        assert_eq!(partial.omitted, 1);

        // Exit 1 with empty stdout AND walk/permission stderr still sets omitted == 1.
        let empty_partial = interpret_remote_listing(
            "h",
            "/r",
            Some(1),
            b"",
            b"find: './secret': Permission denied",
            &[],
        )
        .unwrap();
        assert!(empty_partial.meta.is_empty());
        assert_eq!(empty_partial.omitted, 1);

        // Non-GNU find rejecting -printf (exit 1, empty stdout, usage stderr) is FATAL Err.
        assert!(interpret_remote_listing(
            "h",
            "/r",
            Some(1),
            b"",
            b"find: -printf: unknown primary or operator",
            &[],
        )
        .is_err());

        // Exit 2 (cd failed / missing root), 255 (SSH error), and signal (None) are fatal.
        assert!(interpret_remote_listing("h", "/r", Some(2), b"", b"no such dir", &[]).is_err());
        assert!(interpret_remote_listing("h", "/r", Some(255), b"", b"ssh failed", &[]).is_err());
        assert!(interpret_remote_listing("h", "/r", None, b"", b"killed", &[]).is_err());
    }

    #[cfg(unix)]
    struct ModeGuard {
        path: PathBuf,
        mode: u32,
    }

    #[cfg(unix)]
    impl Drop for ModeGuard {
        fn drop(&mut self) {
            use std::os::unix::fs::PermissionsExt;
            let _ =
                std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(self.mode));
        }
    }

    #[cfg(unix)]
    fn run_find_cmd(
        base: &Path,
        excludes: &[String],
        drop_to_nobody: bool,
    ) -> (Option<i32>, Discovery) {
        use std::os::unix::process::CommandExt;

        let cmd = build_remote_find_cmd(&base.to_string_lossy(), excludes);
        let mut proc = std::process::Command::new("bash");
        proc.arg("-c").arg(&cmd);
        if drop_to_nobody {
            proc.uid(65534).gid(65534);
        }
        let out = proc.output().expect("run bash find command");
        let disc = interpret_remote_listing(
            "local",
            &base.to_string_lossy(),
            out.status.code(),
            &out.stdout,
            &out.stderr,
            excludes,
        )
        .unwrap();
        (out.status.code(), disc)
    }

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    #[cfg(unix)]
    fn stage_agreement_fixture(base: &Path) {
        for dir in ["secret", "sub/skip", ".hidden", "q", "build", "a", "[a-z]"] {
            std::fs::create_dir_all(base.join(dir)).unwrap();
        }
        for (rel, body) in [
            ("keep.txt", b"ok".as_slice()),
            ("secret/hidden.txt", b"no"),
            ("sub/skip/x.txt", b"stay"),
            ("sub/foo.o", b"obj"),
            ("sub/bar.txt", b"bar"),
            (".hidden/inside.txt", b"dot"),
            ("q/in_q.txt", b"one"),
            ("build/out.txt", b"bld"),
            ("a/letter.txt", b"ltr"),
            ("[a-z]/literal.txt", b"lit"),
        ] {
            std::fs::write(base.join(rel), body).unwrap();
        }
        for dir in [
            "", "secret", "sub", "sub/skip", ".hidden", "q", "build", "a", "[a-z]",
        ] {
            set_mode(&base.join(dir), 0o755);
        }
        for rel in [
            "keep.txt",
            "secret/hidden.txt",
            "sub/skip/x.txt",
            "sub/foo.o",
            "sub/bar.txt",
            ".hidden/inside.txt",
            "q/in_q.txt",
            "build/out.txt",
            "a/letter.txt",
            "[a-z]/literal.txt",
        ] {
            set_mode(&base.join(rel), 0o644);
        }
    }

    #[cfg(unix)]
    fn assert_local_remote_agree(base: &Path, pat: &str, drop_to_nobody: bool) -> Discovery {
        let excludes = vec![pat.to_string()];
        let local = discover_local_with_meta(base, &excludes).unwrap();
        let (code, remote) = run_find_cmd(base, &excludes, drop_to_nobody);
        assert_eq!(code, Some(0), "remote find failed for exclude {pat:?}");
        assert_eq!(local.omitted, 0, "local omitted for exclude {pat:?}");
        assert_eq!(remote.omitted, 0, "remote omitted for exclude {pat:?}");
        assert_eq!(
            local.meta, remote.meta,
            "local vs remote mismatch for exclude {pat:?}"
        );
        local
    }

    #[cfg(unix)]
    fn assert_dot_and_qmark_do_not_prune_root(base: &Path, drop_to_nobody: bool) {
        let hidden = base.join(".hidden");
        set_mode(&hidden, 0o000);
        let restore_hidden = ModeGuard {
            path: hidden,
            mode: 0o755,
        };
        let (dot_code, dot_disc) = run_find_cmd(base, &[".*".to_string()], drop_to_nobody);
        assert_eq!(dot_code, Some(0));
        assert_eq!(dot_disc.omitted, 0);
        assert!(dot_disc.meta.contains_key(Path::new("keep.txt")));
        assert!(!dot_disc.meta.contains_key(Path::new(".hidden/inside.txt")));

        let q_dir = base.join("q");
        set_mode(&q_dir, 0o000);
        let restore_q = ModeGuard {
            path: q_dir,
            mode: 0o755,
        };
        let (both_code, both_disc) =
            run_find_cmd(base, &[".*".to_string(), "?".to_string()], drop_to_nobody);
        assert_eq!(both_code, Some(0));
        assert_eq!(both_disc.omitted, 0);
        assert!(both_disc.meta.contains_key(Path::new("keep.txt")));
        assert!(!both_disc.meta.contains_key(Path::new(".hidden/inside.txt")));
        assert!(!both_disc.meta.contains_key(Path::new("q/in_q.txt")));

        drop(restore_hidden);
        let (q_code, q_disc) = run_find_cmd(base, &["?".to_string()], drop_to_nobody);
        assert_eq!(q_code, Some(0));
        assert_eq!(q_disc.omitted, 0);
        assert!(q_disc.meta.contains_key(Path::new("keep.txt")));
        assert!(!q_disc.meta.contains_key(Path::new("q/in_q.txt")));
        drop(restore_q);
    }

    #[cfg(unix)]
    fn assert_all_pattern_agreements(base: &Path, drop_to_nobody: bool) {
        let sub_skip = assert_local_remote_agree(base, "sub/skip", drop_to_nobody);
        assert!(sub_skip.meta.contains_key(Path::new("sub/skip/x.txt")));

        let sub_obj = assert_local_remote_agree(base, "sub/*.o", drop_to_nobody);
        assert!(!sub_obj.meta.contains_key(Path::new("sub/foo.o")));
        assert!(sub_obj.meta.contains_key(Path::new("sub/bar.txt")));

        let lead_slash = assert_local_remote_agree(base, "/build", drop_to_nobody);
        assert!(lead_slash.meta.contains_key(Path::new("build/out.txt")));

        let bracket = assert_local_remote_agree(base, "[a-z]", drop_to_nobody);
        assert!(bracket.meta.contains_key(Path::new("a/letter.txt")));
        assert!(!bracket.meta.contains_key(Path::new("[a-z]/literal.txt")));

        let slash_dir = assert_local_remote_agree(base, "secret/", drop_to_nobody);
        assert!(!slash_dir.meta.contains_key(Path::new("secret/hidden.txt")));
        assert!(slash_dir.meta.contains_key(Path::new("keep.txt")));
    }

    #[test]
    #[cfg(unix)]
    fn build_remote_find_cmd_prunes_excluded_unreadable_dirs() {
        let plain_cmd = build_remote_find_cmd("/data/src", &[]);
        assert!(plain_cmd.contains("LC_ALL=C find . ! -type d"));
        assert!(!plain_cmd.contains("-prune"));

        // Slash-bearing, bracket, and backslash patterns must never generate -prune clauses.
        for non_prunable in ["sub/skip", "sub/*.o", "/build", "[a-z]", "a\\b", ""] {
            let cmd = build_remote_find_cmd("/data/src", &[non_prunable.to_string()]);
            assert!(
                !cmd.contains("-prune"),
                "pattern {non_prunable:?} must not emit -prune: {cmd}"
            );
            assert!(
                !cmd.contains("-path $'./"),
                "pattern {non_prunable:?} must not emit -path prune: {cmd}"
            );
        }

        let base = std::env::temp_dir().join(format!(
            "copia-find-prune-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&base);
        stage_agreement_fixture(&base);

        // Enforce chmod 000 on `secret` (dropping bash to uid/gid 65534 under uid 0).
        let secret = base.join("secret");
        set_mode(&secret, 0o000);
        let restore_secret = ModeGuard {
            path: secret.clone(),
            mode: 0o755,
        };
        let drop_to_nobody = std::fs::read_dir(&secret).is_ok();

        // Positive control: without excluding `secret`, remote find hits permission denied (exit 1, omitted >= 1).
        let (unexcl_code, unexcl_disc) = run_find_cmd(&base, &[], drop_to_nobody);
        assert_eq!(unexcl_code, Some(1));
        assert!(unexcl_disc.omitted >= 1);

        // With `secret/` excluded and `sub/skip` (slash-bearing) present:
        // `secret` is pruned (exit 0, omitted 0), while `sub/skip/x.txt` is NOT pruned.
        let excludes = vec![String::new(), "secret/".to_string(), "sub/skip".to_string()];
        let cmd = build_remote_find_cmd(&base.to_string_lossy(), &excludes);
        assert!(cmd.contains("! -path . -type d \\( -name $'secret' \\) -prune -o "));
        assert!(!cmd.contains("-path $'./sub/skip'"));
        let (code, disc) = run_find_cmd(&base, &excludes, drop_to_nobody);
        assert_eq!(code, Some(0));
        assert_eq!(disc.omitted, 0);
        assert!(disc.meta.contains_key(Path::new("keep.txt")));
        assert!(disc.meta.contains_key(Path::new("sub/skip/x.txt")));
        assert!(!disc.meta.contains_key(Path::new("secret/hidden.txt")));

        drop(restore_secret);
        assert_dot_and_qmark_do_not_prune_root(&base, drop_to_nobody);
        assert_all_pattern_agreements(&base, drop_to_nobody);
        let _ = std::fs::remove_dir_all(&base);
    }

    fn assert_slash_exclude_suppresses_stat_err(base: &Path) {
        std::fs::create_dir_all(base.join("sub")).unwrap();
        let sub_fail = base.join("sub/statfail.txt");
        std::fs::write(&sub_fail, b"fail").unwrap();
        let slash_excl = walk_local_meta_with(
            base,
            &["unreadable".to_string(), "sub/statfail.txt".to_string()],
            read_dir_paths,
            |p| {
                if p == sub_fail {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "injected slash-excluded stat failure",
                    ));
                }
                std::fs::symlink_metadata(p)
            },
        )
        .unwrap();
        assert_eq!(slash_excl.omitted, 0);
        assert!(slash_excl.meta.contains_key(Path::new("good.txt")));
        assert!(!slash_excl.meta.contains_key(Path::new("sub/statfail.txt")));
    }

    #[test]
    fn walk_local_meta_sets_omitted_on_walk_error_entry_error_and_stat_failure() {
        let base = std::env::temp_dir().join(format!(
            "copia-walk-omit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("unreadable")).unwrap();
        std::fs::write(base.join("good.txt"), b"ok").unwrap();
        std::fs::write(base.join("statfail.txt"), b"fail").unwrap();

        let unreadable_dir = base.join("unreadable");
        let statfail_path = base.join("statfail.txt");
        let outside_path = PathBuf::from("/outside-copia-root.txt");
        let good_path = base.join("good.txt");
        let root_copy = base.clone();

        let d = walk_local_meta_with(
            &base,
            &[],
            |dir| {
                if dir == unreadable_dir {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "injected subdir walk error",
                    ));
                }
                let mut entries = read_dir_paths(dir)?;
                if dir == root_copy {
                    entries.push(Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "injected dir entry error",
                    )));
                    entries.push(Ok(outside_path.clone()));
                }
                Ok(entries)
            },
            |p| {
                if p == statfail_path {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "injected stat failure",
                    ));
                }
                if p == outside_path {
                    return std::fs::symlink_metadata(&good_path);
                }
                std::fs::symlink_metadata(p)
            },
        )
        .unwrap();

        assert_eq!(d.meta.len(), 1);
        assert!(d.meta.contains_key(&PathBuf::from("good.txt")));
        // 1 subdir walk error + 1 dir entry error + 1 stat failure + 1 strip_prefix error = 4 omissions.
        assert_eq!(d.omitted, 4);

        // Excluding both `unreadable` and `statfail.txt` prevents both from setting omitted.
        let excluded = walk_local_meta_with(
            &base,
            &["unreadable".to_string(), "statfail.txt".to_string()],
            |dir| {
                if dir == unreadable_dir {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "must not descend into excluded dir",
                    ));
                }
                read_dir_paths(dir)
            },
            |p| {
                if p == statfail_path {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "must not stat excluded file",
                    ));
                }
                std::fs::symlink_metadata(p)
            },
        )
        .unwrap();
        assert_eq!(excluded.omitted, 0);
        assert_eq!(excluded.meta.len(), 1);
        assert!(excluded.meta.contains_key(&PathBuf::from("good.txt")));

        // Slash-bearing exclude does NOT prune before stat, yet still suppresses stat Err on matched path.
        assert_slash_exclude_suppresses_stat_err(&base);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    #[cfg(unix)]
    fn discover_local_with_meta_omits_uncarriable_kinds_without_blocking() {
        use std::os::unix::net::UnixListener;
        let base = std::env::temp_dir().join(format!(
            "copia-meta-kinds-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("regular.txt"), b"hello").unwrap();
        std::os::unix::fs::symlink("regular.txt", base.join("link")).unwrap();
        let made_fifo = std::process::Command::new("mkfifo")
            .arg(base.join("pipe"))
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        assert!(made_fifo, "mkfifo must succeed to test FIFO omission");
        let _sock = UnixListener::bind(base.join("sock")).expect("unix socket bind must succeed");

        let d = discover_local_with_meta(&base, &[]).unwrap();
        assert!(d.meta.contains_key(&PathBuf::from("regular.txt")));
        assert!(d.meta.contains_key(&PathBuf::from("link")));
        assert!(!d.meta.contains_key(&PathBuf::from("pipe")));
        assert!(!d.meta.contains_key(&PathBuf::from("sock")));
        assert_eq!(d.omitted, 2);

        // Excluding `pipe` and `sock` leaves 0 omissions.
        let excl =
            discover_local_with_meta(&base, &["pipe".to_string(), "sock".to_string()]).unwrap();
        assert_eq!(excl.omitted, 0);
        assert_eq!(excl.meta.len(), 2);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn discover_local_meta_and_set_mtime_roundtrip() {
        let base = std::env::temp_dir().join(format!("copia-meta-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("d")).unwrap();
        std::fs::write(base.join("d/f"), b"hello").unwrap();
        let d = discover_local_with_meta(&base, &[]).unwrap();
        assert_eq!(d.omitted, 0);
        assert_eq!(d.meta[&PathBuf::from("d/f")].size, 5);
        // set + read back the mtime at 1s granularity
        set_local_mtime(&base.join("d/f"), 1_600_000_000).unwrap();
        let d2 = discover_local_with_meta(&base, &[]).unwrap();
        assert_eq!(d2.omitted, 0);
        assert_eq!(d2.meta[&PathBuf::from("d/f")].mtime, 1_600_000_000);
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A FIFO must fingerprint as `Other` — and must NOT be opened.
    ///
    /// This is the test that would have caught the original defect. Opening a
    /// FIFO for reading BLOCKS until a writer appears, which is exactly why the
    /// walk skipped these kinds, and skipping them is what made a lost FIFO read
    /// as agreement. The `timeout` here is load-bearing: without it a regression
    /// that opens the pipe hangs the SUITE rather than failing it, and a hung
    /// test is indistinguishable from a slow one.
    #[test]
    #[cfg(unix)]
    fn a_fifo_fingerprints_by_kind_and_never_blocks() {
        let base = std::env::temp_dir().join(format!(
            "copia-fifo-fp-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&base).unwrap();
        let fifo = base.join("pipe");
        let made = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !made {
            let _ = std::fs::remove_dir_all(&base);
            return;
        }

        let (tx, rx) = std::sync::mpsc::channel();
        let probe = fifo;
        std::thread::spawn(move || {
            let _ = tx.send(fingerprint_path(&probe).map(|f| f.ftype));
        });
        let got = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("fingerprint_path BLOCKED on a FIFO — it must classify without opening");

        assert_eq!(got.unwrap(), FileType::Other);
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Each kind gets its own tag, so two different kinds never fingerprint
    /// alike. Collapsing them would make a socket-where-a-FIFO-was read as
    /// identical — the same omission defect one level down.
    #[test]
    #[cfg(unix)]
    fn distinct_entry_kinds_get_distinct_tags() {
        use std::os::unix::net::UnixListener;
        let base = std::env::temp_dir().join(format!(
            "copia-kindtag-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&base).unwrap();
        let fifo = base.join("f");
        let made = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        let sock = UnixListener::bind(base.join("s")).ok();

        if made && sock.is_some() {
            let ft_fifo = std::fs::symlink_metadata(&fifo).unwrap().file_type();
            let ft_sock = std::fs::symlink_metadata(base.join("s"))
                .unwrap()
                .file_type();
            assert_eq!(kind_tag(ft_fifo), "fifo");
            assert_eq!(kind_tag(ft_sock), "socket");
            assert_ne!(
                fingerprint_path(&fifo).unwrap().blake3,
                fingerprint_path(&base.join("s")).unwrap().blake3,
                "a FIFO and a socket fingerprint alike — one could replace the other silently"
            );
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}
