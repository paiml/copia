//! Incremental recursive sync — the rsync-style quick check (skip files whose
//! size AND mtime match), atomic temp-file+rename delivery, mtime preservation,
//! `--delete` mirroring, `--exclude` filtering, and `--dry-run` — across all
//! three directions (push local->remote, pull remote->local, local->local).
//!
//! Built on `plan` (pure diff) + `meta` (both-sides metadata) + the `dir_sync`
//! and `transfer` primitives. This is the L1 foundation the bidirectional (L2)
//! reconciler and the hub daemon (L3) build on: both start from the same
//! `MetaMap` diff and reuse atomic delivery for concurrency-safe writes.

use super::dir_sync::{create_local_dirs, transfer_file_from_remote, TransferProgress};
use super::meta::{
    discover_local_with_meta, discover_remote_with_meta, set_local_mtime, Discovery,
};
use super::plan::{build_plan, MetaMap, SyncPlan};
use super::remote_exec::remote_exec;
use super::transfer::{
    collect_dirs, create_remote_dirs, format_bytes, join_handles, transfer_file_to_remote,
    transfer_speed,
};
use super::FileLocation;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Semaphore;

/// Knobs for one incremental sync run.
pub struct SyncOptions {
    pub jobs: usize,
    pub verbose: bool,
    pub dry_run: bool,
    pub delete: bool,
    pub excludes: Vec<String>,
}

#[derive(Clone, Copy)]
enum Dir {
    Push,
    Pull,
}

/// Entry point: resolve the direction from the endpoints and run the plan.
pub async fn run_sync_recursive(
    source: FileLocation,
    dest: FileLocation,
    opts: SyncOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    match (source, dest) {
        (FileLocation::Local(local), FileLocation::Remote { host, path }) => {
            run_remote(Dir::Push, &host, &path, &local, &opts).await
        }
        (FileLocation::Remote { host, path }, FileLocation::Local(local)) => {
            run_remote(Dir::Pull, &host, &path, &local, &opts).await
        }
        (FileLocation::Local(from), FileLocation::Local(to)) => run_local(&from, &to, &opts).await,
        _ => Err("Recursive sync supports local->remote, local->local, and remote->local (not remote->remote)".into()),
    }
}

/// Append `.copia-tmp` to a path (unique per destination; never collides the way
/// `with_extension` would). The atomic-delivery staging name.
fn tmp_path(dst: &Path) -> PathBuf {
    let mut s = dst.as_os_str().to_owned();
    s.push(".copia-tmp");
    PathBuf::from(s)
}

fn omission_error(omitted: usize, delete_vetoed: bool) -> Box<dyn std::error::Error> {
    let suffix = if delete_vetoed {
        " (deletions vetoed)"
    } else {
        ""
    };
    format!("{omitted} source entry/entries omitted{suffix}").into()
}

fn check_early_exit(
    src_len: usize,
    plan: &SyncPlan,
    omitted: usize,
    dry_run: bool,
) -> Option<Result<(), Box<dyn std::error::Error>>> {
    if dry_run {
        return Some(if omitted > 0 {
            Err(omission_error(omitted, plan.delete_vetoed))
        } else {
            Ok(())
        });
    }
    if plan.transfer.is_empty() && plan.delete.is_empty() && omitted == 0 {
        println!("Already up to date ({src_len} files).");
        return Some(Ok(()));
    }
    None
}

fn extract_dst_meta(res: Result<Discovery, Box<dyn std::error::Error>>, label: &str) -> MetaMap {
    match res {
        Ok(d) => {
            if d.omitted > 0 {
                eprintln!(
                    "Warning: destination scan of {label} omitted {} entry/entries \
                     (fail-safe: omitted destination paths are never deleted)",
                    d.omitted
                );
            }
            d.meta
        }
        Err(e) => {
            eprintln!("Note: destination scan of {label} unavailable ({e}); treating as empty");
            MetaMap::new()
        }
    }
}

/// Emit the quick-check summary; in dry-run also list every planned action.
fn print_plan(plan: &SyncPlan, omitted: usize, dry_run: bool) {
    if plan.delete_vetoed {
        eprintln!(
            "Plan: {} to transfer, {} unchanged (skipped), 0 to delete (vetoed: {} omitted)",
            plan.transfer.len(),
            plan.skipped,
            omitted
        );
    } else if omitted > 0 {
        eprintln!(
            "Plan: {} to transfer, {} unchanged (skipped), {} to delete ({} omitted)",
            plan.transfer.len(),
            plan.skipped,
            plan.delete.len(),
            omitted
        );
    } else {
        eprintln!(
            "Plan: {} to transfer, {} unchanged (skipped), {} to delete",
            plan.transfer.len(),
            plan.skipped,
            plan.delete.len()
        );
    }
    if dry_run {
        for p in &plan.transfer {
            println!("send   {}", p.display());
        }
        for p in &plan.delete {
            println!("delete {}", p.display());
        }
        println!("(dry run) nothing was modified");
    }
}

fn report_outcome(
    failed: u64,
    omitted: usize,
    delete_vetoed: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let suffix = if delete_vetoed {
        " (deletions vetoed)"
    } else {
        ""
    };
    match (failed, omitted) {
        (0, 0) => Ok(()),
        (f, 0) => Err(format!("{f} file(s) failed to transfer").into()),
        (0, o) => Err(omission_error(o, delete_vetoed)),
        (f, o) => Err(format!(
            "{f} file(s) failed to transfer, {o} source entry/entries omitted{suffix}"
        )
        .into()),
    }
}

/// How many stale files a delete step removed. `None` after a failed remote
/// delete: `rm -f` removes what it can and only reports the failures, so a
/// partial run has deleted some files and the count is unknown, not zero.
/// A vetoed delete never ran, so it removed exactly zero files whatever was
/// planned.
fn deleted_count(planned: usize, vetoed: bool, delete: &Result<(), String>) -> Option<usize> {
    if vetoed {
        return Some(0);
    }
    delete.as_ref().ok().map(|()| planned)
}

/// The local delete count for a finished plan: the same rule as the remote
/// path, so a vetoed local delete reports `Some(0)`, never the planned count.
fn local_deleted_count(plan: &SyncPlan) -> Option<usize> {
    deleted_count(plan.delete.len(), plan.delete_vetoed, &Ok(()))
}

/// The `Complete:` summary line (without its leading newline).
fn complete_line(
    sent: u64,
    skipped: usize,
    deleted: Option<usize>,
    failed: u64,
    omitted: usize,
) -> String {
    let deleted = deleted.map_or_else(
        || "delete count unknown".to_string(),
        |n| format!("{n} deleted"),
    );
    format!(
        "Complete: {sent} sent, {skipped} skipped, {deleted}, {failed} failed, {omitted} omitted"
    )
}

/// Final report; errors if any file failed to transfer or any source entry was omitted.
#[allow(clippy::too_many_arguments)]
fn report(
    start: Instant,
    progress: &TransferProgress,
    plan: &SyncPlan,
    deleted: Option<usize>,
    omitted: usize,
    src_desc: &str,
    dst_desc: &str,
    verbose: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let elapsed = start.elapsed();
    let tx = progress.bytes();
    println!(
        "\n{}",
        complete_line(
            progress.done(),
            plan.skipped,
            deleted,
            progress.failed(),
            omitted
        )
    );
    println!(
        "Transferred {} in {:.1}s ({}/s)",
        format_bytes(tx),
        elapsed.as_secs_f64(),
        format_bytes(transfer_speed(tx, elapsed))
    );
    if verbose {
        eprintln!("{src_desc} -> {dst_desc}");
    }
    report_outcome(progress.failed(), omitted, plan.delete_vetoed)
}

/// The `(source, destination)` labels for this direction, as an operator sees
/// them in the scan line and in the final report.
fn endpoint_descriptions(
    dir: Dir,
    host: &str,
    remote_root: &str,
    local_root: &Path,
) -> (String, String) {
    match dir {
        Dir::Push => (
            local_root.display().to_string(),
            format!("{host}:{remote_root}"),
        ),
        Dir::Pull => (
            format!("{host}:{remote_root}"),
            local_root.display().to_string(),
        ),
    }
}

/// Both sides' metadata, as `(source, destination)`.
///
/// Source drives transfers; destination drives skip + delete. A missing dest
/// (first sync) yields an empty map, so every source file is new.
/// Resolve each `?` into a binding BEFORE any await so no error-carrying
/// temporary is held across it (keeps the future `Send`).
async fn discover_both(
    dir: Dir,
    host: &str,
    remote_root: &str,
    local_root: &Path,
) -> Result<(Discovery, MetaMap), Box<dyn std::error::Error>> {
    match dir {
        Dir::Push => {
            let local = discover_local_with_meta(local_root)?;
            let remote_label = format!("{host}:{remote_root}");
            let remote = extract_dst_meta(
                discover_remote_with_meta(host, remote_root).await,
                &remote_label,
            );
            Ok((local, remote))
        }
        Dir::Pull => {
            let remote = discover_remote_with_meta(host, remote_root).await?;
            let local_label = local_root.display().to_string();
            let local = extract_dst_meta(discover_local_with_meta(local_root), &local_label);
            Ok((remote, local))
        }
    }
}

/// Create the destination-side directories this transfer needs.
async fn create_transfer_dirs(
    dir: Dir,
    host: &str,
    remote_root: &str,
    local_root: &Path,
    dirs: &[PathBuf],
) -> Result<(), Box<dyn std::error::Error>> {
    match dir {
        Dir::Push => create_remote_dirs(host, remote_root, dirs).await,
        Dir::Pull => create_local_dirs(local_root, dirs),
    }
}

/// Deliver one file in this direction: push streams it up over SSH, pull
/// streams it down into a temp sibling and renames it into place.
async fn deliver_one(
    dir: Dir,
    host: &str,
    remote_file: &str,
    local_file: &Path,
    mtime: Option<i64>,
) -> Result<u64, String> {
    match dir {
        Dir::Push => transfer_file_to_remote(local_file, host, remote_file, mtime).await,
        Dir::Pull => deliver_pull(host, remote_file, local_file, mtime).await,
    }
}

/// Spawn one task per planned file, `jobs`-limited by a shared semaphore.
/// Returns the handles in plan order plus the counters every task writes into.
#[allow(clippy::cast_possible_truncation)]
fn spawn_transfers(
    dir: Dir,
    host: &str,
    remote_root: &str,
    local_root: &Path,
    transfer: &[PathBuf],
    src_meta: &MetaMap,
    jobs: usize,
) -> (Vec<tokio::task::JoinHandle<()>>, TransferProgress) {
    let semaphore = Arc::new(Semaphore::new(jobs));
    let progress = TransferProgress::new(transfer.len() as u64);
    let mut handles = Vec::with_capacity(transfer.len());
    for rel in transfer {
        let mtime = src_meta.get(rel).map(|m| m.mtime);
        let remote_file = format!("{}/{}", remote_root, rel.display());
        let local_file = local_root.join(rel);
        let host = host.to_string();
        let sem = Arc::clone(&semaphore);
        let prog = progress.clone();
        let rel_disp = rel.display().to_string();
        handles.push(tokio::spawn(async move {
            let _permit = sem.acquire().await;
            match deliver_one(dir, &host, &remote_file, &local_file, mtime).await {
                Ok(size) => prog.record_ok(size),
                Err(e) => prog.record_err(&rel_disp, &e),
            }
        }));
    }
    (handles, progress)
}

async fn run_remote(
    dir: Dir,
    host: &str,
    remote_root: &str,
    local_root: &Path,
    opts: &SyncOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let (src_desc, dst_desc) = endpoint_descriptions(dir, host, remote_root, local_root);
    eprintln!("Scanning {src_desc} and {dst_desc}...");

    let (src_scan, dst_meta) = discover_both(dir, host, remote_root, local_root).await?;
    let src_meta = src_scan.meta;
    let omitted = src_scan.omitted;
    // Empty source short-circuits only when no source entries were omitted
    // (and unless mirroring, where an empty clean source deletes stale dest files).
    if src_meta.is_empty() && omitted == 0 && !opts.delete {
        eprintln!("No files found.");
        return Ok(());
    }
    let plan = build_plan(&src_meta, &dst_meta, &opts.excludes, opts.delete, omitted);
    print_plan(&plan, omitted, opts.dry_run);
    if let Some(res) = check_early_exit(src_meta.len(), &plan, omitted, opts.dry_run) {
        return res;
    }

    let dirs = collect_dirs(&plan.transfer);
    create_transfer_dirs(dir, host, remote_root, local_root, &dirs).await?;

    let (handles, progress) = spawn_transfers(
        dir,
        host,
        remote_root,
        local_root,
        &plan.transfer,
        &src_meta,
        opts.jobs,
    );
    join_handles(handles).await;

    let mut delete_result = Ok(());
    if plan.delete_vetoed {
        eprintln!("IO error encountered ({omitted} omitted) — skipping file deletion");
    } else if !plan.delete.is_empty() {
        delete_result =
            apply_remote_deletes(dir, host, remote_root, local_root, &plan.delete).await;
        if let Err(e) = &delete_result {
            eprintln!("Delete failed on the destination: {e}");
        }
    }
    let deleted = deleted_count(plan.delete.len(), plan.delete_vetoed, &delete_result);
    let reported = report(
        start,
        &progress,
        &plan,
        deleted,
        omitted,
        &src_desc,
        &dst_desc,
        opts.verbose,
    );
    match (reported, delete_result.err()) {
        (Err(e), _) => Err(e),
        (Ok(()), Some(e)) => Err(format!("stale-file delete failed: {e}").into()),
        (Ok(()), None) => Ok(()),
    }
}

/// Atomic pull: stream to a `.copia-tmp` sibling, rename into place, set mtime.
async fn deliver_pull(
    host: &str,
    remote_file: &str,
    local_dest: &Path,
    mtime: Option<i64>,
) -> Result<u64, String> {
    let tmp = tmp_path(local_dest);
    let size = transfer_file_from_remote(host, remote_file, &tmp).await?;
    tokio::fs::rename(&tmp, local_dest)
        .await
        .map_err(|e| format!("rename {}: {e}", local_dest.display()))?;
    if let Some(t) = mtime {
        let _ = set_local_mtime(local_dest, t);
    }
    Ok(size)
}

/// Delete the mirror's stale files. Pull deletes locally; push batches one
/// `xargs rm` over SSH.
async fn apply_remote_deletes(
    dir: Dir,
    host: &str,
    remote_root: &str,
    local_root: &Path,
    dels: &[PathBuf],
) -> Result<(), String> {
    match dir {
        Dir::Pull => {
            for rel in dels {
                let _ = std::fs::remove_file(local_root.join(rel));
            }
        }
        Dir::Push => {
            use std::fmt::Write as _;
            let mut list = String::new();
            for rel in dels {
                let _ = writeln!(list, "{}/{}", remote_root, rel.display());
            }
            let mut cmd = tokio::process::Command::from(remote_exec(&[], host));
            cmd.arg("xargs -d '\\n' rm -f --");
            run_remote_rm(cmd, &list).await?;
        }
    }
    eprintln!("Deleted {} stale file(s) on the destination", dels.len());
    Ok(())
}

/// Feed `list` to `cmd` on stdin and require it to exit 0. Production passes
/// `ssh host "xargs -d '\n' rm -f --"`; tests pass a stand-in.
async fn run_remote_rm(mut cmd: tokio::process::Command, list: &str) -> Result<(), String> {
    use tokio::io::AsyncWriteExt;
    let mut child = cmd
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not spawn ssh for remote delete: {e}"))?;
    // Feed stdin and drain stderr at the same time: a child that writes more
    // than a pipe buffer of errors before it has read the whole list blocks on
    // stderr, stops reading stdin, and a sequential write-then-wait deadlocks.
    let stdin = child.stdin.take();
    let feed = async move {
        match stdin {
            Some(mut stdin) => {
                let res = stdin.write_all(list.as_bytes()).await;
                drop(stdin);
                res
            }
            None => Ok(()),
        }
    };
    let (written, waited) = tokio::join!(feed, child.wait_with_output());
    let out = waited.map_err(|e| format!("remote delete did not finish: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "remote delete exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    written.map_err(|e| format!("could not send the delete list over ssh: {e}"))
}

#[allow(clippy::cast_possible_truncation)]
async fn run_local(
    src: &Path,
    dst: &Path,
    opts: &SyncOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    eprintln!("Scanning {} and {}...", src.display(), dst.display());
    let src_scan = discover_local_with_meta(src)?;
    let src_meta = src_scan.meta;
    let omitted = src_scan.omitted;
    if src_meta.is_empty() && omitted == 0 && !opts.delete {
        eprintln!("No files found.");
        return Ok(());
    }
    let dst_label = dst.display().to_string();
    let dst_meta = extract_dst_meta(discover_local_with_meta(dst), &dst_label);
    let plan = build_plan(&src_meta, &dst_meta, &opts.excludes, opts.delete, omitted);
    print_plan(&plan, omitted, opts.dry_run);
    if let Some(res) = check_early_exit(src_meta.len(), &plan, omitted, opts.dry_run) {
        return res;
    }

    // Create EVERY directory in the source, not only the ones that happen to
    // contain a file in this transfer. An empty directory is structure, and an
    // archive that drops it has not faithfully copied the tree even though
    // every byte arrived (infra rsync-differential, `empty-dir` shape).
    // Falls back to the file-derived set if the source cannot be walked, so a
    // discovery failure degrades to the previous behaviour rather than
    // aborting a transfer that would otherwise succeed.
    let all_dirs =
        crate::transfer::discover_local_dirs(src).unwrap_or_else(|_| collect_dirs(&plan.transfer));
    create_local_dirs(dst, &all_dirs)?;
    let semaphore = Arc::new(Semaphore::new(opts.jobs));
    let progress = TransferProgress::new(plan.transfer.len() as u64);
    let mut handles = Vec::with_capacity(plan.transfer.len());
    for rel in &plan.transfer {
        let mtime = src_meta.get(rel).map(|m| m.mtime);
        let s = src.join(rel);
        let d = dst.join(rel);
        let sem = Arc::clone(&semaphore);
        let prog = progress.clone();
        let rel_disp = rel.display().to_string();
        handles.push(tokio::spawn(async move {
            let _permit = sem.acquire().await;
            match deliver_local(&s, &d, mtime).await {
                Ok(size) => prog.record_ok(size),
                Err(e) => prog.record_err(&rel_disp, &e),
            }
        }));
    }
    join_handles(handles).await;

    if plan.delete_vetoed {
        eprintln!("IO error encountered ({omitted} omitted) — skipping file deletion");
    } else if !plan.delete.is_empty() {
        for rel in &plan.delete {
            let _ = std::fs::remove_file(dst.join(rel));
        }
        eprintln!("Deleted {} stale file(s)", plan.delete.len());
    }
    report(
        start,
        &progress,
        &plan,
        local_deleted_count(&plan),
        omitted,
        &src.display().to_string(),
        &dst.display().to_string(),
        opts.verbose,
    )
}

/// Atomic local delivery: write a `.copia-tmp` sibling, rename, set mtime.
///
/// A SYMLINK is recreated as a symlink, never followed. `tokio::fs::copy`
/// dereferences, so the previous version replaced `link -> target` with a second
/// copy of the target's bytes — the link was gone and the tree silently grew.
/// Paired with the walk fix in `transfer::discover_local_files`; either alone
/// leaves `copia verify` disagreeing with what `copia sync` actually wrote.
async fn deliver_local(src: &Path, dst: &Path, mtime: Option<i64>) -> Result<u64, String> {
    if let Ok(md) = tokio::fs::symlink_metadata(src).await {
        let ft = md.file_type();
        // REFUSE what cannot be copied, LOUDLY. Never open it.
        //
        // Making the walk record every entry kind — so `verify` can SEE a
        // FIFO instead of silently agreeing it is absent — means this
        // function now receives paths it must not read. `tokio::fs::copy`
        // on a FIFO BLOCKS until a writer appears. Measured: it hung a sync
        // for ten minutes until the process was killed. A hang is not better
        // than a silent drop; it is the same failure with worse manners.
        //
        // So the entry stays VISIBLE to the walk and this transfer FAILS with
        // a named reason, counted in the run summary — which leaves `verify`
        // reporting the destination as `missing`, the correct refusal.
        if !ft.is_symlink() && !ft.is_file() {
            return Err(format!(
                "{}: copia cannot carry this entry kind (fifo/socket/device); it is \
                 recorded, not skipped, so verify refuses to certify a destination \
                 without it",
                src.display()
            ));
        }
        if md.file_type().is_symlink() {
            let target = tokio::fs::read_link(src)
                .await
                .map_err(|e| format!("read_link {}: {e}", src.display()))?;
            // Replace whatever is there. A stale regular file at this path is
            // exactly what the old dereferencing behaviour left behind.
            let _ = tokio::fs::remove_file(dst).await;
            #[cfg(unix)]
            tokio::fs::symlink(&target, dst)
                .await
                .map_err(|e| format!("symlink {}: {e}", dst.display()))?;
            #[cfg(not(unix))]
            return Err(format!(
                "cannot recreate symlink {} on this platform",
                dst.display()
            ));
            // mtime is deliberately NOT set: on Linux `utimes` follows the link
            // and would stamp the TARGET, mutating a file we were only asked to
            // link to. rsync needs -h/--no-dereference for the same reason.
            return Ok(0);
        }
    }
    let tmp = tmp_path(dst);
    let size = tokio::fs::copy(src, &tmp)
        .await
        .map_err(|e| format!("copy {}: {e}", src.display()))?;
    tokio::fs::rename(&tmp, dst)
        .await
        .map_err(|e| format!("rename {}: {e}", dst.display()))?;
    if let Some(t) = mtime {
        let _ = set_local_mtime(dst, t);
    }
    Ok(size)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// A FIFO must be REFUSED with a named reason — never opened, never hung on.
    ///
    /// Making the walk record every entry kind means this function now receives
    /// paths it must not read. `tokio::fs::copy` on a FIFO blocks until a writer
    /// appears; measured, it hung a real sync for ten minutes. The timeout below
    /// is the assertion: without it a regression hangs the suite instead of
    /// failing it.
    #[cfg(unix)]
    #[tokio::test]
    async fn deliver_local_refuses_a_fifo_instead_of_blocking_on_it() {
        let base = std::env::temp_dir().join(format!(
            "copia-dl-fifo-{}-{}",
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
        let dst = base.join("delivered");

        // A thread + channel rather than tokio::time::timeout: this crate does
        // not enable tokio's `time` feature, and adding a feature for one test
        // assertion is a worse trade than four lines here.
        let (tx, rx) = std::sync::mpsc::channel();
        let (f, d) = (fifo, dst.clone());
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            let _ = tx.send(rt.block_on(deliver_local(&f, &d, None)));
        });
        let res = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("deliver_local BLOCKED on a FIFO — it must refuse, not read");

        let err = res.expect_err("a FIFO must not deliver successfully");
        assert!(
            err.contains("cannot carry this entry kind"),
            "the refusal must NAME why, so an operator knows the entry was seen \
             and declined rather than lost: {err}"
        );
        assert!(
            !dst.exists(),
            "a refused entry must leave nothing behind at the destination"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// `deliver_local` must recreate a symlink, not copy what it points at.
    ///
    /// `tokio::fs::copy` dereferences, so the previous version replaced
    /// `link -> target` with a second copy of the target's bytes: the link was
    /// gone and the tree silently grew. Caught by the rsync differential
    /// harness; pinned here so it cannot regress without a unit failure.
    #[cfg(unix)]
    #[tokio::test]
    async fn deliver_local_recreates_a_symlink_rather_than_following_it() {
        let base = std::env::temp_dir().join(format!("copia-dl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let target = base.join("target.txt");
        std::fs::write(&target, b"payload").unwrap();
        let link = base.join("link");
        std::os::unix::fs::symlink("target.txt", &link).unwrap();
        let dst = base.join("delivered");

        deliver_local(&link, &dst, Some(1_000_000)).await.unwrap();

        let md = std::fs::symlink_metadata(&dst).unwrap();
        assert!(
            md.file_type().is_symlink(),
            "delivered a regular file where the source was a symlink"
        );
        assert_eq!(
            std::fs::read_link(&dst).unwrap(),
            std::path::PathBuf::from("target.txt")
        );

        // The TARGET must be untouched. `utimes` follows a link, so stamping the
        // delivered path would have mutated a file we were only asked to link to.
        let tmeta = std::fs::metadata(&target).unwrap();
        assert_eq!(tmeta.len(), 7, "the link's target was rewritten");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Delivering over an existing regular file must leave a link, not fail.
    /// That is exactly the state the old dereferencing behaviour left behind,
    /// so the first corrected run has to be able to repair it.
    #[cfg(unix)]
    #[tokio::test]
    async fn deliver_local_replaces_a_stale_regular_file_with_the_link() {
        let base = std::env::temp_dir().join(format!("copia-dl2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("t.txt"), b"x").unwrap();
        let link = base.join("l");
        std::os::unix::fs::symlink("t.txt", &link).unwrap();
        let dst = base.join("stale");
        std::fs::write(&dst, b"left over from the dereferencing bug").unwrap();

        deliver_local(&link, &dst, None).await.unwrap();

        assert!(std::fs::symlink_metadata(&dst)
            .unwrap()
            .file_type()
            .is_symlink());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn tmp_path_appends_suffix_without_colliding() {
        assert_eq!(
            tmp_path(Path::new("a/b.json")),
            PathBuf::from("a/b.json.copia-tmp")
        );
        // distinct sources -> distinct temp names (with_extension would collide)
        assert_ne!(
            tmp_path(Path::new("a/x.json")),
            tmp_path(Path::new("a/x.txt"))
        );
    }

    #[tokio::test]
    async fn deliver_local_is_atomic_and_preserves_mtime() {
        let base = std::env::temp_dir().join(format!("copia-incr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let src = base.join("s");
        let dst = base.join("d");
        std::fs::write(&src, b"payload").unwrap();
        let n = deliver_local(&src, &dst, Some(1_600_000_000))
            .await
            .unwrap();
        assert_eq!(n, 7);
        assert_eq!(std::fs::read(&dst).unwrap(), b"payload");
        // no temp file left behind
        assert!(!tmp_path(&dst).exists());
        let d = discover_local_with_meta(&base).unwrap();
        assert_eq!(d.omitted, 0);
        assert_eq!(d.meta[&PathBuf::from("d")].mtime, 1_600_000_000);
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn extract_dst_meta_and_report_outcome_cover_all_branches() {
        let mut m = MetaMap::new();
        m.insert(
            PathBuf::from("a.txt"),
            crate::plan::FileMeta { size: 3, mtime: 10 },
        );
        assert_eq!(
            extract_dst_meta(
                Ok(Discovery {
                    meta: m.clone(),
                    omitted: 0,
                }),
                "dst",
            ),
            m
        );
        assert_eq!(
            extract_dst_meta(
                Ok(Discovery {
                    meta: m.clone(),
                    omitted: 2,
                }),
                "dst",
            ),
            m
        );
        let err: Result<Discovery, Box<dyn std::error::Error>> = Err("missing".into());
        assert!(extract_dst_meta(err, "dst").is_empty());

        assert!(report_outcome(0, 0, false).is_ok());
        assert!(report_outcome(1, 0, false)
            .unwrap_err()
            .to_string()
            .contains("1 file(s) failed"));
        assert_eq!(
            report_outcome(0, 1, false).unwrap_err().to_string(),
            "1 source entry/entries omitted"
        );
        assert_eq!(
            report_outcome(0, 1, true).unwrap_err().to_string(),
            "1 source entry/entries omitted (deletions vetoed)"
        );
        let both = report_outcome(1, 2, true).unwrap_err().to_string();
        assert!(
            both.contains("1 file(s) failed")
                && both.contains("2 source entry/entries omitted")
                && both.contains("(deletions vetoed)")
        );
    }

    /// `rm -f` removes what it can and reports only the failures, so a remote
    /// delete that exits non-zero may have removed SOME files. The summary must
    /// say the count is unknown, never `0 deleted`, and the error must surface.
    #[cfg(unix)]
    #[tokio::test]
    async fn partial_remote_delete_reports_the_count_as_unknown() {
        let base = std::env::temp_dir().join(format!("copia-partial-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let (a, b) = (base.join("a"), base.join("b"));
        std::fs::write(&a, b"stale").unwrap();
        std::fs::write(&b, b"stale").unwrap();
        let list = format!("{}\n{}\n", a.display(), b.display());

        // Stand-in for `ssh host "xargs rm -f --"`: removes the first listed
        // file, then fails, the way a partial `rm -f` does.
        let mut cmd = tokio::process::Command::new("sh");
        cmd.arg("-c")
            .arg("read -r first && rm -f -- \"$first\"; exit 1")
            .arg("fake-ssh");
        let res = run_remote_rm(cmd, &list).await;

        assert!(!a.exists(), "the first file should have been removed");
        assert!(b.exists(), "the second file should have been left behind");
        let err = res.clone().expect_err("a non-zero delete must be an error");
        assert!(err.contains("remote delete exited with"), "{err}");

        let line = complete_line(2, 0, deleted_count(2, false, &res), 0, 0);
        assert!(
            line.contains("delete count unknown"),
            "a partial delete must say the count is unknown: {line}"
        );
        assert!(
            !line.contains("0 deleted") && !line.contains("2 deleted"),
            "the summary must not claim a count after a failed delete: {line}"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A successful delete keeps the exact count in the summary.
    #[test]
    fn successful_delete_reports_the_planned_count() {
        assert_eq!(deleted_count(3, false, &Ok(())), Some(3));
        assert_eq!(
            complete_line(1, 2, Some(3), 0, 0),
            "Complete: 1 sent, 2 skipped, 3 deleted, 0 failed, 0 omitted"
        );
        assert_eq!(
            deleted_count(3, false, &Err("boom".into())),
            None,
            "a failed delete has no known count"
        );
    }

    /// A vetoed delete never ran: the summary says `0 deleted`, never the
    /// planned count, even though `delete_result` stays `Ok(())`.
    #[test]
    fn vetoed_delete_reports_zero_deleted() {
        let deleted = deleted_count(5, true, &Ok(()));
        assert_eq!(deleted, Some(0), "a vetoed delete removed nothing");
        let line = complete_line(1, 0, deleted, 0, 2);
        assert!(line.contains("0 deleted"), "{line}");
        assert!(!line.contains("5 deleted"), "{line}");
        assert_eq!(deleted_count(5, false, &Ok(())), Some(5));
    }

    /// Local path: a vetoed `--delete` removes nothing, so the summary must say
    /// `0 deleted` even when the plan carries a non-empty delete list.
    #[test]
    fn local_vetoed_delete_reports_zero_deleted() {
        let plan = SyncPlan {
            delete: vec![PathBuf::from("stale.txt")],
            delete_vetoed: true,
            ..SyncPlan::default()
        };
        assert_eq!(local_deleted_count(&plan), Some(0));
        let plan = SyncPlan {
            delete: vec![PathBuf::from("stale.txt")],
            ..SyncPlan::default()
        };
        assert_eq!(local_deleted_count(&plan), Some(1));
    }

    /// Deadlock guard: a child that fills the stderr pipe BEFORE it reads stdin
    /// stops the parent's stdin write, and the parent must be draining stderr
    /// at the same time. Both the list and the stderr exceed a pipe buffer. Runs
    /// on its own thread with a deadline so a regression fails instead of hanging.
    #[cfg(unix)]
    #[test]
    fn remote_rm_does_not_deadlock_on_large_stderr_and_stdin() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let res = rt.block_on(async {
                let mut cmd = tokio::process::Command::new("sh");
                cmd.arg("-c")
                    .arg("head -c 300000 /dev/zero | tr '\\0' x >&2; cat >/dev/null; exit 1")
                    .arg("fake-ssh");
                let list = "/some/stale/file\n".repeat(20_000);
                run_remote_rm(cmd, &list).await
            });
            let _ = tx.send(res);
        });
        let res = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("run_remote_rm deadlocked: stdin write and stderr drain must be concurrent");
        let err = res.expect_err("the stand-in exits 1");
        assert!(err.contains("remote delete exited with"), "{err}");
    }

    /// The stdin write arm: a child that exits without reading the delete list
    /// closes the pipe, so the write fails and must be reported as such. The
    /// list is larger than a pipe buffer so the write cannot finish before the
    /// child exits.
    #[cfg(unix)]
    #[tokio::test]
    async fn remote_rm_reports_a_closed_stdin_pipe() {
        let mut cmd = tokio::process::Command::new("sh");
        cmd.arg("-c").arg("exit 0");
        let list = "/some/stale/file\n".repeat(20_000);
        let err = run_remote_rm(cmd, &list)
            .await
            .expect_err("an undelivered delete list must be an error");
        assert!(
            err.starts_with("could not send the delete list over ssh"),
            "{err}"
        );
    }
}
