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

/// Execution-time delete guard (defense in depth alongside `build_plan`):
/// deletes run ONLY when there are planned deletes AND zero omissions AND zero transfer failures.
const fn should_execute_deletes(delete_count: usize, omitted: usize, failed: u64) -> bool {
    delete_count > 0 && omitted == 0 && failed == 0
}

fn omission_error(omitted: usize, delete_vetoed: bool) -> Box<dyn std::error::Error> {
    let veto_suffix = if delete_vetoed {
        " (deletions vetoed)"
    } else {
        ""
    };
    format!("{omitted} source entry/entries omitted{veto_suffix}").into()
}

fn were_deletes_vetoed(plan: &SyncPlan, omitted: usize, pre_delete_failed: u64) -> bool {
    plan.delete_vetoed
        || (!plan.delete.is_empty()
            && !should_execute_deletes(plan.delete.len(), omitted, pre_delete_failed))
}

fn delete_local_files(root: &Path, dels: &[PathBuf], progress: &TransferProgress) -> usize {
    let mut deleted = 0;
    for rel in dels {
        match std::fs::remove_file(root.join(rel)) {
            Ok(()) => deleted += 1,
            Err(e) => progress.record_err(&rel.display().to_string(), &format!("delete: {e}")),
        }
    }
    deleted
}

/// Shared early-exit check for dry-run and clean up-to-date runs.
/// Never short-circuits `Ok(())` while `omitted > 0`.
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

fn log_delete_veto(plan: &SyncPlan, omitted: usize, failed: u64) {
    if plan.delete_vetoed || !plan.delete.is_empty() {
        eprintln!(
            "IO error encountered ({omitted} omitted, {failed} failed) — skipping file deletion"
        );
    }
}

fn apply_local_deletes(
    dst: &Path,
    plan: &SyncPlan,
    omitted: usize,
    progress: &TransferProgress,
) -> usize {
    let failed = progress.failed();
    if should_execute_deletes(plan.delete.len(), omitted, failed) {
        let deleted = delete_local_files(dst, &plan.delete, progress);
        eprintln!("Deleted {deleted} stale file(s)");
        return deleted;
    }
    log_delete_veto(plan, omitted, failed);
    0
}

async fn maybe_apply_remote_deletes(
    dir: Dir,
    host: &str,
    remote_root: &str,
    local_root: &Path,
    plan: &SyncPlan,
    omitted: usize,
    progress: &TransferProgress,
) -> usize {
    let failed = progress.failed();
    if should_execute_deletes(plan.delete.len(), omitted, failed) {
        return apply_remote_deletes(dir, host, remote_root, local_root, &plan.delete, progress)
            .await;
    }
    log_delete_veto(plan, omitted, failed);
    0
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
    deletes_vetoed: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let veto_suffix = if deletes_vetoed {
        " (deletions vetoed)"
    } else {
        ""
    };
    match (failed, omitted) {
        (0, 0) => Ok(()),
        (f, 0) => Err(format!("{f} file(s) failed to transfer{veto_suffix}").into()),
        (0, o) => Err(omission_error(o, deletes_vetoed)),
        (f, o) => Err(format!(
            "{f} file(s) failed to transfer, {o} source entry/entries omitted{veto_suffix}"
        )
        .into()),
    }
}

/// Final report; errors if any file failed to transfer or any source entry was omitted.
#[allow(clippy::too_many_arguments)]
fn report(
    start: Instant,
    progress: &TransferProgress,
    plan: &SyncPlan,
    deleted: usize,
    omitted: usize,
    deletes_vetoed: bool,
    src_desc: &str,
    dst_desc: &str,
    verbose: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let elapsed = start.elapsed();
    let tx = progress.bytes();
    println!(
        "\nComplete: {} sent, {} skipped, {} deleted, {} failed, {} omitted",
        progress.done(),
        plan.skipped,
        deleted,
        progress.failed(),
        omitted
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
    report_outcome(progress.failed(), omitted, deletes_vetoed)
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
/// Extract destination metadata while surfacing any destination scan warnings
/// or omissions. Destination omissions fail safe (an absent destination entry
/// is never deleted because deletes only target paths observed on destination).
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

async fn discover_both(
    dir: Dir,
    host: &str,
    remote_root: &str,
    local_root: &Path,
    excludes: &[String],
) -> Result<(Discovery, MetaMap), Box<dyn std::error::Error>> {
    match dir {
        Dir::Push => {
            let local = discover_local_with_meta(local_root, excludes)?;
            let remote_label = format!("{host}:{remote_root}");
            let remote = extract_dst_meta(
                discover_remote_with_meta(host, remote_root, excludes).await,
                &remote_label,
            );
            Ok((local, remote))
        }
        Dir::Pull => {
            let remote = discover_remote_with_meta(host, remote_root, excludes).await?;
            let local_label = local_root.display().to_string();
            let local =
                extract_dst_meta(discover_local_with_meta(local_root, excludes), &local_label);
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

    let (src_scan, dst_meta) =
        discover_both(dir, host, remote_root, local_root, &opts.excludes).await?;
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

    let pre_delete_failed = progress.failed();
    let deletes_vetoed = were_deletes_vetoed(&plan, omitted, pre_delete_failed);
    let deleted = maybe_apply_remote_deletes(
        dir,
        host,
        remote_root,
        local_root,
        &plan,
        omitted,
        &progress,
    )
    .await;
    report(
        start,
        &progress,
        &plan,
        deleted,
        omitted,
        deletes_vetoed,
        &src_desc,
        &dst_desc,
        opts.verbose,
    )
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

async fn delete_remote_push(
    host: &str,
    remote_root: &str,
    dels: &[PathBuf],
) -> Result<usize, String> {
    use std::fmt::Write as _;
    use tokio::io::AsyncWriteExt;

    let mut list = String::new();
    for rel in dels {
        let _ = writeln!(list, "{}/{}", remote_root, rel.display());
    }
    let mut child = tokio::process::Command::new("ssh")
        .arg(host)
        .arg("xargs -d '\\n' rm -f --")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("ssh spawn: {e}"))?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "failed to open ssh stdin".to_string())?;
    let write_res = stdin.write_all(list.as_bytes()).await;
    drop(stdin);

    let out = child
        .wait_with_output()
        .await
        .map_err(|e| format!("ssh wait: {e}"))?;
    if let Err(e) = write_res {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ssh stdin write: {e} ({})", stderr.trim()));
    }
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ssh exit {}: {}", out.status, stderr.trim()));
    }
    Ok(dels.len())
}

/// Delete the mirror's stale files. Pull deletes locally; push batches one
/// `xargs rm` over SSH.
async fn apply_remote_deletes(
    dir: Dir,
    host: &str,
    remote_root: &str,
    local_root: &Path,
    dels: &[PathBuf],
    progress: &TransferProgress,
) -> usize {
    let deleted = match dir {
        Dir::Pull => delete_local_files(local_root, dels, progress),
        Dir::Push => match delete_remote_push(host, remote_root, dels).await {
            Ok(n) => n,
            Err(e) => {
                progress.record_err("remote-delete", &e);
                0
            }
        },
    };
    eprintln!("Deleted {deleted} stale file(s) on the destination");
    deleted
}

#[allow(clippy::cast_possible_truncation)]
async fn run_local(
    src: &Path,
    dst: &Path,
    opts: &SyncOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    eprintln!("Scanning {} and {}...", src.display(), dst.display());
    let src_disc = discover_local_with_meta(src, &opts.excludes)?;
    let src_meta = src_disc.meta;
    let omitted = src_disc.omitted;
    if src_meta.is_empty() && omitted == 0 && !opts.delete {
        eprintln!("No files found.");
        return Ok(());
    }
    let dst_label = dst.display().to_string();
    let dst_meta = extract_dst_meta(discover_local_with_meta(dst, &opts.excludes), &dst_label);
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

    let pre_delete_failed = progress.failed();
    let deletes_vetoed = were_deletes_vetoed(&plan, omitted, pre_delete_failed);
    let deleted = apply_local_deletes(dst, &plan, omitted, &progress);
    report(
        start,
        &progress,
        &plan,
        deleted,
        omitted,
        deletes_vetoed,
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
        let d = discover_local_with_meta(&base, &[]).unwrap();
        assert_eq!(d.omitted, 0);
        assert_eq!(d.meta[&PathBuf::from("d")].mtime, 1_600_000_000);
        std::fs::remove_dir_all(&base).ok();
    }

    async fn call_remote_delete(
        dir: Dir,
        base: &Path,
        plan: &SyncPlan,
        omitted: usize,
        prog: &TransferProgress,
    ) -> usize {
        maybe_apply_remote_deletes(dir, "no-such-host.invalid", "/r", base, plan, omitted, prog)
            .await
    }

    #[tokio::test]
    async fn maybe_apply_remote_deletes_vetoes_push_and_pull_without_ssh() {
        let base = std::env::temp_dir().join(format!(
            "copia-remote-veto-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let victim = base.join("keep.txt");
        std::fs::write(&victim, b"precious").unwrap();

        let plan = SyncPlan {
            transfer: vec![],
            skipped: 0,
            delete: vec![PathBuf::from("keep.txt")],
            delete_vetoed: false,
        };
        let vetoed_plan = SyncPlan {
            delete_vetoed: true,
            ..SyncPlan::default()
        };

        let clean_prog = TransferProgress::new(0);
        let failed_prog = TransferProgress::new(1);
        failed_prog.record_err("bad", "io");

        // Push direction (remote destination): vetoed on omitted > 0 and on failed > 0 without spawning SSH.
        assert_eq!(
            call_remote_delete(Dir::Push, &base, &plan, 1, &clean_prog).await,
            0
        );
        assert_eq!(
            call_remote_delete(Dir::Push, &base, &plan, 0, &failed_prog).await,
            0
        );
        assert_eq!(
            call_remote_delete(Dir::Push, &base, &vetoed_plan, 1, &clean_prog).await,
            0
        );

        // Pull direction (local destination): vetoed on omitted > 0 and on failed > 0; local file preserved.
        assert_eq!(
            call_remote_delete(Dir::Pull, &base, &plan, 1, &clean_prog).await,
            0
        );
        assert_eq!(
            call_remote_delete(Dir::Pull, &base, &plan, 0, &failed_prog).await,
            0
        );
        assert!(victim.exists());

        // Positive control: unvetoed Dir::Pull (omitted=0, failed=0) deletes the local victim.
        assert_eq!(
            call_remote_delete(Dir::Pull, &base, &plan, 0, &clean_prog).await,
            1
        );
        assert!(!victim.exists());
        assert_eq!(clean_prog.failed(), 0);

        // Second unvetoed Dir::Pull on the now-missing file records a delete error and returns 0.
        let missing_prog = TransferProgress::new(0);
        assert_eq!(
            call_remote_delete(Dir::Pull, &base, &plan, 0, &missing_prog).await,
            0
        );
        assert_eq!(missing_prog.failed(), 1);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn extract_dst_meta_preserves_map_and_handles_omissions_or_errors() {
        let mut m = MetaMap::new();
        m.insert(
            PathBuf::from("a.txt"),
            crate::plan::FileMeta { size: 3, mtime: 10 },
        );
        let clean = extract_dst_meta(
            Ok(Discovery {
                meta: m.clone(),
                omitted: 0,
            }),
            "dst",
        );
        assert_eq!(clean, m);

        let with_omit = extract_dst_meta(
            Ok(Discovery {
                meta: m.clone(),
                omitted: 2,
            }),
            "dst",
        );
        assert_eq!(with_omit, m);

        let err: Result<Discovery, Box<dyn std::error::Error>> = Err("missing".into());
        assert!(extract_dst_meta(err, "dst").is_empty());
    }

    #[test]
    fn should_execute_deletes_vetoes_on_omission_or_transfer_failure() {
        assert!(should_execute_deletes(1, 0, 0));
        assert!(!should_execute_deletes(0, 0, 0));
        assert!(!should_execute_deletes(1, 1, 0));
        assert!(!should_execute_deletes(1, 0, 1));
        assert!(!should_execute_deletes(2, 1, 1));
    }

    fn assert_report_error_variants(
        clean: &TransferProgress,
        failed: &TransferProgress,
        plan: &SyncPlan,
    ) {
        let run = |prog, omitted, vetoed| {
            report(
                Instant::now(),
                prog,
                plan,
                0,
                omitted,
                vetoed,
                "s",
                "d",
                false,
            )
            .unwrap_err()
            .to_string()
        };

        assert_eq!(run(failed, 0, false), "1 file(s) failed to transfer");
        assert_eq!(
            run(failed, 0, true),
            "1 file(s) failed to transfer (deletions vetoed)"
        );
        assert_eq!(run(clean, 1, false), "1 source entry/entries omitted");
        assert_eq!(
            run(clean, 1, true),
            "1 source entry/entries omitted (deletions vetoed)"
        );
        assert_eq!(
            run(failed, 2, false),
            "1 file(s) failed to transfer, 2 source entry/entries omitted"
        );
        assert_eq!(
            run(failed, 2, true),
            "1 file(s) failed to transfer, 2 source entry/entries omitted (deletions vetoed)"
        );
    }

    #[test]
    fn report_and_local_delete_guard_surface_failures_and_omissions() {
        let base = std::env::temp_dir().join(format!(
            "copia-report-veto-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let victim = base.join("victim.txt");
        std::fs::write(&victim, b"keep").unwrap();

        let plan_with_del = SyncPlan {
            transfer: vec![],
            skipped: 0,
            delete: vec![PathBuf::from("victim.txt")],
            delete_vetoed: false,
        };
        let vetoed_plan = SyncPlan {
            delete_vetoed: true,
            ..SyncPlan::default()
        };
        let empty_plan = SyncPlan::default();

        assert!(were_deletes_vetoed(&vetoed_plan, 1, 0));
        assert!(were_deletes_vetoed(&plan_with_del, 0, 1));
        assert!(were_deletes_vetoed(&plan_with_del, 1, 0));
        assert!(!were_deletes_vetoed(&plan_with_del, 0, 0));
        assert!(!were_deletes_vetoed(&empty_plan, 1, 0));
        assert!(!were_deletes_vetoed(&empty_plan, 0, 1));

        let failed = TransferProgress::new(1);
        failed.record_err("bad", "io");

        // Execution-time TOCTOU transfer failure must veto delete and keep victim on disk.
        assert_eq!(apply_local_deletes(&base, &plan_with_del, 0, &failed), 0);
        assert!(victim.exists());

        // Positive control: unvetoed apply_local_deletes removes the victim and records no errors.
        let clean_del = TransferProgress::new(0);
        assert_eq!(apply_local_deletes(&base, &plan_with_del, 0, &clean_del), 1);
        assert!(!victim.exists());
        assert_eq!(clean_del.failed(), 0);

        // Missing-file remove_file Err returns 0 and increments progress.failed().
        let missing_prog = TransferProgress::new(0);
        assert_eq!(
            apply_local_deletes(&base, &plan_with_del, 0, &missing_prog),
            0
        );
        assert_eq!(missing_prog.failed(), 1);

        let clean = TransferProgress::new(1);
        clean.record_ok(4);
        assert!(report(
            Instant::now(),
            &clean,
            &plan_with_del,
            0,
            0,
            false,
            "s",
            "d",
            true
        )
        .is_ok());

        assert_report_error_variants(&clean, &failed, &plan_with_del);
        assert_report_error_variants(&clean, &failed, &vetoed_plan);

        let _ = std::fs::remove_dir_all(&base);
    }
}
