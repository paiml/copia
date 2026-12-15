# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to
[Semantic Versioning](https://semver.org/).

## [0.4.0] - 2026-12-15

### Added

- **`copia --version` (and `-V`) prints the git commit the binary was built
  from**: `copia <version> (commit: <sha>)`. The SHA comes from the git checkout,
  or from `.cargo_vcs_info.json` in a published crate. When neither gives a valid
  SHA, it prints `commit: unknown`.

### Changed

- **`copia sync -r` now exits non-zero when source discovery omits an entry.**
  Omitted entries are an unreadable subdirectory, a stat or relativize
  error, a FIFO, socket or device that cannot be carried, or a malformed remote
  listing record. With `--delete`, the omission vetoes every deletion, so nothing
  is deleted on the destination. Before, a partial inventory was treated as
  complete: deletions ran and the run exited 0. The non-zero exit also applies to
  a sync without `--delete`, and under `--dry-run`.
- The "No files found." and "Already up to date" early exits are not taken when
  entries were omitted, so the omission is reported. The plan line shows
  `(vetoed: N omitted)` when deletions are vetoed, and `(N omitted)` otherwise.
  The summary line shows the omitted count. The final error names
  `(deletions vetoed)`.
- The x86-64 release build no longer uses `target-cpu=native`. `.cargo/config.toml`
  sets `-C target-cpu=x86-64-v3` (AVX2, FMA, BMI2) for `x86_64-unknown-linux-gnu`
  only; the repo config does not set it for `x86_64-unknown-linux-musl`. `native`
  could produce binaries that stop with SIGILL on AVX2-only CPUs (copia#65).
- The `Nightly` workflow (`.github/workflows/nightly.yml`) is removed. At v0.3.0 it
  published cross-compiled prerelease binaries under the `nightly` tag.
- `tokio` 1.52.3 → 1.54.1 for RUSTSEC-2026-0386 (`cargo deny check advisories`).

### Fixed

- **`copia sync --delete` over SSH: a failed remote delete is an error.** Before,
  the summary printed `Deleted N stale file(s)` and the run exited 0 even when
  ssh, the stdin write or the remote `rm` failed. Now a failed remote delete
  exits non-zero, and the summary reports `delete count unknown` instead of a
  count, because `rm -f` may have removed some files before it failed.
- **Delta weak checksum could wrap for large blocks.** `RollingChecksum::new`
  accumulated its weighted sum in `u32`. For large blocks that sum can exceed
  2^32 and wrap, depending on the byte contents. For example, an 8192-byte block
  of `0xFF` has a true weighted sum of 8,557,424,640. When the sum wrapped, block
  signatures could stop matching the delta matcher, and the delta could be all
  literal data. The initial accumulators are now `u64`. `RollingChecksum::roll` also had a
  wrapping subtraction that could make a rolled digest differ from `new()` at any
  window size. That is fixed, so rolled digests change for smaller windows too.
- **Trace output is written when the writer lock is poisoned.** An earlier panic
  no longer drops the span record. A real write failure is still reported.
- **aarch64-musl release binary.** The musl build stripped with the GNU strip
  tool and failed after publish, so v0.3.0 shipped without the
  `aarch64-unknown-linux-musl` archive. Each target now uses its own strip tool.
  This fix is not in the v0.3.0 tag; the first release tagged from this change
  is the first to carry that archive.

## [0.3.0] - 2026-08-23

Archival becomes sovereign **for local trees**. copia was the rsync replacement
for **transfer** and not for **archival** — the one operation where being wrong
destroys data (move a tree, then delete the original) was still delegated to
rsync. For a local→local move it no longer is.

### Scope, stated plainly

`copia verify` is proved against **local trees only**. The SSH and hub transports
are NOT covered by this release and are measurably wrong today: SSH pull drops
symlinks and empty directories while reporting `0 failed` and exiting 0; SSH push
writes a symlink-to-directory out as a 0-byte regular file; the hub aborts a push
on any symlink because the client fingerprints a link by hashing its target
string and then sends the target's bytes, so the CAS check rejects its own
client. Tracked in #49, which parameterises the differential harness over every
transport rather than adding shapes to a local-only fixture.

Do not use `copia verify` to authorise deleting a source that was moved over
SSH or through the hub. It has not been proved there, and a guarantee asserted
where it is cheapest to test is not a guarantee where it ships.

### Added

- **`copia verify <src> <dest>`** — proves two trees are byte-identical without
  touching either. Compares by CONTENT, never size+mtime. Exit codes are a
  contract, because a caller deletes on them: `0` identical (safe to delete the
  source), `1` differences found, `2` **could not compare**, `3` error before
  comparing.

  `2` is deliberately distinct from `1`. Both refuse the delete, but collapsing
  them would report "I could not look" as "I looked and found a difference" —
  a claim about evidence that does not exist. An unreadable path is never
  counted identical and never reported as a difference.

  Two empty trees are **not** safe to delete: a comparison that examined nothing
  authorises nothing.

- **`tests/rsync_differential.rs`** — eight fixture shapes run through BOTH
  `rsync -a` and `copia sync -r`, with rsync as the oracle for the behaviour
  copia claims to replace. `copia verify` must also agree with
  `rsync -a --checksum --dry-run --itemize-changes`, in both directions.
  `the_oracle_is_present` FAILS rather than skips: an absent oracle makes every
  differential case vacuous.

- **`contracts/verify-before-delete-v1.yaml`** — five equations, six
  falsification tests, two Kani harnesses (both proved), plus bindings so a
  renamed function drops the contract below L5 instead of leaving a citation
  pointing at nothing.

### Fixed

Four data-loss defects. Three were found by the differential harness on its first
run; the fourth was found by a competitive research audit AFTER those three
shipped, and it is the one worth reading.

- **Every non-regular entry kind was silently dropped — and then certified.**
  `FileType` had two variants, `File` and `Symlink`, for a filesystem with seven
  entry kinds. A FIFO, socket or device was in neither the directory list nor
  the file list and left the walk entirely, so:

  ```
  $ mkfifo src/pipe && copia sync -r src dst
  $ ls -A dst                  # the FIFO is gone
  $ copia verify src dst
  trees are identical — the source may safely be deleted     exit 0
  ```

  That is the SAME defect the symlink fix below was written to fix, in a shape
  nobody had enumerated. The harness could not see it because the contract
  scoped its equivalence equation to `domain: "the fixture shapes in
  tests/rsync_differential.rs"` — the oracle's domain was defined to be the
  claim's domain, so the claim could not be falsified by anything outside the
  eight shapes already thought of.

  Fixed as a class, not a case: the walk classifies symlink → directory →
  **everything else**; `fingerprint_path` fingerprints an unrepresentable entry
  by KIND and never opens it (opening a FIFO for reading blocks until a writer
  appears); the REMOTE walk went `find . -type f` → `find . ! -type d`, a
  separate enumeration that had seen regular files only; and `deliver_local`
  REFUSES what it cannot carry with a named reason rather than blocking on it.

  The principle: **being unable to copy something is survivable; being unable to
  see it is not.** Omission reads as agreement to every comparison built on the
  walk.

- **A symlink to a directory was silently dropped.** `discover_local_files`
  pushed onto the directory stack only when `is_dir() && !is_symlink()`, and
  such a path then failed `is_file()` too — so it was in neither list and left
  the walk entirely.

  Because `copia verify` shares that walk, the path was absent from **both**
  scans, so the trees compared IDENTICAL and copia reported *safe to delete the
  source* over data it had just destroyed. Symlinks are now classified BEFORE
  `is_dir`/`is_file`, both of which follow links.

- **Dangling symlinks were dropped.** `discover_local_with_meta` used
  `fs::metadata`, which follows the link, so a dangling one errored and was
  discarded by `if let Ok(..)`. Now `symlink_metadata`.

- **Empty directories were dropped.** Destination directories were derived from
  file paths, so a directory containing no files did not exist as far as the
  sync was concerned. Structure is part of what an archive is.

- `deliver_local` recreates a symlink as a symlink rather than dereferencing it,
  and deliberately does not stamp its mtime — `utimes` follows the link and
  would modify the target.

### Changed

- CI validates `contracts/*.yaml` excluding `binding.yaml`, which is a bindings
  manifest with a different schema and was never a contract.

## [0.2.0] - 2026-07-04

Copia grows from a single-file rsync delta engine into a three-layer
**distributed file-sync system** — one-way incremental mirror (L1),
two-way bidirectional sync (L2), and a hub daemon (L3) — with the core
safety invariants **machine-proved** in Lean 4.

### Added

#### L1 — Incremental one-way mirror (`copia sync -r`)

- **Recursive incremental mirror** in all three directions from one engine:
  local→local, **push** (local→remote over SSH), and **pull**
  (remote→local over SSH). The direction is inferred from whether each
  endpoint parses as a local path or `host:path`.

  ```bash
  copia sync -r ./site  web:/srv/site       # push
  copia sync -r web:/srv/site  ./site       # pull  (remote -> local)
  copia sync -r ./a ./b                      # local -> local
  ```

  (`remote→remote` is explicitly rejected.)
- **rsync-style quick check** — a file is transferred only when the
  destination lacks it or its **size or mtime differ**; identical files
  are skipped. mtime is compared at 1-second granularity (matching rsync's
  default posture). Content hashing (blake3) — never mtime alone — remains
  the oracle for what a file *is*.
- **Atomic delivery** — every file streams to a `<path>.copia-tmp` sibling
  and is `rename`d into place, so a reader never observes a half-written
  file and an interrupted run leaves no partial destination file.
- **mtime preservation** — the source mtime is restored on the delivered
  file so subsequent quick checks stay stable.
- **`--delete` (opt-in mirror)** — removes destination files no longer
  present in the (filtered) source. Off by default. Pull deletes locally;
  push batches removals through a single `xargs rm` over SSH.
- **`--exclude GLOB` (repeatable)** — gitignore-style filtering. A
  slash-free pattern (e.g. `target`, `*.tmp`) prunes any matching path
  *component* anywhere in the tree; a pattern containing `/` matches the
  whole relative path as a glob. Excluded destination paths are also
  protected from `--delete`.
- **`--dry-run` / `-n`** — prints the full `send` / `delete` plan and a
  `to transfer / unchanged / to delete` summary without modifying either
  side.
- **`-j/--jobs N`** parallel transfers (default 4), bounded by a semaphore.

  ```bash
  copia sync -r ./src web:/srv/app --delete --exclude target --exclude '*.tmp' -n
  ```

#### L2 — Bidirectional two-way sync (`copia bisync`)

- **`copia bisync A B`** — two-way sync of two local directories via a
  **blake3 three-way reconcile** against a per-pair archive of the
  last-synced state (persisted under `~/.copia/archive/`,
  epoch + format-versioned, written atomically).
- **Safe deletes** — a delete is only propagated with *positive archive
  evidence* that the file existed at the last sync. If the archive is
  missing or unreadable, `bisync` runs in a conservative no-base mode with
  deletes disabled — an absent base can never be misread as "delete it".
- **Convergent conflict-copy** — when both sides edited a file divergently,
  **both versions are kept on both sides**; the deterministic loser (chosen
  by blake3, **never** by mtime) is written to
  `<path>.conflict-<host>-<hash>`. No edit is ever silently discarded.

  ```bash
  copia bisync ~/notes ~/notes-mirror
  copia bisync ~/notes ~/notes-mirror -n -v      # show the reconcile plan
  ```

#### L3 — Hub daemon + CAS client (`copia serve`, `copia hub-sync`)

- **`copia serve ROOT`** — hub daemon speaking a **framed CBOR protocol**
  (ciborium) on stdin/stdout. Clients spawn it remotely as
  `ssh <host> copia serve <root>`. The hub commits content-addressed
  (CAS-on-blake3) writes under a brief per-tree commit lock (`fs2`), with a
  `COPIA1` handshake-magic prologue guard, bounded (1 MiB) frames, a
  path-traversal guard, and end-to-end content-integrity checks.
- **`copia hub-sync LOCAL TARGET`** — the hub client. `TARGET` is
  `host:root` (over SSH) or a local hub path (spawns a local `serve`). It
  pushes the local tree over one persistent connection using
  **compare-and-swap**: a write commits only if the hub's current hash
  matches what the client last saw. A stale CAS lands a **conflict-copy on
  the hub — never a lost update**, so N clients can safely sync into one hub
  (star topology).

  ```bash
  # server side is spawned automatically by the client:
  copia hub-sync ./work  hub-host:/srv/hub      # push to a remote hub over SSH
  copia hub-sync ./work  /srv/local-hub          # or a local hub path
  ```

### Proved (provable-contracts reach L5)

- `incremental-sync-v1`, `bidirectional-sync-v1`, and `hub-protocol-v1`
  climb the full provable-contracts (`pv`) ladder to **L5** — the top of
  the ladder and the only L5 contracts in the fleet:
  L1 equations → L2 falsification `#[test]`s → L3 **Kani** harnesses
  (exhaustive, e.g. `plan-kani-001` for the quick check) → L4 **Lean 4**
  proofs (**11 theorems** across `lean/*.lean`, **0 `sorry`**, checked by
  `lean`) → L5 all bindings verified against source
  (`contracts/binding.yaml`, checked by `pv proof-status --binding`).
- Machine-proved invariants include **`NoBaseNeverDeletes`** (a lost
  archive can never turn a create into a delete), **`DeleteNeedsEvidence`**,
  **`Blake3Oracle`** / **`ConflictNotSilentPick`** (identical content is
  never a conflict; divergent content is never silently picked),
  **`StaleCasNeverCommits`** (a stale CAS can never silently lose a
  concurrent write), **`BoundedFrame`**, and **`NoTraversal`**. The L1
  suite proves `QuickCheckCorrect`, `SkipGuarantee`, `DeleteOptIn`, and
  `ExcludeSafety`.
- Enforce the whole ladder with `make contracts`.

### Quality

- 95%+ line coverage, clippy pedantic clean, TDG gates. No `unsafe` in
  copia itself. The build binary lands under a redirected target dir.

## [0.1.4] - 2026-06-25

### Changed

- Dependency refresh (tokio 1.52, serde_json 1.0.150, thiserror 2.0.18,
  tracing-subscriber 0.3.23, and transitive updates) — `cargo deny check`
  passes clean (advisories/bans/licenses/sources all ok)
- Resolved Rust 1.93 clippy lints (`unnecessary_map_or`, `io::Error::other`,
  `needless_collect`, `redundant_closure_for_method_calls`) in tests and benches

### Contracts

- Added `qa_gate` blocks to `hash-integrity-v1` and `delta-sync-v1` provable
  contracts (now `pv validate` clean with 0 errors / 0 warnings)

## [0.1.3] - 2025-02-17

### Added

- Structured tracing with renacer-compatible NDJSON output
- `--trace-output` CLI flag for performance analysis
- `tracing` feature flag for zero-cost library instrumentation
- Architecture Decision Records (ADR) documentation
- Dockerfile and flake.nix for reproducible builds

### Changed

- Refactored CLI sync functions for lower cognitive complexity
- README restructured with Usage section and statistical methodology

## [0.1.2] - 2025-02-10

### Added

- Async file synchronization with tokio
- Parallel signature generation with rayon
- Wire protocol for network transfers
- CLI with recursive directory sync

## [0.1.1] - 2025-02-01

### Added

- Property-based tests with proptest
- Criterion benchmarks with rsync comparison
- Mutation testing support

## [0.1.0] - 2025-01-15

### Added

- Initial release
- Rolling checksum (Adler-32 variant)
- Strong hash (BLAKE3)
- Delta encoding and patch application
- Configurable block sizes (512-65536)
