#!/usr/bin/env bash
# copia dogfood-use - exercise the RELEASE binary on a realistic filesystem tree
# through every sync mode. Invoked by the /dogfood skill with:
#   BIN  = the freshly-built release binary (absolute path)
#   WORK = a scratch directory
# Supports `--self-test` to assert failure modes against known-bad binaries.
# Exits non-zero if the shipped tool misbehaves. All filesystem ops run with
# RELATIVE paths inside the validated scratch dir (no absolute/traversal paths).
set -euo pipefail

fail() {
    echo "DOGFOOD-USE FAIL: $1" >&2
    exit 1
}

self_test() {
    local st_dir
    st_dir="$(mktemp -d)" || fail "self-test: mktemp failed"
    trap 'rm -rf "${st_dir:?}"' EXIT

    # Case 1: fake binary copies on 1st sync, then exits 1 while printing
    # "up to date" on incremental re-sync — gate MUST fail, never silently pass.
    local fake_err="${st_dir}/fake-resync-err.sh"
    {
        echo '#!/usr/bin/env bash'
        echo 'set -u'
        echo 'if [[ "${1:-}" == sync && -d l1 ]]; then'
        echo '    echo "up to date"'
        echo '    exit 1'
        echo 'fi'
        echo 'mkdir -p l1'
        echo 'cp -a dataset/. l1/'
    } >"$fake_err"
    chmod +x "$fake_err"
    mkdir -p "${st_dir}/w1"
    if BIN="$fake_err" WORK="${st_dir}/w1" bash "$0" >/dev/null 2>&1; then
        fail "self-test: failed to reject non-zero exit on incremental re-sync"
    fi

    # Case 2: fake binary exits 0 on sync without copying files — gate MUST fail.
    local fake_noop="${st_dir}/fake-noop.sh"
    printf '%s\n' '#!/usr/bin/env bash' 'exit 0' >"$fake_noop"
    chmod +x "$fake_noop"
    mkdir -p "${st_dir}/w2"
    if BIN="$fake_noop" WORK="${st_dir}/w2" bash "$0" >/dev/null 2>&1; then
        fail "self-test: failed to reject no-op binary"
    fi

    echo "dogfood-use --self-test OK: 2/2 failure modes caught"
    exit 0
}

if [[ "${1:-}" == "--self-test" ]]; then
    self_test
fi

BIN="${BIN:?set BIN to the copia release binary}"
WORK="${WORK:?set WORK to a scratch dir}"
if [ ! -d "$WORK" ]; then
    fail "WORK is not a directory"
fi
if ! cd "$WORK"; then
    fail "cannot enter WORK"
fi
export HOME="$PWD/home"
mkdir -p home

# A realistic tree: text, nested dirs, a config, and a binary blob.
mkdir -p dataset/sub/deep
printf 'name = "demo"\nversion = "1"\n' > dataset/app.toml
dd if=/dev/urandom bs=200000 count=1 of=dataset/sub/deep/blob.bin status=none
base64 dataset/sub/deep/blob.bin > dataset/notes.txt
echo "nested content" > dataset/sub/leaf.txt
if [ ! -s dataset/notes.txt ] || [ ! -s dataset/sub/deep/blob.bin ]; then
    fail "fixture generation produced empty file"
fi

# L1: recursive one-way sync - byte-identical, then incremental on re-run.
if ! "$BIN" sync -r dataset/ l1/ >/dev/null 2>&1; then
    fail "L1 sync errored"
fi
if ! diff -r dataset l1 >/dev/null 2>&1; then
    fail "L1 sync not byte-identical"
fi
if ! res="$("$BIN" sync -r dataset/ l1/ 2>&1)"; then
    fail "L1 re-sync errored: $res"
fi
if ! printf '%s' "$res" | grep -qE '0 to transfer|up to date'; then
    fail "L1 re-sync not incremental"
fi
if ! "$BIN" sync -r --exclude '*.bin' dataset/ l1e/ >/dev/null 2>&1; then
    fail "L1 --exclude errored"
fi
if [ -e l1e/sub/deep/blob.bin ]; then
    fail "L1 --exclude did not drop *.bin"
fi

# L2: bidirectional sync - propagation both ways (A->B and B->A).
mkdir -p a b
echo seed > a/f
echo seed > b/f
if ! "$BIN" bisync a b >/dev/null 2>&1; then
    fail "L2 bisync seed errored"
fi
echo edited-on-a > a/f
if ! "$BIN" bisync a b >/dev/null 2>&1; then
    fail "L2 bisync propagate A->B errored"
fi
if [[ "$(cat b/f)" != "edited-on-a" ]]; then
    fail "L2 bisync did not propagate A->B"
fi
echo edited-on-b > b/f
if ! "$BIN" bisync a b >/dev/null 2>&1; then
    fail "L2 bisync propagate B->A errored"
fi
if [[ "$(cat a/f)" != "edited-on-b" ]]; then
    fail "L2 bisync did not propagate B->A"
fi

# L3: hub - push real data to a local hub, verify byte-identity.
if ! "$BIN" hub-sync dataset hub >/dev/null 2>&1; then
    fail "L3 hub-sync errored"
fi
if ! diff -r dataset hub --exclude=.copia >/dev/null 2>&1; then
    fail "L3 hub tree not byte-identical"
fi

echo "dogfood-use OK: L1 sync (+incremental +exclude), L2 bisync A<->B, L3 hub round-trip - verified on real data"
