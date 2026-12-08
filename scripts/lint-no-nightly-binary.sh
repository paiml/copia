#!/usr/bin/env bash
# lint-no-nightly-binary.sh — falsifier banning stale nightly binary release publishing
# (R297).
#
# Scans `.github/workflows/`, `.github/actions/` (when present), `scripts/`, and the
# top-level `Makefile` (when present) under a repository root (joining backslash line
# continuations) and fails on static patterns
# that re-introduce nightly binary build/prerelease/install/tag rules:
#   - `tag_name: nightly*` or `tag: nightly*` (GitHub Release actions)
#   - `gh release (create|upload|edit|delete|download) ... nightly`
#   - `git tag ... nightly` or `git push ... nightly`
#   - `releases/tags/nightly` or `releases/download/nightly`
#   - `refs/tags/nightly` or `git/ref(s)/tags/nightly`
#   - `-nightly-(linux|darwin|macos|windows|x86_64|aarch64|${{)` binary artifact names
#   - `nightly binary built is hard requirement` (even in comments)
#
# Scope note: static pattern lint only; dynamic values constructed via shell variables
# are outside static line-scanner scope. Files outside the roots above (other top-level
# scripts, docs, nested Makefiles) are NOT scanned.
#
# Explicitly ALLOWED:
#   - `dtolnay/rust-toolchain@nightly`, `cargo +nightly`, `rustup toolchain install nightly`
#   - `NIGHTLY-NNN` spec/ticket IDs (e.g., `NIGHTLY-001`)
#   - Normal tagged release workflows (`v*`) and nightly benchmark/Miri workflows
#
# Usage:
#   scripts/lint-no-nightly-binary.sh [--root DIR]
#   scripts/lint-no-nightly-binary.sh --self-test
#
# Exit codes:
#   0  clean (at least 1 workflow scanned, 0 violations)
#   1  violation found (or self-test failed)
#   2  usage error, missing workflow directory, unreadable file, find failure, or
#      anti-vacuity (0 files)
#   3  scanner error (awk exited with something other than 0 or 1)
#
# Symlinks are followed when they point at a regular file; dangling links and
# links to directories carry no content and are skipped with a note.
# Only this script's own path (scripts/lint-no-nightly-binary.sh) is excluded.
set -euo pipefail

SELF_BASENAME="lint-no-nightly-binary.sh"
SELF_TEST_TMP=""

cleanup_self_test() {
  if [ -n "$SELF_TEST_TMP" ] && [ -d "$SELF_TEST_TMP" ]; then
    rm -rf "${SELF_TEST_TMP:?}"
  fi
}

usage() {
  echo "usage: $0 [--root DIR] | --self-test" >&2
  exit 2
}

scan_file() {
  local file="$1"
  if [ ! -f "$file" ] || [ ! -r "$file" ]; then
    echo "lint-no-nightly-binary: cannot read file: $file" >&2
    return 2
  fi

  local rc=0
  "${LINT_AWK:-awk}" -v file="$file" '
    # True when some occurrence of command `cre` has, in its own command segment
    # (quoted strings containing whitespace or ; & | such as --notes text are
    # removed first, then the segment is cut at ; & |), a token matching `tre`.
    # Keeps unrelated "nightly" later on the line (another command, a notes
    # string) from matching.
    # Walks quotes left to right (pairing each opening quote with its own
    # close) and drops quoted strings that contain whitespace or ; & |.
    function strip_spaced_quotes(s,    out, q, j, c) {
      out = ""
      while (match(s, /["\047]/)) {
        out = out substr(s, 1, RSTART - 1)
        q = substr(s, RSTART, 1)
        s = substr(s, RSTART + 1)
        j = index(s, q)
        if (j == 0) {
          return out q s
        }
        c = substr(s, 1, j - 1)
        out = out ((c ~ /[ \t;&|]/) ? " " : (q c q))
        s = substr(s, j + 1)
      }
      return out s
    }
    function cmd_has_tok(low, cre, tre,    rest, s) {
      while (match(low, cre)) {
        rest = substr(low, RSTART + RLENGTH)
        # Strip quoted text FIRST: a ; & | inside quotes (--notes "a; b")
        # must not cut the segment before the real tag token.
        s = strip_spaced_quotes(rest)
        if (match(s, /[;&|]/)) {
          s = substr(s, 1, RSTART - 1)
        }
        if ((" " s " ") ~ tre) {
          return 1
        }
        low = rest
      }
      return 0
    }
    function check_line(line, lno,    low) {
      low = tolower(line)
      if (low ~ /nightly[ \t]+binary[ \t]+built[ \t]+is[ \t]+hard[ \t]+requirement/) {
        printf "FAIL %s:%d: stale nightly-binary hard-requirement claim (R297)\n", file, lno > "/dev/stderr"
        bad = 1
      }
      if (low ~ /^[ \t]*#/) {
        return
      }
      if (low ~ /(^|[^a-z0-9_-])(tag_name|tag):[ \t]*["\047]?nightly(-[^"\047 \t#]+)?["\047]?([ \t]|$|#)/) {
        printf "FAIL %s:%d: nightly release tag/tag_name is banned (R297)\n", file, lno > "/dev/stderr"
        bad = 1
      }
      if (cmd_has_tok(low, "gh[ \t]+release[ \t]+(create|upload|edit|delete|download)([ \t]|$)", "[ \t\"\047]nightly([-.][^ \t\"\047]*)?[\"\047]?[ \t#]")) {
        printf "FAIL %s:%d: nightly binary gh release command is banned (R297)\n", file, lno > "/dev/stderr"
        bad = 1
      }
      if (cmd_has_tok(low, "git[ \t]+(tag|push)([ \t]|$)", "[ \t:/\"\047+]nightly([-.][^ \t\"\047]*)?[\"\047]?[ \t#:]")) {
        printf "FAIL %s:%d: nightly git tag/push command is banned (R297)\n", file, lno > "/dev/stderr"
        bad = 1
      }
      if (low ~ /releases\/(tags|download)\/nightly([\/"\047 \t]|$)/) {
        printf "FAIL %s:%d: nightly release URL/API path is banned (R297)\n", file, lno > "/dev/stderr"
        bad = 1
      }
      if (low ~ /(refs\/tags\/nightly|git\/refs?\/tags\/nightly)([\/"\047 \t:^{]|$)/) {
        printf "FAIL %s:%d: nightly git tag ref manipulation is banned (R297)\n", file, lno > "/dev/stderr"
        bad = 1
      }
      if (low ~ /-nightly-(linux|darwin|macos|windows|x86_64|aarch64|\$\{\{)/) {
        printf "FAIL %s:%d: nightly binary artifact naming is banned (R297)\n", file, lno > "/dev/stderr"
        bad = 1
      }
    }
    BEGIN { bad = 0; buf = ""; buf_lno = 0 }
    {
      raw = $0
      sub(/\r$/, "", raw)
      if (buf == "") {
        buf_lno = NR
        # A whole-line comment ends at its newline even when it ends in a
        # backslash; joining it would swallow the next real command.
        if (raw ~ /^[ \t]*#/) {
          check_line(raw, NR)
          next
        }
      }
      if (raw ~ /\\[ \t]*$/) {
        sub(/\\[ \t]*$/, " ", raw)
        buf = buf raw
        next
      }
      full = buf raw
      buf = ""
      check_line(full, buf_lno)
    }
    END {
      if (buf != "") {
        check_line(buf, buf_lno)
      }
      exit bad
    }
  ' "$file" || rc=$?
  if [ "$rc" -eq 0 ] || [ "$rc" -eq 1 ]; then
    return "$rc"
  fi
  # Anything else is the scanner itself failing (regex/runtime error), not an
  # unreadable file and not a clean result.
  echo "lint-no-nightly-binary: scanner error (awk exit $rc) on: $file" >&2
  return 3
}

# Prints "skip" for symlinks with no file content (dangling, or to a directory).
skip_link() {
  local f="$1"
  if [ -L "$f" ] && { [ ! -e "$f" ] || [ -d "$f" ]; }; then
    echo "lint-no-nightly-binary: note: skipping symlink with no file content: $f" >&2
    echo skip
  fi
}

# Prints the sorted output of find (arguments passed through) or returns 2 when
# find exits non-zero. find's status is captured before sorting: a failing find
# must not hide behind a pipeline or a `done < <(...)` loop, where pipefail does
# not reach the loop. LINT_FIND overrides find for the self-test.
list_files() {
  local raw="" sorted=""
  if ! raw=$("${LINT_FIND:-find}" "$@"); then
    echo "lint-no-nightly-binary: find failed (exit non-zero) under: ${1:-?}" >&2
    return 2
  fi
  if ! sorted=$(printf '%s\n' "$raw" | LC_ALL=C sort); then
    echo "lint-no-nightly-binary: sort failed for: ${1:-?}" >&2
    return 2
  fi
  printf '%s\n' "$sorted"
}

scan_root() {
  local root="$1"
  local wf_dir="$root/.github/workflows"
  local actions_dir="$root/.github/actions"
  local scripts_dir="$root/scripts"
  local wf_scanned=0
  local action_scanned=0
  local script_scanned=0
  local violations=0
  local rc=0
  local f=""
  local base=""
  local files=""

  if [ ! -d "$wf_dir" ]; then
    echo "lint-no-nightly-binary: workflows directory not found: $wf_dir" >&2
    return 2
  fi

  if ! files=$(list_files "$wf_dir" -maxdepth 1 \( -type f -o -type l \) \( -name '*.yml' -o -name '*.yaml' \)); then
    return 2
  fi
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    [ -z "$(skip_link "$f")" ] || continue
    wf_scanned=$((wf_scanned + 1))
    rc=0
    scan_file "$f" || rc=$?
    if [ "$rc" -ge 2 ]; then
      return "$rc"
    elif [ "$rc" -ne 0 ]; then
      violations=$((violations + 1))
    fi
  done <<< "$files"

  if [ "$wf_scanned" -eq 0 ]; then
    echo "lint-no-nightly-binary: anti-vacuity failure: 0 workflow files found in $wf_dir" >&2
    return 2
  fi

  if [ -d "$actions_dir" ]; then
    if ! files=$(list_files "$actions_dir" \( -type f -o -type l \) \( -name '*.yml' -o -name '*.yaml' -o -name '*.sh' \)); then
      return 2
    fi
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      [ -z "$(skip_link "$f")" ] || continue
      action_scanned=$((action_scanned + 1))
      rc=0
      scan_file "$f" || rc=$?
      if [ "$rc" -ge 2 ]; then
        return "$rc"
      elif [ "$rc" -ne 0 ]; then
        violations=$((violations + 1))
      fi
    done <<< "$files"
  fi

  if [ -d "$scripts_dir" ]; then
    if ! files=$(list_files "$scripts_dir" \( -type f -o -type l \)); then
      return 2
    fi
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      # Exclude only this script at its own path, not any same-named file.
      if [ "$f" = "$scripts_dir/$SELF_BASENAME" ]; then
        continue
      fi
      [ -z "$(skip_link "$f")" ] || continue
      script_scanned=$((script_scanned + 1))
      rc=0
      scan_file "$f" || rc=$?
      if [ "$rc" -ge 2 ]; then
        return "$rc"
      elif [ "$rc" -ne 0 ]; then
        violations=$((violations + 1))
      fi
    done <<< "$files"
  fi

  local make_scanned=0
  if [ -e "$root/Makefile" ] && [ -z "$(skip_link "$root/Makefile")" ]; then
    make_scanned=1
    rc=0
    scan_file "$root/Makefile" || rc=$?
    if [ "$rc" -ge 2 ]; then
      return "$rc"
    elif [ "$rc" -ne 0 ]; then
      violations=$((violations + 1))
    fi
  fi

  echo "lint-no-nightly-binary: scanned $wf_scanned workflow(s), $action_scanned action file(s), $script_scanned script(s), and $make_scanned Makefile(s), $violations failing file(s)"
  if [ "$violations" -gt 0 ]; then
    return 1
  fi
  return 0
}

run_self_test() {
  local failures=0
  local rc=0

  SELF_TEST_TMP="$(mktemp -d)"
  if [ -z "$SELF_TEST_TMP" ] || [ ! -d "$SELF_TEST_TMP" ]; then
    echo "self-test: failed to create temporary directory" >&2
    return 2
  fi
  trap cleanup_self_test EXIT

  assert_case() {
    local name="$1"
    local want="$2"
    local target="$3"
    rc=0
    scan_root "$target" >/dev/null 2>&1 || rc=$?
    if [ "$rc" -ne "$want" ]; then
      echo "FAIL self-test [$name]: expected exit $want, got $rc" >&2
      failures=$((failures + 1))
    else
      echo "PASS self-test [$name]: exit $rc"
    fi
  }

  # 1. Clean tree: rust-toolchain@nightly + NIGHTLY-001 + tagged release -> exit 0
  mkdir -p "$SELF_TEST_TMP/clean/.github/workflows" "$SELF_TEST_TMP/clean/scripts"
  cat > "$SELF_TEST_TMP/clean/.github/workflows/miri.yml" <<'EOF'
name: Miri
on:
  schedule:
    - cron: '0 4 * * *'
jobs:
  miri:
    runs-on: ubuntu-latest
    steps:
      - uses: dtolnay/rust-toolchain@nightly
        with:
          components: miri
      - run: cargo +nightly miri test --lib
EOF
  cat > "$SELF_TEST_TMP/clean/.github/workflows/release.yml" <<'EOF'
name: Release
on:
  push:
    tags: ['v*']
jobs:
  release:
    runs-on: ubuntu-latest
    steps:
      # Spec ref: NIGHTLY-001 (allowed spec ID)
      - run: gh release upload "$GITHUB_REF_NAME" archive.tar.gz
EOF
  cat > "$SELF_TEST_TMP/clean/scripts/ok.sh" <<'EOF'
#!/usr/bin/env bash
# Ticket: NIGHTLY-001
echo "ok"
EOF
  assert_case "clean-toolchain-and-spec-id-passes" 0 "$SELF_TEST_TMP/clean"

  # 2. tag_name: nightly -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-tag/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - uses: softprops/action-gh-release@v3\n        with:\n          tag_name: nightly\n' \
    > "$SELF_TEST_TMP/bad-tag/.github/workflows/nightly.yml"
  assert_case "bad-tag-name-nightly" 1 "$SELF_TEST_TMP/bad-tag"

  # 3. gh release delete nightly -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-delete/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: gh release delete nightly --yes --cleanup-tag\n' \
    > "$SELF_TEST_TMP/bad-delete/.github/workflows/nightly.yml"
  assert_case "bad-gh-release-delete" 1 "$SELF_TEST_TMP/bad-delete"

  # 4. gh release create nightly -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-create/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: gh release create nightly artifacts/*\n' \
    > "$SELF_TEST_TMP/bad-create/.github/workflows/nightly.yml"
  assert_case "bad-gh-release-create" 1 "$SELF_TEST_TMP/bad-create"

  # 5. gh release upload nightly -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-upload/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: gh release upload nightly bin.tar.gz --clobber\n' \
    > "$SELF_TEST_TMP/bad-upload/.github/workflows/nightly.yml"
  assert_case "bad-gh-release-upload" 1 "$SELF_TEST_TMP/bad-upload"

  # 6. gh release edit nightly -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-edit/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: gh release edit nightly --prerelease\n' \
    > "$SELF_TEST_TMP/bad-edit/.github/workflows/nightly.yml"
  assert_case "bad-gh-release-edit" 1 "$SELF_TEST_TMP/bad-edit"

  # 7. releases/tags/nightly -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-tags-url/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: gh api repos/org/repo/releases/tags/nightly\n' \
    > "$SELF_TEST_TMP/bad-tags-url/.github/workflows/nightly.yml"
  assert_case "bad-releases-tags-nightly" 1 "$SELF_TEST_TMP/bad-tags-url"

  # 8. releases/download/nightly -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-dl-url/.github/workflows" "$SELF_TEST_TMP/bad-dl-url/scripts"
  printf 'name: CI\non: push\n' > "$SELF_TEST_TMP/bad-dl-url/.github/workflows/ci.yml"
  printf '#!/usr/bin/env bash\ncurl -fsSL https://github.com/paiml/x/releases/download/nightly/tool.tar.gz\n' \
    > "$SELF_TEST_TMP/bad-dl-url/scripts/install.sh"
  assert_case "bad-releases-download-nightly" 1 "$SELF_TEST_TMP/bad-dl-url"

  # 9. -nightly-linux- artifact naming -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-artifact/.github/workflows"
  printf 'jobs:\n  b:\n    steps:\n      - run: cp target/release/app staged/app-nightly-linux-x86_64\n' \
    > "$SELF_TEST_TMP/bad-artifact/.github/workflows/nightly.yml"
  assert_case "bad-nightly-linux-artifact" 1 "$SELF_TEST_TMP/bad-artifact"

  # 10. Stale hard-requirement claim in scripts/ -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-req/.github/workflows" "$SELF_TEST_TMP/bad-req/scripts"
  printf 'name: CI\non: push\n' > "$SELF_TEST_TMP/bad-req/.github/workflows/ci.yml"
  printf '#!/usr/bin/env bash\n# nightly binary built is hard requirement\n' \
    > "$SELF_TEST_TMP/bad-req/scripts/check.sh"
  assert_case "bad-hard-requirement-script" 1 "$SELF_TEST_TMP/bad-req"

  # 11. Anti-vacuity: empty .github/workflows/ -> exit 2
  mkdir -p "$SELF_TEST_TMP/empty/.github/workflows"
  assert_case "anti-vacuity-zero-workflows" 2 "$SELF_TEST_TMP/empty"

  # 12. Missing .github/workflows/ -> exit 2
  mkdir -p "$SELF_TEST_TMP/missing"
  assert_case "missing-workflows-dir" 2 "$SELF_TEST_TMP/missing"

  # 13. tag: nightly (ncipollo/release-action) -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-tag-key/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - uses: ncipollo/release-action@v1\n        with:\n          tag: nightly\n' \
    > "$SELF_TEST_TMP/bad-tag-key/.github/workflows/release.yml"
  assert_case "bad-tag-key-nightly" 1 "$SELF_TEST_TMP/bad-tag-key"

  # 14. git tag -f nightly && git push -f origin nightly -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-git-tag/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: git tag -f nightly && git push -f origin nightly\n' \
    > "$SELF_TEST_TMP/bad-git-tag/.github/workflows/release.yml"
  assert_case "bad-git-tag-nightly" 1 "$SELF_TEST_TMP/bad-git-tag"

  # 15. tag_name: nightly-${{ github.run_id }} -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-tag-suffix/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - uses: softprops/action-gh-release@v3\n        with:\n          tag_name: nightly-${{ github.run_id }}\n' \
    > "$SELF_TEST_TMP/bad-tag-suffix/.github/workflows/release.yml"
  assert_case "bad-tag-name-nightly-suffix" 1 "$SELF_TEST_TMP/bad-tag-suffix"

  # 16. matrix artifact name copia-nightly-${{ matrix.target }}.tar.gz -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-matrix-artifact/.github/workflows"
  printf 'jobs:\n  b:\n    steps:\n      - name: copia-nightly-${{ matrix.target }}.tar.gz\n' \
    > "$SELF_TEST_TMP/bad-matrix-artifact/.github/workflows/build.yml"
  assert_case "bad-matrix-nightly-artifact" 1 "$SELF_TEST_TMP/bad-matrix-artifact"

  # 17. gh release download nightly -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-gh-download/.github/workflows"
  printf 'jobs:\n  i:\n    steps:\n      - run: gh release download nightly -p "*.tar.gz"\n' \
    > "$SELF_TEST_TMP/bad-gh-download/.github/workflows/install.yml"
  assert_case "bad-gh-release-download-nightly" 1 "$SELF_TEST_TMP/bad-gh-download"

  # 18. Backslash-continued gh release command -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-backslash/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: |\n          gh release create \\\n            nightly artifacts/*\n' \
    > "$SELF_TEST_TMP/bad-backslash/.github/workflows/release.yml"
  assert_case "bad-backslash-continuation" 1 "$SELF_TEST_TMP/bad-backslash"

  # 19. Violation inside .github/actions/ composite action -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-action/.github/workflows" "$SELF_TEST_TMP/bad-action/.github/actions/pub"
  printf 'name: CI\non: push\n' > "$SELF_TEST_TMP/bad-action/.github/workflows/ci.yml"
  printf 'runs:\n  using: composite\n  steps:\n    - run: gh release upload nightly bin.tar.gz\n' \
    > "$SELF_TEST_TMP/bad-action/.github/actions/pub/action.yml"
  assert_case "bad-composite-action-nightly" 1 "$SELF_TEST_TMP/bad-action"

  # 20. Comment ending in a backslash must not swallow the next command -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-comment-bs/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: |\n          # note \\\n          gh release create nightly artifacts/*\n' \
    > "$SELF_TEST_TMP/bad-comment-bs/.github/workflows/release.yml"
  assert_case "bad-comment-backslash-swallow" 1 "$SELF_TEST_TMP/bad-comment-bs"

  # 21. refs/tags/nightly^{commit} (the deleted workflow's own form) -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-ref/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: git rev-parse -q --verify %s\n' "'refs/tags/nightly^{commit}'" \
    > "$SELF_TEST_TMP/bad-ref/.github/workflows/ci.yml"
  assert_case "bad-refs-tags-nightly-commit" 1 "$SELF_TEST_TMP/bad-ref"

  # 22. git/refs/tags/nightly API path -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-api-ref/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: gh api -X DELETE repos/o/r/git/refs/tags/nightly\n' \
    > "$SELF_TEST_TMP/bad-api-ref/.github/workflows/ci.yml"
  assert_case "bad-git-refs-api-nightly" 1 "$SELF_TEST_TMP/bad-api-ref"

  # 23. Commented-out rules pass; unrelated "nightly" later on a line passes -> exit 0
  mkdir -p "$SELF_TEST_TMP/ok-unrelated/.github/workflows"
  cat > "$SELF_TEST_TMP/ok-unrelated/.github/workflows/release.yml" <<'EOF'
jobs:
  r:
    steps:
      # tag_name: nightly
      - run: gh release create "$TAG" --notes "built with nightly toolchain"
      - run: gh release download v1.2 && cargo +nightly miri test
      - run: git push origin main; rustup toolchain install nightly
EOF
  assert_case "ok-comment-and-unrelated-nightly" 0 "$SELF_TEST_TMP/ok-unrelated"

  # 24. Hard-requirement claim inside a workflow comment -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-req-wf/.github/workflows"
  printf 'name: CI\n# nightly binary built is hard requirement\non: push\n' \
    > "$SELF_TEST_TMP/bad-req-wf/.github/workflows/ci.yml"
  assert_case "bad-hard-requirement-workflow-comment" 1 "$SELF_TEST_TMP/bad-req-wf"

  # 25. CRLF line endings -> exit 1 (tag_name and git push)
  mkdir -p "$SELF_TEST_TMP/bad-crlf/.github/workflows"
  printf 'jobs:\r\n  r:\r\n    steps:\r\n      - with:\r\n          tag_name: nightly\r\n' \
    > "$SELF_TEST_TMP/bad-crlf/.github/workflows/release.yml"
  assert_case "bad-crlf-tag-name" 1 "$SELF_TEST_TMP/bad-crlf"
  mkdir -p "$SELF_TEST_TMP/bad-crlf-git/.github/workflows"
  printf 'jobs:\r\n  r:\r\n    steps:\r\n      - run: git push origin nightly\r\n' \
    > "$SELF_TEST_TMP/bad-crlf-git/.github/workflows/release.yml"
  assert_case "bad-crlf-git-push" 1 "$SELF_TEST_TMP/bad-crlf-git"

  # 26. Same basename elsewhere under scripts/ is scanned, not skipped -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-samename/.github/workflows" "$SELF_TEST_TMP/bad-samename/scripts/release"
  printf 'name: CI\non: push\n' > "$SELF_TEST_TMP/bad-samename/.github/workflows/ci.yml"
  printf '#!/usr/bin/env bash\ngh release upload nightly bin.tar.gz\n' \
    > "$SELF_TEST_TMP/bad-samename/scripts/release/$SELF_BASENAME"
  assert_case "bad-same-basename-not-excluded" 1 "$SELF_TEST_TMP/bad-samename"

  # 27. Symlink under scripts/ to a violating file is scanned -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-link/.github/workflows" "$SELF_TEST_TMP/bad-link/scripts" "$SELF_TEST_TMP/bad-link/src"
  printf 'name: CI\non: push\n' > "$SELF_TEST_TMP/bad-link/.github/workflows/ci.yml"
  printf '#!/usr/bin/env bash\ngh release upload nightly bin.tar.gz\n' > "$SELF_TEST_TMP/bad-link/src/pub.sh"
  ln -s ../src/pub.sh "$SELF_TEST_TMP/bad-link/scripts/pub.sh"
  assert_case "bad-symlinked-script" 1 "$SELF_TEST_TMP/bad-link"

  # 28. Dangling symlink and symlink-to-directory in workflows are skipped -> exit 0
  mkdir -p "$SELF_TEST_TMP/ok-links/.github/workflows" "$SELF_TEST_TMP/ok-links/d.yml"
  printf 'name: CI\non: push\n' > "$SELF_TEST_TMP/ok-links/.github/workflows/ci.yml"
  ln -s ../../nope.yml "$SELF_TEST_TMP/ok-links/.github/workflows/dangling.yml"
  ln -s ../../d.yml "$SELF_TEST_TMP/ok-links/.github/workflows/dir.yml"
  assert_case "ok-dangling-and-dir-symlinks" 0 "$SELF_TEST_TMP/ok-links"

  # 29. awk failing (exit 2) is a scanner error (3), not "unreadable file" (2)
  mkdir -p "$SELF_TEST_TMP/awk-err/.github/workflows" "$SELF_TEST_TMP/awk-err-bin"
  printf 'name: CI\non: push\n' > "$SELF_TEST_TMP/awk-err/.github/workflows/ci.yml"
  printf '#!/bin/sh\nexit 2\n' > "$SELF_TEST_TMP/awk-err-bin/awk"
  chmod +x "$SELF_TEST_TMP/awk-err-bin/awk"
  LINT_AWK="$SELF_TEST_TMP/awk-err-bin/awk" assert_case "awk-error-is-scanner-error" 3 "$SELF_TEST_TMP/awk-err"

  # 30. A quoted ; & | must not cut the segment before the tag -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-quoted-delim/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: gh release create --notes "a; b" nightly\n      - run: gh release create --notes "x|y" nightly\n' \
    > "$SELF_TEST_TMP/bad-quoted-delim/.github/workflows/release.yml"
  assert_case "bad-quoted-delimiter-in-notes" 1 "$SELF_TEST_TMP/bad-quoted-delim"
  mkdir -p "$SELF_TEST_TMP/bad-quoted-amp/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: git tag -m "a&&b" nightly\n' \
    > "$SELF_TEST_TMP/bad-quoted-amp/.github/workflows/release.yml"
  assert_case "bad-quoted-ampersand-git-tag" 1 "$SELF_TEST_TMP/bad-quoted-amp"

  # 31. Top-level Makefile is scanned -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-makefile/.github/workflows"
  printf 'name: CI\non: push\n' > "$SELF_TEST_TMP/bad-makefile/.github/workflows/ci.yml"
  printf 'publish:\n\tgh release upload nightly bin.tar.gz\n' > "$SELF_TEST_TMP/bad-makefile/Makefile"
  assert_case "bad-makefile-nightly" 1 "$SELF_TEST_TMP/bad-makefile"

  # 32. git tag -f nightly-<suffix> (suffixed tag, as the gh release rule covers) -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-git-tag-suffix/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: git tag -f nightly-2026\n' \
    > "$SELF_TEST_TMP/bad-git-tag-suffix/.github/workflows/release.yml"
  assert_case "bad-git-tag-nightly-suffix" 1 "$SELF_TEST_TMP/bad-git-tag-suffix"

  # 33. git push origin nightly-$GITHUB_RUN_ID (suffixed push target) -> exit 1
  mkdir -p "$SELF_TEST_TMP/bad-git-push-suffix/.github/workflows"
  printf 'jobs:\n  r:\n    steps:\n      - run: git push origin nightly-$GITHUB_RUN_ID\n' \
    > "$SELF_TEST_TMP/bad-git-push-suffix/.github/workflows/release.yml"
  assert_case "bad-git-push-nightly-suffix" 1 "$SELF_TEST_TMP/bad-git-push-suffix"

  # 34. find exits non-zero while listing the workflows directory -> exit 2 (hard error,
  #     not a silent empty or partial scan)
  mkdir -p "$SELF_TEST_TMP/find-err/.github/workflows" "$SELF_TEST_TMP/find-err-bin"
  printf 'name: CI\non: push\n' > "$SELF_TEST_TMP/find-err/.github/workflows/ci.yml"
  printf '#!/bin/sh\nexit 1\n' > "$SELF_TEST_TMP/find-err-bin/find"
  chmod +x "$SELF_TEST_TMP/find-err-bin/find"
  LINT_FIND="$SELF_TEST_TMP/find-err-bin/find" assert_case "find-error-is-hard-error" 2 "$SELF_TEST_TMP/find-err"

  cleanup_self_test
  trap - EXIT

  if [ "$failures" -ne 0 ]; then
    echo "lint-no-nightly-binary: self-test FAILED ($failures case(s))" >&2
    return 1
  fi
  echo "lint-no-nightly-binary: all self-test cases passed"
  return 0
}

main() {
  local mode="scan"
  local root=""

  while [ $# -gt 0 ]; do
    case "$1" in
      --self-test)
        mode="self-test"
        shift
        ;;
      --root)
        [ $# -ge 2 ] || usage
        root="$2"
        shift 2
        ;;
      -h|--help)
        usage
        ;;
      *)
        echo "lint-no-nightly-binary: unknown argument: $1" >&2
        usage
        ;;
    esac
  done

  if [ "$mode" = "self-test" ]; then
    run_self_test
    return $?
  fi

  if [ -z "$root" ]; then
    root="$(cd "$(dirname "$0")/.." && pwd)"
  fi

  scan_root "$root"
}

main "$@"
