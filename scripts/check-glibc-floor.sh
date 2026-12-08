#!/usr/bin/env bash
# check-glibc-floor.sh — the built binary must run on the oldest fleet glibc (R297).
#
# Reads the GLIBC_ symbol versions a binary needs and fails when the highest one
# is above FLEET_GLIBC_MAX (the OLDEST glibc any fleet machine runs; measured
# 2026-08-23: lambda-labs 2.35, intel 2.35, gx10 2.39). Raise it only when the
# oldest machine is upgraded, never to make a red build green.
# FALSIFIABLE: FLEET_GLIBC_MAX=2.30 must fail on a real build, because Rust std
# needs 2.34 regardless; the self-test covers the same case with stub tools.
#
# Symbols come from `objdump -T`. The host binutils may not know a cross
# target's ELF format (aarch64), so when objdump fails, or exits 0 but prints no
# GLIBC_ symbol, the check reads `readelf -W --dyn-syms` instead.
#
# Usage:
#   scripts/check-glibc-floor.sh BINARY
#   scripts/check-glibc-floor.sh --self-test
#
# Environment: FLEET_GLIBC_MAX (required), OBJDUMP, READELF, GLIBC_GREP (tool
# overrides; the self-test points them at stubs).
#
# Exit codes:
#   0  floor holds
#   1  floor rose above FLEET_GLIBC_MAX (or self-test failed)
#   2  usage error (no binary, no FLEET_GLIBC_MAX)
#   3  no GLIBC_ symbol could be read (both readers failed or found none)
#   4  grep itself failed (status other than 0 or 1)
set -euo pipefail

SELF_TEST_TMP=""

cleanup_self_test() {
  if [ -n "$SELF_TEST_TMP" ] && [ -d "$SELF_TEST_TMP" ]; then
    rm -rf "${SELF_TEST_TMP:?}"
  fi
}

usage() {
  echo "usage: FLEET_GLIBC_MAX=X.Y $0 BINARY | --self-test" >&2
  exit 2
}

check_floor() {
  local bin="$1"
  local max="${FLEET_GLIBC_MAX:-}"
  local objdump="${OBJDUMP:-objdump}"
  local readelf="${READELF:-readelf}"
  local grep_bin="${GLIBC_GREP:-grep}"
  local syms="" vers="" rc=0 need="" highest=""

  if [ -z "$max" ]; then
    echo "check-glibc-floor: FLEET_GLIBC_MAX is not set" >&2
    return 2
  fi
  if [ ! -f "$bin" ]; then
    echo "check-glibc-floor: no binary at $bin" >&2
    return 2
  fi

  # objdump first; fall back to readelf when it fails OR finds no GLIBC_ symbol.
  if syms=$("$objdump" -T "$bin" 2>/dev/null) && [[ "$syms" == *GLIBC_* ]]; then
    :
  elif syms=$("$readelf" -W --dyn-syms "$bin"); then
    :
  else
    echo "check-glibc-floor: neither objdump nor readelf could read $bin — refusing to guess" >&2
    return 3
  fi

  # grep exit 1 is a miss (handled by the empty check below); anything else is an error.
  rc=0
  vers=$(printf '%s\n' "$syms" | "$grep_bin" -oE 'GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?') || rc=$?
  if [ "$rc" -gt 1 ]; then
    echo "check-glibc-floor: grep failed (exit $rc) reading symbols of $bin" >&2
    return 4
  fi
  need=$(printf '%s\n' "$vers" | while IFS= read -r v; do if [ -n "$v" ]; then printf '%s\n' "${v#GLIBC_}"; fi; done | sort -uV | tail -n 1)
  if [ -z "$need" ]; then
    echo "check-glibc-floor: could not read any GLIBC_ symbol from $bin — refusing to guess" >&2
    return 3
  fi

  echo "binary requires glibc $need; fleet floor is $max"
  highest=$(printf '%s\n%s\n' "$need" "$max" | sort -V | tail -n 1)
  if [ "$highest" != "$max" ]; then
    echo "::error::glibc floor rose to $need, above the fleet's $max."
    echo "This binary will not RUN on the machines that install it."
    printf '%s\n' "$syms" | while IFS= read -r line; do
      case "$line" in *"GLIBC_$need"*) printf '%s\n' "$line" ;; esac
    done | sort -u
    return 1
  fi
  return 0
}

run_self_test() {
  local failures=0 rc=0
  SELF_TEST_TMP="$(mktemp -d)"
  trap cleanup_self_test EXIT
  local t="$SELF_TEST_TMP"
  local bin="$t/copia"
  printf 'ELF' > "$bin"

  # Stub writer: name, exit status, text printed on stdout. The text goes to a
  # data file byte-for-byte and the stub cats it, so the stub is plain /bin/sh
  # (dash-safe) and never depends on bash-only %q quoting.
  stub() {
    printf '%s' "$3" > "$t/$1.out"
    printf '#!/bin/sh\ncat "%s"\nexit %s\n' "$t/$1.out" "$2" > "$t/$1"
    chmod +x "$t/$1"
  }
  local ok_syms=$'0000 DF *UND* GLIBC_2.2.5 memcpy\n0000 DF *UND* GLIBC_2.34 __libc_start_main\n0000 DF *UND* GLIBC_2.17 clock_gettime\n'
  local high_syms=$'0000 DF *UND* GLIBC_2.34 __libc_start_main\n0000 DF *UND* GLIBC_2.39 pidfd_getpid\n'
  stub objdump-ok 0 "$ok_syms"
  stub objdump-high 0 "$high_syms"
  stub objdump-none 0 $'0000 DF *UND* foo\n'
  stub objdump-empty 0 ""
  stub objdump-fail 1 ""
  stub readelf-ok 0 "$ok_syms"
  stub readelf-high 0 "$high_syms"
  stub readelf-none 0 $'1: 0000 0 FUNC GLOBAL DEFAULT UND foo\n'
  stub readelf-fail 1 ""
  stub grep-err 2 ""

  assert_case() {
    local name="$1" want="$2"
    shift 2
    rc=0
    env "$@" bash -c 'source "$0" --source-only; check_floor "$1"' "$SCRIPT_PATH" "$bin" >/dev/null 2>&1 || rc=$?
    if [ "$rc" -ne "$want" ]; then
      echo "FAIL self-test [$name]: expected exit $want, got $rc" >&2
      failures=$((failures + 1))
    else
      echo "PASS self-test [$name]: exit $rc"
    fi
  }

  assert_case "floor-ok" 0 FLEET_GLIBC_MAX=2.35 OBJDUMP="$t/objdump-ok" READELF="$t/readelf-fail"
  # need == max is inside the floor (2.34 == 2.34 in ok_syms): must stay exit 0
  assert_case "floor-equal-boundary" 0 FLEET_GLIBC_MAX=2.34 OBJDUMP="$t/objdump-ok" READELF="$t/readelf-fail"
  assert_case "above-floor" 1 FLEET_GLIBC_MAX=2.35 OBJDUMP="$t/objdump-high" READELF="$t/readelf-fail"
  assert_case "falsifier-2.30" 1 FLEET_GLIBC_MAX=2.30 OBJDUMP="$t/objdump-ok" READELF="$t/readelf-fail"
  assert_case "no-symbols" 3 FLEET_GLIBC_MAX=2.35 OBJDUMP="$t/objdump-none" READELF="$t/readelf-none"
  assert_case "both-readers-fail" 3 FLEET_GLIBC_MAX=2.35 OBJDUMP="$t/objdump-fail" READELF="$t/readelf-fail"
  assert_case "objdump-fail-readelf-ok" 0 FLEET_GLIBC_MAX=2.35 OBJDUMP="$t/objdump-fail" READELF="$t/readelf-ok"
  assert_case "objdump-empty-exit0-falls-back" 1 FLEET_GLIBC_MAX=2.35 OBJDUMP="$t/objdump-empty" READELF="$t/readelf-high"
  assert_case "objdump-no-glibc-exit0-falls-back" 0 FLEET_GLIBC_MAX=2.35 OBJDUMP="$t/objdump-none" READELF="$t/readelf-ok"
  assert_case "grep-error" 4 FLEET_GLIBC_MAX=2.35 OBJDUMP="$t/objdump-ok" READELF="$t/readelf-fail" GLIBC_GREP="$t/grep-err"
  assert_case "floor-unset" 2 FLEET_GLIBC_MAX= OBJDUMP="$t/objdump-ok" READELF="$t/readelf-fail"

  cleanup_self_test
  trap - EXIT
  if [ "$failures" -ne 0 ]; then
    echo "check-glibc-floor: self-test FAILED ($failures case(s))" >&2
    return 1
  fi
  echo "check-glibc-floor: all self-test cases passed"
  return 0
}

SCRIPT_PATH="${BASH_SOURCE[0]}"

main() {
  case "${1:-}" in
    --self-test) run_self_test ;;
    --source-only) return 0 ;;
    ""|-h|--help) usage ;;
    *) check_floor "$1" ;;
  esac
}

if [ "${1:-}" = "--source-only" ]; then
  return 0 2>/dev/null || exit 0
fi
main "$@"
