#!/usr/bin/env bash
# Every job that calls the reusable sovereign-ci.yml must pin runs_on to an X64 runner:
# the default ["self-hosted","clean-room"] also matches arm64 gx10 pools, where the pinned
# sovereign-ci image has no arm64 manifest and "Initialize containers" fails (copia #70 class).
set -euo pipefail
rc=0
for f in .github/workflows/*.yml; do
  awk -v f="$f" '
    /^  [A-Za-z0-9_-]+:[[:space:]]*$/ { if (uses && !x64) { print f ": job " job " uses sovereign-ci.yml without an X64 runs_on"; bad=1 } job=$1; uses=0; x64=0 }
    /uses: paiml\/\.github\/\.github\/workflows\/sovereign-ci\.yml/ { uses=1 }
    /runs_on:.*X64/ { x64=1 }
    END { if (uses && !x64) { print f ": job " job " uses sovereign-ci.yml without an X64 runs_on"; bad=1 } exit bad }
  ' "$f" || rc=1
done
[ "$rc" -eq 0 ] && echo "ok: every sovereign-ci.yml caller pins X64"
exit "$rc"
