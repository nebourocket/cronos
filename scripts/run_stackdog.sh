#!/usr/bin/env bash
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$scripts")"
if [[ "$root" == */.claude/worktrees/* ]]; then root="$(cd "$root/../../.." && pwd)"; fi
node "$scripts/stackdog.mjs" prepare
cd "$root/data/others/stackdog"
OMP_NUM_THREADS=1 node "$scripts/stack_fit.mjs"
node "$scripts/stackdog.mjs"
