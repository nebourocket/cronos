#!/usr/bin/env bash
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$scripts")"
if [[ "$root" == */.claude/worktrees/* ]]; then root="$(cd "$root/../../.." && pwd)"; fi
python3 "$scripts/stackdog.py" prepare
cd "$root/data/others/stackdog"
OMP_NUM_THREADS=1 python3 "$scripts/stack_fit.py"
python3 "$scripts/stackdog.py"
