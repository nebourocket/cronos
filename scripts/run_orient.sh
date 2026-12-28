#!/usr/bin/env bash
# 生データを含む中間ファイルは解析リポジトリの管理外出力に置きます。
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$scripts")"
if [[ "$root" == */.claude/worktrees/* ]]; then root="$(cd "$root/../../.." && pwd)"; fi
mkdir -p "$root/data/others/orient/raw"
cd "$root/data/others/orient"
node "$scripts/orient_inputs.mjs"
seq 0 5 | xargs -P6 -n1 node "$scripts/orient_frames.mjs"
node "$scripts/orient.mjs"
