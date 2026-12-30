#!/usr/bin/env bash
# 生データを含む中間ファイルは解析リポジトリの管理外出力に置きます。
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$scripts")"
if [[ "$root" == */.claude/worktrees/* ]]; then root="$(cd "$root/../../.." && pwd)"; fi
mkdir -p "$root/data/others/orient/raw"
cd "$root/data/others/orient"
python3 "$scripts/orient_inputs.py"
seq 0 5 | xargs -P6 -n1 python3 "$scripts/orient_frames.py"
python3 "$scripts/orient.py"
