#!/usr/bin/env bash
# 重い処理 (音声の特徴量の抽出・rebuild_all.sh・スライドのビルド) を、メモリの上限つき・低い優先度で動かす入口 (#684)。
#
# 上限なしで動かすと WSL のメモリが足りなくなり、ほかのプロセスごと強制終了されたり Windows が
# 不安定になったりした (2026-10-23〜24)。systemd-run の scope に入れると、上限を超えたときに
# 止まるのはこのコマンドだけになる。
#
#   bash dev/cronos/scripts/heavy.sh <コマンド> [引数...]
#   HEAVY_MEM=20G bash dev/cronos/scripts/heavy.sh python feature_extractor_audio_wallcam.py --workers 2
#
#   HEAVY_MEM   メモリの上限 (既定 12G)。WSL に渡すメモリ (dotfiles の wsl/.wslconfig、40GB) より小さくする
#   HEAVY_NICE  CPU の優先度 (既定 10。大きいほど Windows の操作を優先する)
# 上限の中で動いているときは HEAVY_SCOPE=1 になる (rebuild_all.sh が二重に入らないための目印)。
set -euo pipefail
if [[ $# -eq 0 ]]; then
  sed -n '2,13p' "$0"
  exit 2
fi
MEM=${HEAVY_MEM:-12G}
NICE=${HEAVY_NICE:-10}
export HEAVY_SCOPE=1
# ユーザーの systemd に届くときだけ scope に入れる (scope の中のコマンドはこのシェルの環境変数を引き継ぐ)
if command -v systemd-run >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
  echo "[heavy] メモリ上限 $MEM・優先度 $NICE で動かします: $*" >&2
  exec systemd-run --user --scope --quiet -p "MemoryMax=$MEM" -p MemorySwapMax=2G --nice="$NICE" "$@"
fi
echo "[heavy] systemd-run が使えないので、メモリ上限なし・優先度 $NICE で動かします: $*" >&2
exec nice -n "$NICE" "$@"
