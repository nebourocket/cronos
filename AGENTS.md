# AGENTS.md — cronos (CRONOS 研究の解析)

このリポジトリで作業するエージェントへの決まり。共通の決まりは ~/.config/agents/AGENTS.md。

## 3 つのリポジトリの連携 (2026-11-27 ユーザー指定)

CRONOS の研究は 3 つのリポジトリを兄弟フォルダ (`~/dev/`) に並べて進める。どれか 1 つを変えたら、残りに必要な更新も同じ作業の中でやる。

| リポジトリ | 役割 | 置くもの |
| :--- | :--- | :--- |
| `cronos` | 解析 | `scripts/` (特徴量の抽出・検定・機械学習)。出力は `data/others/` と `data/output/` (git 管理外)。README の表に 1 行 |
| `ai_beamer_pptx` | 図・数値・スライド | `scripts/make_*.py` が cronos の出力を読み、`presentation/generated/*.tex` (`\nv` の数値・表) と `presentation/figures/` (スライドの図) を書く。`scripts/rebuild_all.sh` に足す |
| `latex_master_thesis` | 修士論文 (Overleaf と GitHub 連携) | `main.tex`。数値は `generated/` (`scripts/sync_generated.sh` でスライドのリポジトリから写す)。図は `figures/` |

決まり:

1. **新しい解析・機械学習をしたら、必ず修論に書く**。本編のストーリーに合わなければ付録に節を足す (やったことは全部残す)。スライドは本編の流れに要るときだけ足す。
2. 流れは cronos (スクリプトと README) → ai_beamer_pptx (図と数値のスクリプト、generated) → 修論 (`sync_generated.sh` → 本文)。それぞれ 1 Issue = 1 PR で、PR 本文に他のリポジトリの PR 番号を書く。
3. 数値・表は手で打たない。cronos の出力からコードで作り、`\nv{key}` と生成した `tab_*.tex` で読む。
4. **修論とスライドの図は分ける**。スライドの図は大きな文字の簡潔な図、修論の図は論文に載せる図 (情報系の論文の体裁: 白地・軸と単位・凡例・本文と同じ用語・必要な詳細) として別に作る。修論の図の名前は `thesis_*.pdf`。
5. 修論は Overleaf と GitHub で連携している。作業の前に `git pull`、main に入れたらユーザーに Overleaf の「GitHub → Pull」を頼む。
6. 文献は、文献データベースや出版社のページで中身を確かめたものだけ使い、確かめた範囲 (要旨・全文) で書く。
