# -*- coding: utf-8 -*-
"""AST の閾値（確率）と区間長の感度分析。extract_ast_threshold_segments.py の segments.csv を読む。

録音（ファイル）ごとに，区間長・閾値・ラベルの組で次を出す:
  - active_ratio : 確率が閾値を超えた区間の割合（区間数で平均）
  - bouts_per_min: 超えた状態の始まり（連続区間の先頭）の数 / 録音の分
録音単位の要約（中央値・四分位）と，基準（AST の公開実装規定値 10.24 秒・閾値 0.5）との
スピアマン順位相関（録音の並びが基準と同じに保たれるか）を書く。

出力: summary.csv（1 行 = 区間長 × 閾値 × ラベル）と per_file.csv（1 行 = 録音 × 区間長 × 閾値 × ラベル）
実行例:
    python scripts/summarize_ast_threshold_sensitivity.py --input-dir data/others/ast_threshold_sensitivity
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LABELS = ("Speech", "Dog", "Bark", "Laughter")
THRESHOLDS = (0.1, 0.2, 0.3, 0.5, 0.7)
SEGMENTS = (5.0, 10.24)
BASELINE = (10.24, 0.5)


def per_file(df: pd.DataFrame) -> pd.DataFrame:
    """録音・区間長・閾値・ラベルごとの割合と発現数。"""
    rows = []
    # ファイル名はセッションをまたいで重複するため，録音の識別子はセッション・Phase・ファイル名。
    for (session, phase, file, seg), g in df.groupby(["session", "phase", "file", "segment_seconds"]):
        g = g.sort_values("chunk_index")
        minutes = g["chunk_duration_sec"].sum() / 60.0
        for thr in THRESHOLDS:
            for label in LABELS:
                on = (g[f"p_{label}"] > thr).to_numpy()
                starts = int(np.sum(on & np.r_[True, ~on[:-1]])) if len(on) else 0
                rows.append({"file": file, "session": session, "phase": phase, "segment_seconds": seg,
                             "threshold": thr, "label": label, "minutes": minutes,
                             "active_ratio": float(on.mean()) if len(on) else np.nan,
                             "bouts_per_min": starts / minutes if minutes > 0 else np.nan})
    return pd.DataFrame(rows)


def summarize(pf: pd.DataFrame) -> pd.DataFrame:
    """録音単位の中央値・四分位と，基準との順位相関。"""
    out = []
    base = pf[(pf.segment_seconds == BASELINE[0]) & (pf.threshold == BASELINE[1])]
    for (seg, thr, label), g in pf.groupby(["segment_seconds", "threshold", "label"]):
        b = base[base.label == label].set_index("rec")["active_ratio"]
        cur = g.set_index("rec")["active_ratio"]
        common = b.index.intersection(cur.index)
        rho = spearmanr(b[common], cur[common]).statistic if len(common) >= 3 else np.nan
        out.append({"segment_seconds": seg, "threshold": thr, "label": label,
                    "n_files": int(g["rec"].nunique()),
                    "share_files_with_activity": float((g["active_ratio"] > 0).mean()),
                    "active_ratio_median": g["active_ratio"].median(),
                    "active_ratio_q25": g["active_ratio"].quantile(0.25),
                    "active_ratio_q75": g["active_ratio"].quantile(0.75),
                    "bouts_per_min_median": g["bouts_per_min"].median(),
                    "spearman_vs_baseline": rho})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, default=Path("data/others/ast_threshold_sensitivity"))
    args = ap.parse_args()
    df = pd.read_csv(args.input_dir / "segments.csv")
    pf = per_file(df)
    pf["rec"] = pf["session"] + "/" + pf["phase"] + "/" + pf["file"]
    pf.to_csv(args.input_dir / "per_file.csv", index=False)
    summary = summarize(pf)
    summary.to_csv(args.input_dir / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
