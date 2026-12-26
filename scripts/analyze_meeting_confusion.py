#!/usr/bin/env python3
"""ミーティング アクション用の既存結果分析（混同行列・class_weight 比較）。2026-12-26。

新規の学習は行わず、既存の 4 解析（v2 / reg / epv10 / auc）の results.json を再解析する。
2026-12-26 ミーティングのアクション 2（混同行列で成功/失敗のどちらを誤るか確認）と
アクション 3（class_weight="balanced" の効果確認）に対応。

入力（data/others/）:
  - annotation_experiments_cv10_tuned_v2/window_{11,12,13}/results.json（Validation Macro F1 選択）
  - annotation_experiments_cv10_regularized/window_{11,12,13}/results.json（正則化）
  - annotation_experiments_cv10_epv10/window_{11,12,13}/results.json（極小重み）
  - annotation_experiments_cv10_auc/window_{11,12,13}/results.json（Validation ROC AUC 選択）

出力（--output-dir、既定は data/others/meeting_20270106/）:
  - confusion_summary.csv: 全条件×手法の pooled confusion matrix・成功/失敗リコール
  - confusion_val_best.csv: 各条件の Val 最良手法（v2/reg/epv10 は Val Macro F1、auc は Val AUC）の混同行列
  - confusion_figure.png: 解析別の「全 72 試行 Test 正解率 × 成功リコール」散布図
  - class_weight_summary.csv: 窓 1-1 の candidate_summary から class_weight None vs balanced の
    Validation Macro F1 / AUC を比較（LR・Linear SVM・RBF-SVM・RF・ET のみ、グリッドに含む手法）

実行例: conda run -n gpu python scripts/analyze_meeting_confusion.py --data-root /home/lonebula/dev/cronos/data/others
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 図の日本語には TrueType の IPAexGothic を使う（Noto CJK は PDF 埋め込みで崩れるため）
plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]

# 値は data/others 以下のディレクトリ名（実際のパスは --data-root から組み立てる）
ROOTS = {
    "v2": "annotation_experiments_cv10_tuned_v2",
    "reg": "annotation_experiments_cv10_regularized",
    "epv10": "annotation_experiments_cv10_epv10",
    "auc": "annotation_experiments_cv10_auc",
}
WINDOWS = {"11": "1-1", "12": "1-2", "13": "1-3"}


def load(root: Path, w: str) -> dict | None:
    """window_{w}/results.json を読む。存在しなければ None（解析によって窓の有無が違うため）。"""
    p = root / f"window_{w}" / "results.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def best_method(info: dict, metric: str) -> str | None:
    """Val 最良手法（指標が欠損している手法は無視）。全部欠損なら None。"""
    best, best_v = None, -np.inf
    for m, md in info["methods"].items():
        v = md["stats"].get(metric)
        if v is not None and np.isfinite(v) and v > best_v:
            best, best_v = m, v
    return best


def collect_confusion(out: Path) -> None:
    """全条件×手法の pooled 混同行列と、Val 最良手法の混同行列を集計する。"""
    rows = []
    best_rows = []
    for tag, root in ROOTS.items():
        # 選択指標は解析ごとに違う（auc だけ Val AUC、他は Val Macro F1）
        metric = "validation_auc_mean" if tag == "auc" else "validation_macro_f1_mean"
        for w, wname in WINDOWS.items():
            res = load(root, w)
            if res is None:
                continue
            for ek, info in res["experiments"].items():
                if info.get("status") != "evaluated":
                    continue
                bm = best_method(info, metric)
                for m, md in info["methods"].items():
                    pt = md["pooled_test"]
                    cm = pt.get("confusion_matrix")
                    if cm is None:
                        continue
                    # 混同行列は [[TN 失敗→失敗, FP 失敗→成功], [FN 成功→失敗, TP 成功→成功]]
                    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
                    rows.append({
                        "analysis": tag, "window": wname, "experiment": ek, "method": m,
                        "is_val_best": m == bm, "pool_acc": pt["accuracy"],
                        "pool_macro_f1": pt["macro_f1"],
                        "TN_fail_ok": tn, "FP_fail_as_succ": fp,
                        "FN_succ_as_fail": fn, "TP_succ_ok": tp,
                        "succ_recall": tp / (tp + fn) if (tp + fn) else np.nan,
                        "fail_recall": tn / (tn + fp) if (tn + fp) else np.nan,
                        "pred_all_fail": int(fp == 0 and tp == 0),
                    })
                if bm is None:
                    continue
                pt = info["methods"][bm]["pooled_test"]
                cm = pt["confusion_matrix"]
                best_rows.append({
                    "analysis": tag, "window": wname, "experiment": ek, "best_method": bm,
                    "val_metric": metric, "val_best_value": info["methods"][bm]["stats"][metric],
                    "pool_acc": pt["accuracy"], "pool_macro_f1": pt["macro_f1"],
                    "FN_succ_as_fail": cm[1][0], "TP_succ_ok": cm[1][1],
                    "succ_recall": cm[1][1] / (cm[1][1] + cm[1][0]) if (cm[1][1] + cm[1][0]) else np.nan,
                })

    df = pd.DataFrame(rows)
    df.to_csv(out / "confusion_summary.csv", index=False)
    bd = pd.DataFrame(best_rows)
    bd.to_csv(out / "confusion_val_best.csv", index=False)

    # 図: 解析別に「全 72 試行 Test 正解率 × 成功リコール」を散布図にする。
    # 右下（正解率が高くリコールが 0）に集まる条件は「失敗だけ当てている」ことを示す。
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
    for ax, tag in zip(axes, ["v2", "reg", "epv10"]):
        sub = bd[bd.analysis == tag]
        ax.scatter(sub.pool_acc, sub.succ_recall, s=18, alpha=0.75, color="#3B6FB6")
        ax.axvline(0.5, color="#C2504D", ls="--", lw=1, label="chance (0.5)")
        ax.axhline(0.0, color="#888888", ls=":", lw=0.8)
        ax.set_title(f"{tag}: Val 最良手法（n={len(sub)} 条件）")
        ax.set_xlabel("全72試行 Test 正解率")
        ax.set_xlim(0.3, 1.02)
    axes[0].set_ylabel("成功（TP）を当てられた割合\n= success recall")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "confusion_figure.png", dpi=200)
    plt.close(fig)
    return bd


def collect_class_weight(out: Path) -> pd.DataFrame:
    """窓 1-1 の candidate_summary から class_weight None vs balanced の Val 指標を比較する。

    グリッドに class_weight を含むのは LR・Linear SVM・RBF-SVM・RF・ET の 5 手法のみ
    （XGBoost/LightGBM/MLP/Ensemble の v2 グリッドには class_weight がない）。
    """
    cw_rows = []
    res = load(ROOTS["v2"], "11")
    for ek, info in res["experiments"].items():
        if info.get("status") != "evaluated":
            continue
        for m in ["Logistic Regression", "Linear SVM", "RBF-SVM", "Random Forest", "Extra Trees"]:
            for cand in info["methods"][m].get("candidate_summary", []):
                cw_rows.append({
                    "experiment": ek, "method": m,
                    "class_weight": str(cand["params"].get("class_weight", "（グリッド外）")),
                    "val_macro_f1_mean": cand.get("val_macro_f1_mean"),
                    "val_auc_mean": cand.get("val_auc_mean"),
                })
    cw = pd.DataFrame(cw_rows)
    agg = (cw.groupby(["method", "class_weight"])
             .agg(n=("val_macro_f1_mean", "size"),
                  val_f1_mean=("val_macro_f1_mean", "mean"),
                  val_f1_max=("val_macro_f1_mean", "max"),
                  val_auc_mean=("val_auc_mean", "mean"),
                  val_auc_max=("val_auc_mean", "max"))
             .reset_index())
    agg.to_csv(out / "class_weight_summary.csv", index=False)
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="cronos の data/others ディレクトリ（既存 results.json のある場所）")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="既定は <data-root>/meeting_20270106")
    args = parser.parse_args()
    global ROOTS
    ROOTS = {k: args.data_root / v for k, v in ROOTS.items()}
    if args.output_dir is None:
        args.output_dir = args.data_root / "meeting_20270106"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bd = collect_confusion(args.output_dir)
    agg = collect_class_weight(args.output_dir)
    print("== confusion (Val 最良手法の平均) ==")
    print(bd.groupby("analysis")[["pool_acc", "succ_recall", "FN_succ_as_fail", "TP_succ_ok"]].mean().round(3))
    print("== class_weight (窓 1-1, v2) ==")
    print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
