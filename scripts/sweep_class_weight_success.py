#!/usr/bin/env python3
"""成功ラベルの誤判定ペナルティ（手動 class_weight）をスイープして再解析する。2026-12-26。

2026-12-26 ミーティングのアクション 3 の発展版。ユーザー指定:
「class_weight を正解ラベル寄りにして、正解ラベルを間違えると罰を大きくしてみて」。

成功（正解迂回）を失敗と予測したときのペナルティを重み w で強める:
  class_weight = {0: 1.0, 1: w}
を 5 手法（LR・Linear SVM・RBF-SVM・RF・ET）に適用し、
  - w = 1（ペナルティなし＝None 相当）
  - "balanced"（sklearn の自動重み。Train fold で失敗/成功 ≈ 3.4:1）
  - w ∈ {2, 4, 8, 16}
を比較する。他のハイパーパラメータは各手法の default を使う（重みの効果だけを見る）。

対象: 実験 1（基礎特徴量）・窓 1-1・cv10_split.json と同じ犬単位 10-fold。
Train fold のみで標準化・学習し、全 10 fold の Test 予測を pooled OOF として集計する。

出力（--output-dir、既定は <data-root>/meeting_20270106/）:
  - class_weight_sweep.csv: 手法 × 重みごとの Val 指標（fold 平均）と pooled OOF 混同行列
  - class_weight_sweep_figure.png: 重み比に対する成功リコール・失敗リコール・Macro F1・AUC
  - class_weight_sweep_summary.txt: 要約

実行例:
  conda run -n gpu python scripts/sweep_class_weight_success.py \
    --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \
    --data-root /mnt/c/cronos_data_edit \
    --split-file /home/lonebula/dev/cronos/data/others/annotation_experiments_cv10_tuned_v2/cv10_split.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 図の日本語には TrueType の IPAexGothic を使う（Noto CJK は PDF 埋め込みで崩れるため）
plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]

from train_annotation_demo_cooccurrence_logistic import annotation_paths
from train_annotation_demo_cv10_tuned import (
    build_pipeline as build_base_pipeline,
    extract_all_matrices,
    PARAM_GRIDS as BASE_PARAM_GRIDS,
)
from train_pre_release_annotation_logistic import (
    outcomes_for_unsealed_dogs, phase1_dog_ids,
)

METHODS = ["Logistic Regression", "Linear SVM", "RBF-SVM", "Random Forest", "Extra Trees"]
# 成功クラス（label=1）の重み。失敗クラスは常に 1.0。
MANUAL_WEIGHTS = [2.0, 4.0, 8.0, 16.0]
# 図の x 軸（重み比）に置くときの balanced の代表値は fold ごとに計算して使う
METHOD_COLORS = {
    "Logistic Regression": "#3B6FB6",
    "Linear SVM": "#4C9F70",
    "RBF-SVM": "#C2504D",
    "Random Forest": "#8E6BB5",
    "Extra Trees": "#C98A2D",
}


def score_of(model, x):
    """AUC 用の連続スコア。predict_proba があれば成功確率、なければ decision_function。"""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", default="1-1", choices=["1-1", "1-2", "1-3"])
    parser.add_argument("--experiments", nargs="+", default=["1"],
                        help="実験キー（既定は実験 1 のみ。2_pair 8 などを足せる）")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 対象試行と分割は cv10 本編と同一のものを使う
    all_dogs = set(phase1_dog_ids(args.session_file))
    outcomes = outcomes_for_unsealed_dogs(args.session_file, all_dogs)
    permitted = {key[2] for key in outcomes}
    paths = annotation_paths(args.session_file, args.data_root, permitted, set(outcomes))
    split = json.loads(args.split_file.read_text(encoding="utf-8"))

    rows = []
    for exp_key in args.experiments:
        for wname in {args.window}:
            pass  # 実装上は 1 窓ずつ呼ぶ想定
        matrices = extract_all_matrices(paths, outcomes, args.window)
        mat = matrices[exp_key]
        keys = sorted(mat.index)
        y_all = pd.Series([outcomes[k] for k in keys], index=pd.MultiIndex.from_tuples(keys))
        dogs_idx = mat.index.get_level_values("dog")

        for method in METHODS:
            default_params = dict(BASE_PARAM_GRIDS[method]["default"])
            # 重みの設定リスト: None / balanced / 手動 {0:1, 1:w}
            settings = [("none", None)] + [("balanced", "balanced")] + \
                       [(f"w{int(w)}", {0: 1.0, 1: w}) for w in MANUAL_WEIGHTS]
            for label, cw in settings:
                params = dict(default_params)
                params["class_weight"] = cw
                oof = []
                balanced_ratios = []
                for fold in split["folds"]:
                    tr_mask = dogs_idx.isin(set(fold["train_dogs"]))
                    va_mask = dogs_idx.isin(set(fold["validation_dogs"]))
                    te_mask = dogs_idx.isin(set(fold["test_dogs"]))
                    x_tr_full, y_tr = mat.loc[tr_mask], y_all.loc[tr_mask]
                    x_va_full, y_va = mat.loc[va_mask], y_all.loc[va_mask]
                    x_te, y_te = mat.loc[te_mask], y_all.loc[te_mask]
                    # Train 内で定数列を落とす（cv10 本編と同じ前処理方針）
                    informative = x_tr_full.nunique(dropna=False) > 1
                    x_tr = x_tr_full.loc[:, informative]
                    x_va = x_va_full.loc[:, informative]
                    x_te = x_te.loc[:, informative]

                    n0 = int((y_tr == 0).sum())
                    n1 = int((y_tr == 1).sum())
                    if cw == "balanced":
                        balanced_ratios.append(n0 / n1)

                    model = build_base_pipeline(method, params)
                    model.fit(x_tr, y_tr)
                    va_pred = model.predict(x_va)
                    va_score = score_of(model, x_va)
                    te_score = score_of(model, x_te)
                    for y_true, y_pred, y_sco, split_name in [
                        (y_va, va_pred, va_score, "validation"),
                        (y_te, model.predict(x_te), te_score, "test"),
                    ]:
                        # 犬単位のマスクなので 1 fold の Validation/Test は複数試行ある
                        for yt, yp, ys in zip(np.asarray(y_true), np.asarray(y_pred),
                                              np.asarray(y_sco)):
                            oof.append({
                                "split": split_name, "fold": fold["fold"],
                                "y_true": int(yt), "y_pred": int(yp), "y_score": float(ys),
                            })
                oof = pd.DataFrame(oof)
                va = oof[oof.split == "validation"]
                te = oof[oof.split == "test"]
                cm = confusion_matrix(te.y_true, te.y_pred, labels=[0, 1])
                tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
                rows.append({
                    "experiment": exp_key, "window": args.window, "method": method,
                    "weight_setting": label,
                    "success_weight": (np.mean(balanced_ratios) if cw == "balanced"
                                       else (cw[1] if isinstance(cw, dict) else 1.0)),
                    "success_to_fail_ratio": (np.mean(balanced_ratios) if cw == "balanced"
                                              else (cw[1] if isinstance(cw, dict) else 1.0)),
                    "val_macro_f1_mean": f1_score(va.y_true, va.y_pred, labels=[0, 1],
                                                  average="macro", zero_division=0),
                    "val_auc_mean": roc_auc_score(va.y_true, va.y_score),
                    "pool_acc": accuracy_score(te.y_true, te.y_pred),
                    "pool_macro_f1": f1_score(te.y_true, te.y_pred, labels=[0, 1],
                                              average="macro", zero_division=0),
                    "pool_auc": roc_auc_score(te.y_true, te.y_score),
                    "TN_fail_ok": tn, "FP_fail_as_succ": fp,
                    "FN_succ_as_fail": fn, "TP_succ_ok": tp,
                    "succ_recall": tp / (tp + fn) if (tp + fn) else np.nan,
                    "fail_recall": tn / (tn + fp) if (tn + fp) else np.nan,
                })
                print(f"[{exp_key}] {method} {label}: "
                      f"succ_recall={rows[-1]['succ_recall']:.3f} fail_recall={rows[-1]['fail_recall']:.3f} "
                      f"F1={rows[-1]['pool_macro_f1']:.3f} AUC={rows[-1]['pool_auc']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "class_weight_sweep.csv", index=False)

    # 図: x 軸は重み比（対数）。none=1, balanced=fold 平均の失敗/成功比, manual=w
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0), sharex=True)
    panels = [("succ_recall", "成功を当てられた割合（success recall）"),
              ("fail_recall", "失敗を当てられた割合（failure recall）"),
              ("pool_macro_f1", "全 72 試行 Test Macro F1"),
              ("pool_auc", "全 72 試行 Test AUC")]
    for ax, (col, title) in zip(axes.ravel(), panels):
        for method in METHODS:
            sub = df[df.method == method].sort_values("success_to_fail_ratio")
            ax.plot(sub.success_to_fail_ratio, sub[col], marker="o", ms=4,
                    color=METHOD_COLORS[method], label=method)
        ax.set_xscale("log", base=2)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_xlabel("成功クラスの重み比（失敗 = 1）")
    axes[0][0].legend(fontsize=7, loc="best")
    fig.suptitle(f"成功ラベルの誤判定ペナルティのスイープ（実験 {'・'.join(args.experiments)}，窓 {args.window}）", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.output_dir / "class_weight_sweep_figure.png", dpi=200)
    plt.close(fig)

    # 要約（成功リコールが最も上がり、F1 を保つ重みを見つける）
    lines = []
    for method in METHODS:
        sub = df[df.method == method].sort_values("success_to_fail_ratio")
        best_f1 = sub.sort_values("pool_macro_f1", ascending=False).iloc[0]
        lines.append(f"{method}:")
        for _, r in sub.iterrows():
            lines.append(f"  {r.weight_setting:>9} (比 {r.success_to_fail_ratio:.1f}): "
                         f"succ {r.succ_recall:.2f} / fail {r.fail_recall:.2f} / "
                         f"F1 {r.pool_macro_f1:.3f} / AUC {r.pool_auc:.3f}")
        lines.append(f"  → Macro F1 最大: {best_f1.weight_setting}（F1 {best_f1.pool_macro_f1:.3f}, "
                     f"succ {best_f1.succ_recall:.2f}）")
    summary = "\n".join(lines)
    (args.output_dir / "class_weight_sweep_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
