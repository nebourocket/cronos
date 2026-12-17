"""Experiment 1 の機械学習入力列を Train の犬だけで Mann-Whitney U 検定する。

Validation と Test は使わない。列の採否は学習の前処理（Train で値が変化するか）に
従い、検定結果で列を選び直すことはしない。p 値は列ごとの Mann-Whitney U 検定
（両側）で、列全体の Benjamini-Hochberg 補正 q 値を併記する。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import train_pre_release_annotation_logistic as base  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    permitted = set(split["train"] + split["validation"])
    outcomes = base.outcomes_for_unsealed_dogs(args.session_file, permitted)
    rows = base.training_and_validation_features(args.features, permitted)
    x_train, y_train, _, _ = base.make_matrix(rows, outcomes, split)

    records = []
    for col in x_train.columns:
        tier, label, feature = col[0], col[1], col[2] if len(col) > 2 else col[1]
        values = x_train[col].to_numpy(dtype=float)
        pos = values[y_train.to_numpy() == 1]
        neg = values[y_train.to_numpy() == 0]
        u, p = mannwhitneyu(pos, neg, alternative="two-sided")
        records.append({
            "tier_label": f"{tier}|{label}", "feature": feature,
            "median_success": float(np.median(pos)), "median_failure": float(np.median(neg)),
            "U": float(u), "p": float(p),
        })
    table = pd.DataFrame(records)
    _, q, _, _ = multipletests(table["p"], method="fdr_bh")
    table["q_bh"] = q
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "mannwhitney_train.csv", index=False)
    summary = {
        "train_trials": int(len(y_train)), "train_success": int(y_train.sum()),
        "train_failure": int(len(y_train) - y_train.sum()), "columns_tested": int(len(table)),
        "p_below_0_05": int((table["p"] < 0.05).sum()), "q_below_0_05": int((table["q_bh"] < 0.05).sum()),
        "validation_used": False, "test_used": False,
    }
    (args.output_dir / "mannwhitney_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
