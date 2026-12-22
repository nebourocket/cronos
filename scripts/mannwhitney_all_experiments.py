"""実験 1〜9 の入力列すべてについて、Train 内の Mann-Whitney U 検定（両側）を行う。

Validation と Test は使わない。各実験の入力列は、その実験の学習と同じ行列作成関数で作り、
学習と同じく Train で値が変わる列だけを検定する。p 値は列ごと、q 値（Benjamini-Hochberg）は
実験ごとに補正する。実験 1 は既存の pre_release_input_mannwhitney の出力を読む（同じ検定）。

出力:
  mannwhitney_all_columns.csv   列ごとの結果（実験・区分・ラベル・測り方・単位・中央値・U・p・q）
  mannwhitney_all_summary.csv   実験ごとの要約（検定した列数・p<0.05・q<0.05・最小 p の列）

実行例:
  python scripts/mannwhitney_all_experiments.py \\
    --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \\
    --data-root /mnt/c/cronos_data_edit \\
    --split-file data/others/pre_release_annotation_logistic_17_5_3/sealed_split.json \\
    --experiment1-csv data/others/pre_release_input_mannwhitney_11/mannwhitney_train.csv \\
    --window 1-1 --output-dir data/others/mannwhitney_all_experiments_11
"""
import argparse
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import train_annotation_demo_cooccurrence_logistic as e2  # noqa: E402
import train_annotation_demo_experiments_3_8 as e38  # noqa: E402
from train_pre_release_annotation_logistic import FEATURE_CATALOG  # noqa: E402

COLUMNS = ["experiment", "kind", "label_a", "label_b", "measure", "measure_ja", "unit",
           "median_success", "median_failure", "U", "p", "q_bh"]
EXPERIMENTS = tuple(range(1, 10))
SUMMARY_COLUMNS = ["experiment", "columns_tested", "p_below_0_05", "q_below_0_05",
                   "min_p_kind", "min_p_label_a", "min_p_label_b", "min_p_measure",
                   "min_p_measure_ja", "min_p_unit", "min_p", "min_p_q"]


@lru_cache(maxsize=1)
def measure_info():
    """測り方 (英語名) → (日本語名, 単位)。カタログの定義から読む。"""
    info = {}
    for row in FEATURE_CATALOG:
        pair = (row.get("measure_ja", ""), row.get("unit", ""))
        if row["measure"] in info and info[row["measure"]] != pair:
            raise ValueError(f"Conflicting measure definition: {row['measure']}")
        info[row["measure"]] = pair
    return info


def parse_column(col):
    """行列の列 (kind, 区分の組, 測り方) を表示用の (区分, ラベルA, ラベルB, 測り方) にする。"""
    kind, key, measure = col
    if kind == "pair":
        (a_tier, a_label), (b_tier, b_label) = key
        return "同時発生", f"{a_tier}|{a_label}", f"{b_tier}|{b_label}", measure
    tier, label = key
    return "基礎", f"{tier}|{label}", "", measure


def test_columns(experiment, x_train, y_train):
    """Train の列を検定する。学習と同じく Train で値が変わる列だけを対象にする。"""
    informative = x_train.nunique(dropna=False) > 1
    x = x_train.loc[:, informative]
    y = y_train.to_numpy()
    info = measure_info()
    records = []
    for col in x.columns:
        values = x[col].to_numpy(dtype=float)
        pos, neg = values[y == 1], values[y == 0]
        u, p = mannwhitneyu(pos, neg, alternative="two-sided")
        kind, a, b, measure = parse_column(col)
        ja, unit = info.get(measure, ("", ""))
        if not ja or not unit:
            raise ValueError(f"Missing catalog measure or unit: {measure}")
        records.append({
            "experiment": experiment, "kind": kind, "label_a": a, "label_b": b,
            "measure": measure, "measure_ja": ja, "unit": unit,
            "median_success": float(np.median(pos)), "median_failure": float(np.median(neg)),
            "U": float(u), "p": float(p),
        })
    table = pd.DataFrame(records, columns=COLUMNS[:-1])
    if len(table):
        table["q_bh"] = multipletests(table["p"], method="fdr_bh")[1]
    else:
        table["q_bh"] = pd.Series(dtype=float)
    return table


def experiment1_columns(existing_csv):
    """実験 1 は既存の Train 内 Mann-Whitney 出力 (base 列 56 本) を読む。"""
    raw = pd.read_csv(existing_csv)
    info = measure_info()
    records = []
    for _, r in raw.iterrows():
        m = re.match(r"\('([A-Z_]+)', '([A-Z_]+)'\)\|(.+)", r["tier_label"])
        if not m:
            raise ValueError(f"Unexpected tier_label: {r['tier_label']}")
        tier, label, measure = m.group(1), m.group(2), m.group(3)
        if measure != r["feature"]:
            raise ValueError(f"Feature mismatch in {r['tier_label']}")
        ja, unit = info.get(measure, ("", ""))
        if not ja or not unit:
            raise ValueError(f"Missing catalog measure or unit: {measure}")
        records.append({
            "experiment": 1, "kind": "基礎", "label_a": f"{tier}|{label}", "label_b": "",
            "measure": measure, "measure_ja": ja, "unit": unit,
            "median_success": r["median_success"], "median_failure": r["median_failure"],
            "U": r["U"], "p": r["p"],
        })
    table = pd.DataFrame(records, columns=COLUMNS[:-1])
    table["q_bh"] = multipletests(table["p"], method="fdr_bh")[1]
    if "q_bh" not in raw.columns:
        raise ValueError("Existing Experiment 1 CSV is missing q_bh")
    if not np.allclose(table["q_bh"], raw["q_bh"]):
        raise ValueError("Existing Experiment 1 q values do not match recomputed BH")
    return table


def experiments_2_to_9(session_file, data_root, split_file, window):
    """実験 2〜9 の Train 試行だけを読み、実験と同じ行列作成関数で入力列を作る。"""
    split = e2.load_split(split_file)
    train_dogs, validation_dogs = set(split["train"]), set(split["validation"])
    permitted = train_dogs  # Validation と Test の成否・注釈は読まない
    outcomes = e2.outcomes_for_unsealed_dogs(session_file, permitted)
    if {key[2] for key in outcomes} != permitted:
        raise ValueError("Outcome dogs do not match the fixed Train split")
    paths = e2.annotation_paths(session_file, data_root, permitted, set(outcomes))

    tables = []
    x_train, y_train, _, _, _ = e2.feature_matrix(paths, outcomes, train_dogs, validation_dogs, window)
    tables.append(test_columns(2, x_train, y_train))

    matrices = e38.feature_matrix(paths, outcomes, train_dogs, validation_dogs, window)
    for experiment in range(3, 10):
        x_train, y_train = matrices[experiment][0], matrices[experiment][1]
        tables.append(test_columns(experiment, x_train, y_train))
    return pd.concat(tables, ignore_index=True)


def summarize(table, experiments=EXPERIMENTS):
    """実験ごとの要約。検定する列がない実験も 0 列の行として残す。"""
    rows = []
    for experiment in experiments:
        group = table[table["experiment"] == experiment]
        if group.empty:
            rows.append({
                "experiment": experiment, "columns_tested": 0, "p_below_0_05": 0, "q_below_0_05": 0,
                "min_p_kind": "", "min_p_label_a": "", "min_p_label_b": "", "min_p_measure": "",
                "min_p_measure_ja": "", "min_p_unit": "", "min_p": np.nan, "min_p_q": np.nan,
            })
            continue
        best = group.loc[group["p"].idxmin()]
        rows.append({
            "experiment": experiment, "columns_tested": len(group),
            "p_below_0_05": int((group["p"] < 0.05).sum()),
            "q_below_0_05": int((group["q_bh"] < 0.05).sum()),
            "min_p_kind": best["kind"], "min_p_label_a": best["label_a"], "min_p_label_b": best["label_b"],
            "min_p_measure": best["measure"], "min_p_measure_ja": best["measure_ja"],
            "min_p_unit": best["unit"], "min_p": best["p"], "min_p_q": best["q_bh"],
        })
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--experiment1-csv", type=Path, required=True,
                        help="pre_release_input_mannwhitney_<窓>/mannwhitney_train.csv")
    parser.add_argument("--window", choices=["1-1", "1-2", "1-3"], default="1-1")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    table = pd.concat([experiment1_columns(args.experiment1_csv),
                       experiments_2_to_9(args.session_file, args.data_root, args.split_file, args.window)],
                      ignore_index=True)
    table = table.sort_values(["experiment", "p"]).reset_index(drop=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "mannwhitney_all_columns.csv", index=False, encoding="utf-8")
    summary = summarize(table)
    summary.to_csv(args.output_dir / "mannwhitney_all_summary.csv", index=False, encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
