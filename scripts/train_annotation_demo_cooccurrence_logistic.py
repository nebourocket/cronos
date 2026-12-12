#!/usr/bin/env python3
"""人のデモンストレーション時のアノテーションから成否を検証する。

Phase 1 が失敗したセッションの Phase 2・3 を対象に、犬単位で固定した
Train / Validation / Test = 17 / 5 / 3 のうち、Train と Validation だけを使う。
目的変数は各試行の成否。犬の放す直前（FOOD_SEARCH_INITIATION の開始）までの
基礎ラベル特徴量と、ラベル対の同時発生時間を入力する。

比較は (1) 基礎特徴量のみ、(2) 基礎特徴量と同時発生特徴量の二つ。
基礎量は出現回数・合計時間・観察時間に対する割合・1分あたりの回数とする。
平均時間・最長時間・最後のイベントからの時間は、行動がない場合に未定義なので
モデル入力から除外する。補完はしない。イベントが記録されないことを0とするのは、
対象ラベルのアノテーションがその試行で完了しているという解釈に基づく。
annotation.csv に記録範囲の欠損を示す情報はないため、記録漏れとの区別はできない。

Train のみで一定列を除き、平均と標準偏差を fit して z 標準化する。
分類器は L2 ロジスティック回帰（C=1, L-BFGS, tol=1e-4, max_iter=5000）で、
反復上限ではなく収束条件で終了する。閾値は0.5。設定選択は行わない。
Test の犬の特徴量・成否は読み込まず、評価もしない。

実行例:
 conda run -n gpu python scripts/train_annotation_demo_cooccurrence_logistic.py \
   --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \
   --data-root /mnt/c/cronos_data_edit \
   --split-file data/others/pre_release_annotation_logistic_17_5_3/sealed_split.json \
   --output-dir /home/lonebula/dev/cronos/data/others/annotation_demo_cooccurrence_logistic
"""
import argparse
import csv
import itertools
import json
import math
import warnings
from pathlib import Path

import joblib
import numpy as np
import openpyxl
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_pre_release_annotation_logistic import outcomes_for_unsealed_dogs

BASE_FEATURES = ("event_count", "total_duration_sec", "duration_fraction", "event_rate_per_minute")
SEED = 20261211


def load_split(path):
    """既に確定した分割だけを読み、犬の重複と比率を検査する。"""
    split = json.loads(path.read_text(encoding="utf-8"))
    dogs = split["train"] + split["validation"] + split["test"]
    if len(dogs) != len(set(dogs)) or [len(split[k]) for k in ("train", "validation", "test")] != [17, 5, 3]:
        raise ValueError("Split must be disjoint and contain 17/5/3 dogs")
    return split


def annotation_paths(session_file, data_root, permitted, trial_keys):
    """許可した犬の対象試行についてだけ、セッション表から annotation.csv を解決する。"""
    workbook = openpyxl.load_workbook(session_file, read_only=True, data_only=True)
    sheet = workbook["Sheet1"]
    rows = sheet.iter_rows()
    header = {cell.value: index for index, cell in enumerate(next(rows))}
    paths = {}
    try:
        for row in rows:
            dog = row[header["DOG_NAME"]].value
            if dog not in permitted:
                continue
            folder = str(row[header["FOLDER_PATH"]].value)
            phase = folder.rstrip("/").rsplit("/", 1)[-1]
            session = str(row[header["SESSION_ID"]].value)
            key = (session, phase, str(dog))
            if key not in trial_keys:
                continue
            relative = Path(folder.lstrip("/\\"))
            paths[key] = data_root / relative / "annotation.csv"
    finally:
        workbook.close()
    if set(paths) != set(trial_keys):
        raise ValueError("Annotation paths and eligible outcomes do not match")
    return paths


def read_events(path):
    """ELAN CSV のメディア行を飛ばし、tier・ラベル・区間を読む。"""
    events = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if not row or row[0].startswith("#"):
                continue
            if len(row) < 6 or not row[0]:
                raise ValueError(f"Invalid annotation row: {path}: {row}")
            start, end = float(row[2]), float(row[3])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
                raise ValueError(f"Invalid annotation interval: {path}: {row}")
            # ラベル未記入区間は行動ラベルとして扱わない。
            if row[5].strip():
                events.append((row[0], row[5], start, end))
    return events


def union_duration(intervals):
    """重複区間を統合して二重計上を防ぐ。"""
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return sum(end - start for start, end in merged)


def trial_features(events):
    """探索開始ラベルで区切り、常に定義できる基礎量と共起量を返す。"""
    onset_rows = [event for event in events if event[1] == "FOOD_SEARCH_INITIATION"]
    if not onset_rows:
        raise ValueError("FOOD_SEARCH_INITIATION is missing")
    cutoff = min(event[2] for event in onset_rows)
    if cutoff <= 0 or not math.isfinite(cutoff):
        raise ValueError("FOOD_SEARCH_INITIATION must be positive and finite")

    grouped = {}
    for tier, label, start, end in events:
        if label == "FOOD_SEARCH_INITIATION" or start >= cutoff:
            continue
        key = (tier, label)
        grouped.setdefault(key, []).append((start, min(end, cutoff)))

    values = {}
    for key, intervals in grouped.items():
        count = len(intervals)
        covered = union_duration(intervals)
        for name, value in {
            "event_count": count,
            "total_duration_sec": covered,
            "duration_fraction": covered / cutoff,
            "event_rate_per_minute": count * 60 / cutoff,
        }.items():
            values[("base", key, name)] = float(value)

    labels = sorted(grouped)
    for left, right in itertools.combinations(labels, 2):
        overlap_intervals = []
        point_overlap = False
        for a0, a1 in grouped[left]:
            for b0, b1 in grouped[right]:
                start, end = max(a0, b0), min(a1, b1)
                if start < end:
                    overlap_intervals.append((start, end))
                elif start == end:
                    # 点イベントが別行動の区間内にある場合は同時発生とする。
                    point_overlap |= ((a0 == a1 and b0 <= a0 < b1) or
                                      (b0 == b1 and a0 <= b0 < a1) or
                                      (a0 == a1 and b0 == b1 and a0 == b0))
        overlap = union_duration(overlap_intervals)
        values[("pair", (left, right), "concurrent_present")] = float(overlap > 0 or point_overlap)
        values[("pair", (left, right), "overlap_fraction")] = overlap / cutoff
    return values


def feature_matrix(paths, outcomes, train_dogs, validation_dogs):
    """Train で見えたラベルだけを列にし、Test 犬は処理しない。"""
    trial_values = {key: trial_features(read_events(path)) for key, path in paths.items()}
    if set(trial_values) != set(outcomes):
        raise ValueError("Feature and outcome trials do not match")
    train_keys = sorted(key for key in outcomes if key[2] in train_dogs)
    validation_keys = sorted(key for key in outcomes if key[2] in validation_dogs)
    observed_labels = sorted({feature[1] for key in train_keys for feature, value in trial_values[key].items()
                              if feature[0] == "base" and feature[2] == "event_count" and value > 0})
    columns = []
    for label in observed_labels:
        columns.extend(("base", label, feature) for feature in BASE_FEATURES)
    for pair in itertools.combinations(observed_labels, 2):
        columns.extend(("pair", pair, feature) for feature in ("concurrent_present", "overlap_fraction"))

    all_keys = train_keys + validation_keys
    matrix = pd.DataFrame(
        [[trial_values[key].get(column, 0.0) for column in columns] for key in all_keys],
        index=pd.MultiIndex.from_tuples(all_keys, names=("session", "phase", "dog")),
        columns=columns,
        dtype=float,
    )
    if matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Input features contain NaN or infinity; no imputation is allowed")
    train_mask = matrix.index.get_level_values("dog").isin(train_dogs)
    target = pd.Series([outcomes[key] for key in all_keys], index=matrix.index, dtype=int)
    return (matrix.loc[train_mask], target.loc[train_mask],
            matrix.loc[~train_mask], target.loc[~train_mask], matrix.columns)


def score_model(x_train, y_train, x_validation, y_validation):
    """Train のみで z 化し、固定設定の L2 ロジスティック回帰を学習する。"""
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, solver="lbfgs", tol=1e-4, max_iter=5000, random_state=SEED),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_validation)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return model, {
        "train_trials": int(len(y_train)),
        "validation_trials": int(len(y_validation)),
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "validation_class_counts": {str(k): int(v) for k, v in y_validation.value_counts().sort_index().items()},
        "accuracy": float(accuracy_score(y_validation, predictions)),
        "macro_f1": float(f1_score(y_validation, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_validation, probabilities)) if y_validation.nunique() == 2 else None,
        "confusion_matrix_true_rows_predicted_columns_0_1": confusion_matrix(y_validation, predictions, labels=[0, 1]).tolist(),
    }


def grouped_learning_curve(x_train, y_train, groups, feature_sets):
    """Train 内の犬単位 CV で、学習犬数に対する macro F1 を計算する。"""
    rng = np.random.default_rng(SEED)
    fold_records = {name: {} for name in feature_sets}
    n_splits = 5
    subsamples_per_fold = 5
    for train_idx, validation_idx in GroupKFold(n_splits=n_splits).split(x_train, y_train, groups):
        fold_groups = np.array(sorted(set(groups[train_idx])))
        for fraction in (0.25, 0.5, 0.75, 1.0):
            n_groups = max(2, int(round(len(fold_groups) * fraction)))
            n_groups = min(n_groups, len(fold_groups))
            target_subsamples = 1 if fraction == 1.0 else subsamples_per_fold
            selected_sets = []
            seen_sets = set()
            for _ in range(100):
                selected_groups = tuple(sorted(rng.permutation(fold_groups)[:n_groups]))
                if selected_groups in seen_sets:
                    continue
                seen_sets.add(selected_groups)
                subset_idx = train_idx[np.isin(groups[train_idx], selected_groups)]
                if y_train.iloc[subset_idx].nunique() == 2:
                    selected_sets.append((selected_groups, subset_idx))
                if len(selected_sets) == target_subsamples:
                    break

            for selected_groups, subset_idx in selected_sets:
                subset_labels = {
                    column[1] for column in x_train.columns
                    if column[0] == "base" and column[2] == "event_count"
                    and (x_train.iloc[subset_idx][column] > 0).any()
                }
                active_models = {}
                for name, candidates in feature_sets.items():
                    eligible = [column for column in candidates if
                                (column[1] in subset_labels if column[0] == "base" else
                                 column[1][0] in subset_labels and column[1][1] in subset_labels)]
                    subset_x = x_train.iloc[subset_idx][eligible]
                    columns = subset_x.columns[subset_x.nunique(dropna=False) > 1].tolist()
                    active_models[name] = (subset_x, columns)
                if any(not selected_columns for _, selected_columns in active_models.values()):
                    continue
                for name, (subset_x, columns) in active_models.items():
                    model = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(C=1.0, solver="lbfgs", tol=1e-4,
                                           max_iter=5000, random_state=SEED),
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", ConvergenceWarning)
                        model.fit(subset_x[columns], y_train.iloc[subset_idx])
                    train_pred = model.predict(subset_x[columns]) >= 0.5
                    validation_pred = model.predict(x_train.iloc[validation_idx][columns]) >= 0.5
                    fold_records[name].setdefault(fraction, []).append((
                        f1_score(y_train.iloc[subset_idx], train_pred, labels=[0, 1],
                                 average="macro", zero_division=0),
                        f1_score(y_train.iloc[validation_idx], validation_pred, labels=[0, 1],
                                 average="macro", zero_division=0),
                        len(selected_groups),
                        len(columns),
                    ))

    summary = {"cv_splits": n_splits, "subsamples_per_fold": subsamples_per_fold,
               "curves": {}}
    for name, fractions in fold_records.items():
        summary["curves"][name] = []
        for fraction in sorted(fractions):
            values = np.asarray(fractions[fraction], dtype=float)
            summary["curves"][name].append({
                "fraction": fraction,
                "train_dogs_mean": float(values[:, 2].mean()),
                "features_mean": float(values[:, 3].mean()),
                "train_macro_f1_mean": float(values[:, 0].mean()),
                "train_macro_f1_std": float(values[:, 0].std(ddof=0)),
                "cv_macro_f1_mean": float(values[:, 1].mean()),
                "cv_macro_f1_std": float(values[:, 1].std(ddof=0)),
                "n_fits": int(len(values)),
            })
    return summary


def run(session_file, data_root, split_file, output_dir):
    split = load_split(split_file)
    train_dogs, validation_dogs = set(split["train"]), set(split["validation"])
    permitted = train_dogs | validation_dogs
    outcomes = outcomes_for_unsealed_dogs(session_file, permitted)
    observed_dogs = {key[2] for key in outcomes}
    if observed_dogs != permitted:
        raise ValueError(f"Outcome dogs do not match the fixed Train/Validation split: {sorted(observed_dogs ^ permitted)}")
    paths = annotation_paths(session_file, data_root, permitted, set(outcomes))
    x_train, y_train, x_validation, y_validation, columns = feature_matrix(
        paths, outcomes, train_dogs, validation_dogs)
    if set(x_train.index.get_level_values("dog")) != train_dogs:
        raise ValueError("Observed Train dog IDs do not match the fixed split")
    if set(x_validation.index.get_level_values("dog")) != validation_dogs:
        raise ValueError("Observed Validation dog IDs do not match the fixed split")
    groups = x_train.index.get_level_values("dog").to_numpy()

    informative = x_train.nunique(dropna=False) > 1
    x_train = x_train.loc[:, informative]
    x_validation = x_validation.loc[:, informative]
    columns = x_train.columns
    if x_train.shape[1] == 0:
        raise ValueError("No informative features in Train")

    # 基礎特徴量のみと、同時発生量を加えた入力を同じ分割・設定で比べる。
    base_columns = [column for column in columns if column[0] == "base"]
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    feature_rows = []
    for column in columns:
        kind, labels, feature = column
        if kind == "base":
            tier, label = labels
            feature_rows.append({"kind": kind, "tier_1": tier, "label_1": label,
                                 "tier_2": "", "label_2": "", "measure": feature})
        else:
            (tier_1, label_1), (tier_2, label_2) = labels
            feature_rows.append({"kind": kind, "tier_1": tier_1, "label_1": label_1,
                                 "tier_2": tier_2, "label_2": label_2, "measure": feature})
    pd.DataFrame(feature_rows).to_csv(output_dir / "feature_definitions.csv", index=False)
    for name, selected in (("base_only", base_columns), ("base_plus_cooccurrence", list(columns))):
        if not selected:
            raise ValueError(f"No input features for {name}")
        model, metrics = score_model(x_train[selected], y_train, x_validation[selected], y_validation)
        model_dir = output_dir / name
        model_dir.mkdir(exist_ok=True)
        joblib.dump(model, model_dir / "model.joblib")
        reports[name] = {"input_features": len(selected), **metrics}

    curve_features = {"base_only": base_columns, "base_plus_cooccurrence": list(columns)}
    learning_curve = grouped_learning_curve(x_train, y_train, groups, curve_features)
    (output_dir / "learning_curve.json").write_text(
        json.dumps(learning_curve, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")

    result = {
        "experiment": "human_demonstration_annotation_logistic",
        "split": {"train_dogs": len(train_dogs), "validation_dogs": len(validation_dogs),
                  "test_dogs": len(split["test"]), "test_used": False},
        "model": {"family": "L2 logistic regression", "loss": "binary cross-entropy + L2 penalty",
                  "solver": "L-BFGS", "C": 1.0, "tol": 1e-4, "max_iter": 5000,
                  "threshold": 0.5, "class_weight": None,
                  "scaling": "StandardScaler fit on Train only; applied unchanged to Validation"},
        "validation": reports,
    }
    (output_dir / "validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.session_file, args.data_root, args.split_file, args.output_dir)


if __name__ == "__main__":
    main()
