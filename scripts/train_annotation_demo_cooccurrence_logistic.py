#!/usr/bin/env python3
"""人間のデモンストレーション区間のアノテーションから成否を検証する。

Phase 1 が失敗したセッションの Phase 2・3 を対象に、犬単位で固定した
Train / Validation / Test = 17 / 5 / 3 のうち、Train と Validation だけを使う。
目的変数は各試行の成否。犬の放す直前（FOOD_SEARCH_INITIATION の開始）までの
基礎ラベル特徴量と、ラベル対の同時発生時間を入力する。

比較は (1) 基礎特徴量のみ、(2) 基礎特徴量と同時発生特徴量の二つ。
基礎量は出現回数・合計時間・人間のデモンストレーション区間の長さに対する割合・1分あたりの回数とする。
POINTING_TO_FOOD は入力・特徴定義から除外する。割合は同一ラベル区間の和集合時間 /
Phase 開始から FOOD_SEARCH_INITIATION までの人間のデモンストレーション区間長である。
平均時間・最長時間・最後の区間終了から犬を放す時刻までの時間は、行動がない場合に未定義なので
モデル入力から除外する。補完はしない。イベントが記録されないことを0とするのは、
対象ラベルのアノテーションがその試行で完了しているという解釈に基づく。
annotation.csv に記録範囲の欠損を示す情報はないため、記録漏れとの区別はできない。

各分類器の scaler は各 Train 入力だけで fit し、同じ変換を Validation に適用する。
分類器の設定はコードと出力 JSON に明記し、選択・調整は行わない。K-means は成否を
使わず fit し、Validation のクラスタ品質とクラスタごとの成否構成だけを記述する。
Test の犬の特徴量・成否は読み込まず、評価もしない。
Experiment 2 の入力列は data/feature_catalog.csv を正本とし、選ばれた feature ID は validation.json に残す。特徴量追加時は CSV と対応する抽出・計算処理を更新する。
Train内5-fold Group CVの曲線は教師あり4手法・両特徴量セットで犬部分集合を共有する。K-meansは成否を使わず独立に犬部分集合を選び、Silhouetteだけを計算する。validation.json には固定設定、Train-only適合状態、初期値と更新後の代表パラメータを記録する。

実行例:
 conda run -n gpu python scripts/train_annotation_demo_cooccurrence_logistic.py \
   --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \
   --data-root /mnt/c/cronos_data_edit \
   --split-file /home/lonebula/dev/cronos/data/others/pre_release_annotation_logistic_17_5_3/sealed_split.json \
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
import sklearn
from sklearn.base import clone
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state

from compare_pre_release_classifiers import clustering_metrics, metrics as classifier_metrics, models
from train_pre_release_annotation_logistic import (
    EXPERIMENT_2_BASE_FEATURES, EXPERIMENT_2_PAIR_FEATURES, FEATURE_CATALOG,
    outcomes_for_unsealed_dogs,
)

EXCLUDED_LABELS = {"FOOD_SEARCH_INITIATION", "POINTING_TO_FOOD"}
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
        if label in EXCLUDED_LABELS or start >= cutoff:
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
    observed_label_set = set(observed_labels)
    columns = [
        ("base", (tier, label), feature)
        for tier, label, feature in EXPERIMENT_2_BASE_FEATURES
        if (tier, label) in observed_label_set
    ]
    columns.extend(
        ("pair", (left, right), feature)
        for left, right, feature in EXPERIMENT_2_PAIR_FEATURES
        if left in observed_label_set and right in observed_label_set
    )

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


def _selected_columns(x, candidates, indices):
    labels = {column[1] for column in x.columns if column[0] == "base" and
              column[2] == "event_count" and (x.iloc[indices][column] > 0).any()}
    eligible = [column for column in candidates if
                (column[1] in labels if column[0] == "base" else
                 column[1][0] in labels and column[1][1] in labels)]
    return [column for column in eligible if x.iloc[indices][column].nunique(dropna=False) > 1]


def silhouette_or_none(x, labels):
    """Silhouetteが定義できないクラスタ割当てはNoneで返す。"""
    if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(labels):
        return None
    from sklearn.metrics import silhouette_score
    return float(silhouette_score(x, labels))


def matched_kmeans_initialization(x, fitted_model):
    """n_init回のk-means++開始点を再現し、採用された開始点を最終重心に対応づける。"""
    if fitted_model.init != "k-means++" or not isinstance(fitted_model.n_init, int):
        raise ValueError("Initial-centroid tracing expects explicit k-means++ and integer n_init")
    x_array = np.array(x, copy=True, order="C")
    x_mean = x_array.mean(axis=0)
    x_centered = x_array - x_mean
    random_state = check_random_state(fitted_model.random_state)
    for restart in range(1, fitted_model.n_init + 1):
        initial_centers, _ = kmeans_plusplus(
            x_centered, n_clusters=fitted_model.n_clusters, random_state=random_state)
        initial_centers = initial_centers + x_mean
        candidate = KMeans(
            n_clusters=fitted_model.n_clusters, init=initial_centers, n_init=1,
            max_iter=fitted_model.max_iter, tol=fitted_model.tol,
            random_state=fitted_model.random_state, algorithm=fitted_model.algorithm,
            copy_x=fitted_model.copy_x,
        ).fit(x_array)
        direct_error = np.max(np.abs(candidate.cluster_centers_ - fitted_model.cluster_centers_))
        swapped_error = np.max(np.abs(candidate.cluster_centers_[::-1] - fitted_model.cluster_centers_))
        if (np.isclose(candidate.inertia_, fitted_model.inertia_, rtol=1e-7, atol=1e-8)
                and min(direct_error, swapped_error) <= 1e-7):
            return restart, initial_centers
    raise RuntimeError("Could not match the fitted K-means solution to its k-means++ start")


def _sample_dog_subsets(train_indices, fold_dogs, groups, count, repeats, rng,
                        outcomes=None, min_samples=2):
    """指定した学習犬だけから、目的変数条件を任意で課して部分集合を選ぶ。"""
    samples, seen = [], set()
    for _ in range(200):
        dogs = tuple(sorted(rng.permutation(fold_dogs)[:count]))
        if dogs in seen:
            continue
        seen.add(dogs)
        indices = train_indices[np.isin(groups[train_indices], dogs)]
        if len(indices) < min_samples:
            continue
        if outcomes is not None and outcomes.iloc[indices].nunique() != 2:
            continue
        samples.append((dogs, indices))
        if len(samples) == repeats:
            break
    return samples


def grouped_learning_curve(x_train, y_train, groups, feature_sets):
    """教師あり4手法はサンプル犬を共有し、K-meansは成否を使わず別抽出する曲線。"""
    rng, kmeans_rng = np.random.default_rng(SEED), np.random.default_rng(SEED + 1)
    fractions = (0.25, 0.5, 0.75, 1.0)
    prototypes = models()
    methods = list(prototypes) + ["K-means"]
    records = {feature_set: {method: {fraction: [] for fraction in fractions}
                             for method in methods} for feature_set in feature_sets}

    # GroupKFoldはyを参照しないため、目的変数を渡さず犬IDだけで分割する。
    for train_indices, validation_indices in GroupKFold(n_splits=5).split(x_train, groups=groups):
        fold_dogs = np.asarray(sorted(set(groups[train_indices])))
        for fraction in fractions:
            count = min(len(fold_dogs), max(2, round(len(fold_dogs) * fraction)))
            repeats = 1 if fraction == 1 else 5
            supervised_samples = _sample_dog_subsets(
                train_indices, fold_dogs, groups, count, repeats, rng,
                outcomes=y_train, min_samples=5)
            unsupervised_samples = _sample_dog_subsets(
                train_indices, fold_dogs, groups, count, repeats, kmeans_rng)

            for feature_set, candidates in feature_sets.items():
                for dogs, indices in supervised_samples:
                    columns = _selected_columns(x_train, candidates, indices)
                    if not columns:
                        continue
                    x_fit = x_train.iloc[indices][columns]
                    x_validation = x_train.iloc[validation_indices][columns]
                    for method, prototype in prototypes.items():
                        model = clone(prototype)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", ConvergenceWarning)
                            model.fit(x_fit, y_train.iloc[indices])
                        train_score = f1_score(
                            y_train.iloc[indices], model.predict(x_fit), labels=[0, 1],
                            average="macro", zero_division=0)
                        validation_score = f1_score(
                            y_train.iloc[validation_indices], model.predict(x_validation),
                            labels=[0, 1], average="macro", zero_division=0)
                        records[feature_set][method][fraction].append(
                            (train_score, validation_score, len(dogs), len(columns)))

                for dogs, indices in unsupervised_samples:
                    columns = _selected_columns(x_train, candidates, indices)
                    if not columns:
                        continue
                    x_fit = x_train.iloc[indices][columns]
                    x_validation = x_train.iloc[validation_indices][columns]
                    model = make_pipeline(
                        StandardScaler(), KMeans(n_clusters=2, n_init=10, random_state=SEED))
                    model.fit(x_fit)
                    scaler = model.named_steps["standardscaler"]
                    clusterer = model.named_steps["kmeans"]
                    train_scaled = scaler.transform(x_fit)
                    validation_scaled = scaler.transform(x_validation)
                    train_score = silhouette_or_none(train_scaled, clusterer.labels_)
                    validation_score = silhouette_or_none(
                        validation_scaled, clusterer.predict(validation_scaled))
                    records[feature_set]["K-means"][fraction].append(
                        (train_score, validation_score, len(dogs), len(columns)))

    method_curves = {method: {} for method in methods}
    legacy_logistic_curves = {}
    for feature_set, method_data in records.items():
        for method, fraction_data in method_data.items():
            rows = []
            for fraction, values in fraction_data.items():
                train_scores = [value[0] for value in values if value[0] is not None]
                validation_scores = [value[1] for value in values if value[1] is not None]
                is_kmeans = method == "K-means"
                rows.append({
                    "fraction": fraction,
                    "metric": "silhouette" if is_kmeans else "macro_f1",
                    "train_mean": float(np.mean(train_scores)) if train_scores else None,
                    "train_std": float(np.std(train_scores, ddof=0)) if train_scores else None,
                    "cv_mean": float(np.mean(validation_scores)) if validation_scores else None,
                    "cv_std": float(np.std(validation_scores, ddof=0)) if validation_scores else None,
                    "n_train_valid": len(train_scores), "n_cv_valid": len(validation_scores),
                    "n_fits": len(values),
                    "train_dogs_mean": float(np.mean([value[2] for value in values])) if values else None,
                    "features_mean": float(np.mean([value[3] for value in values])) if values else None,
                })
            method_curves[method][feature_set] = rows
            if method == "Logistic Regression":
                legacy_logistic_curves[feature_set] = [
                    {**row, "train_macro_f1_mean": row["train_mean"],
                     "train_macro_f1_std": row["train_std"],
                     "cv_macro_f1_mean": row["cv_mean"],
                     "cv_macro_f1_std": row["cv_std"]}
                    for row in rows
                ]

    return {
        "experiment": "Experiment 2: Train-only dog-grouped learning curves",
        "cv": {"method": "GroupKFold", "n_splits": 5, "train_dogs": len(set(groups)),
               "subsamples_per_partial_fold": 5, "feature_sets": list(feature_sets),
               "test_used": False},
        "cv_splits": 5, "subsamples_per_fold": 5,
        "metrics": {"classifiers": "Macro F1", "K-means": "Silhouette"},
        "curves": legacy_logistic_curves,
        "method_curves": method_curves,
    }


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
    feature_id_by_column = {}
    for row in FEATURE_CATALOG:
        if row["exp2_base_input"] == "1":
            key = ("base", (row["tier_1"], row["label_1"]), row["measure"])
            feature_id_by_column[key] = row["feature_id"]
        elif row["exp2_pair_input"] == "1":
            key = ("pair", ((row["tier_1"], row["label_1"]),
                            (row["tier_2"], row["label_2"])), row["measure"])
            feature_id_by_column[key] = row["feature_id"]
    if any(column not in feature_id_by_column for column in columns):
        raise ValueError("An input feature is missing from the Git-tracked catalog")
    input_feature_ids = {
        "base_only": [feature_id_by_column[column] for column in base_columns],
        "base_plus_cooccurrence": [feature_id_by_column[column] for column in columns],
    }
    catalog_by_id = {row["feature_id"]: row for row in FEATURE_CATALOG}
    feature_rows = []
    for feature_id in input_feature_ids["base_plus_cooccurrence"]:
        row = catalog_by_id[feature_id]
        feature_rows.append({
            "kind": "base" if row["feature_group"] == "annotation" else "pair",
            "tier_1": row["tier_1"], "label_1": row["label_1"],
            "tier_2": row["tier_2"], "label_2": row["label_2"],
            "measure": row["measure"],
        })
    pd.DataFrame(feature_rows).to_csv(output_dir / "feature_definitions.csv", index=False)
    fitted_states = {}
    for feature_set, selected in (("base_only", base_columns),
                                  ("base_plus_cooccurrence", list(columns))):
        if not selected:
            raise ValueError(f"No input features for {feature_set}")
        fitted_states[feature_set] = {}
        for method, model in models().items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(x_train[selected], y_train)
            key = f"{feature_set}/{method}"
            model_dir = output_dir / feature_set / method.lower().replace(" ", "_").replace("-", "_")
            model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, model_dir / "model.joblib")
            reports[key] = {
                "input_features": len(selected),
                "hyperparameters": model.steps[-1][1].get_params(deep=False),
                "train": classifier_metrics(model, x_train[selected], y_train),
                "validation": classifier_metrics(model, x_validation[selected], y_validation),
                "warnings": [str(item.message) for item in caught],
            }
            estimator = model.steps[-1][1]
            state = {"scaler_samples": int(model.steps[0][1].n_samples_seen_),
                     "scaler_mean_range": [float(np.min(model.steps[0][1].mean_)), float(np.max(model.steps[0][1].mean_))],
                     "scaler_scale_range": [float(np.min(model.steps[0][1].scale_)), float(np.max(model.steps[0][1].scale_))]}
            if hasattr(estimator, "coef_"):
                coefs = estimator.coef_[0]
                order = np.argsort(np.abs(coefs))[::-1][:3]
                state["model"] = {"coefficient_l2_norm": float(np.linalg.norm(coefs)),
                    "intercept": float(estimator.intercept_[0]),
                    "top_features": [{"feature_id": feature_id_by_column[selected[i]], "value": float(coefs[i])} for i in order]}
            elif hasattr(estimator, "support_vectors_"):
                state["model"] = {"support_vector_counts": estimator.n_support_.tolist(),
                    "dual_coefficient_abs_range": [float(np.min(np.abs(estimator.dual_coef_))), float(np.max(np.abs(estimator.dual_coef_)))],
                    "intercept": float(estimator.intercept_[0]), "effective_gamma": float(estimator._gamma)}
            else:
                state["model"] = {"stored_rows": int(estimator._fit_X.shape[0]),
                    "stored_features": int(estimator._fit_X.shape[1]), "weights": estimator.weights,
                    "optimized_coefficients": False,
                    "initialization": "No trainable coefficients; fit stores the Train rows."}
            # scikit-learn 1.9.1のL-BFGS/LIBLINEAR/LIBSVM実装は係数・dual係数を0から初期化する。
            if method == "Logistic Regression":
                state["model"]["initialization"] = {
                    "weights": 0.0, "intercept": 0.0, "solver_start": "L-BFGS cold start"}
            elif method == "Linear SVM":
                state["model"]["initialization"] = {
                    "weights": 0.0, "intercept": 0.0, "solver_start": "LIBLINEAR zero initialization"}
            elif method == "RBF-SVM":
                state["model"]["initialization"] = {
                    "dual_coefficients": 0.0, "solver_start": "LIBSVM dual optimization"}
            if hasattr(estimator, "n_iter_"):
                iterations = np.asarray(estimator.n_iter_)
                state["model"]["n_iter"] = int(iterations) if iterations.ndim == 0 else iterations.tolist()
            if method == "Linear SVM":
                state["model"]["resolved_dual"] = (
                    len(y_train) < len(selected) if estimator.dual == "auto" else bool(estimator.dual))
            fitted_states[feature_set][method] = state
        # K-means は結果ラベルを学習に使わず、クラスタ番号と成否の構成だけを記述する。
        kmeans = make_pipeline(StandardScaler(),
                               KMeans(n_clusters=2, n_init=10, random_state=SEED))
        kmeans.fit(x_train[selected])
        key = f"{feature_set}/K-means"
        model_dir = output_dir / feature_set / "k_means"
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(kmeans, model_dir / "model.joblib")
        reports[key] = {
            "input_features": len(selected),
            "hyperparameters": kmeans.steps[-1][1].get_params(deep=False),
            "validation": clustering_metrics(kmeans, x_validation[selected], y_validation.to_numpy()),
            "interpretation": "Unsupervised clusters; outcome composition is descriptive, not predictive.",
        }
        km = kmeans.steps[-1][1]
        centers = km.cluster_centers_
        distances = np.abs(centers[1] - centers[0])
        top = np.argsort(distances)[::-1][:3]
        scaled_train = kmeans.steps[0][1].transform(x_train[selected])
        initialization_restart, initial_centers = matched_kmeans_initialization(scaled_train, km)
        direct_distance = sum(np.linalg.norm(initial_centers[i] - centers[i]) for i in range(2))
        swapped_distance = sum(np.linalg.norm(initial_centers[i] - centers[1 - i]) for i in range(2))
        if swapped_distance < direct_distance:
            initial_centers = initial_centers[::-1]
        parameter_changes = centers - initial_centers
        change_scores = np.max(np.abs(parameter_changes), axis=0)
        change_order = np.argsort(change_scores)[::-1][:3]
        fitted_states[feature_set]["K-means"] = {
            "scaler_samples": int(kmeans.steps[0][1].n_samples_seen_),
            "scaler_mean_range": [float(np.min(kmeans.steps[0][1].mean_)), float(np.max(kmeans.steps[0][1].mean_))],
            "scaler_scale_range": [float(np.min(kmeans.steps[0][1].scale_)), float(np.max(kmeans.steps[0][1].scale_))],
            "model": {"inertia": float(km.inertia_), "n_iter": int(km.n_iter_),
                "initialization": {"method": "k-means++", "restarts": int(km.n_init),
                                   "selected_restart": initialization_restart},
                "center_norms": [float(np.linalg.norm(center)) for center in centers],
                "center_distance": float(np.linalg.norm(centers[0] - centers[1])),
                "initial_to_final_parameter_changes": [
                    {"feature_id": feature_id_by_column[selected[i]],
                     "initial_center_0": float(initial_centers[0, i]),
                     "final_center_0": float(centers[0, i]),
                     "initial_center_1": float(initial_centers[1, i]),
                     "final_center_1": float(centers[1, i]),
                     "max_abs_change": float(change_scores[i])} for i in change_order],
                "top_separated_centroid_coordinates": [
                    {"feature_id": feature_id_by_column[selected[i]], "center_0": float(centers[0, i]),
                     "center_1": float(centers[1, i]), "separation": float(distances[i])} for i in top]}}

    curve_features = {"base_only": base_columns, "base_plus_cooccurrence": list(columns)}
    learning_curve = grouped_learning_curve(x_train, y_train, groups, curve_features)
    (output_dir / "learning_curve.json").write_text(
        json.dumps(learning_curve, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")

    result = {
        "experiment": "Experiment 2: human demonstration annotation co-occurrence",
        "software": {"scikit_learn": sklearn.__version__},
        "split": {"train_dogs": len(train_dogs), "validation_dogs": len(validation_dogs),
                  "test_dogs": len(split["test"]), "train_trials": len(y_train),
                  "validation_trials": len(y_validation),
                  "validation_class_counts": {
                      str(label): int((y_validation == label).sum()) for label in (0, 1)},
                  "test_used": False},
        "methods": {
            "Logistic Regression": {"C": 1.0, "solver": "lbfgs", "tol": 1e-4,
                                    "max_iter": 5000},
            "Linear SVM": {"estimator": "LinearSVC", "C": 1.0,
                            "loss": "squared_hinge", "max_iter": 5000},
            "RBF-SVM": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
            "KNN": {"n_neighbors": 5, "weights": "uniform", "p": 2},
            "K-means": {"n_clusters": 2, "n_init": 10,
                        "metrics": "silhouette and adjusted Rand index; no macro-F1"},
        },
        "scaling": "StandardScaler fit on Train only; applied unchanged to Validation",
        "input_feature_ids": input_feature_ids,
        "fitted_state": {"scope": "full Train-only models used for Validation", "feature_sets": fitted_states},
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
