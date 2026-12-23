#!/usr/bin/env python3
"""全25頭・犬単位 10-fold (70% Train / 20% Val / 10% Test) ＋ Validation ハイパーパラメータ探索。

対象は Phase 1 が失敗したセッションの Phase 2・3（全 25 頭・72 試行）。
従来の固定分割 (17/5/3, Test 封印) と固定設定を置き換え、旧 Test 3 頭も封印解除して
全 25 頭を犬単位で 10 分割する。各 fold で:
  - Test: 2〜3 頭 (約 10%, 全 25 頭が 10 fold の中でちょうど 1 回ずつ Test に出現)
  - Validation: 5 頭 (20%)
  - Train: 17〜18 頭 (約 70%)
各 fold の Train のみで変動列選択・StandardScaler・PCA・モデル適合を行い、
Validation の macro F1 を最大化するハイパーパラメータを選択する。
最良設定で学習した同一モデルで Train / Validation / Test を評価し、
10 fold の平均・標準偏差、全 72 試行の pooled OOF Test 指標、および探索履歴を保存する。

対象実験: E1, E2-base, E2-pair (基礎+同時発生), E3〜E9 × 窓 1-1 / 1-2 / 1-3。

実行例:
  conda run -n gpu python scripts/train_annotation_demo_cv10_tuned.py \\
    --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \\
    --data-root /mnt/c/cronos_data_edit \\
    --output-root /home/lonebula/dev/cronos/data/others/annotation_experiments_cv10_tuned \\
    --windows 1-1 1-2 1-3
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from annotation_windows import WINDOW_NAMES, onset_and_release, window_bounds
from compare_pre_release_classifiers import RecordingMLPClassifier, metrics
from extract_pre_release_annotation_features import label_features
from train_annotation_demo_cooccurrence_logistic import (
    EXCLUDED_LABELS, SEED, annotation_paths, read_events, silhouette_or_none,
    trial_features as cooccurrence_trial_features,
)
from train_annotation_demo_experiments_3_8 import (
    _columns_for_experiment, trial_features as exp39_trial_features,
)
from train_pre_release_annotation_logistic import (
    EXPERIMENT_1_FEATURES, EXPERIMENT_2_BASE_FEATURES,
    EXPERIMENT_2_PAIR_FEATURES, FEATURE_CATALOG,
    outcomes_for_unsealed_dogs, phase1_dog_ids,
)

SPLIT_SEED = 20261223
EXPERIMENT_KEYS = ["1", "2_base", "2_pair", "3", "4", "5", "6", "7", "8", "9"]
WINDOW_SUFFIX = {"1-1": "11", "1-2": "12", "1-3": "13"}

# 各手法の探索グリッドと、従来の固定設定 (default)。
# すべてのグリッドは旧固定設定を必ず含み、探索の効果と変化量を直接比較できる。
PARAM_GRIDS: dict[str, dict] = {
    "Logistic Regression": {
        "default": {"C": 1.0, "class_weight": None},
        "space": {
            "C": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
            "class_weight": [None, "balanced"],
        },
    },
    "PCA + Logistic Regression": {
        "default": {"n_components": 0.95, "C": 1.0, "class_weight": None},
        "space": {
            "n_components": [0.70, 0.80, 0.90, 0.95, 0.99],
            "C": [0.001, 0.01, 0.1, 1.0, 10.0, 50.0],
            "class_weight": [None, "balanced"],
        },
    },
    "Linear SVM": {
        "default": {"C": 1.0, "class_weight": None},
        "space": {
            "C": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
            "class_weight": [None, "balanced"],
        },
    },
    "RBF-SVM": {
        "default": {"C": 1.0, "gamma": "scale", "class_weight": None},
        "space": {
            "C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "gamma": ["scale", "auto", 0.001, 0.01, 0.1, 1.0],
            "class_weight": [None, "balanced"],
        },
    },
    "KNN": {
        "default": {"n_neighbors": 5, "weights": "uniform", "p": 2},
        "space": {
            "n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15],
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        },
    },
    "Random Forest": {
        "default": {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "class_weight": None},
        "space": {
            "n_estimators": [100, 300],
            "max_depth": [None, 2, 3, 5, 8],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": [None, "balanced"],
        },
    },
    "Extra Trees": {
        "default": {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "class_weight": None},
        "space": {
            "n_estimators": [100, 300],
            "max_depth": [None, 2, 3, 5, 8],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": [None, "balanced"],
        },
    },
    "MLP": {
        "default": {"hidden_layer_sizes": [32], "alpha": 0.0001, "learning_rate_init": 0.001},
        "space": {
            "hidden_layer_sizes": [[16], [32], [64], [32, 16]],
            "alpha": [0.0001, 0.001, 0.01, 0.1, 1.0],
            "learning_rate_init": [0.0005, 0.001, 0.005],
        },
    },
    "LightGBM": {
        "default": {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 5},
        "space": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.05, 0.1],
            "num_leaves": [7, 15, 31],
            "min_child_samples": [3, 5],
        },
    },
    "XGBoost": {
        "default": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8},
        "space": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [2, 3, 5],
            "subsample": [0.8, 1.0],
        },
    },
}
METHOD_NAMES = list(PARAM_GRIDS.keys())


def expand_grid(method: str) -> list[dict]:
    """PARAM_GRIDS[method]['space'] を直積展開し、default が必ず含まれることを検査する。"""
    spec = PARAM_GRIDS[method]
    keys = list(spec["space"].keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(spec["space"][k] for k in keys))]
    if spec["default"] not in combos:
        raise ValueError(f"Default config missing from grid for {method}: {spec['default']}")
    return combos


def build_pipeline(method: str, params: dict):
    """指定手法とパラメータで StandardScaler 付き sklearn Pipeline を構築する。"""
    scaler = StandardScaler(with_mean=True, with_std=True)
    if method == "Logistic Regression":
        clf = LogisticRegression(C=params["C"], class_weight=params.get("class_weight"),
                                 solver="lbfgs", tol=1e-4, max_iter=5000, random_state=SEED)
        return make_pipeline(scaler, clf)
    if method == "PCA + Logistic Regression":
        pca = PCA(n_components=params["n_components"], svd_solver="full", whiten=False)
        clf = LogisticRegression(C=params["C"], class_weight=params.get("class_weight"),
                                 solver="lbfgs", tol=1e-4, max_iter=5000, random_state=SEED)
        return make_pipeline(scaler, pca, clf)
    if method == "Linear SVM":
        clf = LinearSVC(C=params["C"], class_weight=params.get("class_weight"),
                        loss="squared_hinge", max_iter=5000, random_state=SEED)
        return make_pipeline(scaler, clf)
    if method == "RBF-SVM":
        clf = SVC(kernel="rbf", C=params["C"], gamma=params["gamma"],
                  class_weight=params.get("class_weight"))
        return make_pipeline(scaler, clf)
    if method == "KNN":
        clf = KNeighborsClassifier(n_neighbors=params["n_neighbors"],
                                   weights=params["weights"], p=params.get("p", 2))
        return make_pipeline(scaler, clf)
    if method == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"], criterion="gini", max_features="sqrt",
            max_depth=params["max_depth"], min_samples_split=2,
            min_samples_leaf=params["min_samples_leaf"], bootstrap=True,
            class_weight=params.get("class_weight"), random_state=SEED, n_jobs=1)
        return make_pipeline(scaler, clf)
    if method == "Extra Trees":
        clf = ExtraTreesClassifier(
            n_estimators=params["n_estimators"], criterion="gini", max_features="sqrt",
            max_depth=params["max_depth"], min_samples_split=2,
            min_samples_leaf=params["min_samples_leaf"], bootstrap=False,
            class_weight=params.get("class_weight"), random_state=SEED, n_jobs=1)
        return make_pipeline(scaler, clf)
    if method == "MLP":
        clf = RecordingMLPClassifier(
            hidden_layer_sizes=tuple(params["hidden_layer_sizes"]), activation="relu",
            solver="adam", alpha=params["alpha"],
            learning_rate_init=params.get("learning_rate_init", 1e-3),
            max_iter=5000, tol=1e-4, early_stopping=False, random_state=SEED)
        return make_pipeline(scaler, clf)
    if method == "LightGBM":
        clf = lightgbm.LGBMClassifier(
            n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"], max_depth=-1,
            min_child_samples=params.get("min_child_samples", 5),
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            class_weight=None, random_state=SEED, n_jobs=1, verbose=-1)
        return make_pipeline(scaler, clf)
    if method == "XGBoost":
        clf = xgboost.XGBClassifier(
            n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
            max_depth=params["max_depth"], min_child_weight=1,
            subsample=params.get("subsample", 0.8), colsample_bytree=0.8, reg_lambda=1.0,
            tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=1)
        return make_pipeline(scaler, clf)
    raise ValueError(f"Unknown method: {method}")


def make_dog_cv10_split(outcomes: dict[tuple[str, str, str], int],
                        n_folds: int = 10, val_dogs_per_fold: int = 5,
                        seed: int = SPLIT_SEED) -> dict:
    """全対象犬を犬単位で 10 fold に分け、各 fold で約 7:2:1 (Train:Val:Test) を構成する。

    - 全犬が 10 fold の中でちょうど 1 回ずつ Test に入る。
    - Test (2〜3 頭)・Val (5 頭)・Train (17〜18 頭) の犬集合は互いに素。
    - 各 fold の Test / Val / Train が可能な限り両クラスを含み、陽性率・試行数も均衡するように割当。
    """
    dog_stats: dict[str, tuple[int, int]] = {}
    for (_, _, dog), y in outcomes.items():
        n, pos = dog_stats.get(dog, (0, 0))
        dog_stats[dog] = (n + 1, pos + int(y))

    dogs = sorted(dog_stats.keys())
    if len(dogs) < n_folds or len(dogs) - 3 <= val_dogs_per_fold:
        raise ValueError(f"Too few dogs ({len(dogs)}) for {n_folds}-fold split with {val_dogs_per_fold} val dogs")

    rng = random.Random(seed)
    pos_dogs = [d for d in dogs if dog_stats[d][1] > 0]
    neg_dogs = [d for d in dogs if dog_stats[d][1] == 0]
    rng.shuffle(pos_dogs)
    rng.shuffle(neg_dogs)
    # 陽性犬は陽性数が多い順に、陰性犬は試行数の多い順に割り当てて均等化
    pos_dogs.sort(key=lambda d: (-dog_stats[d][1], -dog_stats[d][0]))
    neg_dogs.sort(key=lambda d: (-dog_stats[d][0],))

    total_trials = sum(n for n, _ in dog_stats.values())
    total_pos = sum(p for _, p in dog_stats.values())
    max_dogs_per_fold = (len(dogs) + n_folds - 1) // n_folds
    min_dogs_per_fold = len(dogs) // n_folds

    test_folds: list[list[str]] = [[] for _ in range(n_folds)]
    fold_trials = [0] * n_folds
    fold_pos = [0] * n_folds
    for dog in pos_dogs + neg_dogs:
        n, p = dog_stats[dog]
        # まず頭数上限未満の fold から、陽性数・試行数・頭数が最小の fold を選ぶ
        candidates = [f for f in range(n_folds) if len(test_folds[f]) < max_dogs_per_fold]
        if p > 0:
            # 陽性犬は陽性が 0 頭の fold を優先して全 Test fold に陽性を含める
            chosen = min(candidates, key=lambda f: (fold_pos[f] > 0, fold_pos[f], len(test_folds[f]), fold_trials[f], f))
        else:
            chosen = min(candidates, key=lambda f: (len(test_folds[f]) >= min_dogs_per_fold and len(test_folds[f]), len(test_folds[f]), fold_trials[f], f))
        test_folds[chosen].append(dog)
        fold_trials[chosen] += n
        fold_pos[chosen] += p

    # 各 fold の残り犬から Val (5 頭) を層化抽出
    target_val_trials = total_trials * (val_dogs_per_fold / len(dogs))
    target_val_pos = total_pos * (val_dogs_per_fold / len(dogs))
    folds = []
    for k in range(n_folds):
        test_dogs = sorted(test_folds[k])
        remaining = [d for d in dogs if d not in set(test_dogs)]
        fold_rng = random.Random(seed + 1000 + k)
        best_val = None
        best_score = None
        # 500 回のランダム層化候補から、陽性数・試行数が目標に最も近く両クラスを含むものを選ぶ
        for _ in range(500):
            cand = fold_rng.sample(remaining, val_dogs_per_fold)
            c_trials = sum(dog_stats[d][0] for d in cand)
            c_pos = sum(dog_stats[d][1] for d in cand)
            tr_dogs = [d for d in remaining if d not in set(cand)]
            tr_trials = sum(dog_stats[d][0] for d in tr_dogs)
            tr_pos = sum(dog_stats[d][1] for d in tr_dogs)
            if not (0 < c_pos < c_trials and 0 < tr_pos < tr_trials):
                continue
            score = (abs(c_pos - target_val_pos) * 3.0 + abs(c_trials - target_val_trials) * 0.5)
            if best_score is None or score < best_score:
                best_score = score
                best_val = sorted(cand)
        if best_val is None:
            raise RuntimeError(f"Could not find balanced validation split for fold {k}")
        train_dogs = sorted(d for d in remaining if d not in set(best_val))
        folds.append({
            "fold": k,
            "train_dogs": train_dogs,
            "validation_dogs": best_val,
            "test_dogs": test_dogs,
            "counts": {
                "train_dogs": len(train_dogs),
                "validation_dogs": len(best_val),
                "test_dogs": len(test_dogs),
                "train_trials": sum(dog_stats[d][0] for d in train_dogs),
                "validation_trials": sum(dog_stats[d][0] for d in best_val),
                "test_trials": sum(dog_stats[d][0] for d in test_dogs),
                "train_pos": sum(dog_stats[d][1] for d in train_dogs),
                "validation_pos": sum(dog_stats[d][1] for d in best_val),
                "test_pos": sum(dog_stats[d][1] for d in test_dogs),
            },
        })

    # 不変条件チェック: 全犬がちょうど 1 回ずつ Test に入り、各 fold が互いに素で全犬を被覆
    all_test = [d for f in folds for d in f["test_dogs"]]
    if sorted(all_test) != dogs:
        raise RuntimeError("Every dog must appear in Test exactly once across folds")
    for f in folds:
        tr, va, te = set(f["train_dogs"]), set(f["validation_dogs"]), set(f["test_dogs"])
        if (tr & va) or (tr & te) or (va & te) or sorted(tr | va | te) != dogs:
            raise RuntimeError(f"Invalid fold partition in fold {f['fold']}")

    return {
        "scheme": "dog_grouped_10fold_7_2_1",
        "seed": seed,
        "n_folds": n_folds,
        "total_dogs": len(dogs),
        "total_trials": total_trials,
        "total_pos": total_pos,
        "folds": folds,
    }


def extract_all_matrices(paths: dict[tuple[str, str, str], Path],
                         outcomes: dict[tuple[str, str, str], int],
                         window: str) -> dict[str, pd.DataFrame]:
    """全 25 頭・72 試行について E1, E2-base, E2-pair, E3〜E9 の特徴量行列を作成する。"""
    keys = sorted(paths.keys())
    e1_cols = [f"{tier}|{label}|{measure}" for (tier, label), measure in EXPERIMENT_1_FEATURES]
    e2_base_cols = [("base", (tier, label), measure) for tier, label, measure in EXPERIMENT_2_BASE_FEATURES]
    e2_pair_cols = [("pair", tuple(sorted((left, right))), measure)
                    for left, right, measure in EXPERIMENT_2_PAIR_FEATURES]
    e39_col_ids = {str(exp): _columns_for_experiment(exp) for exp in range(3, 10)}

    e1_rows = []
    e2_base_rows = []
    e2_pair_rows = []
    e39_rows = {str(exp): [] for exp in range(3, 10)}

    for key in keys:
        events = read_events(paths[key])
        onset_start, release_mid = onset_and_release(events)
        w_start, w_end = window_bounds(onset_start, release_mid, window)

        # E1: label_features を直接呼び、行動なしの None は 0.0 とする（既存 E1 と同定義）
        grouped_raw: dict[tuple[str, str], list[tuple[float, float]]] = {}
        for tier, label, s, e in events:
            if label == "POINTING_TO_FOOD":
                continue
            grouped_raw.setdefault((tier, label), []).append((s, e))
        e1_cache: dict[tuple[str, str], dict] = {}
        row_e1 = []
        for (tier, label), measure in EXPERIMENT_1_FEATURES:
            tl = (tier, label)
            if tl not in e1_cache:
                e1_cache[tl] = label_features(grouped_raw.get(tl, []), w_start, w_end)[0]
            val = e1_cache[tl][measure]
            row_e1.append(0.0 if val is None else float(val))
        e1_rows.append(row_e1)

        # E2: cooccurrence_trial_features をそのまま再利用
        cooc_vals = cooccurrence_trial_features(events, window)
        e2_base_rows.append([float(cooc_vals.get(col, 0.0)) for col in e2_base_cols])
        e2_pair_rows.append([float(cooc_vals.get(col, 0.0)) for col in e2_base_cols + e2_pair_cols])

        # E3〜E9: exp39_trial_features をそのまま再利用
        ext_vals = exp39_trial_features(events, window)
        for exp in range(3, 10):
            es = str(exp)
            e39_rows[es].append([float(ext_vals.get(f"E{exp}|{fid}", 0.0)) for fid in e39_col_ids[es]])

    index = pd.MultiIndex.from_tuples(keys, names=("session", "phase", "dog"))
    matrices = {
        "1": pd.DataFrame(e1_rows, index=index, columns=e1_cols, dtype=float),
        "2_base": pd.DataFrame(
            e2_base_rows, index=index,
            columns=[f"{t}|{l}|{m}" for t, l, m in EXPERIMENT_2_BASE_FEATURES], dtype=float),
        "2_pair": pd.DataFrame(
            e2_pair_rows, index=index,
            columns=([f"{t}|{l}|{m}" for t, l, m in EXPERIMENT_2_BASE_FEATURES] +
                     [f"{l1[0]}|{l1[1]}__{l2[0]}|{l2[1]}|{m}" for l1, l2, m in EXPERIMENT_2_PAIR_FEATURES]),
            dtype=float),
    }
    for exp in range(3, 10):
        es = str(exp)
        matrices[es] = pd.DataFrame(e39_rows[es], index=index, columns=e39_col_ids[es], dtype=float)

    for name, mat in matrices.items():
        if mat.isna().any().any() or not np.isfinite(mat.to_numpy()).all():
            raise ValueError(f"Non-finite values in matrix {name} ({window})")
    return matrices


def _safe_mean_std(vals: list[float | None]) -> tuple[float | None, float | None, int]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return None, None, 0
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) >= 2 else 0.0
    return mean, std, len(clean)


def _param_key(params: dict) -> str:
    return json.dumps(params, sort_keys=True, ensure_ascii=False)


def _score_model_output(model, x, y):
    pred = model.predict(x)
    # 確率を返せるモデル（Logistic Regression, PCA+LR, RF, ET, MLP, LightGBM, XGBoost, KNN）は
    # predict_proba[:, 1] を使って折間のスコア尺度差を抑える。
    score = model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(x)
    return pred, score


def select_best_candidate(candidates: list[dict]) -> dict:
    """Validation macro F1 を最大化。同点時は AUC → Accuracy → default → 先頭順で決定。"""
    def key_fn(item: dict):
        auc_tie = -1.0 if item["val_auc"] is None else float(item["val_auc"])
        return (
            round(float(item["val_macro_f1"]), 12),
            round(auc_tie, 12),
            round(float(item["val_accuracy"]), 12),
            1 if item["is_default"] else 0,
            -int(item["grid_index"]),
        )
    return max(candidates, key=key_fn)


def _run_single_fold(args_tuple):
    """1 fold 分の 10 手法グリッド探索と K-means 記述評価を実行する（並列ワーカー用）。"""
    window, exp_key, fold_info, mat, y_all = args_tuple
    k = fold_info["fold"]
    dogs_idx = mat.index.get_level_values("dog")
    tr_mask = dogs_idx.isin(set(fold_info["train_dogs"]))
    va_mask = dogs_idx.isin(set(fold_info["validation_dogs"]))
    te_mask = dogs_idx.isin(set(fold_info["test_dogs"]))

    x_tr_full, y_tr = mat.loc[tr_mask], y_all.loc[tr_mask]
    x_va_full, y_va = mat.loc[va_mask], y_all.loc[va_mask]
    x_te_full, y_te = mat.loc[te_mask], y_all.loc[te_mask]

    informative = x_tr_full.nunique(dropna=False) > 1
    x_tr = x_tr_full.loc[:, informative]
    x_va = x_va_full.loc[:, informative]
    x_te = x_te_full.loc[:, informative]
    n_feat = int(x_tr.shape[1])
    if n_feat == 0:
        return {"fold": k, "n_features": 0, "skipped": True}

    method_results = {}
    oof_rows = []
    for method in METHOD_NAMES:
        grid = expand_grid(method)
        default_params = PARAM_GRIDS[method]["default"]
        candidates = []
        best_model_by_idx = {}
        default_entry = None
        for idx, params in enumerate(grid):
            is_def = (params == default_params)
            model = build_pipeline(method, params)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(x_tr, y_tr)
            tr_m = metrics(model, x_tr, y_tr)
            va_m = metrics(model, x_va, y_va)
            entry = {
                "grid_index": idx,
                "params": params,
                "is_default": is_def,
                "train_macro_f1": tr_m["macro_f1"],
                "train_accuracy": tr_m["accuracy"],
                "train_auc": tr_m["auc"],
                "val_macro_f1": va_m["macro_f1"],
                "val_accuracy": va_m["accuracy"],
                "val_auc": va_m["auc"],
                "warnings": len(caught),
            }
            candidates.append(entry)
            best_model_by_idx[idx] = model
            if is_def:
                default_entry = entry

        best = select_best_candidate(candidates)
        best_model = best_model_by_idx[best["grid_index"]]
        te_m = metrics(best_model, x_te, y_te)
        te_pred, te_score = _score_model_output(best_model, x_te, y_te)
        method_results[method] = {
            "fold": k,
            "n_features": n_feat,
            "best_params": best["params"],
            "is_default": best["is_default"],
            "default_val_macro_f1": default_entry["val_macro_f1"] if default_entry else None,
            "tuned_minus_default_val_macro_f1": (
                float(best["val_macro_f1"] - default_entry["val_macro_f1"])
                if default_entry else None
            ),
            "train": {
                "macro_f1": best["train_macro_f1"],
                "accuracy": best["train_accuracy"],
                "auc": best["train_auc"],
            },
            "validation": {
                "macro_f1": best["val_macro_f1"],
                "accuracy": best["val_accuracy"],
                "auc": best["val_auc"],
            },
            "test": te_m,
            "warnings": best["warnings"],
            "candidates": candidates,
        }
        for trial_key, yt, yp, ys in zip(x_te.index, y_te.to_numpy(), te_pred, te_score):
            oof_rows.append({
                "window": window,
                "experiment": exp_key,
                "method": method,
                "fold": k,
                "session": trial_key[0],
                "phase": trial_key[1],
                "dog": trial_key[2],
                "y_true": int(yt),
                "y_pred": int(yp),
                "y_score": float(ys),
            })

    km = make_pipeline(
        StandardScaler(),
        KMeans(n_clusters=2, init="k-means++", n_init=10,
               max_iter=300, tol=1e-4, random_state=SEED, algorithm="lloyd"))
    km.fit(x_tr)
    sc = km.named_steps["standardscaler"]
    cl = km.named_steps["kmeans"]
    km_res = {
        "fold": k,
        "train_silhouette": silhouette_or_none(sc.transform(x_tr), cl.predict(sc.transform(x_tr))),
        "validation_silhouette": silhouette_or_none(sc.transform(x_va), cl.predict(sc.transform(x_va))),
        "test_silhouette": silhouette_or_none(sc.transform(x_te), cl.predict(sc.transform(x_te))),
        "test_ari": float(adjusted_rand_score(y_te.to_numpy(), cl.predict(sc.transform(x_te)))),
    }
    return {
        "fold": k,
        "n_features": n_feat,
        "skipped": False,
        "methods": method_results,
        "oof_rows": oof_rows,
        "kmeans": km_res,
    }


def run_window(window: str, paths: dict, outcomes: dict, split: dict, output_dir: Path,
               workers: int = 10) -> dict:
    """1 つの窓について全 10 特徴量セット × 10 手法 × 10 fold の探索と評価を実行する。"""
    t0 = time.time()
    matrices = extract_all_matrices(paths, outcomes, window)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_all = pd.Series([outcomes[k] for k in sorted(paths.keys())],
                      index=pd.MultiIndex.from_tuples(sorted(paths.keys()), names=("session", "phase", "dog")),
                      dtype=int)

    exp_results = {}
    summary_rows = []
    hp_rows = []
    oof_rows = []

    for exp_key in EXPERIMENT_KEYS:
        mat = matrices[exp_key]
        tasks = [(window, exp_key, fi, mat, y_all) for fi in split["folds"]]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
                fold_outputs = list(ex.map(_run_single_fold, tasks))
        else:
            fold_outputs = [_run_single_fold(t) for t in tasks]
        fold_outputs.sort(key=lambda d: d["fold"])

        per_method_folds: dict[str, list[dict]] = {m: [] for m in METHOD_NAMES}
        per_method_oof: dict[str, list[dict]] = {m: [] for m in METHOD_NAMES}
        kmeans_folds = []
        fold_feature_counts = []
        not_evaluable_folds = 0
        for fo in fold_outputs:
            fold_feature_counts.append(fo["n_features"])
            if fo["skipped"]:
                not_evaluable_folds += 1
                continue
            for m in METHOD_NAMES:
                per_method_folds[m].append(fo["methods"][m])
            for r in fo["oof_rows"]:
                per_method_oof[r["method"]].append(r)
                oof_rows.append(r)
            kmeans_folds.append(fo["kmeans"])

        if not_evaluable_folds == len(split["folds"]):
            exp_results[exp_key] = {
                "status": "not_evaluable",
                "reason": "No informative Train features in any fold for this window",
                "n_features_total": int(mat.shape[1]),
                "evaluable_folds": 0,
            }
            continue

        # 手法ごとの集計
        methods_summary = {}
        for method in METHOD_NAMES:
            f_list = per_method_folds[method]
            oof = per_method_oof[method]
            y_t = np.array([r["y_true"] for r in oof], dtype=int)
            y_p = np.array([r["y_pred"] for r in oof], dtype=int)
            y_s = np.array([r["y_score"] for r in oof], dtype=float)
            pooled_test = {
                "n_trials": int(len(oof)),
                "accuracy": float(accuracy_score(y_t, y_p)),
                "macro_f1": float(f1_score(y_t, y_p, labels=[0, 1], average="macro", zero_division=0)),
                "auc": float(roc_auc_score(y_t, y_s)) if len(np.unique(y_t)) == 2 else None,
                "confusion_matrix": confusion_matrix(y_t, y_p, labels=[0, 1]).tolist(),
            }
            # 候補ごとの平均 Val macro F1（探索感度可視化用）
            grid = expand_grid(method)
            cand_summary = []
            for idx, params in enumerate(grid):
                val_f1s = [f["candidates"][idx]["val_macro_f1"] for f in f_list]
                tr_f1s = [f["candidates"][idx]["train_macro_f1"] for f in f_list]
                val_aucs = [f["candidates"][idx]["val_auc"] for f in f_list]
                v_mean, v_std, _ = _safe_mean_std(val_f1s)
                t_mean, _, _ = _safe_mean_std(tr_f1s)
                a_mean, _, a_n = _safe_mean_std(val_aucs)
                cand_summary.append({
                    "params": params,
                    "is_default": (params == PARAM_GRIDS[method]["default"]),
                    "n_selected": sum(1 for f in f_list if f["best_params"] == params),
                    "train_macro_f1_mean": t_mean,
                    "val_macro_f1_mean": v_mean,
                    "val_macro_f1_std": v_std,
                    "val_auc_mean": a_mean,
                    "val_auc_n": a_n,
                })

            # 各ハイパーパラメータ軸ごとの選択頻度
            param_counts = {}
            for pname, pvals in PARAM_GRIDS[method]["space"].items():
                counts = Counter(json.dumps(f["best_params"][pname], ensure_ascii=False) for f in f_list)
                param_counts[pname] = {json.dumps(v, ensure_ascii=False): int(counts.get(json.dumps(v, ensure_ascii=False), 0)) for v in pvals}
                for v in pvals:
                    v_key = json.dumps(v, ensure_ascii=False)
                    hp_rows.append({
                        "window": window,
                        "experiment": exp_key,
                        "method": method,
                        "param_name": pname,
                        "param_value": v_key,
                        "is_default_value": (v == PARAM_GRIDS[method]["default"][pname]),
                        "n_selected": int(counts.get(v_key, 0)),
                        "n_folds": len(f_list),
                    })

            stats = {}
            for part in ("train", "validation", "test"):
                for metric_name in ("macro_f1", "accuracy", "auc"):
                    m, sd, n_def = _safe_mean_std([f[part][metric_name] for f in f_list])
                    stats[f"{part}_{metric_name}_mean"] = m
                    stats[f"{part}_{metric_name}_std"] = sd
                    stats[f"{part}_{metric_name}_n"] = n_def
            def_val_mean, def_val_std, _ = _safe_mean_std([f["default_val_macro_f1"] for f in f_list])
            delta_mean, delta_std, _ = _safe_mean_std([f["tuned_minus_default_val_macro_f1"] for f in f_list])
            changed_folds = sum(1 for f in f_list if not f["is_default"])

            # fold 詳細（candidate 一覧はサイズ削減のため要約済みのみ残す）
            compact_folds = [
                {k: v for k, v in f.items() if k != "candidates"} for f in f_list
            ]
            methods_summary[method] = {
                "stats": stats,
                "default_val_macro_f1_mean": def_val_mean,
                "default_val_macro_f1_std": def_val_std,
                "tuned_minus_default_val_macro_f1_mean": delta_mean,
                "tuned_minus_default_val_macro_f1_std": delta_std,
                "changed_from_default_folds": changed_folds,
                "n_evaluable_folds": len(f_list),
                "n_grid_candidates": len(grid),
                "pooled_test": pooled_test,
                "param_selection_counts": param_counts,
                "candidate_summary": cand_summary,
                "folds": compact_folds,
            }
            summary_rows.append({
                "window": window,
                "experiment": exp_key,
                "method": method,
                "n_folds": len(f_list),
                "n_features_mean": float(np.mean([f["n_features"] for f in f_list])),
                "n_grid_candidates": len(grid),
                "changed_from_default_folds": changed_folds,
                "default_val_macro_f1_mean": def_val_mean,
                "tuned_minus_default_val_macro_f1_mean": delta_mean,
                "train_macro_f1_mean": stats["train_macro_f1_mean"],
                "train_macro_f1_std": stats["train_macro_f1_std"],
                "train_accuracy_mean": stats["train_accuracy_mean"],
                "train_auc_mean": stats["train_auc_mean"],
                "val_macro_f1_mean": stats["validation_macro_f1_mean"],
                "val_macro_f1_std": stats["validation_macro_f1_std"],
                "val_accuracy_mean": stats["validation_accuracy_mean"],
                "val_auc_mean": stats["validation_auc_mean"],
                "test_macro_f1_mean": stats["test_macro_f1_mean"],
                "test_macro_f1_std": stats["test_macro_f1_std"],
                "test_accuracy_mean": stats["test_accuracy_mean"],
                "test_auc_mean": stats["test_auc_mean"],
                "pooled_test_macro_f1": pooled_test["macro_f1"],
                "pooled_test_accuracy": pooled_test["accuracy"],
                "pooled_test_auc": pooled_test["auc"],
            })

        km_tr_m, km_tr_s, km_tr_n = _safe_mean_std([r["train_silhouette"] for r in kmeans_folds])
        km_va_m, km_va_s, km_va_n = _safe_mean_std([r["validation_silhouette"] for r in kmeans_folds])
        km_te_m, km_te_s, km_te_n = _safe_mean_std([r["test_silhouette"] for r in kmeans_folds])
        km_ari_m, km_ari_s, km_ari_n = _safe_mean_std([r["test_ari"] for r in kmeans_folds])

        exp_results[exp_key] = {
            "status": "evaluated",
            "n_features_total": int(mat.shape[1]),
            "n_features_per_fold": fold_feature_counts,
            "evaluable_folds": len(split["folds"]) - not_evaluable_folds,
            "methods": methods_summary,
            "kmeans": {
                "train_silhouette_mean": km_tr_m, "train_silhouette_std": km_tr_s, "train_silhouette_n": km_tr_n,
                "validation_silhouette_mean": km_va_m, "validation_silhouette_std": km_va_s, "validation_silhouette_n": km_va_n,
                "test_silhouette_mean": km_te_m, "test_silhouette_std": km_te_s, "test_silhouette_n": km_te_n,
                "test_ari_mean": km_ari_m, "test_ari_std": km_ari_s, "test_ari_n": km_ari_n,
                "folds": kmeans_folds,
            },
        }

    elapsed = time.time() - t0
    result = {
        "experiment": "Annotation demo Experiments 1-9 (10-fold dog-grouped 7:2:1, Validation HP tuning)",
        "window": window,
        "software": {
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "xgboost": xgboost.__version__,
        },
        "selection_metric": "validation_macro_f1",
        "tie_break": "val_auc > val_accuracy > default > earlier_grid_index",
        "scaling": "StandardScaler (and PCA) fit on Train fold only; applied unchanged to Validation and Test",
        "test_data_used_for_tuning": False,
        "old_sealed_test_unsealed": True,
        "param_grids": PARAM_GRIDS,
        "elapsed_sec": round(elapsed, 2),
        "experiments": exp_results,
    }
    (output_dir / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(output_dir / "summary_metrics.csv", index=False)
    pd.DataFrame(hp_rows).to_csv(output_dir / "hyperparameter_summary.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(output_dir / "oof_predictions.csv", index=False)
    print(f"[{window}] done in {elapsed:.1f}s -> {output_dir}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", choices=WINDOW_NAMES, default=list(WINDOW_NAMES))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    all_dogs = set(phase1_dog_ids(args.session_file))
    # Phase 1 で失敗した全 25 頭を取得（旧 Test 3 頭も含める）
    outcomes = outcomes_for_unsealed_dogs(args.session_file, all_dogs)
    permitted = {key[2] for key in outcomes}
    paths = annotation_paths(args.session_file, args.data_root, permitted, set(outcomes))

    args.output_root.mkdir(parents=True, exist_ok=True)
    split_path = args.output_root / "cv10_split.json"
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        # 対象犬が変わっていたら停止
        split_dogs = sorted(d for f in split["folds"] for d in f["test_dogs"])
        if split_dogs != sorted(permitted):
            raise ValueError("Saved cv10_split.json dogs do not match current eligible dogs")
    else:
        split = make_dog_cv10_split(outcomes, n_folds=10, val_dogs_per_fold=5, seed=SPLIT_SEED)
        split_path.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for w in args.windows:
        out_dir = args.output_root / f"window_{WINDOW_SUFFIX[w]}"
        run_window(w, paths, outcomes, split, out_dir, workers=args.workers)


if __name__ == "__main__":
    main()
