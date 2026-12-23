#!/usr/bin/env python3
"""少標本・高次元対策を施した犬単位 10-fold (7:2:1) ＋ コンパクト探索パイプライン。

v2（480 候補/fold・特徴量上限なし）で顕在化した以下の 4 問題を、全 10 手法で解決する:
  1. p > n・低 EPV (0.10–0.31) → Train 内で相関除去 (|r|>0.90) + SelectKBest(f_classif) で
     特徴量数を k ∈ {3, 5, 10} 以下に制限し、EPV を大幅に改善する。
  2. 多重共線性 → CorrPruner (|r|>0.90) を Train fold のみで fit し、冗長列を除外する。
  3. 過大なモデル自由度 → 全 10 手法を少標本向けの強正則化設定へ修正:
     - Logistic Regression: L1 / L2, 強正則化 C, class_weight=balanced
     - PCA + Logistic Regression: 低次元 PCA (1–3 成分), 強正則化 C
     - Linear SVM / RBF-SVM: 強正則化 C, class_weight=balanced
     - KNN: 大きめの近傍数 (5–11)
     - Random Forest / Extra Trees: 浅い木 (max_depth=1..3, min_samples_leaf=3..5)
     - MLP: 極小 1 層 (4–8 ユニット) + 強 L2 (alpha=0.1..5.0)
     - LightGBM / XGBoost: 浅い木・少ない本数 (n_estimators=50, reg_lambda=5.0)
  4. 小さい Validation (14 試行) への過適合 → 探索グリッドを 8–12 候補/手法 (計 103 候補/fold)
     に圧縮する。

すべての前処理（定数列除外・相関除去・特徴量選択・標準化・PCA・学習）は Train fold のみで fit し、
Validation / Test への情報リークを完全に防ぐ。分割は v2 と同一の cv10_split.json を再利用できる。

実行例:
  conda run -n gpu python scripts/train_annotation_demo_cv10_regularized.py \\
    --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \\
    --data-root /mnt/c/cronos_data_edit \\
    --split-file /home/lonebula/dev/cronos/data/others/annotation_experiments_cv10_tuned_v2/cv10_split.json \\
    --output-root /home/lonebula/dev/cronos/data/others/annotation_experiments_cv10_regularized \\
    --windows 1-1 1-2 1-3 --workers 10
"""
from __future__ import annotations

import argparse
import itertools
import json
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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from annotation_windows import WINDOW_NAMES
from compare_pre_release_classifiers import RecordingMLPClassifier, metrics
from train_annotation_demo_cooccurrence_logistic import (
    SEED, annotation_paths, silhouette_or_none,
)
from train_annotation_demo_cv10_tuned import (
    EXPERIMENT_KEYS, SPLIT_SEED, WINDOW_SUFFIX, _safe_mean_std,
    _score_model_output, extract_all_matrices, make_dog_cv10_split,
)
from train_pre_release_annotation_logistic import (
    outcomes_for_unsealed_dogs, phase1_dog_ids,
)

CORR_THRESHOLD = 0.90


class CorrPruner(BaseEstimator, TransformerMixin):
    """Train fold のみで |r| > threshold の冗長列を除去する sklearn 互換変換器。"""

    def __init__(self, threshold: float = CORR_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        n_features = arr.shape[1]
        if n_features <= 1:
            self.keep_indices_ = np.arange(n_features, dtype=int)
            return self
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(arr, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        keep: list[int] = []
        for j in range(n_features):
            if all(abs(corr[j, prev]) <= self.threshold for prev in keep):
                keep.append(j)
        self.keep_indices_ = np.array(keep if keep else [0], dtype=int)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return arr[:, self.keep_indices_]


class AdaptiveSelectKBest(BaseEstimator, TransformerMixin):
    """k が現在の特徴量数を超える場合はそのまま全列を残す安全な SelectKBest(f_classif)。"""

    def __init__(self, max_k: int | None = None):
        self.max_k = max_k

    def fit(self, X, y):
        arr = np.asarray(X, dtype=float)
        n_features = arr.shape[1]
        if self.max_k is None or n_features <= self.max_k:
            self.selector_ = None
            self.keep_indices_ = np.arange(n_features, dtype=int)
            return self
        # 定数列は f_classif で warning が出るため安全に回避
        selector = SelectKBest(score_func=f_classif, k=self.max_k)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            selector.fit(arr, y)
        self.selector_ = selector
        self.keep_indices_ = selector.get_support(indices=True)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return arr[:, self.keep_indices_]


# 全 10 手法の少標本向けコンパクト探索グリッド（計 103 候補/fold、旧 v2 は 480 候補/fold）。
REG_PARAM_GRIDS: dict[str, dict] = {
    "Logistic Regression": {
        "default": {"max_k": 5, "l1_ratio": 1.0, "C": 0.5},
        "space": {
            "max_k": [3, 5, 10],
            "l1_ratio": [0.0, 1.0],
            "C": [0.1, 0.5],
        },
    },
    "PCA + Logistic Regression": {
        "default": {"n_components": 2, "C": 0.5},
        "space": {
            "n_components": [1, 2, 3],
            "C": [0.1, 0.5, 1.0],
        },
    },
    "Linear SVM": {
        "default": {"max_k": 5, "C": 0.1},
        "space": {
            "max_k": [3, 5, 10],
            "C": [0.01, 0.05, 0.1],
        },
    },
    "RBF-SVM": {
        "default": {"max_k": 5, "C": 0.5},
        "space": {
            "max_k": [3, 5, 10],
            "C": [0.1, 0.5, 1.0],
        },
    },
    "KNN": {
        "default": {"max_k": 5, "n_neighbors": 7},
        "space": {
            "max_k": [3, 5],
            "n_neighbors": [5, 7, 9, 11],
        },
    },
    "Random Forest": {
        "default": {"max_k": 5, "max_depth": 2, "min_samples_leaf": 3},
        "space": {
            "max_k": [5, 10],
            "max_depth": [1, 2, 3],
            "min_samples_leaf": [3, 5],
        },
    },
    "Extra Trees": {
        "default": {"max_k": 5, "max_depth": 2, "min_samples_leaf": 3},
        "space": {
            "max_k": [5, 10],
            "max_depth": [1, 2, 3],
            "min_samples_leaf": [3, 5],
        },
    },
    "MLP": {
        "default": {"max_k": 5, "hidden_layer_sizes": [4], "alpha": 1.0},
        "space": {
            "max_k": [3, 5],
            "hidden_layer_sizes": [[4], [8]],
            "alpha": [0.1, 1.0, 5.0],
        },
    },
    "LightGBM": {
        "default": {"max_k": 5, "num_leaves": 3, "min_child_samples": 5},
        "space": {
            "max_k": [5, 10],
            "num_leaves": [2, 3, 4],
            "min_child_samples": [5, 8],
        },
    },
    "XGBoost": {
        "default": {"max_k": 5, "max_depth": 2, "min_child_weight": 2},
        "space": {
            "max_k": [5, 10],
            "max_depth": [1, 2],
            "min_child_weight": [2, 4],
        },
    },
}
METHOD_NAMES = list(REG_PARAM_GRIDS.keys())


def expand_grid(method: str) -> list[dict]:
    spec = REG_PARAM_GRIDS[method]
    keys = list(spec["space"].keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(spec["space"][k] for k in keys))]
    if spec["default"] not in combos:
        raise ValueError(f"Default config missing from grid for {method}: {spec['default']}")
    return combos


def build_reg_pipeline(method: str, params: dict, pos_weight: float = 1.0) -> Pipeline:
    """相関除去 → (特徴量上限 or 低次元PCA) → 標準化 → 強正則化分類器 の Pipeline を構築。"""
    corr = CorrPruner(threshold=CORR_THRESHOLD)
    scaler = StandardScaler(with_mean=True, with_std=True)

    if method == "PCA + Logistic Regression":
        # PCA は相関除去後の特徴量数以下に自動クリップする（実効成分数は run 時に調整済み）
        pca = PCA(n_components=params["n_components"], svd_solver="full", whiten=False)
        clf = LogisticRegression(
            C=params["C"], l1_ratio=0.0, solver="liblinear",
            class_weight="balanced", max_iter=2000, random_state=SEED,
        )
        return Pipeline([("corr", corr), ("scaler", scaler), ("pca", pca), ("clf", clf)])

    sel = AdaptiveSelectKBest(max_k=params["max_k"])
    if method == "Logistic Regression":
        clf = LogisticRegression(
            C=params["C"], l1_ratio=params["l1_ratio"], solver="liblinear",
            class_weight="balanced", max_iter=2000, random_state=SEED,
        )
    elif method == "Linear SVM":
        clf = LinearSVC(
            C=params["C"], class_weight="balanced",
            loss="squared_hinge", max_iter=5000, random_state=SEED,
        )
    elif method == "RBF-SVM":
        clf = SVC(kernel="rbf", C=params["C"], gamma="scale", class_weight="balanced")
    elif method == "KNN":
        clf = KNeighborsClassifier(n_neighbors=params["n_neighbors"], weights="uniform", p=2)
    elif method == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=200, criterion="gini", max_features="sqrt",
            max_depth=params["max_depth"], min_samples_split=4,
            min_samples_leaf=params["min_samples_leaf"], bootstrap=True,
            class_weight="balanced", random_state=SEED, n_jobs=1,
        )
    elif method == "Extra Trees":
        clf = ExtraTreesClassifier(
            n_estimators=200, criterion="gini", max_features="sqrt",
            max_depth=params["max_depth"], min_samples_split=4,
            min_samples_leaf=params["min_samples_leaf"], bootstrap=False,
            class_weight="balanced", random_state=SEED, n_jobs=1,
        )
    elif method == "MLP":
        clf = RecordingMLPClassifier(
            hidden_layer_sizes=tuple(params["hidden_layer_sizes"]), activation="relu",
            solver="adam", alpha=params["alpha"], learning_rate_init=1e-3,
            max_iter=3000, tol=1e-4, early_stopping=False, random_state=SEED,
        )
    elif method == "LightGBM":
        clf = lightgbm.LGBMClassifier(
            n_estimators=50, learning_rate=0.05, num_leaves=params["num_leaves"],
            max_depth=2, min_child_samples=params["min_child_samples"],
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, reg_alpha=0.5, class_weight="balanced",
            random_state=SEED, n_jobs=1, verbose=-1,
        )
    elif method == "XGBoost":
        clf = xgboost.XGBClassifier(
            n_estimators=50, learning_rate=0.05, max_depth=params["max_depth"],
            min_child_weight=params["min_child_weight"],
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, reg_alpha=0.5,
            scale_pos_weight=pos_weight, tree_method="hist", eval_metric="logloss",
            random_state=SEED, n_jobs=1,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    return Pipeline([("corr", corr), ("sel", sel), ("scaler", scaler), ("clf", clf)])


def select_best_candidate(candidates: list[dict]) -> dict:
    """Validation Macro F1 を最大化。同点時はより少ない特徴量（単純なモデル）→ AUC → Accuracy → default。"""
    def key_fn(item: dict):
        auc_tie = -1.0 if item["val_auc"] is None else float(item["val_auc"])
        return (
            round(float(item["val_macro_f1"]), 12),
            round(auc_tie, 12),
            round(float(item["val_accuracy"]), 12),
            -int(item["p_effective"]),
            1 if item["is_default"] else 0,
            -int(item["grid_index"]),
        )
    return max(candidates, key=key_fn)


def _run_single_fold(args_tuple):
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
    p_raw = int(x_tr.shape[1])
    if p_raw == 0:
        return {"fold": k, "p_raw": 0, "p_after_corr": 0, "skipped": True}

    n_pos = int(y_tr.sum())
    n_neg = int(len(y_tr) - n_pos)
    pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0

    # 相関除去後の列数を診断用に取得
    corr_probe = CorrPruner(threshold=CORR_THRESHOLD).fit(x_tr)
    p_after_corr = int(len(corr_probe.keep_indices_))

    method_results = {}
    oof_rows = []
    for method in METHOD_NAMES:
        grid = expand_grid(method)
        default_params = REG_PARAM_GRIDS[method]["default"]
        candidates = []
        best_model_by_idx = {}
        default_entry = None
        for idx, params in enumerate(grid):
            is_def = (params == default_params)
            # PCA 成分数が相関除去後の列数を超える場合は安全にクリップ
            eff_params = dict(params)
            if method == "PCA + Logistic Regression":
                eff_params["n_components"] = min(int(params["n_components"]), p_after_corr)
            model = build_reg_pipeline(method, eff_params, pos_weight=pos_weight)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(x_tr, y_tr)
            if "pca" in model.named_steps:
                p_eff = int(model.named_steps["pca"].n_components_)
            else:
                p_eff = int(len(model.named_steps["sel"].keep_indices_))
            # L1 Logistic の非ゼロ係数数を記録
            n_nonzero = None
            if method == "Logistic Regression":
                n_nonzero = int(np.sum(np.abs(model.named_steps["clf"].coef_) > 1e-8))
            tr_m = metrics(model, x_tr, y_tr)
            va_m = metrics(model, x_va, y_va)
            entry = {
                "grid_index": idx,
                "params": params,
                "is_default": is_def,
                "p_effective": p_eff,
                "n_nonzero_coef": n_nonzero,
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
            "p_raw": p_raw,
            "p_after_corr": p_after_corr,
            "p_effective": best["p_effective"],
            "epv_raw": float(n_pos / p_raw),
            "epv_effective": float(n_pos / best["p_effective"]) if best["p_effective"] > 0 else None,
            "n_nonzero_coef": best["n_nonzero_coef"],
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

    # K-means（相関除去後の空間で教師なし記述）
    km = Pipeline([
        ("corr", CorrPruner(threshold=CORR_THRESHOLD)),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=2, init="k-means++", n_init=10,
                          max_iter=300, tol=1e-4, random_state=SEED, algorithm="lloyd")),
    ])
    km.fit(x_tr)
    pre_tr = km[:-1].transform(x_tr)
    pre_va = km[:-1].transform(x_va)
    pre_te = km[:-1].transform(x_te)
    cl = km.named_steps["kmeans"]
    km_res = {
        "fold": k,
        "train_silhouette": silhouette_or_none(pre_tr, cl.predict(pre_tr)),
        "validation_silhouette": silhouette_or_none(pre_va, cl.predict(pre_va)),
        "test_silhouette": silhouette_or_none(pre_te, cl.predict(pre_te)),
        "test_ari": float(adjusted_rand_score(y_te.to_numpy(), cl.predict(pre_te))),
    }
    return {
        "fold": k,
        "p_raw": p_raw,
        "p_after_corr": p_after_corr,
        "skipped": False,
        "methods": method_results,
        "oof_rows": oof_rows,
        "kmeans": km_res,
    }


def run_window(window: str, paths: dict, outcomes: dict, split: dict,
               output_dir: Path, workers: int = 10) -> dict:
    t0 = time.time()
    matrices = extract_all_matrices(paths, outcomes, window)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_all = pd.Series([outcomes[k] for k in sorted(paths.keys())],
                      index=pd.MultiIndex.from_tuples(sorted(paths.keys()), names=("session", "phase", "dog")),
                      dtype=int)

    exp_results = {}
    summary_rows = []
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
        p_raw_list, p_corr_list = [], []
        not_eval = 0
        for fo in fold_outputs:
            p_raw_list.append(fo["p_raw"])
            p_corr_list.append(fo["p_after_corr"])
            if fo["skipped"]:
                not_eval += 1
                continue
            for m in METHOD_NAMES:
                per_method_folds[m].append(fo["methods"][m])
            for r in fo["oof_rows"]:
                per_method_oof[r["method"]].append(r)
                oof_rows.append(r)
            kmeans_folds.append(fo["kmeans"])

        if not_eval == len(split["folds"]):
            exp_results[exp_key] = {
                "status": "not_evaluable",
                "reason": "No informative Train features in any fold for this window",
                "n_features_total": int(mat.shape[1]),
                "evaluable_folds": 0,
            }
            continue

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
            stats = {}
            for part in ("train", "validation", "test"):
                for metric_name in ("macro_f1", "accuracy", "auc"):
                    m, sd, n_def = _safe_mean_std([f[part][metric_name] for f in f_list])
                    stats[f"{part}_{metric_name}_mean"] = m
                    stats[f"{part}_{metric_name}_std"] = sd
                    stats[f"{part}_{metric_name}_n"] = n_def
            p_eff_mean = float(np.mean([f["p_effective"] for f in f_list]))
            epv_raw_mean = float(np.mean([f["epv_raw"] for f in f_list]))
            epv_eff_mean, _, _ = _safe_mean_std([f["epv_effective"] for f in f_list])
            def_val_mean, _, _ = _safe_mean_std([f["default_val_macro_f1"] for f in f_list])
            delta_mean, _, _ = _safe_mean_std([f["tuned_minus_default_val_macro_f1"] for f in f_list])
            changed_folds = sum(1 for f in f_list if not f["is_default"])
            param_counts = {}
            for pname, pvals in REG_PARAM_GRIDS[method]["space"].items():
                counts = Counter(json.dumps(f["best_params"][pname], ensure_ascii=False) for f in f_list)
                param_counts[pname] = {json.dumps(v, ensure_ascii=False): int(counts.get(json.dumps(v, ensure_ascii=False), 0)) for v in pvals}

            nz_mean = None
            if method == "Logistic Regression":
                nz_mean = float(np.mean([f["n_nonzero_coef"] for f in f_list]))

            methods_summary[method] = {
                "stats": stats,
                "p_raw_mean": float(np.mean([f["p_raw"] for f in f_list])),
                "p_after_corr_mean": float(np.mean([f["p_after_corr"] for f in f_list])),
                "p_effective_mean": p_eff_mean,
                "epv_raw_mean": epv_raw_mean,
                "epv_effective_mean": epv_eff_mean,
                "n_nonzero_coef_mean": nz_mean,
                "val_minus_test_macro_f1": float(stats["validation_macro_f1_mean"] - stats["test_macro_f1_mean"]),
                "default_val_macro_f1_mean": def_val_mean,
                "tuned_minus_default_val_macro_f1_mean": delta_mean,
                "changed_from_default_folds": changed_folds,
                "n_evaluable_folds": len(f_list),
                "n_grid_candidates": len(expand_grid(method)),
                "pooled_test": pooled_test,
                "param_selection_counts": param_counts,
                "folds": f_list,
            }
            summary_rows.append({
                "window": window,
                "experiment": exp_key,
                "method": method,
                "p_raw_mean": float(np.mean([f["p_raw"] for f in f_list])),
                "p_after_corr_mean": float(np.mean([f["p_after_corr"] for f in f_list])),
                "p_effective_mean": p_eff_mean,
                "epv_raw_mean": epv_raw_mean,
                "epv_effective_mean": epv_eff_mean,
                "n_grid_candidates": len(expand_grid(method)),
                "changed_from_default_folds": changed_folds,
                "train_macro_f1_mean": stats["train_macro_f1_mean"],
                "val_macro_f1_mean": stats["validation_macro_f1_mean"],
                "val_macro_f1_std": stats["validation_macro_f1_std"],
                "test_macro_f1_mean": stats["test_macro_f1_mean"],
                "test_macro_f1_std": stats["test_macro_f1_std"],
                "val_minus_test_macro_f1": float(stats["validation_macro_f1_mean"] - stats["test_macro_f1_mean"]),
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
            "p_raw_per_fold": p_raw_list,
            "p_after_corr_per_fold": p_corr_list,
            "evaluable_folds": len(split["folds"]) - not_eval,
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
        "experiment": "Annotation demo Experiments 1-9 (10-fold dog-grouped 7:2:1, small-sample regularized)",
        "window": window,
        "corr_threshold": CORR_THRESHOLD,
        "software": {
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "xgboost": xgboost.__version__,
        },
        "selection_metric": "validation_macro_f1",
        "tie_break": "val_auc > val_accuracy > smaller_p_effective > default > earlier_grid_index",
        "total_grid_candidates_per_fold": sum(len(expand_grid(m)) for m in METHOD_NAMES),
        "test_data_used_for_tuning": False,
        "param_grids": REG_PARAM_GRIDS,
        "elapsed_sec": round(elapsed, 2),
        "experiments": exp_results,
    }
    (output_dir / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(output_dir / "summary_metrics.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(output_dir / "oof_predictions.csv", index=False)
    print(f"[{window}] done in {elapsed:.1f}s -> {output_dir}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", choices=WINDOW_NAMES, default=list(WINDOW_NAMES))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    all_dogs = set(phase1_dog_ids(args.session_file))
    outcomes = outcomes_for_unsealed_dogs(args.session_file, all_dogs)
    permitted = {key[2] for key in outcomes}
    paths = annotation_paths(args.session_file, args.data_root, permitted, set(outcomes))

    args.output_root.mkdir(parents=True, exist_ok=True)
    split_out = args.output_root / "cv10_split.json"
    if args.split_file and args.split_file.exists():
        split = json.loads(args.split_file.read_text(encoding="utf-8"))
        split_out.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif split_out.exists():
        split = json.loads(split_out.read_text(encoding="utf-8"))
    else:
        split = make_dog_cv10_split(outcomes, n_folds=10, val_dogs_per_fold=5, seed=SPLIT_SEED)
        split_out.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for w in args.windows:
        run_window(w, paths, outcomes, split, args.output_root / f"window_{WINDOW_SUFFIX[w]}", workers=args.workers)


if __name__ == "__main__":
    main()
