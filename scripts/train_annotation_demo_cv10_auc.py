#!/usr/bin/env python3
"""犬単位 10-fold (7:2:1) ＋ Validation ROC AUC によるハイパーパラメータ探索。

既存の 10-fold 分割・10 手法の探索グリッドに，アンサンブル学習（4 モデルのソフト投票）を
追加した全 11 手法について，ハイパーパラメータの選択指標を Validation Macro F1 から
Validation ROC AUC に変更して実験 1〜9 と実験 10 を実行する。
実験 10 は，実験 1〜9 で求めた全特徴量を結合した入力（列名の重複は除去）である。

対象は --trial-set で選ぶ:
  - phase1_failed（従来）: 試行 1 失敗セッションの Phase 2・3（25 頭・72 試行，成功 16・失敗 56）
  - all_annotated: 試行 1 の成否に関係なく PHASE2・3（アノテーション済みの全試行。2026-12-26 に試行 1 成功セッションのアノテーションを追加）
各 fold の Train のみで変動列選択・StandardScaler・モデル適合を行い，Validation の
ROC AUC を最大化するハイパーパラメータを選択する（同点時は Macro F1 → Accuracy →
既定値 → グリッドの先頭）。最良設定の同一モデルで Train / Validation / Test を評価し，
10 fold の平均・標準偏差，全試行の pooled OOF Test 指標，探索履歴を保存する。

追加手法:
  - Ensemble: RQ1 で定義済みの 4 モデル（L2 Logistic Regression, RBF-SVM,
    Random Forest, Extra Trees）のソフト投票。メンバ 4 モデルの HP
    （LR: C×class_weight，SVM: C×gamma，RF/ET: n_estimators×min_samples_leaf）の
    フル積 768 候補/fold を Validation ROC AUC で探索する。
    max_iter・SVM の class_weight/probability・RF/ET の class_weight は固定。

実行例:
  conda run -n gpu python scripts/train_annotation_demo_cv10_auc.py \\
    --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \\
    --data-root /mnt/c/cronos_data_edit \\
    --split-file data/others/annotation_experiments_cv10_tuned_v2/cv10_split.json \\
    --output-root data/others/annotation_experiments_cv10_auc \\
    --windows 1-1 1-2 1-3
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

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, confusion_matrix, f1_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from annotation_windows import WINDOW_NAMES
from compare_pre_release_classifiers import metrics
from train_annotation_demo_cooccurrence_logistic import (
    SEED, annotation_paths, silhouette_or_none,
)
from train_annotation_demo_cv10_tuned import (
    EXPERIMENT_KEYS,
    SPLIT_SEED,
    WINDOW_SUFFIX,
    PARAM_GRIDS as BASE_PARAM_GRIDS,
    _safe_mean_std,
    _score_model_output,
    build_pipeline as build_base_pipeline,
    extract_all_matrices,
    make_dog_cv10_split,
)
from train_pre_release_annotation_logistic import (
    outcomes_for_unsealed_dogs,
    phase1_dog_ids,
    read_rows,
)


def outcomes_for_trial_set(session_file: Path, permitted: set[str],
                           trial_set: str) -> dict[tuple[str, str, str], int]:
    """試行セットを選んで Phase 2・3 の成否を返す。

    - "phase1_failed": 従来どおり、試行 1 が失敗したセッションの試行 2・3 のみ（72 試行）
    - "all_annotated": 試行 1 の成否に関係なく、セッション表の PHASE2・PHASE3 行を
      すべて含める（2026-12-26 に試行 1 成功セッションのアノテーションが追加されたため）。
      成否セルが 0/1 以外の行はエラーにする。
    """
    if trial_set == "phase1_failed":
        return outcomes_for_unsealed_dogs(session_file, permitted)
    if trial_set != "all_annotated":
        raise ValueError(f"Unknown trial set: {trial_set}")
    workbook, header, rows = read_rows(session_file)
    outcomes: dict[tuple[str, str, str], int] = {}
    try:
        for row in rows:
            dog = row[header["DOG_NAME"]].value
            if dog not in permitted:
                continue  # テスト犬の成否セルは参照しない
            folder = str(row[header["FOLDER_PATH"]].value)
            phase = folder.rstrip("/").rsplit("/", 1)[-1]
            if phase not in ("PHASE2", "PHASE3"):
                continue
            outcome = row[header["RESULT"]].value
            if outcome not in (0, 1):
                raise ValueError("Missing or invalid outcome in training/validation")
            key = (str(row[header["SESSION_ID"]].value), phase, dog)
            if key in outcomes:
                raise ValueError("Duplicate session and phase")
            outcomes[key] = 1 if outcome == 1 else 0
    finally:
        workbook.close()
    return outcomes

# 既存 10 手法はそのまま引き継ぎ，アンサンブル学習を加える。
# Ensemble は 4 メンバの HP をフル積（768 候補/fold）で探索する。
ENSEMBLE_SPACE = {
    "lr__C": [0.01, 0.05, 0.1, 1.0],
    "lr__class_weight": [None, "balanced"],
    "svm__C": [0.1, 1.0, 10.0],
    "svm__gamma": ["scale", 0.01],
    "rf__n_estimators": [100, 500],
    "rf__min_samples_leaf": [1, 2],
    "et__n_estimators": [100, 500],
    "et__min_samples_leaf": [1, 2],
}
ENSEMBLE_DEFAULT = {
    "lr__C": 0.05,
    "lr__class_weight": "balanced",
    "svm__C": 1.0,
    "svm__gamma": "scale",
    "rf__n_estimators": 500,
    "rf__min_samples_leaf": 2,
    "et__n_estimators": 500,
    "et__min_samples_leaf": 2,
}
PARAM_GRIDS: dict[str, dict] = {
    **BASE_PARAM_GRIDS,
    "Ensemble": {"default": dict(ENSEMBLE_DEFAULT), "space": dict(ENSEMBLE_SPACE)},
}
METHOD_NAMES = list(PARAM_GRIDS.keys())

ENSEMBLE_DEFINITION = {
    "description": "RQ1 と同じ 4 モデルのソフト投票。メンバ 4 モデルの HP をフル積 768 候補/fold で探索する"
                   "（StandardScaler は Train fold のみで fit）",
    "members": {
        "Logistic Regression": {"C": 0.05, "class_weight": "balanced", "max_iter": 5000},
        "RBF-SVM": {"C": 1.0, "gamma": "scale", "class_weight": "balanced", "probability": True},
        "Random Forest": {"n_estimators": 500, "class_weight": "balanced_subsample", "min_samples_leaf": 2},
        "Extra Trees": {"n_estimators": 500, "class_weight": "balanced_subsample", "min_samples_leaf": 2},
    },
    "voting": "soft",
    "search_space": {
        "Logistic Regression": {"C": [0.01, 0.05, 0.1, 1.0], "class_weight": [None, "balanced"]},
        "RBF-SVM": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.01]},
        "Random Forest": {"n_estimators": [100, 500], "min_samples_leaf": [1, 2]},
        "Extra Trees": {"n_estimators": [100, 500], "min_samples_leaf": [1, 2]},
    },
    "search_space_note": "メンバ HP のフル積 8×6×4×4 = 768 候補/fold。max_iter・class_weight(SVM/RF/ET)・probability は固定",
}


def expand_grid(method: str) -> list[dict]:
    """PARAM_GRIDS[method]['space'] を直積展開し、default が必ず含まれることを検査する。"""
    spec = PARAM_GRIDS[method]
    keys = list(spec["space"].keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(spec["space"][k] for k in keys))]
    if spec["default"] not in combos:
        raise ValueError(f"Default config missing from grid for {method}: {spec['default']}")
    return combos


def _build_ensemble_pipeline(params: dict):
    """RQ1 の 4 モデル（soft voting）を StandardScaler 付きで構築する。HP はメンバごとに渡す。"""
    lr = LogisticRegression(
        C=params["lr__C"], class_weight=params["lr__class_weight"],
        max_iter=5000, random_state=SEED)
    svc = SVC(
        C=params["svm__C"], kernel="rbf", gamma=params["svm__gamma"],
        class_weight="balanced", probability=True, random_state=SEED)
    rf = RandomForestClassifier(
        params["rf__n_estimators"], class_weight="balanced_subsample",
        min_samples_leaf=params["rf__min_samples_leaf"], n_jobs=1, random_state=SEED)
    et = ExtraTreesClassifier(
        params["et__n_estimators"], class_weight="balanced_subsample",
        min_samples_leaf=params["et__min_samples_leaf"], n_jobs=1, random_state=SEED)
    voting = VotingClassifier(
        [("lr", lr), ("svm", svc), ("rf", rf), ("et", et)], voting="soft")
    return make_pipeline(StandardScaler(with_mean=True, with_std=True), voting)


def build_pipeline(method: str, params: dict):
    """指定手法とパラメータでモデルを構築する。"""
    if method in BASE_PARAM_GRIDS:
        return build_base_pipeline(method, params)
    if method == "Ensemble":
        return _build_ensemble_pipeline(params)
    raise ValueError(f"Unknown method: {method}")


def select_best_candidate_auc(candidates: list[dict]) -> dict:
    """Validation ROC AUC を最大化。同点時は Macro F1 → Accuracy → 既定値 → 先頭順。"""
    def key_fn(item: dict):
        auc = -1.0 if item["val_auc"] is None or not np.isfinite(item["val_auc"]) else float(item["val_auc"])
        f1 = -1.0 if item["val_macro_f1"] is None or not np.isfinite(item["val_macro_f1"]) else float(item["val_macro_f1"])
        acc = -1.0 if item["val_accuracy"] is None or not np.isfinite(item["val_accuracy"]) else float(item["val_accuracy"])
        return (
            round(auc, 12),
            round(f1, 12),
            round(acc, 12),
            1 if item["is_default"] else 0,
            -int(item["grid_index"]),
        )
    return max(candidates, key=key_fn)


def _fit_model(model, method: str, x_tr, y_tr):
    return model.fit(x_tr, y_tr)


def _run_single_fold(args_tuple):
    """1 fold 分の全手法グリッド探索と K-means 記述評価を実行する（並列ワーカー用）。"""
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
        best_model = None
        best_entry = None
        default_entry = None
        for idx, params in enumerate(grid):
            is_def = (params == default_params)
            model = build_pipeline(method, params)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                _fit_model(model, method, x_tr, y_tr)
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
            if is_def:
                default_entry = entry
            if best_entry is None or select_best_candidate_auc([best_entry, entry]) is entry:
                best_entry = entry
                best_model = model

        best = best_entry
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
            "default_val_auc": default_entry["val_auc"] if default_entry else None,
            "tuned_minus_default_val_auc": (
                float(best["val_auc"] - default_entry["val_auc"])
                if default_entry and best["val_auc"] is not None and default_entry["val_auc"] is not None
                else None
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


def append_union_experiment(matrices: dict[str, pd.DataFrame]) -> None:
    """実験 10: 実験 1〜9 の全特徴量を結合した行列を matrices に追加する（破壊的）。

    列名が重複する場合は最初（実験 1 側）を優先して 1 列にまとめる。
    """
    keys = [k for k in EXPERIMENT_KEYS if k in matrices]
    combined = pd.concat([matrices[k] for k in keys], axis=1)
    matrices["10"] = combined.loc[:, ~combined.columns.duplicated()]


def run_window(window: str, paths: dict, outcomes: dict, split: dict, output_dir: Path,
               workers: int = 10) -> dict:
    """1 つの窓について全 11 特徴量セット（実験 1〜9＋結合の 10）× 11 手法 × 10 fold の探索と評価を実行する。"""
    t0 = time.time()
    matrices = extract_all_matrices(paths, outcomes, window)
    append_union_experiment(matrices)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_all = pd.Series([outcomes[k] for k in sorted(paths.keys())],
                      index=pd.MultiIndex.from_tuples(sorted(paths.keys()), names=("session", "phase", "dog")),
                      dtype=int)

    exp_results = {}
    summary_rows = []
    hp_rows = []
    oof_rows = []

    for exp_key in list(EXPERIMENT_KEYS) + ["10"]:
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
            grid = expand_grid(method)
            cand_summary = []
            for idx, params in enumerate(grid):
                val_f1s = [f["candidates"][idx]["val_macro_f1"] for f in f_list]
                tr_f1s = [f["candidates"][idx]["train_macro_f1"] for f in f_list]
                val_aucs = [f["candidates"][idx]["val_auc"] for f in f_list]
                tr_aucs = [f["candidates"][idx]["train_auc"] for f in f_list]
                v_mean, v_std, _ = _safe_mean_std(val_f1s)
                t_mean, _, _ = _safe_mean_std(tr_f1s)
                a_mean, a_std, a_n = _safe_mean_std(val_aucs)
                ta_mean, _, _ = _safe_mean_std(tr_aucs)
                cand_summary.append({
                    "params": params,
                    "is_default": (params == PARAM_GRIDS[method]["default"]),
                    "n_selected": sum(1 for f in f_list if f["best_params"] == params),
                    "train_macro_f1_mean": t_mean,
                    "val_macro_f1_mean": v_mean,
                    "val_macro_f1_std": v_std,
                    "val_auc_mean": a_mean,
                    "val_auc_std": a_std,
                    "val_auc_n": a_n,
                    "train_auc_mean": ta_mean,
                })

            param_counts = {}
            for pname, pvals in PARAM_GRIDS[method]["space"].items():
                counts = Counter(
                    json.dumps(f["best_params"][pname], ensure_ascii=False) for f in f_list)
                param_counts[pname] = {
                    json.dumps(v, ensure_ascii=False): int(counts.get(json.dumps(v, ensure_ascii=False), 0))
                    for v in pvals
                }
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

            def_f1_mean, def_f1_std, _ = _safe_mean_std([f["default_val_macro_f1"] for f in f_list])
            delta_f1_mean, delta_f1_std, _ = _safe_mean_std(
                [f["tuned_minus_default_val_macro_f1"] for f in f_list])
            def_auc_mean, def_auc_std, _ = _safe_mean_std([f["default_val_auc"] for f in f_list])
            delta_auc_mean, delta_auc_std, _ = _safe_mean_std(
                [f["tuned_minus_default_val_auc"] for f in f_list])
            changed_folds = sum(1 for f in f_list if not f["is_default"])

            compact_folds = [
                {k: v for k, v in f.items() if k != "candidates"} for f in f_list
            ]
            methods_summary[method] = {
                "stats": stats,
                "default_val_macro_f1_mean": def_f1_mean,
                "default_val_macro_f1_std": def_f1_std,
                "tuned_minus_default_val_macro_f1_mean": delta_f1_mean,
                "tuned_minus_default_val_macro_f1_std": delta_f1_std,
                "default_val_auc_mean": def_auc_mean,
                "default_val_auc_std": def_auc_std,
                "tuned_minus_default_val_auc_mean": delta_auc_mean,
                "tuned_minus_default_val_auc_std": delta_auc_std,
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
                "default_val_macro_f1_mean": def_f1_mean,
                "tuned_minus_default_val_macro_f1_mean": delta_f1_mean,
                "default_val_auc_mean": def_auc_mean,
                "tuned_minus_default_val_auc_mean": delta_auc_mean,
                "train_macro_f1_mean": stats["train_macro_f1_mean"],
                "train_macro_f1_std": stats["train_macro_f1_std"],
                "train_accuracy_mean": stats["train_accuracy_mean"],
                "train_auc_mean": stats["train_auc_mean"],
                "val_macro_f1_mean": stats["validation_macro_f1_mean"],
                "val_macro_f1_std": stats["validation_macro_f1_std"],
                "val_accuracy_mean": stats["validation_accuracy_mean"],
                "val_auc_mean": stats["validation_auc_mean"],
                "val_auc_std": stats["validation_auc_std"],
                "test_macro_f1_mean": stats["test_macro_f1_mean"],
                "test_macro_f1_std": stats["test_macro_f1_std"],
                "test_accuracy_mean": stats["test_accuracy_mean"],
                "test_auc_mean": stats["test_auc_mean"],
                "test_auc_std": stats["test_auc_std"],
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
        "experiment": (
            "Annotation demo Experiments 1-9 (10-fold dog-grouped 7:2:1, "
            "Validation AUC tuning, 11 methods incl. ensemble)"),
        "window": window,
        "software": {
            "scikit_learn": sklearn.__version__,
        },
        "selection_metric": "validation_auc",
        "tie_break": "val_macro_f1 > val_accuracy > default > earlier_grid_index",
        "scaling": "StandardScaler (and PCA) fit on Train fold only; applied unchanged to Validation and Test",
        "test_data_used_for_tuning": False,
        "param_grids": PARAM_GRIDS,
        "ensemble_definition": ENSEMBLE_DEFINITION,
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
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", choices=WINDOW_NAMES, default=list(WINDOW_NAMES))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--trial-set", default="phase1_failed",
                        choices=["phase1_failed", "all_annotated"],
                        help="phase1_failed: 試行 1 失敗セッションの試行 2・3 のみ（従来の 72 試行）。"
                             "all_annotated: 試行 1 の成否に関係なく PHASE2・3 をすべて含む")
    args = parser.parse_args()

    all_dogs = set(phase1_dog_ids(args.session_file))
    outcomes = outcomes_for_trial_set(args.session_file, all_dogs, args.trial_set)
    permitted = {key[2] for key in outcomes}
    paths = annotation_paths(args.session_file, args.data_root, permitted, set(outcomes))
    # アノテーション CSV が無い試行は除外して通知する（1 行だけ欠けている場合でも残りで回せるように）
    missing = [key for key in sorted(paths)
               if not paths[key].exists()]
    for key in missing:
        print(f"[skip] annotation.csv が無いため除外: {key}")
        outcomes.pop(key)
        paths.pop(key)
    permitted = {key[2] for key in outcomes}  # 欠損除外後の犬集合を作り直す
    n_succ = sum(1 for v in outcomes.values() if v == 1)
    print(f"[trials] trial_set={args.trial_set}: {len(outcomes)} 試行（成功 {n_succ}・失敗 {len(outcomes) - n_succ}），"
          f"犬 {len(permitted)} 頭")

    args.output_root.mkdir(parents=True, exist_ok=True)
    split_path = args.output_root / "cv10_split.json"
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
    elif args.split_file is not None:
        split = json.loads(args.split_file.read_text(encoding="utf-8"))
        split_path.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        split = make_dog_cv10_split(outcomes, n_folds=10, val_dogs_per_fold=5, seed=SPLIT_SEED)
        split_path.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 対象犬が変わっていたら停止
    split_dogs = sorted(d for f in split["folds"] for d in f["test_dogs"])
    if split_dogs != sorted(permitted):
        raise ValueError("Saved cv10_split.json dogs do not match current eligible dogs")

    for w in args.windows:
        out_dir = args.output_root / f"window_{WINDOW_SUFFIX[w]}"
        run_window(w, paths, outcomes, split, out_dir, workers=args.workers)


if __name__ == "__main__":
    main()
