#!/usr/bin/env python3
"""人間のデモンストレーション区間の7統計量を使い、固定犬分割で5手法を比較する。

分類器は Logistic Regression、Linear SVM、RBF-SVM、KNN。K-means はラベルを
学習に使わない独立クラスタリングとして扱い、分類指標は算出しない。全ての
StandardScaler は各 fit 呼び出しの学習データだけで適合し、検証に再利用する。
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, f1_score,
                             roc_auc_score, silhouette_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from train_pre_release_annotation_logistic import (
    SEED, eligible_dogs, make_matrix, outcomes_for_unsealed_dogs, phase1_dog_ids,
    training_and_validation_features,
)


def models():
    """要求された4分類器を明示的な固定設定で返す。"""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", tol=1e-4,
                                                   max_iter=5000, random_state=SEED)),
        "Linear SVM": make_pipeline(
            StandardScaler(), LinearSVC(C=1.0, loss="squared_hinge", max_iter=5000, random_state=SEED)),
        "RBF-SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale")),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5,
                                                                      weights="uniform", p=2)),
    }


def metrics(model, x, y):
    """分類器用の指標。AUC はスコア、単一クラス時は未定義とする。"""
    prediction = model.predict(x)
    score = model.decision_function(x) if hasattr(model, "decision_function") else model.predict_proba(x)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, labels=[0, 1], average="macro", zero_division=0)),
        "auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
    }


def clustering_metrics(model, x, outcomes):
    """K-means の適合空間でクラスタ品質と検証結果との記述的構成を返す。"""
    metric_x = model[:-1].transform(x) if hasattr(model, "steps") else x
    clusters = model.predict(x)
    composition = {}
    for cluster in sorted(np.unique(clusters)):
        members = np.flatnonzero(clusters == cluster)
        outcome_counts = {str(value): int(np.sum(outcomes[members] == value)) for value in (0, 1)}
        composition[str(int(cluster))] = {
            "n": int(len(members)), "outcome_counts": outcome_counts,
            "outcome_proportions": {key: count / len(members)
                                     for key, count in outcome_counts.items()},
        }
    return {
        "silhouette": float(silhouette_score(metric_x, clusters)) if len(np.unique(clusters)) > 1 else None,
        "adjusted_rand_index_vs_outcomes": float(adjusted_rand_score(outcomes, clusters)),
        "cluster_outcome_composition": composition,
    }


def run(session_file, features, split_path, output):
    """既存の犬分割を維持し、Test 犬に触れず Train/Validation を比較する。"""
    if not split_path.is_file():
        raise FileNotFoundError("The existing sealed split is required")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    assigned = split["train"] + split["validation"] + split["test"]
    if (len(assigned) != len(set(assigned)) or
            [len(split[group]) for group in ("train", "validation", "test")] != [17, 5, 3]):
        raise ValueError("Saved split must contain disjoint 17/5/3 dog groups")
    if not set(split["test"]).issubset(phase1_dog_ids(session_file)):
        raise ValueError("A sealed test dog is missing from the session workbook")
    eligible = eligible_dogs(session_file, split["test"])
    if set(split["train"] + split["validation"]) != set(eligible):
        raise ValueError("Saved unsealed groups do not match eligible dogs")
    allowed = set(split["train"] + split["validation"])
    outcomes = outcomes_for_unsealed_dogs(session_file, allowed)
    rows = training_and_validation_features(features, allowed)
    x_train, y_train, x_val, y_val = make_matrix(rows, outcomes, split)
    names = [f"{tier}|{label}|{feature}" for (tier, label), feature in x_train.columns]
    x_train.columns = names
    x_val.columns = names
    result = {"seed": SEED, "test_evaluated": False, "test_data_used": False,
              "train_dogs": len(split["train"]), "validation_dogs": len(split["validation"]),
              "test_dogs": len(split["test"]),
              "train_trials": len(y_train), "validation_trials": len(y_val),
              "train_class_counts": {str(label): int(np.sum(y_train.to_numpy() == label)) for label in (0, 1)},
              "validation_class_counts": {str(label): int(np.sum(y_val.to_numpy() == label)) for label in (0, 1)},
              "input_features": len(names), "methods": {}}
    candidates = models()
    for name, model in candidates.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_train)
        result["methods"][name] = {
            "train": metrics(model, x_train, y_train),
            "validation": metrics(model, x_val, y_val),
            "warnings": [str(item.message) for item in caught],
        }
    kmeans = make_pipeline(StandardScaler(), KMeans(n_clusters=2, n_init=10, random_state=SEED))
    kmeans.fit(x_train)
    result["methods"]["K-means"] = {
        "validation": clustering_metrics(kmeans, x_val, y_val.to_numpy()),
        "interpretation": "Unsupervised clusters; outcome composition is descriptive, not predictive.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    output.write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.session_file, args.features, args.split, args.output)


if __name__ == "__main__":
    main()
