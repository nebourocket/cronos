#!/usr/bin/env python3
"""人間のデモンストレーション区間の7統計量を使い、固定犬分割で8分類器を比較する。

分類器は Logistic Regression、PCA + Logistic Regression、Linear SVM、RBF-SVM、KNN、Random Forest、Extra Trees、MLP、LightGBM、XGBoost。K-means はラベルを
学習に使わない独立クラスタリングとして扱い、分類指標は算出しない。全ての
StandardScaler は各 fit 呼び出しの学習データだけで適合し、検証に再利用する。
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import lightgbm
import sklearn
import xgboost
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, f1_score,
                             roc_auc_score, silhouette_score)
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from pre_release_model_states import classifier_state, kmeans_state, model_hyperparameters

from train_pre_release_annotation_logistic import (
    SEED, eligible_dogs, make_matrix, outcomes_for_unsealed_dogs, phase1_dog_ids,
    training_and_validation_features,
)


class RecordingMLPClassifier(MLPClassifier):
    """初期重みを保持し、学習後の値と比較できるMLP。"""

    def _initialize(self, y, layer_units, dtype):
        super()._initialize(y, layer_units, dtype)
        self.initial_coefs_ = [weights.copy() for weights in self.coefs_]
        self.initial_intercepts_ = [bias.copy() for bias in self.intercepts_]


def models():
    """比較条件をそろえた8分類器を固定設定で返す。"""
    def scaler():
        return StandardScaler(with_mean=True, with_std=True)

    def logistic():
        return LogisticRegression(C=1.0, solver="lbfgs", tol=1e-4,
                                  max_iter=5000, random_state=SEED)

    return {
        "Logistic Regression": make_pipeline(scaler(), logistic()),
        "PCA + Logistic Regression": make_pipeline(
            scaler(), PCA(n_components=0.95, svd_solver="full", whiten=False), logistic()),
        "Linear SVM": make_pipeline(
            scaler(), LinearSVC(C=1.0, loss="squared_hinge", max_iter=5000, random_state=SEED)),
        "RBF-SVM": make_pipeline(scaler(), SVC(kernel="rbf", C=1.0, gamma="scale")),
        "KNN": make_pipeline(scaler(), KNeighborsClassifier(n_neighbors=5,
                                                              weights="uniform", p=2)),
        "Random Forest": make_pipeline(scaler(), RandomForestClassifier(
            n_estimators=100, criterion="gini", max_features="sqrt", max_depth=None,
            min_samples_split=2, min_samples_leaf=1, bootstrap=True, class_weight=None,
            random_state=SEED, n_jobs=1)),
        "Extra Trees": make_pipeline(scaler(), ExtraTreesClassifier(
            n_estimators=100, criterion="gini", max_features="sqrt", max_depth=None,
            min_samples_split=2, min_samples_leaf=1, bootstrap=False, class_weight=None,
            random_state=SEED, n_jobs=1)),
        "MLP": make_pipeline(scaler(), RecordingMLPClassifier(
            hidden_layer_sizes=(32,), activation="relu", solver="adam", alpha=1e-4,
            learning_rate_init=1e-3, max_iter=5000, tol=1e-4,
            early_stopping=False, random_state=SEED)),
        # 少数犬のTrainに合わせ、葉の最小標本数を5とし、木は浅く・本数は200に固定する。
        "LightGBM": make_pipeline(scaler(), lightgbm.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=15, max_depth=-1,
            min_child_samples=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, class_weight=None, random_state=SEED, n_jobs=1, verbose=-1)),
        "XGBoost": make_pipeline(scaler(), xgboost.XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=3, min_child_weight=1,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
            eval_metric="logloss", random_state=SEED, n_jobs=1)),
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
    result = {"seed": SEED, "software": {"scikit_learn": sklearn.__version__, "lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__},
              "test_evaluated": False, "test_data_used": False,
              "train_dogs": len(split["train"]), "validation_dogs": len(split["validation"]),
              "test_dogs": len(split["test"]),
              "train_trials": len(y_train), "validation_trials": len(y_val),
              "train_class_counts": {str(label): int(np.sum(y_train.to_numpy() == label)) for label in (0, 1)},
              "validation_class_counts": {str(label): int(np.sum(y_val.to_numpy() == label)) for label in (0, 1)},
              "input_features": len(names), "input_feature_ids": names, "methods": {}}
    candidates = models()
    result["fitted_state"] = {}
    for name, model in candidates.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_train)
        result["methods"][name] = {
            "hyperparameters": model_hyperparameters(model),
            "train": metrics(model, x_train, y_train),
            "validation": metrics(model, x_val, y_val),
            "warnings": [str(item.message) for item in caught],
        }
        result["fitted_state"][name] = classifier_state(
            name, model, names, convergence_warning_count=len(caught))
    kmeans = make_pipeline(StandardScaler(with_mean=True, with_std=True),
                           KMeans(n_clusters=2, init="k-means++", n_init=10,
                                  max_iter=300, tol=1e-4, random_state=SEED,
                                  algorithm="lloyd"))
    kmeans.fit(x_train)
    result["methods"]["K-means"] = {
        "hyperparameters": model_hyperparameters(kmeans),
        "validation": clustering_metrics(kmeans, x_val, y_val.to_numpy()),
        "interpretation": "Unsupervised clusters; outcome composition is descriptive, not predictive.",
    }
    result["fitted_state"]["K-means"] = kmeans_state(kmeans, names, x_train)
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
