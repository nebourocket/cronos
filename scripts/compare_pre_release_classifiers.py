#!/usr/bin/env python3
"""封印済み犬を除き、固定分割の学習・検証データで分類器を比較する。"""
import argparse
import importlib
import importlib.util
import json
import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train_pre_release_annotation_logistic import (
    SEED, eligible_dogs, make_matrix, outcomes_for_unsealed_dogs, phase1_dog_ids,
    training_and_validation_features,
)


def models():
    """設定は検証値を確認する前に固定し、変換器は学習データでのみ fit する。"""
    def logistic():
        return LogisticRegression(C=1.0, max_iter=5000, random_state=SEED)

    candidates = {
        "Logistic regression": make_pipeline(StandardScaler(), logistic()),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "Neural network (MLP)": make_pipeline(StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=3000, random_state=SEED)),
        "Random forest": make_pipeline(
            RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)),
        "PCA + logistic regression": make_pipeline(StandardScaler(),
            PCA(n_components=0.95, svd_solver="full"), logistic()),
        "K-means + logistic regression": make_pipeline(StandardScaler(),
            KMeans(n_clusters=2, n_init=cast(Any, 10), random_state=SEED), logistic()),
    }
    unavailable = []
    if importlib.util.find_spec("xgboost") is None:
        unavailable.append("XGBoost")
    else:
        xgb_classifier = importlib.import_module("xgboost").XGBClassifier
        candidates["XGBoost"] = make_pipeline(
            xgb_classifier(n_estimators=100, random_state=SEED, n_jobs=1, eval_metric="logloss"))
    if importlib.util.find_spec("lightgbm") is None:
        unavailable.append("LightGBM")
    else:
        lgb_classifier = importlib.import_module("lightgbm").LGBMClassifier
        candidates["LightGBM"] = make_pipeline(
            lgb_classifier(n_estimators=100, random_state=SEED, n_jobs=1, verbosity=-1))
    return candidates, unavailable


def metrics(model, x, y):
    """AUC は確率または SVM の決定値を使う。単一クラスでは未定義。"""
    prediction = model.predict(x)
    score = model.decision_function(x) if hasattr(model, "decision_function") else model.predict_proba(x)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, labels=[0, 1], average="macro", zero_division=cast(Any, 0))),
        "auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
    }


def run(session_file, features, split_path, output):
    # 分割は先に固定済みのものだけを使う。Test犬はPhase 1成否の再読も避ける。
    if not split_path.is_file():
        raise FileNotFoundError("The existing sealed split is required")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    assigned = split["train"] + split["validation"] + split["test"]
    if (len(assigned) != len(set(assigned)) or
            any(not split[group] for group in ("train", "validation", "test"))):
        raise ValueError("Saved split must contain distinct dogs in every group")
    if not set(split["test"]).issubset(phase1_dog_ids(session_file)):
        raise ValueError("A sealed test dog is missing from the session workbook")
    eligible_unsealed_dogs = eligible_dogs(session_file, split["test"])
    if set(split["train"] + split["validation"]) != set(eligible_unsealed_dogs):
        raise ValueError("Saved unsealed groups do not match eligible dogs")
    allowed = set(split["train"] + split["validation"])
    outcomes = outcomes_for_unsealed_dogs(session_file, allowed)
    rows = training_and_validation_features(features, allowed)
    x_train, y_train, x_val, y_val = make_matrix(rows, outcomes, split)
    names = [f"{tier}|{label}|{feature}" for (tier, label), feature in x_train.columns]
    x_train.columns = names
    x_val.columns = names
    candidates, unavailable = models()
    result = {"seed": SEED, "test_evaluated": False, "test_data_used": False,
              "train_dogs": len(split["train"]), "validation_dogs": len(split["validation"]),
              "train_trials": len(y_train), "validation_trials": len(y_val),
              "input_features": len(names), "unavailable": unavailable, "models": {}}
    for name, model in candidates.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_train)
        result["models"][name] = {
            "train": metrics(model, x_train, y_train),
            "validation": metrics(model, x_val, y_val),
            "warnings": [str(item.message) for item in caught],
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    output.write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.session_file, args.features, args.split, args.output)


if __name__ == "__main__":
    main()
