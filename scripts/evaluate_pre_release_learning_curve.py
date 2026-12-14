#!/usr/bin/env python3
"""固定Experiment 1の8分類器の犬単位Train内学習曲線を計算する。

実行例:
 conda run -n gpu python scripts/evaluate_pre_release_learning_curve.py \\
   --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \\
   --features data/others/pre_release_annotation_features/summary.csv \\
   --split data/others/pre_release_annotation_logistic_17_5_3/sealed_split.json \\
   --output data/others/pre_release_annotation_logistic_17_5_3/learning_curve.json
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from compare_pre_release_classifiers import models  # noqa: E402
from train_pre_release_annotation_logistic import (  # noqa: E402
    make_matrix,
    outcomes_for_unsealed_dogs,
    training_and_validation_features,
)

SEED = 20261211
FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def run(session_file, feature_file, split_file, output):
    split = json.loads(split_file.read_text(encoding="utf-8"))
    train_dogs = set(split["train"])
    if len(train_dogs) != 17:
        raise ValueError("Experiment 1 learning curves require the fixed 17 Train dogs")
    outcomes = outcomes_for_unsealed_dogs(session_file, train_dogs)
    rows = training_and_validation_features(feature_file, train_dogs)
    if {key[2] for key in outcomes} != train_dogs or set(rows) != set(outcomes):
        raise ValueError("Observed dogs/trials do not match the fixed Train split")

    keys = sorted(outcomes)
    y_all = np.asarray([outcomes[key] for key in keys], dtype=int)
    groups = np.asarray([key[2] for key in keys])
    candidates = models()
    rng = np.random.default_rng(SEED)
    records = {name: {fraction: [] for fraction in FRACTIONS} for name in candidates}
    records["K-means"] = {fraction: [] for fraction in FRACTIONS}
    n_splits, subsamples = 5, 5

    for fold_train, fold_validation in GroupKFold(n_splits=n_splits).split(keys, y_all, groups):
        fold_train_dogs = np.asarray(sorted(set(groups[fold_train])))
        validation_dogs = set(groups[fold_validation])
        for fraction in FRACTIONS:
            n_dogs = min(len(fold_train_dogs), max(2, round(len(fold_train_dogs) * fraction)))
            wanted = 1 if fraction == 1.0 else subsamples
            selected_sets, seen = [], set()
            for _ in range(200):
                chosen = tuple(sorted(rng.permutation(fold_train_dogs)[:n_dogs]))
                if chosen in seen:
                    continue
                seen.add(chosen)
                fit_indices = [index for index in fold_train if groups[index] in chosen]
                if len(set(y_all[fit_indices])) == 2:
                    selected_sets.append((chosen, fit_indices))
                if len(selected_sets) == wanted:
                    break

            for chosen, fit_indices in selected_sets:
                inner_split = {"train": set(chosen), "validation": validation_dogs}
                allowed_keys = [keys[index] for index in fold_train if groups[index] in chosen]
                allowed_keys += [keys[index] for index in fold_validation]
                subset_rows = {key: rows[key] for key in allowed_keys}
                subset_outcomes = {key: outcomes[key] for key in allowed_keys}
                x_fit, y_fit, x_val, y_val = make_matrix(subset_rows, subset_outcomes, inner_split)
                names = [f"{tier}|{label}|{feature}" for (tier, label), feature in x_fit.columns]
                x_fit.columns, x_val.columns = names, names
                for name, prototype in candidates.items():
                    model = clone(prototype)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ConvergenceWarning)
                        model.fit(x_fit, y_fit)
                    train_score = f1_score(y_fit, model.predict(x_fit), labels=[0, 1], average="macro", zero_division=0)
                    validation_score = f1_score(y_val, model.predict(x_val), labels=[0, 1], average="macro", zero_division=0)
                    estimator = model.steps[-1][1]
                    iterations = int(np.asarray(estimator.n_iter_).max()) if hasattr(estimator, "n_iter_") else None
                    records[name][fraction].append(
                        (train_score, validation_score, len(chosen), x_fit.shape[1], len(caught), iterations))
                # Experiment 1 の独立K-means曲線は成否をfitに渡さない。
                scaler = StandardScaler().fit(x_fit)
                train_x, validation_x = scaler.transform(x_fit), scaler.transform(x_val)
                km = KMeans(n_clusters=2, init="k-means++", n_init=10, max_iter=300,
                            tol=1e-4, random_state=SEED, algorithm="lloyd").fit(train_x)
                labels = km.predict(validation_x)
                score = (float(silhouette_score(validation_x, labels))
                         if 1 < len(np.unique(labels)) < len(labels) else None)
                records["K-means"][fraction].append((score, len(chosen), x_fit.shape[1]))

    result = {
        "experiment": "experiment_1_train_only_grouped_learning_curve",
        "split": {"train_dogs": len(train_dogs), "validation_used": False, "test_used": False},
        "cv_splits": n_splits, "subsamples_per_partial_fold": subsamples,
        "metric": "macro_f1", "feature_count": "Re-selected within each sampled training subset",
        "curves": {},
    }
    for name, fractions in records.items():
        result["curves"][name] = []
        for fraction, values in fractions.items():
            if name == "K-means":
                scores = [value[0] for value in values if value[0] is not None]
                result["curves"][name].append({
                    "fraction": fraction, "train_dogs_mean": float(np.mean([v[1] for v in values])),
                    "features_mean": float(np.mean([v[2] for v in values])),
                    "silhouette_mean": float(np.mean(scores)) if scores else None,
                    "silhouette_std": float(np.std(scores)) if scores else None,
                    "n_valid": len(scores), "n_fits": len(values),
                })
            else:
                array = np.asarray(values, dtype=float)
                result["curves"][name].append({"fraction": fraction,
                    "train_dogs_mean": float(array[:, 2].mean()), "features_mean": float(array[:, 3].mean()),
                    "train_macro_f1_mean": float(array[:, 0].mean()), "train_macro_f1_std": float(array[:, 0].std(ddof=0)),
                    "cv_macro_f1_mean": float(array[:, 1].mean()), "cv_macro_f1_std": float(array[:, 1].std(ddof=0)),
                    "n_fits": int(len(array)),
                    "convergence_warning_count": int(array[:, 4].sum()),
                    "n_iter_mean": float(np.mean(array[:, 5])) if np.isfinite(array[:, 5]).any() else None})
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
