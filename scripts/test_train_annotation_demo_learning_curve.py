"""教師なし学習曲線のSilhouette定義域を確認する。"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_annotation_demo_cooccurrence_logistic import (
    _sample_dog_subsets, grouped_learning_curve, silhouette_or_none,
)


class KMeansCurveTest(unittest.TestCase):
    def test_silhouette_returns_none_when_undefined(self):
        self.assertIsNone(silhouette_or_none(np.array([[0.], [1.]]), [0, 1]))
        self.assertIsNone(silhouette_or_none(np.array([[0.], [1.], [2.]]), [0, 0, 0]))
        self.assertIsNotNone(silhouette_or_none(
            np.array([[0.], [0.2], [5.], [5.2]]), [0, 0, 1, 1]))

    def test_unsupervised_subset_selection_does_not_require_outcomes(self):
        indices = np.arange(8)
        groups = np.array([f"dog-{i // 2}" for i in indices])
        dogs = np.array(sorted(set(groups)))
        selected = _sample_dog_subsets(indices, dogs, groups, 2, 1,
                                       np.random.default_rng(5), min_samples=2)
        self.assertEqual(len(selected), 1)
        outcome_filtered = _sample_dog_subsets(
            indices, dogs, groups, 2, 1, np.random.default_rng(5),
            outcomes=pd.Series([0] * 8), min_samples=2)
        self.assertEqual(outcome_filtered, [])

    def test_kmeans_scores_scaled_validation_rows(self):
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        original_transform = StandardScaler.transform
        original_predict = KMeans.predict
        state = {"last_scaled": np.empty(0)}
        predictions = []

        def record_transform(scaler, values, copy=None):
            transformed = original_transform(scaler, values, copy=copy)
            state["last_scaled"] = np.asarray(transformed).copy()
            return transformed

        def record_predict(model, values):
            predictions.append((np.asarray(values).copy(), state["last_scaled"].copy()))
            return original_predict(model, values)

        from train_pre_release_annotation_logistic import FEATURE_CATALOG
        row = next(row for row in FEATURE_CATALOG if row["exp2_base_input"] == "1")
        column = ("base", (row["tier_1"], row["label_1"]), row["measure"])
        x = pd.DataFrame({column: [0., 1., 0., 2., 1., 3., 0., 4., 1., 5.]})
        y = pd.Series([0, 1] * 5)
        groups = np.array([f"dog-{i // 2}" for i in range(10)])
        fast_models = {"Dummy": make_pipeline(StandardScaler(), DummyClassifier())}
        with patch("train_annotation_demo_cooccurrence_logistic.models", return_value=fast_models), \
                patch.object(StandardScaler, "transform", record_transform), patch.object(
                    KMeans, "predict", record_predict):
            grouped_learning_curve(
                x, y, groups, {"base_only": [column], "base_plus_cooccurrence": [column]})

        self.assertTrue(predictions)
        for received, expected_scaled in predictions:
            np.testing.assert_allclose(received, expected_scaled)

    def test_curve_schema_covers_five_methods_two_sets_and_train_only(self):
        from train_pre_release_annotation_logistic import FEATURE_CATALOG
        row = next(row for row in FEATURE_CATALOG if row["exp2_base_input"] == "1")
        column = ("base", (row["tier_1"], row["label_1"]), row["measure"])
        x = pd.DataFrame({column: [0., 1., 0., 2., 1., 3., 0., 4., 1., 5.]})
        y = pd.Series([0, 1] * 5)
        groups = np.array([f"dog-{i // 2}" for i in range(10)])
        methods = {
            "Logistic Regression", "PCA + Logistic Regression", "Linear SVM", "RBF-SVM", "KNN",
            "Random Forest", "Extra Trees", "MLP", "K-means"}
        fast_models = {name: make_pipeline(StandardScaler(), DummyClassifier())
                       for name in methods if name != "K-means"}
        with patch("train_annotation_demo_cooccurrence_logistic.models", return_value=fast_models):
            result = grouped_learning_curve(x, y, groups,
                                           {"base_only": [column], "base_plus_cooccurrence": [column]})
        self.assertIn("Train-only", result["experiment"])
        self.assertFalse(result["cv"]["test_used"])
        self.assertEqual(result["cv"]["train_dogs"], 5)
        self.assertEqual(set(result["method_curves"]), methods)
        for method in methods:
            self.assertEqual(set(result["method_curves"][method]),
                             {"base_only", "base_plus_cooccurrence"})
            rows = result["method_curves"][method]["base_only"]
            expected_metric = "silhouette" if method == "K-means" else "macro_f1"
            self.assertTrue(all(row["metric"] == expected_metric for row in rows))
            self.assertTrue(all(row["n_cv_valid"] <= row["n_fits"] for row in rows))


if __name__ == "__main__":
    unittest.main()
