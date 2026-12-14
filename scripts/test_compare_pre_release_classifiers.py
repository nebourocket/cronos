"""要求された分類器、Train-only scaling、独立 K-means 指標を確認する。"""
import unittest
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_pre_release_classifiers import clustering_metrics, metrics, models, run


class ComparisonTest(unittest.TestCase):
    def test_requested_models_and_fixed_steps(self):
        candidates = models()
        self.assertEqual(set(candidates), {"Logistic Regression", "Linear SVM", "RBF-SVM", "KNN"})
        for model in candidates.values():
            self.assertIn("standardscaler", model.named_steps)
        self.assertEqual(candidates["Linear SVM"].named_steps["linearsvc"].C, 1.0)
        self.assertEqual(candidates["Linear SVM"].named_steps["linearsvc"].loss, "squared_hinge")
        self.assertEqual(candidates["RBF-SVM"].named_steps["svc"].kernel, "rbf")
        self.assertEqual(candidates["KNN"].named_steps["kneighborsclassifier"].n_neighbors, 5)

    def test_scaler_is_fit_on_training_rows_only(self):
        x_train = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
        x_validation = np.array([[100.0, 101.0]])
        model = models()["Logistic Regression"]
        model.fit(x_train, [0, 0, 1])
        scaler = model.named_steps["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, x_train.mean(axis=0))
        self.assertFalse(np.allclose(scaler.mean_, np.vstack([x_train, x_validation]).mean(axis=0)))
        self.assertEqual(model.predict(x_validation).shape, (1,))

    def test_kmeans_is_standalone_and_has_no_macro_f1(self):
        candidates = models()
        self.assertNotIn("K-means", candidates)
        x = np.array([[0, 0], [0, 1], [1, 0], [9, 9], [9, 10], [10, 9]], dtype=float)
        y = np.array([0, 0, 0, 1, 1, 1])
        model = KMeans(n_clusters=2, n_init=10, random_state=1).fit(x)
        summary = clustering_metrics(model, x, y)
        self.assertIn("silhouette", summary)
        self.assertIn("adjusted_rand_index_vs_outcomes", summary)
        self.assertIn("cluster_outcome_composition", summary)
        self.assertNotIn("macro_f1", summary)
        with self.assertRaises(AttributeError):
            metrics(model, x, y)

    def test_pipeline_silhouette_uses_fit_feature_space(self):
        x = np.array([[0, 0], [1, 0], [0, 1], [1, 1],
                      [10, 100], [11, 100], [10, 101], [11, 101]], dtype=float)
        outcomes = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        model = make_pipeline(StandardScaler(), KMeans(n_clusters=2, n_init=10, random_state=1))
        model.fit(x)
        summary = clustering_metrics(model, x, outcomes)
        scaled_x = model.named_steps["standardscaler"].transform(x)
        labels = model.predict(x)
        self.assertAlmostEqual(summary["silhouette"], silhouette_score(scaled_x, labels))
        self.assertNotAlmostEqual(summary["silhouette"], silhouette_score(x, labels))

    def test_missing_split_fails_before_data_access(self):
        with self.assertRaises(FileNotFoundError):
            run(Path("missing.xlsx"), Path("missing.csv"), Path("missing-split.json"), Path("out.json"))


if __name__ == "__main__":
    unittest.main()
