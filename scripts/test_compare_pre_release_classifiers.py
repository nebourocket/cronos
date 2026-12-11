"""比較モデルの前処理と AUC の扱いを合成データで確認する。"""
import unittest

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from compare_pre_release_classifiers import metrics, models


class ComparisonTest(unittest.TestCase):
    def test_scaling_and_unsupervised_steps(self):
        candidates, _ = models()
        self.assertIn("standardscaler", candidates["SVM (RBF)"].named_steps)
        self.assertNotIn("standardscaler", candidates["Random forest"].named_steps)
        self.assertIsInstance(candidates["PCA + logistic regression"].named_steps["pca"], PCA)
        self.assertIsInstance(candidates["K-means + logistic regression"].named_steps["kmeans"], KMeans)

    def test_metrics_on_complete_inputs(self):
        candidates, _ = models()
        x = np.array([[0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]], dtype=float)
        y = np.array([0, 0, 0, 1, 1, 1])
        model = candidates["Logistic regression"]
        self.assertNotIn("simpleimputer", model.named_steps)
        model.fit(x, y)
        self.assertIsInstance(model.named_steps["standardscaler"], StandardScaler)
        self.assertIsNotNone(metrics(model, x, y)["auc"])
        self.assertIsNone(metrics(model, x[:3], y[:3])["auc"])

    def test_missing_split_fails_before_data_access(self):
        from pathlib import Path
        from compare_pre_release_classifiers import run
        with self.assertRaises(FileNotFoundError):
            run(Path("missing.xlsx"), Path("missing.csv"), Path("missing-split.json"), Path("out.json"))


if __name__ == "__main__":
    unittest.main()
