"""要求された分類器、Train-only scaling、独立 K-means 指標を確認する。"""
import unittest
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_pre_release_classifiers import clustering_metrics, metrics, models, run
from pre_release_model_states import classifier_state, kmeans_state, model_hyperparameters


class ComparisonTest(unittest.TestCase):
    def test_requested_models_and_fixed_steps(self):
        candidates = models()
        self.assertEqual(set(candidates), {
            "Logistic Regression", "PCA + Logistic Regression", "Linear SVM", "RBF-SVM", "KNN",
            "Random Forest", "Extra Trees", "MLP", "LightGBM", "XGBoost"})
        for model in candidates.values():
            self.assertIn("standardscaler", model.named_steps)
        self.assertEqual(candidates["Linear SVM"].named_steps["linearsvc"].C, 1.0)
        self.assertEqual(candidates["Linear SVM"].named_steps["linearsvc"].loss, "squared_hinge")
        self.assertEqual(candidates["RBF-SVM"].named_steps["svc"].kernel, "rbf")
        self.assertEqual(candidates["KNN"].named_steps["kneighborsclassifier"].n_neighbors, 5)
        self.assertEqual(candidates["PCA + Logistic Regression"].named_steps["pca"].n_components, 0.95)
        self.assertEqual(candidates["Random Forest"].named_steps["randomforestclassifier"].n_estimators, 100)
        self.assertEqual(candidates["Random Forest"].named_steps["randomforestclassifier"].bootstrap, True)
        self.assertEqual(candidates["Extra Trees"].named_steps["extratreesclassifier"].bootstrap, False)
        mlp = candidates["MLP"].named_steps["recordingmlpclassifier"]
        self.assertEqual(mlp.hidden_layer_sizes, (32,))
        self.assertEqual(mlp.early_stopping, False)

    def test_linear_svm_auto_records_resolved_primal_or_dual_path(self):
        x_primal = np.array([
            [-3.0, 0.0, 1.0], [-2.0, 1.0, 0.0], [-1.0, -1.0, 2.0],
            [1.0, 0.0, -1.0], [2.0, -1.0, 0.0], [3.0, 1.0, -2.0],
        ])
        y_primal = np.array([0, 0, 0, 1, 1, 1])
        primal = models()["Linear SVM"].fit(x_primal, y_primal)
        primal_state = classifier_state("Linear SVM", primal, ["a", "b", "c"])
        self.assertIs(primal_state["model"]["resolved_dual"], False)

        base = np.array([[-2.0, 0.0], [-1.0, 1.0], [1.0, -1.0], [2.0, 0.0]])
        x_dual = np.column_stack((base, base ** 2, base[:, 0] * base[:, 1], base[:, 0] ** 3))
        y_dual = np.array([0, 0, 1, 1])
        dual = models()["Linear SVM"].fit(x_dual, y_dual)
        dual_state = classifier_state("Linear SVM", dual, [f"x{i}" for i in range(x_dual.shape[1])])
        self.assertIs(dual_state["model"]["resolved_dual"], True)

    def test_new_method_states_report_actual_fitted_quantities(self):
        x = np.array([
            [-3.0, 0.0, 1.0], [-2.0, 1.0, 0.0], [-1.0, -1.0, 2.0],
            [1.0, 0.0, -1.0], [2.0, -1.0, 0.0], [3.0, 1.0, -2.0],
        ])
        y = np.array([0, 0, 0, 1, 1, 1])
        names = ["feature_a", "feature_b", "feature_c"]
        pca_model = models()["PCA + Logistic Regression"].fit(x, y)
        pca_state = classifier_state("PCA + Logistic Regression", pca_model, names)
        self.assertGreaterEqual(pca_state["model"]["retained_variance_ratio"], 0.95)
        self.assertTrue(pca_state["model"]["top_component_coefficients"])

        forest = models()["Random Forest"].fit(x, y)
        forest_state = classifier_state("Random Forest", forest, names)
        self.assertEqual(forest_state["model"]["trees"], 100)
        self.assertTrue(forest_state["model"]["top_feature_importances"])
        self.assertEqual(model_hyperparameters(forest)["randomforestclassifier"]["n_jobs"], 1)

        mlp = models()["MLP"]
        mlp.set_params(recordingmlpclassifier__max_iter=2).fit(x, y)
        mlp_state = classifier_state("MLP", mlp, names)
        input_edges = mlp_state["model"]["top_input_hidden_edges"]
        output_units = {edge["hidden_unit"] for edge in mlp_state["model"]["top_hidden_output_edges"]}
        self.assertEqual(len(input_edges), 4)
        self.assertTrue(all(edge["hidden_unit"] in output_units for edge in input_edges))
        self.assertNotEqual(mlp_state["model"]["initial_weight_l2_norms"],
                            mlp_state["model"]["fitted_weight_l2_norms"])

    def test_kmeans_state_records_start_and_fitted_centroids(self):
        x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0],
                      [9.0, 9.0], [9.0, 10.0], [10.0, 9.0]])
        model = make_pipeline(StandardScaler(), KMeans(n_clusters=2, n_init=10, random_state=1)).fit(x)
        state = kmeans_state(model, ["x", "y"], x)
        self.assertEqual(state["model"]["initialization"]["restarts"], 10)
        self.assertTrue(state["model"]["initial_to_final_parameter_changes"])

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
