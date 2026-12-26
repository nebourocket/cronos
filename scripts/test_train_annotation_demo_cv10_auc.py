#!/usr/bin/env python3
"""Unit tests for train_annotation_demo_cv10_auc.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from train_annotation_demo_cv10_auc import (
    METHOD_NAMES, PARAM_GRIDS, append_union_experiment, build_pipeline,
    expand_grid, select_best_candidate_auc,
)


def _cand(idx, auc, f1, acc, default=False):
    return {
        "grid_index": idx,
        "is_default": default,
        "val_auc": auc,
        "val_macro_f1": f1,
        "val_accuracy": acc,
    }


class TestTrainAnnotationDemoCv10Auc(unittest.TestCase):
    def test_grids_include_default_and_new_methods(self):
        self.assertEqual(len(METHOD_NAMES), 11)
        self.assertEqual(METHOD_NAMES[-1], "Ensemble")
        self.assertNotIn("Hierarchical Bayes", METHOD_NAMES)
        # Ensemble はメンバ 4 モデルの HP フル積: 8 (LR) × 6 (SVM) × 4 (RF) × 4 (ET)
        self.assertEqual(len(expand_grid("Ensemble")), 768)
        for method in METHOD_NAMES:
            grid = expand_grid(method)
            self.assertIn(PARAM_GRIDS[method]["default"], grid)
            self.assertGreaterEqual(len(grid), 1)

    def test_select_best_candidate_auc_primary_metric(self):
        cands = [
            _cand(0, 0.79, 0.70, 0.80),
            _cand(1, 0.85, 0.55, 0.70),
            _cand(2, 0.80, 0.75, 0.85),
        ]
        self.assertEqual(select_best_candidate_auc(cands)["grid_index"], 1)

    def test_select_best_candidate_tie_breakers(self):
        # AUC 同点 -> Validation Macro F1
        cands = [
            _cand(0, 0.80, 0.60, 0.90),
            _cand(1, 0.80, 0.70, 0.60),
        ]
        self.assertEqual(select_best_candidate_auc(cands)["grid_index"], 1)
        # AUC・macro F1 同点 -> Accuracy
        cands = [
            _cand(0, 0.80, 0.70, 0.60),
            _cand(1, 0.80, 0.70, 0.75),
        ]
        self.assertEqual(select_best_candidate_auc(cands)["grid_index"], 1)
        # 指標すべて同点 -> 既定値
        cands = [
            _cand(0, 0.80, 0.70, 0.75, default=False),
            _cand(1, 0.80, 0.70, 0.75, default=True),
        ]
        self.assertEqual(select_best_candidate_auc(cands)["grid_index"], 1)
        # 既定値でも同点 -> グリッドの先頭
        cands = [
            _cand(0, 0.80, 0.70, 0.75, default=False),
            _cand(1, 0.80, 0.70, 0.75, default=False),
        ]
        self.assertEqual(select_best_candidate_auc(cands)["grid_index"], 0)

    def test_select_best_candidate_handles_missing_auc(self):
        cands = [
            _cand(0, None, 0.95, 0.90),
            _cand(1, 0.75, 0.65, 0.65),
        ]
        self.assertEqual(select_best_candidate_auc(cands)["grid_index"], 1)
        all_none = [
            _cand(0, None, 0.80, 0.80),
            _cand(1, None, 0.70, 0.90),
        ]
        self.assertEqual(select_best_candidate_auc(all_none)["grid_index"], 0)

    def test_build_pipeline_all_methods(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(30, 6)), columns=[f"f{i}" for i in range(6)])
        y = pd.Series([0] * 20 + [1] * 10)
        for method in METHOD_NAMES:
            params = PARAM_GRIDS[method]["default"]
            model = build_pipeline(method, params)
            model.fit(X, y)
            preds = model.predict(X)
            self.assertEqual(preds.shape, (30,), method)

    def test_ensemble_structure_matches_rq1_soft_voting(self):
        pipe = build_pipeline("Ensemble", PARAM_GRIDS["Ensemble"]["default"])
        self.assertEqual(list(pipe.named_steps), ["standardscaler", "votingclassifier"])
        vc = pipe.named_steps["votingclassifier"]
        self.assertEqual(vc.voting, "soft")
        self.assertEqual([name for name, _ in vc.estimators], ["lr", "svm", "rf", "et"])
        members = dict(vc.estimators)
        self.assertEqual(members["lr"].C, 0.05)
        self.assertEqual(members["lr"].class_weight, "balanced")
        self.assertEqual(members["svm"].C, 1.0)
        self.assertEqual(members["svm"].gamma, "scale")
        self.assertTrue(members["svm"].probability)
        self.assertEqual(members["rf"].n_estimators, 500)
        self.assertEqual(members["rf"].min_samples_leaf, 2)
        self.assertEqual(members["et"].n_estimators, 500)
        self.assertEqual(members["et"].min_samples_leaf, 2)

    def test_ensemble_pipeline_reflects_member_params(self):
        params = {
            "lr__C": 1.0, "lr__class_weight": None,
            "svm__C": 10.0, "svm__gamma": 0.01,
            "rf__n_estimators": 100, "rf__min_samples_leaf": 1,
            "et__n_estimators": 100, "et__min_samples_leaf": 2,
        }
        members = dict(build_pipeline("Ensemble", params).named_steps["votingclassifier"].estimators)
        self.assertEqual(members["lr"].C, 1.0)
        self.assertIsNone(members["lr"].class_weight)
        self.assertEqual(members["svm"].C, 10.0)
        self.assertEqual(members["svm"].gamma, 0.01)
        self.assertEqual(members["rf"].n_estimators, 100)
        self.assertEqual(members["rf"].min_samples_leaf, 1)
        self.assertEqual(members["et"].n_estimators, 100)
        self.assertEqual(members["et"].min_samples_leaf, 2)

    def test_union_experiment_combines_and_dedupes_columns(self):
        idx = pd.MultiIndex.from_tuples(
            [("s", "p", f"dog{i}") for i in range(5)], names=("session", "phase", "dog"))
        a = pd.DataFrame({"x|l|m": [1.0, 2, 3, 4, 5], "x|l|m2": [0.0, 1, 0, 1, 0]}, index=idx)
        b = pd.DataFrame({"x|l|m": [9.0, 9, 9, 9, 9], "y|l|m": [1.0, 0, 1, 0, 1]}, index=idx)
        matrices = {"1": a, "2_base": b}
        append_union_experiment(matrices)
        self.assertEqual(list(matrices["10"].columns), ["x|l|m", "x|l|m2", "y|l|m"])
        # 重複列は最初（実験 1 側）の値を優先
        self.assertEqual(matrices["10"]["x|l|m"].tolist(), [1.0, 2, 3, 4, 5])
        self.assertEqual(len(matrices["10"]), 5)


if __name__ == "__main__":
    unittest.main()
