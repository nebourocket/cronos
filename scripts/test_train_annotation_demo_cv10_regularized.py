#!/usr/bin/env python3
"""Unit tests for train_annotation_demo_cv10_regularized.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_annotation_demo_cv10_regularized import (
    METHOD_NAMES, REG_PARAM_GRIDS, AdaptiveSelectKBest, CorrPruner,
    build_reg_pipeline, expand_grid, select_best_candidate,
)


class TestTrainAnnotationDemoCv10Regularized(unittest.TestCase):
    def test_corr_pruner_drops_collinear_column(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=50)
        X = np.column_stack([base, base * 2.0 + 1e-4 * rng.normal(size=50), rng.normal(size=50)])
        pruner = CorrPruner(threshold=0.90).fit(X)
        self.assertEqual(list(pruner.keep_indices_), [0, 2])
        self.assertEqual(pruner.transform(X).shape, (50, 2))

    def test_adaptive_select_k_best_caps_or_keeps_all(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(40, 6))
        y = np.array([0] * 28 + [1] * 12)
        s3 = AdaptiveSelectKBest(max_k=3).fit(X, y)
        self.assertEqual(s3.transform(X).shape, (40, 3))
        s10 = AdaptiveSelectKBest(max_k=10).fit(X, y)
        self.assertEqual(s10.transform(X).shape, (40, 6))

    def test_all_grids_compact_contain_default_and_fit(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(40, 12)), columns=[f"f{i}" for i in range(12)])
        y = pd.Series([0] * 28 + [1] * 12)
        total = 0
        for method in METHOD_NAMES:
            grid = expand_grid(method)
            self.assertIn(REG_PARAM_GRIDS[method]["default"], grid)
            self.assertLessEqual(len(grid), 12)
            total += len(grid)
            model = build_reg_pipeline(method, REG_PARAM_GRIDS[method]["default"], pos_weight=28 / 12)
            model.fit(X, y)
            preds = model.predict(X)
            self.assertEqual(preds.shape, (40,))
        self.assertEqual(total, 103)

    def test_select_best_prefers_smaller_p_on_tie(self):
        cands = [
            {"grid_index": 0, "is_default": False, "p_effective": 10, "val_macro_f1": 0.70, "val_auc": 0.75, "val_accuracy": 0.70},
            {"grid_index": 1, "is_default": False, "p_effective": 3, "val_macro_f1": 0.70, "val_auc": 0.75, "val_accuracy": 0.70},
        ]
        self.assertEqual(select_best_candidate(cands)["p_effective"], 3)


if __name__ == "__main__":
    unittest.main()
