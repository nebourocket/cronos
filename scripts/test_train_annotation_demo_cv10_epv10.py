#!/usr/bin/env python3
"""Unit tests for train_annotation_demo_cv10_epv10.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_annotation_demo_cv10_epv10 import (
    EPV10_PARAM_GRIDS, METHOD_NAMES, build_epv10_pipeline, expand_grid,
    select_best_candidate,
)


class TestTrainAnnotationDemoCv10Epv10(unittest.TestCase):
    def test_all_grids_fix_p_eff_one_and_total_31(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(40, 12)), columns=[f"f{i}" for i in range(12)])
        y = pd.Series([0] * 28 + [1] * 12)
        total = 0
        for method in METHOD_NAMES:
            grid = expand_grid(method)
            self.assertIn(EPV10_PARAM_GRIDS[method]["default"], grid)
            self.assertLessEqual(len(grid), 6)
            for params in grid:
                if method == "PCA + Logistic Regression":
                    self.assertEqual(params["n_components"], 1)
                else:
                    self.assertEqual(params["max_k"], 1)
            total += len(grid)
            model = build_epv10_pipeline(
                method, EPV10_PARAM_GRIDS[method]["default"], pos_weight=28 / 12,
            )
            model.fit(X, y)
            if "pca" in model.named_steps:
                p_eff = int(model.named_steps["pca"].n_components_)
            else:
                p_eff = int(len(model.named_steps["sel"].keep_indices_))
            self.assertEqual(p_eff, 1)
            preds = model.predict(X)
            self.assertEqual(preds.shape, (40,))
        self.assertEqual(total, 31)

    def test_select_best_prefers_smaller_p_on_tie(self):
        cands = [
            {"grid_index": 0, "is_default": False, "p_effective": 1, "val_macro_f1": 0.70,
             "val_auc": 0.75, "val_accuracy": 0.70},
            {"grid_index": 1, "is_default": True, "p_effective": 1, "val_macro_f1": 0.70,
             "val_auc": 0.75, "val_accuracy": 0.70},
        ]
        self.assertTrue(select_best_candidate(cands)["is_default"])


if __name__ == "__main__":
    unittest.main()
