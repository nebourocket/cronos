#!/usr/bin/env python3
"""Unit tests for train_annotation_demo_cv10_tuned.py."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from train_annotation_demo_cv10_tuned import (
    METHOD_NAMES, PARAM_GRIDS, build_pipeline, expand_grid,
    extract_all_matrices, make_dog_cv10_split, select_best_candidate,
)


def _fake_outcomes():
    """25 頭・72 試行・陽性 16 試行（実データと同じ頭数・クラス構成）の模擬データ。"""
    rng = np.random.default_rng(0)
    specs = (
        [(f"PD{i}", 2, 2) for i in range(3)] +
        [(f"PM{i}", 2, 1) for i in range(6)] +
        [(f"PL{i}", 4, 1) for i in range(4)] +
        [(f"NF{i}", 4, 0) for i in range(7)] +
        [(f"NS{i}", 2, 0) for i in range(5)]
    )
    assert len(specs) == 25
    outcomes = {}
    for dog, n_tr, n_pos in specs:
        ys = [1] * n_pos + [0] * (n_tr - n_pos)
        rng.shuffle(ys)
        for p, y in enumerate(ys):
            outcomes[(f"S_{dog}_{p // 2}", f"PHASE{2 + (p % 2)}", dog)] = int(y)
    assert len(outcomes) == 72
    assert sum(outcomes.values()) == 16
    return outcomes


class TestTrainAnnotationDemoCv10Tuned(unittest.TestCase):
    def test_split_disjoint_balanced_and_every_dog_once_in_test(self):
        outcomes = _fake_outcomes()
        split = make_dog_cv10_split(outcomes, n_folds=10, val_dogs_per_fold=5, seed=20261223)
        self.assertEqual(split["n_folds"], 10)
        self.assertEqual(split["total_dogs"], 25)
        self.assertEqual(split["total_trials"], 72)

        all_dogs = sorted({k[2] for k in outcomes})
        seen_test = []
        for f in split["folds"]:
            tr, va, te = set(f["train_dogs"]), set(f["validation_dogs"]), set(f["test_dogs"])
            self.assertFalse(tr & va)
            self.assertFalse(tr & te)
            self.assertFalse(va & te)
            self.assertEqual(sorted(tr | va | te), all_dogs)
            self.assertTrue(2 <= len(te) <= 3)
            self.assertEqual(len(va), 5)
            self.assertTrue(17 <= len(tr) <= 18)
            c = f["counts"]
            self.assertTrue(0 < c["train_pos"] < c["train_trials"])
            self.assertTrue(0 < c["validation_pos"] < c["validation_trials"])
            self.assertTrue(0 < c["test_pos"] < c["test_trials"])
            seen_test.extend(f["test_dogs"])

        self.assertEqual(sorted(seen_test), all_dogs)

    def test_split_deterministic(self):
        outcomes = _fake_outcomes()
        s1 = make_dog_cv10_split(outcomes, n_folds=10, val_dogs_per_fold=5, seed=20261223)
        s2 = make_dog_cv10_split(outcomes, n_folds=10, val_dogs_per_fold=5, seed=20261223)
        self.assertEqual(s1, s2)

    def test_all_grids_contain_default_and_build_pipeline(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(30, 6)), columns=[f"f{i}" for i in range(6)])
        y = pd.Series([0] * 20 + [1] * 10)
        for method in METHOD_NAMES:
            grid = expand_grid(method)
            self.assertIn(PARAM_GRIDS[method]["default"], grid)
            self.assertGreaterEqual(len(grid), 7)
            model = build_pipeline(method, PARAM_GRIDS[method]["default"])
            model.fit(X, y)
            preds = model.predict(X)
            self.assertEqual(preds.shape, (30,))

    def test_select_best_candidate_uses_macro_f1_then_tiebreakers(self):
        cands = [
            {"grid_index": 0, "is_default": False, "val_macro_f1": 0.70, "val_auc": 0.80, "val_accuracy": 0.75},
            {"grid_index": 1, "is_default": True,  "val_macro_f1": 0.70, "val_auc": 0.80, "val_accuracy": 0.75},
            {"grid_index": 2, "is_default": False, "val_macro_f1": 0.70, "val_auc": 0.85, "val_accuracy": 0.70},
            {"grid_index": 3, "is_default": False, "val_macro_f1": 0.75, "val_auc": 0.60, "val_accuracy": 0.70},
        ]
        self.assertEqual(select_best_candidate(cands)["grid_index"], 3)
        self.assertEqual(select_best_candidate(cands[:3])["grid_index"], 2)
        self.assertEqual(select_best_candidate(cands[:2])["grid_index"], 1)

    def test_e1_feature_extraction_matches_existing_csv(self):
        summary_path = Path("/home/lonebula/dev/cronos/data/others/pre_release_annotation_features_11/summary.csv")
        session_file = Path("/mnt/c/cronos_data_edit/SESSION.xlsx")
        data_root = Path("/mnt/c/cronos_data_edit")
        if not (summary_path.exists() and session_file.exists()):
            self.skipTest("Local data not available")
        split = json.loads(Path("/home/lonebula/dev/cronos/data/others/pre_release_annotation_logistic_17_5_3/sealed_split.json").read_text())
        permitted = set(split["train"] + split["validation"])
        from train_annotation_demo_cooccurrence_logistic import annotation_paths
        from train_pre_release_annotation_logistic import outcomes_for_unsealed_dogs
        outcomes = outcomes_for_unsealed_dogs(session_file, permitted)
        paths = annotation_paths(session_file, data_root, permitted, set(outcomes))
        mats = extract_all_matrices(paths, outcomes, "1-1")
        df = pd.read_csv(summary_path)
        e1 = mats["1"]
        self.assertEqual(e1.shape[1], 56)
        # 1 試行分を突き合わせて数値一致を確認
        s, ph, _ = e1.index[0]
        sub = df[(df["session"] == s) & (df["phase"] == ph)]
        for col in e1.columns:
            tier, label, measure = col.split("|")
            match = sub[(sub["tier"] == tier) & (sub["label"] == label)]
            self.assertEqual(len(match), 1)
            raw_val = match.iloc[0][measure]
            expected = 0.0 if pd.isna(raw_val) else float(raw_val)
            self.assertTrue(np.isclose(e1.iloc[0][col], expected, atol=1e-9), (col, e1.iloc[0][col], expected))


if __name__ == "__main__":
    unittest.main()
