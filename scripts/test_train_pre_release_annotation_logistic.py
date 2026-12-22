"""犬の分割、封印、7種類の特徴量だけを使うことを合成データで確かめる。"""
import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from train_pre_release_annotation_logistic import (
    EXPERIMENT_1_FEATURES, EXPERIMENT_2_BASE_FEATURES, EXPERIMENT_2_PAIR_FEATURES,
    FEATURE_CATALOG, FEATURES, fixed_split, make_matrix, outcomes_for_unsealed_dogs,
    training_and_validation_features,
)


class LogisticSplitTest(unittest.TestCase):
    def test_catalog_is_unique_and_excludes_boundary_and_pointing_labels(self):
        ids = [row["feature_id"] for row in FEATURE_CATALOG]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(EXPERIMENT_1_FEATURES)
        self.assertTrue(EXPERIMENT_2_BASE_FEATURES)
        self.assertTrue(EXPERIMENT_2_PAIR_FEATURES)
        self.assertEqual(sum(row["exp9_input"] == "1" for row in FEATURE_CATALOG), 39)
        self.assertEqual({row["measure"] for row in FEATURE_CATALOG
                          if row["exp9_input"] == "1"} - {
                              "event_count", "total_duration_sec", "duration_fraction",
                              "event_rate_per_minute", "overlap_window_fraction",
                              "overlap_fraction"},
                         {"conditional_transition_rate", "conditional_cooccurrence_ratio"})
        self.assertEqual(len(FEATURES), len(set(FEATURES)))
        self.assertFalse(any(row["label_1"] in {"POINTING_TO_FOOD", "FOOD_SEARCH_INITIATION"}
                             or row["label_2"] in {"POINTING_TO_FOOD", "FOOD_SEARCH_INITIATION"}
                             for row in FEATURE_CATALOG))

    def test_fixed_split_reused_and_disjoint(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "split.json"
            dogs = [f"dog{i}" for i in range(25)]
            split = fixed_split(dogs, path)
            self.assertEqual([len(split[k]) for k in ("train", "validation", "test")], [20, 2, 3])
            unsealed_dogs = split["train"] + split["validation"]
            self.assertEqual(split, fixed_split(unsealed_dogs, path))
            with self.assertRaises(ValueError):
                fixed_split(unsealed_dogs[:-1], path)

    def test_sealed_test_outcome_and_values_are_not_used(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            metadata = []
            for dog in ("train1", "train2", "validation", "sealed"):
                for phase in (1, 2, 3):
                    metadata.append({"SESSION_ID": dog, "DOG_NAME": dog,
                        "FOLDER_PATH": f"{dog}/PHASE{phase}",
                        "RESULT": 0 if phase == 1 else ("invalid" if dog == "sealed" else 1)})
            pd.DataFrame(metadata).to_excel(root / "SESSION.xlsx", index=False, sheet_name="Sheet1")
            allowed = {"train1", "train2", "validation"}
            outcomes = outcomes_for_unsealed_dogs(root / "SESSION.xlsx", allowed)
            self.assertEqual(len(outcomes), 6)
            with (root / "features.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["session", "phase", "dog", "tier", "label"] + FEATURES)
                writer.writeheader()
                for dog in ("train1", "train2", "validation", "sealed"):
                    for phase in ("PHASE2", "PHASE3"):
                        values = {k: ("invalid" if dog == "sealed" else "1") for k in FEATURES}
                        writer.writerow({"session": dog, "phase": phase, "dog": dog,
                                         "tier": "tier", "label": "label", **values})
            rows = training_and_validation_features(root / "features.csv", allowed)
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(key[2] in allowed for key in rows))

    def test_training_labels_and_columns_only(self):
        keys = [("s1", "PHASE2", "t1"), ("s2", "PHASE2", "t2"), ("s3", "PHASE2", "v")]
        rows = {}
        seen_label = ("DOG_BODY_CONTACT", "NOSE_TO_GROUND")
        validation_only_label = ("DOG_GAZE", "LOOKING_AT_PARTICIPANT")
        for index, key in enumerate(keys):
            rows[key] = {seen_label: {f: float(index + 1) for f in FEATURES},
                         validation_only_label: {f: (1.0 if index == 2 else 0.0) for f in FEATURES}}
        x_train, y_train, x_val, y_val = make_matrix(rows, dict(zip(keys, [0, 1, 1])),
                                                    {"train": ["t1", "t2"], "validation": ["v"], "test": []})
        self.assertEqual(x_train.shape, (2, 8))  # 基礎の指標は 8 種（重なる窓の割合を含む）
        self.assertTrue(all(label == seen_label for label, feature in x_train.columns))
        self.assertEqual(x_val.shape, (1, 8))
        self.assertEqual(y_train.tolist(), [0, 1])
        self.assertEqual(y_val.tolist(), [1])

    def test_unsupervised_matrix_does_not_require_two_outcome_classes(self):
        keys = [("s1", "PHASE2", "t1"), ("s2", "PHASE2", "t2"), ("s3", "PHASE2", "v")]
        rows = {key: {("DOG_BODY_CONTACT", "NOSE_TO_GROUND"):
                      {feature: float(index + 1) for feature in FEATURES}}
                for index, key in enumerate(keys)}
        x_train, y_train, x_val, y_val = make_matrix(
            rows, dict(zip(keys, [0, 0, 1])),
            {"train": ["t1", "t2"], "validation": ["v"], "test": []},
            require_two_classes=False)
        self.assertEqual(y_train.tolist(), [0, 0])
        self.assertEqual(y_val.tolist(), [1])
        self.assertEqual(x_train.shape, (2, len(FEATURES)))
        self.assertEqual(x_val.shape, (1, len(FEATURES)))

    def test_absent_label_and_event_free_cells_are_zero(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "features.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["session", "phase", "dog", "tier", "label", "event_count"] + FEATURES)
                writer.writeheader()
                writer.writerow({"session": "s1", "phase": "PHASE2", "dog": "train1",
                                 "tier": "DOG_BODY_CONTACT", "label": "NOSE_TO_GROUND",
                                 "event_count": "2", **{k: "1" for k in FEATURES}})
                writer.writerow({"session": "s1", "phase": "PHASE2", "dog": "train1", "tier": "t", "label": "none",
                                 **{k: "" for k in FEATURES}, "event_count": "0"})
                writer.writerow({"session": "s1", "phase": "PHASE2", "dog": "train1", "tier": "t", "label": "",
                                 **{k: "invalid" for k in FEATURES}, "event_count": "2"})
            rows = training_and_validation_features(path, {"train1"})
            key = ("s1", "PHASE2", "train1")
            self.assertEqual(rows[key][("t", "none")], {k: 0.0 for k in FEATURES})
            self.assertNotIn(("t", ""), rows[key])
            train_2 = ("s2", "PHASE2", "train1")
            val_key = ("s3", "PHASE2", "val1")
            registered_label = ("DOG_BODY_CONTACT", "NOSE_TO_GROUND")
            all_rows = {key: rows[key], train_2: {registered_label: {k: 3.0 for k in FEATURES}},
                        val_key: {registered_label: {k: 2.0 for k in FEATURES}}}
            x_train, _, x_val, _ = make_matrix(
                all_rows, {key: 0, train_2: 1, val_key: 1},
                {"train": ["train1"], "validation": ["val1"], "test": []})
            self.assertFalse(x_train.isna().any().any())
            self.assertFalse(x_val.isna().any().any())

    def test_observed_label_with_missing_feature_fails(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "features.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["session", "phase", "dog", "tier", "label", "event_count"] + FEATURES)
                writer.writeheader()
                writer.writerow({"session": "s1", "phase": "PHASE2", "dog": "train1", "tier": "t", "label": "bad",
                                 **{k: "" for k in FEATURES}, "event_count": "1"})
            with self.assertRaisesRegex(ValueError, "Missing feature for an observed label"):
                training_and_validation_features(path, {"train1"})


if __name__ == "__main__":
    unittest.main()
