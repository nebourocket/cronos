"""実験 1〜9 の特徴量ブック出力テスト。"""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import export_experiment_feature_workbook as exporter  # noqa: E402


class ExperimentFeatureWorkbookTest(unittest.TestCase):
    def test_feature_key_preserves_directed_pair_order(self):
        row = {
            "feature_group": "annotation",
            "tier_1": "HUMAN_DOG_INTERACTION",
            "label_1": "PRESENTING_FOOD",
            "tier_2": "DOG_GAZE",
            "label_2": "LOOKING_AT_PARTICIPANT",
            "measure": "response_fraction",
        }
        self.assertEqual(
            exporter.catalog_feature_key(row),
            (
                "同時発生",
                "HUMAN_DOG_INTERACTION|PRESENTING_FOOD",
                "DOG_GAZE|LOOKING_AT_PARTICIPANT",
                "response_fraction",
            ),
        )

    def test_test_result_lookup_rejects_duplicate_feature_rows(self):
        rows = pd.DataFrame([
            {
                "experiment": 3, "kind": "基礎", "label_a": "A|B", "label_b": "",
                "measure": "event_count", "p": 0.02, "q_bh": 0.04,
            },
            {
                "experiment": 3, "kind": "基礎", "label_a": "A|B", "label_b": "",
                "measure": "event_count", "p": 0.03, "q_bh": 0.05,
            },
        ])
        with self.assertRaisesRegex(ValueError, "Duplicate test result"):
            exporter.test_result_lookup(rows, 3)

    def test_workbook_has_nine_sheets_and_preserves_values_and_statistics(self):
        status_rows = [
            {
                "experiment": 1, "window": "1-1", "status": "evaluated",
                "trial_count": 2, "selected_features": "1", "tested_features": 1,
                "note": "Train+Validation values; Train-only tests",
            }
        ]
        value_rows = [
            {
                "experiment": 1, "feature_id": "annotation|A|B|event_count",
                "feature_group": "annotation", "tier_1_ja": "人の行動",
                "label_1_ja": "参加者", "tier_2_ja": "", "label_2_ja": "",
                "feature_name": "参加者: 出現回数", "measure": "event_count",
                "measure_ja": "出現回数", "unit": "回", "window": "1-1",
                "input_set": "実験1", "session": "=1+1", "phase": "PHASE2",
                "dog": "D001", "split": "Train", "result": 1, "feature_value": 3.0,
                "n_success_train": 4, "n_failure_train": 3, "median_success_train": 2.0,
                "median_failure_train": 1.0, "U": 8.0, "p": 0.02, "q_bh": 0.04,
            }
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "features.xlsx"
            exporter.write_workbook(path, status_rows, value_rows)
            workbook = load_workbook(path, data_only=False, read_only=False)
            self.assertEqual(workbook.sheetnames, [f"実験{i}" for i in range(1, 10)])
            sheet = workbook["実験1"]
            values = list(sheet.values)
            self.assertIn("result", exporter.VALUE_HEADERS)
            self.assertNotIn("outcome", exporter.VALUE_HEADERS)
            self.assertIn("ウィンドウ別の収録状況", [row[0] for row in values if row[0]])
            header_row = next(i for i, row in enumerate(values, start=1)
                              if row[0] == "feature_id")
            records = list(sheet.iter_rows(min_row=header_row + 1, values_only=True))
            self.assertEqual(records[0][0], "annotation|A|B|event_count")
            self.assertEqual(records[0][12], "'=1+1")
            self.assertEqual(records[0][16], 1)
            self.assertEqual(records[0][17], 3.0)
            self.assertEqual(records[0][23], 0.02)
            self.assertEqual(records[0][24], 0.04)
            workbook.close()


if __name__ == "__main__":
    unittest.main()
