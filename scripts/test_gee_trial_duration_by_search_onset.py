"""探索開始時刻の GEE に渡す対象選定と入力検査を確かめる。"""
import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from gee_trial_duration_by_search_onset import load_trials


class TrialSelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rows = []
        for session, phase1_result in (("S001", 0), ("S002", 1)):
            for phase in range(1, 4):
                folder = f"CRONOS_SESSION/{session}/PHASE{phase}"
                rows.append({"SESSION_ID": session, "FOLDER_PATH": folder,
                             "RESULT": phase1_result if phase == 1 else 1,
                             "DOG_NAME": session, "DURATION_SEC": 10})
                if session == "S001":
                    path = self.root / folder
                    path.mkdir(parents=True)
                    with (path / "annotation.csv").open("w", encoding="utf-8", newline="") as f:
                        csv.writer(f).writerow(["FOOD_SEARCH_INITIATION", "", 2, 3, 1,
                                                "FOOD_SEARCH_INITIATION", "test"])
        pd.DataFrame(rows).to_excel(self.root / "SESSION.xlsx", sheet_name="Sheet1", index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_failed_session_and_all_three_phases(self):
        trials = load_trials(self.root)
        self.assertEqual(trials["session"].tolist(), ["S001"] * 3)
        self.assertEqual(trials["phase"].tolist(), ["PHASE1", "PHASE2", "PHASE3"])
        self.assertEqual(trials["onset_sec"].tolist(), [2.0] * 3)

    def test_missing_annotation_fails(self):
        (self.root / "CRONOS_SESSION/S001/PHASE2/annotation.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            load_trials(self.root)

    def test_out_of_range_onset_fails(self):
        path = self.root / "CRONOS_SESSION/S001/PHASE2/annotation.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(["FOOD_SEARCH_INITIATION", "", 20, 21, 1,
                                    "FOOD_SEARCH_INITIATION", "test"])
        with self.assertRaisesRegex(ValueError, "Onset outside"):
            load_trials(self.root)


if __name__ == "__main__":
    unittest.main()
