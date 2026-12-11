"""探索開始時刻と成否の結合、および二値結果の検査を確認する。"""
import unittest

import pandas as pd

from gee_success_by_search_onset import fit_gee, load_outcomes
from test_gee_trial_duration_by_search_onset import TrialSelectionTest


class SuccessSelectionTest(TrialSelectionTest):
    def test_merge_all_phases_including_phase1_failure(self):
        trials = load_outcomes(self.root)
        self.assertEqual(trials["phase"].tolist(), ["PHASE1", "PHASE2", "PHASE3"])
        self.assertEqual(trials["RESULT"].tolist(), [0, 1, 1])

    def test_invalid_outcome_fails(self):
        path = self.root / "SESSION.xlsx"
        sheet = pd.read_excel(path)
        sheet.loc[1, "RESULT"] = 2
        sheet.to_excel(path, sheet_name="Sheet1", index=False)
        with self.assertRaisesRegex(ValueError, "invalid RESULT"):
            load_outcomes(self.root)

    def test_single_outcome_fails(self):
        with self.assertRaisesRegex(ValueError, "Both success and failure"):
            fit_gee(pd.DataFrame({"RESULT": [0, 0]}))

    def test_fit_returns_finite_logistic_coefficient(self):
        trials = pd.DataFrame([
            {"dog": i, "onset_sec": float(j), "RESULT": int((i * 7 + j * 11) % 13 < 5)}
            for i in range(12) for j in range(3)
        ])
        result = fit_gee(trials)
        self.assertTrue(result.converged)
        self.assertTrue(pd.notna(result.params["onset_sec"]))


if __name__ == "__main__":
    unittest.main()
