import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import extract_annotation_whole_trial_features as target


class WholeTrialExtractionTest(unittest.TestCase):
    def test_intervals_after_release_are_counted_up_to_trial_end(self):
        trials = pd.DataFrame([{"session": "S1", "phase": "PHASE2", "dog": "D1",
                                "duration_sec": 30.0, "onset_sec": 10.0}])
        sheet = pd.DataFrame([{"SESSION_ID": "S1", "FOLDER_PATH": "S1/PHASE2"}])
        events = [("HUMAN", "SPEAKING_TO_DOG", 5.0, 6.0),
                  ("DOG", "LOOKING_AT_PARTICIPANT", 20.0, 25.0)]
        with mock.patch.object(target, "load_trials", return_value=trials), \
                mock.patch.object(target.pd, "read_excel", return_value=sheet), \
                mock.patch.object(target, "read_annotations", return_value=events):
            out = target.extract(Path("unused"))
        looked = out[(out["label"] == "LOOKING_AT_PARTICIPANT")].iloc[0]
        self.assertEqual(looked["event_count"], 1)
        self.assertAlmostEqual(looked["total_duration_sec"], 5.0)
        self.assertAlmostEqual(looked["duration_fraction"], 5.0 / 30.0)
        self.assertEqual(looked["trial_end_sec"], 30.0)


if __name__ == "__main__":
    unittest.main()
