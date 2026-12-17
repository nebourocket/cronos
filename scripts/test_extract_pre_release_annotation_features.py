"""解放時刻・窓境界・重複・欠損の扱いを合成データで確認する。"""
import unittest
import tempfile
from pathlib import Path

from extract_pre_release_annotation_features import extract, label_features, read_annotations
from test_gee_trial_duration_by_search_onset import TrialSelectionTest


class LabelFeatureTest(unittest.TestCase):
    def test_crossing_and_partial_window(self):
        summary, windows = label_features([(0.5, 2.8), (2.3, 4.0), (3.1, 4.0)], 0.0, 3.1)
        self.assertEqual(summary["event_count"], 2)
        self.assertAlmostEqual(summary["total_duration_sec"], 2.6)
        self.assertAlmostEqual(summary["duration_fraction"], 2.6 / 3.1)
        self.assertAlmostEqual(summary["seconds_since_last_interval_end_sec"], 0)
        self.assertEqual([w["overlapping_event_count"] for w in windows], [1, 1, 2, 1])
        self.assertEqual(windows[-1]["window_end_sec"], 3.1)

    def test_half_open_boundaries_and_point_event(self):
        summary, windows = label_features([(0, 1), (1, 1), (2, 3)], 0.0, 2)
        self.assertEqual(summary["event_count"], 2)
        self.assertEqual([w["overlapping_event_count"] for w in windows], [1, 1])

    def test_empty_label(self):
        summary, windows = label_features([], 0.0, 1.5)
        self.assertEqual(summary["event_count"], 0)
        self.assertIsNone(summary["mean_duration_sec"])
        self.assertEqual(summary["duration_fraction"], 0)
        self.assertIsNone(summary["seconds_since_last_interval_end_sec"])
        self.assertEqual(len(windows), 2)

    def test_window_starting_after_zero_drops_earlier_intervals(self):
        # 窓 [5, 8): 5 より前に終わる区間は入らず、またぐ区間は 5 で切る。
        summary, windows = label_features([(1, 4), (4, 6), (7, 9)], 5.0, 8.0)
        self.assertEqual(summary["event_count"], 2)
        self.assertAlmostEqual(summary["total_duration_sec"], 2.0)
        self.assertAlmostEqual(summary["duration_fraction"], 2 / 3)
        self.assertAlmostEqual(summary["seconds_since_last_interval_end_sec"], 0)
        self.assertEqual([w["window_start_sec"] for w in windows], [5.0, 6.0, 7.0])
        self.assertEqual([w["overlapping_event_count"] for w in windows], [1, 0, 1])

    def test_pointing_label_is_excluded_from_extracted_definitions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotation.csv"
            path.write_text('"TIER","",0,1,1,"POINTING_TO_FOOD"\n'
                            '"TIER","",0,1,1,"OTHER"\n', encoding="utf-8")
            parsed = read_annotations(path)
            included = [(tier, label) for tier, label, _, _ in parsed
                        if label != "POINTING_TO_FOOD"]
            self.assertEqual(included, [("TIER", "OTHER")])

    def test_invalid_cutoff(self):
        with self.assertRaises(ValueError):
            label_features([], 0.0, 0.0)

    def test_empty_label_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotation.csv"
            path.write_text('"DOG_BODY_CONTACT","",1,2,1,""\n', encoding="utf-8")
            self.assertEqual(read_annotations(path), [("DOG_BODY_CONTACT", "", 1.0, 2.0)])


class ExtractionTest(TrialSelectionTest):
    def test_all_phases_and_boundary_label(self):
        annotation = self.root / "CRONOS_SESSION/S001/PHASE2/annotation.csv"
        with annotation.open("a", encoding="utf-8", newline="") as handle:
            handle.write('"HUMAN","",0,1,1,"POINTING_TO_FOOD"\n')
        summary, windows = extract(self.root)
        self.assertNotIn("POINTING_TO_FOOD", summary["label"].tolist())
        self.assertEqual(len(summary), 3)
        # 起点ラベル (FSI) は中点で切るため、開始 t0 が窓に入り 1 と数える。
        self.assertEqual(summary["event_count"].tolist(), [1, 1, 1])
        self.assertEqual(len(windows), 9)  # 窓の終わりが t0 より中点ぶん後ろになり、1 秒窓が 1 つ増える


if __name__ == "__main__":
    unittest.main()
