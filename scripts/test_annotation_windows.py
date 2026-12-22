"""窓 (1-1, 1-2, 1-3) の境界を合成データで確認する。"""
import unittest

from annotation_windows import clip_to_window, onset_and_release, window_bounds
from extract_pre_release_annotation_features import label_features
from train_annotation_demo_cooccurrence_logistic import trial_features as demo_features
from train_annotation_demo_experiments_3_8 import trial_features as experiment_features

# t0 = 10, 放す時刻 = 中点 = 10.5
FSI = ("HUMAN", "FOOD_SEARCH_INITIATION", 10.0, 11.0)
GAZE = ("DOG_GAZE", "LOOKING_AT_PARTICIPANT")


class WindowBoundsTest(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(window_bounds(10.0, 10.5, "1-1"), (0.0, 10.5))
        self.assertEqual(window_bounds(10.0, 10.5, "1-2"), (0.0, 25.5))
        self.assertEqual(window_bounds(10.0, 10.5, "1-3"), (10.0, 25.0))

    def test_invalid_name(self):
        with self.assertRaises(ValueError):
            window_bounds(10.0, 10.5, "1-4")

    def test_onset_and_release_uses_earliest_midpoint(self):
        events = [("A", "FOOD_SEARCH_INITIATION", 12.0, 13.0), FSI]
        self.assertEqual(onset_and_release(events), (10.0, 10.5))
        with self.assertRaises(ValueError):
            onset_and_release([("A", "X", 1.0, 2.0)])

    def test_clip_to_window(self):
        self.assertIsNone(clip_to_window(1, 4, 5, 8))  # 窓より前
        self.assertIsNone(clip_to_window(1, 5, 5, 8))  # 終わりが窓の左端
        self.assertIsNone(clip_to_window(8, 9, 5, 8))  # 開始が窓の右端
        self.assertEqual(clip_to_window(4, 9, 5, 8), (5, 8))
        self.assertEqual(clip_to_window(5, 5, 5, 8), (5, 5))  # 点イベントは左端を含む


class WindowFeatureTest(unittest.TestCase):
    EVENTS = [(*GAZE, 2.0, 4.0),     # t0 より前
              (*GAZE, 9.0, 12.0),    # t0 をまたぐ
              (*GAZE, 20.0, 30.0),   # 放した後 15 秒をまたぐ
              (*GAZE, 40.0, 41.0),   # どの窓にも入らない
              FSI]

    def count(self, window):
        features = demo_features(self.EVENTS, window)
        return features[("base", GAZE, "event_count")]

    def test_1_1_ends_at_release(self):
        self.assertEqual(self.count("1-1"), 2)  # (2,4) と (9,10.5)
        features = demo_features(self.EVENTS, "1-1")
        self.assertAlmostEqual(features[("base", GAZE, "total_duration_sec")], 2 + 1.5)
        self.assertAlmostEqual(features[("base", GAZE, "duration_fraction")], 3.5 / 10.5)

    def test_1_2_stops_15s_after_release(self):
        self.assertEqual(self.count("1-2"), 3)
        features = demo_features(self.EVENTS, "1-2")
        self.assertAlmostEqual(features[("base", GAZE, "total_duration_sec")], 2 + 3 + 5.5)

    def test_1_3_excludes_before_t0(self):
        self.assertEqual(self.count("1-3"), 2)  # (10,12) と (20,25)
        features = demo_features(self.EVENTS, "1-3")
        self.assertAlmostEqual(features[("base", GAZE, "total_duration_sec")], 2 + 5)
        self.assertAlmostEqual(features[("base", GAZE, "duration_fraction")], 7 / 15)

    def test_experiments_3_8_follow_window(self):
        key = "E8|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|15s_event_count"
        self.assertEqual(experiment_features(self.EVENTS, "1-1")[key], 2.0)
        self.assertEqual(experiment_features(self.EVENTS, "1-3")[key], 2.0)
        # 1-3 の最後の 5 秒は [20, 25) で窓の開始 10 を超えて遡らない。
        key5 = "E8|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|15s_total_duration_sec"
        self.assertAlmostEqual(experiment_features(self.EVENTS, "1-3")[key5], 7.0)

    def test_experiments_9_follow_window(self):
        events = [
            ("HUMAN_DOG_INTERACTION", "PRESENTING_FOOD", 8.0, 9.0),
            ("DOG_GAZE", "LOOKING_AT_PARTICIPANT_WITH_FOOD", 9.0, 10.0),
            ("HUMAN", "FOOD_SEARCH_INITIATION", 10.0, 11.0),
        ]
        key = ("E9|pair|HUMAN_DOG_INTERACTION|PRESENTING_FOOD|DOG_GAZE|"
               "LOOKING_AT_PARTICIPANT_WITH_FOOD|conditional_transition_rate")
        self.assertEqual(experiment_features(events, "1-1")[key], 1.0)
        self.assertEqual(experiment_features(events, "1-2")[key], 1.0)
        self.assertEqual(experiment_features(events, "1-3")[key], 0.0)

    def test_extract_summary_end_for_1_3(self):
        start, end = window_bounds(10.0, 10.5, "1-3")
        summary, windows = label_features([(9.0, 12.0), (20.0, 30.0)], start, end)
        self.assertAlmostEqual(summary["seconds_since_last_interval_end_sec"], 0)
        self.assertEqual(len(windows), 15)
        self.assertEqual(windows[0]["window_start_sec"], 10.0)
        self.assertEqual(windows[-1]["window_end_sec"], 25.0)


if __name__ == "__main__":
    unittest.main()
