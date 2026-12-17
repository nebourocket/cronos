"""人間デモ区間の割合と除外ラベルを確認する。"""
import unittest

from train_annotation_demo_cooccurrence_logistic import trial_features


class DemoFeatureTest(unittest.TestCase):
    def test_duration_fraction_uses_label_union_over_demo_duration(self):
        events = [
            ("human", "GESTURE", 0.0, 2.0),
            ("human", "GESTURE", 1.0, 3.0),
            ("human", "FOOD_SEARCH_INITIATION", 10.0, 10.0),
        ]
        features = trial_features(events)
        self.assertAlmostEqual(features[("base", ("human", "GESTURE"), "duration_fraction")], 0.3)

    def test_pointing_label_does_not_enter_base_or_pair_features(self):
        events = [
            ("human", "POINTING_TO_FOOD", 1.0, 2.0),
            ("human", "GESTURE", 3.0, 4.0),
            ("human", "FOOD_SEARCH_INITIATION", 10.0, 10.0),
        ]
        features = trial_features(events)
        self.assertTrue(all("POINTING_TO_FOOD" not in str(key) for key in features))


if __name__ == "__main__":
    unittest.main()
