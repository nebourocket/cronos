"""Experiment 3–8の時間境界と特徴量定義を回帰確認する。"""
import unittest
from unittest.mock import patch

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train_annotation_demo_cooccurrence_logistic import _selected_columns
from train_annotation_demo_experiments_3_8 import (E2_PAIRS, FEATURE_CATALOG,
                                                   GAZE, _matched_lags,
                                                   experiment_features,
                                                   feature_matrix,
                                                   kmeans_validation_metrics,
                                                   trial_features,
                                                   window_features)


class AnnotationExperiment38Test(unittest.TestCase):
    def test_match_is_chronological_one_to_one_and_inclusive_at_five_seconds(self):
        cues = [(0.0, 1.0), (1.0, 2.0)]
        responses = [(1.0, 1.2), (3.0, 3.2), (7.0, 7.2)]
        self.assertEqual(_matched_lags(cues, responses), [0.0, 1.0])
        self.assertEqual(_matched_lags([(0.0, 1.0)], [(6.0, 7.0)]), [5.0])
        self.assertEqual(_matched_lags([(0.0, 1.0)], [(6.0001, 7.0)]), [])

    def test_no_cue_and_no_match_are_zero_encoded(self):
        events = [("HUMAN_VOCALIZATION", "FOOD_SEARCH_INITIATION", 10.0, 10.1)]
        features = trial_features(events)
        self.assertEqual(features["E3|pair|HUMAN_VOCALIZATION|SPEAKING_TO_DOG|DOG_GAZE|LOOKING_AT_PARTICIPANT|response_count"], 0)
        self.assertEqual(features["E3|pair|HUMAN_VOCALIZATION|SPEAKING_TO_DOG|DOG_GAZE|LOOKING_AT_PARTICIPANT|response_fraction"], 0)
        self.assertEqual(features["E4|pair|HUMAN_VOCALIZATION|SPEAKING_TO_DOG|DOG_GAZE|LOOKING_AT_PARTICIPANT|latency_median_sec"], 0)
        self.assertEqual(features["E4|pair|HUMAN_VOCALIZATION|SPEAKING_TO_DOG|DOG_GAZE|LOOKING_AT_PARTICIPANT|match_present"], 0)

    def test_event_boundary_excludes_release_and_clips_intervals_to_window(self):
        events = [
            ("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 0.0, 8.0),
            ("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 1.0, 5.0),
            ("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 9.0, 10.0),
            ("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 10.0, 10.0),
            ("HUMAN_VOCALIZATION", "FOOD_SEARCH_INITIATION", 10.0, 10.1),
        ]
        window = window_features(events, (0.0, 10.0))
        self.assertEqual(window["E8|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|5s_total_duration_sec"], 4.0)
        self.assertEqual(window["E8|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|5s_duration_fraction"], 0.8)
        self.assertEqual(window["E8|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|5s_event_count"], 2.0)
        self.assertEqual(window["E8|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|10s_event_count"], 3.0)
        self.assertEqual(window["E8|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|15s_total_duration_sec"], 9.0)

    def test_e5_fractions_use_speech_events_as_denominator(self):
        events = [
            ("HUMAN_VOCALIZATION", "SPEAKING_TO_DOG", 1.0, 3.0),
            ("HUMAN_VOCALIZATION", "SPEAKING_TO_DOG", 5.0, 7.0),
            ("HUMAN_VOCALIZATION", "SPEAKING_TO_DOG", 8.5, 9.0),
            ("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 2.0, 2.5),
            ("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 6.5, 6.7),
            ("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 8.0, 8.2),
            ("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 9.5, 9.7),
            ("HUMAN_VOCALIZATION", "FOOD_SEARCH_INITIATION", 10.0, 10.1),
        ]
        features, _, _ = experiment_features(events)
        self.assertAlmostEqual(features["E5|annotation|HUMAN_VOCALIZATION|SPEAKING_TO_DOG|speech_with_gaze_onset_fraction"], 2 / 3)
        self.assertAlmostEqual(features["E5|annotation|HUMAN_VOCALIZATION|SPEAKING_TO_DOG|speech_ending_within_1s_after_gaze_onset_fraction"], 2 / 3)

    def test_e6_uses_both_directions_and_reuses_b_for_multiple_a(self):
        left, right = E2_PAIRS[0]
        events = [(left[0], left[1], 0.0, 1.0), (left[0], left[1], 2.0, 3.0),
                  (right[0], right[1], 4.0, 4.2), (right[0], right[1], 5.0, 5.2),
                  ("HUMAN_VOCALIZATION", "FOOD_SEARCH_INITIATION", 10.0, 10.0)]
        features, _, _ = experiment_features(events)
        forward = f"E6|pair|{left[0]}|{left[1]}|{right[0]}|{right[1]}|count_per_minute"
        reverse = f"E6|pair|{right[0]}|{right[1]}|{left[0]}|{left[1]}|count_per_minute"
        self.assertEqual(features[forward], 24.0)  # 4件 / 10秒 × 60
        self.assertEqual(features[reverse], 0.0)
        self.assertEqual(len(E2_PAIRS), 13)

    def test_e7_entropy_is_zero_with_no_events(self):
        events = [("HUMAN_VOCALIZATION", "FOOD_SEARCH_INITIATION", 10.0, 10.1)]
        features, _, _ = experiment_features(events)
        self.assertEqual(features["E7|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|normalized_event_count_entropy_7_labels"], 0)
        self.assertEqual(features["E7|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|no_event_indicator_7_labels"], 1.0)

    def test_e7_no_event_indicator_separates_single_label_from_no_events(self):
        events = [("HUMAN_VOCALIZATION", "FOOD_SEARCH_INITIATION", 10.0, 10.1)]
        features, _, _ = experiment_features(events)
        self.assertEqual(features["E7|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|no_event_indicator_7_labels"], 1.0)
        events = [("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 1.0, 2.0),
                  ("HUMAN_VOCALIZATION", "FOOD_SEARCH_INITIATION", 10.0, 10.1)]
        features, _, _ = experiment_features(events)
        self.assertEqual(features["E7|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|no_event_indicator_7_labels"], 0.0)

    def test_catalog_membership_matches_extracted_feature_ids(self):
        events = [("HUMAN_VOCALIZATION", "SPEAKING_TO_DOG", 1.0, 2.0),
                  ("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 2.0, 3.0),
                  ("HUMAN_DOG_INTERACTION", "FOOD_SEARCH_INITIATION", 10.0, 10.1)]
        values = trial_features(events)
        for experiment in range(3, 9):
            expected = {row["feature_id"] for row in FEATURE_CATALOG
                        if row.get(f"exp{experiment}_input") == "1"}
            actual = {key.split("|", 1)[1] for key in values
                      if key.startswith(f"E{experiment}|")}
            self.assertEqual(actual, expected)

    def test_feature_matrix_uses_structured_pair_columns_and_only_given_trials(self):
        train_key = ("S001", "PHASE2", "D001")
        validation_key = ("S002", "PHASE3", "D002")
        events = [("HUMAN_VOCALIZATION", "SPEAKING_TO_DOG", 1.0, 2.0),
                  ("DOG_GAZE", "LOOKING_AT_PARTICIPANT", 2.0, 3.0),
                  ("HUMAN_DOG_INTERACTION", "FOOD_SEARCH_INITIATION", 10.0, 10.1)]
        with patch("train_annotation_demo_experiments_3_8.read_events", return_value=events):
            matrices = feature_matrix({train_key: "train.csv", validation_key: "validation.csv"},
                                      {train_key: 0, validation_key: 1}, {"D001"}, {"D002"})
        train, _, validation, _, _, _ = matrices[3]
        self.assertEqual(set(train.index.get_level_values("dog")), {"D001"})
        self.assertEqual(set(validation.index.get_level_values("dog")), {"D002"})
        self.assertTrue(all(column[0] == "pair" for column in train.columns))
        response_count = ("pair", (("HUMAN_VOCALIZATION", "SPEAKING_TO_DOG"),
                                   ("DOG_GAZE", "LOOKING_AT_PARTICIPANT")),
                          "response_count")
        self.assertEqual(train.iloc[0, train.columns.get_loc(response_count)], 1.0)

    def test_kmeans_validation_report_contains_only_silhouette(self):
        x = pd.DataFrame({"feature": [0.0, 0.1, 5.0, 5.1]})
        model = make_pipeline(StandardScaler(), KMeans(n_clusters=2, n_init=10, random_state=1))
        model.fit(x)
        report = kmeans_validation_metrics(model, x)
        self.assertEqual(set(report), {"silhouette"})
        self.assertGreater(report["silhouette"], 0.9)

    def test_learning_curve_can_select_nonconstant_features_without_base_counts(self):
        column = ("pair", (("HUMAN_VOCALIZATION", "SPEAKING_TO_DOG"),
                           ("DOG_GAZE", "LOOKING_AT_PARTICIPANT")), "response_count")
        matrix = pd.DataFrame({column: [0.0, 1.0, 2.0]})
        self.assertEqual(_selected_columns(matrix, [column], [0, 1, 2], False), [column])
        self.assertEqual(_selected_columns(matrix, [column], [0, 1, 2]), [])

    def test_window_shorter_than_requested_uses_observed_length(self):
        events = [(GAZE[0], GAZE[1], 0.0, 2.0),
                  ("HUMAN_VOCALIZATION", "FOOD_SEARCH_INITIATION", 2.0, 2.1)]
        features = window_features(events, (0.0, 2.0))
        self.assertEqual(features["E8|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|5s_duration_fraction"], 1.0)
        self.assertEqual(features["E8|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|5s_event_rate_per_minute"], 30.0)
        self.assertEqual(features["E8|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|5s_event_count"], 1.0)


if __name__ == "__main__":
    unittest.main()
