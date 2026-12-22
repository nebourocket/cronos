"""実験 1〜9 の入力列の Train 内 Mann-Whitney 検定のテスト。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import mannwhitney_all_experiments as mw  # noqa: E402


def dummy_matrix(columns, values, y):
    """Train 試行だけの行列と目的変数を作る。"""
    idx = pd.MultiIndex.from_tuples(
        [("S", "P", f"D{i}") for i in range(len(y))],
        names=("session", "phase", "dog"),
    )
    return pd.DataFrame(values, index=idx, columns=columns, dtype=float), pd.Series(
        y, index=idx, dtype=int
    )


class MannWhitneyAllExperimentsTest(unittest.TestCase):
    def test_catalog_has_measure_names_and_units_for_all_measures(self):
        info = mw.measure_info()
        self.assertEqual(info["overlap_window_fraction"], ("重なる窓の割合", "割合"))
        self.assertEqual(info["response_count"], ("反応数", "回"))
        self.assertEqual(info["latency_iqr_sec"], ("遅延四分位範囲", "秒"))
        self.assertEqual(info["conditional_transition_rate"], ("条件付き遷移率", "割合（1超あり）"))
        self.assertEqual(info["conditional_cooccurrence_ratio"], ("条件付き同時発生割合", "割合（0–1）"))
        for measure, (measure_ja, unit) in info.items():
            self.assertTrue(measure_ja, measure)
            self.assertTrue(unit, measure)

    def test_parse_column_distinguishes_base_and_pair(self):
        self.assertEqual(
            mw.parse_column(("base", ("DOG_GAZE", "LOOKING_AT_PARTICIPANT"), "event_count")),
            ("基礎", "DOG_GAZE|LOOKING_AT_PARTICIPANT", "", "event_count"),
        )
        self.assertEqual(
            mw.parse_column(
                (
                    "pair",
                    (("HUMAN_DOG_INTERACTION", "PRESENTING_FOOD"),
                     ("DOG_GAZE", "LOOKING_AT_PARTICIPANT")),
                    "overlap_fraction",
                )
            ),
            (
                "同時発生",
                "HUMAN_DOG_INTERACTION|PRESENTING_FOOD",
                "DOG_GAZE|LOOKING_AT_PARTICIPANT",
                "overlap_fraction",
            ),
        )

    def test_test_columns_filters_constant_columns_and_applies_bh(self):
        columns = pd.Index(
            [
                ("base", ("DOG_GAZE", "LOOKING_AT_PARTICIPANT"), "event_count"),
                ("base", ("DOG_GAZE", "LOOKING_AT_PARTICIPANT"), "duration_fraction"),
                ("base", ("DOG_GAZE", "LOOKING_AT_PARTICIPANT"), "mean_duration_sec"),
                ("pair", (("T1", "L1"), ("T2", "L2")), "overlap_fraction"),
            ]
        )
        values = [
            [4.0, 0.8, 2.5, 0.10],
            [3.0, 0.7, 2.5, 0.20],
            [2.0, 0.4, 2.5, 0.15],
            [1.0, 0.3, 2.5, 0.05],
            [2.0, 0.2, 2.5, 0.05],
            [1.0, 0.1, 2.5, 0.00],
            [0.0, 0.2, 2.5, 0.10],
            [1.0, 0.1, 2.5, 0.00],
        ]
        y = [1, 1, 1, 1, 0, 0, 0, 0]
        x_train, y_train = dummy_matrix(columns, values, y)

        table = mw.test_columns(4, x_train, y_train)

        self.assertEqual(len(table), 3)
        self.assertNotIn("mean_duration_sec", set(table["measure"]))
        self.assertTrue((table["experiment"] == 4).all())
        expected_p = [
            float(mannwhitneyu(
                x_train[col][y_train == 1].to_numpy(),
                x_train[col][y_train == 0].to_numpy(),
                alternative="two-sided",
            ).pvalue)
            for col in x_train.columns[[0, 1, 3]]
        ]
        np.testing.assert_allclose(table["p"].to_numpy(), expected_p)
        expected_q = multipletests(expected_p, method="fdr_bh")[1]
        np.testing.assert_allclose(table["q_bh"].to_numpy(), expected_q)
        self.assertEqual(table.iloc[0]["kind"], "基礎")
        self.assertEqual(table.iloc[0]["label_a"], "DOG_GAZE|LOOKING_AT_PARTICIPANT")
        self.assertEqual(table.iloc[0]["label_b"], "")
        self.assertEqual(table.iloc[0]["measure_ja"], "出現回数")
        self.assertEqual(table.iloc[0]["unit"], "回")
        self.assertEqual(table.iloc[2]["kind"], "同時発生")
        self.assertEqual(table.iloc[2]["label_a"], "T1|L1")
        self.assertEqual(table.iloc[2]["label_b"], "T2|L2")
        self.assertEqual(table.iloc[2]["unit"], "割合（0–1）")
        self.assertAlmostEqual(table.iloc[0]["median_success"], 2.5)
        self.assertAlmostEqual(table.iloc[0]["median_failure"], 1.0)

    def test_test_columns_with_no_informative_columns_keeps_schema(self):
        x_train, y_train = dummy_matrix(
            [("base", ("DOG_GAZE", "LOOKING_AT_PARTICIPANT"), "event_count")],
            [[1.0], [1.0], [1.0], [1.0]],
            [1, 1, 0, 0],
        )
        table = mw.test_columns(5, x_train, y_train)
        self.assertTrue(table.empty)
        self.assertEqual(list(table.columns), mw.COLUMNS)

    def test_experiment1_columns_reads_existing_output_and_checks_bh(self):
        p = [0.04, 0.30]
        q = multipletests(p, method="fdr_bh")[1]
        raw = pd.DataFrame(
            [
                {
                    "tier_label": "('HUMAN_DOG_INTERACTION', 'PRESENTING_FOOD')|overlap_window_fraction",
                    "feature": "overlap_window_fraction",
                    "median_success": 0.42,
                    "median_failure": 0.21,
                    "U": 306.5,
                    "p": p[0],
                    "q_bh": q[0],
                },
                {
                    "tier_label": "('DOG_GAZE', 'LOOKING_AT_PARTICIPANT')|event_count",
                    "feature": "event_count",
                    "median_success": 3.0,
                    "median_failure": 1.0,
                    "U": 200.0,
                    "p": p[1],
                    "q_bh": q[1],
                },
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "mannwhitney_train.csv"
            raw.to_csv(csv, index=False)
            table = mw.experiment1_columns(csv)

        self.assertEqual(len(table), 2)
        self.assertEqual(list(table.columns), mw.COLUMNS)
        self.assertTrue((table["experiment"] == 1).all())
        self.assertTrue((table["kind"] == "基礎").all())
        self.assertEqual(table.iloc[0]["label_a"], "HUMAN_DOG_INTERACTION|PRESENTING_FOOD")
        self.assertEqual(table.iloc[0]["label_b"], "")
        self.assertEqual(table.iloc[0]["measure_ja"], "重なる窓の割合")
        self.assertEqual(table.iloc[0]["unit"], "割合")
        self.assertEqual(table.iloc[1]["measure_ja"], "出現回数")
        self.assertEqual(table.iloc[1]["unit"], "回")
        np.testing.assert_allclose(table["q_bh"].to_numpy(), q)

        raw.loc[0, "q_bh"] = 0.99
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "mannwhitney_train.csv"
            raw.to_csv(csv, index=False)
            with self.assertRaises(ValueError):
                mw.experiment1_columns(csv)

    def test_experiment1_columns_requires_q_bh_column(self):
        raw = pd.DataFrame(
            [{
                "tier_label": "('DOG_GAZE', 'LOOKING_AT_PARTICIPANT')|event_count",
                "feature": "event_count",
                "median_success": 3.0, "median_failure": 1.0, "U": 200.0, "p": 0.04,
            }]
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "mannwhitney_train.csv"
            raw.to_csv(csv, index=False)
            with self.assertRaises(ValueError):
                mw.experiment1_columns(csv)

    def test_experiments_2_to_9_reads_only_train_dogs(self):
        split = {"train": ["D0", "D1"], "validation": ["V0"], "test": ["T0"]}
        outcomes = {("S", "P", "D0"): 1, ("S", "P", "D1"): 0}
        columns = pd.Index([("base", ("T1", "L1"), "event_count")])
        x_train, y_train = dummy_matrix(columns, [[4.0], [1.0]], [1, 0])
        calls = {}

        def fake_outcomes(session_file, permitted):
            calls["outcome_dogs"] = set(permitted)
            return outcomes

        def fake_paths(session_file, data_root, permitted, trial_keys):
            calls["path_dogs"] = set(permitted)
            calls["trial_keys"] = set(trial_keys)
            return {key: Path(f"{key[2]}.csv") for key in outcomes}

        def fake_e2_matrix(paths, outs, train_dogs, validation_dogs, window):
            calls["e2_outcomes"] = set(outs)
            calls["e2_train"] = set(train_dogs)
            calls["e2_validation"] = set(validation_dogs)
            calls["e2_window"] = window
            return x_train, y_train, x_train.iloc[0:0], y_train.iloc[0:0], columns

        def fake_e38_matrix(paths, outs, train_dogs, validation_dogs, window):
            calls["e38_outcomes"] = set(outs)
            calls["e38_train"] = set(train_dogs)
            calls["e38_validation"] = set(validation_dogs)
            return {
                experiment: (x_train, y_train, None, None, columns, [])
                for experiment in range(3, 10)
            }

        with patch.object(mw.e2, "load_split", return_value=split), \
                patch.object(mw.e2, "outcomes_for_unsealed_dogs", side_effect=fake_outcomes), \
                patch.object(mw.e2, "annotation_paths", side_effect=fake_paths), \
                patch.object(mw.e2, "feature_matrix", side_effect=fake_e2_matrix), \
                patch.object(mw.e38, "feature_matrix", side_effect=fake_e38_matrix):
            table = mw.experiments_2_to_9("SESSION.xlsx", Path("/data"), Path("split.json"), "1-1")

        self.assertEqual(calls["outcome_dogs"], {"D0", "D1"})
        self.assertEqual(calls["path_dogs"], {"D0", "D1"})
        self.assertEqual(calls["trial_keys"], set(outcomes))
        self.assertEqual(calls["e2_outcomes"], set(outcomes))
        self.assertEqual(calls["e2_window"], "1-1")
        self.assertEqual(calls["e2_train"], {"D0", "D1"})
        self.assertEqual(calls["e38_outcomes"], set(outcomes))
        self.assertEqual(calls["e38_train"], {"D0", "D1"})
        self.assertEqual(set(table["experiment"]), set(range(2, 10)))
        for experiment, group in table.groupby("experiment"):
            self.assertEqual(len(group), 1, experiment)
            self.assertEqual(group.iloc[0]["measure"], "event_count")
            self.assertEqual(group.iloc[0]["unit"], "回")
            self.assertEqual(group.iloc[0]["label_a"], "T1|L1")

    def test_summarize_counts_and_minimum_p(self):
        table = pd.DataFrame(
            [
                {"experiment": 1, "kind": "基礎", "label_a": "A|1", "label_b": "",
                 "measure": "event_count", "measure_ja": "出現回数", "unit": "回",
                 "p": 0.02, "q_bh": 0.06},
                {"experiment": 1, "kind": "同時発生", "label_a": "A|1", "label_b": "B|2",
                 "measure": "overlap_fraction", "measure_ja": "重なり時間割合",
                 "unit": "割合（0–1）", "p": 0.01, "q_bh": 0.06},
                {"experiment": 2, "kind": "基礎", "label_a": "C|3", "label_b": "",
                 "measure": "duration_fraction", "measure_ja": "時間割合",
                 "unit": "割合（0–1）", "p": 0.20, "q_bh": 0.20},
            ]
        )
        summary = mw.summarize(table).set_index("experiment")
        self.assertEqual(summary.loc[1, "columns_tested"], 2)
        self.assertEqual(summary.loc[1, "p_below_0_05"], 2)
        self.assertEqual(summary.loc[1, "q_below_0_05"], 0)
        self.assertEqual(summary.loc[1, "min_p_kind"], "同時発生")
        self.assertEqual(summary.loc[1, "min_p_label_b"], "B|2")
        self.assertEqual(summary.loc[1, "min_p_measure_ja"], "重なり時間割合")
        self.assertEqual(summary.loc[1, "min_p_unit"], "割合（0–1）")
        self.assertAlmostEqual(summary.loc[1, "min_p"], 0.01)
        self.assertAlmostEqual(summary.loc[1, "min_p_q"], 0.06)
        self.assertEqual(summary.loc[2, "columns_tested"], 1)
        self.assertEqual(summary.loc[2, "p_below_0_05"], 0)
        self.assertEqual(list(summary.index), list(range(1, 10)))
        self.assertEqual(summary.loc[3, "columns_tested"], 0)
        self.assertEqual(summary.loc[3, "p_below_0_05"], 0)
        self.assertEqual(summary.loc[3, "q_below_0_05"], 0)
        self.assertTrue(pd.isna(summary.loc[3, "min_p"]))
        self.assertEqual(summary.loc[9, "columns_tested"], 0)
        self.assertTrue(pd.isna(summary.loc[9, "min_p"]))


if __name__ == "__main__":
    unittest.main()
