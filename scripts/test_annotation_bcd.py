import pytest

from annotation_bcd import features, foldMetrics, folds, metrics, tune


def test_windows():
    assert features(
        [
            [[3000, 4500]],
            [[4000, 6000]],
            [[5000, 8000]],
            [[1000, 1200], [4000, 4100]],
            [[2000, 2200]],
            [[4900, 5100]],
        ]
    ) == [0.3, 0.2, 0, 24, 0.5, 1, 1, 0.5, 1]
    assert features([[], [], [], [], [], [[4900, 5100]]]) == [0, 0, 0, 0, None, None, 0, 0, 0]


def test_nested_groups():
    rows = [{"dog": i >> 1, "y": i % 2} for i in range(60)]

    def check(g):
        assert not any(a["dog"] == b["dog"] for a in g["train"] for b in g["test"])

    for outer in folds(rows, 5, 94):
        check(outer)
        for g in folds(outer["train"], 4, 950):
            check(g)


def test_ties_and_ap():
    m = metrics([{"y": 1, "p": 0.8}, {"y": 0, "p": 0.8}, {"y": 1, "p": 0.2}])
    assert m["roc_auc"] == 0.25
    assert m["ap"] == (0.5 + 2 / 3) / 2
    assert m["balanced_accuracy"] == 0.25
    assert m["macro_f1"] == 0.25


def test_ranking_metrics_use_only_scores_from_the_same_fold():
    rows = [
        {"fold": 1, "y": 1, "p": 0.3},
        {"fold": 1, "y": 0, "p": 0.2},
        {"fold": 2, "y": 1, "p": 0.7},
        {"fold": 2, "y": 1, "p": 0.6},
        {"fold": 2, "y": 0, "p": 0.8},
        {"fold": 2, "y": 0, "p": 0.9},
    ]
    result = foldMetrics(rows)
    assert result["roc_auc"] == 1 / 5
    assert result["ap"] == (1 + 2 * (1 / 3 + 2 / 4) / 2) / 3
    assert result["balanced_accuracy"] == metrics(rows)["balanced_accuracy"]
    assert result["macro_f1"] == metrics(rows)["macro_f1"]
    single = foldMetrics([{"fold": 1, "y": 1, "p": 0.2}, {"fold": 2, "y": 0, "p": 0.9}])
    assert single["roc_auc"] is None
    assert single["ap"] == 1
    assert single["balanced_accuracy"] == 0


def test_tuning_rejects_inner_folds_with_no_comparable_pairs():
    train = [{"y": 0, "x": [0]}, {"y": 1, "x": [1]}]
    inner = [{"train": train, "test": [row]} for row in train]
    with pytest.raises(AssertionError, match="成功・失敗のペアがありません"):
        tune(inner, 1, "elastic_net")
