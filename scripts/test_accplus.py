import numpy as np

from accplus import fold_auc, prepare, rotation, segments


def test_fold_auc_ignores_pairs_across_folds():
    y = np.array([1, 0])
    assert fold_auc([(np.array([0.2, 0.1]), y), (np.array([0.9, 0.8]), y)]) == 1
    assert fold_auc([(np.array([0.5, 0.5]), y)]) == 0.5


def test_prepare_uses_training_rows_only():
    a = np.array([[1.0], [3.0], [np.nan]])
    assert np.allclose(prepare(a, np.array([[np.nan]]))[1], prepare(a, np.array([[2.0]]))[1])


def test_rotation_recovers_constant_speed():
    t = np.arange(60) / 60
    half = np.radians(90 * t) / 2
    speed, tilt = rotation(t, np.c_[np.cos(half), 0 * t, 0 * t, np.sin(half)])
    assert np.allclose(speed, 90) and np.allclose(tilt, 0, atol=1e-4)


def test_segments_stop_at_end():
    t = np.arange(0, 30, 0.1)
    assert segments(t, np.where(t < 20, 1.0, 9.0), 15) == [1, 1, 1, 1]
