import numpy as np

from accfreeze import apply, dog_bootstrap


def test_apply_imputes_with_frozen_median():
    m = {"median": [2.0], "mean": [1.0], "sd": [2.0], "coef": [3.0], "intercept": -0.5}
    assert np.allclose(apply(m, np.array([[np.nan], [2.0]])), 1 / (1 + np.exp(-1.0)))


def test_bootstrap_keeps_perfect_ranking():
    dog, y = np.array(["a", "a", "b", "b"]), np.array([0, 1, 0, 1])
    assert np.all(dog_bootstrap([(dog, y * 1.0, y)], np.unique(dog), 2, 20) == 1)
