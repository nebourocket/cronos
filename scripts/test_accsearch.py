"""python3 -m pytest scripts/test_accsearch.py"""
import numpy as np

from accsearch import annotation, axes, search, shuffle


def test_annotation_ignores_events_after_end():
    ev = {"gaze_person": [(0.0, 5.0)], "nose": [(12.0, 13.0)]}
    f = annotation(ev, 10.0)
    assert abs(f["ann.gaze.fraction"] - 0.5) < 0.01 and f["ann.nose.fraction"] == 0
    np.testing.assert_equal(annotation({**ev, "talk": [(10.0, 11.0)]}, 10.0), f)
    assert annotation({"gaze_person": [(8.0, 30.0)]}, 10.0)["ann.gaze_person.since"] == 0


def test_axes_rotates_sensor_to_world():
    half = np.sqrt(0.5)
    R = axes(np.array([[1.0, 0, 0, 0], [half, 0, 0, half]]))
    np.testing.assert_allclose(R[0], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(R[1] @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_shuffle_keeps_each_dogs_pattern():
    dog, y = np.repeat(list("abcd"), 2), np.array([0, 1, 1, 1, 0, 0, 0, 1])
    s = shuffle(y, dog, np.arange(8), np.random.default_rng(1))
    assert sorted(map(tuple, s.reshape(4, 2))) == sorted(map(tuple, y.reshape(4, 2)))


def test_search_finds_the_informative_column():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 30)
    X = rng.normal(size=(60, 5))
    X[:, 3] += 3 * y
    folds = [{"train": np.setdiff1d(np.arange(60), t), "test": t} for t in np.arange(60).reshape(5, 12)]
    picked, auc = search(X, y, [folds], steps=2)
    assert picked[0] == 3 and auc > 0.9
