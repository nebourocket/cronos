import numpy as np

from accreact import corr, events, macro_f1, rocket


def test_events_stop_at_end(tmp_path):
    slots = "".join(f'<TIME_SLOT TIME_SLOT_ID="t{i}" TIME_VALUE="{v}"/>' for i, v in enumerate([1000, 9000, 6000, 7000]))
    note = '<A TIME_SLOT_REF1="{}" TIME_SLOT_REF2="{}"><ANNOTATION_VALUE>X</ANNOTATION_VALUE>'
    path = tmp_path / "a.eaf"
    path.write_text(slots + note.format("t0", "t1") + note.format("t2", "t3"))
    assert events(path, 5.0)["X"] == [(1.0, 5.0)]


def test_small_helpers():
    assert np.isnan(corr(np.ones(20), np.arange(20.0)))
    assert macro_f1(np.array([0, 1]), np.array([0.1, 0.9])) == 1
    x = np.random.default_rng(1).normal(size=(300, 2))
    assert len(rocket(x, 5)) == 10 and rocket(x, 5) == rocket(x, 5)
