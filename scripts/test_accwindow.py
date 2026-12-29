import numpy as np

from accwindow import turn_speed


def test_turn_speed_wraps_and_ignores_id_change():
    t = np.arange(0, 4, 0.05)
    angle = (np.radians(90) * t + np.pi) % (2 * np.pi) - np.pi
    who = (t >= 2).astype(int)
    s = turn_speed(t, angle, who)
    np.testing.assert_allclose(s[np.isfinite(s)], 90)
    assert np.isnan(s[(t >= 2) & (t < 2.15)]).all() and np.isfinite(s[t > 2.25]).all()
