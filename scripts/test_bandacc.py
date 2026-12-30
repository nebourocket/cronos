import math

from bandacc import spectrum
from jscompat import js_round, sin


def signal(hz, n):
    return [[js_round((i * 10000) / 60), 2 + sin((2 * math.pi * hz * i) / 60)] for i in range(n)]


def test_既知の正弦波の帯域パワーと周期を復元します():
    for j, hz in enumerate([1, 3, 7]):
        s = spectrum(signal(hz, 240))
        assert s["windows"] == 3
        assert s["x"][3] == 1 / hz
        assert abs(s["x"][j] - 0.5) < 1e-10


def test_欠測をまたぐ窓を使わず一定信号では周期を欠測とします():
    a = signal(0, 180)
    assert spectrum(a)["x"] == [0, 0, 0, None]
    del a[90]
    assert spectrum(a) == {"windows": 0, "x": [None, None, None, None]}
