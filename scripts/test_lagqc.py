import math

from accstudy import durations
from jscompat import sin
from lagqc import peak


def test_正負の既知ラグを再検出し平坦な系列では推定しません():
    v = [sin(i * i) for i in range(500)]

    def shift(k):
        return [v[i - k] if 0 <= i - k < len(v) else math.nan for i in range(len(v))]

    for k in [-25, 0, 12]:
        p = peak(v, shift(k), 60, 440)
        assert p["k"] == k
        assert p["ok"]
    assert peak(v, [1] * len(v), 60, 440) is None
    assert not peak(v, shift(60), 60, 440)["ok"]


def test_短い区間と持続区間の端点空白末尾の処理を確認します():
    a = [[0, 0], [100, 1], [600, 1], [1100, 1], *[[2000 + i * 500, 2] for i in range(11)]]
    assert durations(a) == [3 / 15, 11 / 15]
    assert durations([[0, 1], [200, 0], [300, 1]]) == [2 / 3, 0]
