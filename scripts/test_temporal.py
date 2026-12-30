import math

from accstudy import temporal
from jscompat import js_round, sin
from lagfit import alternative, edgeContrast


def test_低加速度区間を欠測で分け端の標本を含めます():
    x = temporal([[0, 0], [500, 0], [1001, 0], [1201, 0], [1401, 1], [1601, 0]])
    assert x[0] == 0.05
    assert abs(x[1] - 0.07 / 3) < 1e-10
    assert x[2] is None
    assert x[4] is None


def test_上向き通過の間隔を測り空白をまたぐ間隔は除外します():
    a = [[i * 100, x] for i, x in enumerate([0, 1, 0, 1, 0, 0, 0, 1])]
    assert temporal([*a, [2000, 0], [2100, 1]])[2] == 1 / 3


def test_直線の傾き半秒の相関と定数系列を区別します():
    a = [[i * 167, 1 + (i * 167) / 10000] for i in range(60)]
    x = temporal(a)
    assert abs(x[3] - 1) < 1e-10 and abs(x[4] - 1) < 1e-10
    assert temporal([[t, 1] for t, _ in a]) == [0, 0, None, 0, None]
    assert temporal([[i * 200, m] for i, (t, m) in enumerate(a)])[4] is None


def test_指定した標本差で正弦波の半周期と一周期を区別し欠測はまたぎません():
    a = [[js_round((10000 * i) / 60), 2 + sin((2 * math.pi * i) / 30)] for i in range(120)]
    assert abs(temporal(a, 15)[4] + 1) < 1e-10
    assert abs(temporal(a, 30)[4] - 1) < 1e-10
    assert temporal(a[:10] + a[90:100], 15)[4] is None


def test_試行内の強さが一様に変わっても相対閾値の集計は一致します():
    a = [[0, 0], [500, 1], [1000, 2], [1500, 3], [2000, 0]]
    b = [[t, m * 3] for t, m in a]
    assert alternative(a, 1, "relative") == alternative(b, 3, "relative")
    assert alternative(a, 1, "relative") == alternative(a, 1, 2)
    assert alternative(a, 1, 2)[0] == 0.4


def test_両端の差に終点は含めず標本不足なら欠測にします():
    a = [[js_round((i * 10000) / 60), 0 if i < 180 else 100 if i == 360 else 2] for i in range(361)]
    assert edgeContrast(a, 6) == [2, 1]
    assert edgeContrast(a[:340], 6) == [None, None]
