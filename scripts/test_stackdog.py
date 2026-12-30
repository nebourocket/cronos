from annotation_bcd import forest


def test_均衡抽出では分岐のない木の成功率は半分です():
    y = [0, 0, 0, 0, 0, 0, 0, 1, 1]
    x = [[1] for _ in y]
    assert forest(x, y, [0], 3, "balanced")([1]) == 0.5
    assert forest(x, y, [0], 3, "balancedExtra")([1]) == 0.5
    assert abs(forest(x, y, [0], 3, "extra")([1]) - 2 / 9) < 1e-10


def test_木の乱数を固定すると予測が一致します():
    x = [[i] for i in range(24)]
    for kind in ["rf", "extra", "balanced", "balancedExtra"]:
        def predict():
            f = forest(x, [int(i > 15) for (i,) in x], [0], 3, kind)
            return [f(v) for v in x]

        p = predict()
        assert p == predict()
        assert p[0] < p[-1]
