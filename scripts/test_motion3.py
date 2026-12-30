from motion3 import patterns


def test_低活動が05秒続いた直後に再開した場合だけ数えます():
    low = [[i * 500, 0] for i in range(11)]
    assert patterns([*low, [5500, 1]]) == [1 / 11, 10 / 11, 300]
    assert patterns([*low, [5501, 1]])[2] == 0
    assert patterns([*low[1:], [5500, 1]])[2] == 0
