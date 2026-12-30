from accstudy import bouts, summarize
from jscompat import join, js_round


def recording(change):
    rows = ["OutputRate: 60", "SampleTimeFine,FreeAcc_X,FreeAcc_Y,FreeAcc_Z,Quat_W"]
    for i in range(121):
        a = change(i)
        if a is not None:
            rows.append(join([2000 + js_round((i * 10000) / 60), *a, i]))
    return "\n".join(rows)


def test_解放時点以降を含めず前後半の差と合成加速度を計算():
    a = summarize(recording(lambda i: [0, 0, 0] if i < 60 else [3, 4, 0] if i < 120 else [999, 999, 999]), 2)
    assert a["x"] == [2.5, 5, 0, 5]
    assert a["extra"][:3] == [5, 0.5, 0.9833]


def test_各半分で9割未満なら除外():
    assert summarize(recording(lambda i: None if 1 <= i < 8 else [1, 0, 0]), 2)["x"] is None
    assert summarize(recording(lambda i: None if 1 <= i < 7 else [1, 0, 0]), 2)["x"] is not None


def test_欠測の前後で加速度を差分しない():
    a = summarize(recording(lambda i: [1, 0, 0] if i < 58 else None if i < 62 else [-1, 0, 0]), 2)
    assert a["x"] == [1, 1, 0, 0]


def test_空白をまたぐ差分を除いた場合だけ変化の中央値がゼロになる():
    a = summarize(recording(lambda i: None if 57 <= i < 62 else [i if i < 58 else 100, 0, 0]), 2)
    assert a["x"][2] == 0


def test_閾値と同値を含め長い空白で持続を切り再開を数えない():
    assert bouts([[0, 0], [500, 1], [1000, 2], [1501, 3]]) == [0.75, 0.05, 600]
