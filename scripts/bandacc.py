# 60 Hzの連続した2秒窓を使い、欠測箇所では窓を作り直します。
import math

from jscompat import cos, js_max, sin

N = 120
hann = [(1 - cos((2 * math.pi * i) / N)) / 2 for i in range(N)]
_s = 0
for _v in hann:
    _s = _s + _v * _v
scale = 2 / (N * _s)
basis = [
    [[h * cos((2 * math.pi * i * (k + 1)) / N), h * sin((2 * math.pi * i * (k + 1)) / N)] for i, h in enumerate(hann)]
    for k in range(19)
]


def spectrum(samples):
    power = [0] * len(basis)
    windows = 0
    start = 0
    for i in range(len(samples)):
        if i and abs(samples[i][0] - samples[i - 1][0] - 10000 / 60) > 10:
            start = i
        if i - start + 1 < N:
            continue
        a = [x[1] for x in samples[start : i + 1]]
        mean = 0
        for v in a:
            mean = mean + v
        mean = mean / N
        for k, wave in enumerate(basis):
            re = 0
            im = 0
            for j in range(N):
                re += (a[j] - mean) * wave[j][0]
                im += (a[j] - mean) * wave[j][1]
            power[k] += scale * (re * re + im * im)
        windows += 1
        start += N // 2
    if not windows:
        return {"windows": windows, "x": [None, None, None, None]}

    def band(a, b):
        s = 0
        for v in power[a:b]:
            s = s + v
        return s / windows

    peak = js_max(*power)
    return {
        "windows": windows,
        "x": [band(0, 3), band(3, 9), band(9, 19), 2 / (power.index(peak) + 1) if peak else None],
    }
