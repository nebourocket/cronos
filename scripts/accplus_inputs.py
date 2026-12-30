# accplus.py の入力を書き出します。犬の分割と注釈の読み取りは既存の実装をそのまま使います。
import json
import os
import sys

from annotation_bcd import extract, folds
from jscompat import js_min, stringify

data, out = sys.argv[1:3]
with open(os.path.join(data, "motion3/rows.json"), encoding="utf8") as f:
    rows = [{**r, "i": i} for i, r in enumerate(json.load(f))]


def ids(a):
    return [r["i"] for r in a if r.get("base")]


def split(g):
    return {"train": ids(g["train"]), "test": ids(g["test"])}


plan = [
    [
        {**split(s), "inner": [split(g) for g in folds(s["train"], 4, 950 + 5 * rep + i)]}
        for i, s in enumerate(folds(rows, 5, 94 + rep))
    ]
    for rep in range(40)
]


def merge(events):
    o = []
    for a, b in sorted(events, key=lambda e: e[0]):
        if o and a <= o[-1][1]:
            o[-1][1] = max(o[-1][1], b)
        else:
            o.append([a, b])
    return o


# 解放2秒前までの注視・鼻接地の時間割合と発話頻度です。
def describe(events):
    human, food, nose, talk, _, release = events
    end = js_min(*[(a + b) / 2 for a, b in release]) - 2000

    def frac(ev):
        s = 0
        for a, b in merge(ev):
            s = s + max(0, min(b, end) - a)
        return s / end

    return [frac(human), frac(food), frac(nose), (len([e for e in talk if e[0] < end]) * 60000) / end]


annotation = extract(os.environ.get("CRONOS_DATA") or "/mnt/c/cronos_data_edit", describe)
with open(out, "w", encoding="utf8") as f:
    f.write(stringify({"plan": plan, "annotation": annotation}))
