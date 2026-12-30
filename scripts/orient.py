import json
import math
import os
from pathlib import Path

from annotation_bcd import bootstrap, extract, fit, foldMetrics, folds, group_by, metrics, tune
from jscompat import div, hypot, stringify


def read(f):
    with open(f + ".json", encoding="utf8") as fh:
        return json.load(fh)


data = read("inputs")
rows = extract(os.environ.get("CRONOS_DATA") or "/mnt/c/cronos_data_edit")
result = {
    "trials": len(rows),
    "success": len([d for d in rows if d["y"]]),
    "dogs": len({d["dog"] for d in rows}),
}


def mean(a):
    s = 0
    for x in a:
        s = s + x
    return div(s, len(a))


def sub(a, b):
    return [x - b[j] for j, x in enumerate(a)]


def norm(a):
    return hypot(*a)


def cos(a, b):
    s = 0
    for j, x in enumerate(a):
        s = s + x * b[j]
    return div(div(s, norm(a)), norm(b))


settings = {
    "confidence": 0.3,
    "overlap": 0.025,
    "tailConfidence": 0.1,
    "minSeconds": 0.5,
    "dogLength": 0.005,
    "humanLength": 0.003,
}
result["settings"] = settings
# 目視判定は撮影時の各試行・フレームに対応します。
checks = []
with open(Path(__file__).resolve().parent / "orient_review.csv", encoding="utf8", newline="") as _f:
    _review = _f.read()
for l in _review.strip().split("\n")[1:]:
    session, phase, cam, frame, status = (l.split(",") + [None] * 5)[:5]
    checks.append({"session": session, "phase": phase, "cam": cam, "frame": float(frame), "status": status})
series = {"raw": [], "clean": []}
features = []
assert len(rows) == len(data)
for d in data:
    row = rows[d["id"]]
    assert row["session"] == d["session"]
    assert row["phase"] == d["phase"]
    video = read(d["base"] + "_pose_rtmw3d.manifest")["video"]
    w, fps = video["width"], video["fps"]
    samples = []
    for frame in read("raw/" + str(d["id"])):
        i, t, id, n, b, c, l, r = frame[:8]
        score, tail = frame[10], frame[11]
        assert (
            t >= 0
            and t < d["r"]
            and any(
                i >= start and i <= (math.inf if end is None else end) and id == k and k in (1, 2)
                for start, end, k in d["ids"]
            )
        )
        if not c or not l or not r:
            continue
        dog = sub(b, n)
        human = sub(c, [(x + r[k]) / 2 for k, x in enumerate(l)])
        line = sub(c, b)
        if norm(dog) < w * settings["dogLength"] or norm(human) < w * settings["humanLength"] or not norm(line):
            continue
        base = [tail["x"], tail["y"]]
        clean = (
            score >= settings["confidence"]
            and norm(line) >= settings["overlap"] * w
            and (tail["score"] < settings["tailConfidence"] or norm(sub(b, base)) > norm(sub(n, base)))
        )
        for q in checks:
            if q["session"] == d["session"] and q["phase"] == d["phase"] and q["cam"] == d["cam"] and q["frame"] == i:
                q["clean"] = clean
        samples.append(
            {
                "clean": clean,
                "dog": row["dog"],
                "y": int(any(a <= t * 1000 and t * 1000 < b for a, b in [*d["human"], *d["food"]])),
                "toward": cos(dog, line),
                "opposite": -cos(dog, human),
            }
        )
    entry = {}
    for key in series:
        a = [s for s in samples if key == "raw" or s["clean"]]
        ok = len(a) >= fps * settings["minSeconds"]
        if ok:
            series[key] += a
        entry[key] = mean([s["toward"] for s in a]) if ok else None
    features.append(entry)
assert all(isinstance(x.get("clean"), bool) for x in checks)
result["checks"] = checks
result["features"] = features
for key, a in series.items():
    pairs = []
    for g in group_by(a, lambda d: d["dog"]).values():
        values = [metrics([{"p": d[k], "y": d["y"]} for d in g])["roc_auc"] for k in ("opposite", "toward")]
        if None not in values:
            pairs.append(values)
    result[key] = {
        "frames": len(a),
        "trials": len([d for d in features if d[key] is not None]),
        "dogs": len(pairs),
        "opposite": mean([p[0] for p in pairs]),
        "toward": mean([p[1] for p in pairs]),
        "wins": len([1 for x, y in pairs if y > x]),
    }
runs = []
predictions = []
fits = []
for set_ in ("B", "raw", "clean"):
    n = 4 if set_ == "B" else 5
    input = [{**r, "x": r["x"][:4] + ([] if set_ == "B" else [features[i][set_]])} for i, r in enumerate(rows)]
    outer = folds(input, 5, 94)
    for model in ("elastic_net", "ensemble"):
        oof = []
        for i, g in enumerate(outer):
            train, test = g["train"], g["test"]
            inner = folds(train, 4, 950 + i)
            for s in [g, *inner]:
                assert all(all(b["dog"] != a["dog"] for b in s["test"]) for a in s["train"])
            hp = tune(inner, n, model)
            f = fit(train, n, hp)
            fits.append({"set": set_, "model": model, "fold": i + 1, "hp": hp, "w": f.w})
            for t in test:
                d = {k: v for k, v in t.items() if k != "x"}
                oof.append({**d, "set": set_, "model": model, "fold": i + 1, "p": f.predict({"x": t["x"]})})
        predictions += oof
        runs.append(
            {
                "set": set_,
                "model": model,
                "pooled": foldMetrics(oof),
                "groups": group_by(oof, lambda r: r["dog"]),
                "samples": [],
            }
        )
bootstrap(runs, lambda name, values: result.__setitem__(name, values))
result["fits"] = fits
result["metrics"] = [{"set": r["set"], "model": r["model"], **r["pooled"]} for r in runs]
with open("predictions.json", "w", encoding="utf8") as f:
    f.write(stringify(predictions))
with open("results.json", "w", encoding="utf8") as f:
    f.write(stringify(result, 2))
