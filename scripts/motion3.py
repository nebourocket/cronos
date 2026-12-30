import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from accstudy import summarize
from annotation_bcd import bootstrap, extract, fit, foldMetrics, folds, group_by, tune
from jscompat import div, finite, hypot, js_min, js_round, stringify, table

rootDir = Path(__file__).resolve().parent.parent
data = (rootDir.parent.parent.parent if rootDir.parent.name == "worktrees" else rootDir) / "data/others"


def read(name):
    return json.loads((data / "orient" / (name + ".json")).read_text(encoding="utf8"))


models = ["elastic_net", "ensemble"]
choices = [
    "baseline",
    "axes",
    "pattern",
    "pose",
    "minus",
    "plus",
    "both",
    "all",
    "early",
    "earlyAll",
]


def mean(a):
    s = 0
    for x in a:
        s = s + x
    return div(s, len(a))


def rms(a):
    return math.sqrt(mean([x * x for x in a]))


# 低活動を連続して観測した後の再開を数えます。欠測を跨ぎません。
def patterns(samples):
    start = None
    prev = None
    count = slow = fast = n = 0
    for t, m in samples:
        if not prev or t - prev[0] > 500:
            start = None
        else:
            rate = div(abs(m - prev[1]) * 10000, t - prev[0])
            n += 1
            fast += rate >= 20
            slow += rate < 2
        if m < 1:
            if start is None:
                start = t
        else:
            if start is not None and prev[0] - start >= 5000:
                count += 1
            start = None
        prev = [t, m]
    return [div(fast, n), div(slow, n), (count * 3600) / len(samples)]


def sub(a, b):
    return [v - b[i] for i, v in enumerate(a)]


def norm(a):
    return hypot(*a)


def cos(a, b):
    return div(div(a[0] * b[0] + a[1] * b[1], norm(a)), norm(b))


# 画像平面上の方向と、同一IDの両端の体幹中点の変位を使います。
def posture(d, end, offset=0):
    with open(d["base"] + "_pose_rtmw3d.manifest.json", encoding="utf8") as f:
        video = json.load(f)["video"]
    w, fps = video["width"], video["fps"]
    head = []
    body = []
    speed = []
    track = {}
    for frame in read("raw/" + str(d["id"])):
        i, t, id, n, b, c = frame[:6]
        score, tail = frame[10], frame[11]
        if t + offset < 0 or t + offset >= end or not c or score < 0.3 or tail["score"] < 0.1:
            continue
        a = [tail["x"], tail["y"]]
        h = sub(b, n)
        v = sub(n, a)
        line = sub(c, b)
        if norm(h) < 0.005 * w or norm(v) < 0.005 * w or norm(line) < 0.025 * w or norm(sub(b, a)) <= norm(v):
            continue
        head.append(cos(h, line))
        body.append(cos(v, line))
        mid = [(x + a[j]) / 2 for j, x in enumerate(n)]
        p = track.get(i - js_round(fps / 5))
        if p and p["id"] == id and abs(t - p["t"] - 0.2) < 0.04:
            speed.append(norm(sub(mid, p["mid"])) / w / (t - p["t"]))
        track[i] = {"mid": mid, "t": t, "id": id}
    return [mean(x) if len(x) >= fps * 0.5 else None for x in (head, body, speed)]


def inputs():
    dir = os.environ.get("CRONOS_DATA") or "/mnt/c/cronos_data_edit"
    meta = read("inputs")
    out = []
    for i, e in enumerate(extract(dir, lambda e: js_min(*[(a + b) / 2000 for a, b in e[5]]))):
        session, phase, x = e["session"], e["phase"], e["x"]
        row = {"session": session, "phase": phase, "dog": e["dog"], "y": e["y"]}
        out.append(row)
        if re.fullmatch(r"S00[1-4]", session) or (session == "S013" and phase == "PHASE2"):
            continue
        with open(os.path.join(dir, "CRONOS_SESSION", session, phase, "movella_dot.csv"), encoding="utf8") as f:
            csv = f.read()
        assert "Sensor fusion Mode" in csv
        d = meta[i]
        assert d["session"] == session and d["phase"] == phase and d["r"] == x
        for guard in (2, 3):
            vectors = []
            a = summarize(csv, x - guard, False, [30], vectors)
            if not a["x"]:
                assert guard == 2
                break
            base = [*a["x"], *a["extra"], *a["duration"], *a["correlations"]]
            axes = [rms([v[2] for v in vectors]), rms([hypot(u, v) for u, v, _ in vectors])]
            pattern = patterns(a["samples"])
            pose = posture(d, x - guard)
            all_ = [*base, *axes, *pattern, *pose]
            assert all(v is None or finite(v) for v in all_)
            if guard == 2:
                row.update(
                    {
                        "base": base,
                        "baseline": base,
                        "axes": [*base, *axes],
                        "pattern": [*base, *pattern],
                        "pose": [*base, *pose],
                        "minus": [*base, *posture(d, x - guard, -1)],
                        "plus": [*base, *posture(d, x - guard, 1)],
                        "both": [*base, *axes, *pattern],
                        "all": all_,
                    }
                )
            else:
                row.update({"early": base, "earlyAll": all_})
    return out


def evaluate(rows, choice):
    def subset(s):
        return {k: [{**r, "x": r[choice]} for r in s[k] if r.get("base")] for k in ("train", "test")}

    out = []
    for i, s in enumerate(folds(rows, 5, 94)):
        inner = [subset(g) for g in folds(s["train"], 4, 950 + i)]
        outer = subset(s)
        for g in [outer, *inner]:
            assert all(all(t["dog"] != r["dog"] for t in g["train"]) for r in g["test"])
        fold = []
        for model in models:
            n = len(outer["train"][0]["x"])
            hp = tune(inner, n, model)
            f = fit(outer["train"], n, hp)
            fold.append({"hp": hp, "w": f.w, "scores": [f.predict(r) for r in outer["test"]]})
        out.append(fold)
    return out


def main():
    rows = inputs()
    with ProcessPoolExecutor(max_workers=len(choices)) as pool:
        candidates = list(pool.map(evaluate, [rows] * len(choices), choices))
    runs = []
    predictions = []
    outer = folds(rows, 5, 94)
    for k, set_ in enumerate(choices):
        for j, model in enumerate(models):
            oof = []
            for i, s in enumerate(outer):
                for t, r in enumerate([r for r in s["test"] if r.get("base")]):
                    oof.append(
                        {
                            "set": set_,
                            "model": model,
                            "session": r["session"],
                            "phase": r["phase"],
                            "dog": r["dog"],
                            "y": r["y"],
                            "fold": i + 1,
                            "p": candidates[k][i][j]["scores"][t],
                        }
                    )
            assert len(oof) == len([r for r in rows if r.get("base")])
            predictions += oof
            runs.append(
                {
                    "set": set_,
                    "model": model,
                    "pooled": foldMetrics(oof),
                    "groups": group_by(oof, lambda d: d["dog"]),
                    "samples": [],
                }
            )
    result = {
        "guards": [2, 3],
        "choices": choices,
        "models": models,
        "candidates": candidates,
        "metrics": [{"set": r["set"], "model": r["model"], **r["pooled"]} for r in runs],
    }
    bootstrap(runs, lambda k, v: result.__setitem__(k, v))
    out = data / "motion3"
    out.mkdir(parents=True, exist_ok=True)
    for key, val in {"result": result, "predictions": predictions, "rows": rows}.items():
        (out / (key + ".json")).write_text(stringify(val, 2), encoding="utf8")
    table(result["metrics"])


if __name__ == "__main__":
    main()
