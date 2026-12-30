import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from accstudy import bouts, durations, summarize
from annotation_bcd import bootstrap, extract, fit, foldMetrics, folds, group_by, tune
from jscompat import UNDEFINED, js_min, log1p, sign, stringify, table

lags = [30, 6, 15, 45, 60]
guard = 2
models = ["elastic_net", "ensemble"]
choices = [{"lag": lag, "index": index, "log": log} for log in (False, True) for index, lag in enumerate(lags)]
thresholds = [0.5, 1.5, 2, "relative"]
choices += [
    {"multi": True},
    *[{"threshold": threshold} for threshold in thresholds],
    {"rfWeight": 0.25},
    {"rfWeight": 0.75},
    {"edge": True},
]


def alternative(samples, median, threshold):
    level = 2 * median if threshold == "relative" else threshold
    assert level > 0
    scaled = [[t, v / level] for t, v in samples]
    return [*bouts(scaled), *durations(scaled)]


def inputs():
    dir = os.environ.get("CRONOS_DATA") or "/mnt/c/cronos_data_edit"
    all_ = extract(dir, lambda e: js_min(*[(a + b) / 2000 for a, b in e[5]]))
    out = []
    for d in all_:
        session, phase, x = d["session"], d["phase"], d["x"]
        row = {"session": session, "phase": phase, "dog": d["dog"], "y": d["y"]}
        if re.fullmatch(r"S00[1-4]", session) or (session == "S013" and phase == "PHASE2"):
            out.append(row)
            continue
        with open(os.path.join(dir, "CRONOS_SESSION", session, phase, "movella_dot.csv"), encoding="utf8") as f:
            csv = f.read()
        a = summarize(csv, x - guard, False, lags)
        if not a["x"]:
            out.append(row)
            continue
        out.append(
            {
                **row,
                "base": [*a["x"], *a["extra"], *a["duration"]],
                "corr": a["correlations"],
                "edge": edgeContrast(a["samples"], x - guard),
                "alternative": [alternative(a["samples"], a["x"][0], t) for t in thresholds],
            }
        )
    return out


# 各候補の学習と評価を別々に行い、候補の選択には内側の指標だけを使います。
def evaluate(rows, choice):
    index = choice.get("index", 0)
    log, multi, threshold = choice.get("log"), choice.get("multi"), choice.get("threshold")

    def features(r):
        base = [*r["base"][:5], *r["alternative"][thresholds.index(threshold)]] if threshold else r["base"]
        x = [sign(v) * log1p(abs(v)) if log and j in (0, 1, 2, 3, 4, 6, 7) else v for j, v in enumerate(base)]
        return [*x, *(r["corr"] if multi else [r["corr"][index]]), *(r["edge"] if choice.get("edge") else [])]

    def subset(s):
        return {k: [{**r, "x": features(r)} for r in s[k] if r.get("base")] for k in ("train", "test")}

    out = []
    for i, s in enumerate(folds(rows, 5, 94)):
        inner = [subset(g) for g in folds(s["train"], 4, 950 + i)]
        outer = subset(s)
        for g in [outer, *inner]:
            assert all(all(t["dog"] != r["dog"] for t in g["train"]) for r in g["test"])
        fold = []
        for model in models:
            n = len(outer["train"][0]["x"])
            hp = tune(inner, n, model, choice.get("rfWeight", UNDEFINED))
            f = fit(outer["train"], n, hp)
            fold.append({"hp": hp, "w": f.w, "scores": [f.predict(r) for r in outer["test"]]})
        out.append(fold)
    return out


# 観察区間の両端で活動量を比較します。標本不足の窓は補完対象です。
def edgeContrast(samples, end):
    if end < 6:
        return [None, None]
    a = []
    b = []
    for tick, m in samples:
        t = (tick - samples[0][0]) / 10000
        if t < 3:
            a.append(m)
        if t >= end - 3 and t < end:
            b.append(m)
    if min(len(a), len(b)) < 162:
        return [None, None]

    def mean(x):
        s = 0
        for v in x:
            s = s + v
        return s / len(x)

    def active(x):
        return len([v for v in x if v >= 1]) / len(x)

    return [mean(b) - mean(a), active(b) - active(a)]


def main():
    rows = inputs()
    with ProcessPoolExecutor(max_workers=len(choices)) as pool:
        candidates = list(pool.map(evaluate, [rows] * len(choices), choices))
    runs = []
    predictions = []
    fits = []
    outer = folds(rows, 5, 94)
    for set_ in [
        "baseline",
        "lag",
        "log",
        "joint",
        "average",
        "multi",
        "relative",
        "cut",
        "blend",
        "mix",
        "fixedLog",
        "edge",
    ]:
        for j, model in enumerate(models):
            if set_ == "mix" and model != "ensemble":
                continue
            oof = []
            for i, s in enumerate(outer):
                options = [{"k": k, **c[i][j]} for k, c in enumerate(candidates)]

                def allowed_(o):
                    k = o["k"]
                    c = choices[k]
                    if set_ == "edge":
                        return c.get("edge")
                    if c.get("edge"):
                        return False
                    if set_ == "fixedLog":
                        return k == 5
                    if set_ == "mix":
                        return k == 0 or "rfWeight" in c
                    if "rfWeight" in c:
                        return False
                    if set_ == "multi":
                        return c.get("multi")
                    if set_ == "relative":
                        return c.get("threshold") == "relative"
                    if set_ == "cut" or set_ == "blend":
                        return k == 0 or "threshold" in c
                    if c.get("multi") or c.get("threshold"):
                        return False
                    if set_ == "baseline":
                        return k == 0
                    if set_ == "lag":
                        return not c.get("log")
                    if set_ == "log":
                        return c.get("log")
                    return True

                allowed = [o for o in options if allowed_(o)]
                if set_ == "average" or set_ == "blend":
                    picked = allowed
                else:
                    best = allowed[0]
                    for b in allowed[1:]:
                        if b["hp"]["inner_auc"] > best["hp"]["inner_auc"]:
                            best = b
                    picked = [best]
                fits.append({"set": set_, "model": model, "fold": i + 1, "indices": [x["k"] for x in picked]})
                for t, r in enumerate([r for r in s["test"] if r.get("base")]):
                    p = 0
                    for c in picked:
                        p = p + c["scores"][t]
                    oof.append(
                        {
                            "set": set_,
                            "model": model,
                            "session": r["session"],
                            "phase": r["phase"],
                            "dog": r["dog"],
                            "y": r["y"],
                            "fold": i + 1,
                            "p": p / len(picked),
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
        "guard": guard,
        "choices": choices,
        "models": models,
        "fits": fits,
        "candidates": candidates,
        "metrics": [{"set": r["set"], "model": r["model"], **r["pooled"]} for r in runs],
    }
    bootstrap(runs, lambda k, v: result.__setitem__(k, v))
    root = Path(__file__).resolve().parent.parent
    out = (root.parent.parent.parent if root.parent.name == "worktrees" else root) / "data/others/lagfit"
    out.mkdir(parents=True, exist_ok=True)
    for key, val in {"result": result, "predictions": predictions, "rows": rows}.items():
        (out / (key + ".json")).write_text(stringify(val, 2), encoding="utf8")
    table(result["metrics"])


if __name__ == "__main__":
    main()
