import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from annotation_bcd import fit, foldMetrics, folds, forest, group_by, scale, tune
from jscompat import add, div, finite, gt, imul, js_max, js_min, stringify, table

rootDir = Path(__file__).resolve().parent.parent
data = (rootDir.parent.parent.parent if rootDir.parent.name == "worktrees" else rootDir) / "data/others"
out = data / "repeatdog"
out.mkdir(parents=True, exist_ok=True)


def save(k, v):
    (out / (k + ".json")).write_text(stringify(v, 2), encoding="utf8")


def read(k):
    return json.loads((data / (k + ".json")).read_text(encoding="utf8"))


rows = read("motion3/rows")
observed = [r for r in rows if r.get("base")]
assert len(observed) == 116
qc = read("lagqc/result")
for r in observed:
    q = next(d for d in qc if d["session"] == r["session"] and d["phase"] == r["phase"])
    assert q["unknown"] and abs(q["durationDiff"]) < 0.04 and len(r["base"]) == 11
all_ = list(range(11))
sets = [all_, all_[:10], [0, 1, 2, 3, 4, 10], all_[5:]]
grid = []
for kind in ("balanced", "balancedExtra"):
    for depth in (3, 2, 5):
        for set_, cols in enumerate(sets):
            grid.append({"kind": kind, "depth": depth, "set": set_, "cols": cols})


def subset(g):
    train, test = g["train"], g["test"]
    assert all(all(d["dog"] != r["dog"] for d in train) for r in test)
    return {"train": [r for r in train if r.get("base")], "test": [r for r in test if r.get("base")]}


def predict(g, h, treesN=100):
    cols = h["cols"]

    def row(r):
        return {"x": [r["base"][j] for j in cols], "y": r["y"]}

    a = [row(r) for r in g["train"]]
    tr = scale(a, len(cols))
    f = forest([tr(d) for d in a], [d["y"] for d in a], list(range(len(cols))), h["depth"], h["kind"], 940, treesN)
    return [f(tr(row(d))) for d in g["test"]]


def _index(a, x):
    """Array.prototype.indexOf と同じく同一の物を探します。"""
    return next((i for i, v in enumerate(a) if v is x), -1)


def repeat(rep):
    out = []
    for i, s in enumerate(folds(rows, 5, 94 + rep)):
        outer = subset(s)
        inner = [subset(g) for g in folds(s["train"], 4, 950 + 5 * rep + i)]
        auc = []
        for h in grid:
            val = []
            for fold, g in enumerate(inner):
                val += [{"p": p, "y": g["test"][j]["y"], "fold": fold} for j, p in enumerate(predict(g, h))]
            auc.append(foldMetrics(val)["roc_auc"])
        assert all(finite(v) for v in auc)

        def best(indices):
            k = indices[0]
            for j in indices[1:]:
                if auc[j] > auc[k]:
                    k = j
            return k

        rf = best(list(range(len(grid)))[:12])
        extra = best(list(range(len(grid)))[12:])
        chosen = best([rf, extra])
        scores = {}
        for k in dict.fromkeys([0, 12, rf, extra]):
            scores[k] = predict(outer, grid[k])
        en = fit([{"x": r["base"], "y": r["y"]} for r in outer["train"]], 11, {"lambda": 0.05, "alpha": 0.25})
        bigRF = predict(outer, grid[0], 1000)
        bigET = predict(outer, grid[12], 1000)
        previous = late(outer, inner)
        predictions = [
            {
                "id": _index(observed, r),
                "dog": r["dog"],
                "y": r["y"],
                "fold": i + 1,
                "bigRF": bigRF[j],
                "bigET": bigET[j],
                "bigMix": (bigRF[j] + bigET[j]) / 2,
                "fixedMix": (scores[0][j] + scores[12][j]) / 2,
                "previous": previous[j],
                "hybrid": (bigRF[j] + previous[j]) / 2,
                "baseline": scores[0][j],
                "extra": scores[12][j],
                "en": en.predict({"x": r["base"]}),
                "rfTune": scores[rf][j],
                "extraTune": scores[extra][j],
                "selected": scores[chosen][j],
                "average": (scores[rf][j] + scores[extra][j]) / 2,
            }
            for j, r in enumerate(outer["test"])
        ]
        out.append({"auc": auc, "rf": rf, "extra": extra, "chosen": chosen, "predictions": predictions})
    return out


# 既報の加速度・体幹速度統合も同じ反復で学習し直します。
def late(outer, inner):
    branches = []
    for get in (lambda r: r["base"], lambda r: r["pose"][-1:]):

        def subset(s, get=get):
            return {k: [{"x": get(r), "y": r["y"]} for r in s[k]] for k in ("train", "test")}

        cv = [subset(g) for g in inner]
        n = len(get(outer["train"][0]))
        hp = tune(cv, n, "elastic_net")

        def apply(s, n=n, hp=hp):
            f = fit(s["train"], n, hp)
            return [f.predict(d) for d in s["test"]]

        val = []
        for fold, s in enumerate(cv):
            val += [{"fold": fold, "p": p, "y": s["test"][j]["y"]} for j, p in enumerate(apply(s))]
        branches.append({"val": val, "scores": apply(subset(outer))})
    a, b = branches

    def mix(u, v, t):
        return (1 - t) * u + t * v

    def score(t):
        return foldMetrics([{**r, "p": mix(r["p"], b["val"][i]["p"], t)} for i, r in enumerate(a["val"])])["roc_auc"]

    t = 0
    for v in (0.125, 0.25, 0.5):
        if gt(score(v), score(t)):
            t = v
    return [mix(p, b["scores"][j], t) for j, p in enumerate(a["scores"])]


def mean(a):
    return div(add(a), len(a))


def main():
    with ProcessPoolExecutor(max_workers=10) as pool:
        runs = list(pool.map(repeat, range(10)))
    save("runs", runs)
    save("grid", grid)
    # 同じ犬の抽出回数を全反復・全条件に共通にし、反復平均の差を評価します。
    runs = [[p for g in r for p in g["predictions"]] for r in read("repeatdog/runs")]
    methods = [
        "baseline",
        "extra",
        "en",
        "rfTune",
        "extraTune",
        "selected",
        "average",
        "fixedMix",
        "bigRF",
        "bigET",
        "bigMix",
        "previous",
        "hybrid",
    ]
    dogs = list(dict.fromkeys(r["dog"] for r in observed))
    metrics = []
    for k in methods:
        scores = [[{"fold": d["fold"], "dog": d["dog"], "y": d["y"], "p": d[k]} for d in r] for r in runs]
        stats = [foldMetrics(s) for s in scores]
        groups = [group_by(r, lambda d: d["dog"]) for r in scores]
        seed = 9494
        boot = []
        for _ in range(2000):
            sample = []
            for _ in dogs:
                seed = (imul(seed, 1664525) + 1013904223) & 0xFFFFFFFF
                sample.append(dogs[math.floor((seed / 4294967296) * len(dogs))])
            values = [foldMetrics([x for d in sample for x in g[d]])["roc_auc"] for g in groups]
            boot.append(mean(values) if all(finite(v) for v in values) else None)
        metrics.append({"k": k, "stats": stats, "boot": boot})

    def ci(a):
        v = sorted(x for x in a if finite(x))

        def q(t):
            if not v:
                return math.nan
            i = t * (len(v) - 1)
            j = math.floor(i)
            return v[j] + (i - j) * (v[math.ceil(i)] - v[j])

        return [q(0.025), q(0.975), len(v)]

    results = []
    for m in metrics:
        k, stats, boot = m["k"], m["stats"], m["boot"]
        vals = [s["roc_auc"] for s in stats]
        avg = {key: mean([s[key] for s in stats]) for key in ("roc_auc", "macro_f1", "balanced_accuracy", "ap")}
        results.append(
            {
                "k": k,
                **avg,
                "min": js_min(*vals),
                "max": js_max(*vals),
                "first": vals[0],
                "ci": ci(boot),
                "delta": avg["roc_auc"] - mean([s["roc_auc"] for s in metrics[0]["stats"]]),
                "paired": ci(
                    [
                        None if v is None or metrics[0]["boot"][i] is None else v - metrics[0]["boot"][i]
                        for i, v in enumerate(boot)
                    ]
                ),
            }
        )
    save("result", results)
    save("metrics", [{"k": m["k"], "stats": m["stats"]} for m in metrics])
    table(
        [
            {
                "k": r["k"],
                "roc_auc": r["roc_auc"],
                "min": r["min"],
                "max": r["max"],
                "macro_f1": r["macro_f1"],
                "delta": r["delta"],
            }
            for r in results
        ]
    )


if __name__ == "__main__":
    main()
