import json
import sys
from pathlib import Path

from annotation_bcd import bootstrap, foldMetrics, folds, forest, group_by, scale
from jscompat import finite, stringify, table

rootDir = Path(__file__).resolve().parent.parent
data = (rootDir.parent.parent.parent if rootDir.parent.name == "worktrees" else rootDir) / "data/others"
out = data / "stackdog"
out.mkdir(parents=True, exist_ok=True)


def save(k, v):
    (out / (k + ".json")).write_text(stringify(v, 2), encoding="utf8")


def read(k):
    return json.loads((data / (k + ".json")).read_text(encoding="utf8"))


rows = read("motion3/rows")
qc = read("lagqc/result")
old = read("latepose/predictions")
examples = [r for r in rows if r.get("base")]
assert len(examples) == 116


def key(r):
    return r["session"] + "/" + r["phase"]


def _index(a, x):
    """Array.prototype.indexOf と同じく同一の物を探します。"""
    return next((i for i, v in enumerate(a) if v is x), -1)


def ids(part):
    return [_index(examples, r) for r in part if r.get("base")]


def split(g):
    train, test = g["train"], g["test"]
    assert all(all(t["dog"] != r["dog"] for t in train) for r in test)
    return {"train": ids(train), "test": ids(test)}


plan = [
    {**split(s), "inner": [split(g) for g in folds(s["train"], 4, 950 + i)]} for i, s in enumerate(folds(rows, 5, 94))
]
X = []
for r in examples:
    q = next(d for d in qc if key(d) == key(r))
    assert q["unknown"] and abs(q["durationDiff"]) < 0.04
    assert len(r["base"]) == 11
    X.append([*r["base"], *r["pose"][-3:]])
y = [r["y"] for r in examples]
input = {"X": X, "y": y, "plan": plan}
if len(sys.argv) > 1 and sys.argv[1] == "prepare":
    save("input", input)
else:
    assert read("stackdog/input") == input
    predictions = []
    runs = []

    def add(set_, scores):
        assert len(scores) == 116
        oof = []
        for i, s in enumerate(plan):
            for j in s["test"]:
                e = examples[j]
                p = scores[j]
                assert finite(p) and p >= 0 and p <= 1
                oof.append(
                    {
                        "set": set_,
                        "session": e["session"],
                        "phase": e["phase"],
                        "dog": e["dog"],
                        "y": e["y"],
                        "fold": i + 1,
                        "p": p,
                    }
                )
        predictions.extend(oof)
        runs.append(
            {
                "set": set_,
                "model": "comparison",
                "pooled": foldMetrics(oof),
                "groups": group_by(oof, lambda d: d["dog"]),
                "samples": [],
            }
        )

    for name, set_, model in [["previous", "speedTuned", "elastic_net"], ["acc", "baseline", "ensemble"]]:
        base = [r for r in old if r["set"] == set_ and r["model"] == model]
        scores = []
        for j, d in enumerate(examples):
            p = next(r for r in base if key(r) == key(d))
            assert p["dog"] == d["dog"] and p["y"] == d["y"] and j in plan[p["fold"] - 1]["test"]
            scores.append(p["p"])
        add(name, scores)
    for set_, p in read("stackdog/scores").items():
        add(set_, p)
    seeds = []
    aggregate = [0] * len(X)
    for seed in range(940, 960):
        pairs = []
        for fold, s in enumerate(plan):
            train, test = s["train"], s["test"]
            trainRows = [{"x": X[i][:11]} for i in train]
            transform = scale(trainRows, 11)
            f = forest([transform(r) for r in trainRows], [y[i] for i in train], list(range(11)), 3, "balanced", seed)
            for i in test:
                p = f(transform({"x": X[i][:11]}))
                aggregate[i] += p
                if seed == 940:
                    assert p == read("stackdog/scores")["balanced"][i]
                pairs.append({"fold": fold, "y": y[i], "p": p})
        seeds.append({"seed": seed, **foldMetrics(pairs)})
    save("seeds", seeds)
    add("aggregate", [p / len(seeds) for p in aggregate])
    result = {"metrics": [{"set": r["set"], **r["pooled"]} for r in runs]}
    bootstrap(runs, lambda k, v: result.__setitem__(k, v))
    save("result", result)
    save("predictions", predictions)
    table(
        [
            {
                "set": m["set"],
                "roc_auc": m["roc_auc"],
                "macro_f1": m["macro_f1"],
                "balanced_accuracy": m["balanced_accuracy"],
                "ap": m["ap"],
            }
            for m in result["metrics"]
        ]
    )
