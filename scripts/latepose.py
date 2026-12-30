import json
from pathlib import Path

from annotation_bcd import bootstrap, fit, foldMetrics, folds, group_by, tune
from jscompat import gt, stringify, table

rootDir = Path(__file__).resolve().parent.parent
data = (rootDir.parent.parent.parent if rootDir.parent.name == "worktrees" else rootDir) / "data/others"


def read(k):
    return json.loads((data / (k + ".json")).read_text(encoding="utf8"))


rows = read("motion3/rows")
qc = read("lagqc/result")
observed = [r for r in rows if r.get("base")]
assert len(observed) == 116
checks = [next((q for q in qc if q["session"] == r["session"] and q["phase"] == r["phase"]), None) for r in observed]
assert all(q and q["unknown"] and abs(q["durationDiff"]) < 0.04 for q in checks)
inputs = {
    "acc": lambda r: r["base"],
    "pose": lambda r: r["pose"][-3:],
    "direction": lambda r: r["pose"][-3:-1],
    "speed": lambda r: r["pose"][-1:],
    "early": lambda r: r["early"],
    "earlyPose": lambda r: r["earlyAll"][-3:],
    "earlySpeed": lambda r: r["earlyAll"][-1:],
}
models = ["elastic_net", "ensemble"]


# 加速度と姿勢で同じ犬分割を使い、内側の予測を同じ行順で保存します。
def branch(outer, inner, get, model):
    def subset(s):
        return {k: [{**r, "x": get(r)} for r in s[k] if r.get("base")] for k in ("train", "test")}

    train = subset(outer)
    cv = [subset(g) for g in inner]
    n = len(train["train"][0]["x"])
    hp = tune(cv, n, model)
    val = []
    for fold, s in enumerate(cv):
        f = fit(s["train"], n, hp)
        val += [{"fold": fold, "y": r["y"], "p": f.predict(r)} for r in s["test"]]
    f = fit(train["train"], n, hp)
    return {"hp": hp, "w": f.w, "val": val, "scores": [f.predict(d) for d in train["test"]]}


settings = {
    "baseline": ["acc", "pose", 0],
    "poseOnly": ["acc", "pose", 1],
    "half": ["acc", "pose", 0.5],
    "quarter": ["acc", "pose", 0.25],
    "direction": ["acc", "direction", 0.25],
    "speed": ["acc", "speed", 0.25],
    "speedTuned": ["acc", "speed", None],
    "speedEarly": ["early", "earlySpeed", 0.25],
    "speedAvailable": ["acc", "speed", 0.25],
    "tuned": ["acc", "pose", None],
    "early": ["early", "earlyPose", 0.25],
    "windows": ["acc", "early", 0.5],
}


def mix(a, b, t):
    return (1 - t) * a + t * b


outer = folds(rows, 5, 94)
candidates = []
for i, s in enumerate(outer):
    inner = folds(s["train"], 4, 950 + i)
    for g in [s, *inner]:
        assert all(all(t["dog"] != r["dog"] for t in g["train"]) for r in g["test"])
    candidates.append(
        {model: {key: branch(s, inner, get, model) for key, get in inputs.items()} for model in models}
    )
runs = []
predictions = []
weights = []
for set_, (x, z, fixed) in settings.items():
    for model in models:
        oof = []
        for i, s in enumerate(outer):
            a = candidates[i][model][x]
            b = candidates[i][model][z]

            def score(t):
                return foldMetrics([{**r, "p": mix(r["p"], b["val"][j]["p"], t)} for j, r in enumerate(a["val"])])[
                    "roc_auc"
                ]

            if fixed is not None:
                t = fixed
            else:
                t = 0
                for v in (0.125, 0.25, 0.5):
                    if gt(score(v), score(t)):
                        t = v
            weights.append({"set": set_, "model": model, "fold": i + 1, "t": t})
            for j, r in enumerate([r for r in s["test"] if r.get("base")]):
                oof.append(
                    {
                        "set": set_,
                        "model": model,
                        "session": r["session"],
                        "phase": r["phase"],
                        "dog": r["dog"],
                        "y": r["y"],
                        "fold": i + 1,
                        "p": mix(
                            a["scores"][j],
                            b["scores"][j],
                            0 if set_ == "speedAvailable" and r["pose"][-1] is None else t,
                        ),
                    }
                )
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
    "settings": settings,
    "weights": weights,
    "candidates": candidates,
    "clear": len([q for q in checks if (q.get("full") or {}).get("ok")]),
    "metrics": [{"set": r["set"], "model": r["model"], **r["pooled"]} for r in runs],
}
bootstrap(runs, lambda k, v: result.__setitem__(k, v))
out = data / "latepose"
out.mkdir(parents=True, exist_ok=True)
for key, val in {"result": result, "predictions": predictions}.items():
    (out / (key + ".json")).write_text(stringify(val, 2), encoding="utf8")
table(
    [
        {"model": m["model"], "set": m["set"], "roc_auc": m["roc_auc"], "macro_f1": m["macro_f1"]}
        for m in result["metrics"]
    ]
)
