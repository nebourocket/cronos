import ctypes
import json
import os
import subprocess

from annotation_bcd import fit, foldMetrics, forest, scale
from jscompat import finite, gt, join, js_number, stringify

dir = os.getcwd()
with open("input.json", encoding="utf8") as f:
    _input = json.load(f)
X, y, plan = _input["X"], _input["y"], _input["plan"]
lib = os.path.abspath(os.environ["STACK_LIB"])
l = ctypes.CDLL(os.path.join(lib, "lib_lightgbm.so"))
l.LGBM_GetLastError.restype = ctypes.c_char_p


def call(name, *args):
    if getattr(l, "LGBM_" + name)(*args):
        raise RuntimeError(l.LGBM_GetLastError().decode())


def boost(train, test):
    data = ctypes.c_void_p()
    model = ctypes.c_void_p()
    done = ctypes.c_int(0)
    params = b"objective=binary num_threads=1 verbosity=-1 num_leaves=6 max_depth=3 min_data_in_leaf=6 learning_rate=0.07 lambda_l2=2 seed=94"
    with open("train.tsv", "w", encoding="utf8") as f:
        f.write("\n".join(join([r["y"], *r["x"]], "\t") for r in train) + "\n")
    with open("test.tsv", "w", encoding="utf8") as f:
        f.write("\n".join(join(r["x"], "\t") for r in test) + "\n")
    call("DatasetCreateFromFile", b"train.tsv", params, None, ctypes.byref(data))
    call("BoosterCreate", data, params, ctypes.byref(model))
    for _ in range(50):
        call("BoosterUpdateOneIter", model, ctypes.byref(done))
        if done.value:
            break
    call(
        "BoosterPredictForFile",
        model,
        b"test.tsv",
        ctypes.c_int(0),
        ctypes.c_int(0),
        ctypes.c_int(0),
        ctypes.c_int(-1),
        b"num_threads=1",
        b"lgb.txt",
    )
    call("BoosterFree", model)
    call("DatasetFree", data)

    def cat(*args):
        subprocess.run([os.path.join(lib, "catboost"), *args], check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)

    cat(
        "fit",
        "-f",
        "train.tsv",
        "--loss-function",
        "Logloss",
        "--iterations",
        "50",
        "--depth",
        "3",
        "--learning-rate",
        "0.07",
        "--random-seed",
        "94",
        "-T",
        "1",
        "-m",
        "model.cbm",
    )
    cat(
        "calc",
        "--input-path",
        "test.tsv",
        "--column-description",
        "features.cd",
        "-m",
        "model.cbm",
        "--prediction-type",
        "Probability",
        "-T",
        "1",
        "-o",
        "cat.txt",
    )

    def load(file, start):
        with open(file, encoding="utf8") as f:
            return [js_number(x.split("\t")[-1]) for x in f.read().strip().split("\n")[start:]]

    a = load("cat.txt", 1)
    b = load("lgb.txt", 0)
    assert len(a) == len(test) and len(b) == len(test)
    return [a, b]


with open("features.cd", "w", encoding="utf8") as f:
    f.write("\n".join(str(i) + "\tNum" for i in range(11)) + "\n")
acc = list(range(11))


def predict(s):
    train, test = s["train"], s["test"]

    def rows(ids, cols):
        return [{"x": [X[i][j] for j in cols], "y": y[i]} for i in ids]

    def branch(cols, kind):
        a = rows(train, cols)
        b = rows(test, cols)
        if kind == "en":
            f = fit(a, len(cols), {"lambda": 0.05, "alpha": 0.25})
            return [f.predict(d) for d in b]
        tr = scale(a, len(cols))
        f = forest([tr(d) for d in a], [d["y"] for d in a], list(range(len(cols))), 3, kind)
        return [f(tr(d)) for d in b]

    a = rows(train, acc)
    tr = scale(a, 11)

    def transform(r):
        return {"x": tr(r), "y": r["y"]}

    cat, lgb = boost([transform(r) for r in a], [transform(r) for r in rows(test, acc)])
    lists = [
        branch(acc, "en"),
        branch(acc, "rf"),
        branch(acc, "extra"),
        cat,
        lgb,
        branch(acc, "balanced"),
        branch([0, 1, 2, 3, 4], "en"),
        branch([5, 6, 7, 8, 9], "rf"),
        branch([3, 7, 8, 9, 10], "extra"),
        branch([13], "en"),
        branch([11, 12], "en"),
    ]
    return [{"id": id, "x": [v[j] for v in lists]} for j, id in enumerate(test)]


scores = {}
audit = []


def avg(a):
    s = 0
    for v in a:
        s = s + v
    return s / len(a)


for s in plan:
    val = []
    for fold, sp in enumerate(s["inner"]):
        val += [{**r, "y": y[r["id"]], "fold": fold} for r in predict(sp)]
    assert sorted(str(r["id"]) for r in val) == sorted(str(i) for i in s["train"])
    test = predict(s)
    record = {"val": val, "test": test, "weights": {}}

    def put(k, f):
        scores.setdefault(k, [None] * len(X))
        for r in test:
            scores[k][r["id"]] = f(r)

    def subset(r, cols):
        return [r["x"][j] for j in cols]

    base = [0, 1, 2, 3]
    for j, k in enumerate(["en", "rf", "extra", "cat", "light", "balanced"]):
        put(k, lambda r, j=j: r["x"][j])
    put("mean", lambda r: avg(subset(r, base)))
    put(
        "rank",
        lambda r: avg(
            [avg([1 if v["x"][j] < r["x"][j] else 0.5 if v["x"][j] == r["x"][j] else 0 for v in val]) for j in base]
        ),
    )

    # 内側の犬別検証予測だけで非負の重みを選びます。
    def mix(r, w):
        return avg([r["x"][j] * w[j] for j in base])

    best = -1
    for a in range(5):
        for b in range(5 - a):
            for c in range(5 - a - b):
                w = [a, b, c, 4 - a - b - c]
                auc = foldMetrics([{**r, "p": mix(r, w)} for r in val])["roc_auc"]
                if gt(auc, best):
                    best = auc
                    record["mix"] = w
    put("weighted", lambda r: mix(r, record["mix"]))
    for k, cols in {
        "stack": base,
        "expanded": [0, 1, 2, 3, 4, 5],
        "groups": [6, 7, 8, 9, 10],
        "activity": [6, 7, 8],
        "speed": [0, 1, 2, 3, 9],
    }.items():
        f = fit([{"x": subset(r, cols), "y": r["y"]} for r in val], len(cols), {"lambda": 0.1, "alpha": 0})
        record["weights"][k] = f.w
        put(k, lambda r, f=f, cols=cols: f.predict({"x": subset(r, cols)}))
    audit.append(record)
for a in scores.values():
    assert all(finite(p) and p >= 0 and p <= 1 for p in a)
for k, v in {"scores": scores, "audit": audit}.items():
    with open(os.path.join(dir, k + ".json"), "w", encoding="utf8") as f:
        f.write(stringify(v))
