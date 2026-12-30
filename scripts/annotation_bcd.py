"""
SESSION.xlsx の Sheet1 で C 列のフォルダに注釈がある試行2・3だけを使います。
1行は1試行で、N 列の犬を分割と再標本化の単位、I 列の成功を1とします。
時刻はミリ秒です。最初の探索開始合図の中点で示範を区切ります。
特徴の順は feature_catalog.csv の bcd 行に対応し、欠測は学習内中央値で補います。
内側の分割内ROC AUCを成功・失敗のペア数で加重した値の最大（同点は先頭）で設定を選び、外側学習で再適合します。
RFは非ゼロ係数の列だけを使い、全列がゼロなら各木は根の成功割合を返します。
信頼区間は固定したOOF予測の犬単位の変動で、再学習の変動は含みません。
"""

import glob
import math

import numpy as np
import os
import re
import subprocess
from pathlib import Path

from jscompat import UNDEFINED, div, exp, finite, imul, mean, number_str, text

names = "gaze gaze_food nose speech_rate response latency gaze_pre gaze_post nose_post".split(" ")
root = Path(__file__).resolve().parent.parent
repo = root.parent.parent.parent if root.parent.name == "worktrees" else root
output = repo / "data/others/annotation_bcd"
labels = [
    "LOOKING_AT_PARTICIPANT",
    "LOOKING_AT_PARTICIPANT_WITH_FOOD",
    "NOSE_TO_GROUND",
    "SPEAKING_TO_DOG",
    "PRESENTING_FOOD",
    "FOOD_SEARCH_INITIATION",
]


def merge(events):
    out = []
    for a, b in sorted(events, key=lambda e: e[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    return out


def features(events):
    human, food, nose, talk, show, release = events
    r = min([(a + b) / 2 for a, b in release], default=math.inf)
    assert finite(r) and r >= 2000

    def frac(ev, a=0, b=r):
        s = 0
        for lo, hi in merge(ev):
            s += max(0, min(hi, b) - max(lo, a))
        return s / (b - a)

    gaze = merge([*human, *food])
    speech = [e for e in talk if e[0] < r]
    first = min([a for a, _ in show], default=math.inf)
    look = next((g for g in gaze if g[0] < r and g[1] > first), None)
    hits = [e for e in speech if any(a >= e[0] and a <= e[0] + 2000 and a < r for a, _ in gaze)]
    return [
        frac(human),
        frac(food),
        frac(nose),
        (len(speech) * 60000) / r,
        len(hits) / len(speech) if speech else None,
        max(0, look[0] - first) / 1000 if first < r and look else None,
        frac(gaze, r - 2000, r),
        frac(gaze, r, r + 2000),
        frac(nose, r, r + 2000),
    ]


def _number(v):
    """JavaScript の +v (数字の文字列を数値に) です。"""
    f = float(v)
    return int(f) if f.is_integer() else f


def extract(dir, describe=features):
    def xml(file):
        return subprocess.run(
            ["unzip", "-p", os.path.join(dir, "SESSION.xlsx"), "xl/" + file + ".xml"],
            check=True,
            capture_output=True,
            encoding="utf8",
        ).stdout

    strings = [m.group(1) for m in re.finditer(r"<si><t[^>]*>(.*?)</t>", xml("sharedStrings"))]
    rows = []
    # SESSION.xlsx の保存済みの値を使い、対象のフォルダだけを読みます。
    for m in re.finditer(r"<row .*?</row>", xml("worksheets/sheet1"), re.S):
        row = m.group(0)
        folder = re.search(r"<v>(CRONOS_SESSION/(S\d+)/(PHASE[23]))</v>", row, re.A)
        if not folder:
            continue
        file = os.path.join(dir, folder.group(1), "annotation.eaf")
        if not os.path.exists(file):
            continue
        cells = {
            k: strings[int(v)] if 't="s"' in t else v
            for k, t, v in re.findall(r'<c r="([A-Z]+)\d+"([^>]*)>(?:(?!</c>).)*?<v>(.*?)</v>', row, re.S | re.A)
        }
        dog, y = cells.get("N"), cells.get("I")
        assert dog and y is not None and re.fullmatch(r"[01]", y), folder.group(1)
        with open(file, encoding="utf8") as f:
            eaf = f.read()
        times = {k: _number(v) for k, v in re.findall(r'TIME_SLOT_ID="(.*?)"\s+TIME_VALUE="(\d+)"', eaf, re.A)}
        events = [[] for _ in labels]
        for a, b, label in re.findall(
            r'TIME_SLOT_REF1="([^"]+)"\s+TIME_SLOT_REF2="([^"]+)"[^>]*>\s*<ANNOTATION_VALUE>(.*?)</ANNOTATION_VALUE>',
            eaf,
        ):
            if label in labels:
                j = labels.index(label)
                assert times[a] < times[b]
                events[j].append([times[a], times[b]])
        for i, l in enumerate(labels):
            assert len(events[i]) == len(eaf.split(">" + l + "</ANNOTATION_VALUE>")) - 1
        rows.append(
            {
                "session": folder.group(2),
                "phase": folder.group(3),
                "dog": dog,
                "y": int(y),
                "x": describe(events),
            }
        )
    expected = [
        os.path.relpath(p, dir) for p in glob.glob(os.path.join(dir, "CRONOS_SESSION/*/PHASE[23]/annotation.eaf"))
    ]
    assert sorted("CRONOS_SESSION/" + d["session"] + "/" + d["phase"] + "/annotation.eaf" for d in rows) == sorted(
        expected
    )
    return rows


def csv(name, rows):
    keys = list(rows[0])
    output.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in [keys, *[[row.get(k, UNDEFINED) for k in keys] for row in rows]]:
        for v in r:
            assert v is None or isinstance(v, str) or finite(v)
            assert not re.search(r'[,\n"]', "null" if v is None else text(v))
        lines.append(",".join(text(v) for v in r))
    (output / (name + ".csv")).write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    rows = extract(os.environ.get("CRONOS_DATA") or "/mnt/c/cronos_data_edit")
    csv(
        "features",
        [{**{k: v for k, v in d.items() if k != "x"}, **dict(zip(names, d["x"]))} for d in rows],
    )
    print(len(rows), len({d["dog"] for d in rows}), len([d for d in rows if d["y"]]))
    evaluate(rows)


def random(seed):
    state = [seed]

    def rng():
        state[0] = (imul(state[0], 1664525) + 1013904223) & 0xFFFFFFFF
        return state[0] / 4294967296

    return rng


def shuffle(values, rng):
    a = list(values)
    for i in range(len(a) - 1, 0, -1):
        j = math.floor(rng() * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a


def folds(rows, k, seed):
    dogs = shuffle(dict.fromkeys(d["dog"] for d in rows), random(seed))
    out = []
    for i in range(k):
        held = {dog for j, dog in enumerate(dogs) if j % k == i}
        train = [d for d in rows if d["dog"] not in held]
        test = [d for d in rows if d["dog"] in held]
        assert len({d["y"] for d in train}) == 2
        out.append({"train": train, "test": test})
    return out


def sd(a):
    m = mean(a)
    return math.sqrt(mean([(x - m) ** 2 for x in a]))


def quantile(a, p):
    i = (len(a) - 1) * p
    l = math.floor(i)
    return a[l] + (a[math.ceil(i)] - a[l]) * (i - l)


def scale(train, n):
    params = []
    for i in range(n):
        col = [d["x"][i] for d in train]
        obs = sorted(v for v in col if v is not None)
        assert len(obs)
        median = quantile(obs, 0.5)
        filled = [median if v is None else v for v in col]
        params.append((median, mean(filled), sd(filled) or 1))

    def trans(d):
        x = d["x"]
        return [((median if x[j] is None else x[j]) - m) / s for j, (median, m, s) in enumerate(params)]

    return trans


def sigmoid(z):
    return 1 / (1 + exp(-z))


def dot(a, b):
    s = 0
    for i, v in enumerate(a):
        s = s + v * b[i]
    return s


# 平均負対数尤度に L1 と L2 を加え、近接勾配法で最小化します。
def logistic(X, Y, lam, alpha, balanced=False):
    p = len(X[0])
    w = [0] * p
    # balanced: 少ない成功の見逃しに、件数の逆比の重いペナルティをかけます。
    weight = [len(Y) / (2 * (sum(Y) if y else len(Y) - sum(Y))) if balanced else 1 for y in Y]
    step = 1 / (max(weight) * (p + 1) / 4 + lam * (1 - alpha))
    bias = 0
    n = len(X)
    ridge = lam * (1 - alpha)
    shrink = step * lam * alpha
    cols = [[x[j] for x in X] for j in range(p)]
    for _ in range(50000):
        err = []
        for i, x in enumerate(X):
            z = 0
            for j in range(p):
                z = z + w[j] * x[j]
            err.append(weight[i] * (1 / (1 + exp(-(bias + z))) - Y[i]))
        db = step * mean(err)
        bias -= db
        delta = abs(db)
        for j in range(p):
            g = 0
            for xj, e in zip(cols[j], err):
                g += xj * e
            z = w[j] - step * (g / n + ridge * w[j])
            v = (1 if z > 0 else -1 if z < 0 else z) * max(0, abs(z) - shrink)
            delta = max(delta, abs(w[j] - v))
            w[j] = v
        if delta < 1e-8:
            b = bias
            return w, lambda x: sigmoid(b + dot(w, x))
    raise RuntimeError("Elastic Net failed to converge")


# 犬別分割後の学習試行から復元抽出し、各節点で候補列を再抽選します。
def forest(X, Y, cols, depth, kind="rf", seed=940, treesN=100):
    rng = random(seed)
    extra = kind == "extra" or kind == "balancedExtra"
    m = math.floor(math.sqrt(len(cols)))

    def tree(ids, h):
        pos = 0
        for i in ids:
            pos = pos + Y[i]
        n = len(ids)
        if not h or not pos or pos == n:
            leaf = pos / n
            return lambda x: leaf
        best = (pos * pos) / n
        split = None
        for j in shuffle(cols, rng)[:m]:
            order = sorted(ids, key=lambda a: X[a][j])
            cut = X[order[0]][j] + rng() * (X[order[n - 1]][j] - X[order[0]][j]) if extra else None
            a = 0
            for k in range(1, n):
                a += Y[order[k - 1]]
                l = X[order[k - 1]][j]
                r = X[order[k]][j]
                if k < 3 or n - k < 3 or l == r:
                    continue
                if cut is not None and not (l <= cut and cut < r):
                    continue
                score = (a * a) / k + (pos - a) ** 2 / (n - k)
                if score > best:
                    best = score
                    split = (j, (l + r) / 2 if cut is None else cut, order, k)
        if not split:
            leaf = pos / n
            return lambda x: leaf
        j, t, order, k = split
        left = tree(order[:k], h - 1)
        right = tree(order[k:], h - 1)
        return lambda x: left(x) if x[j] <= t else right(x)

    ids = list(range(len(Y)))
    classes = [[i for i in ids if Y[i] == y] for y in (0, 1)]
    count = min(len(c) for c in classes)

    def sample():
        if kind == "extra":
            return ids
        if kind == "balanced" or kind == "balancedExtra":
            return [c[math.floor(rng() * len(c))] for c in classes for _ in range(count)]
        return [math.floor(rng() * len(Y)) for _ in Y]

    trees = [tree(sample(), depth) for _ in range(treesN)]
    return lambda x: mean([f(x) for f in trees])


class Fit:
    def __init__(self, w, predict):
        self.w = w
        self.predict = predict


def fit(train, n, hp):
    lam, alpha, depth = hp["lambda"], hp["alpha"], hp.get("depth")
    rfWeight = hp.get("rfWeight", UNDEFINED)
    if rfWeight is UNDEFINED:
        rfWeight = 0.5
    trans = scale(train, n)
    X = [trans(d) for d in train]
    Y = [d["y"] for d in train]
    w, p = logistic(X, Y, lam, alpha, hp.get("balanced", False))
    cols = [i for i, v in enumerate(w) if v]
    rf = forest(X, Y, cols, depth) if depth else None

    def predict(d, *_):
        x = trans(d)
        return (1 - rfWeight) * p(x) + rfWeight * rf(x) if rf else p(x)

    return Fit(w, predict)


def ratio(a, b):
    return a / b if b else 0


def metrics(rows):
    tp = fp = tn = fn = 0
    for r in rows:
        y, p = r["y"], r["p"]
        if p >= r.get("thr", 0.5):
            if y:
                tp += 1
            else:
                fp += 1
        elif y:
            fn += 1
        else:
            tn += 1
    P = tp + fn
    N = tn + fp
    n = P + N
    s = sorted(rows, key=lambda r: -r["p"])
    hits = 0
    auc = 0
    ap = 0
    i = 0
    while i < n:
        j = i
        k = 0
        while j < n and s[j]["p"] == s[i]["p"]:
            k += s[j]["y"]
            j += 1
        auc += (j - i - k) * (hits + k / 2)
        hits += k
        ap += (k * hits) / j
        i = j
    recall = ratio(tp, P)
    specificity = ratio(tn, N)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": div(tp + tn, n),
        "precision": ratio(tp, tp + fp),
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "macro_f1": (f1 + ratio(2 * tn, 2 * tn + fp + fn)) / 2,
        "roc_auc": auc / (P * N) if P and N else None,
        "balanced_accuracy": (recall + specificity) / 2 if P and N else None,
        "ap": ap / P if P else None,
    }


def group_by(rows, key):
    """Map.groupBy です (最初に現れた順)。"""
    out = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def foldMetrics(rows):
    pooled = metrics(rows)
    pairs = positives = 0
    auc = ap = 0
    for fold in group_by(rows, lambda r: r["fold"]).values():
        m = metrics(fold)
        positive = m["tp"] + m["fn"]
        pairCount = positive * (m["tn"] + m["fp"])
        if m["roc_auc"] is not None:
            auc += m["roc_auc"] * pairCount
        if m["ap"] is not None:
            ap += m["ap"] * positive
        pairs += pairCount
        positives += positive
    return {**pooled, "roc_auc": auc / pairs if pairs else None, "ap": ap / positives if positives else None}


def tune(inner, n, model, rfWeight=UNDEFINED, balanced=False):
    best = -1
    params = None
    for lam in (0.01, 0.05, 0.1):
        for alpha in (0.25, 0.75):
            for depth in (2, 3) if model == "ensemble" else (0,):
                # rfWeight を渡さないときは undefined (JSON・CSV では値なし) のまま持ちます。
                hp = {"lambda": lam, "alpha": alpha, "depth": depth, "rfWeight": rfWeight, **({"balanced": True} if balanced else {})}
                val = []
                for fold, g in enumerate(inner):
                    f = fit(g["train"], n, hp)
                    val += [{"fold": fold, "y": d["y"], "p": f.predict(d)} for d in g["test"]]
                score = foldMetrics(val)["roc_auc"]
                if score is not None and score > best:
                    best = score
                    params = {**hp, "inner_auc": score}
    assert params, "内側の検証分割に成功・失敗のペアがありません"
    return params


def vote_grids():
    """ensemble (soft voting) を構成する 4 手法と、inner fold で選ぶ設定です。"""
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    trees = [(d, t) for d in (2, 3) for t in (50, 100, 200, 400)]
    return {
        "logistic": [({"C": c}, lambda c=c: LogisticRegression(C=c, max_iter=5000, class_weight="balanced")) for c in (0.01, 0.1, 1.0)],
        "svm": [({"C": c}, lambda c=c: SVC(C=c, gamma="scale", class_weight="balanced")) for c in (0.1, 1.0, 10.0)],
        "forest": [({"depth": d, "trees": t}, lambda d=d, t=t: RandomForestClassifier(t, max_depth=d, min_samples_leaf=3, class_weight="balanced", random_state=0))
                   for d, t in trees],
        "lightgbm": [({"depth": d, "trees": t}, lambda d=d, t=t: LGBMClassifier(n_jobs=1,
            n_estimators=t, learning_rate=0.03, max_depth=d, num_leaves=2**d, min_child_samples=10, class_weight="balanced", random_state=0, verbose=-1))
                     for d, t in trees],
    }


def success_probability(m, x):
    """成功確率です。SVM は Platt 補正をすると重みの効果が消えるため、決定値をそのままシグモイドに通します。"""
    if hasattr(m, "predict_proba"):
        return m.predict_proba(x)[:, 1]
    return 1 / (1 + np.exp(-m.decision_function(x)))


def best_threshold(val):
    """inner fold の予測で Macro F1 が最大の閾値を選びます。同点なら 0.5 に近い方です。"""
    ps = sorted({r["p"] for r in val})
    candidates = [0.5] + [(a + b) / 2 for a, b in zip(ps, ps[1:])]
    return max(candidates, key=lambda t: (metrics([{**r, "thr": t} for r in val])["macro_f1"], -abs(t - 0.5)))


def vote_fit(train, inner):
    """手法ごとに inner fold の ROC AUC が最大の設定を選び、成功確率を等重みで平均します。"""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def model(make, rows):
        return make_pipeline(StandardScaler(), make()).fit([d["x"] for d in rows], [d["y"] for d in rows])

    members, chosen, vals = [], {}, []
    for name, grid in vote_grids().items():
        best = -1
        for params, make in grid:
            val = []
            for fold, g in enumerate(inner):
                p = success_probability(model(make, g["train"]), [d["x"] for d in g["test"]])
                val += [{"fold": fold, "y": d["y"], "p": float(v)} for d, v in zip(g["test"], p)]
            score = foldMetrics(val)["roc_auc"]
            if score > best:
                best, choice, picked, best_val = score, make, params, val
        members.append(model(choice, train))
        vals.append(best_val)
        chosen.update({f"{name}_{k}": v for k, v in picked.items()})

    def predict(d, *_):
        return float(mean([float(success_probability(m, [d["x"]])[0]) for m in members]))

    # 閾値は、選んだ設定の inner fold 予測を 4 手法で平均した値から決めます。
    chosen["threshold"] = best_threshold([{"y": rows[0]["y"], "p": float(mean([r["p"] for r in rows]))} for rows in zip(*vals)])
    mixed = [{"fold": rows[0]["fold"], "y": rows[0]["y"], "p": float(mean([r["p"] for r in rows]))} for rows in zip(*vals)]
    chosen["inner_auc"] = foldMetrics(mixed)["roc_auc"]
    return Fit(None, predict), chosen


def train_model(train, inner, n, model):
    """主解析の学習手順です。class weight を付け、閾値は inner fold の Macro F1 で選びます。"""
    if model == "ensemble":
        return vote_fit(train, inner)
    hp = tune(inner, n, model, balanced=True)
    val = []
    for g in inner:
        f = fit(g["train"], n, hp)
        val += [{"y": d["y"], "p": f.predict(d)} for d in g["test"]]
    return fit(train, n, hp), {**hp, "threshold": best_threshold(val)}


def evaluate(rows):
    predictions = []
    scores = []
    stability = []
    fits = []
    runs = []
    # 注視潜時は「餌を見せる」区間のない試行で欠測になるため、主解析では使いません。欠測がないので補完もしません。
    drop = names.index("latency")
    used = names[:drop] + names[drop + 1 :]
    rows = [{**d, "x": d["x"][:drop] + d["x"][drop + 1 :]} for d in rows]
    assert all(v is not None for d in rows for v in d["x"])
    # fold は latency を外した後の行で作ります (前に作ると latency が入力に残ります)。
    outer = folds(rows, 5, 94)
    assert all(len(d["x"]) == len(used) for g in outer for d in g["train"] + g["test"])
    for set_, n in {"B": 4, "C": 6, "D": 8}.items():
        for model in ("elastic_net", "ensemble"):
            base = {"condition": "nested", "set": set_, "model": model}
            weights = []
            oof = []
            for i, g in enumerate(outer):
                train, test = g["train"], g["test"]
                inner = folds(train, 4, 950 + i)
                f, hp = train_model([{**d, "x": d["x"][:n]} for d in train],
                                    [{k: [{**d, "x": d["x"][:n]} for d in v] for k, v in g2.items()} for g2 in inner], n, model)
                test = [{**d, "x": d["x"][:n]} for d in test]
                if f.w:
                    weights.append(f.w)
                fits.append({"set": set_, "model": model, "fold": i + 1, **{k: v for k, v in hp.items() if v is not UNDEFINED and k != "balanced"},
                             **dict(zip(used, f.w or []))})
                key = {**base, "fold": i + 1, "split": "test"}
                result = []
                for t in test:
                    d = {k: v for k, v in t.items() if k != "x"}
                    p = f.predict({**d, "x": t["x"]})
                    result.append({**key, **d, "p": p, "thr": hp["threshold"], "pred": int(p >= hp["threshold"])})
                scores.append({**key, **metrics(result)})
                oof += result
            pooled = foldMetrics(oof)
            scores.append({**base, "fold": "pooled", "split": "test", **pooled})
            predictions += oof
            runs.append(
                {
                    "set": set_,
                    "model": model,
                    "pooled": pooled,
                    "groups": group_by(oof, lambda d: d["dog"]),
                    "samples": [],
                }
            )
            for j in range(n if weights else 0):
                a = [w[j] for w in weights]
                stability.append(
                    {
                        "set": set_,
                        "model": model,
                        "feature": used[j],
                        "selection_frequency": len([v for v in a if v]) / len(a),
                        "coef_mean": mean(a),
                        "coef_sd": sd(a),
                        "positive_frequency": len([v for v in a if v > 0]) / len(a),
                        "negative_frequency": len([v for v in a if v < 0]) / len(a),
                    }
                )
    csv("predictions", predictions)
    csv("metrics", scores)
    csv("stability", stability)
    keys = list(dict.fromkeys(k for d in fits for k in d))
    csv("fits", [{**{k: None for k in keys}, **d} for d in fits])
    bootstrap(runs)


def bootstrap(runs, write=csv):
    rng = random(9494)
    dogs = list(runs[0]["groups"])
    for _ in range(2000):
        sample = [dogs[math.floor(rng() * len(dogs))] for _ in dogs]
        for r in runs:
            r["samples"].append(foldMetrics([x for d in sample for x in r["groups"][d]]))
    ci = []
    differences = []
    for i, r in enumerate(runs):
        for metric in ("roc_auc", "macro_f1", "balanced_accuracy", "ap"):
            for ref in [None, *runs[:i]]:
                values = []
                for j, s in enumerate(r["samples"]):
                    baseline = ref["samples"][j][metric] if ref else 0
                    if s[metric] is not None and baseline is not None:
                        values.append(s[metric] - baseline)
                values.sort()
                result = {
                    "set": r["set"],
                    "model": r["model"],
                    **({"ref_set": ref["set"], "ref_model": ref["model"]} if ref else {}),
                    "metric": metric,
                    "estimate": None
                    if r["pooled"][metric] is None or (ref and ref["pooled"][metric] is None)
                    else r["pooled"][metric] - (ref["pooled"][metric] if ref else 0),
                    "lo": quantile(values, 0.025) if values else None,
                    "hi": quantile(values, 0.975) if values else None,
                    "valid": len(values),
                }
                (differences if ref else ci).append(result)
    write("ci", ci)
    write("differences", differences)


if __name__ == "__main__":
    main()
