"""annotation.csv と加速度の特徴量を網羅的に作り、AUC の探索がどこまで偶然で上がるかを調べます。

入力は解放2秒前まで。手法は L2 正則化ロジスティック回帰と、それに浅いランダムフォレストの確率を
等重みで平均したアンサンブルです。
peek   : 外側分割の AUC を見ながら1列ずつ加えた探索。楽観的な値で、性能の推定には使いません。
null   : 犬ごとの成否の並びを同じ試行数の犬の間で入れ替え、peek と同じ探索をした対照です。
body   : 犬の体を基準にした4群を固定モデルに加えた値です。群は結果を見る前に決めました。
nested : 同じ探索を学習側の犬だけで行い、選択に使っていない犬で評価した値です。
実行: accplus.py の後に bash scripts/heavy.sh python3 -W ignore scripts/accsearch.py
出力: data/others/accsearch/ (result.json, features.csv)
"""
import os

for name in ("OMP", "OPENBLAS", "MKL"):
    os.environ[f"{name}_NUM_THREADS"] = "1"
import collections
import csv
import itertools
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier

from accplus import DATA, GUARD, RAW, fold_auc, load, prepare, ridge, rotation, segments

OUT = DATA / "accsearch"
LABELS = {
    "LOOKING_AT_PARTICIPANT": "gaze_person", "LOOKING_AT_PARTICIPANT_WITH_FOOD": "gaze_food",
    "LOOKING_AT_V_END": "gaze_end", "NOSE_TO_GROUND": "nose", "SPEAKING_TO_DOG": "talk",
    "SPEAKING_OTHER": "other", "LAUGHING": "laugh", "PRESENTING_FOOD": "show",
}
STEP, NULLS, SIZES = 0.05, 200, (6, 9, 12, 15, 18, 21, 23)


def events(path):
    out = collections.defaultdict(list)
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.reader(f):
            if len(r) >= 6 and r[5] in LABELS:
                out[LABELS[r[5]]].append((float(r[2]), float(r[3])))
    return out


def annotation(ev, end):
    ev = {k: [e for e in ev.get(k, []) if e[0] < end] for k in LABELS.values()}
    ev["gaze"], ev["voice"] = ev["gaze_person"] + ev["gaze_food"], ev["talk"] + ev["other"] + ev["laugh"]
    grid = np.arange(0, end, STEP)
    on = {k: np.any([(grid >= a) & (grid < b) for a, b in e] or [grid < 0], axis=0) for k, e in ev.items()}
    f, n = {}, len(grid)
    for k, m in on.items():
        part = [m[i * n // 3 : (i + 1) * n // 3].mean() for i in range(3)]
        f |= {f"{k}.fraction": m.mean(), f"{k}.rate": len(ev[k]) * 60 / end, f"{k}.duration": m.sum() * STEP / max(1, len(ev[k]))}
        f |= {f"{k}.third{i + 1}": v for i, v in enumerate(part)} | {f"{k}.trend": part[2] - part[0]}
        f |= {f"{k}.last{w}": m[-int(w / STEP) :].mean() for w in (2, 5, 10)}
        f[f"{k}.since"] = min(20, end - max([min(b, end) for _, b in ev[k]], default=end - 20))
    for a, b in (("gaze", "talk"), ("gaze", "show"), ("gaze", "voice"), ("nose", "talk"), ("nose", "show")):
        inside, outside = (on[a][m].mean() if m.any() else np.nan for m in (on[b], ~on[b]))
        f |= {f"{a}.during_{b}": inside, f"{a}.gain_{b}": inside - outside}
    starts = [a for a, _ in ev["gaze"]]
    for c in ("talk", "show"):
        wait = [0 if any(a <= s < b for a, b in ev["gaze"]) else min([a - s for a in starts if a >= s] + [9]) for s, _ in ev[c]]
        f[f"response.{c}"] = np.mean([any(s <= a <= s + 2 for a in starts) for s, _ in ev[c]]) if ev[c] else np.nan
        f[f"latency.{c}"] = np.median(wait) if wait else np.nan
    f["show.first"] = min([a for a, _ in ev["show"]], default=np.nan)
    return {f"ann.{k}": v for k, v in f.items()}


def motion(t, v, a, b, name):
    k = (t >= a) & (t < b)
    m, (w, _) = np.linalg.norm(v[k, 4:], axis=1), rotation(t[k], v[k, :4])
    f = {
        "median": np.median(m), "q90": np.quantile(m, 0.9), "iqr": np.subtract(*np.quantile(m, [0.75, 0.25])),
        "still": (m < 1).mean(), "burst": (m >= 3).mean(), "turn_median": np.median(w), "turn_q90": np.quantile(w, 0.9),
        "vertical": np.median(np.abs(v[k, 6])), "horizontal": np.median(np.linalg.norm(v[k, 4:6], axis=1)),
    }
    return {f"acc.{name}.{x}": y for x, y in f.items()}


def axes(q):
    """世界座標の軸を行、センサの軸を列とする回転行列です。"""
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]).transpose(2, 0, 1)


def body(t, v, end):
    R, log = axes(v[:, :4]), lambda x: np.log(x + 0.05)
    a = np.abs(np.einsum("nji,nj->ni", R, v[:, 4:]))
    tilt = np.degrees(np.arcsin(np.clip(R[:, 2], -1, 1)))
    yaw = np.interp(np.arange(0, end, 0.25), t, np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0])))
    turn = np.degrees(np.diff(yaw))
    q = v[:, :4] / np.linalg.norm(v[:, :4], axis=1, keepdims=True)
    w = 2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0, 1)) * 60
    freq, p = welch(w - w.mean(), 60, nperseg=min(240, len(w)))
    total = p[(freq >= 0.5) & (freq < 15)].sum()
    return {
        "body": [*log(np.median(a, 0)), *log(np.quantile(a, 0.9, axis=0))],
        "posture": [*np.median(tilt, 0), *np.median(tilt[t >= end - 5], 0), *tilt.std(0)],
        "heading": [log(np.median(np.abs(turn)) * 4), (np.abs(turn) * 4 >= 30).mean(), abs(yaw[-1] - yaw[0]),
                    np.abs(turn).sum() / end, abs(turn.sum()) / (np.abs(turn).sum() + 1)],
        "rhythm": [p[(freq >= a) & (freq < b)].sum() / total for a, b in ((2, 3.5), (3.5, 6), (6, 10))],
    }


def trial(row, release):
    end, folder = release - GUARD, RAW / "CRONOS_SESSION" / row["session"] / row["phase"]
    t, v = load(folder / "movella_dot.csv", end)
    ev = events(folder / "annotation.csv")
    f = annotation(ev, end) | motion(t, v, 0, end, "all")
    for i in range(3):
        f |= motion(t, v, end * i / 3, end * (i + 1) / 3, f"third{i + 1}")
    for w in (2, 5, 10):
        f |= motion(t, v, end - w, end, f"last{w}")
    m = np.linalg.norm(v[:, 4:], axis=1)
    g = pd.Series(np.log(m + 0.05)).groupby((t / 0.25).astype(int)).mean()
    at, g = (g.index.to_numpy() + 0.5) * 0.25, g.to_numpy() - g.mean()
    for k in ("gaze_person", "gaze_food", "talk", "show", "nose"):
        q = np.array([any(a <= x < b for a, b in ev.get(k, [])) for x in at])
        f[f"both.motion_during_{k}"] = g[q].mean() if q.sum() > 3 else np.nan
    speed = row["pose"][-1]
    return f, row["base"] + segments(t, m, end) + [np.nan if speed is None else speed], body(t, v, end)


def forest(X, y, tr, te):
    a, b = prepare(X[tr], X[te])
    model = RandomForestClassifier(200, max_depth=3, min_samples_leaf=3, class_weight="balanced_subsample", random_state=0)
    return model.fit(a, y[tr]).predict_proba(b)[:, 1]


def both(X, y, tr, te):
    p = ridge(X, y, tr, te)
    return p, (p + forest(X, y, tr, te)) / 2


def linear(a, y, b, penalty=80.0):
    """均衡重みの ridge 判別です。探索の全候補を回すため、ロジスティック回帰の代わりに使います。"""
    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum()) * len(y)
    mu = w @ a / w.sum()
    a, aw = a - mu, (a - mu) * w[:, None]
    return (b - mu) @ np.linalg.solve(aw.T @ a + penalty * np.eye(a.shape[1]), aw.T @ np.where(y == 1, 1.0, -1.0))


def search(X, y, repeats, steps=8):
    """平均 AUC が最も上がる列を1つずつ加え、最高だった段階の列と AUC を返します。"""
    data = [[(*prepare(X[s["train"]], X[s["test"]]), s["train"], s["test"]) for s in r] for r in repeats]
    picked, trace = [], []
    for _ in range(steps):
        rest = [j for j in range(X.shape[1]) if j not in picked]
        auc = [np.mean([fold_auc([(linear(a[:, c], y[tr], b[:, c]), y[te]) for a, b, tr, te in r]) for r in data])
               for c in (picked + [j] for j in rest)]
        picked.append(rest[int(np.argmax(auc))])
        trace.append(max(auc))
    k = int(np.argmax(trace)) + 1
    return picked[:k], trace[k - 1]


def shuffle(y, dog, use, rng):
    rows, out = {k: use[dog[use] == k] for k in sorted(set(dog[use]))}, y.copy()
    for size in {len(v) for v in rows.values()}:
        same = [v for v in rows.values() if len(v) == size]
        for v, i in zip(same, rng.permutation(len(same))):
            out[v] = y[same[i]]
    return out


def mean_auc(X, y, repeats):
    runs = [[(both(X, y, s["train"], s["test"]), y[s["test"]]) for s in r] for r in repeats]
    return [[fold_auc([(p[m], t) for p, t in r]) for r in runs] for m in (0, 1)]


def nested(X, y, s):
    c, inner = search(X, y, [s["inner"]])
    return both(X[:, c], y, s["train"], s["test"]), y[s["test"]], inner


def choose(sets, y, s):
    inner = [fold_auc([(ridge(X, y, q["train"], q["test"]), y[q["test"]]) for q in s["inner"]]) for X in sets]
    k = int(np.argmax(inner))
    return both(sets[k], y, s["train"], s["test"]), y[s["test"]], inner[k]


def curve(X, y, dog, r, n, seed):
    rng, parts = np.random.default_rng(seed), []
    for s in r:
        names = np.unique(dog[s["train"]])
        while True:
            k = s["train"][np.isin(dog[s["train"]], rng.choice(names, min(n, len(names)), replace=False))]
            if 3 <= y[k].sum() <= len(k) - 3:
                break
        parts.append((ridge(X, y, k, s["test"]), y[s["test"]]))
    return fold_auc(parts)


def write_tex(out):
    f, null, sizes = "{:.3f}".format, out["null"], list(out["curve"])
    values = {
        "n": out["n_features"], "ann-n": out["n_annotation"], "acc-n": out["n_motion"], "both-n": out["n_features"] - out["n_annotation"] - out["n_motion"],
        "fixed-lr": f(out["fixed"]["logistic"]), "fixed-ens": f(out["fixed"]["ensemble"]), "peek": f(out["peek"]["search"]),
        "peek-k": len(out["peek"]["features"]), "null-n": null["n"], "null-mean": f(null["mean"]), "null-lo": f(null["lo"]),
        "null-hi": f(null["hi"]), "null-max": f(null["max"]), "null-over": f"{100 * null['over_80']:.1f}",
        "curve-lo-n": sizes[0], "curve-hi-n": sizes[-1], "curve-lo": f(out["curve"][sizes[0]]), "curve-hi": f(out["curve"][sizes[-1]]),
    }
    line = r"\expandafter\def\csname nv@search-{}\endcsname{{{}}}"
    (OUT / "accsearch.tex").write_text("".join(line.format(k, v) + "\n" for k, v in values.items()))
    row = lambda name, k: f"{name} & {f(out[k]['logistic'])} & {f(out[k]['ensemble'])} \\\\\n"
    body = (
        "\\begin{tabular}{@{}lcc@{}}\n\\toprule\n条件 & 回帰 & アンサンブル \\\\\n\\midrule\n"
        + row("固定モデルの入力", "fixed") + row("行動ラベルの全特徴量", "annotation")
        + row("加速度と体幹速度の全特徴量", "motion") + row("全特徴量", "everything") + "\\midrule\n"
        + row("固定モデル＋体の軸ごとの加速度", "add_body") + row("固定モデル＋胴体の傾き", "add_posture")
        + row("固定モデル＋向きの変化", "add_heading") + row("固定モデル＋回転の周期", "add_rhythm") + "\\midrule\n"
        + row("学習犬だけで選択（上の4群の組）", "nested_body")
        + row("学習犬だけで選択（加速度と体幹速度）", "nested_motion") + row("学習犬だけで選択（全特徴量）", "nested_all") + "\\midrule\n"
        + row("評価結果を見て選択（参考）", "peek") + "\\bottomrule\n\\end{tabular}\n"
    )
    (OUT / "tab_accsearch.tex").write_text(body)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, release = (json.loads((DATA / f).read_text()) for f in ("motion3/rows.json", "orient/inputs.json"))
    plan = json.loads((DATA / "accplus/inputs.json").read_text())["plan"]
    for r in plan:
        for s in r:
            for q in [s, *s["inner"]]:
                q["train"], q["test"] = np.array(q["train"]), np.array(q["test"])
    assert all((a["session"], a["phase"]) == (b["session"], b["phase"]) for a, b in zip(rows, release, strict=True))
    y, dog = np.array([r["y"] for r in rows]), np.array([r["dog"] for r in rows])
    use = np.array([i for i, r in enumerate(rows) if r.get("base")])
    assert len(use) == 116
    F = Parallel(-1)(delayed(trial)(rows[i], release[i]["r"]) for i in use)
    D = pd.DataFrame([f for f, *_ in F], index=use).reindex(range(len(rows)))
    D = D.loc[:, (D.loc[use].notna().mean() > 0.6) & (D.loc[use].std() > 1e-6)]
    fixed = np.full((len(rows), 16), np.nan)
    fixed[use] = [x for _, x, _ in F]
    D.insert(0, "y", y)
    D.insert(0, "dog", dog)
    D.loc[use].to_csv(OUT / "features.csv", index=False)
    base = [f"base{i + 1}" for i in range(11)]
    # 固定モデルの区間別中央値は acc.*.median に含まれるため、残る体幹速度だけを足します。
    names = base + ["speed"] + list(D.columns[2:])
    Z = np.c_[fixed[:, :11], fixed[:, -1], D.iloc[:, 2:].to_numpy(float)]
    first, later = plan[:10], plan[10:]
    ann = np.array([n.startswith("ann.") for n in names])
    acc = np.array([not n.startswith(("ann.", "both.")) for n in names])
    out = {"n_features": len(names), "n_annotation": int(ann.sum()), "n_motion": int(acc.sum()), "trials": len(use), "dogs": len(set(dog[use]))}
    sets = {"fixed": fixed, "annotation": Z[:, ann], "motion": Z[:, acc], "everything": Z}
    for k, X in sets.items():
        a = np.array(Parallel(-1)(delayed(mean_auc)(X, y, [r]) for r in later))[:, :, 0]
        out[k] = {"logistic": a[:, 0].mean(), "ensemble": a[:, 1].mean()}
    groups = {k: np.full((len(rows), len(F[0][2][k])), np.nan) for k in F[0][2]}
    for k, X in groups.items():
        X[use] = [b[k] for *_, b in F]
        a = np.array(Parallel(-1)(delayed(mean_auc)(np.c_[fixed, X], y, [r]) for r in later))[:, :, 0]
        out[f"add_{k}"] = {"logistic": a[:, 0].mean(), "ensemble": a[:, 1].mean()}
    combos = [np.hstack([fixed, *c]) for n in range(5) for c in itertools.combinations(groups.values(), n)]
    picked, best = search(Z, y, first)
    rng = np.random.default_rng(0)
    null = np.array([v for _, v in Parallel(-1)(delayed(search)(Z, shuffle(y, dog, use, rng), first) for _ in range(NULLS))])
    again = np.array(mean_auc(Z[:, picked], y, later)).mean(1)
    out["peek"] = {"search": best, "features": [names[j] for j in picked], "logistic": again[0], "ensemble": again[1]}
    out["null"] = {"n": NULLS, "mean": null.mean(), "lo": np.quantile(null, 0.025), "hi": np.quantile(null, 0.975), "max": null.max(),
                   "over_80": (null >= 0.8).mean(), "p": (1 + (null >= best).sum()) / (1 + NULLS)}
    for k, run, X in (("nested_all", nested, Z), ("nested_motion", nested, Z[:, acc]), ("nested_body", choose, combos)):
        q = Parallel(-1)(delayed(run)(X, y, s) for r in later for s in r)
        a = [[fold_auc([(p[m], t) for p, t, _ in q[i : i + 5]]) for i in range(0, len(q), 5)] for m in (0, 1)]
        out[k] = {"logistic": np.mean(a[0]), "ensemble": np.mean(a[1]), "inner": np.mean([i for *_, i in q])}
    c = Parallel(-1)(delayed(curve)(fixed, y, dog, r, n, 100 * i + j) for n in SIZES for i, r in enumerate(later) for j in range(10))
    out["curve"] = dict(zip(map(str, SIZES), np.array(c).reshape(len(SIZES), -1).mean(1)))
    (OUT / "result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    write_tex(out)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
