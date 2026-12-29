"""PRE を使わない加速度モデルの係数を固定し、学習に使っていない犬で一度だけ評価します。

freeze: 既存の116試行で学習し、scripts/accfreeze.json に保存します (既にあれば停止)。
        交差検証の AUC と、必要な犬の頭数の概算も同じファイルに残します。
score : 新しい犬の試行だけを採点し、data/others/accfreeze/score.json に保存します (既にあれば停止)。
        先に orient と motion3 を実行し、rows.json に新しいセッションを含めてください。
        犬名の表記が学習時と違うと新しい犬と誤認するため、採点前に確認してください。
頭数の概算は既存の29頭の復元抽出によるもので、新しい犬の個体差を小さく見積もる可能性があります。
"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from accplus import DATA, GUARD, HERE, RAW, fold_auc, load, prepare, ridge, segments

GROUPS = ("base", "seg", "speed")
MODEL = HERE / "accfreeze.json"
SCORE = DATA / "accfreeze/score.json"


def features(row, release):
    """モデルに使う加速度と体幹速度だけを読みます (PRE と心電図は不要です)。"""
    end = release - GUARD
    t, v = load(RAW / "CRONOS_SESSION" / row["session"] / row["phase"] / "movella_dot.csv", end)
    speed = row["pose"][-1]
    return [*row["base"], *segments(t, np.linalg.norm(v[:, 4:], axis=1), end), np.nan if speed is None else speed]


def dataset(keep):
    rows = json.loads((DATA / "motion3/rows.json").read_text())
    release = json.loads((DATA / "orient/inputs.json").read_text())
    pairs = [(i, r, d["r"]) for i, (r, d) in enumerate(zip(rows, release, strict=True)) if r.get("base") and keep(r["dog"])]
    X = np.array(Parallel(-1)(delayed(features)(r, t) for _, r, t in pairs), float)
    return X, np.array([r["y"] for _, r, _ in pairs]), np.array([r["dog"] for _, r, _ in pairs]), [i for i, *_ in pairs]


def apply(model, X):
    x = np.where(np.isnan(X), model["median"], X)
    z = (x - np.array(model["mean"])) / np.array(model["sd"])
    return 1 / (1 + np.exp(-(z @ np.array(model["coef"]) + model["intercept"])))


def dog_bootstrap(parts, dogs, n, draws=1000):
    """犬を n 頭復元抽出したときの AUC です。parts は (犬, 予測, 正解) の組です。"""
    rng, out = np.random.default_rng(1), []
    for _ in range(draws):
        w = dict(zip(*np.unique(rng.choice(dogs, n), return_counts=True)))
        win = total = 0
        for g, p, y in parts:
            v = np.array([w.get(d, 0) for d in g], float)
            a, b = y == 1, y == 0
            d, pair = p[a][:, None] - p[b][None], np.outer(v[a], v[b])
            win, total = win + (pair * ((d > 0) + 0.5 * (d == 0))).sum(), total + pair.sum()
        if total:
            out.append(win / total)
    return np.array(out)


def freeze():
    if MODEL.exists():
        sys.exit(f"{MODEL} exists: the model is already frozen")
    X, y, dog, ids = dataset(lambda d: True)
    assert len(y) == 116
    at = {i: j for j, i in enumerate(ids)}
    plan = json.loads((DATA / "accplus/inputs.json").read_text())["plan"][10:]
    cv = [[(dog[te], ridge(X, y, tr, te), y[te]) for s in r for tr, te in [[[at[i] for i in s[k]] for k in ("train", "test")]]] for r in plan]
    auc = [fold_auc([(p, t) for _, p, t in r]) for r in cv]
    a, _ = prepare(X, X)
    fit = LogisticRegression(alpha=20.0, class_weight="balanced", max_iter=2000).fit(a, y)
    med = np.nanmedian(X, 0)
    filled = np.where(np.isnan(X), med, X)
    model = {
        "groups": GROUPS, "trials": len(y), "dogs": sorted(set(dog)),
        "median": med.tolist(), "mean": filled.mean(0).tolist(), "sd": (filled.std(0) + 1e-9).tolist(),
        "coef": fit.coef_[0].tolist(), "intercept": float(fit.intercept_[0]),
        "cv_auc_mean": float(np.mean(auc)), "cv_auc_min": min(auc), "cv_auc_max": max(auc),
    }
    assert np.allclose(apply(model, X), fit.predict_proba(a)[:, 1])
    # 新しい犬は1つのモデルで採点するため、外側分割をまとめず分割内の組で標準誤差を近似します。
    sizes = [15, 20, 30, 40, 60, 80]
    sd = Parallel(-1)(delayed(lambda n: np.std(np.concatenate([dog_bootstrap(r, np.unique(dog), n, 200) for r in cv[:10]])))(n) for n in sizes)
    model["power_vs_chance"] = [
        {"dogs": n, "auc_sd": float(s), **{f"true_auc_{a}": float(norm.cdf((a - 0.5) / s - 1.96)) for a in (0.65, 0.7, 0.75)}}
        for n, s in zip(sizes, sd)
    ]
    MODEL.write_text(json.dumps(model, indent=2, default=float) + "\n")
    print(json.dumps({k: model[k] for k in ("cv_auc_mean", "cv_auc_min", "cv_auc_max", "power_vs_chance")}, indent=1))


def score():
    if SCORE.exists():
        sys.exit(f"{SCORE} exists: the one-time evaluation is already done")
    model = json.loads(MODEL.read_text())
    seen = {d.strip().lower() for d in model["dogs"]}
    X, y, dog, _ = dataset(lambda d: d.strip().lower() not in seen)
    if len(set(y)) < 2:
        sys.exit(f"{len(y)} usable trials from new dogs: both outcomes are required")
    p = apply(model, X)
    boot = dog_bootstrap([(dog, p, y)], np.unique(dog), len(set(dog)), 2000)
    result = {"dogs": len(set(dog)), "names": sorted(set(dog)), "trials": len(y), "success": int(y.sum()), "roc_auc": fold_auc([(p, y)]), "ci": np.quantile(boot, [0.025, 0.975]).tolist(), "p": p.tolist(), "y": y.tolist()}
    SCORE.parent.mkdir(exist_ok=True)
    SCORE.write_text(json.dumps(result, indent=2, default=float))
    print({k: result[k] for k in ("dogs", "trials", "success", "roc_auc", "ci")})


if __name__ == "__main__":
    {"freeze": freeze, "score": score}[sys.argv[1]]()
