"""総当たりの特徴量で、Elastic Net と Ensemble (soft voting) の特徴量の数とハイパーパラメータを細かく選びます。

特徴量の順位づけと設定の選択は outer fold の学習試行だけで行うので、評価試行の答えは使いません。
(順位づけは inner fold より外で行うため inner の AUC は高めに出ますが、outer の成績は偏りません。)
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from annot_mwu import DATA, OUT, extract
from annotation_bcd import best_threshold, foldMetrics, folds, vote_fit

TOPS = (3, 5, 10, 20, 40, 80, 160)
EN = [(c, l1) for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1) for l1 in (0, 0.25, 0.5, 0.75, 1)]


def elastic_net(V, y, g):
    """inner fold の AUC が最大の (C, l1_ratio) で学習し直します。"""
    def model(c, l1, tr):
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=c, l1_ratio=l1, penalty="elasticnet", solver="saga", class_weight="balanced", max_iter=3000)).fit(V[tr], y[tr])

    best = None
    for c, l1 in EN:
        val = []
        for j, (tr, te) in enumerate(g):
            val += [{"fold": j, "y": int(y[i]), "p": float(v)} for i, v in zip(te, model(c, l1, tr).predict_proba(V[te])[:, 1])]
        auc = foldMetrics(val)["roc_auc"]
        if best is None or auc > best[0]:
            best = (auc, c, l1, best_threshold(val))
    auc, c, l1, thr = best
    train = np.concatenate([g[0][0], g[0][1]])
    m = model(c, l1, train)
    return auc, thr, lambda te: m.predict_proba(V[te])[:, 1]


def ensemble(V, y, g_rows, inner):
    with_x = lambda part: [{"dog": r["dog"], "y": r["y"], "x": V[r["i"]]} for r in part]
    f, hp = vote_fit(with_x(g_rows), [{k: with_x(v) for k, v in h.items()} for h in inner])
    return hp["inner_auc"], hp["threshold"], lambda te: np.array([f.predict({"x": V[i]}) for i in te])


def main():
    meta = extract(str(DATA), lambda e: None)
    y = np.array([m["y"] for m in meta])
    d = np.load(OUT / "features_all.npz")
    X, pre = d["X"], d["pre"]
    result = []
    for scope, mask in (("pre", pre), ("pre+post", np.ones_like(pre))):
        V = X[:, mask]
        for model in ("elastic_net", "ensemble"):
            scores = []
            for seed in (94, 95, 96):
                rows = [{"dog": m["dog"], "y": m["y"], "i": i, "x": []} for i, m in enumerate(meta)]
                oof = []
                for k, g in enumerate(folds(rows, 5, seed)):
                    train = np.array([r["i"] for r in g["train"]])
                    test = np.array([r["i"] for r in g["test"]])
                    order = np.argsort(np.nan_to_num(mannwhitneyu(V[train[y[train] == 1]], V[train[y[train] == 0]], axis=0).pvalue, nan=1))
                    inner = folds(g["train"], 4, 950 + k)
                    best = None
                    for top in TOPS:
                        W = V[:, order[:top]]
                        if model == "elastic_net":
                            pairs = [(np.array([r["i"] for r in h["train"]]), np.array([r["i"] for r in h["test"]])) for h in inner]
                            auc, thr, predict = elastic_net(W, y, pairs)
                        else:
                            auc, thr, predict = ensemble(W, y, g["train"], inner)
                        if best is None or auc > best[0]:
                            best = (auc, thr, predict, top)
                    oof += [{"fold": k, "y": int(y[i]), "p": float(v), "thr": best[1]} for i, v in zip(test, best[2](test))]
                    print(scope, model, seed, k, "top", best[3], flush=True)
                m = foldMetrics(oof)
                scores.append(m)
                print(scope, model, seed, round(m["roc_auc"], 3), flush=True)
            result.append({"scope": scope, "model": model, **{key: np.mean([s[key] for s in scores]) for key in ("roc_auc", "macro_f1", "balanced_accuracy", "ap")},
                           "auc_min": min(s["roc_auc"] for s in scores), "auc_max": max(s["roc_auc"] for s in scores)})
            print(pd.DataFrame(result).to_string(index=False), flush=True)
            pd.DataFrame(result).to_csv(OUT / "ml_tune.csv", index=False)


if __name__ == "__main__":
    main()
