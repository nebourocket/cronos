"""総当たりの特徴量から、学習試行だけで p<0.05 を選んで判別します (主解析と同じ soft voting)。"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from annot_mwu import DATA, OUT, extract
from annotation_bcd import foldMetrics, folds, vote_fit


def main():
    meta = extract(str(DATA), lambda e: None)
    y = np.array([m["y"] for m in meta])
    d = np.load(OUT / "features_all.npz")
    X, pre = d["X"], d["pre"]
    result = []
    for scope, mask in (("pre", pre), ("pre+post", np.ones_like(pre))):
        V = X[:, mask]
        for how in ("train_only", "all_trials (leak)"):
            aucs, f1s, counts = [], [], []
            for seed in (94, 95, 96):
                rows = [{"dog": m["dog"], "y": m["y"], "i": i, "x": []} for i, m in enumerate(meta)]
                oof = []
                for k, g in enumerate(folds(rows, 5, seed)):
                    idx = np.array([r["i"] for r in g["train"]]) if how == "train_only" else np.arange(len(y))
                    p = mannwhitneyu(V[idx[y[idx] == 1]], V[idx[y[idx] == 0]], axis=0).pvalue
                    cols = np.flatnonzero(p < 0.05)
                    counts.append(len(cols))
                    with_x = lambda part: [{**r, "x": V[r["i"], cols]} for r in part]
                    inner = [{key: with_x(v) for key, v in h.items()} for h in folds(g["train"], 4, 950 + k)]
                    f, hp = vote_fit(with_x(g["train"]), inner)
                    oof += [{"fold": k, "y": r["y"], "p": f.predict(r), "thr": hp["threshold"]} for r in with_x(g["test"])]
                m = foldMetrics(oof)
                aucs.append(m["roc_auc"])
                f1s.append(m["macro_f1"])
                print(scope, how, seed, round(m["roc_auc"], 3), flush=True)
            result.append({"scope": scope, "selection": how, "roc_auc": np.mean(aucs), "auc_min": min(aucs),
                           "auc_max": max(aucs), "macro_f1": np.mean(f1s), "n_features": np.median(counts)})
            print(result[-1], flush=True)
    pd.DataFrame(result).to_csv(OUT / "ml_all.csv", index=False)


if __name__ == "__main__":
    main()
