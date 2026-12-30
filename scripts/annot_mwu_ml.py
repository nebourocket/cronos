"""Mann-Whitney U 検定で p<0.05 の特徴量だけで、成否を判別します。

選択は outer fold の学習試行だけで行います (nested)。全試行で選ぶ方法は、答えが漏れる参考値として並べます。
欠測のある特徴量は使いません (補完しません)。
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from annot_mwu import OUT, extract, features, read, DATA
from annotation_bcd import foldMetrics, folds, vote_fit


def main():
    meta = extract(str(DATA), lambda e: None)
    X = pd.DataFrame([features(*read(m["session"], m["phase"])) for m in meta]).dropna(axis=1)
    X = X.loc[:, X.nunique() > 1].T.drop_duplicates().T
    V, y = X.to_numpy(float), np.array([m["y"] for m in meta])
    pre = np.array([c.startswith(("pre", "demo", "trend", "ramp", "food", "release_time")) and not c.startswith("release_jump") for c in X.columns])
    scopes = {"pre": pre, "pre+post": np.array([not c.startswith("all.") for c in X.columns]), "whole": np.ones(len(X.columns), bool)}

    def select(idx, mask):
        p = np.array([mannwhitneyu(V[idx[y[idx] == 1], j], V[idx[y[idx] == 0], j]).pvalue if mask[j] and np.ptp(V[idx, j]) > 0 else 1
                      for j in range(V.shape[1])])
        chosen = np.flatnonzero(p < 0.05)
        return chosen if len(chosen) else np.array([np.nanargmin(np.where(mask, p, np.inf))])

    result = []
    for scope, mask in scopes.items():
        for how in ("train_only", "all_trials (leak)"):
            aucs, f1s, counts = [], [], []
            for seed in (94, 95, 96, 97, 98):
                rows = [{"dog": m["dog"], "y": m["y"], "i": i, "x": []} for i, m in enumerate(meta)]
                oof = []
                for k, g in enumerate(folds(rows, 5, seed)):
                    idx = np.array([d["i"] for d in g["train"]])
                    cols = select(idx if how == "train_only" else np.arange(len(y)), mask)
                    counts.append(len(cols))
                    with_x = lambda part: [{**d, "x": V[d["i"], cols].tolist()} for d in part]
                    inner = [{key: with_x(v) for key, v in h.items()} for h in folds(g["train"], 4, 950 + k)]
                    f, hp = vote_fit(with_x(g["train"]), inner)
                    oof += [{"fold": k, "y": d["y"], "p": f.predict(d), "thr": hp["threshold"]} for d in with_x(g["test"])]
                m = foldMetrics(oof)
                aucs.append(m["roc_auc"])
                f1s.append(m["macro_f1"])
            result.append({"scope": scope, "selection": how, "roc_auc": np.mean(aucs), "auc_min": min(aucs), "auc_max": max(aucs),
                           "macro_f1": np.mean(f1s), "n_features": np.median(counts)})
            print(result[-1], flush=True)
    pd.DataFrame(result).to_csv(OUT / "ml.csv", index=False)


if __name__ == "__main__":
    main()
