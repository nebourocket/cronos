"""信号の組み合わせ × 時間窓 × 統計量を総当たりで作り、Mann-Whitney の U 検定にかけます (探索的)。

解放の 30 秒前から 10 秒後までを 0.1 秒刻みにします。試行全体の長さに依存する量は作りません。
何万個も調べると偶然でも小さな p 値が出るので、犬の中で成否を並べ替えたときの「最小の p 値」と比べます。
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from annot_mwu import DATA, OUT, extract, read

BASE = ["gazeP", "gazeF", "gazeV", "nose", "bark", "toDog", "other", "laugh", "food", "gaze", "voice"]
T = np.round(np.arange(-30, 10, 0.1), 1)


def signals(ev, R, origin):
    """origin="release" は解放の時刻、"start" は試行の開始を 0 にします (後者は解放より前だけ)。"""
    t = R + T if origin == "release" else T + 30
    valid = (t >= 0) & (True if origin == "release" else t < R)
    S = {k: np.zeros(len(T)) for k in BASE}
    on = {k + ".on": np.zeros(len(T)) for k in BASE}
    off = {k + ".off": np.zeros(len(T)) for k in BASE}
    for k in BASE:
        for a, b in ev[k]:
            S[k][(t >= a) & (t < b)] = 1
            for d, at in ((on[k + ".on"], a), (off[k + ".off"], b)):
                i = np.flatnonzero(valid & (t >= at))
                if len(i) and t[i[0]] - at < 0.1:
                    d[i[0]] += 1
    pairs = {}
    for a, b in itertools.combinations(BASE, 2):
        pairs[f"{a}&{b}"] = S[a] * S[b]
        pairs[f"{a}&!{b}"] = S[a] * (1 - S[b])
        pairs[f"{b}&!{a}"] = S[b] * (1 - S[a])
        pairs[f"{a}|{b}"] = np.maximum(S[a], S[b])
    all_ = {**S, **on, **off, **pairs}
    return np.array(list(all_.values())) * valid, valid.astype(float), list(all_)


def main():
    meta = extract(str(DATA), lambda e: None)
    y = np.array([m["y"] for m in meta], float)
    dog = np.array([m["dog"] for m in meta])
    events = [read(m["session"], m["phase"]) for m in meta]
    widths = [0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20]
    blocks, names, pre = [], [], []
    for origin in ("release", "start"):
        M, V = [], []
        for ev, R in events:
            m, v, keys = signals(ev, R, origin)
            M.append(np.concatenate([np.zeros((len(m), 1)), np.cumsum(m, 1)], 1))
            V.append(np.concatenate([[0], np.cumsum(v)]))
        M, V = np.array(M, np.float32), np.array(V)  # 試行 × 信号 × 時刻
        for w in widths:
            for s in np.arange(T[0], 10 - w + 1e-9, 0.5):
                i, j = int(round((s - T[0]) * 10)), int(round((s + w - T[0]) * 10))
                n = V[:, j] - V[:, i]
                if (n <= 0).any():
                    continue
                x = (M[:, :, j] - M[:, :, i]) / n[:, None]
                a = s if origin == "release" else s + 30
                blocks.append(x.astype(np.float32))
                names += [f"{origin}[{a:g},{a + w:g}].{k}" for k in keys]
                pre += [origin == "start" or s + w <= 0] * len(keys)
    X = np.concatenate(blocks, 1)
    pre = np.array(pre)
    keep = np.ptp(X, 0) > 0
    X, names, pre = X[:, keep], np.array(names)[keep], pre[keep]
    _, first = np.unique(X.round(5), axis=1, return_index=True)  # 同じ値の列は 1 つにします
    first.sort()
    X, names, pre = X[:, first], names[first], pre[first]
    np.savez_compressed(OUT / "features_all.npz", X=X, names=names, pre=pre)
    n, n1 = len(y), y.sum()
    n0 = n - n1
    R = rankdata(X, axis=0).astype(np.float32)
    ties = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        c = np.unique(X[:, j], return_counts=True)[1].astype(float)
        ties[j] = (c ** 3 - c).sum()
    sd = np.sqrt(n1 * n0 / 12 * ((n + 1) - ties / (n * (n - 1))))

    def z(Y):
        u = R.T @ Y - n1 * (n1 + 1) / 2
        return (np.abs(u - n1 * n0 / 2) - 0.5) / sd[:, None], u / (n1 * n0)

    zs, auc = z(y[:, None].astype(np.float32))
    p = 2 * norm.sf(zs[:, 0])
    rng = np.random.default_rng(94)
    groups = [np.flatnonzero(dog == d) for d in np.unique(dog)]
    maxima = {"pre": [], "post": []}
    for _ in range(10):
        Y = np.tile(y, (100, 1)).T.astype(np.float32)
        for k in range(100):
            for g in groups:
                Y[g, k] = rng.permutation(Y[g, k])
        q = z(Y)[0]
        maxima["pre"] += list(q[pre].max(0))
        maxima["post"] += list(q[~pre].max(0))
    for scope, mask in (("pre", pre), ("post", ~pre)):
        best = np.flatnonzero(mask)[np.argsort(p[mask])]
        limit = 2 * norm.sf(np.quantile(maxima[scope], 0.95))
        beat = np.mean(np.array(maxima[scope]) >= zs[mask, 0].max())
        print(f"== {scope}: features {mask.sum()}, p<0.05 {(p[mask] < 0.05).sum()} (chance {round(0.05 * mask.sum())}), "
              f"min p {p[best[0]]:.2g}, chance min p 5% point {limit:.2g}, P(chance beats best) {beat:.3f}")
        table = pd.DataFrame({"feature": names[best], "auc": auc[best, 0], "p": p[best],
                              "mean_success": X[y == 1][:, best].mean(0), "mean_failure": X[y == 0][:, best].mean(0)})
        table[table.p < 0.05].to_csv(OUT / f"results_all_{scope}.csv", index=False)
        print(table.head(12).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
