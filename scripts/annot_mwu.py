"""annotation.csv から思いつく限りの特徴量を作り、成功と失敗を Mann-Whitney の U 検定で比べます (探索的)。

区間ごとに分けます。解放後の行動は成否そのものを含みうるので、解放前 (pre) と分けて読みます。
犬の反復があるため、試行を独立とみなす p 値に加えて、犬ごとに成否ラベルを並べ替えた p 値も出します。
"""
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from annotation_bcd import extract

DATA = Path(os.environ.get("CRONOS_DATA") or "/mnt/c/cronos_data_edit")
OUT = Path(__file__).resolve().parent.parent / "data" / "others" / "annot_mwu"
L = {"gazeP": "参加者を見る", "gazeF": "犬が餌を持っている参加者を見ている", "gazeV": "V字の端を見る",
     "nose": "鼻を地面につけている", "bark": "鳴いている", "toDog": "犬に話しかける", "other": "犬以外に話す",
     "laugh": "笑う", "food": "犬に餌を見せる"}
RELEASE = "参加者が餌を置いてから座り，犬がブリーダーから解放される"


def read(session, phase):
    ev = {k: [] for k in L}
    release = []
    for r in csv.reader(open(DATA / "CRONOS_SESSION" / session / phase / "annotation.csv", encoding="utf-8-sig")):
        if len(r) < 7 or r[0].startswith("#"):
            continue
        a, b, label = float(r[2]), float(r[3]), r[6]
        if label == RELEASE:
            release.append((a + b) / 2)
        for k, v in L.items():
            if label == v:
                ev[k].append((a, b))
    ev["gaze"] = sorted(ev["gazeP"] + ev["gazeF"])  # 参加者への注視 (餌の有無を問わない)
    ev["voice"] = sorted(ev["toDog"] + ev["other"] + ev["laugh"])
    return {k: sorted(v) for k, v in ev.items()}, min(release)


def merge(v):
    out = []
    for a, b in sorted(v):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def total(v):
    return sum(b - a for a, b in merge(v))


def both(u, v):
    return [(max(a, c), min(b, d)) for a, b in merge(u) for c, d in merge(v) if min(b, d) > max(a, c)]


def features(ev, R):
    f = {"release_time": R}
    start = ev["food"][0][0] if ev["food"] else np.nan
    f["food_first_onset"], f["food_to_release"] = start, R - start
    end = max([b for v in ev.values() for _, b in v] + [R])
    windows = {"pre": (0, R), "pre2": (R - 2, R), "pre5": (R - 5, R), "pre10": (R - 10, R),
               "preH1": (0, R / 2), "preH2": (R / 2, R), "demo": (start, R),
               "post2": (R, R + 2), "post5": (R, R + 5), "post10": (R, R + 10), "all": (0, end)}
    for w, (s, e) in windows.items():
        if not e - max(s, 0) > 0:
            continue
        s = max(s, 0)
        n = e - s
        c = {k: [(max(a, s), min(b, e)) for a, b in v if min(b, e) > max(a, s)] for k, v in ev.items()}
        for k, v in c.items():
            d = [b - a for a, b in v]
            p = f"{w}.{k}"
            f[p + ".ratio"] = total(v) / n
            f[p + ".rate"] = len(v) / n
            f[p + ".count"] = len(v)
            f[p + ".any"] = float(bool(v))
            f[p + ".dur_mean"] = np.mean(d) if d else 0
            f[p + ".dur_max"] = max(d, default=0)
            f[p + ".dur_sd"] = np.std(d) if len(d) > 1 else np.nan
            f[p + ".first"] = v[0][0] - s if v else np.nan
            f[p + ".last_gap"] = e - v[-1][1] if v else np.nan
            gaps = [v[i + 1][0] - v[i][1] for i in range(len(v) - 1)]
            f[p + ".gap_mean"] = np.mean(gaps) if gaps else np.nan
            f[p + ".gap_cv"] = np.std(gaps) / np.mean(gaps) if len(gaps) > 1 and np.mean(gaps) > 0 else np.nan
        # 同時に起きている割合と、その条件付き割合
        for a in ("gaze", "gazeF", "gazeP", "gazeV", "nose"):
            for b in ("toDog", "other", "laugh", "food", "nose"):
                if a != b:
                    o = total(both(c[a], c[b]))
                    f[f"{w}.{a}&{b}.ratio"] = o / n
                    f[f"{w}.{a}|{b}.cond"] = o / total(c[b]) if c[b] else np.nan
        # きっかけのあと k 秒以内に反応が始まる割合と、潜時
        for cue in ("toDog", "other", "laugh", "food", "voice"):
            for resp in ("gaze", "gazeP", "gazeF", "gazeV", "nose"):
                if not c[cue]:
                    continue
                lat = [min((a - t for a, _ in c[resp] if a >= t), default=np.inf) for t, _ in c[cue]]
                for k in (1, 2, 3, 5):
                    f[f"{w}.{cue}>{resp}.within{k}"] = np.mean([x <= k for x in lat])
                fin = [x for x in lat if np.isfinite(x)]
                f[f"{w}.{cue}>{resp}.latency"] = np.median(fin) if fin else np.nan
                f[f"{w}.{resp}@{cue}.onset_during"] = np.mean([any(t <= a <= u for a, _ in c[resp]) for t, u in c[cue]])
        # 注視の先の移り変わりと偏り
        seq = [k for _, k in sorted((a, k) for k in ("gazeP", "gazeF", "gazeV", "nose") for a, _ in c[k])]
        f[f"{w}.switch.rate"] = sum(x != y for x, y in zip(seq, seq[1:])) / n
        for x in ("gazeP", "gazeF", "gazeV", "nose"):
            f[f"{w}.first_is_{x}"] = float(bool(seq) and seq[0] == x)
            f[f"{w}.last_is_{x}"] = float(bool(seq) and seq[-1] == x)
            for y in ("gazeP", "gazeF", "gazeV", "nose"):
                f[f"{w}.{x}-{y}.trans"] = sum(p == x and q == y for p, q in zip(seq, seq[1:])) / n
        share = np.array([total(c[k]) for k in ("gazeP", "gazeF", "gazeV", "nose")])
        if share.sum() > 0:
            q = share[share > 0] / share.sum()
            f[f"{w}.attention.entropy"] = float(-(q * np.log2(q)).sum())
            f[f"{w}.social_index"] = (share[0] + share[1] - share[2] - share[3]) / share.sum()
        f[f"{w}.toDog_share_of_voice"] = total(c["toDog"]) / total(c["voice"]) if c["voice"] else np.nan
    # 前半から後半への変化と、直前の増え方
    for k in list(L) + ["gaze", "voice"]:
        for m in ("ratio", "rate"):
            f[f"trend.{k}.{m}"] = f.get(f"preH2.{k}.{m}", np.nan) - f.get(f"preH1.{k}.{m}", np.nan)
            f[f"ramp.{k}.{m}"] = f.get(f"pre5.{k}.{m}", np.nan) - f.get(f"pre.{k}.{m}", np.nan)
            f[f"release_jump.{k}.{m}"] = f.get(f"post5.{k}.{m}", np.nan) - f.get(f"pre5.{k}.{m}", np.nan)
    return f


def main():
    meta = extract(str(DATA), lambda e: None)
    X = pd.DataFrame([features(*read(m["session"], m["phase"])) for m in meta])
    y = np.array([m["y"] for m in meta])
    dog = np.array([m["dog"] for m in meta])
    X = X.loc[:, X.nunique(dropna=True) > 1]
    X = X.loc[:, X.notna().sum() >= 0.5 * len(X)]
    X = X.T.drop_duplicates().T  # 同じ値の列は 1 つだけ検定します
    rows = []
    for name in X:
        v = X[name].to_numpy(float)
        ok = ~np.isnan(v)
        a, b = v[ok & (y == 1)], v[ok & (y == 0)]
        if min(len(a), len(b)) < 10 or len(np.unique(v[ok])) < 2:
            continue
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"feature": name, "n_success": len(a), "n_failure": len(b), "mean_success": a.mean(),
                     "mean_failure": b.mean(), "auc": u / (len(a) * len(b)), "p": p})
    r = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    r["q_bh"] = np.minimum.accumulate((r.p * len(r) / (r.index + 1))[::-1])[::-1].clip(upper=1)
    # 犬の反復への対応: 成否ラベルを犬の中で並べ替えます (犬ごとの成功しやすさは保たれます)。
    rng = np.random.default_rng(94)
    groups = [np.flatnonzero(dog == d) for d in np.unique(dog)]
    top = r.index[r.p < 0.05]
    for i in top:
        v = X[r.feature[i]].to_numpy(float)
        ok = ~np.isnan(v)
        rank = np.full(len(v), np.nan)
        rank[ok] = pd.Series(v[ok]).rank().to_numpy()
        stat = lambda yy: rank[ok & (yy == 1)].mean() - rank[ok & (yy == 0)].mean()
        obs, hit, B = abs(stat(y)), 0, 5000
        for _ in range(B):
            yy = y.copy()
            for g in groups:
                yy[g] = rng.permutation(y[g])
            hit += abs(stat(yy)) >= obs - 1e-12
        r.loc[i, "p_within_dog"] = (hit + 1) / (B + 1)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "results.csv", index=False)
    pre = r.feature.str.match(r"(pre|demo|trend|ramp|food|release_time)") & ~r.feature.str.startswith("release_jump")
    print("trials", len(y), "success", y.sum(), "features", len(r))
    print("p<0.05", (r.p < 0.05).sum(), "expected by chance", round(0.05 * len(r)), "q<0.05", (r.q_bh < 0.05).sum(),
          "pre-release q<0.05", (pre & (r.q_bh < 0.05)).sum())
    cols = ["feature", "mean_success", "mean_failure", "auc", "p", "q_bh", "p_within_dog"]
    print("--- q<0.05 top"); print(r[r.q_bh < 0.05][cols].head(30).to_string(index=False))
    print("--- pre-release p<0.05 top"); print(r[pre & (r.p < 0.05)][cols].head(25).to_string(index=False))


if __name__ == "__main__":
    main()
