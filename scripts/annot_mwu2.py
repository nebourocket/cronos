"""annot_mwu.py の特徴量に、時刻ごとの状態・やり取りの順序・人の側の応じ方などを足して U 検定します (探索的)。

試行全体を対象にする特徴量は、試行の長さに引きずられるので作りません。FDR 補正はしません。
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from annot_mwu import DATA, OUT, extract, merge, read, total, both

DOG = ("gazeP", "gazeF", "gazeV", "nose", "gaze")
HUMAN = ("toDog", "other", "laugh", "food", "voice")


def inside(v, t):
    return any(a <= t < b for a, b in v)


def features(ev, R):
    f = {}
    # 解放を基準にした 0.5 秒ごとの状態
    for t in np.arange(-15, 10.01, 0.5):
        if R + t >= 0:
            for k in DOG + ("toDog", "voice", "food", "laugh"):
                f[f"at{t:+.1f}.{k}"] = float(inside(ev[k], R + t))
    windows = {f"rel[{a},{b}]": (R + a, R + b) for a, b in
               ((-20, -10), (-10, -5), (-5, -3), (-3, -1), (-1, 0), (-1, 1), (0, 1), (1, 2), (2, 3), (3, 5), (5, 7), (7, 10), (0, 3), (0, 7), (-3, 3))}
    start = ev["food"][0][0] if ev["food"] else np.nan
    for i in range(4):
        windows[f"preQ{i + 1}"] = (R * i / 4, R * (i + 1) / 4)
    for d in (2, 5, 10):
        windows[f"afterFood{d}"] = (start, min(start + d, R))
        windows[f"firstSec{d}"] = (0, min(d, R))
    for w, (s, e) in windows.items():
        s = max(s, 0)
        if not e - s > 0:
            continue
        n = e - s
        c = {k: [(max(a, s), min(b, e)) for a, b in v if min(b, e) > max(a, s)] for k, v in ev.items()}
        for k, v in c.items():
            d = [b - a for a, b in v]
            f[f"{w}.{k}.ratio"] = total(v) / n
            f[f"{w}.{k}.onsets"] = sum(s <= a < e for a, _ in ev[k]) / n
            f[f"{w}.{k}.longest_share"] = max(d, default=0) / n
        for a in DOG:
            for b in ("toDog", "voice", "food"):
                f[f"{w}.{a}&{b}"] = total(both(c[a], c[b])) / n
                f[f"{w}.{a}-without-{b}"] = (total(c[a]) - total(both(c[a], c[b]))) / n
        f[f"{w}.no_annotated_dog_state"] = 1 - total(c["gaze"] + c["gazeV"] + c["nose"]) / n
        f[f"{w}.human_minus_dog"] = (total(c["voice"]) - total(c["gaze"])) / n

    # 注視の順序 (前の状態 → 次の状態 → その次)
    states = sorted((a, b, k) for k in ("gazeP", "gazeF", "gazeV", "nose") for a, b in ev[k])
    for w, (s, e) in {"pre": (0, R), "post10": (R, R + 10), "near": (R - 5, R + 5)}.items():
        seq = [k for a, _, k in states if s <= a < e]
        kinds = ("gazeP", "gazeF", "gazeV", "nose")
        for x in kinds:
            for y in kinds:
                for z in kinds:
                    if x != y and y != z:
                        f[f"{w}.tri.{x}-{y}-{z}"] = float(any(seq[i:i + 3] == [x, y, z] for i in range(len(seq) - 2)))
        pairs = list(zip(seq, seq[1:]))
        if pairs:
            q = np.array([pairs.count(p) for p in set(pairs)]) / len(pairs)
            f[f"{w}.trans_entropy"] = float(-(q * np.log2(q)).sum())
        f[f"{w}.n_kinds"] = len(set(seq))
        f[f"{w}.alternate_food_person"] = sum({x, y} == {"gazeF", "gazeP"} for x, y in pairs) / (e - max(s, 0))
        f[f"{w}.alternate_social_v"] = sum((x in ("gazeF", "gazeP")) != (y in ("gazeF", "gazeP")) for x, y in pairs) / (e - max(s, 0))

    # 人のきっかけと犬の状態の前後関係
    for cue in HUMAN:
        onsets = [a for a, _ in ev[cue] if a < R]
        offsets = [b for _, b in ev[cue] if b < R]
        if not onsets:
            continue
        for k in DOG:
            f[f"already.{k}@{cue}"] = np.mean([inside(ev[k], t) for t in onsets])
            for d in (0.5, 1, 2):
                f[f"gain.{k}.{cue}.{d}"] = np.mean([int(inside(ev[k], t + d)) - int(inside(ev[k], t - d)) for t in onsets])
                f[f"after_end.{k}.{cue}.{d}"] = np.mean([inside(ev[k], t + d) for t in offsets]) if offsets else np.nan
            f[f"first_cue_response.{k}.{cue}"] = float(any(onsets[0] <= a <= onsets[0] + 2 for a, _ in ev[k]))
            f[f"last_cue_response.{k}.{cue}"] = float(any(onsets[-1] <= a <= onsets[-1] + 2 for a, _ in ev[k]))
    # 犬の行動に人が応じるか (人の側の応じ方)
    for k in DOG:
        looks = [a for a, _ in ev[k] if a < R]
        if not looks:
            continue
        for h in ("toDog", "voice", "food", "laugh"):
            for d in (1, 2, 4):
                f[f"human_follows.{h}.{k}.{d}"] = np.mean([any(t <= a <= t + d for a, _ in ev[h]) for t in looks])
            f[f"already_{h}@{k}"] = np.mean([inside(ev[h], t) for t in looks])

    # 解放後の最初の行動
    for k in DOG:
        lat = min((max(a, R) - R for a, b in ev[k] if b > R), default=np.inf)
        for d in (0.5, 1, 2, 3, 5, 7):
            f[f"post_first.{k}.within{d}"] = float(lat <= d)
        f[f"post_first.{k}.latency_capped"] = min(lat, 10)
    for k in ("toDog", "voice", "laugh", "food", "other"):
        v = [b - a for a, b in merge(ev[k]) if a < R]
        gaps = np.diff([a for a, _ in ev[k] if a < R])
        f[f"pre.{k}.burstiness"] = (gaps.std() - gaps.mean()) / (gaps.std() + gaps.mean()) if len(gaps) > 1 else np.nan
        f[f"pre.{k}.total_seconds"] = sum(v)
        f[f"pre.{k}.silence_max"] = max(np.diff([0] + [a for a, _ in ev[k] if a < R] + [R]))
    return f


def main():
    meta = extract(str(DATA), lambda e: None)
    X = pd.DataFrame([features(*read(m["session"], m["phase"])) for m in meta])
    y = np.array([m["y"] for m in meta])
    X = X.loc[:, (X.nunique() > 1) & (X.notna().sum() >= 0.5 * len(X))].T.drop_duplicates().T
    rows = []
    for name in X:
        v = X[name].to_numpy(float)
        ok = ~np.isnan(v)
        a, b = v[ok & (y == 1)], v[ok & (y == 0)]
        if min(len(a), len(b)) < 10 or len(np.unique(v[ok])) < 2:
            continue
        u, p = mannwhitneyu(a, b)
        rows.append({"feature": name, "mean_success": a.mean(), "mean_failure": b.mean(), "auc": u / (len(a) * len(b)), "p": p})
    r = pd.DataFrame(rows).sort_values("p")
    r.to_csv(OUT / "results2.csv", index=False)
    pre = r.feature.str.match(r"at-|rel\[-\d+,(-\d+|0)\]|preQ|afterFood|firstSec|pre\.|already|gain|after_end|first_cue|last_cue|human_follows")
    print("features", len(r), "p<0.05", (r.p < 0.05).sum(), "chance", round(0.05 * len(r)),
          "| pre-release features", pre.sum(), "p<0.05", (pre & (r.p < 0.05)).sum(), "chance", round(0.05 * pre.sum()))
    print("--- pre-release"); print(r[pre].head(20).round(4).to_string(index=False))
    print("--- after release"); print(r[~pre].head(20).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
