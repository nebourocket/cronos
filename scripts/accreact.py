"""示範の出来事や人の動きに対する犬の反応を特徴量にし、固定モデル (accfreeze) への追加効果を調べます。

入力は解放2秒前まで。PRE は使いません。結果を見る前に決めた13群と、波形の無作為畳み込み
(ROCKET 型) を、accplus と同じ新しい犬分割30通りで比べます。固定モデルの係数は変えません。
制約: interaction_frames の列は行を終点で切りますが、体長・声の雑音水準・人の役割の推定に試行全体を
使い、平滑化も終点を最大約1秒越えます。該当する群と strict_* は厳密な事前予測ではありません。
固定モデルはこの列を使いません。
実行: accplus.py の後に bash scripts/heavy.sh python3 -W ignore scripts/accreact.py
出力: data/others/accreact/ (result.csv と修論用の .tex)
"""
import os

for name in ("OMP", "OPENBLAS", "MKL"):
    os.environ[f"{name}_NUM_THREADS"] = "1"
import collections
import itertools
import json
import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis, skew
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from accfreeze import dog_bootstrap
from accplus import DATA, GUARD, RAW, ROOT, fold_auc, load, prepare, ridge, segments

OUT = DATA / "accreact"
LABELS = {
    "event": "餌の提示・声かけへの反応", "gazeact": "注視中の活動", "humanstate": "人の移動中・着席後の差",
    "couple": "人の動きとの相関", "orient": "視線角度・距離", "turn": "方向転換", "strain": "低周波の加速度",
    "shape": "加速度の分布", "lags": "複数の時間差の自己相関", "endstate": "終了直前の変化",
    "voice": "人の声", "human": "人の動き・心拍", "dogpose": "犬の姿勢",
}


def log(x):
    return np.log(x + 0.05)


def med(x):
    x = x[np.isfinite(x)]
    return np.median(x) if len(x) >= 10 else np.nan


def corr(a, b):
    k = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[k], b[k])[0, 1] if k.sum() >= 8 and a[k].std() > 0 and b[k].std() > 0 else np.nan


def events(path, end):
    """終点より前に始まる注釈を、終点で切ってラベルごとに返します。"""
    s = path.read_text()
    T = {a: int(b) / 1000 for a, b in re.findall(r'TIME_SLOT_ID="(.*?)"\s+TIME_VALUE="(\d+)"', s)}
    out = collections.defaultdict(list)
    pattern = r'TIME_SLOT_REF1="([^"]+)"\s+TIME_SLOT_REF2="([^"]+)"[^>]*>\s*<ANNOTATION_VALUE>(.*?)</ANNOTATION_VALUE>'
    for a, b, label in re.findall(pattern, s):
        if T[a] < end:
            out[label].append((T[a], min(T[b], end)))
    return out


def speed_signal(v):
    q = v[:, :4] / np.linalg.norm(v[:, :4], axis=1, keepdims=True)
    return q, np.r_[0, 2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0, 1)) * 60]


def react(row, release):
    end, folder = release - GUARD, RAW / "CRONOS_SESSION" / row["session"] / row["phase"]
    t, v = load(folder / "movella_dot.csv", end)
    m, (q, w) = np.linalg.norm(v[:, 4:], axis=1), speed_signal(v)
    ev, f = events(folder / "annotation.eaf", end), {}
    level = lambda a, b: log(med(m[(t >= a) & (t < b)]))

    def onset(label, h):
        x = np.array([level(a, min(a + h, end)) - level(a - h, a) for a, _ in ev[label]])
        x = x[np.isfinite(x)]
        return x.mean() if len(x) else np.nan

    def during(*labels):
        k = np.zeros(len(t), bool)
        for a, b in (e for label in labels for e in ev[label]):
            k |= (t >= a) & (t < b)
        return k

    contrast = lambda x, k: log(med(x[k])) - log(med(x[~k]))
    gaze = during("LOOKING_AT_PARTICIPANT", "LOOKING_AT_PARTICIPANT_WITH_FOOD")
    f["event"] = [onset("PRESENTING_FOOD", 3), onset("SPEAKING_TO_DOG", 2)]
    f["gazeact"] = [contrast(m, gaze), log(med(m[gaze])), onset("LOOKING_AT_PARTICIPANT", 2), contrast(m, during("SPEAKING_TO_DOG"))]

    p = pd.read_parquet(ROOT / "data/output/interaction_frames" / f"{row['session']}_{row['phase']}.parquet")
    p = p[p.t_sec < end]
    P = lambda c: p[c].to_numpy(float)
    ts, walk, seat = P("t_sec"), P("par_loco_speed"), P("par_seated")
    acc = np.interp(ts, t, m)
    f["humanstate"] = [contrast(acc, walk > np.nanmedian(walk)), contrast(acc, seat > 0.5), np.nanmean(seat)]
    sec = pd.DataFrame({"a": acc, "w": walk, "d": P("dist_dog_par"), "s": P("speech_prob")})
    sec = sec.groupby(np.floor(ts).astype(int)).mean().to_numpy()
    a = log(sec[:, 0])
    f["couple"] = [corr(a, sec[:, 1]), corr(a[1:], sec[:-1, 1]), corr(a, sec[:, 2]), corr(a, sec[:, 3])]
    angle = P("dog_gaze_angle_par")
    f["orient"] = [med(angle), med(angle[ts > end - 5]), med(P("dog_toward_par")), med(P("dist_dog_par"))]

    # 鉛直軸まわりの向きを0.25秒ごとに見ます。
    W, X, Y, Z = q.T
    yaw = np.unwrap(np.arctan2(2 * (W * Z + X * Y), 1 - 2 * (Y * Y + Z * Z)))
    yaw = np.degrees(np.interp(np.arange(t[0], t[-1], 0.25), t, yaw))
    dy = np.diff(yaw)
    big = np.sign(dy[np.abs(dy) > 5])
    f["turn"] = [log(np.abs(dy).mean() * 4), log(yaw.std()), (np.diff(big) != 0).sum() / end, log(np.abs(dy[-20:]).mean() * 4)]
    grid = np.arange(t[0], t[-1], 1 / 60)
    u = np.c_[[np.interp(grid, t, v[:, k]) for k in (4, 5, 6)]]
    low = sosfiltfilt(butter(2, 0.7, fs=60, output="sos"), u)
    size = lambda x: log(np.sqrt((x**2).sum(0).mean()))
    f["strain"] = [size(low[:2]), size(low[:2]) - size(u[:2]), size(u[2:]) - size(u[:2])]

    lm = log(m)
    f["shape"] = [lm.mean(), lm.std(), skew(lm), kurtosis(lm)]
    z = np.interp(np.arange(t[0], t[-1], 0.05), t, lm)
    f["lags"] = [corr(z[k:], z[:-k]) for k in (5, 20, 40, 100)]
    each = pd.Series(m).groupby(np.floor(t).astype(int)).median()
    f["endstate"] = [level(end - 2, end) - log(np.median(m)), level(end - 5, end) - log(np.median(m)), corr(log(each.to_numpy()), each.index.to_numpy(float))]
    f["voice"] = [med(P("par_f0_st")), np.nanstd(P("par_f0_st")), np.nanmean(P("par_voice")), med(P("audio_rms_db"))]
    f["human"] = [log(med(walk)), log(med(P("par_limb_speed"))), med(P("par_hr"))]
    f["dogpose"] = [med(P("dog_nose_height_bl")), med(P("dog_hip_paw_bl")), log(med(P("dog_limb_speed"))), log(med(P("dog_loco_speed")))]
    f["seg"] = segments(t, m, end)
    f["speed"] = [np.nan if row["pose"][-1] is None else row["pose"][-1]]
    f["base"] = row["base"]
    g = np.arange(t[0], t[-1], 0.05)
    f["rocket"] = rocket(np.c_[np.interp(g, t, lm), log(np.interp(g, t, w))])
    return f


def rocket(x, count=1000):
    """長さ9の無作為な核で畳み込み、正の割合と95%点を取ります。"""
    rng, out = np.random.default_rng(0), []
    for _ in range(count):
        k = rng.normal(size=9)
        k = (k - k.mean()) / np.abs(k - k.mean()).sum()
        gap, channel, bias = int(2 ** rng.uniform(0, 4)), rng.integers(2), rng.normal() * 0.09
        n = len(x) - 8 * gap
        z = sum(k[j] * x[j * gap : j * gap + n, channel] for j in range(9)) + bias if n >= 20 else np.array([np.nan])
        out += [(z > 0).mean() if n >= 20 else np.nan, np.quantile(z, 0.95)]
    return out


def rocket_ridge(X, y, tr, te):
    a, b = prepare(X[tr], X[te])
    pca = PCA(20, random_state=0).fit(a)
    fit = LogisticRegression(alpha=200.0, class_weight="balanced", max_iter=2000).fit(pca.transform(a), y[tr])
    return fit.predict_proba(pca.transform(b))[:, 1]


def repeat(splits, M, sets, y, dog):
    X = [np.hstack([M["base"], *(M[k] for k in c)]) for c in sets]
    frozen, out = X[sets.index(("seg", "speed"))], []
    for s in splits:
        tr, te = s["train"], s["test"]
        assert not set(dog[tr]) & set(dog[te])
        inner = [fold_auc([(ridge(x, y, g["train"], g["test"]), y[g["test"]]) for g in s["inner"]]) for x in X]
        order, p = np.argsort(-np.array(inner), kind="stable"), np.array([ridge(x, y, tr, te) for x in X])
        r = {"frozen": ridge(frozen, y, tr, te)}
        r |= {k: ridge(np.hstack([frozen, M[k]]), y, tr, te) for k in LABELS}
        r["rocket"] = rocket_ridge(M["rocket"], y, tr, te)
        r["frozen_rocket"] = (r["frozen"] + r["rocket"]) / 2
        r |= {"strict_best": p[order[0]], "strict_top10": p[order[:10]].mean(0), "strict_all": p.mean(0)}
        out.append((te, r))
    return out


def write_tex(table):
    """修論の表と数値を結果から書き出します。"""
    names = {"forest": "均衡RF（基準）", "frozen": "固定モデル", **{k: "＋" + v for k, v in LABELS.items()}, "rocket": "無作為畳み込みのみ", "frozen_rocket": "固定モデルとの平均", "strict_best": "内側で1組を選択", "strict_top10": "内側の上位10組の平均", "strict_all": "全組の平均", "pre": "参考：PREを含む"}
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"条件 & AUC & 最小～最大 & 差 [95\% CI] & F1 \\", r"\midrule"]
    for r in table.itertuples():
        if r.method in ("event", "rocket", "strict_best", "pre"):
            lines.append(r"\midrule")
        diff = "--" if r.method == "forest" else f"${r.delta:+.3f}\\,[{r.delta_low:.3f},{r.delta_high:.3f}]$"
        lines.append(f"{names[r.method]} & {r.auc:.3f} & {r.min:.3f}--{r.max:.3f} & {diff} & {r.f1:.3f} \\\\")
    (OUT / "tab_accreact.tex").write_text("\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""]))
    t = table.set_index("method")
    val = {"base": t.auc.forest, "avg": t.auc.frozen, "min": t["min"].frozen, "max": t["max"].frozen, "add": t.auc[list(LABELS)].max(), "best": t.auc.strict_best, "all": t.auc.strict_all, "rocket": t.auc.rocket}
    text = [f"\\expandafter\\def\\csname nv@react-{k}\\endcsname{{{v:.3f}}}" for k, v in val.items()]
    f = t.loc["frozen"]
    text.append(f"\\expandafter\\def\\csname nv@react-diff\\endcsname{{{f.delta:+.3f}\\,[{f.delta_low:.3f},{f.delta_high:.3f}]}}")
    (OUT / "accreact.tex").write_text("\n".join(text) + "\n")


def macro_f1(y, p):
    p = p >= 0.5
    return np.mean([2 * ((p == c) & (y == c)).sum() / ((p == c).sum() + (y == c).sum()) for c in (0, 1)])


def main():
    OUT.mkdir(exist_ok=True)
    rows = json.loads((DATA / "motion3/rows.json").read_text())
    release = json.loads((DATA / "orient/inputs.json").read_text())
    use = [i for i, r in enumerate(rows) if r.get("base")]
    F = Parallel(-1)(delayed(react)(rows[i], release[i]["r"]) for i in use)
    M = {k: np.full((len(rows), len(F[0][k])), np.nan) for k in F[0]}
    for k in M:
        M[k][use] = [f[k] for f in F]
        M[k][~np.isfinite(M[k])] = np.nan
    y, dog = np.array([r["y"] for r in rows]), np.array([r["dog"] for r in rows])
    plan = json.loads((DATA / "accplus/inputs.json").read_text())["plan"][10:]
    sets = [c for n in range(3) for c in itertools.combinations(["seg", "speed", *LABELS], n)]
    runs = Parallel(-1)(delayed(repeat)(s, M, sets, y, dog) for s in plan)
    # 均衡RFと、PRE を含む参考モデルは accplus の同じ分割の予測を使います。
    for run, old in zip(runs, json.loads((DATA / "accplus/runs.json").read_text())[10:], strict=True):
        for (te, r), o in zip(run, old, strict=True):
            assert te == o["id"]
            r |= {"forest": np.array(o["forest_base"]), "pre": np.array(o["ridge_final"])}
    names = ["forest", "frozen", *LABELS, "rocket", "frozen_rocket", "strict_best", "strict_top10", "strict_all", "pre"]
    dogs = np.unique(dog[use])
    boot = lambda k: np.mean([dog_bootstrap([(dog[te], r[k], y[te]) for te, r in run], dogs, len(dogs)) for run in runs], 0)
    B = dict(zip(names, Parallel(-1)(delayed(boot)(k) for k in names)))
    A = {k: np.array([fold_auc([(r[k], y[te]) for te, r in run]) for run in runs]) for k in names}
    F1 = {k: np.mean([macro_f1(np.concatenate([y[te] for te, _ in run]), np.concatenate([r[k] for _, r in run])) for run in runs]) for k in names}
    q = {k: np.quantile(B[k] - B["forest"], [0.025, 0.975]) for k in names}
    table = pd.DataFrame([{"method": k, "auc": A[k].mean(), "min": A[k].min(), "max": A[k].max(), "delta": A[k].mean() - A["forest"].mean(), "delta_low": q[k][0], "delta_high": q[k][1], "f1": F1[k]} for k in names])
    table.to_csv(OUT / "result.csv", index=False)
    write_tex(table)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
