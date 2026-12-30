"""加速度11特徴量に未使用の情報を加え、犬単位の反復交差検証で ROC AUC を比べます。

入力は解放2秒前まで。特徴群は repeatdog と同じ10分割で絞ったため、別の30分割の値にも
同じ犬を使った事後選択の楽観が残ります。strict_* は試した全特徴群を候補に戻し、
内側の検証だけで選んだ値で、楽観を抑えた推定です。
並べ替え検定の p は、特徴群の事後選択を補正せず、同じ犬の試行間の相関も考慮しないため、
有意性の根拠には使わず、評価手順の漏れの確認だけに使います。
ecg は心電図と加速度の記録が同時に始まる前提で打ち切ります (同期は未検証)。
実行: bash scripts/heavy.sh python3 scripts/accplus.py  (出力: data/others/accplus/)
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
import contextlib
import io
import itertools
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3] if HERE.parents[1].name == "worktrees" else HERE.parent
DATA, OUT = ROOT / "data/others", ROOT / "data/others/accplus"
RAW = Path(os.environ.get("CRONOS_DATA", "/mnt/c/cronos_data_edit"))
GUARD = 2.0
FINAL = ("seg", "prelevel", "speed")


def load(path, end=None):
    d = pd.read_csv(path, skiprows=1)
    t = (d.SampleTimeFine - d.SampleTimeFine.iloc[0]).to_numpy(float) / 10000
    cols = ["Quat_W", "Quat_X", "Quat_Y", "Quat_Z", "FreeAcc_X", "FreeAcc_Y", "FreeAcc_Z"]
    v = d[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    k = np.isfinite(v).all(1) & np.isfinite(t)
    if end is not None:
        k &= t < end
    return t[k], v[k]


def rotation(t, q):
    """角速度 [deg/s] と、平均姿勢からの傾き [deg] を返します。"""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    dt = np.diff(t)
    ok = (dt > 0) & (dt <= 0.05)
    ang = 2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0, 1))
    w, x, y, z = q.T
    up = np.c_[2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    m = up.mean(0) / np.linalg.norm(up.mean(0))
    return np.degrees(ang[ok] / dt[ok]), np.degrees(np.arccos(np.clip(up @ m, -1, 1)))


def activity(t, v):
    m, w = np.linalg.norm(v[:, 4:], axis=1), rotation(t, v[:, :4])[0]
    return np.array([np.median(m), np.quantile(m, 0.9), (m >= 1).mean(), np.median(w), np.quantile(w, 0.9)])


def sample_entropy(x, m=2, r=0.2):
    x = (x - x.mean()) / (x.std() + 1e-9)
    e = np.lib.stride_tricks.sliding_window_view(x, m + 1)
    d = np.abs(e[:, None] - e[None])
    a, b = ((d[:, :, :k].max(2) <= r).sum() - len(e) for k in (m + 1, m))
    return -np.log((a + 0.5) / (b + 0.5))


def segments(t, m, end):
    """前・中・後の各3分の1と、最後の5秒の加速度中央値です。"""
    cuts = [(0, end / 3), (end / 3, 2 * end / 3), (2 * end / 3, end), (end - 5, end)]
    return [np.median(m[(t >= a) & (t < b)]) for a, b in cuts]


def heart(path, end=None):
    sys.path.insert(0, str(HERE))
    import feature_extractor_edf as edf

    if not path.exists():
        return [np.nan, np.nan]
    with contextlib.redirect_stdout(io.StringIO()):
        d = edf.load_edf_file(path)
        fs, x = d["sample_rates"]["ECG"], np.asarray(d["signals"]["ECG"], float)
        x = x if end is None else x[: int(end * fs)]
        clean = edf.preprocess_ecg(x, fs)
        rr = np.diff(edf.detect_r_peaks(clean[0], clean[1], fs)) / fs
    rr = rr[(rr > 0.25) & (rr < 1.8)]
    med, diff = np.median(rr), np.abs(np.diff(rr))
    return [60 / med, np.log(np.sqrt(np.mean(diff[diff < 0.4 * med] ** 2)) * 1000)]


def trial(row, release):
    if not row.get("base"):
        return None
    end, folder = release - GUARD, RAW / "CRONOS_SESSION" / row["session"]
    t, v = load(folder / row["phase"] / "movella_dot.csv", end)
    m = np.linalg.norm(v[:, 4:], axis=1)
    w, tilt = rotation(t, v[:, :4])
    grid = pd.Series(m).groupby(np.floor(t / 0.25).astype(int)).mean().to_numpy()
    freq, p = welch(m - m.mean(), 60, nperseg=min(256, len(m)))
    p = p[1:] / p[1:].sum()
    state = np.digitize(grid, [1, 3])
    move = np.zeros((3, 3))
    np.add.at(move, (state[:-1], state[1:]), 1)
    move = (move + 0.5) / (move + 0.5).sum(1, keepdims=True)
    own, log = activity(t, v), lambda x: np.log(x + 0.05)
    ref = {}
    for phase in ("PRE", "PHASE1"):
        path = folder / phase / "movella_dot.csv"
        rest = load(path) if path.exists() else ([], None)
        # 有効な記録が5秒以下なら基準水準を推定できないため欠測とします。
        ref[phase] = activity(*rest) if len(rest[0]) > 300 else np.full(5, np.nan)
    hr, rmssd = heart(folder / row["phase"] / "dog_heart.edf", end)
    return {
        "base": row["base"],
        "seg": segments(t, m, end),
        "cplx": [sample_entropy(log(grid)), -(p * np.log(p + 1e-12)).sum() / np.log(len(p)), (freq[1:] * p).sum()],
        "trans": [move[0, 0], move[2, 2], (np.diff(state) != 0).mean()],
        "rot": [np.median(w), np.quantile(w, 0.9), (w >= 30).mean(), np.median(tilt), np.quantile(tilt, 0.9)],
        "pre": log(own) - log(ref["PRE"]),
        "prelevel": log(ref["PRE"][[0, 3]]),
        "p1": log(own) - log(ref["PHASE1"]),
        "ecg": [hr, rmssd, np.log(hr / heart(folder / "PRE" / "dog_heart.edf")[0])],
        "speed": [np.nan if row["pose"][-1] is None else row["pose"][-1]],
    }


def attributes(rows):
    sheet = lambda f: openpyxl.load_workbook(RAW / f, data_only=True)["Sheet1"].iter_rows(min_row=2, values_only=True)
    dogs = {str(a[0]).strip().lower(): a for a in sheet("Dog list.xlsx") if a[0]}
    breed = {a[0]: a[12] for a in sheet("SESSION.xlsx")}
    out = []
    for r in rows:
        _, sex, born = dogs[r["dog"].lower()][:3]
        out.append([sex[0] == "M", np.log((datetime(2026, 4, 1) - born).days / 365.25), breed[r["session"]] == "Beagle"])
    return np.array(out, float)


def fold_auc(parts):
    """外側分割ごとの成功・失敗の組だけで数える ROC AUC です (foldMetrics と同じ定義)。"""
    win = n = 0
    for p, y in parts:
        d = p[y == 1][:, None] - p[y == 0][None]
        win, n = win + (d > 0).sum() + 0.5 * (d == 0).sum(), n + d.size
    return win / n


def prepare(a, b):
    med = np.nanmedian(a, 0)
    a, b = (np.where(np.isnan(x), med, x) for x in (a, b))
    mu, sd = a.mean(0), a.std(0) + 1e-9
    return (a - mu) / sd, (b - mu) / sd


def ridge(X, y, tr, te):
    a, b = prepare(X[tr], X[te])
    return LogisticRegression(alpha=20.0, class_weight="balanced", max_iter=2000).fit(a, y[tr]).predict_proba(b)[:, 1]


def balanced_forest(X, y, tr, te, trees=300):
    a, b = prepare(X[tr], X[te])
    pos, neg = np.where(y[tr] == 1)[0], np.where(y[tr] == 0)[0]
    k, rng, p = min(len(pos), len(neg)), np.random.default_rng(0), 0
    for _ in range(trees):
        i = np.r_[rng.choice(pos, k), rng.choice(neg, k)]
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, max_features="sqrt", random_state=int(rng.integers(2**31)))
        p = p + tree.fit(a[i], y[tr][i]).predict_proba(b)[:, 1]
    return p / trees


def repeat(splits, sets, X, y, dog):
    out = []
    for s in splits:
        tr, te = s["train"], s["test"]
        assert not set(dog[tr]) & set(dog[te])
        inner = [fold_auc([(ridge(x, y, g["train"], g["test"]), y[g["test"]]) for g in s["inner"]]) for x in X]
        p, order = np.array([ridge(x, y, tr, te) for x in X]), np.argsort(-np.array(inner), kind="stable")
        out.append((te, {
            "forest_base": balanced_forest(X[0], y, tr, te),
            "ridge_base": p[0],
            "ridge_final": p[sets.index(FINAL)],
            "strict_best": p[order[0]],
            "strict_top10": p[order[:10]].mean(0),
            "strict_all": p.mean(0),
        }))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, HERE / "accplus_inputs.py", DATA, OUT / "inputs.json"], check=True)
    rows = json.loads((DATA / "motion3/rows.json").read_text())
    release = json.loads((DATA / "orient/inputs.json").read_text())
    extra = json.loads((OUT / "inputs.json").read_text())
    for a, b, c in zip(rows, release, extra["annotation"], strict=True):
        assert (a["session"], a["phase"]) == (b["session"], b["phase"]) == (c["session"], c["phase"])
    y, dog = np.array([r["y"] for r in rows]), np.array([r["dog"] for r in rows])
    F = Parallel(-1)(delayed(trial)(r, d["r"]) for r, d in zip(rows, release))
    use = np.array([i for i, f in enumerate(F) if f])
    assert len(use) == 116
    M = {}
    for k in F[use[0]]:
        M[k] = np.full((len(rows), len(F[use[0]][k])), np.nan)
        M[k][use] = [F[i][k] for i in use]
    M["meta"] = attributes(rows)
    M["ann"] = np.array([a["x"] for a in extra["annotation"]], float)
    groups = ["seg", "cplx", "trans", "rot", "pre", "prelevel", "p1", "ecg", "meta", "ann", "speed"]
    sets = [c for n in range(4) for c in itertools.combinations(groups, n)]
    X = [np.hstack([M["base"], *(M[k] for k in c)]) for c in sets]
    runs = Parallel(-1)(delayed(repeat)(s, sets, X, y, dog) for s in extra["plan"])
    names = list(runs[0][0][1])
    auc = {k: np.array([fold_auc([(p[k], y[te]) for te, p in r]) for r in runs]) for k in names}

    # 犬を復元抽出し、新しい30分割の平均 AUC の区間と基準との差を求めます。
    dogs, rng = np.unique(dog[use]), np.random.default_rng(1)
    draws = [dict(zip(*np.unique(rng.choice(dogs, len(dogs)), return_counts=True))) for _ in range(1000)]

    def boot(k):
        res = np.zeros(len(draws))
        for r in runs[10:]:
            win, n = np.zeros(len(draws)), np.zeros(len(draws))
            for te, p in r:
                te = np.array(te)
                W = np.array([[w.get(g, 0) for g in dog[te]] for w in draws], float)
                a, b = y[te] == 1, y[te] == 0
                d = p[k][a][:, None] - p[k][b][None]
                win += np.einsum("ij,jk,ik->i", W[:, a], (d > 0) + 0.5 * (d == 0), W[:, b])
                n += W[:, a].sum(1) * W[:, b].sum(1)
            res += win / n
        return res / len(runs[10:])

    B = dict(zip(names, Parallel(-1)(delayed(boot)(k) for k in names)))
    q = lambda v: np.quantile(v, [0.025, 0.975])
    table = pd.DataFrame([{
        "method": k, "auc_search10": auc[k][:10].mean(), "auc_new30": auc[k][10:].mean(),
        "min30": auc[k][10:].min(), "max30": auc[k][10:].max(),
        "ci_low": q(B[k])[0], "ci_high": q(B[k])[1],
        "delta": auc[k][10:].mean() - auc["forest_base"][10:].mean(),
        "delta_low": q(B[k] - B["forest_base"])[0], "delta_high": q(B[k] - B["forest_base"])[1],
    } for k in names])
    table.to_csv(OUT / "result.csv", index=False)

    def shuffled(seed):
        z = y.copy()
        if seed:
            z[use] = np.random.default_rng(seed).permutation(z[use])
        x = X[sets.index(FINAL)]
        return np.mean([fold_auc([(ridge(x, z, s["train"], s["test"]), z[s["test"]]) for s in r]) for r in extra["plan"][10:14]])

    null = np.array(Parallel(-1)(delayed(shuffled)(i) for i in range(301)))
    perm = {"observed": null[0], "null_mean": null[1:].mean(), "p": ((null[1:] >= null[0]).sum() + 1) / 301}
    (OUT / "permutation.json").write_text(json.dumps(perm, indent=2))
    (OUT / "runs.json").write_text(json.dumps([[{"id": te, **{k: v.tolist() for k, v in p.items()}} for te, p in r] for r in runs]))
    print(table.round(3).to_string(index=False), "\n", perm)


if __name__ == "__main__":
    main()
