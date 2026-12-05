# -*- coding: utf-8 -*-
"""特徴量を (筆者のアノテーション / センサー) × (犬を放す前 / 放した後) の 4 つに分け，分けた組ごとに試行 1 失敗の
試行 2・3 の成否を当てます (cronos#5)。

ユーザー依頼 (2026-11-26)「私がつけたアノテーションの前半後半 (犬を放す前・後) と，センサーから取ったものの前半後半の
4 分類に分けた上で，4 分類それぞれ・アノテーション全部・センサー全部・どっちも使って機械学習を回したり特徴量を取ったり」。

放した時刻
  FOOD_SEARCH_INITIATION の区間の中点 (t0 + t1) / 2 (release_time.py．区間が短いため。cronos#7)。センサー側の
  spre・searly・spost の窓はこの時刻で作り直す。ただしアノテーション側 (pre・pre_last・early・post) は
  ml_annotation が従来どおり t0 で切った列をそのまま使う (中点との差は中央値 0.15 秒ほど)。この食い違いは残る。

組 (列の出どころは ml_select.load_table と同じ．犬種・カメラは入れない)
  A_pre    アノテーション・放す前          ml_annotation の pre と pre_last
  A_post   アノテーション・放した後        early (放した直後 15 秒) と post (放してから試行の終わりまで)
  S_pre    センサー・放す前                放す直前 10 秒の窓 (spre．中点で切る)
  S_post   センサー・放した後              放した直後 15 秒 (searly) と，放してから試行の終わりまで (spost．この解析で足す)
  A_all    アノテーション全部              A_pre ＋ A_post ＋ 試行 1 のアノテーション (p1)
  S_all    センサー全部                    S_pre ＋ S_post ＋ 試行全体のセンサーの特徴量 (全モダリティ)
  both     両方                            A_all ＋ S_all
  参考: A_early・S_early (放した直後 15 秒だけ．結果が決まる前なので試行長が入らない)
注意
  「放した後」の窓は試行の終わり (成功すると犬が餌を食べて終わる) まで含むので，試行長の情報が入る。
  そのため出した確率と試行長の順位相関 (rho_dur) を必ず並べて出す。
判定 (ml_select と同じ入れ子の手順．設定だけ小さくする)
  並べ方 auc・et × 列の数 k = 5・10・20 × アンサンブル (4 モデルの確率の平均) の 6 通りから macro F1 が最大のもの。
  犬ごとの 5 分割 × 10 回。しきい値は学習側の中の分割で決める。最良の設定を選んだ分だけ値は良く見える。
単変量
  組の中の列ごとに Mann–Whitney の U 検定，組の中で BH 補正し，q < 0.05 の数と Cliff の δ の大きい列を出す。

出力 (cronos/data/others/ml_quadrant/．git 管理外)
  table_v2.parquet  results.csv (組 × 設定)  best.csv (組ごとの最良)  univariate.csv  top.csv (組ごとの上位の列)

実行例:
    ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/ml_quadrant.py
"""
from __future__ import annotations

import argparse
import json

import os

# 24 コアで取り合って遅くならないように，numpy・sklearn を読む前にスレッドを抑える
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import pandas as pd
from joblib import Memory
from scipy import stats
from statsmodels.stats.multitest import multipletests

import ml_select as ms
from ml_select import DEV, FRAMES, man, mla
from release_time import release_times

OUT = DEV / "cronos" / "data" / "others" / "ml_quadrant"
CACHE_TAG = "v2"   # 放した時刻を t0 から中点に変えた (cronos#7)
COMBOS = [(k, "ens") for k in (5, 10, 20)]
METHODS = ("auc", "et")
SETS = {"A_pre": "アノテーション・放す前", "A_post": "アノテーション・放した後", "S_pre": "センサー・放す前",
        "S_post": "センサー・放した後", "A_all": "アノテーション全部", "S_all": "センサー全部", "both": "両方",
        "A_early": "アノテーション・放した直後 15 秒", "S_early": "センサー・放した直後 15 秒"}


def window_sensor_table(d: pd.DataFrame, rel: pd.Series | None = None) -> pd.DataFrame:
    """放した時刻 (中点) で，spre (直前 10 秒)・searly (直後 15 秒)・spost (放してから試行の終わりまで) を作る。

    要約は ml_select.window_features と同じ。ml_select.early_sensor_table (t0 で切る) の代わり。
    """
    if rel is None:
        ev = pd.read_csv(DEV / "cronos" / "data" / "others" / "ml_annotation" / "events.csv")
        rel = release_times(ev)
    rows = []
    for s, ph, dur in zip(d.session, d.phase, d.dur):
        fr = pd.read_parquet(FRAMES / f"{s}_{ph}.parquet")
        r = float(rel.loc[(s, ph)])
        if r + ms.EARLY_WIN > dur or fr.t_sec.max() < r + ms.EARLY_WIN - 0.5:   # 窓が欠ける試行は欠けにする
            print("窓が欠ける", s, ph, round(fr.t_sec.max(), 1), flush=True)
            fr = fr.iloc[:0]
        rows.append({"session": s, "phase": ph, **ms.window_features(fr, max(0.0, r - ms.PRE_WIN), r, "spre"),
                     **ms.window_features(fr, r, r + ms.EARLY_WIN, "searly"),
                     **ms.window_features(fr, r, float(dur) + 1.0, "spost")})
    return pd.DataFrame(rows)


def load() -> tuple[pd.DataFrame, dict[str, str]]:
    f, fm = OUT / f"table_{CACHE_TAG}.parquet", OUT / f"mod_of_{CACHE_TAG}.json"
    if f.exists() and fm.exists():
        return pd.read_parquet(f), json.loads(fm.read_text())
    d, mod_of = ms.load_table()
    # ml_select の表の spre・searly は t0 で切ってあるので捨て，中点で作り直す
    old = [c for c in d.columns if c.startswith(("spre:", "searly:"))]
    d = d.drop(columns=old)
    mod_of = {c: m for c, m in mod_of.items() if c not in old}
    sp = window_sensor_table(d)
    d = d.merge(sp, on=["session", "phase"], how="left")
    mod_of = mod_of | {c: ("sensor_post" if c.startswith("spost:") else "sensor_early")
                       for c in sp.columns if c not in ("session", "phase")}
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(f)
    fm.write_text(json.dumps(mod_of, ensure_ascii=False))
    return d, mod_of


def set_columns(mod_of: dict[str, str], name: str) -> list[str]:
    ann = {grp: [c for c in mod_of if mod_of[c] == "annotation" and man.group_of(c) == grp] for grp in ("pre", "early", "post", "p1")}
    s_pre = [c for c in mod_of if c.startswith("spre:")]
    s_early = [c for c in mod_of if c.startswith("searly:")]
    s_post = [c for c in mod_of if c.startswith("spost:")]
    s_trial = [c for c in mod_of if mod_of[c] not in ("annotation", "meta", "sensor_early", "sensor_post")]
    a_all = ann["pre"] + ann["early"] + ann["post"] + ann["p1"]
    s_all = s_pre + s_early + s_post + s_trial
    return {"A_pre": ann["pre"], "A_post": ann["early"] + ann["post"], "S_pre": s_pre, "S_post": s_early + s_post,
            "A_all": a_all, "S_all": s_all, "both": a_all + s_all, "A_early": ann["early"], "S_early": s_early}[name]


def cliff(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float((np.sign(a[:, None] - b[None, :])).mean())


def univariate(d: pd.DataFrame, cols: list[str], y: np.ndarray) -> pd.DataFrame:
    rows = []
    for c in cols:
        x = pd.to_numeric(d[c], errors="coerce").to_numpy(float)
        a, b = x[y == 1], x[y == 0]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 3 or len(b) < 3 or np.ptp(np.r_[a, b]) == 0:
            continue
        rows.append({"feature": c, "p": stats.mannwhitneyu(a, b).pvalue, "delta": cliff(a, b),
                     "med_succ": np.median(a), "med_fail": np.median(b)})
    u = pd.DataFrame(rows)
    u["q"] = multipletests(u.p, method="fdr_bh")[1]
    return u.sort_values("p")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sets", default=",".join(SETS))
    args = ap.parse_args()
    n_rep = 2 if args.quick else ms.N_REP
    OUT.mkdir(parents=True, exist_ok=True)
    runs = Memory(str(OUT / f"cache_{CACHE_TAG}"), verbose=0).cache(ms._runs_impl)
    d, mod_of = load()
    y, g, dur = d.res.to_numpy(int), d.dog.to_numpy(), d.dur.to_numpy(float)
    print("試行", len(y), "成功", int(y.sum()), "犬", len(np.unique(g)), flush=True)
    rows, best, unis, tops = [], [], [], []
    for sname in args.sets.split(","):
        cols = set_columns(mod_of, sname)
        X, names = mla.matrix(d, cols)
        X, names = X.astype(float), list(names)
        u = univariate(d, cols, y).assign(set=sname)
        unis.append({"set": sname, "set_ja": SETS[sname], "n_feat": len(cols), "n_tested": len(u),
                     "n_q05": int((u.q < 0.05).sum()), "min_q": u.q.min()})
        tops.append(u.head(5))
        print("組", sname, "列", X.shape[1], "q<0.05", int((u.q < 0.05).sum()), flush=True)
        # 列の少ない組 (アノテーションの放す前など) は，似た列を除いた後の数より大きい k を使わない
        pp = ms.Prep(X, None)
        n_avail = len(ms.ranking(pp.train, y, g, "auc", ms.SEED))
        combos = [c for c in COMBOS if c[0] <= 0.7 * n_avail] or [(max(2, n_avail // 2), "ens")]
        b = None
        for method in METHODS:
            R = runs(X, y, g, dur, method, False, combos, n_rep)
            for c in combos:
                s = pd.DataFrame([ms.scores(r[c][0], r[c][1], y) for r in R])
                pm = np.mean([r[c][0] for r in R], axis=0)
                row = {"set": sname, "set_ja": SETS[sname], "n_cand": X.shape[1], "n_avail": n_avail, "method": method, "k": c[0],
                       **{f"{m}_mean": v for m, v in s.mean().items()}, **{f"{m}_sd": v for m, v in s.std().items()},
                       "rho_dur": stats.spearmanr(pm, dur).statistic}
                rows.append(row)
                if b is None or row["f1_macro_mean"] > b["f1_macro_mean"]:
                    b = row
        best.append(b)
        print("最良", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items()}, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
        pd.DataFrame(best).to_csv(OUT / "best.csv", index=False)
        pd.DataFrame(unis).to_csv(OUT / "univariate.csv", index=False)
        pd.concat(tops).to_csv(OUT / "top.csv", index=False)
    print("書いた", OUT)


if __name__ == "__main__":
    main()
