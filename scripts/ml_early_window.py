#!/usr/bin/env python3
"""放す前だけ・放した直後の短い窓だけで，試行 1 で失敗したセッションの試行 2・3 の成否を当てます (cronos#11)。

先生のコメント (2026-11-28): ① 人の指示フェイズ (犬を放す前．人が歩いて犬が待つ) だけで，その後に犬が
成功するかを予測できるか。② 難しければ，犬の行動フェイズ (放した後) の最初の 10 秒だけで予測できるか。
犬がゴールの近くまで歩けば成功は座標から分かってしまうので，そのようなデータなしで予測したい。

そこで，次の組で ml_quadrant.py と同じ入れ子の交差検証 (犬ごとの 5 分割 × 10 回，学習側の中で列を選ぶ) を回し，
最良の設定について犬ごとにラベルを入れ替えた並べ替え検定を行います。
  - 放す前: アノテーション (A_pre)，センサー (直前 10 秒．S_pre)，両方 (P_pre)
  - 放した直後 W 秒 (W = 5, 10, 15) のセンサー:
      all    … 全部の信号
      nopos  … 位置の信号を除く。犬の画像の横位置とその速度，犬と参加者の距離，犬の鼻と参加者の手の距離，
               犬の頭の向き (参加者に対する角度)，向き合いの有無，犬が写っているか，距離を使う K-Means の状態
      nomove … nopos からさらに犬の移動 (体の中心の速さ・脚の速さ・IMU の加速度と角速度とその状態) を除く。
               残るのは犬の体の形 (鼻の高さ・腰と肉球)，心拍，声，部屋の音，参加者の姿勢・声・生体
  - 放す前 (両方) ＋ 放した直後 10 秒の nopos
放した後はどの試行でも 17.1 秒以上あるので，15 秒までの窓には試行の終わり (餌に着いた時刻) が入りません。
窓の要約は ml_select.window_features (平均・ばらつき・分位・傾き・状態の割合) で，試行長に比例する量は無い。

出力: cronos/data/others/ml_early_window/ (git 管理外)
  results.csv (組 × 設定), best.csv (組ごとの最良と並べ替え検定の p), univariate.csv, top.csv
動かし方: ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/ml_early_window.py [--quick] [--sets ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re

# 24 コアで取り合って遅くならないように，numpy・sklearn を読む前にスレッドを抑える
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed
from scipy import stats

import ml_quadrant as mq
import ml_select as ms
from ml_select import DEV, FRAMES, mla
from release_time import release_times

OUT = DEV / "cronos" / "data" / "others" / "ml_early_window"
CACHE_TAG = "v1"
WINS = (5, 10, 15)
N_PERM = 100

# 位置の信号: どこにいるか・参加者からどれだけ離れたか・どちらを向いたかが分かってしまうもの
POS_SIG = ("dog_x_px", "dog_vx_px", "dog_visible", "dist_dog_par", "dist_dognose_hand_par", "dog_gaze_angle_par",
           "dog_toward_par", "par_toward_dog", "km_dyad", "km_dyad_pose")
# 犬の移動: 位置そのものではないが，歩いたかどうかが分かるもの
MOVE_SIG = ("dog_loco_speed", "dog_limb_speed", "dog_acc", "dog_gyro", "km_dog_imu", "km_dog_pose")

SETS = {"A_pre": "放す前・アノテーション", "S_pre": "放す前・センサー（直前 10 秒）", "P_pre": "放す前・両方"}
for _w in WINS:
    SETS |= {f"S{_w}": f"放した直後 {_w} 秒・センサー全部", f"S{_w}_nopos": f"放した直後 {_w} 秒・位置なし",
             f"S{_w}_nomove": f"放した直後 {_w} 秒・位置と移動なし"}
SETS["P_pre+S10_nopos"] = "放す前（両方）＋放した直後 10 秒・位置なし"


def signal_of(col: str) -> str:
    """'e10:km_dyad=3' → 'km_dyad'，'e10:dog_hr:mean' → 'dog_hr'。"""
    return re.split(r"[:=]", col.split(":", 1)[1])[0]


def load() -> tuple[pd.DataFrame, dict[str, str]]:
    f, fm = OUT / f"table_{CACHE_TAG}.parquet", OUT / f"mod_of_{CACHE_TAG}.json"
    if f.exists() and fm.exists():
        return pd.read_parquet(f), json.loads(fm.read_text())
    d, mod_of = mq.load()
    ev = pd.read_csv(DEV / "cronos" / "data" / "others" / "ml_annotation" / "events.csv")
    rel = release_times(ev)
    rows = []
    for s, ph, dur in zip(d.session, d.phase, d.dur):
        fr = pd.read_parquet(FRAMES / f"{s}_{ph}.parquet")
        r = float(rel.loc[(s, ph)])
        row = {"session": s, "phase": ph}
        for w in WINS:
            assert r + w <= dur, f"{s} {ph}: 放した後が {w} 秒より短い"
            ok = fr.t_sec.max() >= r + w - 0.5   # 時系列が途中で切れている試行は欠けにする
            row |= ms.window_features(fr if ok else fr.iloc[:0], r, r + w, f"e{w}")
        rows.append(row)
    e = pd.DataFrame(rows)
    d = d.merge(e, on=["session", "phase"], how="left")
    mod_of = mod_of | {c: "sensor_window" for c in e.columns if c not in ("session", "phase")}
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(f)
    fm.write_text(json.dumps(mod_of, ensure_ascii=False))
    return d, mod_of


def set_columns(mod_of: dict[str, str], name: str) -> list[str]:
    if name in ("A_pre", "S_pre"):
        return mq.set_columns(mod_of, name)
    if name == "P_pre":
        return mq.set_columns(mod_of, "A_pre") + mq.set_columns(mod_of, "S_pre")
    if name == "P_pre+S10_nopos":
        return set_columns(mod_of, "P_pre") + set_columns(mod_of, "S10_nopos")
    w, _, kind = name[1:].partition("_")
    cols = [c for c in mod_of if c.startswith(f"e{w}:")]
    drop = {"": (), "nopos": POS_SIG, "nomove": POS_SIG + MOVE_SIG}[kind]
    return [c for c in cols if signal_of(c) not in drop]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sets", default=",".join(SETS))
    args = ap.parse_args()
    n_rep, n_perm = (2, 5) if args.quick else (ms.N_REP, N_PERM)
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
        u = mq.univariate(d, cols, y).assign(set=sname)
        u["rho_dur"] = [stats.spearmanr(d[c], dur, nan_policy="omit").statistic for c in u.feature]
        unis.append({"set": sname, "set_ja": SETS[sname], "n_feat": len(cols), "n_tested": len(u),
                     "n_q05": int((u.q < 0.05).sum()), "min_q": u.q.min()})
        tops.append(u.head(8))
        print("組", sname, "列", X.shape[1], "q<0.05", int((u.q < 0.05).sum()), flush=True)
        pp = ms.Prep(X, None)
        n_avail = len(ms.ranking(pp.train, y, g, "auc", ms.SEED))
        combos = [c for c in mq.COMBOS if c[0] <= 0.7 * n_avail] or [(max(2, n_avail // 2), "ens")]
        b = None
        for method in mq.METHODS:
            R = runs(X, y, g, dur, method, False, combos, n_rep)
            for c in combos:
                s = pd.DataFrame([ms.scores(r[c][0], r[c][1], y) for r in R])
                pm = np.mean([r[c][0] for r in R], axis=0)
                row = {"set": sname, "set_ja": SETS[sname], "n_cand": X.shape[1], "n_avail": n_avail, "method": method,
                       "k": c[0], **{f"{m}_mean": v for m, v in s.mean().items()},
                       **{f"{m}_sd": v for m, v in s.std().items()}, "rho_dur": stats.spearmanr(pm, dur).statistic}
                rows.append(row)
                if b is None or row["f1_macro_mean"] > b["f1_macro_mean"]:
                    b, bc = row, c
        # 最良の設定で，犬ごとにラベルを入れ替えた並べ替え検定 (1 回目の分割の値と比べる．ml_select と同じ)
        rng = np.random.default_rng(ms.SEED)
        one = lambda yy: ms.scores(*ms.oof(X, yy, g, dur, b["method"], False, [bc], 0)[bc][:2], yy)  # noqa: E731
        obs = one(y)
        pr = pd.DataFrame(Parallel(n_jobs=20)(delayed(one)(mla.dog_permutation(y, g, rng)) for _ in range(n_perm)))
        b |= {f"perm_p_{m}": (1 + (pr[m] >= obs[m]).sum()) / (1 + n_perm) for m in ("f1_macro", "auc")}
        b |= {f"obs1_{m}": obs[m] for m in ("f1_macro", "auc")}
        best.append(b)
        print("最良", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items()}, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
        pd.DataFrame(best).to_csv(OUT / "best.csv", index=False)
        pd.DataFrame(unis).to_csv(OUT / "univariate.csv", index=False)
        pd.concat(tops).to_csv(OUT / "top.csv", index=False)
    print("書いた", OUT)


if __name__ == "__main__":
    main()
