# -*- coding: utf-8 -*-
"""重要な特徴量を機械学習で絞り，できるだけ少ない列で試行 1 失敗の成否を当てます (cronos#3)。

ユーザー依頼 (2026-11-25)「重要な特徴量を機械学習で絞り出した上で，できるだけ少ない特徴量で…もう一回機械学習を
回してどんどん確かめていってください．ゴールとしては機械学習で 0.8 ぐらいを目指したい」。

対象 (ml_annotation.py と同じ)
  試行 1 で失敗した 36 セッションの試行 2・3 (72 試行・成功 16)．犬ごとに分ける StratifiedGroupKFold (5 分割) × 10 回．
候補の列
  アノテーション (ml_annotation.build_features) ＋ 全モダリティの本番の列 ＋ HMM (make_ml_all.build_table)．
  犬種・カメラ (meta::) と試行長そのものは入れない (試行長に比例する列は元の表に無い)．
選び方 (どれも学習側の分割の中だけ．テスト側の成否は使わない = 入れ子)
  1. 各列の AUC (成功と失敗の順位の重なり) で並べ，|AUC − 0.5| の上位 POOL 列
  2. その中で互いの順位相関が |ρ| > RHO_MAX の列は，AUC の良い方だけ残す (似た列を何本も取らない)
  3. 方法ごとに上位 k 列
       auc       1 と 2 の順のまま
       l1        L1 ロジスティック回帰を犬の半分ずつで B 回当てはめ，係数が 0 でなかった割合 (安定性選択)
       et        Extra Trees の重要度 (B 回の平均)
  4. その k 列でモデルを学習し，判定のしきい値も学習側の中の分割 (INNER) で macro F1 が最大になるよう決める
     (しきい値を決める中の分割でも 1〜3 をやり直す)
指標
  macro F1 (成功の F1 と失敗の F1 の平均)・成功の F1・AUC・balanced accuracy．10 回の平均と SD．
確認
  試行長だけで当てた基準．出した確率と試行長の順位相関．各列から試行長 (対数) で説明できる分を引いてから選ぶ版
  (resid．参考: テスト側の残差に試行長が入り込み，確率と試行長の相関がかえって強くなるので結果には使わない)．
  犬ごとにラベルを入れ替える並べ替え検定 (入れ子の選び方ごと N_PERM 回やり直す)．p は「いちばん良い設定」を
  決めた後の条件つき (約 60 の設定から最大を選んだ分は入っていない) なので，その分だけ小さく出る．
  最後に全 72 試行で選んだ列 (最終の列) と，外側の分割で選ばれた割合 (安定性) を出す．

出力 (cronos/data/others/ml_select/．git 管理外)
  table.parquet / mod_of.json   候補の表 (作り直しは --rebuild)
  results.csv                   方法 × k × モデルの指標
  selected.csv                  外側の分割で各列が選ばれた割合 (方法・k ごと)
  final.csv                     最終の列 (全試行で選んだ列．成否の中央値・AUC・試行長との相関)
  perm.csv / baseline.csv / oof_best.csv

実行例 (ホストの conda gpu):
    ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/ml_select.py            # 全部 (数十分)
    ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/ml_select.py --quick    # 繰り返しを減らして試す
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
# worktree の中から動かしても兄弟のチェックアウト (~/dev/ai_beamer_pptx) を読むように，DEV_ROOT で場所を決める
DEV = Path(os.environ.get("DEV_ROOT", str(Path.home() / "dev")))
sys.path.insert(0, str(DEV / "ai_beamer_pptx" / "scripts"))
sys.path.insert(0, str(HERE))
import make_ml_all as mla  # noqa: E402
import ml_annotation as man  # noqa: E402

warnings.filterwarnings("ignore")
OUT = DEV / "cronos" / "data" / "others" / "ml_select"
CACHE_TAG = "v3"   # oof・ranking・Prep などを変えたら上げる (joblib のキャッシュは引数しか見ないため)
SEED = 20261125
N_SPLIT, N_REP = 5, 10
INNER = 4
POOL = 300        # 1. で残す列の数
RHO_MAX = 0.8     # 2. 似た列とみなす順位相関
B = 30            # 3. 安定性選択・重要度の繰り返し
N_PERM = 100
KS = (2, 3, 4, 5, 6, 8, 10, 15, 20, 30)
METHODS = ("auc", "l1", "et")


# ---------------------------------------------------------------- 表
def load_table(rebuild: bool = False) -> tuple[pd.DataFrame, dict[str, str]]:
    """ml_annotation.main と同じ手順で，試行 1 失敗の試行 2・3 の表を作ってキャッシュします。"""
    f, fm = OUT / "table.parquet", OUT / "mod_of.json"
    if f.exists() and fm.exists() and not rebuild:
        return pd.read_parquet(f), json.loads(fm.read_text())
    a = man.read_annotations()
    t = man.build_features(a)
    ann_cols = [c for c in t.columns if ":" in c and not c.startswith("meta:")]
    d = t[t.phase.isin(["PHASE2", "PHASE3"])].copy()
    p, _ = mla.load_session()
    dog = p.assign(session=p.SESSION_ID)[["session", "phase", "DOG_NAME"]]
    d = d.merge(dog, on=["session", "phase"], how="left")
    d["dog"] = d.DOG_NAME.astype(str).str.strip().str.lower()
    others, mod_of = mla.build_table()
    mod_of = {c: k for c, k in mod_of.items() if k != "meta"}
    d = d.merge(others[["session", "phase", *mod_of]], on=["session", "phase"], how="left").reset_index(drop=True)
    es = early_sensor_table(d)
    d = d.merge(es, on=["session", "phase"], how="left")
    mod_of = ({c: "annotation" for c in ann_cols} | {"meta:phase3": "meta"} | mod_of
              | {c: "sensor_early" for c in es.columns if c not in ("session", "phase")})
    assert d.res.notna().all() and d.dur.notna().all()
    OUT.mkdir(parents=True, exist_ok=True)
    keep = ["session", "phase", "dog", "res", "dur", *mod_of]
    d[keep].to_parquet(f)
    fm.write_text(json.dumps(mod_of, ensure_ascii=False))
    return d[keep], mod_of


# ---------------------------------------------------------------- 放した直後の窓のセンサの特徴量
FRAMES = DEV / "cronos" / "data" / "output" / "interaction_frames"
PRE_WIN = 10.0     # 放す前の窓 [秒] (放す直前の 10 秒)
EARLY_WIN = 15.0   # 放した直後の窓 [秒] (ml_annotation.EARLY と同じ．全試行で放した後が 17.1 秒以上ある)
BOOL_SIG = ("dog_visible", "par_visible", "par_seated", "dog_toward_par", "par_toward_dog", "par_voice", "par_watch_dog")
SKIP_SIG = ("t_sec", "par_track_id")


def window_features(fr: pd.DataFrame, lo: float, hi: float, tag: str) -> dict[str, float]:
    """0.1 秒ごとの時系列の [lo, hi) 秒から，信号ごとの要約と K-Means の状態の時間の割合を作ります。

    窓の長さは全試行で同じなので，回数や合計ではなく平均・ばらつき・分位・傾き・割合だけにする (試行長に比例しない)。
    """
    w = fr[(fr.t_sec >= lo) & (fr.t_sec < hi)]
    out: dict[str, float] = {}
    for c in fr.columns:
        if c in SKIP_SIG:
            continue
        if c.startswith("km_"):
            v = w[c].dropna().astype(int)
            v = v[v >= 0]   # -1 = 状態なし (信号が無いフレーム)．分母に入れない (レビューの指摘)
            for k in range(10):
                out[f"{tag}:{c}={k}"] = float((v == k).mean()) if len(v) else np.nan
            continue
        x = pd.to_numeric(w[c], errors="coerce").astype(float)
        if c in BOOL_SIG:
            out[f"{tag}:{c}:mean"] = float(x.mean()) if x.notna().any() else np.nan
            continue
        m = x.notna().to_numpy()
        if m.sum() < 10:
            for st in ("mean", "sd", "p10", "p50", "p90", "slope"):
                out[f"{tag}:{c}:{st}"] = np.nan
            continue
        v, t = x.to_numpy()[m], w.t_sec.to_numpy()[m]
        out |= {f"{tag}:{c}:mean": v.mean(), f"{tag}:{c}:sd": v.std(), f"{tag}:{c}:p10": np.percentile(v, 10),
                f"{tag}:{c}:p50": np.median(v), f"{tag}:{c}:p90": np.percentile(v, 90),
                f"{tag}:{c}:slope": np.polyfit(t - t.mean(), v, 1)[0] if np.ptp(t) > 0 else np.nan}
    return out


def early_sensor_table(d: pd.DataFrame) -> pd.DataFrame:
    """試行ごとに，放す直前 PRE_WIN 秒 (spre) と放した直後 EARLY_WIN 秒 (searly) のセンサの特徴量。

    放した時刻は人が付けた FOOD_SEARCH_INITIATION の始まり (ml_annotation と同じ)。結果が決まる前の窓だけなので，
    試行長 (成功するとすぐ切る) が入り込まない。
    """
    ev = pd.read_csv(DEV / "cronos" / "data" / "others" / "ml_annotation" / "events.csv")
    rel = ev[ev.label == "FOOD_SEARCH_INITIATION"].groupby(["session", "phase"]).t0.min()
    rows = []
    for s, ph, dur in zip(d.session, d.phase, d.dur):
        # 動画の 1 フレームごと (毎秒 30・15・10 フレーム)．t_sec は試行の始まりからの秒 (アノテーションと同じ時刻)
        fr = pd.read_parquet(FRAMES / f"{s}_{ph}.parquet")
        r = float(rel.loc[(s, ph)])
        assert r + EARLY_WIN <= dur, f"{s} {ph}: 放した後が {EARLY_WIN} 秒より短い"
        if fr.t_sec.max() < r + EARLY_WIN - 0.5:   # 時系列が途中で切れている試行は窓が欠けるので欠けにする
            print("窓が欠ける", s, ph, round(fr.t_sec.max(), 1), flush=True)
            fr = fr.iloc[:0]
        rows.append({"session": s, "phase": ph, **window_features(fr, max(0.0, r - PRE_WIN), r, "spre"),
                     **window_features(fr, r, r + EARLY_WIN, "searly")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 選び方
def col_auc(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """列ごとの AUC (成功の方が大きいほど 1)。同順位は平均の順位。"""
    r = stats.rankdata(X, axis=0)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def decorrelated_pool(X: np.ndarray, y: np.ndarray, pool: int, rho_max: float) -> np.ndarray:
    """|AUC − 0.5| の上位 pool 列から，順位相関が rho_max を超える似た列を落とした添字 (良い順)。"""
    score = np.abs(col_auc(X, y) - 0.5)
    top = np.argsort(-score, kind="stable")[:pool]
    R = stats.rankdata(X[:, top], axis=0)
    R = (R - R.mean(0)) / (R.std(0) + 1e-12)
    C = np.abs(R.T @ R / len(R))
    keep: list[int] = []
    for i in range(len(top)):
        if all(C[i, j] <= rho_max for j in keep):
            keep.append(i)
    return top[np.array(keep, dtype=int)]


def dog_halves(y: np.ndarray, g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """犬の半分を選んだ行の添字 (成功が 2 試行以上入るまで引き直す)。"""
    dogs = np.unique(g)
    for _ in range(1000):
        pick = np.isin(g, rng.choice(dogs, len(dogs) // 2, replace=False))
        if y[pick].sum() >= 2 and (1 - y[pick]).sum() >= 2:
            return np.flatnonzero(pick)
    raise RuntimeError("犬の半分に成功と失敗が 2 試行ずつ入りません")


def ranking(X: np.ndarray, y: np.ndarray, g: np.ndarray, method: str, seed: int) -> np.ndarray:
    """学習側の行だけで列を良い順に並べた添字 (上位 k 列を使う)。"""
    # 似た列を除くと候補が最大の k より少なくなることがある (音声などは似た列が多い)．そのときは候補を倍にして選び直す
    pool = POOL
    cand = decorrelated_pool(X, y, pool, RHO_MAX)
    while len(cand) < max(KS) and pool < X.shape[1]:
        pool *= 2
        cand = decorrelated_pool(X, y, pool, RHO_MAX)
    if method == "auc":
        return cand
    rng = np.random.default_rng(seed)
    Z = StandardScaler().fit_transform(X[:, cand])
    score = np.zeros(len(cand))
    for _ in range(B):
        idx = dog_halves(y, g, rng)
        if method == "l1":
            m = LogisticRegression(penalty="l1", C=0.3, solver="liblinear", class_weight="balanced")
            score += np.abs(m.fit(Z[idx], y[idx]).coef_[0]) > 1e-8
        else:
            m = ExtraTreesClassifier(100, class_weight="balanced_subsample", min_samples_leaf=2,
                                     n_jobs=1, random_state=int(rng.integers(1 << 30)))
            score += m.fit(Z[idx], y[idx]).feature_importances_
    # 同点は 1. の順 (AUC の良い順) のまま
    return cand[np.argsort(-score, kind="stable")]


class Prep:
    """学習側で決める前処理: 中央値で補完 →（試行長の分を引く）→ 学習側で一定の列を落とす。"""

    def __init__(self, X: np.ndarray, dur: np.ndarray | None):
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        self.dur = dur
        Z = self._fill(X)
        if dur is not None:
            self.D = lambda d: np.column_stack([np.ones(len(d)), np.log(d)])
            self.coef = np.linalg.lstsq(self.D(dur), Z, rcond=None)[0]
            Z = Z - self.D(dur) @ self.coef
        # 一定の列は相対の大きさで判定する (試行長の分を引いた後の丸めの揺れを列として残さないため)
        self.keep = np.flatnonzero(Z.std(0) > 1e-9 * (np.abs(self._fill(X)).max(0) + 1))
        self.train = Z[:, self.keep]

    def _fill(self, X):
        return np.where(np.isnan(X), self.med, X)

    def __call__(self, X, dur=None):
        Z = self._fill(X)
        if self.dur is not None:
            Z = Z - self.D(dur) @ self.coef
        return Z[:, self.keep]


def classifier(name: str):
    lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000)
    if name == "lr":
        return Pipeline([("sc", StandardScaler()), ("m", lr)])
    svm = SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=0)
    rf = RandomForestClassifier(300, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=0)
    et = ExtraTreesClassifier(300, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=0)
    return Pipeline([("sc", StandardScaler()),
                     ("m", VotingClassifier([("lr", lr), ("svm", svm), ("rf", rf), ("et", et)], voting="soft"))])


# ---------------------------------------------------------------- 入れ子の評価
GRID = np.linspace(0.05, 0.95, 91)


def fit_predict(Xtr, ytr, gtr, dtr, Xte, dte, method, resid, seed, combos):
    """学習側で前処理と並べ替えを 1 回だけ行い，(k, モデル) ごとのテスト側の確率と選んだ列 (元の添字) を返します。"""
    pp = Prep(Xtr, dtr if resid else None)
    order = ranking(pp.train, ytr, gtr, method, seed)
    assert len(order) >= max(k for k, _ in combos), "候補の列が k より少ない"
    Zte = pp(Xte, dte)
    out = {}
    for k, mo in combos:
        idx = order[:k]
        m = classifier(mo).fit(pp.train[:, idx], ytr)
        out[(k, mo)] = (m.predict_proba(Zte[:, idx])[:, 1], pp.keep[idx])
    return out


def oof(X, y, g, dur, method, resid, combos, rep):
    """外側の分割の確率・判定 (しきい値も学習側の中の分割で決める)・各分割で選ばれた列。(k, モデル) ごと。"""
    cv = StratifiedGroupKFold(N_SPLIT, shuffle=True, random_state=SEED + rep)
    res = {c: (np.full(len(y), np.nan), np.zeros(len(y), int), []) for c in combos}
    for f, (tr, te) in enumerate(cv.split(X, y, g)):
        inner = StratifiedGroupKFold(INNER, shuffle=True, random_state=SEED + 1000 + rep)
        pin = {c: np.full(len(tr), np.nan) for c in combos}
        for j, (a, b) in enumerate(inner.split(X[tr], y[tr], g[tr])):
            o = fit_predict(X[tr][a], y[tr][a], g[tr][a], dur[tr][a], X[tr][b], dur[tr][b], method, resid,
                            SEED + 100 * rep + 10 * f + j, combos)
            for c in combos:
                pin[c][b] = o[c][0]
        o = fit_predict(X[tr], y[tr], g[tr], dur[tr], X[te], dur[te], method, resid, SEED + 100 * rep + 10 * f + 9, combos)
        for c in combos:
            thr = GRID[np.argmax([f1_score(y[tr], pin[c] >= t, average="macro") for t in GRID])]
            res[c][0][te] = o[c][0]
            res[c][1][te] = o[c][0] >= thr
            res[c][2].append(o[c][1])
    return res


def scores(p, pred, y) -> dict[str, float]:
    return {"f1_macro": f1_score(y, pred, average="macro"), "f1_succ": f1_score(y, pred),
            "auc": roc_auc_score(y, p), "bacc": balanced_accuracy_score(y, pred)}


def _runs_impl(X, y, g, dur, method, resid, combos, n_rep):
    return Parallel(n_jobs=min(n_rep, 12))(delayed(oof)(X, y, g, dur, method, resid, combos, r) for r in range(n_rep))


_runs = None


# ---------------------------------------------------------------- 本体
SETS = {"all": "全部の列", "early": "結果が決まる前の窓だけ（放す前・放した直後 15 秒・試行 1）"}


def set_columns(mod_of: dict[str, str], name: str) -> list[str]:
    """all = 全部 (犬種・カメラは除く)。early = アノテーションの放す前・直後・試行 1 ＋ 放す前後のセンサ。"""
    if name == "all":
        return [c for c in mod_of if mod_of[c] != "meta"]
    ann = [c for c in mod_of if mod_of[c] == "annotation" and man.group_of(c) in ("pre", "early", "p1")]
    return ann + ["meta:phase3"] + [c for c in mod_of if mod_of[c] == "sensor_early"]


def main() -> None:
    global _runs, N_PERM
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="候補の表を作り直す")
    ap.add_argument("--perm", type=int, default=N_PERM)
    ap.add_argument("--sets", default="early,all")
    args = ap.parse_args()
    n_rep = 2 if args.quick else N_REP
    N_PERM = 5 if args.quick else args.perm
    OUT.mkdir(parents=True, exist_ok=True)
    _runs = Memory(str(OUT / f"cache_{CACHE_TAG}"), verbose=0).cache(_runs_impl)

    d, mod_of = load_table(args.rebuild)
    y, g, dur = d.res.to_numpy(int), d.dog.to_numpy(), d.dur.to_numpy(float)
    print("試行", len(y), "成功", int(y.sum()), "犬", len(np.unique(g)), flush=True)

    # 試行長だけの基準
    base = []
    for r in range(n_rep):
        cv = StratifiedGroupKFold(N_SPLIT, shuffle=True, random_state=SEED + r)
        pb, prb = np.zeros(len(y)), np.zeros(len(y), int)
        D = np.log(dur)[:, None]
        for tr, te in cv.split(D, y, g):
            m = LogisticRegression(class_weight="balanced").fit(D[tr], y[tr])
            pb[te] = m.predict_proba(D[te])[:, 1]
            prb[te] = pb[te] >= 0.5
        base.append(scores(pb, prb, y))
    pd.DataFrame(base).agg(["mean", "std"]).to_csv(OUT / "baseline.csv")
    print("試行長だけ", pd.DataFrame(base).mean().round(3).to_dict(), flush=True)

    rows, sel_rows, finals, perms = [], [], [], []
    for sname in args.sets.split(","):
        X, names = mla.matrix(d, set_columns(mod_of, sname))
        X, names = X.astype(float), list(names)
        print("組", sname, "列", X.shape[1], flush=True)
        best = None
        plan = [(m, False, [(k, mo) for k in KS for mo in ("ens", "lr")]) for m in METHODS]
        plan += [(m, True, [(k, "ens") for k in (3, 5, 8, 10)]) for m in METHODS]
        for method, resid, combos in plan:
            R = _runs(X, y, g, dur, method, resid, combos, n_rep)
            for c in combos:
                s = pd.DataFrame([scores(r[c][0], r[c][1], y) for r in R])
                pm = np.mean([r[c][0] for r in R], axis=0)
                row = {"set": sname, "n_cand": X.shape[1], "method": method, "k": c[0], "model": c[1], "resid": resid,
                       **{f"{m}_mean": v for m, v in s.mean().items()}, **{f"{m}_sd": v for m, v in s.std().items()},
                       "rho_dur": stats.spearmanr(pm, dur).statistic}
                rows.append(row)
                print({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
                cnt = pd.Series([names[i] for r in R for idx in r[c][2] for i in idx]).value_counts() / (n_rep * N_SPLIT)
                sel_rows += [{"set": sname, "method": method, "k": c[0], "model": c[1], "resid": resid, "feature": f,
                              "freq": v} for f, v in cnt.items()]
                if not resid and (best is None or row["f1_macro_mean"] > best[0]["f1_macro_mean"]):
                    best = (row, pm)
            pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
            pd.DataFrame(sel_rows).to_csv(OUT / "selected.csv", index=False)

        # いちばん良い設定: 最終の列 (全 72 試行で選ぶ)・並べ替え検定 (入れ子の選び方ごとやり直す)
        row, pm = best
        method, c = row["method"], (row["k"], row["model"])
        pd.DataFrame({"session": d.session, "phase": d.phase, "res": y, "dur": dur, "p": pm}).to_csv(
            OUT / f"oof_best_{sname}.csv", index=False)
        pp = Prep(X, None)
        Z = pp(X)
        fin_idx = ranking(pp.train, y, g, method, SEED)[: c[0]]
        fin = [names[pp.keep[i]] for i in fin_idx]
        finals += [{"set": sname, "rank": j + 1, "feature": f, "modality": mod_of[f], "auc": col_auc(Z[:, [i]], y)[0],
                    "med_succ": d.loc[y == 1, f].median(), "med_fail": d.loc[y == 0, f].median(),
                    "rho_dur": stats.spearmanr(d[f], dur, nan_policy="omit").statistic}
                   for j, (i, f) in enumerate(zip(fin_idx, fin))]
        pd.DataFrame(finals).to_csv(OUT / "final.csv", index=False)
        print("いちばん良い設定", {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
        print("最終の列", fin, flush=True)

        rng = np.random.default_rng(SEED)
        one = lambda yy: scores(*oof(X, yy, g, dur, method, False, [c], 0)[c][:2], yy)  # noqa: E731
        obs = one(y)
        pr = pd.DataFrame(Parallel(n_jobs=20)(delayed(one)(mla.dog_permutation(y, g, rng)) for _ in range(N_PERM)))
        perms += [{"set": sname, "metric": m, "obs": obs[m], "perm_mean": pr[m].mean(),
                   "p": (1 + (pr[m] >= obs[m]).sum()) / (1 + N_PERM)} for m in obs]
        pd.DataFrame(perms).to_csv(OUT / "perm.csv", index=False)
        print("並べ替え検定", [p for p in perms if p["set"] == sname], flush=True)


if __name__ == "__main__":
    main()
