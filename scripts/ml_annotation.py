# -*- coding: utf-8 -*-
"""人が付けたアノテーション (ELAN の annotation.csv) から特徴量を作り，試行 2・3 の成否を機械学習で当てます (#1058)。

ユーザー依頼 (2026-11-13)「フェーズ 1 で失敗したセッションのアノテーションがすべて終わったので，特徴量抽出と
これのみでの機械学習の精度と，これありきでの様々な特徴での機械学習の精度を比較して．F1 スコアやマクロ F1 も」。

入力
  /cronos_data (= C:\\cronos_data_edit)/CRONOS_SESSION/<セッション>/<PHASE>/annotation.csv
      ELAN の「区切り文字つきテキスト」の書き出し．1 行 = 1 区間 (層, 注釈者, 始まり, 終わり, 長さ, ラベル, 意味)
  SESSION.xlsx (成否・試行長・犬の名前)
  ほかのモダリティの特徴量は dev/ai_beamer_pptx/scripts/make_ml_all.build_table() と同じもの

特徴量 (1 試行 = 1 行．試行の長さに比例する量 (回数・合計の秒数・試行長そのもの) は入れない)
  犬を放した時刻 = FOOD_SEARCH_INITIATION の始まり．これで試行を 3 つの窓に分けます
    pre    放す前 (参加者が回って見せ，座るまで．長さは成否と関係ない手順の時間)
    early  放してから EARLY 秒 (全試行で 17 秒以上あるので，どの試行でも窓が欠けない)
    post   放してから試行の終わりまで (成功すると早く切るので，率と割合だけにする)
  窓 × ラベルごとに，窓の中で占めた時間の割合 (frac)・1 分あたりの回数 (rate)・1 回の平均の長さ (bout)
  early では最初に起きるまでの秒数 (起きなければ EARLY) と起きたか (any)
  人と犬のやり取り: 話しかけの始まりから CONTINGENT 秒以内に犬が参加者を見始めた割合 (と逆向き)，
  放す直前 PRE_LAST 秒に犬が参加者を見ていたか・話しかけていたか，放した後に参加者と V 字の端を見比べた回数
  試行 1 の様子: 同じセッションの PHASE1 の pre・early の特徴量 (p1:)．試行 3 か (phase3)

検証 (make_ml_all.py と同じ)
  対象は試行 1 で失敗したセッションの試行 2・3．犬ごとに分ける StratifiedGroupKFold (5 分割) を 10 回．
  欠けの補完・標準化・特徴量の選び出しは学習側の分割の中だけ．主な値は前もって決めたアンサンブル．
  指標: AUC・PR-AUC (平均適合率)・balanced accuracy・macro F1・成功の F1・正解率．
  判定は class_weight で偏りを直した確率の最大 (k 近傍だけ学習側のクラスの割合で割る)．
  犬ごとにラベルを入れ替える並べ替え検定 (N_PERM 回)．試行長だけの基準と，試行長の分を引いた版も並べます。

出力 (cronos/data/others/ml_annotation/．git 管理外)
  events.csv        全区間 (セッション・フェーズ・層・ラベル・始まり・終わり)
  features.csv      試行ごとの特徴量 (試行 1 失敗のセッションの全フェーズ)
  univariate.csv    特徴量ごとの成否の差 (Mann–Whitney・Cliff の δ・BH・試行長との偏順位相関)
  results.csv       特徴量の組 × モデルの指標 (平均と SD)
  perm.csv          並べ替え検定
  importance.csv    Extra Trees の重要度 (全試行で当てはめた記述用)
  oof_<組>.csv      アンサンブルの分割の外の確率 (10 回の平均)

実行例 (ホストの conda gpu．CPU で約 30〜60 分．--quick は数分):
    ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/ml_annotation.py
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed
from scipy import stats

HERE = Path(__file__).resolve().parent
SLIDE_SCRIPTS = HERE.parents[1] / "ai_beamer_pptx" / "scripts"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(SLIDE_SCRIPTS))
from time_features import session_durations  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(os.environ.get("CRONOS_ROOT", "/mnt/c/cronos_data_edit/CRONOS_SESSION"))
OUT = HERE.parent / "data" / "others" / "ml_annotation"
EARLY = 15.0        # 放した直後の窓 [秒]．放した後がいちばん短い試行は 17.1 秒
CONTINGENT = 2.0    # 話しかけ → 犬が見る (と逆向き) を「応えた」とみなす間 [秒]
PRE_LAST = 2.0      # 放す直前の窓 [秒]
SEED = 20261113
N_PERM = 200
TOP_K = 10          # 上位だけを使う版の列の数
INNER = 4           # しきい値を決める学習側の中の分割の数

# ラベル → 短い名前 (列名に使う)．POINTING_TO_FOOD は 1 回しか無く，使わなかったラベル (#996) なので除く
LABELS = {
    "LOOKING_AT_PARTICIPANT": "gaze_par",
    "LOOKING_AT_PARTICIPANT_WITH_FOOD": "gaze_food",
    "LOOKING_AT_V_END": "gaze_vend",
    "NOSE_TO_GROUND": "nose",
    "VOCALIZING": "dog_voc",
    "SPEAKING_TO_DOG": "talk",
    "SPEAKING_OTHER": "talk_other",
    "LAUGHING": "laugh",
    "PRESENTING_FOOD": "present",
}
# 2 つのラベルをまとめた量 (参加者を見る = 餌を持っている参加者を見るも含む．人の声 = 話しかけ＋ほか＋笑い)
UNIONS = {"gaze_person": ["gaze_par", "gaze_food"], "human_voice": ["talk", "talk_other", "laugh"]}
NAME_JA = {
    "gaze_par": "犬が参加者を見る", "gaze_food": "犬が餌を持つ参加者を見る", "gaze_vend": "犬が V 字の端を見る",
    "gaze_person": "犬が参加者を見る（餌あり含む）", "nose": "犬が鼻を地面につける", "dog_voc": "犬が鳴く",
    "talk": "参加者が犬に話しかける", "talk_other": "参加者が犬以外に話す", "laugh": "参加者が笑う",
    "present": "参加者が餌を見せる", "human_voice": "参加者の声（すべて）",
}
WIN_JA = {"pre": "放す前", "early": f"放した直後 {EARLY:g} 秒", "post": "放した後"}


# ---------------------------------------------------------------- 読み込み
def read_annotations(root: Path = ROOT) -> pd.DataFrame:
    """全セッションの annotation.csv を 1 つの表にします。先頭の "#file:..." の行はメディアの情報なので飛ばします。"""
    rows = []
    for f in sorted(root.glob("*/PHASE*/annotation.csv")):
        lines = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith('"#')]
        df = pd.read_csv(io.StringIO("\n".join(lines)), header=None,
                         names=["tier", "annotator", "t0", "t1", "dur", "label", "desc"])
        df["session"], df["phase"] = f.parts[-3], f.parts[-2]
        rows.append(df)
    a = pd.concat(rows, ignore_index=True)
    # ラベルの無い区間 (2026-11-13 時点で S045 PHASE1・S053 PHASE3 の 0.01 秒の 2 つ．クリックの誤り) は捨てます
    empty = a.label.isna()
    assert (a[empty].t1 - a[empty].t0 < 0.1).all(), f"ラベルの無い長い区間があります: {a[empty]}"
    a = a[~empty]
    assert (a.t1 >= a.t0).all(), "終わりが始まりより前の区間があります"
    unknown = set(a.label) - set(LABELS) - {"FOOD_SEARCH_INITIATION", "POINTING_TO_FOOD"}
    assert not unknown, f"知らないラベル: {unknown}"
    n_rel = a[a.label == "FOOD_SEARCH_INITIATION"].groupby(["session", "phase"]).size()
    assert (n_rel == 1).all(), f"放した時刻が 1 つでない試行: {n_rel[n_rel != 1]}"
    return a[["session", "phase", "tier", "label", "t0", "t1"]]


# ---------------------------------------------------------------- 区間の計算
def merged(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """重なる区間をつなげます (2 つのラベルをまとめるとき，同じラベルが重なっていても 2 重に数えない)。"""
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def clip(iv, lo: float, hi: float):
    return [(max(a, lo), min(b, hi)) for a, b in iv if b > lo and a < hi]


def window_stats(iv, lo: float, hi: float) -> dict[str, float]:
    """窓 [lo, hi) の中で占めた割合・1 分あたりの回数 (窓の中で始まった区間)・1 回の平均の長さ。"""
    T = hi - lo
    c = clip(iv, lo, hi)
    onsets = [a for a, _ in iv if lo <= a < hi]
    return {"frac": sum(b - a for a, b in c) / T,
            "rate": 60 * len(onsets) / T,
            "bout": float(np.mean([b - a for a, b in c])) if c else np.nan}


def contingent(src_on: list[float], dst_on: list[float], lo: float, hi: float) -> float:
    """窓の中の src の始まりのうち，CONTINGENT 秒以内に dst が始まった割合 (src が無ければ欠け)。"""
    s = [t for t in src_on if lo <= t < hi]
    if not s:
        return np.nan
    d = np.asarray(dst_on)
    return float(np.mean([((d > t) & (d <= t + CONTINGENT)).any() for t in s]))


def trial_features(ev: pd.DataFrame, end: float, rel: float | None = None) -> dict[str, float]:
    """1 試行の区間から特徴量を作ります。end は試行の長さ (SESSION.xlsx)。"""
    if rel is None:
        rel = float(ev.loc[ev.label == "FOOD_SEARCH_INITIATION", "t0"].iloc[0])
    iv = {short: merged(list(zip(g.t0, g.t1))) for lab, short in LABELS.items()
          for g in [ev[ev.label == lab]]}
    for u, parts in UNIONS.items():
        iv[u] = merged([x for p in parts for x in iv[p]])
    on = {k: [a for a, _ in v] for k, v in iv.items()}
    wins = {"pre": (0.0, rel), "early": (rel, rel + EARLY), "post": (rel, end)}
    f: dict[str, float] = {}
    for w, (lo, hi) in wins.items():
        for k, v in iv.items():
            for stat, val in window_stats(v, lo, hi).items():
                f[f"{w}:{k}:{stat}"] = val
        # 人と犬のやり取り (話しかけ → 犬が見る，犬が見る → 話しかけ)
        f[f"{w}:talk->gaze"] = contingent(on["talk"], on["gaze_person"], lo, hi)
        f[f"{w}:gaze->talk"] = contingent(on["gaze_person"], on["human_voice"], lo, hi)
    # 放した直後の窓: 最初に起きるまでの秒数 (起きなければ EARLY．放した時点で続いていれば 0) と起きたか
    for k, v in iv.items():
        c = clip(v, rel, rel + EARLY)
        f[f"early:{k}:latency"] = (c[0][0] - rel) if c else EARLY
        f[f"early:{k}:any"] = float(bool(c))
    # 放す直前: 犬が参加者を見ていたか・参加者が話していたか (割合)
    for k in ("gaze_person", "gaze_food", "human_voice", "talk"):
        f[f"pre_last:{k}:frac"] = window_stats(iv[k], max(0.0, rel - PRE_LAST), rel)["frac"]
    # 放した後に参加者と V 字の端を見比べた回数 (1 分あたり．見る先が人 ↔ 端で入れ替わった回数)
    for w in ("early", "post"):
        lo, hi = wins[w]
        seq = sorted([(a, "p") for a in on["gaze_person"] if lo <= a < hi] + [(a, "v") for a in on["gaze_vend"] if lo <= a < hi])
        sw = sum(1 for x, y in zip(seq, seq[1:]) if x[1] != y[1])
        f[f"{w}:gaze_switch:rate"] = 60 * sw / (hi - lo)
        tot = f[f"{w}:gaze_person:frac"] + f[f"{w}:gaze_vend:frac"]
        f[f"{w}:gaze_vend_share"] = f[f"{w}:gaze_vend:frac"] / tot if tot > 0 else np.nan
    return f


def build_features(a: pd.DataFrame) -> pd.DataFrame:
    sd = session_durations()
    rows = []
    for (s, ph), ev in a.groupby(["session", "phase"]):
        end = float(sd[(sd.session == s) & (sd.phase == ph)].duration.iloc[0])
        assert ev.t1.max() <= end + 1.0, f"{s} {ph}: 区間が試行の終わり ({end:.1f} 秒) を越えています"
        rows.append({"session": s, "phase": ph, **trial_features(ev, end)})
    t = pd.DataFrame(rows)
    # 試行 1 の様子 (同じセッションの PHASE1．pre と early だけ．post は試行 1 の結果で長さが変わるので入れない)
    p1cols = [c for c in t.columns if c.startswith(("pre:", "early:", "pre_last:"))]
    p1 = t[t.phase == "PHASE1"][["session", *p1cols]].rename(columns={c: f"p1:{c}" for c in p1cols})
    t = t.merge(p1, on="session", how="left")
    t["meta:phase3"] = (t.phase == "PHASE3").astype(float)
    return t.merge(sd.rename(columns={"duration": "dur", "result": "res"}), on=["session", "phase"], how="left")


def group_of(c: str) -> str:
    """列 → 特徴量の組 (pre / early / post / p1 / meta)。pre_last は pre に入れます。"""
    head = c.split(":")[0]
    return {"pre_last": "pre"}.get(head, head)


# ---------------------------------------------------------------- 単変量
def univariate(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """成功 / 失敗の Mann–Whitney，Cliff の δ (正 = 成功で大)，BH，log 試行長を統制した偏順位相関。"""
    y = d.res.to_numpy(int)
    ld = np.log(d.dur.to_numpy(float))
    rows = []
    for c in cols:
        x = d[c].to_numpy(float)
        m = ~np.isnan(x)
        a, b = x[m & (y == 1)], x[m & (y == 0)]
        if len(a) < 5 or len(b) < 5 or np.nanstd(x) == 0:
            continue
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        rx, rd = stats.rankdata(x[m]), stats.rankdata(ld[m])
        ex = rx - np.polyval(np.polyfit(rd, rx, 1), rd)
        ey = y[m] - np.polyval(np.polyfit(rd, y[m].astype(float), 1), rd)
        r = float(np.corrcoef(ex, ey)[0, 1])
        n = int(m.sum())
        t = r * np.sqrt((n - 3) / max(1e-12, 1 - r * r))
        rows.append({"feature": c, "group": group_of(c), "n": n, "med_succ": np.median(a), "med_fail": np.median(b),
                     "delta": 2 * u.statistic / (len(a) * len(b)) - 1, "p": u.pvalue,
                     "rho_dur": stats.spearmanr(x[m], ld[m]).statistic,
                     "r_partial": r, "p_partial": 2 * stats.t.sf(abs(t), n - 3)})
    u = pd.DataFrame(rows)
    u["q"] = stats.false_discovery_control(u.p, method="bh")
    u["q_partial"] = stats.false_discovery_control(u.p_partial, method="bh")
    return u.sort_values("p").reset_index(drop=True)


# ---------------------------------------------------------------- 機械学習
def scores(P: np.ndarray, A: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """P = 確率，A = 判定用の確率 (偏りを直した確率)。2 値 (1 = 成功) だけ。"""
    from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                                 roc_auc_score)
    pred = A.argmax(1)
    return {"auc": roc_auc_score(y, P[:, 1]), "ap": average_precision_score(y, P[:, 1]),
            "bacc": balanced_accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "f1_succ": f1_score(y, pred, pos_label=1), "acc": accuracy_score(y, pred)}


def small_models(n_feat: int) -> dict:
    """学習側の分割の中で F 値の上位 TOP_K 列だけを使う版 (試行 72 に対して列が多すぎると当たりにくいため)。"""
    import make_ml_all as mla
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline
    k = min(TOP_K, n_feat)
    full = mla.models(n_feat)
    return {f"アンサンブル（上位 {k}）": Pipeline(mla.pre(k) + [("m", clone(full["アンサンブル"].steps[-1][1]))]),
            f"ロジスティック回帰（L2・上位 {k}）": Pipeline(mla.pre(k) + [("m", clone(full["ロジスティック回帰（L2）"].steps[-1][1]))]),
            f"Extra Trees（上位 {k}）": Pipeline(mla.pre(k) + [("m", clone(full["Extra Trees"].steps[-1][1]))])}


def _runs_impl(model, X, y, g, n_rep: int) -> np.ndarray:
    """n_rep 回分の分割の外の (確率, 判定用の確率)．形は (回, 2, 試行, 2)。"""
    import make_ml_all as mla
    return np.stack(Parallel(n_jobs=min(n_rep, 10))(delayed(mla.oof)(model, X, y, g, r) for r in range(n_rep)))


def oof_threshold(model, X, y, g, rep: int) -> np.ndarray:
    """make_ml_all.oof と同じ分割で，判定のしきい値を学習側だけで決める版 (成功が 2 割と少なく，0.5 では F1 が低いため)。

    学習側の分割の中をさらに犬ごとに INNER 分割して確率を出し，macro F1 が最大のしきい値を選び，
    学習側の全部で当てはめ直したモデルの確率に当てます。テスト側の成否はしきい値の選び方に使いません。
    """
    import make_ml_all as mla
    from sklearn.base import clone
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(mla.N_SPLIT, shuffle=True, random_state=mla.SEED + rep)
    P = np.full((len(y), 2), np.nan)
    A = np.full((len(y), 2), np.nan)
    grid = np.linspace(0.05, 0.95, 91)
    for tr, te in cv.split(X, y, g):
        inner = StratifiedGroupKFold(INNER, shuffle=True, random_state=mla.SEED + 1000 + rep)
        pin = np.full(len(tr), np.nan)
        for a, b in inner.split(X[tr], y[tr], g[tr]):
            pin[b] = clone(model).fit(X[tr][a], y[tr][a]).predict_proba(X[tr][b])[:, 1]
        thr = grid[np.argmax([f1_score(y[tr], pin >= t, average="macro") for t in grid])]
        pr = clone(model).fit(X[tr], y[tr]).predict_proba(X[te])
        P[te] = pr
        A[te, 1] = (pr[:, 1] >= thr).astype(float)
        A[te, 0] = 1 - A[te, 1]
    return np.stack([P, A])


def _runs_thr_impl(model, X, y, g, n_rep: int) -> np.ndarray:
    return np.stack(Parallel(n_jobs=min(n_rep, 10))(delayed(oof_threshold)(model, X, y, g, r) for r in range(n_rep)))


_runs = None   # main で OUT の下にキャッシュを作ってから入れます
_runs_thr = None


def summarize(R: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame([scores(r[0], r[1], y) for r in R])


def perm(model, X, y, g, metrics=("auc", "f1_macro")) -> dict[str, float]:
    """1 回目の分割の値を，犬ごとにラベルを入れ替えた同じ分割の値と比べます (make_ml_all と同じ入れ替え)。"""
    import make_ml_all as mla
    obs = scores(*mla.oof(model, X, y, g, 0), y)
    rng = np.random.default_rng(SEED)
    ys = [mla.dog_permutation(y, g, rng) for _ in range(N_PERM)]
    vals = Parallel(n_jobs=20)(delayed(lambda yy: scores(*mla.oof(model, X, yy, g, 0), yy))(yy) for yy in ys)
    return {m: (1 + sum(v[m] >= obs[m] for v in vals)) / (1 + N_PERM) for m in metrics} | {f"obs_{m}": obs[m] for m in metrics}


def main() -> None:
    global _runs, _runs_thr, N_PERM
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="繰り返しと並べ替えを減らして試す")
    ap.add_argument("--no-others", action="store_true", help="ほかのモダリティを読まない (アノテーションだけ)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _runs = Memory(str(OUT / "cache"), verbose=0).cache(_runs_impl)
    _runs_thr = Memory(str(OUT / "cache"), verbose=0).cache(_runs_thr_impl)
    import make_ml_all as mla
    n_rep = 2 if args.quick else mla.N_REP
    if args.quick:
        N_PERM = 10

    a = read_annotations()
    a.to_csv(OUT / "events.csv", index=False)
    t = build_features(a)
    t.to_csv(OUT / "features.csv", index=False)
    ann_cols = [c for c in t.columns if ":" in c]
    print("試行", len(t), "アノテーションの特徴量", len(ann_cols), flush=True)

    # 主解析: 試行 1 失敗のセッションの試行 2・3
    d = t[t.phase.isin(["PHASE2", "PHASE3"])].copy()
    assert d.res.notna().all()
    p, _ = mla.load_session()
    dog = p.assign(session=p.SESSION_ID)[["session", "phase", "DOG_NAME"]]
    d = d.merge(dog, on=["session", "phase"], how="left")
    d["dog"] = d.DOG_NAME.astype(str).str.strip().str.lower()
    if not args.no_others:
        others, mod_of = mla.build_table()
        # 犬種・カメラ (meta::) は入れない (アノテーションと比べるのはモダリティの特徴量)
        mod_of = {c: k for c, k in mod_of.items() if k != "meta"}
        d = d.merge(others[["session", "phase", *mod_of]], on=["session", "phase"], how="left")
    else:
        mod_of = {}
    d = d.reset_index(drop=True)
    y, g = d.res.to_numpy(int), d.dog.to_numpy()
    dur = d.dur.to_numpy(float)
    print("試行", len(y), "成功", int(y.sum()), "犬", len(np.unique(g)), flush=True)

    uni = univariate(d, ann_cols)
    uni.to_csv(OUT / "univariate.csv", index=False)

    # 特徴量の組
    gcols = {k: [c for c in ann_cols if group_of(c) == k] for k in ("pre", "early", "post", "p1")}
    sets: dict[str, list[str]] = {
        "アノテーション（全部）": ann_cols,
        "アノテーション（放す前）": gcols["pre"] + ["meta:phase3"],
        f"アノテーション（放した直後 {EARLY:g} 秒）": gcols["early"] + ["meta:phase3"],
        "アノテーション（放した後）": gcols["post"] + ["meta:phase3"],
        "アノテーション（試行 1）": gcols["p1"] + ["meta:phase3"],
        "アノテーション（放す前＋直後＋試行 1）": gcols["pre"] + gcols["early"] + gcols["p1"] + ["meta:phase3"],
    }
    if mod_of:
        other_all = list(mod_of)
        sets["ほかの特徴量（全部）"] = other_all
        sets["アノテーション＋ほかの特徴量（全部）"] = ann_cols + other_all
        for key in [k for k in mla.MOD_JA if k != "meta"]:
            cs = [c for c in mod_of if mod_of[c] == key]
            if cs:
                sets[mla.MOD_JA[key]] = cs
                sets[f"アノテーション＋{mla.MOD_JA[key]}"] = ann_cols + cs
        sets["犬-人 時系列＋HMM"] = [c for c in mod_of if mod_of[c] in ("interaction", "hmm")]
        sets["アノテーション＋犬-人 時系列＋HMM"] = ann_cols + sets["犬-人 時系列＋HMM"]

    rows, R_of, keep = [], {}, {}
    all_models_for = {"アノテーション（全部）", f"アノテーション（放した直後 {EARLY:g} 秒）", "アノテーション（放す前＋直後＋試行 1）",
                      "アノテーション＋ほかの特徴量（全部）"}
    for sname, cols in sets.items():
        X, names = mla.matrix(d, cols)
        if X.shape[1] == 0:
            continue
        ms = mla.models(X.shape[1])
        if sname in all_models_for:
            ms.update(small_models(X.shape[1]))
        for mname, m in ms.items():
            if mname != "アンサンブル" and sname not in all_models_for:
                continue
            R = _runs(m, X, y, g, n_rep)
            s = summarize(R, y)
            rows.append({"set": sname, "model": mname, "n_feat": X.shape[1], "fusion": "連結",
                         **{f"{k}_mean": v for k, v in s.mean().items()}, **{f"{k}_sd": v for k, v in s.std().items()}})
            if mname == "アンサンブル":
                R_of[sname] = R
                keep[sname] = (m, X, names)
                pm = R[:, 0, :, 1].mean(0)
                rows[-1]["rho_dur"] = stats.spearmanr(pm, dur).statistic
                rows[-1]["rho_dur_fail"] = stats.spearmanr(pm[y == 0], dur[y == 0]).statistic
                pd.DataFrame({"session": d.session, "phase": d.phase, "res": y, "dur": dur, "p": pm}).to_csv(
                    OUT / f"oof_{len(R_of):02d}.csv", index=False)
            print(sname, mname, X.shape[1], s.mean().round(3).to_dict(), flush=True)

    # 後で合わせる (確率の平均): アノテーションのアンサンブル × ほかの組のアンサンブル (同じ分割どうし)
    early_name = f"アノテーション（放した直後 {EARLY:g} 秒）"
    if mod_of:
        for bname, label in (("アノテーション（全部）", "アノテーション"), (early_name, "直後のアノテーション")):
            base = R_of[bname]
            for sname in [s for s in R_of if not s.startswith("アノテーション")]:
                R = (base + R_of[sname]) / 2
                s = summarize(R, y)
                rows.append({"set": f"{label}⊕{sname}", "model": "アンサンブル", "n_feat": np.nan, "fusion": "確率の平均",
                             **{f"{k}_mean": v for k, v in s.mean().items()}, **{f"{k}_sd": v for k, v in s.std().items()}})
                print("確率の平均", label, sname, s.mean().round(3).to_dict(), flush=True)

    # しきい値を学習側で決める版 (F1 を上げる．AUC は変わらない)
    thr_sets = ["アノテーション（全部）", early_name, "アノテーション（放す前＋直後＋試行 1）"]
    if mod_of:
        thr_sets += ["アノテーション＋犬-人 時系列＋HMM", "犬-人 時系列＋HMM"]
    for sname in thr_sets:
        X, _ = mla.matrix(d, sets[sname])
        for mname in ("アンサンブル", "ロジスティック回帰（L2）"):
            R = _runs_thr(mla.models(X.shape[1])[mname], X, y, g, n_rep)
            s = summarize(R, y)
            rows.append({"set": sname, "model": f"{mname}・しきい値を学習側で決める", "n_feat": X.shape[1], "fusion": "連結",
                         **{f"{k}_mean": v for k, v in s.mean().items()}, **{f"{k}_sd": v for k, v in s.std().items()}})
            print("しきい値", sname, mname, s.mean().round(3).to_dict(), flush=True)

    # 試行長: 試行長だけの基準 (短いほど成功) と，アノテーションから試行長の分を引いた版
    from sklearn.metrics import roc_auc_score
    rows.append({"set": "試行長だけ（参考）", "model": "—", "n_feat": 1, "fusion": "—", "auc_mean": roc_auc_score(y, -dur)})
    for sname in ("アノテーション（全部）", early_name, "アノテーション（放す前＋直後＋試行 1）"):
        X, _ = mla.matrix(d, sets[sname])
        mr = mla.ensemble_resid(X.shape[1])
        R = _runs(mr, np.column_stack([X, dur]), y, g, n_rep)
        s = summarize(R, y)
        rows.append({"set": sname + "（試行長の分を引く）", "model": "アンサンブル", "n_feat": X.shape[1], "fusion": "連結",
                     **{f"{k}_mean": v for k, v in s.mean().items()}, **{f"{k}_sd": v for k, v in s.std().items()},
                     "rho_dur": stats.spearmanr(R[:, 0, :, 1].mean(0), dur).statistic})
        keep[sname + "（試行長の分を引く）"] = (mr, np.column_stack([X, dur]), None)
        print(sname, "試行長の分を引く", s.mean().round(3).to_dict(), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False)

    # 並べ替え検定 (前もって決めた主モデル = アンサンブル)
    prow = []
    for sname in ["アノテーション（全部）", early_name, early_name + "（試行長の分を引く）", "アノテーション（放す前＋直後＋試行 1）", "アノテーション（全部）（試行長の分を引く）",
                  "アノテーション（放す前＋直後＋試行 1）（試行長の分を引く）", "アノテーション＋ほかの特徴量（全部）"]:
        if sname not in keep:
            continue
        m, X, _ = keep[sname]
        r = perm(m, X, y, g)
        prow.append({"set": sname, **r})
        print("並べ替え", sname, r, flush=True)
    pd.DataFrame(prow).to_csv(OUT / "perm.csv", index=False)

    # 重要度 (アノテーションだけ．全試行で当てはめた記述用)
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.pipeline import Pipeline
    X, names = mla.matrix(d, ann_cols)
    pipe = Pipeline(mla.pre("all")[:-1] + [("m", ExtraTreesClassifier(
        3000, class_weight="balanced_subsample", min_samples_leaf=2, random_state=0, n_jobs=-1))])
    pipe.fit(X, y)
    sel = np.array(names)[pipe.named_steps["var"].get_support()]
    pd.Series(pipe.named_steps["m"].feature_importances_, index=sel).sort_values(ascending=False).rename(
        "importance").to_csv(OUT / "importance.csv")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
