# -*- coding: utf-8 -*-
"""CRONOS 機械学習（3D 姿勢版）: 犬と参加者の 3D 姿勢から迂回課題の成否を判定します。

ml.py は犬の 2D 姿勢（ViTPose）だけを使う予備的な判定です。このスクリプトは,
人と同じカメラで推定した犬の 3D 姿勢・参加者の 3D 姿勢・犬と参加者の時系列を使います。

試行時間に関係する特徴量は使いません（試行長, フレーム数, 標本数, 合計の軌道長,
速度区間の数と長さ, フェーズ開始からの経過時間）。列の選び方は検定（test_3dpose_dog.py,
test_3dpose_human.py, test_interaction.py）と同じ関数を使います。

特徴量セット
------------
試行全体の要約（試行が終わって初めて分かる）:
    dog3d        3d_dog.xlsx の selected シート（人と同じカメラ）
    human3d      3d_human.xlsx の participant シート（参加者だけ）
    interaction  interaction.xlsx の features シート（犬と参加者の時系列）
    all3d        上の 3 つ全部
開始後 τ 秒の固定窓（試行の途中で分かる. τ は最短の試行 23.9 秒より短い）:
    window10 / window20  interaction_timeseries/*.parquet（0.1 秒刻み）の最初の τ 秒から,
                         犬の横位置の広がり・速さ, 参加者の速さ, 犬と参加者の距離・近づく速さ・向き などを要約

評価
----
区分: PHASE2,3（主解析: 人が回り込みを見せた後）/ PHASE1（対照）/ all（参考）
犬単位の StratifiedGroupKFold（5 分割 × N_REP 反復）で ROC-AUC と balanced accuracy.
モデル: lr = 中央値補完 → ほぼ一定の列を除く → 標準化 → 単変量で上位 K 列 → L2 ロジスティック回帰
        rf = 中央値補完 → ほぼ一定の列を除く → 単変量で上位 K 列 → ランダムフォレスト
列の絞り込みは学習データの中だけで行う（評価データの情報を使わない）.
確認: (1) 各区分の all3d・lr はラベルの並べ替え検定（--perm 回）.
      (2) 予測確率（反復の平均）と試行長の Spearman 相関（試行長は特徴量には使わず, 予測が長さに
          引っ張られていないかを見るためだけに使う）.
      (3) 主解析（PHASE2,3・all3d・lr）で各分割に選ばれた列の頻度.

出力（--out, 既定 dev/cronos/data/output/ml_3d）
------------------------------------------------
results.csv    特徴量セット × 区分 × モデルの AUC・BA（平均と標準偏差）, 試行数, 列数, 予測と試行長の相関
selected.csv   主解析で選ばれた列の頻度（上位 30）
info.json      並べ替え検定の p 値, 試行長だけで判定した AUC（基準線）と実行条件
fig_ml3d.pdf   --fig を指定したとき（AUC の棒グラフ. 点線は試行長だけの基準線）

実行例（ds コンテナ, CPU のみ）
------
    python3 dev/cronos/scripts/ml_3d.py --fig dev/ai_beamer_pptx/presentation/figures
    python3 dev/cronos/scripts/ml_3d.py --plot-only --fig dev/ai_beamer_pptx/presentation/figures  # 図だけ作り直す
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_3dpose_dog import is_dog3d_feature  # noqa: E402
from test_3dpose_human import is_human3d_feature  # noqa: E402
from test_interaction import NON_FEATURE_COLUMNS, QC_SUFFIXES  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "output"
SESSION_EXCEL_CANDIDATES = [Path("/cronos_data/SESSION.xlsx"), Path("/mnt/c/cronos_data_edit/SESSION.xlsx")]
PHASES = {"PHASE2,3": ["PHASE2", "PHASE3"], "PHASE1": ["PHASE1"], "all": ["PHASE1", "PHASE2", "PHASE3"]}
K_BEST = 50
N_SPLITS = 5  # 犬単位の交差検証の分割数
TAUS = [10, 20]
SET_LABELS = {"dog3d": "犬 3D", "human3d": "人 3D", "interaction": "犬-人 時系列", "all3d": "3 つ全部",
              "window10": "固定窓 10 秒", "window20": "固定窓 20 秒"}


# ------------------------------------------------------------
# データ
# ------------------------------------------------------------
def trial_table() -> pd.DataFrame:
    """192 試行の (session, phase, result, dog, duration) 表. duration は確認 (2) にだけ使う."""
    t = pd.read_excel(OUT / "interaction.xlsx", sheet_name="features", usecols=["session", "phase", "result"])
    excel = next(p for p in SESSION_EXCEL_CANDIDATES if p.exists())
    sheet = pd.read_excel(excel)
    sheet["phase"] = sheet["FOLDER_PATH"].astype(str).str.rstrip("/").str.split("/").str[-1].str.upper()
    dog = sheet.drop_duplicates("SESSION_ID")[["SESSION_ID", "DOG_NAME"]].rename(
        columns={"SESSION_ID": "session", "DOG_NAME": "dog"})
    dur = sheet[["SESSION_ID", "phase", "DURATION_SEC"]].rename(columns={"SESSION_ID": "session", "DURATION_SEC": "duration"})
    t = t.merge(dog, on="session", how="left").merge(dur, on=["session", "phase"], how="left")
    t["dog"] = t["dog"].astype(str).str.upper()
    return t.dropna(subset=["result"]).reset_index(drop=True)


def read_sheet(path: Path, sheet: str, cache: Path) -> pd.DataFrame:
    """列が多いシートは sheet_01, sheet_02, ... に分かれているのでキー列で横につなぐ（初回だけ xlsx を読む）."""
    cp = cache / f"{path.stem}__{sheet}.parquet"
    if cp.exists():
        return pd.read_parquet(cp)
    names = pd.ExcelFile(path).sheet_names
    parts = [sheet] if sheet in names else sorted(n for n in names if n.startswith(sheet + "_") and n[len(sheet) + 1:].isdigit())
    df = pd.read_excel(path, sheet_name=parts[0])
    for name in parts[1:]:
        more = pd.read_excel(path, sheet_name=name)
        df = pd.concat([df, more[[c for c in more.columns if c not in df.columns]]], axis=1)
    df.to_parquet(cp)
    return df


def numeric_features(df: pd.DataFrame, keep) -> pd.DataFrame:
    cols = [c for c in df.columns if keep(str(c).lower()) and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]
    return df[["session", "phase"] + cols]


def trial_feature_sets(trials: pd.DataFrame, cache: Path) -> dict[str, pd.DataFrame]:
    """試行全体の要約の特徴量セット（試行の順に並べた表）."""
    dog = numeric_features(read_sheet(OUT / "3d_dog.xlsx", "selected", cache), is_dog3d_feature)
    hum = numeric_features(read_sheet(OUT / "3d_human.xlsx", "participant", cache), is_human3d_feature)
    inter = numeric_features(pd.read_excel(OUT / "interaction.xlsx", sheet_name="features"),
                             lambda c: c not in NON_FEATURE_COLUMNS and not c.endswith(QC_SUFFIXES))
    key = trials[["session", "phase"]]
    sets = {name: key.merge(df, on=["session", "phase"], how="left").drop(columns=["session", "phase"])
            for name, df in (("dog3d", dog), ("human3d", hum), ("interaction", inter))}
    sets["all3d"] = pd.concat([sets["dog3d"], sets["human3d"], sets["interaction"]], axis=1)
    return sets


def window_features(ts: pd.DataFrame, tau: float) -> dict:
    """時系列の最初の tau 秒を要約する（試行時間に関係する量は作らない）."""
    w = ts[ts["t_sec"] < tau]
    out: dict[str, float] = {}

    def q(v: pd.Series, name: str) -> None:
        v = v.dropna()
        for stat, val in (("median", v.median()), ("q90", v.quantile(0.9)), ("iqr", v.quantile(0.75) - v.quantile(0.25))):
            out[f"{name}__{stat}"] = float(val) if len(v) else np.nan

    x = w["dog_x_px"].dropna()
    if len(x):
        dx = (x - x.iloc[0]).abs()
        out["dog_lateral_from_start__max"] = float(dx.max())
        out["dog_lateral_from_start__iqr"] = float(dx.quantile(0.75) - dx.quantile(0.25))
    q(w["dog_vx_px"].abs(), "dog_lateral_speed")
    for c in ("dog_loco_speed", "dog_limb_speed", "par_loco_speed", "par_limb_speed", "dist_dog_par",
              "dog_toward_par", "par_toward_dog", "dog_gaze_angle_par"):
        q(w[c], c)
    d = w["dist_dog_par"].dropna()
    out["near_par_ratio"] = float((d < 2.0).mean()) if len(d) else np.nan
    g = w["dog_gaze_angle_par"].dropna()
    out["dog_gaze_par_ratio"] = float((g < 30).mean()) if len(g) else np.nan
    return out


def window_feature_sets(trials: pd.DataFrame) -> dict[str, pd.DataFrame]:
    sets = {}
    for tau in TAUS:
        rows = []
        for r in trials.itertuples():
            p = OUT / "interaction_timeseries" / f"{r.session}_{r.phase}.parquet"
            rows.append(window_features(pd.read_parquet(p), tau) if p.exists() else {})
        sets[f"window{tau}"] = pd.DataFrame(rows)
    return sets


# ------------------------------------------------------------
# 判定
# ------------------------------------------------------------
def make_model(kind: str, n_feat: int, seed: int):
    k = min(K_BEST, n_feat)
    if kind == "lr":
        return make_pipeline(SimpleImputer(strategy="median"), VarianceThreshold(1e-12), StandardScaler(),
                             SelectKBest(f_classif, k=k),
                             LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced"))
    return make_pipeline(SimpleImputer(strategy="median"), VarianceThreshold(1e-12), SelectKBest(f_classif, k=k),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                                random_state=seed, n_jobs=-1))


def usable(X: pd.DataFrame) -> pd.DataFrame:
    """欠損が半分以上の列と, 値が 1 種類しかない列を除く."""
    X = X.loc[:, X.notna().mean() >= 0.5]
    return X.loc[:, X.nunique(dropna=True) > 1]


def cv_eval(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, kind: str, n_rep: int, keep_selected=False):
    aucs, bas, prob_sum, picked = [], [], np.zeros(len(y)), []
    for rep in range(n_rep):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=rep)
        prob = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            clf = make_model(kind, X.shape[1], rep).fit(X.iloc[tr], y[tr])
            prob[te] = clf.predict_proba(X.iloc[te])[:, 1]
            if keep_selected:
                cols = X.columns[clf.named_steps["variancethreshold"].get_support()]
                picked += list(cols[clf.named_steps["selectkbest"].get_support()])
        aucs.append(roc_auc_score(y, prob))
        bas.append(balanced_accuracy_score(y, (prob >= 0.5).astype(int)))
        prob_sum += prob
    return np.array(aucs), np.array(bas), prob_sum / n_rep, picked


def perm_test(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, observed: float, n: int) -> float:
    rng = np.random.default_rng(0)
    null = []
    for _ in range(n):
        yp = rng.permutation(y)
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=int(rng.integers(1e9)))
        prob = np.zeros(len(y))
        for tr, te in cv.split(X, yp, groups):
            prob[te] = make_model("lr", X.shape[1], 0).fit(X.iloc[tr], yp[tr]).predict_proba(X.iloc[te])[:, 1]
        null.append(roc_auc_score(yp, prob))
    return float((1 + np.sum(np.array(null) >= observed)) / (n + 1))


def duration_auc(trials: pd.DataFrame) -> dict[str, float]:
    """試行長だけで判定した AUC（短いほど成功）. 試行が終わって初めて分かる量なので基準線として使う."""
    out = {}
    for ph, members in PHASES.items():
        t = trials[trials["phase"].isin(members)]
        out[ph] = float(roc_auc_score(t["result"].astype(int), -t["duration"]))
    return out


def plot(res: pd.DataFrame, fig_dir: Path, base: dict[str, float]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for path in ["/mnt/c/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/YuGothM.ttc"]:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    else:
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
    surface, ink, muted, grid = "#EFEFEF", "#404040", "#6E6E6E", "#D6D6D6"
    plt.rcParams.update({"figure.facecolor": surface, "axes.facecolor": surface, "savefig.facecolor": surface,
                         "axes.spines.top": False, "axes.spines.right": False, "text.color": ink,
                         "axes.edgecolor": muted, "xtick.color": muted, "ytick.color": muted, "pdf.fonttype": 42})
    sets = list(SET_LABELS)
    phases = [("PHASE1", "試行 1（対照）", muted), ("PHASE2,3", "試行 2・3", "#2a78d6"), ("all", "全試行", "#9ec5f4")]
    fig, ax = plt.subplots(figsize=(6.4, 2.75))
    width = 0.26
    d = res[res.model == "lr"].set_index(["set", "phase"])
    for j, (ph, lab, col) in enumerate(phases):
        xs = np.arange(len(sets)) + (j - 1) * width
        ys = [d.loc[(s, ph), "auc_mean"] for s in sets]
        es = [d.loc[(s, ph), "auc_sd"] for s in sets]
        ax.bar(xs, ys, width=width * 0.92, color=col, label=lab, yerr=es, error_kw={"lw": 0.8, "ecolor": ink})
        ax.axhline(base[ph], color=col, lw=1.1, ls=(0, (1, 1.2)))
    ax.plot([], [], color=ink, lw=1.1, ls=(0, (1, 1.2)), label="試行長だけで判定（同じ色の試行）")
    ax.axhline(0.5, color=ink, lw=0.8, ls=(0, (3, 2)), label="チャンス（0.5）")
    ax.set_xticks(range(len(sets)), [SET_LABELS[s] for s in sets], fontsize=7.5)
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("ROC-AUC（犬単位の交差検証）", fontsize=7.5)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(True, axis="y", color=grid, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=6.6,
              handlelength=1.6, columnspacing=1.0)
    ax.axvline(3.5, color=grid, lw=1.0)
    ax.text(1.5, 0.965, "試行全体の要約（試行が終わって分かる）", ha="center", fontsize=7.2, color=muted)
    ax.text(4.5, 0.965, "開始直後の固定窓", ha="center", fontsize=7.2, color=muted)
    fig.tight_layout(pad=0.3)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_ml3d.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "ml_3d")
    ap.add_argument("--fig", type=Path, default=None)
    ap.add_argument("--rep", type=int, default=20, help="交差検証の反復回数")
    ap.add_argument("--perm", type=int, default=200, help="並べ替え検定の回数")
    ap.add_argument("--plot-only", action="store_true", help="results.csv から図だけ作り直す（基準線は info.json に足す）")
    args = ap.parse_args()
    if args.plot_only and args.fig is None:
        ap.error("--plot-only には --fig が要ります")
    args.out.mkdir(parents=True, exist_ok=True)

    trials = trial_table()
    if args.plot_only:
        info = json.loads((args.out / "info.json").read_text(encoding="utf-8"))
        info["duration_auc"] = duration_auc(trials)
        (args.out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        plot(pd.read_csv(args.out / "results.csv"), args.fig, info["duration_auc"])
        return
    sets = {**trial_feature_sets(trials, args.out), **window_feature_sets(trials)}
    rows, selected = [], []
    info = {"k_best": K_BEST, "n_rep": args.rep, "n_perm": args.perm, "perm_p": {}, "duration_auc": duration_auc(trials)}
    for ph, members in PHASES.items():
        mask = trials["phase"].isin(members).to_numpy()
        y = trials.loc[mask, "result"].astype(int).to_numpy()
        groups = trials.loc[mask, "dog"].to_numpy()
        dur = trials.loc[mask, "duration"].to_numpy(dtype=float)
        for name, X in sets.items():
            Xm = usable(X.loc[mask].reset_index(drop=True))
            for kind in ("lr", "rf"):
                main_cfg = ph == "PHASE2,3" and name == "all3d" and kind == "lr"
                aucs, bas, prob, picked = cv_eval(Xm, y, groups, kind, args.rep, keep_selected=main_cfg)
                selected += picked
                rho = stats.spearmanr(prob, dur, nan_policy="omit").statistic
                rows.append(dict(set=name, label=SET_LABELS[name], phase=ph, model=kind, n=len(y), n_success=int(y.sum()),
                                 n_features=Xm.shape[1], auc_mean=aucs.mean(), auc_sd=aucs.std(),
                                 ba_mean=np.nanmean(bas), ba_sd=np.nanstd(bas), rho_prob_duration=rho))
                print(rows[-1], flush=True)
                if name == "all3d" and kind == "lr" and args.perm > 0:
                    info["perm_p"][ph] = perm_test(Xm, y, groups, aucs.mean(), args.perm)
                    print("perm", ph, info["perm_p"][ph], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "results.csv", index=False)
    pd.Series(selected).value_counts().head(30).rename_axis("feature").reset_index(name="count").to_csv(
        args.out / "selected.csv", index=False)
    (args.out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.fig:
        plot(res, args.fig, info["duration_auc"])
    print("saved", args.out)


if __name__ == "__main__":
    main()
