# -*- coding: utf-8 -*-
"""CRONOS 機械学習パイプライン: 犬の迂回課題の成否判定と, 横移動の頑健性の検証です。

修論 第 4 章「成否判定モデル」と第 6 章「成否判定」「頑健性の追加検証」の数値と図は,
すべてこのスクリプトから作ります。

背景
----
試行全体を要約した特徴量は試行長と交絡します（失敗した試行は約 1.5 倍長いためです）。
そこで, 試行が終わる前に分かる情報だけで成否を当てられるかを確かめます。

処理の流れ
----------
1. 試行表: movella_dot.xlsx の 192 試行（session, phase, result, 試行長）に,
   SESSION.xlsx の犬の名前を付けます（犬単位の交差検証に使います）。
2. 固定窓の特徴量: 壁カメラの ViTPose の生の骨格（*_dog_pose_vitpose_huge.npy）から,
   開始後 τ 秒（5/10/15/20 s）の 17 関節について次の 3 つを作ります（51 特徴量）。
     |x(t) - x(最初の検出)| の iqr と max, x 座標の iqr
   定義は feature_extractor_vitpose_dog.py の movement_from_initial_x と同じです。
   τ は最短の試行（23.9 s）より短いので, 窓に試行の終わり（成否）は入りません。
3. 検証: 同じ定義で試行全体の値を計算し, 抽出器の出力（dog_vitpose_features.xlsx）と照合します。
4. 判定: 犬単位の StratifiedGroupKFold（5 分割 × 20 反復）で ROC-AUC と balanced accuracy を求めます。
   特徴量セットは, 試行長のみ（基準線）/ 固定窓 / 試行全体の横移動 / 解釈しやすい特徴量（INTERPRETABLE）です。
   解釈しやすい特徴量は, 意味がはっきりした 17 個の強度量・率（平均・分位点・割合・1 分あたりの回数）だけを
   人が選んだものです。犬の動き / 生理 / 犬 × 人の信号の相関 / 全部 / 全部 + 試行長 の 5 通りで比べます。
   ヒトの 3D 骨格（RTMW3D）は全試行がそろっていないので使いません（2026-10 時点）。
   固定窓 20 s のロジスティック回帰は, ラベルの並べ替え検定（既定 1000 回）にかけます。
5. 特徴量ごとの表: 解釈しやすい特徴量それぞれの成功・失敗の中央値, 単独 AUC, 試行長との順位相関,
   試行長を統制した偏相関（BH 補正）と, 全部を入れたロジスティック回帰の標準化係数を出します。
6. 頑健性: 試行全体の横移動幅について, 犬をクラスタにした GEE ロジスティック回帰（試行長を共変量）と,
   犬単位ブートストラップ（2000 回）による偏順位相関の 95% 信頼区間を求めます。
7. 時刻: 開始後 τ 秒（5〜60 s）の窓での左後足の横移動の最大値の単独 AUC（試行長 > τ の試行のみ）を求めます。

入力
----
dev/cronos/data/output/{movella_dot,dog_vitpose_features,3d_dog,edf,empatica,crossmodal}.xlsx
<raw>/SESSION.xlsx, <raw>/CRONOS_SESSION/<S>/<PHASE>/output/*camera_am_synced*_dog_pose_vitpose_huge.npy

出力
----
<out>/ml_results.csv, interpretable.csv, robustness.csv, onset_auc.csv, info.json
<fig>/fig_ml_window.pdf, fig_ml_roc.pdf（--fig を指定したときだけ）

実行例（CPU のみで約 20 分です）
------
    python3 dev/cronos/scripts/ml.py --out /tmp/ml --fig dev/latex_master_thesis/figures
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parents[1] / "data" / "output"
RAW_DEFAULT = Path("/mnt/c/cronos_data_edit")

# ViTPose（APT-36K）の 17 関節です。feature_extractor_vitpose_dog.py の DOG_KEYPOINTS と同じ順です。
JOINTS = ["left_eye", "right_eye", "nose", "neck", "root_of_tail", "left_shoulder", "left_elbow",
          "left_front_paw", "right_shoulder", "right_elbow", "right_front_paw", "left_hip", "left_knee",
          "left_back_paw", "right_hip", "right_knee", "right_back_paw"]
TAUS = [5, 10, 15, 20]
ONSET_TAUS = [5, 10, 15, 20, 30, 40, 50, 60]
N_REP = 20
N_SPLITS = 5  # 犬単位の交差検証の分割数
# 解釈しやすい特徴量です: (ファイル, シート, 列, 日本語名, 系統)。
# 活動区間の数（1 分あたり）は, 元の回数と試行長の列を抽出器の出力から消したので外しました（2026-10-11）。
INTERPRETABLE = [
    ("dog_vitpose_features.xlsx", "camera", "dog_vitpose__left_back_paw__movement_from_initial_x__iqr", "左後足の横移動幅", "犬の動き"),
    ("dog_vitpose_features.xlsx", "camera", "dog_vitpose__root_of_tail__movement_from_initial_x__iqr", "尾の付け根の横移動幅", "犬の動き"),
    ("dog_vitpose_features.xlsx", "camera", "dog_vitpose__body_center__speed__mean", "体中心の速さ（平均）", "犬の動き"),
    ("3d_dog.xlsx", "camera", "dog3d__loc3d__lateral_bl__iqr", "横位置の散らばり（首–尾長単位）", "犬の動き"),
    ("movella_dot.xlsx", "movella_dot", "movella__acc_magnitude__mean", "加速度の大きさ（平均）", "犬の動き"),
    ("movella_dot.xlsx", "movella_dot", "movella__acc_magnitude__q95", "加速度の大きさ（95%点）", "犬の動き"),
    ("movella_dot.xlsx", "movella_dot", "movella__acc_magnitude_power_3_8hz", "3〜8 Hz 帯のパワー", "犬の動き"),
    ("movella_dot.xlsx", "movella_dot", "movella__stationary_ratio", "静止している割合", "犬の動き"),
    ("edf.xlsx", "dog_heart_edf", "edf_ecg_hr_bpm__mean", "犬の心拍数（平均）", "生理"),
    ("edf.xlsx", "dog_heart_edf", "edf_ecg_hrv__rmssd_ms", "犬の RMSSD", "生理"),
    ("edf.xlsx", "dog_heart_edf", "edf_ecg_hrv__sdnn_ms", "犬の SDNN", "生理"),
    ("empatica.xlsx", "empatica", "human_hr_bpm__mean", "人の心拍数（平均）", "生理"),
    ("empatica.xlsx", "empatica", "human_eda_tonic_scl__mean", "人の皮膚コンダクタンス水準", "生理"),
    ("empatica.xlsx", "empatica", "human_eda_scr__rate_per_min", "人の SCR（1 分あたり）", "生理"),
    ("empatica.xlsx", "empatica", "human_temp__mean", "人の皮膚温（平均）", "生理"),
    ("crossmodal.xlsx", "crossmodal", "crossmodal_dog_hr__human_hr__pearson_r", "犬と人の心拍の相関", "犬 × 人の信号の相関"),
    ("crossmodal.xlsx", "crossmodal", "crossmodal_edf_acc__empatica_acc__pearson_r", "犬と人の加速度の相関", "犬 × 人の信号の相関"),
]
ROBUST_FEATURES = ["left_back_paw__move_x__iqr", "left_knee__move_x__iqr", "root_of_tail__move_x__iqr"]

# 図の配色です（dev/ai_beamer_pptx/scripts/make_result_figures.py と同じ値にしています）。
SURFACE, INK, MUTED, GRID = "#EFEFEF", "#404040", "#6E6E6E", "#D6D6D6"
SUCCESS, FAILURE = "#2a78d6", "#eb6834"


# ------------------------------------------------------------
# データ
# ------------------------------------------------------------
def trial_table(raw: Path) -> pd.DataFrame:
    """192 試行の (session, phase, result, duration, dog) 表を返します。"""
    # 試行長と成否は SESSION.xlsx（2026-10-10: 特徴量の表から試行長の列を消したため）
    from time_features import session_durations
    m = session_durations(str(raw / "SESSION.xlsx"))
    s = pd.read_excel(raw / "SESSION.xlsx").drop_duplicates("SESSION_ID")[["SESSION_ID", "DOG_NAME"]]
    m = m.merge(s.rename(columns={"SESSION_ID": "session", "DOG_NAME": "dog"}), on="session", how="left")
    m["dog"] = m["dog"].str.upper()
    return m.reset_index(drop=True)


def load_pose(raw: Path, session: str, phase: str) -> np.ndarray | None:
    """壁カメラの ViTPose の x 座標 (frames, 17) を返します。未検出（x = y = 0）は NaN にします。"""
    hits = glob.glob(str(raw / "CRONOS_SESSION" / session / phase / "output"
                         / "*camera_am_synced*_dog_pose_vitpose_huge.npy"))
    hits = [h for h in hits if "web_camera" not in h]
    if not hits:
        return None
    a = np.load(hits[0]).astype(np.float64)
    x, y = a[..., 0], a[..., 1]
    bad = ((x == 0) & (y == 0)) | ~np.isfinite(x) | ~np.isfinite(y)
    x[bad] = np.nan
    return x


def iqr(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(np.subtract(*np.percentile(v, [75, 25]))) if len(v) >= 2 else np.nan


def window_features(x: np.ndarray) -> dict:
    """窓内の 51 特徴量です。最初に検出された位置からの |dx| を使います（抽出器と同じ定義です）。"""
    f = {}
    for j, name in enumerate(JOINTS):
        xj = x[:, j]
        ok = np.flatnonzero(np.isfinite(xj))
        mv = np.abs(xj - xj[ok[0]]) if len(ok) else np.array([np.nan])
        f[f"{name}__move_x__iqr"] = iqr(mv)
        f[f"{name}__move_x__max"] = float(np.nanmax(mv)) if np.isfinite(mv).any() else np.nan
        f[f"{name}__x__iqr"] = iqr(xj)
    return f


def load_all_poses(raw: Path, trials: pd.DataFrame) -> dict[int, tuple[np.ndarray, float]]:
    """試行番号 → (x 座標, fps)。切り出し済みの区間なので fps = フレーム数 / 試行長 です。"""
    poses = {}
    for i, r in trials.iterrows():
        x = load_pose(raw, r.session, r.phase)
        if x is not None:
            poses[i] = (x, len(x) / r.duration)
    return poses


def pose_feature_sets(trials: pd.DataFrame, poses: dict) -> dict:
    """固定窓（TAUS）と試行全体（"full"）の特徴量表です。骨格の無い試行は空行（NaN）になります。"""
    sets = {}
    for key in TAUS + ["full"]:
        rows = []
        for i in range(len(trials)):
            if i not in poses:
                rows.append({})
                continue
            x, fps = poses[i]
            rows.append(window_features(x if key == "full" else x[: int(round(key * fps))]))
        sets[key] = pd.DataFrame(rows)
    return sets


def interpretable_features(trials: pd.DataFrame) -> pd.DataFrame:
    """INTERPRETABLE の 17 列を試行表の順に並べて返します。列名は日本語名です。"""
    out = pd.DataFrame(index=trials.index)
    books: dict[tuple[str, str], pd.DataFrame] = {}
    for fn, sh, col, label, _ in INTERPRETABLE:
        if (fn, sh) not in books:
            book = pd.ExcelFile(OUT / fn)
            d = book.parse(sh if sh in book.sheet_names else book.sheet_names[0])
            d = d.rename(columns={c: str(c).lower() for c in d.columns if str(c).lower() in ("session", "phase")})
            books[(fn, sh)] = trials[["session", "phase"]].merge(
                d.drop_duplicates(["session", "phase"]), on=["session", "phase"], how="left")
        d = books[(fn, sh)]
        out[label] = d[col].to_numpy()
    return out


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg 法の q 値です。"""
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def partial_test(f: np.ndarray, y: np.ndarray, d: np.ndarray) -> tuple[float, float]:
    """偏順位相関 r と, 自由度 n - 3 の t 検定の p 値です。"""
    r = partial_r(f, y, d)
    n = int((np.isfinite(f) & np.isfinite(d)).sum())
    t = r * np.sqrt((n - 3) / max(1e-12, 1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), n - 3))


def interpretable_table(trials: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """解釈しやすい特徴量ごとの表です（全試行）。係数は全部を入れたロジスティック回帰を全試行で学習した値です。"""
    y, dur = trials.result.to_numpy(), trials.duration.to_numpy()
    clf = make_model("lr").fit(X, y)
    coef = clf.steps[-1][1].coef_[0]
    rows = []
    for k, (_, _, _, label, family) in enumerate(INTERPRETABLE):
        f = X[label].to_numpy()
        ok = np.isfinite(f)
        r, p = partial_test(f, y, dur)
        rows.append(dict(feature=label, family=family, n=int(ok.sum()),
                         median_success=float(np.nanmedian(f[y == 1])), median_failure=float(np.nanmedian(f[y == 0])),
                         auc=roc_auc_score(y[ok], f[ok]),
                         rho_duration=float(stats.spearmanr(f[ok], dur[ok]).statistic),
                         partial_r=r, partial_p=p, lr_coef=float(coef[k])))
    tab = pd.DataFrame(rows)
    tab["partial_q"] = bh(tab.partial_p.to_numpy())
    return tab


# ------------------------------------------------------------
# 判定
# ------------------------------------------------------------
def make_model(kind: str, seed: int = 0):
    """lr: 標準化 + L2 ロジスティック回帰 / rf: ランダムフォレスト。欠損は学習データの中央値で埋めます。"""
    if kind == "lr":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced"))
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                                random_state=seed, n_jobs=-1))


def cv_eval(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, kind: str):
    """犬単位の層別 5 分割を N_REP 回繰り返し, 各回の AUC・BA と, 予測確率の平均を返します。"""
    aucs, bas, prob_sum = [], [], np.zeros(len(y))
    for rep in range(N_REP):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=rep)
        prob = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            clf = make_model(kind, rep).fit(X.iloc[tr], y[tr])
            prob[te] = clf.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y, prob))
        bas.append(balanced_accuracy_score(y, (prob >= 0.5).astype(int)))
        prob_sum += prob
    return np.array(aucs), np.array(bas), prob_sum / N_REP


def perm_test(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, observed: float, n: int) -> float:
    """ラベルを並べ替えて同じ交差検証（1 回）の AUC を作り, observed 以上になる割合を p 値とします。"""
    rng = np.random.default_rng(0)
    null = []
    for _ in range(n):
        yp = rng.permutation(y)
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=int(rng.integers(1e9)))
        prob = np.zeros(len(y))
        for tr, te in cv.split(X, yp, groups):
            prob[te] = make_model("lr").fit(X.iloc[tr], yp[tr]).predict_proba(X.iloc[te])[:, 1]
        null.append(roc_auc_score(yp, prob))
    return float((np.sum(np.array(null) >= observed) + 1) / (n + 1))


def run_classification(trials: pd.DataFrame, sets: dict):
    """全特徴量セット × 分類器 × 範囲（全試行 / 試行 1）の結果表と, ROC 用の予測確率を返します。"""
    y, groups = trials.result.to_numpy(), trials.dog.to_numpy()
    rows, probs = [], {}
    for name, X in sets.items():
        for kind in (["lr"] if name.startswith("試行長") else ["lr", "rf"]):
            for scope, mask in [("全試行", np.ones(len(y), bool)), ("試行 1", (trials.phase == "PHASE1").to_numpy())]:
                if name.startswith("試行長"):
                    # 基準線は学習を伴わない「短いほど成功」という判定です。
                    prob = X["duration"].to_numpy()[mask]
                    aucs, bas = np.array([roc_auc_score(y[mask], prob)]), np.array([np.nan])
                else:
                    aucs, bas, prob = cv_eval(X[mask].reset_index(drop=True), y[mask], groups[mask], kind)
                rows.append(dict(set=name, model=kind, scope=scope, auc=aucs.mean(), auc_sd=aucs.std(),
                                 ba=np.nanmean(bas) if np.isfinite(bas).any() else np.nan,
                                 ba_sd=np.nanstd(bas) if np.isfinite(bas).any() else np.nan))
                probs[(name, kind, scope)] = prob
                print(rows[-1], flush=True)
    return pd.DataFrame(rows), probs


# ------------------------------------------------------------
# 頑健性・時刻
# ------------------------------------------------------------
def partial_r(f: np.ndarray, y: np.ndarray, d: np.ndarray) -> float:
    """特徴量（順位）と成否（二値）の両方を試行長の順位で残差化した偏相関です。"""
    ok = np.isfinite(f) & np.isfinite(d)
    f, y, d = f[ok], y[ok].astype(float), d[ok]
    rf, rd = stats.rankdata(f), stats.rankdata(d)
    ef = rf - np.polyval(np.polyfit(rd, rf, 1), rd)
    ey = y - np.polyval(np.polyfit(rd, y, 1), rd)
    return float(np.corrcoef(ef, ey)[0, 1])


def robustness(trials: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """犬クラスタの GEE（試行長を共変量）と, 犬単位ブートストラップの偏相関 95% CI です。"""
    import statsmodels.api as sm

    y, dur, dogs = trials.result.to_numpy(), trials.duration.to_numpy(), trials.dog.to_numpy()
    rows = []
    for feat in ROBUST_FEATURES:
        f = full[feat].to_numpy()
        ok = np.isfinite(f)

        def z(v):
            return (v - np.nanmean(v)) / np.nanstd(v)

        Xg = sm.add_constant(np.column_stack([z(f[ok]), z(dur[ok])]))
        gee = sm.GEE(y[ok], Xg, groups=dogs[ok], family=sm.families.Binomial(),
                     cov_struct=sm.cov_struct.Exchangeable()).fit()
        rng = np.random.default_rng(1)
        uniq = trials.dog.unique()
        boots = []
        for _ in range(2000):
            idx = np.concatenate([np.flatnonzero(dogs == g) for g in rng.choice(uniq, len(uniq), replace=True)])
            boots.append(partial_r(f[idx], y[idx], dur[idx]))
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        ci = gee.conf_int()
        rows.append(dict(feature=feat, gee_or=float(np.exp(gee.params[1])), gee_p=float(gee.pvalues[1]),
                         gee_or_lo=float(np.exp(ci[1][0])), gee_or_hi=float(np.exp(ci[1][1])),
                         dur_or=float(np.exp(gee.params[2])), dur_p=float(gee.pvalues[2]),
                         partial_r=partial_r(f, y, dur), boot_lo=lo, boot_hi=hi))
    return pd.DataFrame(rows)


def onset(trials: pd.DataFrame, poses: dict) -> pd.DataFrame:
    """開始後 τ 秒の左後足の横移動の最大値の単独 AUC です。窓が試行の終わりを含まない試行だけを使います。"""
    rows = []
    for tau in ONSET_TAUS:
        for scope in ["all", "PHASE1"]:
            idx = [i for i in poses if trials.duration[i] > tau and (scope == "all" or trials.phase[i] == scope)]
            v = np.array([window_features(poses[i][0][: int(round(tau * poses[i][1]))])["left_back_paw__move_x__max"]
                          for i in idx])
            yy = trials.result.to_numpy()[idx]
            ok = np.isfinite(v)
            rows.append(dict(tau=tau, scope=scope, n=int(ok.sum()), n_success=int(yy[ok].sum()),
                             auc=roc_auc_score(yy[ok], v[ok])))
    return pd.DataFrame(rows)


# ------------------------------------------------------------
# 図
# ------------------------------------------------------------
def setup_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for path in ["/mnt/c/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/YuGothM.ttc"]:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            break
    else:
        name = "Noto Sans CJK JP"
    plt.rcParams.update({
        "font.family": name, "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42,
    })
    return plt


def plot_window(res: pd.DataFrame, fig_dir: Path) -> None:
    """窓の長さ τ と犬単位 CV の ROC-AUC の図です。"""
    plt = setup_plot()
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for kind, ls, lab in [("lr", "-", "ロジスティック回帰"), ("rf", "--", "ランダムフォレスト")]:
        for scope, col in [("全試行", SUCCESS), ("試行 1", FAILURE)]:
            r = res[(res.model == kind) & (res.scope == scope) & res.set.str.startswith("固定窓")]
            ax.errorbar(TAUS, r.auc, yerr=r.auc_sd, color=col, ls=ls, marker="o", ms=4, capsize=2,
                        label=f"{lab}（{scope}）")
    for scope, col in [("全試行", SUCCESS), ("試行 1", FAILURE)]:
        b = res[(res.set == "試行長のみ（基準線）") & (res.scope == scope)].auc.iloc[0]
        ax.axhline(b, color=col, lw=0.8, ls=":")
        ax.text(20.4, b + 0.012, f"試行長のみ {b:.2f}", color=col, fontsize=7, va="bottom")
    ax.axhline(0.5, color=MUTED, lw=0.8)
    ax.set_xlabel("開始後の窓の長さ τ（秒）")
    ax.set_ylabel("ROC-AUC（犬単位 CV）")
    ax.set_xticks(TAUS)
    ax.set_xlim(4, 24)
    ax.set_ylim(0.3, 1.0)
    ax.grid(color=GRID, lw=0.5)
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.70), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_ml_window.pdf")


def plot_roc(res: pd.DataFrame, probs: dict, y: np.ndarray, fig_dir: Path) -> None:
    """全試行・ロジスティック回帰の ROC 曲線（20 反復の予測確率の平均）です。"""
    plt = setup_plot()
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for name, col in [("試行長のみ（基準線）", MUTED), ("固定窓 20 秒", SUCCESS), ("試行全体の横移動", INK),
                      ("解釈しやすい特徴量（全部）", FAILURE)]:
        fpr, tpr, _ = roc_curve(y, probs[(name, "lr", "全試行")])
        a = res[(res.set == name) & (res.model == "lr") & (res.scope == "全試行")].auc.iloc[0]
        ax.plot(fpr, tpr, color=col, lw=1.4, label=f"{name}（{a:.2f}）")
    ax.plot([0, 1], [0, 1], color=GRID, lw=0.8)
    ax.set_xlabel("偽陽性率")
    ax.set_ylabel("真陽性率")
    ax.legend(fontsize=6.5, loc="lower right", frameon=False)
    ax.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_ml_roc.pdf")


# ------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="CSV と info.json の出力先")
    ap.add_argument("--fig", type=Path, default=None, help="図の出力先（省略すると図は作りません）")
    ap.add_argument("--raw", type=Path, default=RAW_DEFAULT, help="生データ（cronos_data_edit）の場所")
    ap.add_argument("--perm", type=int, default=1000, help="並べ替え検定の回数")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    trials = trial_table(args.raw)
    y, groups = trials.result.to_numpy(), trials.dog.to_numpy()
    poses = load_all_poses(args.raw, trials)
    pose = pose_feature_sets(trials, poses)
    fps = [p[1] for p in poses.values()]
    info = {"n_trials": len(trials), "n_dogs": int(trials.dog.nunique()), "pose_available": len(poses),
            "fps_median": float(np.median(fps)), "fps_min": float(np.min(fps)), "fps_max": float(np.max(fps)),
            "min_duration": float(trials.duration.min())}

    # 検証: 抽出器の出力との一致
    ref = pd.read_excel(OUT / "dog_vitpose_features.xlsx", sheet_name="camera")
    ref = ref.rename(columns={c: c.lower() for c in ref.columns if c.lower() in ("session", "phase")})
    col = "dog_vitpose__left_back_paw__movement_from_initial_x__iqr"
    chk = trials[["session", "phase"]].assign(mine=pose["full"]["left_back_paw__move_x__iqr"].values)
    chk = chk.merge(ref[["session", "phase", col]], on=["session", "phase"], how="left").dropna()
    info.update(validation_n=len(chk), validation_spearman=float(stats.spearmanr(chk.mine, chk[col]).statistic),
                validation_max_abs_diff=float(np.max(np.abs(chk.mine - chk[col]))))

    # 判定
    sets = {"試行長のみ（基準線）": pd.DataFrame({"duration": -trials.duration})}
    for t in TAUS:
        sets[f"固定窓 {t} 秒"] = pose[t]
    sets["試行全体の横移動"] = pose["full"]
    interp = interpretable_features(trials)
    fam = {label: family for _, _, _, label, family in INTERPRETABLE}
    for family in ["犬の動き", "生理", "犬 × 人の信号の相関"]:
        sets[f"解釈しやすい特徴量（{family}）"] = interp[[c for c in interp.columns if fam[c] == family]]
    sets["解釈しやすい特徴量（全部）"] = interp
    sets["解釈しやすい特徴量（全部）＋ 試行長"] = interp.assign(試行長=trials.duration.to_numpy())
    res, probs = run_classification(trials, sets)
    res.to_csv(args.out / "ml_results.csv", index=False)
    obs = res.query("set == '固定窓 20 秒' and model == 'lr' and scope == '全試行'").auc.iloc[0]
    info["perm_p_tau20"] = perm_test(pose[20], y, groups, obs, args.perm)
    info["rho_dur_tau20_leftbackpaw"] = float(stats.spearmanr(pose[20]["left_back_paw__move_x__iqr"],
                                                              trials.duration, nan_policy="omit").statistic)

    # 特徴量ごとの表・頑健性・時刻
    tab = interpretable_table(trials, interp)
    tab.to_csv(args.out / "interpretable.csv", index=False)
    rob = robustness(trials, pose["full"])
    rob.to_csv(args.out / "robustness.csv", index=False)
    ons = onset(trials, poses)
    ons.to_csv(args.out / "onset_auc.csv", index=False)

    (args.out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(json.dumps(info, ensure_ascii=False, indent=2))
    print(tab.round(3).to_string(), rob.to_string(), ons.round(3).to_string(), sep="\n\n")

    if args.fig is not None:
        plot_window(res, args.fig)
        plot_roc(res, probs, y, args.fig)


if __name__ == "__main__":
    main()
