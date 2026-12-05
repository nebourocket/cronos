# -*- coding: utf-8 -*-
"""筆者が動画を見て付けたアノテーションを，センサーから作った信号だけでどこまで再現できるかを調べます (cronos#5)。

ユーザー依頼 (2026-11-26)「私が目視でアノテーションしたものを，単モダリティやクロスモダリティのセンサーデータのみで
どれだけ近づけられるか，どれだけ accuracy があるか」。

対象
  アノテーションを付けた 36 セッション × 試行 1・2・3 (108 試行)．
単位
  1 秒の窓 (試行の始まりから 1 秒ずつ)．窓の中でラベルの区間が半分以上を占めれば正解 = 1。
  ラベルは ml_annotation.LABELS と UNIONS (犬が参加者を見る・V 字の端を見る・鼻を地面につける・鳴く，
  参加者が犬に話しかける・声 (すべて)・餌を見せる)。
入力 (センサーだけ．アノテーションは使わない)
  cronos/data/output/interaction_frames/<session>_<phase>.parquet (動画の 1 フレームずつ．骨格・音声・IMU・生体)。
  窓の中心の前後 1 秒 (計 2 秒) のフレームの平均・標準偏差・最小・最大を特徴量にする。
  K-Means の状態の列 (km_*) は，状態ごとにいた割合にする。
センサーの組
  単モダリティ (1 つの機器): 犬の姿勢 (カメラ)・参加者の姿勢 (カメラ)・部屋の音 (カメラのマイク)・参加者の声
  (ピンマイク)・犬の IMU・生体 (犬の心拍・参加者の EDA と心拍)。
  カメラの 3D 骨格そのもの (関節ごと): 犬の 26 関節 (首と尾の付け根の中点からの相対位置を体長で割る．
  関節ごとの速さ [体長/秒] も)・参加者 (PERSON_ID_SWITCH の track) の頭と体幹・腕・脚の 17 関節 (腰の中点からの
  相対位置を肩幅で割る．手首の肩からの高さと速さも)。窓の中心の前後 1 秒の平均と標準偏差 (速さは平均)。
  JSON はその試行で interaction_frames に使った視点 (interaction.xlsx の QC の view) の同じ動画のものを
  find_phase_files で探し，時刻 (t_sec) の最も近いフレームに合わせる (半フレーム以内)。JSON が無い試行は欠け。
  クロスモダリティ: 犬と参加者の骨格から作る距離・向き (犬×人)，と全部のセンサー。
検証
  犬ごとに分ける StratifiedGroupKFold (5 分割．同じ犬の窓は学習とテストの片方だけ)。
  モデルは HistGradientBoosting (欠けをそのまま扱える．class_weight = balanced)，判定は確率 0.5。
前半・後半
  放した時刻は FOOD_SEARCH_INITIATION の中点 (t0 + t1) / 2 (release_time.py．区間が短いため)。窓の中心が
  放す前なら前半，放した後なら後半。全体・前半・後半のそれぞれで，その窓だけで学習・テストする (同じ犬ごとの分割)。
  OMP のスレッドは 6 に抑える (24 コアで取り合って遅くなったため)。
指標
  正解率 (accuracy)・いつも「無し」と答えたときの正解率 (多数派の基準)・balanced accuracy・陽性の F1・AUC・
  Cohen の κ (偶然の一致を引いた一致度)。

出力 (cronos/data/others/annot_sensor/．git 管理外)
  windows.parquet   窓ごとの特徴量と正解
  results.csv       ラベル × センサーの組ごとの前半・後半
  放した時刻は FOOD_SEARCH_INITIATION の中点 (t0 + t1) / 2 (release_time.py．区間が短いため)。窓の中心が
  放す前なら前半，放した後なら後半。全体・前半・後半のそれぞれで，その窓だけで学習・テストする (同じ犬ごとの分割)。
  OMP のスレッドは 6 に抑える (24 コアで取り合って遅くなったため)。
指標
  importance.csv    全センサーのモデルで効いた特徴量 (並べ替え重要度，ラベルごとの上位)

実行例:
    ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/annot_from_sensor.py
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

# 24 コアで HistGradientBoosting のスレッドが取り合わないように，numpy・sklearn を読む前に抑える
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DEV = Path(os.environ.get("DEV_ROOT", str(Path.home() / "dev")))
sys.path.insert(0, str(DEV / "ai_beamer_pptx" / "scripts"))
sys.path.insert(0, str(HERE))

import feature_extractor_interaction as fx  # noqa: E402
from ml_annotation import LABELS, NAME_JA, UNIONS  # noqa: E402
from release_time import release_times  # noqa: E402

DATA = DEV / "cronos" / "data"
FRAMES = DATA / "output" / "interaction_frames"
EVENTS = DATA / "others" / "ml_annotation" / "events.csv"
OUT = DATA / "others" / "annot_sensor"
SESSION_ROOT = fx.first_existing("CRONOS_SESSION_ROOT", fx.SESSION_ROOT_CANDIDATES)
HALVES = ("全体", "前半", "後半")
MIN_CLASS = 10   # 区間の中で陽性・陰性がこれより少ないラベルは評価しない (分割が成り立たない)
WIN = 1.0        # 窓の長さ [秒]
CTX = 1.0        # 窓の中心の前後に見る長さ [秒]
SEED = 20261126

# 当てるラベル (短い名前)．数の少ない笑い (22 区間) は除く
TARGETS = ["gaze_person", "gaze_vend", "nose", "dog_voc", "talk", "human_voice", "present"]

# センサーの組: 名前 → (interaction_frames の列, 種類)
GROUPS = {
    "犬の姿勢（カメラ）": ["dog_visible", "dog_loco_speed", "dog_limb_speed", "dog_nose_height_bl", "dog_hip_paw_bl",
                    "dog_x_px", "dog_vx_px", "km_dog_pose"],
    "参加者の姿勢（カメラ）": ["par_visible", "par_loco_speed", "par_limb_speed", "par_knee_deg", "par_seated", "km_par_pose"],
    "部屋の音（カメラのマイク）": ["audio_rms_db", "speech_prob", "dog_vocal_prob", "km_room_audio"],
    "参加者の声（ピンマイク）": ["par_voice", "par_f0_st", "par_voice_db", "km_par_voice"],
    "犬の IMU": ["dog_acc", "dog_gyro", "km_dog_imu"],
    "生体（心拍・EDA）": ["dog_hr", "par_eda", "par_hr", "km_dog_hr", "km_par_physio"],
    "犬×人（骨格どうしの距離・向き）": ["dist_dog_par", "dist_dognose_hand_par", "dog_gaze_angle_par", "dog_toward_par",
                            "par_toward_dog", "km_dyad", "km_dyad_pose"],
}

# 3D 骨格の生の関節の列 (interaction_frames には無く，JSON から窓ごとに作る)。:mean と :sd (速さ・手首の速さは :mean だけ)
H_JOINTS = 17   # COCO-WholeBody の 0〜16 (鼻・目・耳・肩・肘・手首・腰・膝・足首)
DOG_REL = [f"dsk_{j}{a}" for j in range(fx.D_NUM_JOINTS) for a in "xyz"]
DOG_SPD = [f"dsk_v{j}" for j in range(fx.D_NUM_JOINTS)]
PAR_REL = [f"psk_{j}{a}" for j in range(H_JOINTS) for a in "xyz"]
PAR_WRIST = ["psk_whl", "psk_whr"]            # 手首の肩からの高さ (上が正，肩幅で割る)
PAR_WSPD = ["psk_wvl", "psk_wvr"]             # 手首の速さ [肩幅/秒]
SK_COLS = DOG_REL + DOG_SPD + PAR_REL + PAR_WRIST + PAR_WSPD
SK_MEAN_ONLY = set(DOG_SPD + PAR_WSPD)
GROUPS["犬の 3D 骨格（関節）"] = DOG_REL + DOG_SPD
GROUPS["参加者の 3D 骨格（関節）"] = PAR_REL + PAR_WRIST + PAR_WSPD
KIND = {k: "単モダリティ" for k in GROUPS}
KIND["犬×人（骨格どうしの距離・向き）"] = "クロスモダリティ"


def label_cover(ev: pd.DataFrame, name: str, starts: np.ndarray) -> np.ndarray:
    """窓 [s, s+WIN) のうちラベルの区間が占める割合。"""
    labs = [k for k, v in LABELS.items() if v in UNIONS.get(name, [name])]
    iv = ev[ev.label.isin(labs)][["t0", "t1"]].to_numpy(float)
    cov = np.zeros(len(starts))
    if len(iv) == 0:
        return cov
    # 重なった区間を 1 つにする (餌ありの注視と注視などが重ならないように)
    iv = iv[np.argsort(iv[:, 0])]
    merged = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    for a, b in merged:
        cov += np.clip(np.minimum(starts + WIN, b) - np.maximum(starts, a), 0, None)
    return cov / WIN


QC = pd.read_excel(DATA / "output" / "interaction.xlsx", sheet_name="QC").set_index(["session", "phase"])
SK_LOG: dict[tuple[str, str], dict] = {}   # 試行ごとの 3D 骨格の読み込み結果 (視点・JSON の有無・合ったフレームの割合)


def align_index(tj: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """フレームの時刻 t ごとに，JSON の時刻 tj の最も近いフレームの番号と，半フレーム以内かの真偽を返す。"""
    i = np.clip(np.searchsorted(tj, t), 1, len(tj) - 1)
    i = np.where(np.abs(tj[i - 1] - t) <= np.abs(tj[i] - t), i - 1, i)
    return i, np.abs(tj[i] - t) <= np.median(np.diff(t)) / 2


def skeleton_frames(sess: str, ph: str, f: pd.DataFrame) -> np.ndarray:
    """interaction_frames の 1 フレームごとに，3D 骨格の列 (SK_COLS) を作る。JSON が無ければ全部 NaN。"""
    t = f.t_sec.to_numpy(float)
    out = pd.DataFrame(np.nan, index=range(len(t)), columns=SK_COLS)
    log = SK_LOG[(sess, ph)] = {"view": QC.loc[(sess, ph), "view"], "dog_json": False, "par_json": False,
                                "dog_frac": 0.0, "par_frac": 0.0}
    pf = fx.find_phase_files(SESSION_ROOT / sess / ph, log["view"])
    dt = np.r_[np.nan, np.diff(t)]
    if pf.dog_json is not None:
        payload = fx.load_json(pf.dog_json)
        fr = payload.get("frames", []) if isinstance(payload, dict) else payload
        tj = np.array([float(x.get("timestamp_sec", np.nan)) for x in fr])
        xyz = np.full((len(fr), fx.D_NUM_JOINTS, 3), np.nan)
        for i, x in enumerate(fr):
            conf = np.asarray(x.get("keypoint_2d_confidence_raw", []), dtype=float)
            if not x.get("bbox_observed", False) or conf.size < fx.D_NUM_JOINTS:
                continue
            ok = conf >= fx.CFG.dog_conf_threshold
            xyz[i][ok] = fx.xyz_from_records(x.get("keypoints_3d_world"), fx.D_NUM_JOINTS)[ok]
        idx, valid = align_index(tj, t)
        k = np.where(valid[:, None, None], xyz[idx], np.nan)
        body = np.nanmedian(np.linalg.norm(k[:, fx.D_NECK] - k[:, fx.D_TAIL_BASE], axis=1))   # 体長 (首〜尾の付け根)
        mid = 0.5 * (k[:, fx.D_NECK] + k[:, fx.D_TAIL_BASE])
        out[DOG_REL] = ((k - mid[:, None]) / body).reshape(len(t), -1)
        out[DOG_SPD] = np.r_[np.full((1, fx.D_NUM_JOINTS), np.nan),
                            np.linalg.norm(np.diff(k, axis=0), axis=2)] / body / dt[:, None]
        log["dog_json"], log["dog_frac"] = True, float(np.isfinite(k[:, fx.D_NECK, 0]).mean())
    if pf.human_json is not None:
        h = fx.load_human_pose(pf, fx.CFG)
        if h is not None:
            idx, valid = align_index(h.t, t)
            ids = f.par_track_id.to_numpy(float)
            k = np.full((len(t), 133, 3), np.nan)
            for tid in fx.PARTICIPANT_TRACK_IDS:   # participant_human_track と同じ，フレームごとの track のつなぎ替え
                use = valid & (ids == tid)
                if tid in h.keypoints and use.any():
                    k[use] = h.keypoints[tid][1][idx[use]]
            hip = 0.5 * (k[:, fx.H_LHIP] + k[:, fx.H_RHIP])
            sh = 0.5 * (k[:, fx.H_LSHOULDER] + k[:, fx.H_RSHOULDER])
            sw = np.nanmedian(np.linalg.norm(k[:, fx.H_LSHOULDER] - k[:, fx.H_RSHOULDER], axis=1))   # 肩幅
            out[PAR_REL] = ((k[:, :H_JOINTS] - hip[:, None]) / sw).reshape(len(t), -1)
            w = k[:, [fx.H_LWRIST, fx.H_RWRIST]]
            out[PAR_WRIST] = (sh[:, None, 1] - w[:, :, 1]) / sw   # 画像の y は下向きなので，肩 − 手首が上向きの高さ
            out[PAR_WSPD] = np.r_[np.full((1, 2), np.nan), np.linalg.norm(np.diff(w, axis=0), axis=2)] / sw / dt[:, None]
            log["par_json"], log["par_frac"] = True, float(np.isfinite(k[:, fx.H_LSHOULDER, 0]).mean())
    return out.to_numpy(float)


def trial_windows(sess: str, ph: str, ev: pd.DataFrame, release: float) -> pd.DataFrame | None:
    p = FRAMES / f"{sess}_{ph}.parquet"
    if not p.exists():
        return None
    f = pd.read_parquet(p)
    t = f.t_sec.to_numpy(float)
    starts = np.arange(0.0, np.floor(t.max() - WIN) + 1e-9, WIN)
    sk = skeleton_frames(sess, ph, f)
    cols = [c for g in GROUPS.values() for c in g if c not in SK_COLS]
    num = [c for c in cols if not c.startswith("km_")]
    km = [c for c in cols if c.startswith("km_")]
    rows = []
    for s in starts:
        c = s + WIN / 2
        m = (t >= c - CTX) & (t < c + CTX)
        w = f.loc[m]
        r = {}
        for col in num:
            x = pd.to_numeric(w[col], errors="coerce").to_numpy(float)
            x = x[np.isfinite(x)]
            r.update({f"{col}:mean": x.mean() if len(x) else np.nan, f"{col}:sd": x.std() if len(x) > 1 else np.nan,
                      f"{col}:min": x.min() if len(x) else np.nan, f"{col}:max": x.max() if len(x) else np.nan})
        for col in km:
            x = pd.to_numeric(w[col], errors="coerce").to_numpy(float)
            x = x[np.isfinite(x) & (x >= 0)]
            for k in range(10):
                r[f"{col}:s{k}"] = float(np.mean(x == k)) if len(x) else np.nan
        b = sk[m]
        n_ok = np.isfinite(b).sum(0)
        mu = np.where(n_ok > 0, np.nanmean(b, axis=0) if len(b) else np.nan, np.nan)
        sd = np.where(n_ok > 1, np.nanstd(b, axis=0) if len(b) else np.nan, np.nan)
        for j, col in enumerate(SK_COLS):
            r[f"{col}:mean"] = mu[j]
            if col not in SK_MEAN_ONLY:
                r[f"{col}:sd"] = sd[j]
        rows.append(r)
    d = pd.DataFrame(rows)
    d.insert(0, "half", np.where(starts + WIN / 2 < release, "前半", "後半"))
    d.insert(0, "t0", starts)
    d.insert(0, "phase", ph)
    d.insert(0, "session", sess)
    for name in TARGETS:
        d[f"y:{name}"] = (label_cover(ev, name, starts) >= 0.5).astype(int)
    return d


def group_cols(cols: list[str], group: str) -> list[str]:
    base = set(GROUPS[group])
    return [c for c in cols if c.split(":")[0] in base]


def evaluate(X: np.ndarray, y: np.ndarray, g: np.ndarray, splits=None) -> tuple[dict, np.ndarray]:
    P = np.full(len(y), np.nan)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in (cv.split(X, y, g) if splits is None else splits):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced",
                                           random_state=SEED)
        m.fit(X[tr], y[tr])
        P[te] = m.predict_proba(X[te])[:, 1]
    pred = (P >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "majority": max(y.mean(), 1 - y.mean()),
            "bacc": balanced_accuracy_score(y, pred), "f1": f1_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, P), "kappa": cohen_kappa_score(y, pred)}, P


def main() -> None:
    import make_ml_all as mla
    OUT.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(EVENTS)
    rel = release_times(ev)
    parts = []
    for (sess, ph), e in ev.groupby(["session", "phase"]):
        d = trial_windows(sess, ph, e, float(rel.loc[(sess, ph)]))
        if d is None:
            print("フレームが無い", sess, ph)
            continue
        parts.append(d)
    W = pd.concat(parts, ignore_index=True)
    sk = pd.DataFrame(SK_LOG).T
    print("3D 骨格 視点", sk.view.value_counts().to_dict(), "犬 JSON", int(sk.dog_json.sum()), "参加者 JSON",
          int(sk.par_json.sum()), "/", len(sk), "試行", flush=True)
    p, _ = mla.load_session()
    dog = p.assign(session=p.SESSION_ID)[["session", "phase", "DOG_NAME"]]
    W = W.merge(dog, on=["session", "phase"], how="left")
    assert W.DOG_NAME.notna().all(), "犬の名前が無い試行がある"
    W["dog"] = W.DOG_NAME.astype(str).str.strip().str.lower()
    W.to_parquet(OUT / "windows.parquet")
    sk.to_csv(OUT / "skeleton_status.csv")
    feat = [c for c in W.columns if ":" in c and not c.startswith("y:")]
    print("試行", W.groupby(["session", "phase"]).ngroups, "窓", len(W), "(前半", int((W.half == "前半").sum()), "後半",
          int((W.half == "後半").sum()), ") 犬", W.dog.nunique(), "特徴量", len(feat), flush=True)

    sets = {k: group_cols(feat, k) for k in GROUPS}
    sets["全センサー"] = feat
    kind = dict(KIND, **{"全センサー": "クロスモダリティ"})
    rows, imp = [], []
    for name in TARGETS:
        for half in HALVES:
            sub = W if half == "全体" else W[W.half == half]
            y, g = sub[f"y:{name}"].to_numpy(int), sub.dog.to_numpy()
            for sname, cols in sets.items():
                n_pos = int(y.sum())
                if min(n_pos, len(y) - n_pos) < MIN_CLASS:
                    res = dict.fromkeys(["accuracy", "majority", "bacc", "f1", "auc", "kappa"], np.nan)
                else:
                    res, _ = evaluate(sub[cols].to_numpy(float), y, g)
                rows.append({"label": name, "label_ja": NAME_JA[name], "half": half, "set": sname, "kind": kind[sname],
                             "n_feat": len(cols), "n_win": len(y), "n_pos": n_pos, "prevalence": y.mean(),
                             "n_bouts": int((np.diff(np.r_[0, y]) == 1).sum()), **res})
                print(name, half, sname, {k: round(v, 3) for k, v in res.items()}, flush=True)
        # 全センサーのモデルで効いた特徴量 (全部の窓で学習し，並べ替え重要度を犬ごとの 1/5 で測る)
        y, g = W[f"y:{name}"].to_numpy(int), W.dog.to_numpy()
        X = W[feat].to_numpy(float)
        tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, g))
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=SEED)
        m.fit(X[tr], y[tr])
        pi = permutation_importance(m, X[te], y[te], scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
        o = np.argsort(-pi.importances_mean)[:10]
        imp += [{"label": name, "rank": r + 1, "feature": feat[i], "importance": pi.importances_mean[i]} for r, i in enumerate(o)]
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(imp).to_csv(OUT / "importance.csv", index=False)
    print("書いた", OUT)


if __name__ == "__main__":
    main()
