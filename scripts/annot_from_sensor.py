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
  クロスモダリティ: 犬と参加者の骨格から作る距離・向き (犬×人)，と全部のセンサー。
検証
  犬ごとに分ける StratifiedGroupKFold (5 分割．同じ犬の窓は学習とテストの片方だけ)。
  モデルは HistGradientBoosting (欠けをそのまま扱える．class_weight = balanced)，判定は確率 0.5。
指標
  正解率 (accuracy)・いつも「無し」と答えたときの正解率 (多数派の基準)・balanced accuracy・陽性の F1・AUC・
  Cohen の κ (偶然の一致を引いた一致度)。

出力 (cronos/data/others/annot_sensor/．git 管理外)
  windows.parquet   窓ごとの特徴量と正解
  results.csv       ラベル × センサーの組ごとの指標
  importance.csv    全センサーのモデルで効いた特徴量 (並べ替え重要度，ラベルごとの上位)

実行例:
    ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/annot_from_sensor.py
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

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

from ml_annotation import LABELS, NAME_JA, UNIONS  # noqa: E402

DATA = DEV / "cronos" / "data"
FRAMES = DATA / "output" / "interaction_frames"
EVENTS = DATA / "others" / "ml_annotation" / "events.csv"
OUT = DATA / "others" / "annot_sensor"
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
KIND = {k: "単モダリティ" for k in list(GROUPS)[:6]}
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


def trial_windows(sess: str, ph: str, ev: pd.DataFrame) -> pd.DataFrame | None:
    p = FRAMES / f"{sess}_{ph}.parquet"
    if not p.exists():
        return None
    f = pd.read_parquet(p)
    t = f.t_sec.to_numpy(float)
    starts = np.arange(0.0, np.floor(t.max() - WIN) + 1e-9, WIN)
    cols = [c for g in GROUPS.values() for c in g]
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
        rows.append(r)
    d = pd.DataFrame(rows)
    d.insert(0, "t0", starts)
    d.insert(0, "phase", ph)
    d.insert(0, "session", sess)
    for name in TARGETS:
        d[f"y:{name}"] = (label_cover(ev, name, starts) >= 0.5).astype(int)
    return d


def group_cols(cols: list[str], group: str) -> list[str]:
    base = set(GROUPS[group])
    return [c for c in cols if c.split(":")[0] in base]


def evaluate(X: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[dict, np.ndarray]:
    P = np.full(len(y), np.nan)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in cv.split(X, y, g):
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
    parts = []
    for (sess, ph), e in ev.groupby(["session", "phase"]):
        d = trial_windows(sess, ph, e)
        if d is None:
            print("フレームが無い", sess, ph)
            continue
        parts.append(d)
    W = pd.concat(parts, ignore_index=True)
    p, _ = mla.load_session()
    dog = p.assign(session=p.SESSION_ID)[["session", "phase", "DOG_NAME"]]
    W = W.merge(dog, on=["session", "phase"], how="left")
    assert W.DOG_NAME.notna().all(), "犬の名前が無い試行がある"
    W["dog"] = W.DOG_NAME.astype(str).str.strip().str.lower()
    W.to_parquet(OUT / "windows.parquet")
    feat = [c for c in W.columns if ":" in c and not c.startswith("y:")]
    g = W.dog.to_numpy()
    print("試行", W.groupby(["session", "phase"]).ngroups, "窓", len(W), "犬", len(np.unique(g)), "特徴量", len(feat), flush=True)

    sets = {k: group_cols(feat, k) for k in GROUPS}
    sets["全センサー"] = feat
    kind = dict(KIND, **{"全センサー": "クロスモダリティ"})
    rows, imp = [], []
    for name in TARGETS:
        y = W[f"y:{name}"].to_numpy(int)
        for sname, cols in sets.items():
            res, P = evaluate(W[cols].to_numpy(float), y, g)
            rows.append({"label": name, "label_ja": NAME_JA[name], "set": sname, "kind": kind[sname], "n_feat": len(cols),
                         "n_win": len(y), "n_pos": int(y.sum()), "prevalence": y.mean(),
                         "n_bouts": int((np.diff(np.r_[0, y]) == 1).sum()), **res})
            print(name, sname, {k: round(v, 3) for k, v in res.items()}, flush=True)
        # 全センサーのモデルで効いた特徴量 (全部の窓で学習し，並べ替え重要度を犬ごとの 1/5 で測る)
        X = W[feat].to_numpy(float)
        tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, g))
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=SEED)
        m.fit(X[tr], y[tr])
        pi = permutation_importance(m, X[te], y[te], scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
        o = np.argsort(-pi.importances_mean)[:10]
        imp += [{"label": name, "rank": r + 1, "feature": feat[i], "importance": pi.importances_mean[i]} for r, i in enumerate(o)]
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(imp).to_csv(OUT / "importance.csv", index=False)
    print("書いた", OUT)


if __name__ == "__main__":
    main()
