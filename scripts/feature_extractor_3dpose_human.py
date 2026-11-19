#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRONOS: Maximum 3D human kinematic feature extractor
======================================================

ヒトの 3D 姿勢推定（RTMW3D-X）の JSON から、運動学的特徴量を最大限に抽出する
スクリプト。犬版（3d_dog.xlsx）のヒト版に相当する。

Input
-----
    *_pose_rtmw3d.json

Primary series
--------------
    frames[*].people[*]["keypoints_3d"]

Secondary series
----------------
    frames[*].people[*]["keypoints_3d_raw"]
    frames[*].people[*]["keypoint_3d_world_source"]
    frames[*].people[*]["keypoint_source"]

Output
------
    3d_human.xlsx

    ワークブックは 1 ビデオ × 1 track_id（1 または 2）= 1 行で、
    カメラ別シートを持つ。SESSION.xlsx の PERSON_ID_SWITCH シートにその動画の記録があれば、
    track 1 / 2 の行の代わりに、参加者を追ってつなぎ替えた 1 行 (track_id = "participant") を出す
    (person_id_switch.py。参加者が映っていない・追跡ミスのフレームは欠損)。
    研究の対象は犬と参加者で、参加者だけを追う。track 1 / 2 は ID が入れ替わり
    人物が混ざるため、記録がある動画では出さない。
    さらに、記録があるセッションでは web と camera のうち骨格がよく取れている方だけを使う
    (person_id_switch.select_camera。ZED は使わない)。全セッションの参加者行は "participant" シートにもまとめる。

Feature families
----------------
1.  133 関節の 3D 座標統計
2.  RAW-vs-continuous のカバレッジと来歴
3.  関節ごとの速度 / 加速度 / ジャーク
4.  軌道長 / 変位 / 直進性 / 速度バウト
5.  Body17 骨長と正規化骨長
6.  解剖学的距離
7.  3D 関節角度、ROM、角速度、角加速度
8.  体 / 肩 / 腰 / 頭の向き
9.  グループ分散と運動エネルギー：体、上半身、下半身、足、顔、手
10. 左右対称性と協調
11. 周波数領域特徴
12. 自己相関 / 周期性 / Hjorth パラメータ
13. 順列エントロピー / サンプルエントロピー
14. 全身姿勢の PCA 複雑度
15. 手 / 足 / 顔に特化した運動学
16. 監査 / QC 特徴

Important scientific note
-------------------------
上流の RTMW3D-X 抽出器は、3D 姿勢を root-relative なモデル座標系で表現する。
そのため、これらの特徴量は局所的な姿勢と運動学に焦点を当てる。
root-relative 座標を校正済みの絶対世界軌道やメートル単位として扱わない。
"""


from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from time_features import drop_time_features  # 試行時間に関係する列は出力しない（2026-10-10）

from person_id_switch import (PARTICIPANT_TRACK_IDS, coverage_summary, is_selected_file, load_switch_table,
                              participant_track_ids, select_camera, selection_qc)

try:
    from scipy import signal, stats
    from scipy.interpolate import interp1d
except ImportError as exc:
    raise ImportError("scipy is required: uv pip install scipy") from exc


# ============================================================
# Configuration
# ============================================================
PHASES = ["PHASE1", "PHASE2", "PHASE3"]
NUM_KPTS = 133

CRONOS_ROOT_CANDIDATES = [
    Path(r"C:/cronos_data_edit/CRONOS_SESSION"),
    Path(r"D:/cronos_data_edit/CRONOS_SESSION"),
    Path(r"/mnt/c/cronos_data_edit/CRONOS_SESSION"),
    Path(r"/mnt/d/cronos_data_edit/CRONOS_SESSION"),
]
SESSION_EXCEL_CANDIDATES = [
    Path(r"C:/cronos_data_edit/SESSION.xlsx"),
    Path(r"D:/cronos_data_edit/SESSION.xlsx"),
    Path(r"/mnt/c/cronos_data_edit/SESSION.xlsx"),
    Path(r"/mnt/d/cronos_data_edit/SESSION.xlsx"),
]
OUTPUT_DIR_CANDIDATES = [
    # スクリプトの置き場所の data/output を先に見る (worktree から動かしても main に書かない。#681)
    Path(__file__).resolve().parent.parent / "data" / "output",
    Path(r"C:/knowledge/dev/cronos/data/output"),
    Path(r"/mnt/c/knowledge/dev/cronos/data/output"),
    Path(r"D:/knowledge/dev/cronos/data/output"),
    Path(r"/mnt/d/knowledge/dev/cronos/data/output"),
]
OUTPUT_FILENAME = "3d_human.xlsx"

BODY17_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
KEYPOINT_NAMES = BODY17_NAMES + [
    "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
] + [f"face_{i:02d}" for i in range(68)] + [f"left_hand_{i:02d}" for i in range(21)] + [f"right_hand_{i:02d}" for i in range(21)]

BODY17_EDGES = [
    ("nose_left_eye", 0, 1), ("nose_right_eye", 0, 2),
    ("left_eye_left_ear", 1, 3), ("right_eye_right_ear", 2, 4),
    ("left_shoulder_right_shoulder", 5, 6),
    ("left_shoulder_left_elbow", 5, 7), ("left_elbow_left_wrist", 7, 9),
    ("right_shoulder_right_elbow", 6, 8), ("right_elbow_right_wrist", 8, 10),
    ("left_shoulder_left_hip", 5, 11), ("right_shoulder_right_hip", 6, 12),
    ("left_hip_right_hip", 11, 12), ("left_hip_left_knee", 11, 13),
    ("left_knee_left_ankle", 13, 15), ("right_hip_right_knee", 12, 14),
    ("right_knee_right_ankle", 14, 16),
]

ANGLES = [
    ("left_elbow", 5, 7, 9), ("right_elbow", 6, 8, 10),
    ("left_knee", 11, 13, 15), ("right_knee", 12, 14, 16),
    ("left_shoulder", 0, 5, 7), ("right_shoulder", 0, 6, 8),
    ("left_hip", 5, 11, 13), ("right_hip", 6, 12, 14),
]

BODY17 = list(range(17))
FEET = list(range(17, 23))
FACE = list(range(23, 91))
LEFT_HAND = list(range(91, 112))
RIGHT_HAND = list(range(112, 133))
HANDS = LEFT_HAND + RIGHT_HAND
UPPER_BODY = [5, 6, 7, 8, 9, 10]
LOWER_BODY = [11, 12, 13, 14, 15, 16]
FULL_BODY = BODY17 + FEET + FACE + HANDS

FREQ_BANDS = ((0.0, 0.5), (0.5, 2.0), (2.0, 5.0), (5.0, np.inf))
MAX_ENTROPY_SAMPLES = 1200
MAX_SPECTRAL_SAMPLES = 4096


# ============================================================
# Paths / discovery
# ============================================================
def detect_cronos_root() -> Path:
    env = os.environ.get("CRONOS_SESSION_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for p in CRONOS_ROOT_CANDIDATES:
        if p.exists():
            print(f"[PATH] CRONOS root: {p}")
            return p.resolve()
    return CRONOS_ROOT_CANDIDATES[0]


def detect_session_excel() -> Path:
    env = os.environ.get("CRONOS_SESSION_EXCEL")
    if env:
        return Path(env).expanduser().resolve()
    for p in SESSION_EXCEL_CANDIDATES:
        if p.exists():
            print(f"[PATH] SESSION.xlsx: {p}")
            return p.resolve()
    return SESSION_EXCEL_CANDIDATES[0]


def detect_output_dir() -> Path:
    env = os.environ.get("CRONOS_FEATURE_OUTPUT")
    if env:
        return Path(env).expanduser().resolve()
    for p in OUTPUT_DIR_CANDIDATES:
        if p.parent.exists():
            return p.resolve()
    return OUTPUT_DIR_CANDIDATES[0]


def detect_camera(filename: str) -> str:
    n = filename.lower()
    if any(s in n for s in ("web_camera", "webcamera", "web-camera", "web")): return "web"
    if "zed" in n: return "zed"
    if "gopro" in n: return "gopro"
    if "camera" in n: return "camera"
    return "unknown"


def discover_pose_files(root: Path, session: str | None, phase: str | None, direct_json: Path | None) -> list[dict[str, Any]]:
    if direct_json is not None:
        p = direct_json.expanduser().resolve()
        if not p.exists(): raise FileNotFoundError(p)
        sess = next((x.name for x in p.parents if x.name.upper().startswith("S")), "DIRECT")
        ph = next((x.name for x in p.parents if x.name.upper().startswith("PHASE")), "DIRECT")
        return [{"session": sess, "phase": ph, "camera": detect_camera(p.name), "path": p}]
    out = []
    for sdir in sorted(root.glob("S*")):
        if not sdir.is_dir() or (session and sdir.name != session): continue
        phases = [phase] if phase else PHASES
        for ph in phases:
            od = sdir / ph / "output"
            if not od.exists(): continue
            for p in sorted(od.rglob("*_pose_rtmw3d.json")):
                out.append({"session": sdir.name, "phase": ph, "camera": detect_camera(p.name), "path": p})
    return out


def load_session_results(path: Path) -> dict[tuple[str, str], float]:
    if not path.exists(): raise FileNotFoundError(f"SESSION.xlsx not found: {path}")
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    required = {"SESSION_ID", "FOLDER_PATH", "RESULT"}
    if not required.issubset(df.columns): raise ValueError(f"SESSION.xlsx missing columns: {sorted(required-set(df.columns))}")
    df["SESSION_ID"] = df["SESSION_ID"].astype(str).str.strip()
    def phase_of(v: Any) -> str | None:
        if pd.isna(v): return None
        parts = str(v).replace("\\", "/").split("/")
        return next((p for p in PHASES if p in parts), None)
    def result_of(v: Any) -> float:
        if pd.isna(v): return np.nan
        if isinstance(v, (bool, np.bool_)): return float(v)
        if isinstance(v, (int, float, np.integer, np.floating)): return float(v) if float(v) in (0.0, 1.0) else np.nan
        s = str(v).strip().lower()
        if s in {"true", "1", "1.0", "yes", "y"}: return 1.0
        if s in {"false", "0", "0.0", "no", "n"}: return 0.0
        return np.nan
    df["phase"] = df["FOLDER_PATH"].apply(phase_of); df["result"] = df["RESULT"].apply(result_of); df = df[df["phase"].isin(PHASES)]
    return {(r["SESSION_ID"], r["phase"]): r["result"] for _, r in df.iterrows()}


# ============================================================
# JSON parsing
# ============================================================
def _parse_xyz_score(records: Any, n: int) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.full((n, 3), np.nan, dtype=np.float64); score = np.zeros(n, dtype=np.float64)
    if not isinstance(records, list): return xyz, score
    for i in range(min(n, len(records))):
        item = records[i]
        try:
            if isinstance(item, dict): vals = [item.get("x"), item.get("y"), item.get("z")]; sc = item.get("score", np.nan)
            else: vals = list(item[:3]); sc = item[3] if len(item) > 3 else np.nan
            if all(v is not None and np.isfinite(float(v)) for v in vals): xyz[i] = np.asarray(vals, dtype=np.float64)
            if sc is not None and np.isfinite(float(sc)): score[i] = float(sc)
        except Exception: pass
    return xyz, score


def _source_name(v: Any) -> str:
    if isinstance(v, (int, np.integer)):
        return {0: "estimated", 1: "measurement", 2: "interpolated", 3: "held", 4: "outlier_corrected", 5: "weak_blend", 6: "structural_fallback"}.get(int(v), "unknown")
    s = str(v).strip().lower()
    if s == "measured": return "measurement"
    return s or "unknown"


def _manifest_video(path: Path) -> dict[str, float]:
    """隣の *.manifest.json から動画の width / height / fps を読む. 無ければ NaN.

    RTMW3D の JSON 本体はフレームのリストでメタ情報を持たないため, fps と画像サイズは manifest から取る.
    """
    mp = path.with_name(path.name.replace(".json", ".manifest.json"))
    try:
        with mp.open("r", encoding="utf-8") as f:
            v = json.load(f).get("video", {})
        return {k: float(v.get(k, np.nan)) for k in ("width", "height", "fps")}
    except Exception:
        return {"width": np.nan, "height": np.nan, "fps": np.nan}


def _image_size(path: Path) -> tuple[float, float]:
    """隣の *.manifest.json から画像サイズ（画素）を読む. 無ければ NaN."""
    v = _manifest_video(path)
    return v["width"], v["height"]


def load_human_json(path: Path) -> dict[int, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f: payload = json.load(f)
    W, H = _image_size(path)
    frames = payload if isinstance(payload, list) else payload.get("frames", [])
    tracks = {1: [], 2: []}
    for i, fr in enumerate(frames):
        people = fr.get("people", []) if isinstance(fr, dict) else []
        t = float(fr.get("timestamp_sec", i))
        fidx = int(fr["frame_idx"]) if isinstance(fr, dict) and fr.get("frame_idx") is not None else i
        for tid in (1, 2):
            person = next((p for p in people if int(p.get("track_id", -1)) == tid), None)
            if person is None:
                tracks[tid].append(_missing_record(t, W, H, fidx))
                continue
            xyz, score = _parse_xyz_score(person.get("keypoints_3d", []), NUM_KPTS)
            raw, raw_score = _parse_xyz_score(person.get("keypoints_3d_raw", []), NUM_KPTS)
            src_raw = person.get("keypoint_3d_world_source", person.get("keypoint_source", []))
            src = np.full(NUM_KPTS, "unknown", dtype=object)
            if isinstance(src_raw, list):
                for j in range(min(NUM_KPTS, len(src_raw))): src[j] = _source_name(src_raw[j])
            conf_raw = person.get("keypoint_confidence", score.tolist())
            conf = np.zeros(NUM_KPTS, dtype=np.float64)
            if isinstance(conf_raw, list):
                try: conf[:min(NUM_KPTS, len(conf_raw))] = np.nan_to_num(np.asarray(conf_raw[:NUM_KPTS], dtype=np.float64), nan=0.0)
                except Exception: pass
            # 位置特徴量用: keypoints_2d は画像サイズで 0〜1 に正規化された値 → 画素へ戻す
            kp2 = np.full((NUM_KPTS, 2), np.nan)
            k2l = person.get("keypoints_2d", [])
            if isinstance(k2l, list) and np.isfinite(W) and np.isfinite(H):
                try:
                    a2 = np.asarray([r[:2] for r in k2l[:NUM_KPTS]], dtype=np.float64)
                    kp2[:len(a2)] = a2 * np.array([W, H])
                except Exception:
                    pass
            bb = person.get("bbox_2d")
            bbox = np.asarray(bb[:4], dtype=np.float64) if isinstance(bb, list) and len(bb) >= 4 else np.full(4, np.nan)
            tracks[tid].append({"timestamp": t, "xyz": xyz, "raw_xyz": raw, "source": src, "confidence": conf, "detected": bool(person.get("detected", False)), "tracking_valid": bool(person.get("tracking_valid", False)),
                                "kp2d": kp2, "bbox": bbox, "width": W, "height": H, "frame_idx": fidx})
    return tracks


def _missing_record(t: float, W: float, H: float, fidx: int) -> dict[str, Any]:
    """その人が映っていない (または使わない) フレームの空の記録."""
    return {"timestamp": t, "xyz": np.full((NUM_KPTS,3), np.nan), "raw_xyz": np.full((NUM_KPTS,3), np.nan), "source": np.full(NUM_KPTS, "missing", dtype=object), "confidence": np.zeros(NUM_KPTS), "detected": False, "tracking_valid": False,
            "kp2d": np.full((NUM_KPTS, 2), np.nan), "bbox": np.full(4, np.nan), "width": W, "height": H, "frame_idx": fidx}


def participant_track(tracks: dict[int, list[dict[str, Any]]], ids: np.ndarray) -> list[dict[str, Any]]:
    """PERSON_ID_SWITCH の参加者 track_id に従い、track 1 / 2 をフレームごとにつなぎ替える.

    参加者が画面にいない (0)・追跡ミス (-1)・記録なし (-2) のフレームは欠損にする.
    """
    out = []
    for k, pid in enumerate(ids):
        if int(pid) in PARTICIPANT_TRACK_IDS:
            out.append(tracks[int(pid)][k])
        else:
            r = tracks[1][k]
            out.append(_missing_record(r["timestamp"], r["width"], r["height"], r["frame_idx"]))
    return out


def stack_track(track: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "timestamp": np.asarray([r["timestamp"] for r in track], dtype=np.float64),
        "continuous": np.stack([r["xyz"] for r in track], axis=0),
        "raw": np.stack([r["raw_xyz"] for r in track], axis=0),
        "source": np.stack([r["source"] for r in track], axis=0),
        "confidence": np.stack([r["confidence"] for r in track], axis=0),
        "detected": np.asarray([r["detected"] for r in track], dtype=bool),
        "tracking_valid": np.asarray([r["tracking_valid"] for r in track], dtype=bool),
        "kp2d": np.stack([r.get("kp2d", np.full((NUM_KPTS, 2), np.nan)) for r in track], axis=0),
        "bbox": np.stack([r.get("bbox", np.full(4, np.nan)) for r in track], axis=0),
        "bbox_observed": np.asarray([r["detected"] for r in track], dtype=bool),
        "width": float(track[0].get("width", np.nan)) if track else np.nan,
        "height": float(track[0].get("height", np.nan)) if track else np.nan,
    }


# ============================================================
# Numeric feature utilities
# ============================================================
def finite(v: np.ndarray) -> np.ndarray:
    """
    配列から NaN / inf を除去した 1 次元配列を返す関数。

    統計計算の前処理として頻繁に使われる。
    多次元配列を渡した場合も平坦化して有限値のみを返す。

    Parameters
    ----------
    v : np.ndarray
        入力配列（任意形状）。

    Returns
    -------
    np.ndarray
        有限値のみを含む 1 次元配列。

    Notes
    -----
    - 入力は float64 に変換される。
    - 空配列の場合は空配列を返す。
    """
    x = np.asarray(v, dtype=np.float64); return x[np.isfinite(x)]


def add_stats(out: dict[str, Any], prefix: str, values: np.ndarray) -> None:
    """
    値の配列に対する基本統計量を out 辞書に追加する関数。

    含まれる統計量：
      n, mean, std, var, rms, mad, cv, robust_cv, min, max,
      median, range, q05, q25, q75, q95, iqr, skew, kurtosis, energy

    Parameters
    ----------
    out : dict[str, Any]
        統計量を追加する辞書。キーは "{prefix}__{統計名}" の形式。

    prefix : str
        特徴量名の接頭辞。

    values : np.ndarray
        統計計算の対象となる値の配列。

    Returns
    -------
    None
        out を直接更新する（戻り値なし）。

    Notes
    -----
    - 空配列の場合は n=0、それ以外はすべて NaN。
    - std / var は ddof=1（標本分散）。サンプル数 1 の場合は 0.0。
    - cv は通常の変動係数（std / |mean|）。平均が 0 に近い場合は NaN。
    - robust_cv は MAD ベースのロバスト変動係数（1.4826 * MAD / |median|）。
    - skew / kurtosis はサンプル数 8 以上の場合のみ計算。
    - energy は平均二乗値（mean(x^2)）。
    """
    x = finite(values)
    if x.size == 0:
        vals = {"n":0,"mean":np.nan,"std":np.nan,"var":np.nan,"rms":np.nan,"mad":np.nan,"cv":np.nan,"robust_cv":np.nan,"min":np.nan,"max":np.nan,"median":np.nan,"range":np.nan,"q05":np.nan,"q25":np.nan,"q75":np.nan,"q95":np.nan,"iqr":np.nan,"skew":np.nan,"kurtosis":np.nan,"energy":np.nan}
    else:
        mean=float(np.mean(x)); med=float(np.median(x)); sd=float(np.std(x,ddof=1)) if len(x)>1 else 0.0; mad=float(np.median(np.abs(x-med)))
        vals={"n":int(len(x)),"mean":mean,"std":sd,"var":float(np.var(x,ddof=1)) if len(x)>1 else 0.0,"rms":float(np.sqrt(np.mean(x*x))),"mad":mad,"cv":float(sd/abs(mean)) if abs(mean)>1e-12 else np.nan,"robust_cv":float(1.4826*mad/abs(med)) if abs(med)>1e-12 else np.nan,"min":float(np.min(x)),"max":float(np.max(x)),"median":med,"range":float(np.max(x)-np.min(x)),"q05":float(np.percentile(x,5)),"q25":float(np.percentile(x,25)),"q75":float(np.percentile(x,75)),"q95":float(np.percentile(x,95)),"iqr":float(np.percentile(x,75)-np.percentile(x,25)),"skew":float(stats.skew(x,bias=False)) if len(x)>=8 else np.nan,"kurtosis":float(stats.kurtosis(x,fisher=True,bias=False)) if len(x)>=8 else np.nan,"energy":float(np.mean(x*x))}
    for k,v in vals.items(): out[f"{prefix}__{k}"] = v


def derivative_series(points: np.ndarray, t: np.ndarray) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """
    3D 点列から、タイムスタンプを考慮した速度・加速度・ジャークを計算する関数。

    Parameters
    ----------
    points : np.ndarray
        点列。shape = (n, 3)。

    t : np.ndarray
        各点の時刻 [秒]。

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (velocity, acceleration, jerk)。いずれも shape = (n, 3)。

    Notes
    -----
    - np.gradient により、不等間隔のタイムスタンプを考慮した微分を行う。
    - タイムスタンプが不正（NaN / 非単調）な場合はフレーム番号で代用。
    - 点数が 2 未満の場合はすべて NaN。
    - 常に (n, 3) の形状を返す（呼び出し側のブロードキャストを安全にする）。
    """
    p=np.asarray(points,dtype=np.float64); n=len(p)
    if n<2: return np.full_like(p,np.nan),np.full_like(p,np.nan),np.full_like(p,np.nan)
    tt=np.asarray(t,dtype=np.float64)
    if np.any(~np.isfinite(tt)) or np.any(np.diff(tt)<=0): tt=np.arange(n,dtype=np.float64)
    v=np.column_stack([np.gradient(p[:,d],tt) for d in range(p.shape[1])]); a=np.column_stack([np.gradient(v[:,d],tt) for d in range(p.shape[1])]); j=np.column_stack([np.gradient(a[:,d],tt) for d in range(p.shape[1])])
    return v,a,j


def norm_rows(x: np.ndarray) -> np.ndarray: 
    """
    各行のユークリッドノルムを返す関数。

    Parameters
    ----------
    x : np.ndarray
        入力配列。shape = (n, d)。

    Returns
    -------
    np.ndarray
        各行のノルム。shape = (n,)。
    """
    return np.linalg.norm(x,axis=1)


def pair_distance(a: np.ndarray,b: np.ndarray)->np.ndarray: 
    """
    2 点列間のユークリッド距離を返す関数。

    Parameters
    ----------
    a, b : np.ndarray
        点列。shape = (n, 3)。

    Returns
    -------
    np.ndarray
        各フレームの距離。shape = (n,)。
    """
    return norm_rows(a-b)


def angle_3d(a: np.ndarray,b: np.ndarray,c: np.ndarray)->np.ndarray:
    """
    3 点 (a, b, c) で定義される角度（b を頂点）を度数で返す関数。

    ベクトル ba と bc のなす角を計算する。

    Parameters
    ----------
    a, b, c : np.ndarray
        点列。shape = (n, 3)。b が頂点。

    Returns
    -------
    np.ndarray
        各フレームの角度 [度]。shape = (n,)。

    Notes
    -----
    - ベクトルの長さが 0 に近い場合は NaN。
    - 内積は [-1, 1] にクリップして数値誤差を防ぐ。
    - 無効フレームは NaN で初期化し、有効フレームのみ上書きする。
    """
    v1=a-b;v2=c-b;n1=norm_rows(v1);n2=norm_rows(v2);den=n1*n2;out=np.full(len(a),np.nan);ok=np.isfinite(den)&(den>1e-12);dot=np.sum(v1*v2,axis=1);out[ok]=np.degrees(np.arccos(np.clip(dot[ok]/den[ok],-1,1)));return out


def unit_vector(v: np.ndarray)->np.ndarray:
    """
    各行を単位ベクトル化する関数。

    Parameters
    ----------
    v : np.ndarray
        ベクトル列。shape = (n, 3)。

    Returns
    -------
    np.ndarray
        単位ベクトル列。shape = (n, 3)。長さ 0 の行は NaN。

    Notes
    -----
    - 長さが 1e-12 以下の行は NaN として扱う（ゼロ除算防止）。
    - 出力は入力と同じ形状を保つ。
    - NaN / inf を含む行も NaN となる。
    """
    n=norm_rows(v);out=np.full_like(v,np.nan);ok=np.isfinite(n)&(n>1e-12);out[ok]=v[ok]/n[ok,None];return out


def angle_between_vectors(a: np.ndarray,b: np.ndarray)->np.ndarray:
    """
    2 つのベクトル列のなす角（度数）を返す関数。

    両ベクトルを単位ベクトル化してから内積を取ることで、
    コサインを計算し、逆余弦で角度に変換する。

    Parameters
    ----------
    a, b : np.ndarray
        ベクトル列。shape = (n, 3)。

    Returns
    -------
    np.ndarray
        各フレームの角度 [度]。shape = (n,)。

    Notes
    -----
    - 単位ベクトル化に失敗した行（長さ 0 など）は NaN。
    - 内積は [-1, 1] にクリップして数値誤差を防ぐ。
    - 無効フレームは NaN で初期化し、有効フレームのみ上書きする。
    """
    ua=unit_vector(a);ub=unit_vector(b);dot=np.sum(ua*ub,axis=1);ok=np.all(np.isfinite(ua),axis=1)&np.all(np.isfinite(ub),axis=1);out=np.full(len(a),np.nan);out[ok]=np.degrees(np.arccos(np.clip(dot[ok],-1,1)));return out


def trajectory_features(out: dict[str,Any],prefix: str,points: np.ndarray,t: np.ndarray)->np.ndarray:
    """
    点列の軌道特徴量を計算する関数。

    速度・加速度・ジャークの統計、軌道長、正味変位、直進性、
    低速/高速フラクション、速度 p95 を out に追加し、速度列を返す。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    points : np.ndarray
        点列。shape = (n, 3)。

    t : np.ndarray
        各点の時刻 [秒]。

    Returns
    -------
    np.ndarray
        各フレームの速度ノルム。shape = (n,)。

    Notes
    -----
    - 経路長は連続フレーム間の「速度 × dt」の総和で計算する。
      （非連続フレーム間のギャップは跨がない）
    - 直進性 = 正味変位 / 経路長。1 に近いほど直線的。
    - 低速/高速フラクションは下位/上位 20% の割合。
    - 速度が全て NaN の場合は関連キーを NaN で埋める。
    """
    v,a,j=derivative_series(points,t);speed=norm_rows(v);acc=norm_rows(a);jerk=norm_rows(j)
    add_stats(out,f"{prefix}__speed",speed);add_stats(out,f"{prefix}__acceleration",acc);add_stats(out,f"{prefix}__jerk",jerk)
    idx=np.flatnonzero(np.all(np.isfinite(points),axis=1))
    if len(idx)>=2:
        path=0.0
        for k in range(len(idx)-1):
            i=idx[k]; j=idx[k+1]
            if j != i + 1:
                continue
            dt=t[j]-t[i]
            if np.isfinite(dt) and dt>0 and np.isfinite(speed[i]): path+=float(speed[i]*dt)
        disp=float(np.linalg.norm(points[idx[-1]]-points[idx[0]]));out[f"{prefix}__path_length"]=path;out[f"{prefix}__net_displacement"]=disp;out[f"{prefix}__straightness"]=disp/path if path>0 else np.nan
    else:
        out[f"{prefix}__path_length"]=np.nan;out[f"{prefix}__net_displacement"]=np.nan;out[f"{prefix}__straightness"]=np.nan
    if np.isfinite(speed).any():
        q20=float(np.nanpercentile(speed,20));q80=float(np.nanpercentile(speed,80));out[f"{prefix}__low_speed_fraction"]=float(np.mean(speed<=q20));out[f"{prefix}__high_speed_fraction"]=float(np.mean(speed>=q80));out[f"{prefix}__speed_p95"]=float(np.nanpercentile(speed,95))
    else:
        out[f"{prefix}__low_speed_fraction"]=np.nan;out[f"{prefix}__high_speed_fraction"]=np.nan;out[f"{prefix}__speed_p95"]=np.nan
    return speed


def resample_uniform(x: np.ndarray,t: np.ndarray,max_samples:int=MAX_SPECTRAL_SAMPLES):
    """
    不等間隔の時系列を等間隔にリサンプリングする関数。

    周波数解析や自己相関の前処理として使う。

    Parameters
    ----------
    x : np.ndarray
        時系列値。

    t : np.ndarray
        各点の時刻 [秒]。

    max_samples : int, default MAX_SPECTRAL_SAMPLES
        出力サンプル数の上限。

    Returns
    -------
    tuple[np.ndarray, float] | tuple[None, None]
        (resampled, fs) または (None, None)。
          - resampled : 等間隔にリサンプリングされた値
          - fs        : 推定サンプリング周波数 [Hz]

    Notes
    -----
    - 有効サンプルが 16 未満の場合は (None, None)。
    - 時刻が単調増加でなければソートする。
    - 時刻の重複は unique で除去する。
    - サンプリング間隔は中央値から推定する。
    - 補間は線形（interp1d）。
    - 出力サンプル数は max_samples と最低 32 の間で制限される。
    """
    x=np.asarray(x,dtype=np.float64);t=np.asarray(t,dtype=np.float64);ok=np.isfinite(x)&np.isfinite(t)
    if ok.sum()<16:return None,None
    tt=t[ok];xx=x[ok];order=np.argsort(tt);tt=tt[order];xx=xx[order]
    tt_unique,idx=np.unique(tt,return_index=True);xx=xx[idx]
    if len(tt_unique)<16 or tt_unique[-1]<=tt_unique[0]:return None,None
    dt=float(np.median(np.diff(tt_unique)));fs=1.0/dt if dt>0 else np.nan
    if not np.isfinite(fs) or fs<=0:return None,None
    n=min(max_samples,max(32,int(round((tt_unique[-1]-tt_unique[0])*fs))+1));tu=np.linspace(tt_unique[0],tt_unique[-1],n);fn=interp1d(tt_unique,xx,kind="linear",bounds_error=False,fill_value=(xx[0],xx[-1]));return np.asarray(fn(tu),dtype=np.float64),fs


def spectral_features(out:dict[str,Any],prefix:str,x:np.ndarray,t:np.ndarray)->None:
    """
    時系列の周波数領域特徴量を計算する関数。

    等間隔リサンプリング → トレンド除去 → ピリオドグラム →
    dominant freq / centroid / bandwidth / entropy / bandpower を追加。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    x : np.ndarray
        時系列値。

    t : np.ndarray
        各点の時刻 [秒]。

    Returns
    -------
    None
        out を直接更新する。

    Notes
    -----
    - リサンプリングに失敗した場合は何もしない。
    - 正の周波数のみを使用する（DC 成分を除外）。
    - パワーは合計で正規化して確率分布にする。
    - 帯域パワーは FREQ_BANDS で定義された帯域ごとに計算。
    - スペクトルエントロピーは log(n) で正規化する。
    """
    xu,fs=resample_uniform(x,t)
    if xu is None:return
    xu=signal.detrend(xu)
    if np.allclose(xu,0):return
    f,pxx=signal.periodogram(xu,fs=fs,scaling="density");pos=f>0;fp=f[pos];pp=pxx[pos]
    if len(pp)==0 or np.sum(pp)<=0:return
    ps=pp/np.sum(pp);di=int(np.argmax(pp));cent=float(np.sum(fp*ps));bw=float(np.sqrt(np.sum(((fp-cent)**2)*ps)));ent=float(-np.sum(ps*np.log(ps+1e-12))/np.log(len(ps)))
    out[f"{prefix}__spectral__dominant_freq_hz"]=float(fp[di]);out[f"{prefix}__spectral__centroid_hz"]=cent;out[f"{prefix}__spectral__bandwidth_hz"]=bw;out[f"{prefix}__spectral__entropy"]=ent;out[f"{prefix}__spectral__dominant_power_ratio"]=float(pp[di]/np.sum(pp));out[f"{prefix}__spectral__total_power"]=float(np.sum(pp))
    for lo,hi in FREQ_BANDS:
        m=fp>=lo
        if np.isfinite(hi):m &= fp<hi
        out[f"{prefix}__spectral__bandpower_{lo:g}_{hi:g}hz"]=float(np.sum(pp[m])) if np.any(m) else 0.0


def autocorr_features(out:dict[str,Any],prefix:str,x:np.ndarray,t:np.ndarray,max_lag_sec:float=5.0)->None:
    """
    自己相関に基づく周期性特徴を計算する関数。

    最大ピーク、そのラグ・周波数、および特定ラグ（0.5〜5 秒）の値を追加。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    x : np.ndarray
        時系列値。

    t : np.ndarray
        各点の時刻 [秒]。

    max_lag_sec : float, default 5.0
        自己相関を計算する最大ラグ [秒]。

    Returns
    -------
    None
        out を直接更新する。

    Notes
    -----
    - 自己相関は分散で正規化する（[-1, 1]）。
    - ラグ 0 は必ず 1.0 なので除外してピークを探す。
    - ピークが無い場合は関連キーを追加しない（NaN も書かない）。
    - 特定ラグ（0.5, 1, 2, 3, 5 秒）の値も記録。
    """
    xu,fs=resample_uniform(x,t)
    if xu is None or len(xu)<20:return
    z=xu-np.mean(xu);var=float(np.dot(z,z))
    if var<=1e-12:return
    ac=signal.correlate(z,z,mode="full")[len(z)-1:]/var;maxlag=min(len(ac)-1,int(max_lag_sec*fs));seg=ac[1:maxlag+1]
    if len(seg)==0:return
    peaks,_=signal.find_peaks(seg)
    if len(peaks):
        pk=peaks[np.argmax(seg[peaks])];lag=pk+1;out[f"{prefix}__autocorr__peak"]=float(seg[pk]);out[f"{prefix}__autocorr__peak_lag_sec"]=float(lag/fs);out[f"{prefix}__autocorr__peak_frequency_hz"]=float(fs/lag)
    for sec in (0.5,1.0,2.0,3.0,5.0):
        lag=int(round(sec*fs));out[f"{prefix}__autocorr__lag_{sec:g}s"]=float(ac[lag]) if lag<len(ac) else np.nan


def permutation_entropy(x:np.ndarray,order:int=3)->float:
    """
    順列エントロピー（Permutation Entropy）を計算する関数。

    時系列のパターンの多様性を測る非線形指標。値が高いほど複雑。

    Parameters
    ----------
    x : np.ndarray
        時系列値。

    order : int, default 3
        順列の長さ（埋め込み次元）。

    Returns
    -------
    float
        正規化された順列エントロピー [0, 1]。計算不能なら NaN。

    Notes
    -----
    - サンプル数が order + 2 未満の場合は NaN。
    - サンプル数が多い場合は MAX_ENTROPY_SAMPLES に間引く。
    - パターンは argsort で取得し、出現頻度からエントロピーを計算。
    - log(order!) で正規化する。
    - mergesort により、同じ値がある場合の順序を一貫させる。
    """
    x=finite(x)
    if len(x)<order+2:return np.nan
    if len(x)>MAX_ENTROPY_SAMPLES:x=x[np.linspace(0,len(x)-1,MAX_ENTROPY_SAMPLES).astype(int)]
    counts={}
    for i in range(len(x)-order+1):
        p=tuple(np.argsort(x[i:i+order],kind="mergesort"));counts[p]=counts.get(p,0)+1
    c=np.asarray(list(counts.values()),dtype=np.float64);p=c/c.sum();return float(-np.sum(p*np.log(p+1e-12))/np.log(math.factorial(order)))


def sample_entropy(x:np.ndarray,m:int=2,r_ratio:float=0.2)->float:
    """
    サンプルエントロピー（Sample Entropy）を計算する関数。

    時系列の規則性・予測可能性を測る非線形指標。値が低いほど規則的。

    Parameters
    ----------
    x : np.ndarray
        時系列値。

    m : int, default 2
        埋め込み次元。

    r_ratio : float, default 0.2
        許容誤差 r を標準偏差の何倍にするか。

    Returns
    -------
    float
        サンプルエントロピー。計算不能なら NaN。

    Notes
    -----
    - サンプル数が 50 未満の場合は NaN。
    - サンプル数が多い場合は 800 に間引く。
    - 標準偏差が 0 の場合は 0.0 を返す。
    - 計算量は O(n^2) のため、サンプル数を制限している。
    - チェビシェフ距離（最大絶対差）で類似判定する。
    - 自己マッチは除外する（arr[i+1:]）。
    """
    x=finite(x)
    if len(x)<50:return np.nan
    if len(x)>800:x=x[np.linspace(0,len(x)-1,800).astype(int)]
    sd=float(np.std(x));
    if sd<=1e-12:return 0.0
    r=r_ratio*sd
    def count(mm):
        arr=np.lib.stride_tricks.sliding_window_view(x,mm);c=0
        for i in range(len(arr)-1):c+=int(np.sum(np.max(np.abs(arr[i+1:]-arr[i]),axis=1)<=r))
        return c
    b=count(m);a=count(m+1)
    return float(-np.log(a/b)) if a>0 and b>0 else np.nan


def hjorth_features(out:dict[str,Any],prefix:str,x:np.ndarray)->None:
    """
    Hjorth パラメータ（activity, mobility, complexity）を計算する関数。

    時間領域の信号複雑度指標。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    x : np.ndarray
        時系列値。

    Returns
    -------
    None
        out を直接更新する。

    Notes
    -----
    - activity : 分散（信号のパワー）
    - mobility : 一次微分の分散 / 分散 の平方根
    - complexity : mobility の比（二次微分の mobility / 一次微分の mobility）
    - サンプル数が 10 未満の場合は何もしない。
    - ゼロ除算防止のため、分母が 1e-12 以下の場合は NaN。
    """
    x=finite(x)
    if len(x)<10:return
    d1=np.diff(x);d2=np.diff(d1);v0=float(np.var(x));v1=float(np.var(d1));v2=float(np.var(d2));mob=math.sqrt(v1/v0) if v0>1e-12 else np.nan;mob2=math.sqrt(v2/v1) if v1>1e-12 else np.nan;comp=mob2/mob if np.isfinite(mob) and mob>1e-12 else np.nan
    out[f"{prefix}__hjorth__activity"]=v0;out[f"{prefix}__hjorth__mobility"]=mob;out[f"{prefix}__hjorth__complexity"]=comp


def temporal_features(out:dict[str,Any],prefix:str,x:np.ndarray)->None:
    """
    時間領域の非線形特徴量をまとめて計算する関数。

    順列エントロピー、サンプルエントロピー、Hjorth パラメータを
    一度に out に追加する。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    x : np.ndarray
        時系列値。

    Returns
    -------
    None
        out を直接更新する。
    """
    out[f"{prefix}__permutation_entropy"]=permutation_entropy(x);out[f"{prefix}__sample_entropy"]=sample_entropy(x);hjorth_features(out,prefix,x)


def group_mean(points:np.ndarray,indices:list[int])->np.ndarray:
    """
    指定された関節インデックス群の平均位置を各フレームで計算する関数。

    Parameters
    ----------
    points : np.ndarray
        全関節の位置。shape = (n, NUM_JOINTS, 3)。

    indices : list[int]
        平均を取る関節のインデックスリスト。

    Returns
    -------
    np.ndarray
        各フレームの平均位置。shape = (n, 3)。

    Notes
    -----
    - 各フレームで有効な（有限な）関節のみを平均する。
    - 有効な関節が無いフレームは NaN。
    - indices が空の場合はすべて NaN。
    - 各関節は 3 次元すべてが有限でなければ無効とみなす。
    """
    out=np.full((len(points),3),np.nan)
    if not indices:return out
    for i in range(len(points)):
        v=points[i,indices];ok=np.all(np.isfinite(v),axis=1)
        if np.any(ok):out[i]=np.mean(v[ok],axis=0)
    return out


def normalized_pose(points:np.ndarray,root:np.ndarray,scale:np.ndarray)->np.ndarray:
    """
    姿勢をルート関節で平行移動し、スケールで正規化する関数。

    Parameters
    ----------
    points : np.ndarray
        全関節の位置。shape = (n, NUM_JOINTS, 3)。

    root : np.ndarray
        ルート関節の位置。shape = (n, 3)。

    scale : np.ndarray
        正規化スケール。shape = (n,)。

    Returns
    -------
    np.ndarray
        正規化された姿勢。shape = (n, NUM_JOINTS, 3)。

    Notes
    -----
    - 各フレームで root を引いて平行移動。
    - scale が無効（NaN / 0 以下）の場合は NaN。
    - ブロードキャストにより全フレームを一度に処理する。
    """
    s=np.where(np.isfinite(scale)&(scale>1e-12),scale,np.nan);return (points-root[:,None,:])/s[:,None,None]


def pca_pose_features(out:dict[str,Any],prefix:str,points:np.ndarray,root:np.ndarray)->None:
    """
    全身姿勢の PCA 複雑度を計算する関数。

    ルート関節で平行移動した姿勢を平坦化し、SVD で主成分分析する。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    points : np.ndarray
        全関節の位置。shape = (n, NUM_JOINTS, 3)。

    root : np.ndarray
        ルート関節の位置。shape = (n, 3)。

    Returns
    -------
    None
        out を直接更新する。

    Notes
    -----
    - 各有効フレームを 1 サンプルとして SVD を適用。
    - 上位 8 主成分の寄与率を記録。
    - effective_dimension は (Σλ)^2 / Σλ^2 で計算。
    - 有効サンプルが 10 未満の場合は何もしない。
    - スケーリングは行わない（SVD が分散を吸収するため）。
    """
    z=points-root[:,None,:];x=z.reshape(len(z),-1);ok=np.all(np.isfinite(x),axis=1);x=x[ok]
    if len(x)<10:return
    x=x-x.mean(axis=0,keepdims=True);_,s,_=np.linalg.svd(x,full_matrices=False);eig=s*s;ratio=eig/eig.sum() if eig.sum()>0 else np.zeros_like(eig)
    for i in range(min(8,len(ratio))):out[f"{prefix}__pca__pc{i+1}_explained_variance"]=float(ratio[i])
    out[f"{prefix}__pca__effective_dimension"]=float(eig.sum()**2/np.sum(eig**2)) if np.sum(eig**2)>0 else np.nan


def source_fraction(out:dict[str,Any],src:np.ndarray,prefix:str)->None:
    """
    キーポイントの来歴ラベル（source）の出現比率を計算する関数。

    各ラベルの割合を計算し、品質管理（QC）指標として使う。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    src : np.ndarray
        来歴ラベルの配列。shape = (n_frames, NUM_KPTS)。

    prefix : str
        特徴量名の接頭辞。

    Returns
    -------
    None
        out を直接更新する。

    Notes
    -----
    - src は 1 次元に平坦化してから集計する。
    - 実際に出現するラベルと、標準ラベルセットの両方を記録する。
    - 既に out に同じキーがあればスキップする（重複防止）。
    - 空配列の場合はすべて NaN。
    """
    flat=src.reshape(-1)
    labels=sorted(set(map(str,flat.tolist()))) if flat.size else []
    for label in labels + ["measurement","interpolated","held","estimated","outlier_corrected","weak_blend","structural_fallback","missing"]:
        if label in out: continue
        out[f"{prefix}__source_fraction__{label}"]=float(np.mean(flat==label)) if flat.size else np.nan


def coordination_lag(out:dict[str,Any],prefix:str,x:np.ndarray,y:np.ndarray,t:np.ndarray,max_lag_sec:float=2.0)->None:
    """
    2 つの時系列間の相互相関を計算し、最適ラグ（時間ずれ）を求める関数。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    x, y : np.ndarray
        比較する 2 つの時系列。

    t : np.ndarray
        各点の時刻 [秒]。

    max_lag_sec : float, default 2.0
        探索する最大ラグ [秒]。

    Returns
    -------
    None
        out を直接更新する。

    Notes
    -----
    - 両系列を等間隔にリサンプリングしてから比較する。
    - ラグは -maxlag 〜 +maxlag の範囲で探索。
    - 相関係数の絶対値が最大となるラグを採用。
    - best_lag_sec が正なら y が先行、負なら x が先行。
    - 標準偏差が 0 の場合は何もしない。
    """
    xu,fs=resample_uniform(x,t);yu,fs2=resample_uniform(y,t)
    if xu is None or yu is None:return
    n=min(len(xu),len(yu));xu=xu[:n]-np.mean(xu[:n]);yu=yu[:n]-np.mean(yu[:n]);
    if np.std(xu)<=1e-12 or np.std(yu)<=1e-12:return
    maxlag=min(int(max_lag_sec*fs),n//4);best_corr=0.0;best_lag=0
    for lag in range(-maxlag,maxlag+1):
        if lag<0:a,b=xu[:lag],yu[-lag:]
        elif lag>0:a,b=xu[lag:],yu[:-lag]
        else:a,b=xu,yu
        if len(a)<10:continue
        r=float(np.corrcoef(a,b)[0,1]);
        if np.isfinite(r) and abs(r)>abs(best_corr):best_corr=r;best_lag=lag
    out[f"{prefix}__lag_corr__max_abs_corr"]=best_corr;out[f"{prefix}__lag_corr__best_lag_sec"]=float(best_lag/fs)


def event_bouts(out:dict[str,Any],prefix:str,x:np.ndarray,t:np.ndarray)->None:
    """
    信号の「低値/高値」区間（バウト）の特徴量を計算する関数。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    x : np.ndarray
        入力信号（例：速度列）。

    t : np.ndarray
        各点の時刻 [秒]。

    Returns
    -------
    None
        out を直接更新する。

    Notes
    -----
    - 閾値は 25 パーセンタイル（low）と 75 パーセンタイル（high）。
    - バウトは連続するインデックスの塊として検出する（diff > 1 で分割）。
    - 有効サンプルが 4 未満の場合は何もしない。
    - fraction は有効サンプルに対する割合。
    """
    if np.sum(np.isfinite(x))<4:return
    q25=float(np.nanpercentile(x,25));q75=float(np.nanpercentile(x,75))
    for label,mask in (("low",x<=q25),("high",x>=q75)):
        mask=mask&np.isfinite(x);idx=np.flatnonzero(mask)
        out[f"{prefix}__{label}_fraction"]=float(mask.mean())
        if len(idx)==0:out[f"{prefix}__{label}_bout_count"]=0;out[f"{prefix}__{label}_bout_mean_duration_sec"]=np.nan;continue
        split=np.where(np.diff(idx)>1)[0];starts=np.r_[0,split+1];ends=np.r_[split,len(idx)-1];durs=[float(t[idx[e]]-t[idx[s]]) for s,e in zip(starts,ends)]
        out[f"{prefix}__{label}_bout_count"]=len(durs);out[f"{prefix}__{label}_bout_mean_duration_sec"]=float(np.mean(durs))


def add_axis_features(out:dict[str,Any],prefix:str,vec:np.ndarray,t:np.ndarray)->None:
    """
    軸ベクトル（体軸・頭軸など）の向き・長さ・角運動を計算する関数。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    vec : np.ndarray
        軸ベクトル列。shape = (n, 3)。

    t : np.ndarray
        各点の時刻 [秒]。

    Returns
    -------
    None
        out を直接更新する。

    Notes
    -----
    - elevation（仰角）は Z 軸とのなす角 [度]。
    - yaw（方位角）は XY 平面での角度 [度]。
    - 角速度はフレーム間の角度変化を dt で割って計算。
    - dt が 0 以下の場合は NaN。
    - 角加速度は角速度の時間微分。
    - 角変位はフレーム間の角度変化そのもの。
    """
    u=unit_vector(vec);add_stats(out,f"{prefix}__unit_x",u[:,0]);add_stats(out,f"{prefix}__unit_y",u[:,1]);add_stats(out,f"{prefix}__unit_z",u[:,2]);add_stats(out,f"{prefix}__length",norm_rows(vec));
    elev=np.degrees(np.arcsin(np.clip(u[:,2],-1,1)));yaw=np.degrees(np.arctan2(u[:,1],u[:,0]));add_stats(out,f"{prefix}__elevation_deg",elev);add_stats(out,f"{prefix}__yaw_deg",yaw)
    if len(u)>=2:
        step_ang=np.full(len(u),np.nan);step_ang[1:]=angle_between_vectors(u[1:],u[:-1]);d=np.diff(t,prepend=t[0]);d=np.where(d>0,d,np.nan);w=step_ang/d;alpha=np.gradient(w,t) if len(t)>=3 else np.full(len(t),np.nan);add_stats(out,f"{prefix}__angular_velocity_deg_s",w);add_stats(out,f"{prefix}__angular_acceleration_deg_s2",alpha);add_stats(out,f"{prefix}__angular_displacement_deg",step_ang)


# ============================================================
# Human feature extraction
# ============================================================
# ============================================================
# 位置・移動（2026-10-01 追加. 犬の feature_extractor_3dpose_dog.py と同じ定義）
# ============================================================
# RTMW3D の 3D は骨盤を原点とした相対座標で, 部屋の中の移動を含まない. 2D キーポイントと BBox から位置を復元する.
#   human3d__loc2d__*  画像上の位置（0〜1）と開始時からの移動
#   human3d__loc3d__*  推定 3D 並進: 横位置［体幹長］= (u - 画像中心) / 体幹長の画素数, 奥行き変化 = log(L0 / L)
HUMAN_LOC_BODY_JOINTS = [5, 6, 11, 12]                     # 両肩・両股関節
HUMAN_LOC_SCALE_BONES = [(5, 11), (6, 12), (11, 13), (12, 14), (13, 15), (14, 16), (5, 7), (6, 8), (5, 6), (11, 12)]


def location_features_human(out: dict[str, Any], series: dict[str, Any]) -> None:
    from feature_extractor_3dpose_dog import (LOC_POS_SMOOTH_FRAMES, LOC_SCALE_SMOOTH_FRAMES, _first_valid,
                                              _rolling_median, _track_features)
    k2 = np.asarray(series.get("kp2d"), dtype=np.float64)
    W, H = float(series.get("width", np.nan)), float(series.get("height", np.nan))
    if k2.ndim != 3 or not (np.isfinite(W) and np.isfinite(H)):
        return
    t = np.asarray(series["timestamp"], dtype=np.float64)
    bb = np.asarray(series.get("bbox"), dtype=np.float64)
    with np.errstate(all="ignore"):
        body = np.nanmean(k2[:, HUMAN_LOC_BODY_JOINTS, :], axis=1)
        bbox_c = np.column_stack([(bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2])
    body = _rolling_median(body, LOC_POS_SMOOTH_FRAMES)
    bbox_c = _rolling_median(bbox_c, LOC_POS_SMOOTH_FRAMES)
    for name, p in (("body_center", body), ("bbox_center", bbox_c)):
        _track_features(out, f"human3d__loc2d__{name}", {"x": p[:, 0] / W, "y": p[:, 1] / H}, t)
    cont = np.asarray(series["continuous"], dtype=np.float64)
    ratios = []
    for a, b in HUMAN_LOC_SCALE_BONES:
        l3m = np.nanmedian(pair_distance(cont[:, a], cont[:, b]))
        if np.isfinite(l3m) and l3m > 1e-9:
            ratios.append(np.linalg.norm(k2[:, a] - k2[:, b], axis=1) / l3m)
    if not ratios:
        return
    with np.errstate(all="ignore"):
        sc = _rolling_median(np.nanmedian(np.vstack(ratios), axis=0)[:, None], LOC_SCALE_SMOOTH_FRAMES)[:, 0]
        torso = pair_distance((cont[:, 5] + cont[:, 6]) / 2, (cont[:, 11] + cont[:, 12]) / 2)
    torso_m = np.nanmedian(torso)
    if not (np.isfinite(torso_m) and torso_m > 1e-9):
        return
    body_px = np.where(sc * torso_m > 1.0, sc * torso_m, np.nan)
    out["human3d__loc3d__valid_scale_fraction"] = float(np.mean(np.isfinite(body_px)))
    add_stats(out, "human3d__loc3d__torso_length_px", body_px)
    lateral = (body[:, 0] - W / 2) / body_px
    vertical = (body[:, 1] - H / 2) / body_px
    log_depth = np.log(_first_valid(body_px) / body_px)
    _track_features(out, "human3d__loc3d", {"lateral_bl": lateral, "vertical_bl": vertical, "log_depth": log_depth}, t)
    _track_features(out, "human3d__loc3d_plane", {"lateral_bl": lateral, "log_depth": log_depth}, t)


def extract_human_features(series:dict[str,Any],fallback_fps:float=30.0)->dict[str,Any]:
    """
    ヒトの 3D 姿勢時系列から、運動学的特徴量を最大限に抽出する関数。

    133 関節の 3D 位置・速度・加速度・ジャーク、骨長、関節角度、
    体軸・頭軸の向き、左右対称性、歩容協調、周波数領域特徴、
    非線形時系列特徴、PCA 複雑度など、多面的な特徴量を計算する。

    Parameters
    ----------
    series : dict[str, Any]
        stack_track の戻り値。以下のキーを含む：
          - "timestamp"      : 各フレームの時刻 [秒]
          - "continuous"     : 連続系列 (n, 133, 3)
          - "raw"            : 生系列 (n, 133, 3)
          - "source"         : 来歴ラベル (n, 133)
          - "confidence"     : 信頼度 (n, 133)
          - "detected"       : 検出されたか (n,)
          - "tracking_valid" : トラッキングが有効か (n,)
          - "fps"            : FPS

    fallback_fps : float, default 30.0
        series に有効な FPS が無い場合に使う値。

    Returns
    -------
    dict[str, Any]
        特徴量を格納した辞書。キーは "human3d__..." の形式。
        主なカテゴリ：
          - 基本メタ情報（n_frames, fps, duration_sec など）
          - 関節位置統計（joint, joint_raw, normalized_pose）
          - 関節運動学（speed, acceleration, jerk, path_length など）
          - 骨長（bone, bone_normalized）
          - 解剖学的距離（distance）
          - 関節角度（angle, angular_velocity, ROM）
          - 中心・軸（center, axis）
          - グループ分散・運動（spread, group）
          - 対称性（symmetry）
          - 協調（coordination）
          - 姿勢複雑度（pose_complexity）

    Notes
    -----
    - 座標は RTMW3D-X の root-relative なモデル座標であり、
      物理メートルや絶対世界座標とは限らない。
    - root は hip_center、scale は torso 長（肩中心-腰中心間距離）。
    - 133 関節すべてに FFT を適用すると列数が膨大になるため、
      代表的な関節のみ周波数特徴を計算する。
    - すべての統計は NaN 安全に処理される。
    """
    t=np.asarray(series["timestamp"],dtype=np.float64);cont=np.asarray(series["continuous"],dtype=np.float64);raw=np.asarray(series["raw"],dtype=np.float64);src=np.asarray(series["source"],dtype=object);conf=np.asarray(series["confidence"],dtype=np.float64);det=np.asarray(series["detected"],dtype=bool);track_valid=np.asarray(series["tracking_valid"],dtype=bool)
    fps=float(series.get("fps",np.nan));fps=fps if np.isfinite(fps) and fps>0 else fallback_fps;n=len(t);out:dict[str,Any]={}
    out["human3d__n_frames"]=n;out["human3d__fps"]=fps;out["human3d__duration_sec"]=float(t[-1]-t[0]) if n>1 else 0.0;out["human3d__detected_frame_fraction"]=float(np.mean(det)) if n else np.nan;out["human3d__tracking_valid_fraction"]=float(np.mean(track_valid)) if n else np.nan
    out["human3d__raw_valid_frame_fraction"]=float(np.mean(np.any(np.all(np.isfinite(raw),axis=2),axis=1))) if n else np.nan;out["human3d__continuous_valid_frame_fraction"]=float(np.mean(np.any(np.all(np.isfinite(cont),axis=2),axis=1))) if n else np.nan;source_fraction(out,src,"human3d");add_stats(out,"human3d__confidence_all_joints",conf.reshape(-1))

    # Coordinates / raw coordinates for all 133 joints.
    for j,name in enumerate(KEYPOINT_NAMES):
        for d,axis in enumerate(("x","y","z")):
            add_stats(out,f"human3d__joint__{name}__{axis}",cont[:,j,d]);add_stats(out,f"human3d__joint_raw__{name}__{axis}",raw[:,j,d])

    # Anatomical centers and normalization.
    shoulder_center=group_mean(cont,[5,6]);hip_center=group_mean(cont,[11,12]);body_center=(shoulder_center+hip_center)/2.0;nose=cont[:,0];root=hip_center;torso=pair_distance(shoulder_center,hip_center);scale=np.where(np.isfinite(torso)&(torso>1e-9),torso,np.nan);norm_pose=normalized_pose(cont,root,scale)
    for j,name in enumerate(KEYPOINT_NAMES):
        for d,axis in enumerate(("x","y","z")): add_stats(out,f"human3d__normalized_pose__{name}__{axis}",norm_pose[:,j,d])

    # Per-joint kinematics. 133 joints => intentionally no FFT on every joint to avoid enormous redundant columns.
    speeds:dict[str,np.ndarray]={}
    for j,name in enumerate(KEYPOINT_NAMES):
        sp=trajectory_features(out,f"human3d__joint__{name}",cont[:,j,:],t);speeds[name]=sp

    # Body17 bones.
    for name,a,b in BODY17_EDGES:
        d=pair_distance(cont[:,a],cont[:,b]);add_stats(out,f"human3d__bone__{name}",d);ref=np.nanmedian(torso);add_stats(out,f"human3d__bone_normalized__{name}",d/ref if np.isfinite(ref) and ref>0 else np.full_like(d,np.nan))

    # Additional distances.
    relations=[
        ("shoulder_width",5,6),("hip_width",11,12),("wrist_distance",9,10),("ankle_distance",15,16),("eye_distance",1,2),
        ("left_hand_to_left_foot",9,15),("right_hand_to_right_foot",10,16),
        ("left_hand_to_right_foot",9,16),("right_hand_to_left_foot",10,15),
        ("nose_to_shoulder_center",0,None),("nose_to_hip_center",0,None),
    ]
    for name,a,b in relations:
        if b is None:
            target=shoulder_center if name.endswith("shoulder_center") else hip_center;d=pair_distance(cont[:,a],target)
        else:d=pair_distance(cont[:,a],cont[:,b])
        add_stats(out,f"human3d__distance__{name}",d)

    # Angles / ROM / angular dynamics.
    for name,a,b,c in ANGLES:
        ang=angle_3d(cont[:,a],cont[:,b],cont[:,c]);add_stats(out,f"human3d__angle__{name}",ang);omega=np.gradient(ang,t) if n>=3 else np.full(n,np.nan);alpha=np.gradient(omega,t) if n>=3 else np.full(n,np.nan);add_stats(out,f"human3d__angle__{name}__angular_velocity_deg_s",omega);add_stats(out,f"human3d__angle__{name}__angular_acceleration_deg_s2",alpha);out[f"human3d__angle__{name}__rom_deg"]=float(np.nanmax(ang)-np.nanmin(ang)) if np.isfinite(ang).any() else np.nan

    # Centers and whole-body trajectories.
    groups={"body17":BODY17,"upper_body":UPPER_BODY,"lower_body":LOWER_BODY,"feet":FEET,"face":FACE,"hands":HANDS}
    for name,pts in (("body_center",body_center),("shoulder_center",shoulder_center),("hip_center",hip_center),("nose",nose)):
        sp=trajectory_features(out,f"human3d__center__{name}",pts,t);spectral_features(out,f"human3d__center__{name}__speed",sp,t);autocorr_features(out,f"human3d__center__{name}__speed",sp,t);temporal_features(out,f"human3d__center__{name}__speed",sp);event_bouts(out,f"human3d__center__{name}__speed",sp,t)

    # Orientation axes.
    axes={
        "torso_axis":shoulder_center-hip_center,
        "shoulder_axis":cont[:,6]-cont[:,5],
        "hip_axis":cont[:,12]-cont[:,11],
        "head_axis":nose-shoulder_center,
        "left_arm_axis":cont[:,9]-cont[:,5],
        "right_arm_axis":cont[:,10]-cont[:,6],
        "left_leg_axis":cont[:,15]-cont[:,11],
        "right_leg_axis":cont[:,16]-cont[:,12],
    }
    for name,vec in axes.items():add_axis_features(out,f"human3d__axis__{name}",vec,t)
    rel=angle_between_vectors(axes["torso_axis"],axes["head_axis"]);add_stats(out,"human3d__orientation__torso_head_angle_deg",rel)

    # Group spread, motion, spectral and entropy features.
    for gname,idxs in groups.items():
        gp=group_mean(cont,idxs)
        relp=cont[:,idxs]-gp[:,None,:];spread=np.nanmean(norm_rows(relp.reshape(-1,3)).reshape(n,len(idxs)),axis=1);add_stats(out,f"human3d__spread__{gname}",spread)
        gs=trajectory_features(out,f"human3d__group__{gname}",gp,t);spectral_features(out,f"human3d__group__{gname}__speed",gs,t);autocorr_features(out,f"human3d__group__{gname}__speed",gs,t);temporal_features(out,f"human3d__group__{gname}__speed",gs);event_bouts(out,f"human3d__group__{gname}__speed",gs,t)

    # Spectral / nonlinear features for representative fine-grained signals.
    representative=("left_wrist","right_wrist","left_ankle","right_ankle","nose","left_elbow","right_elbow","left_knee","right_knee")
    for name in representative:
        sig=speeds[name];spectral_features(out,f"human3d__joint__{name}__speed",sig,t);autocorr_features(out,f"human3d__joint__{name}__speed",sig,t);temporal_features(out,f"human3d__joint__{name}__speed",sig);event_bouts(out,f"human3d__joint__{name}__speed",sig,t)

    # Bilateral symmetry.
    symmetry=[
        ("upper_arm",5,7,6,8),("forearm",7,9,8,10),("thigh",11,13,12,14),("shank",13,15,14,16),
        ("hand_to_shoulder",5,9,6,10),("foot_to_hip",11,15,12,16),
    ]
    for name,a1,b1,a2,b2 in symmetry:
        l=pair_distance(cont[:,a1],cont[:,b1]);r=pair_distance(cont[:,a2],cont[:,b2]);add_stats(out,f"human3d__symmetry__{name}__difference",l-r);add_stats(out,f"human3d__symmetry__{name}__abs_difference",np.abs(l-r));add_stats(out,f"human3d__symmetry__{name}__ratio",l/np.where(np.abs(r)>1e-12,r,np.nan))

    # Bilateral velocity coordination.
    pairs=[("wrist",speeds["left_wrist"],speeds["right_wrist"]),("ankle",speeds["left_ankle"],speeds["right_ankle"]),("elbow",speeds["left_elbow"],speeds["right_elbow"]),("knee",speeds["left_knee"],speeds["right_knee"]),("shoulder",speeds["left_shoulder"],speeds["right_shoulder"]),("hip",speeds["left_hip"],speeds["right_hip"])]
    for label,x,y in pairs:
        ok=np.isfinite(x)&np.isfinite(y);out[f"human3d__coordination__{label}__speed_corr"]=float(np.corrcoef(x[ok],y[ok])[0,1]) if ok.sum()>=3 and np.std(x[ok])>0 and np.std(y[ok])>0 else np.nan;coordination_lag(out,f"human3d__coordination__{label}",x,y,t,2.0)

    # Cross-body motion coordination.
    reps={"left_hand":speeds["left_wrist"],"right_hand":speeds["right_wrist"],"left_foot":speeds["left_ankle"],"right_foot":speeds["right_ankle"],"head":speeds["nose"],"left_elbow":speeds["left_elbow"],"right_elbow":speeds["right_elbow"]}
    for i,(an,ax) in enumerate(reps.items()):
        for bn,bx in list(reps.items())[i+1:]:
            ok=np.isfinite(ax)&np.isfinite(bx);r=float(np.corrcoef(ax[ok],bx[ok])[0,1]) if ok.sum()>=3 and np.std(ax[ok])>0 and np.std(bx[ok])>0 else np.nan;out[f"human3d__coordination__{an}__{bn}__speed_corr"]=r

    # Pose-space PCA complexity.
    pca_pose_features(out,"human3d__pose_complexity",cont,hip_center)

    # 3D body trajectory curvature is informative but remains model-coordinate curvature, not calibrated locomotion.
    vb,ab,jb=derivative_series(body_center,t);cross=np.linalg.norm(np.cross(vb[:-1],vb[1:]),axis=1) if n>2 else np.array([]);den=np.maximum(norm_rows(vb[:-1])**3,1e-12) if n>2 else np.array([]);curv=cross/den if n>2 else np.array([]);add_stats(out,"human3d__body_center__curvature",curv);add_stats(out,"human3d__body_center__jerk",norm_rows(jb))

    location_features_human(out, series)
    return out



# ============================================================
# Excel
# ============================================================
def _feature_category(name: str) -> str:
    if name.startswith("human3d__joint_raw__"): return "raw_joint_position"
    if name.startswith("human3d__joint__"): return "joint_kinematics"
    if name.startswith("human3d__normalized_pose__"): return "normalized_pose"
    if name.startswith("human3d__bone_normalized__"): return "normalized_bone"
    if name.startswith("human3d__bone__"): return "bone_geometry"
    if name.startswith("human3d__angle__"): return "joint_angle"
    if name.startswith("human3d__axis__"): return "orientation"
    if name.startswith("human3d__spread__"): return "pose_spread"
    if name.startswith("human3d__group__"): return "group_kinematics"
    if name.startswith("human3d__coordination__"): return "coordination"
    if name.startswith("human3d__symmetry__"): return "symmetry"
    if "__pca__" in name: return "pose_complexity"
    if "__spectral__" in name: return "frequency_domain"
    if "__autocorr__" in name: return "autocorrelation"
    if "__entropy" in name or "__hjorth__" in name: return "nonlinear_time_series"
    if "__source_fraction__" in name or name.startswith("human3d__confidence"): return "provenance_qc"
    return "metadata_or_other"

def _write_feature_sheet(writer, df: pd.DataFrame, sheet_name: str, max_columns: int) -> None:
    import copy
    key_cols = [c for c in ("session", "phase", "camera", "track_id", "result", "source_file", "status",
                            "participant_annotated", "participant_frame_ratio", "participant_absent_ratio",
                            "participant_tracking_error_ratio", "participant_unannotated_ratio",
                            "selected_camera", "selected_untracked_ratio", "selected_switch_count",
                            "camera_candidates") if c in df.columns]
    feature_cols = [c for c in df.columns if c not in key_cols]
    room = max(1, max_columns - len(key_cols))
    chunks = [feature_cols[i:i + room] for i in range(0, len(feature_cols), room)] or [[]]
    for chunk_idx, chunk in enumerate(chunks, 1):
        name = sheet_name if len(chunks) == 1 else f"{sheet_name}_{chunk_idx:02d}"
        df[key_cols + chunk].to_excel(writer, sheet_name=name, index=False)
        ws = writer.book[name]
        ws.freeze_panes = "A2"
        if ws.max_row > 1: ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
                    font = copy.copy(cell.font)
                    font.bold = True
                    cell.font = font
        for col in ws.columns:
            width = min(max(10, max(len(str(c.value or "")) for c in col[:100]) + 2), 34)
            ws.column_dimensions[col[0].column_letter].width = width

def write_workbook(df: pd.DataFrame, output: Path, max_columns_per_sheet: int = 14000) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    df = drop_time_features(df)
    cameras = ["web", "zed", "gopro", "camera", "unknown"]
    # track_id は 1 / 2 / "participant" が混ざるので、集計と並べ替えは文字列で行う
    summary = df.assign(track_id=df["track_id"].astype(str)).groupby(["camera", "track_id", "status"], dropna=False).size().reset_index(name="rows") if not df.empty else pd.DataFrame()
    catalog = pd.DataFrame({"feature_name": list(df.columns), "category": [_feature_category(str(c)) for c in df.columns]})
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        catalog.to_excel(writer, sheet_name="feature_catalog", index=False)
        for cam in cameras:
            sub = df[df["camera"] == cam].copy()
            if not sub.empty: sub = sub.sort_values(["session", "phase", "source_file", "track_id"], key=lambda c: c.astype(str)).reset_index(drop=True)
            _write_feature_sheet(writer, sub, cam, max_columns_per_sheet)
        # 選んだカメラの参加者行をカメラをまたいで 1 枚にまとめる (検定はこのシートを使う)
        par = df[df["track_id"].astype(str) == "participant"]
        if not par.empty:
            par = par.sort_values(["session", "phase"]).reset_index(drop=True)
            _write_feature_sheet(writer, par, "participant", max_columns_per_sheet)


# ============================================================
# Dataset
# ============================================================
def _process_one(job: tuple) -> list[dict[str, Any]]:
    """1 ファイル（2 人分）の特徴量抽出（並列実行用）. fps は manifest から読む（JSON 本体はリストでメタ情報なし）."""
    i, n, item, result, fallback_fps, skip_errors, session_excel = job
    p = item["path"]
    print(f"[HUMAN {i}/{n}] {item['session']} | {item['phase']} | {item['camera']} | {p.name}", flush=True)
    base = {"session": item["session"], "phase": item["phase"], "camera": item["camera"], "result": result,
            "source_file": p.name, **item.get("selection", {})}
    try:
        tracks = load_human_json(p)
        fps = _manifest_video(p)["fps"]
        # PERSON_ID_SWITCH に記録があれば、参加者を追った 1 行 (track_id="participant") だけを出す
        fidx = np.asarray([r["frame_idx"] for r in tracks[1]], dtype=np.int64)
        ids = participant_track_ids(load_switch_table(session_excel), item["session"], item["phase"], item["camera"], fidx)
        tids: list[Any] = [1, 2]
        if ids is not None:
            tracks["participant"] = participant_track(tracks, ids); tids = ["participant"]
        qc = coverage_summary(ids)
        rows = []
        for tid in tids:
            series = stack_track(tracks[tid]); series["fps"] = fps
            rows.append({**base, "track_id": tid, "status": "success", **qc, **extract_human_features(series, fallback_fps)})
        return rows
    except Exception as exc:
        print(f"[HUMAN ERROR] {p}: {type(exc).__name__}: {exc}", flush=True)
        if not skip_errors:
            raise
        return [{**base, "track_id": tid, "status": f"error: {type(exc).__name__}: {exc}"} for tid in (1, 2)]


def process_dataset(root:Path,output:Path,session_excel:Path,session:str|None,phase:str|None,direct_json:Path|None,fallback_fps:float,skip_errors:bool,max_columns_per_sheet:int=14000,workers:int=1)->pd.DataFrame:
    mapping=load_session_results(session_excel);files=discover_pose_files(root,session,phase,direct_json)
    # PERSON_ID_SWITCH の記録があるセッションは、選んだカメラ (web か camera) の JSON だけを使う
    table=load_switch_table(session_excel);selections={s:select_camera(table,s) for s in {f["session"] for f in files}}
    if direct_json is None:
        files=[f for f in files if selections[f["session"]] is None or is_selected_file(f,files,selections[f["session"]])]
    for f in files:f["selection"]=selection_qc(selections[f["session"]])
    for s,sel in sorted(selections.items()):
        if sel is not None:print(f"[CAMERA] {s}: {sel['camera']} を使用 ({selection_qc(sel)['camera_candidates']})")
    if not files:raise RuntimeError("No RTMW3D human JSON files found.")
    jobs=[(i,len(files),item,mapping.get((item["session"],item["phase"]),np.nan),fallback_fps,skip_errors,session_excel) for i,item in enumerate(files,1)]
    if workers>1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex: per_file=list(ex.map(_process_one,jobs,chunksize=1))
    else:
        per_file=[_process_one(j) for j in jobs]
    rows=[r for rs in per_file for r in rs]
    df=pd.DataFrame(rows)
    write_workbook(df,output,max_columns_per_sheet=max_columns_per_sheet)
    print(f"[HUMAN] wrote: {output}");print(f"[HUMAN] rows: {len(df)} | columns: {len(df.columns)}")
    return df


def parse_args()->argparse.Namespace:
    ap=argparse.ArgumentParser(description="CRONOS maximum 3D human feature extractor")
    ap.add_argument("--root",default=None);ap.add_argument("--session-excel",default=None);ap.add_argument("--output",default=None,help=f"Excel output; default {OUTPUT_FILENAME}");ap.add_argument("--session",default=None);ap.add_argument("--phase",default=None);ap.add_argument("--json",default=None,help="Direct human RTMW3D JSON");ap.add_argument("--fallback-fps",type=float,default=30.0);ap.add_argument("--skip-errors",action="store_true");ap.add_argument("--max-columns-per-sheet",type=int,default=14000,help="Excel列数上限。複数sheetへ分割して保存");ap.add_argument("--workers",type=int,default=1,help="並列プロセス数（JSON 1 本 約 300 MB のため 4〜6 程度まで）")
    return ap.parse_args()


def main()->int:
    args=parse_args();root=Path(args.root).expanduser().resolve() if args.root else detect_cronos_root();session_excel=Path(args.session_excel).expanduser().resolve() if args.session_excel else detect_session_excel();outdir=detect_output_dir();output=Path(args.output).expanduser().resolve() if args.output else outdir/OUTPUT_FILENAME
    if not root.exists() and args.json is None:raise FileNotFoundError(root)
    process_dataset(root,output,session_excel,args.session,args.phase,Path(args.json).expanduser().resolve() if args.json else None,args.fallback_fps,args.skip_errors,args.max_columns_per_sheet,args.workers);return 0


if __name__=="__main__":raise SystemExit(main())
