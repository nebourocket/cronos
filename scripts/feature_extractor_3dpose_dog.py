#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRONOS: Maximum 3D dog kinematic feature extractor
====================================================

犬の 3D 姿勢推定（FMPose3D）の JSON から、運動学的特徴量を最大限に抽出する
スクリプト。

Input
-----
    *_dog_pose_fmpose3d.json

Primary series
--------------
    frames[*]["keypoints_3d_world"]

Secondary series
----------------
    frames[*]["keypoints_3d_world_raw"]
    frames[*]["keypoint_3d_world_source"]

Output
------
    3d_dog.xlsx

    ワークブックは 1 ビデオ = 1 行で、カメラ別シートを持つ：
        summary, web, zed, gopro, camera, unknown
    さらに、3d_human と同じカメラ (person_id_switch.select_camera でセッションごとに選んだ
    web か camera) の行を "selected" シートにまとめる。検定 (test_3dpose_dog.py) はこのシートを使い、
    犬とヒトを同じカメラ・同じ動画の母集団で比べる。カメラ別シートは感度分析用に残す。

Feature families
----------------
1.  26 関節の 3D 位置統計
2.  raw-vs-continuous のカバレッジと来歴
3.  関節ごとの 3D 速度 / 加速度 / ジャーク
4.  軌道長 / 変位 / 直進性 / 速度バウト
5.  骨長と正規化骨長
6.  解剖学的距離
7.  3D 関節角度、ROM、角速度、角加速度
8.  体 / 頭 / 肩 / 腰 / 尾の向き
9.  グループ分散とグループ運動エネルギー
10. 左右対称性と両側協調
11. 周波数領域特徴
12. 自己相関 / 周期性 / Hjorth パラメータ
13. 順列エントロピー / サンプルエントロピー
14. 全身姿勢の PCA 複雑度
15. 犬特有の肉球 / 歩容 / 尾の特徴
16. 監査 / QC 特徴
17. 位置・移動（2026-10-01 追加）: keypoints_3d_world は体中心からの相対姿勢で部屋の中の移動を
    含まないため, 同じ JSON の 2D キーポイント（SuperAnimal, 画素）と BBox から位置を復元する.
      dog3d__loc2d__*  画像上の位置（x = 画素 x / 画像幅, y = 画素 y / 画像高さ, y は下向き）と
                       開始時からの移動（ViTPose の movement_from_initial と同じ定義）
      dog3d__loc3d__*  推定 3D 並進: 2D と 3D の骨長の比から「1 体長が何画素か」を毎フレーム求め,
                       横位置を体長単位（焦点距離に依らない）, 奥行き変化を log(開始時の画素長 / 現在の画素長)
                       として表す（カメラ校正なし. カメラごとの値）

Important scientific note
-------------------------
FMPose3D の "world" 座標はモデル座標として扱う。このコードは校正済みの
メートル単位を仮定しない。そのため、運動学の単位は
model-coordinate-units per second / per second^2 として報告される
（上流の JSON が物理単位を明示していない限り）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from time_features import drop_time_features  # 試行時間に関係する列は出力しない（2026-10-10）

from person_id_switch import is_selected_file, load_switch_table, select_camera, selection_qc

try:
    from scipy import signal, stats
    from scipy.interpolate import interp1d
except ImportError as exc:
    raise ImportError("scipy is required: uv pip install scipy") from exc


# ============================================================
# Configuration
# ============================================================
PHASES = ["PHASE1", "PHASE2", "PHASE3"]
NUM_JOINTS = 26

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
OUTPUT_FILENAME = "3d_dog.xlsx"

ANIMAL3D_KEYPOINTS = [
    "left_eye", "right_eye", "mouth_mid", "left_front_paw", "right_front_paw",
    "left_back_paw", "right_back_paw", "tail_base", "left_front_thigh",
    "right_front_thigh", "left_back_thigh", "right_back_thigh", "left_shoulder",
    "right_shoulder", "left_front_knee", "right_front_knee", "left_back_knee",
    "right_back_knee", "neck", "tail_end", "left_ear", "right_ear",
    "left_mouth", "right_mouth", "nose", "tail_mid",
]

BONES = [
    ("nose_left_eye", 24, 0), ("nose_right_eye", 24, 1),
    ("left_eye_left_ear", 0, 20), ("right_eye_right_ear", 1, 21),
    ("nose_mouth_mid", 24, 2), ("mouth_mid_left_mouth", 2, 22),
    ("mouth_mid_right_mouth", 2, 23), ("nose_neck", 24, 18),
    ("neck_left_shoulder", 18, 12), ("neck_right_shoulder", 18, 13),
    ("left_shoulder_left_front_thigh", 12, 8), ("right_shoulder_right_front_thigh", 13, 9),
    ("left_front_thigh_left_front_knee", 8, 14), ("right_front_thigh_right_front_knee", 9, 15),
    ("left_front_knee_left_front_paw", 14, 3), ("right_front_knee_right_front_paw", 15, 4),
    ("neck_tail_base", 18, 7), ("tail_base_left_back_thigh", 7, 10),
    ("tail_base_right_back_thigh", 7, 11), ("left_back_thigh_left_back_knee", 10, 16),
    ("right_back_thigh_right_back_knee", 11, 17), ("left_back_knee_left_back_paw", 16, 5),
    ("right_back_knee_right_back_paw", 17, 6), ("tail_base_tail_mid", 7, 25),
    ("tail_mid_tail_end", 25, 19),
]

ANGLES = [
    ("left_front", 12, 8, 14), ("right_front", 13, 9, 15),
    ("left_front_lower", 8, 14, 3), ("right_front_lower", 9, 15, 4),
    ("left_back", 7, 10, 16), ("right_back", 7, 11, 17),
    ("left_back_lower", 10, 16, 5), ("right_back_lower", 11, 17, 6),
    ("trunk", 24, 18, 7), ("left_shoulder", 24, 12, 8),
    ("right_shoulder", 24, 13, 9), ("tail_base", 18, 7, 25),
]

PAWS = [3, 4, 5, 6]
HEAD = [0, 1, 2, 20, 21, 22, 23, 24]
FRONT_LIMBS = [12, 13, 8, 9, 14, 15, 3, 4]
BACK_LIMBS = [10, 11, 16, 17, 5, 6]
TAIL = [7, 25, 19]
BODY = [7, 18, 12, 13, 8, 9, 10, 11, 14, 15, 16, 17]

# Frequency bands are deliberately broad because exact units may be model-time units.
FREQ_BANDS = ((0.0, 0.5), (0.5, 2.0), (2.0, 5.0), (5.0, np.inf))
MAX_ENTROPY_SAMPLES = 1200
MAX_SPECTRAL_SAMPLES = 4096


# ============================================================
# Paths / discovery
# ============================================================
def detect_cronos_root() -> Path:
    """
    CRONOS データセットのルートディレクトリを決定する関数。

    CRONOS_SESSION ディレクトリの場所は環境によって異なる
    （WSL / Windows / ネットワークドライブなど）ため、
    以下の優先順位で探索する：

      1. 環境変数 CRONOS_SESSION_ROOT が設定されていれば、その値を使う。
      2. CRONOS_ROOT_CANDIDATES に列挙された候補パスを順に確認し、
         最初に存在したものを採用する。
      3. どれも存在しない場合は、候補リストの先頭を返す
         （呼び出し側で存在チェックやエラー処理を行う想定）。

    Returns
    -------
    Path
        解決済み（resolve 済み）の CRONOS ルートディレクトリパス。
        候補が見つからなかった場合は候補リストの先頭を返す。

    Notes
    -----
    - 環境変数が設定されている場合は、そのパスを expanduser().resolve() で
      正規化して返す。存在チェックは行わない（呼び出し側の責務）。
    - 候補パスを採用した場合は、デバッグ用に "[PATH] CRONOS root: ..." を
      標準出力に表示する。
    - 戻り値は常に Path オブジェクトであり、None にはならない。
    """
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
    if any(s in n for s in ("web_camera", "webcamera", "web-camera", "web")):
        return "web"
    if "zed" in n:
        return "zed"
    if "gopro" in n:
        return "gopro"
    if "camera" in n:
        return "camera"
    return "unknown"


def discover_pose_files(root: Path, session: str | None, phase: str | None, direct_json: Path | None) -> list[dict[str, Any]]:
    if direct_json is not None:
        p = direct_json.expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        sess = next((x.name for x in p.parents if x.name.upper().startswith("S")), "DIRECT")
        ph = next((x.name for x in p.parents if x.name.upper().startswith("PHASE")), "DIRECT")
        return [{"session": sess, "phase": ph, "camera": detect_camera(p.name), "path": p}]

    out = []
    for sdir in sorted(root.glob("S*")):
        if not sdir.is_dir() or (session and sdir.name != session):
            continue
        phases = [phase] if phase else PHASES
        for ph in phases:
            od = sdir / ph / "output"
            if not od.exists():
                continue
            for p in sorted(od.rglob("*_dog_pose_fmpose3d.json")):
                out.append({"session": sdir.name, "phase": ph, "camera": detect_camera(p.name), "path": p})
    return out


def load_session_results(path: Path) -> dict[tuple[str, str], float]:
    if not path.exists():
        raise FileNotFoundError(f"SESSION.xlsx not found: {path}")
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    required = {"SESSION_ID", "FOLDER_PATH", "RESULT"}
    if not required.issubset(df.columns):
        raise ValueError(f"SESSION.xlsx missing columns: {sorted(required - set(df.columns))}")
    df["SESSION_ID"] = df["SESSION_ID"].astype(str).str.strip()
    def phase_of(v: Any) -> str | None:
        if pd.isna(v): return None
        parts = str(v).replace("\\", "/").split("/")
        return next((p for p in PHASES if p in parts), None)
    def result_of(v: Any) -> float:
        if pd.isna(v): return np.nan
        if isinstance(v, (bool, np.bool_)): return float(v)
        if isinstance(v, (int, float, np.integer, np.floating)):
            return float(v) if float(v) in (0.0, 1.0) else np.nan
        s = str(v).strip().lower()
        if s in {"true", "1", "1.0", "yes", "y"}: return 1.0
        if s in {"false", "0", "0.0", "no", "n"}: return 0.0
        return np.nan
    df["phase"] = df["FOLDER_PATH"].apply(phase_of)
    df["result"] = df["RESULT"].apply(result_of)
    df = df[df["phase"].isin(PHASES)].copy()
    mapping = {(r["SESSION_ID"], r["phase"]): r["result"] for _, r in df.iterrows()}
    return mapping


# ============================================================
# JSON loading
# ============================================================
def _parse_xyz(records: Any, n: int) -> np.ndarray:
    """
    キーポイントのリストを (n, 3) の NumPy 配列に変換する関数。

    各要素は以下のいずれかの形式を想定する：
      - dict  : {"x": ..., "y": ..., "z": ...}
      - list / tuple : 先頭 3 要素が x, y, z

    値が None や非有限（NaN / inf）の場合は NaN として扱う。
    変換に失敗した要素も NaN のまま残す。

    Parameters
    ----------
    records : Any
        キーポイントのリスト。list でない場合は全て NaN の配列を返す。

    n : int
        出力配列の行数（期待するキーポイント数）。

    Returns
    -------
    np.ndarray
        shape = (n, 3) の float64 配列。
        無効な要素は NaN で埋められる。

    Notes
    -----
    - records の長さが n より短い場合、残りは NaN のまま。
    - records の長さが n より長い場合、先頭 n 個のみ使用する。
    - 各要素の変換は try/except で保護され、例外は無視される
      （不正な要素があっても他の要素の処理を続けるため）。
    """
    out = np.full((n, 3), np.nan, dtype=np.float64)
    if not isinstance(records, list):
        return out
    for i in range(min(n, len(records))):
        item = records[i]
        try:
            if isinstance(item, dict): vals = [item.get("x"), item.get("y"), item.get("z")]
            else: vals = list(item[:3])
            if all(v is not None and np.isfinite(float(v)) for v in vals): out[i] = np.asarray(vals, dtype=np.float64)
        except Exception:
            pass
    return out


def load_dog_json(path: Path) -> dict[str, Any]:
    """
    犬の FMPose3D JSON を読み込み、時系列データとして整理する関数。

    JSON の frames 配列から以下の系列を抽出する：
      - timestamp  : 各フレームの時刻 [秒]
      - continuous : keypoints_3d_world（連続系列）(n, 26, 3)
      - raw        : keypoints_3d_world_raw（生系列）(n, 26, 3)
      - source     : keypoint_3d_world_source（来歴ラベル）(n, 26)
      - confidence : keypoints_2d の score などから推定した信頼度 (n, 26)
      - meta, fps  : メタ情報と FPS

    Parameters
    ----------
    path : Path
        入力 JSON ファイルのパス。

    Returns
    -------
    dict[str, Any]
        以下のキーを持つ辞書：
          - "timestamp"  : np.ndarray (n,)
          - "continuous" : np.ndarray (n, NUM_JOINTS, 3)
          - "raw"        : np.ndarray (n, NUM_JOINTS, 3)
          - "source"     : np.ndarray (n, NUM_JOINTS) of str
          - "confidence" : np.ndarray (n, NUM_JOINTS)
          - "meta"       : dict
          - "fps"        : float

    Raises
    ------
    ValueError
        frames が空、または存在しない場合。

    Notes
    -----
    - timestamp_sec が無い場合はフレーム番号を時刻として代用する。
    - keypoints_3d_world / keypoints_3d_world_raw は _parse_xyz で変換する。
    - source ラベルはキー名がバージョンで異なる可能性に対応するため、
      keypoint_3d_world_source と keypoints_3d_world_source の両方を試す。
    - confidence は keypoints_2d の score から取得する。
      dict 形式（"score" キー）と list/tuple 形式（3 番目の要素）の両方に対応。
      取得できない場合は 0.0 のまま。
    - meta や fps が無い場合は NaN を返す。
    """
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    frames = payload.get("frames", []) if isinstance(payload, dict) else []
    if not frames:
        raise ValueError(f"No frames found: {path}")
    t = np.asarray([float(fr.get("timestamp_sec", i)) for i, fr in enumerate(frames)], dtype=np.float64)
    cont = np.full((len(frames), NUM_JOINTS, 3), np.nan)
    raw = np.full_like(cont, np.nan)
    sources = np.full((len(frames), NUM_JOINTS), "unknown", dtype=object)
    confidence = np.zeros((len(frames), NUM_JOINTS), dtype=np.float64)
    kp2d = np.full((len(frames), NUM_JOINTS, 2), np.nan)       # 位置特徴量用の 2D（画素）
    bbox = np.full((len(frames), 4), np.nan)                   # x1, y1, x2, y2（画素）
    bbox_observed = np.zeros(len(frames), dtype=bool)
    for i, fr in enumerate(frames):
        cont[i] = _parse_xyz(fr.get("keypoints_3d_world"), NUM_JOINTS)
        raw[i] = _parse_xyz(fr.get("keypoints_3d_world_raw"), NUM_JOINTS)
        src = fr.get("keypoint_3d_world_source", fr.get("keypoints_3d_world_source", []))
        if isinstance(src, list):
            for j in range(min(NUM_JOINTS, len(src))): sources[i, j] = str(src[j])
        # confidence may be in a dedicated field or within 2D records only; use finite mask as fallback.
        kp2 = fr.get("keypoints_2d", [])
        if isinstance(kp2, list):
            for j in range(min(NUM_JOINTS, len(kp2))):
                try:
                    confidence[i, j] = float(kp2[j].get("score", 0.0)) if isinstance(kp2[j], dict) else float(kp2[j][2])
                except Exception:
                    pass
                try:
                    xy = (kp2[j].get("x"), kp2[j].get("y")) if isinstance(kp2[j], dict) else (kp2[j][0], kp2[j][1])
                    if xy[0] is not None and xy[1] is not None:
                        kp2d[i, j] = (float(xy[0]), float(xy[1]))
                except Exception:
                    pass
        bb = fr.get("bbox")
        if isinstance(bb, list) and len(bb) >= 4:
            try:
                bbox[i] = np.asarray(bb[:4], dtype=np.float64)
            except Exception:
                pass
        bbox_observed[i] = bool(fr.get("bbox_observed", False))
    meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
    fps = float(meta.get("fps", np.nan)) if meta else np.nan
    video = meta.get("video", {}) if isinstance(meta, dict) else {}
    if not np.isfinite(fps):
        fps = float(video.get("fps", np.nan)) if isinstance(video, dict) else np.nan
    width = float(video.get("width", np.nan)) if isinstance(video, dict) else np.nan
    height = float(video.get("height", np.nan)) if isinstance(video, dict) else np.nan
    return {"timestamp": t, "continuous": cont, "raw": raw, "source": sources, "confidence": confidence, "meta": meta, "fps": fps,
            "kp2d": kp2d, "bbox": bbox, "bbox_observed": bbox_observed, "width": width, "height": height}


# ============================================================
# Numeric helpers
# ============================================================
def finite(v: np.ndarray) -> np.ndarray:
    """
    配列から NaN / inf を除去した 1 次元配列を返す関数。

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
    - 多次元配列を渡した場合も平坦化して有限値のみを返す。
    - 統計計算の前処理として頻繁に使われる。
    """
    x = np.asarray(v, dtype=np.float64)
    return x[np.isfinite(x)]


def add_stats(out: dict[str, Any], prefix: str, values: np.ndarray) -> None:
    """
    値の配列に対する基本統計量を out 辞書に追加する関数。

    含まれる統計量：
      n, mean, std, var, rms, mad, robust_cv, cv, min, max, median,
      range, q05, q25, q75, q95, iqr, skew, kurtosis, energy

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
    - robust_cv は MAD ベースのロバスト変動係数（1.4826 * MAD / |median|）。
    - cv は通常の変動係数（std / |mean|）。
    - skew / kurtosis はサンプル数 8 以上の場合のみ計算。
    - energy は平均二乗値（mean(x^2)）。
    """
    x = finite(values)
    if x.size == 0:
        vals = {"n": 0, "mean": np.nan, "std": np.nan, "var": np.nan, "rms": np.nan, "mad": np.nan,
                "robust_cv": np.nan, "cv": np.nan, "min": np.nan, "max": np.nan, "median": np.nan,
                "range": np.nan, "q05": np.nan, "q25": np.nan, "q75": np.nan, "q95": np.nan,
                "iqr": np.nan, "skew": np.nan, "kurtosis": np.nan, "energy": np.nan}
    else:
        mean = float(np.mean(x)); median = float(np.median(x)); sd = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
        mad = float(np.median(np.abs(x - median)))
        vals = {"n": int(x.size), "mean": mean, "std": sd, "var": float(np.var(x, ddof=1)) if x.size > 1 else 0.0,
                "rms": float(np.sqrt(np.mean(x * x))), "mad": mad,
                "robust_cv": float(1.4826 * mad / abs(median)) if abs(median) > 1e-12 else np.nan,
                "cv": float(sd / abs(mean)) if abs(mean) > 1e-12 else np.nan,
                "min": float(np.min(x)), "max": float(np.max(x)), "median": median,
                "range": float(np.max(x) - np.min(x)),
                "q05": float(np.percentile(x, 5)), "q25": float(np.percentile(x, 25)),
                "q75": float(np.percentile(x, 75)), "q95": float(np.percentile(x, 95)),
                "iqr": float(np.percentile(x, 75) - np.percentile(x, 25)),
                "skew": float(stats.skew(x, bias=False)) if x.size >= 8 else np.nan,
                "kurtosis": float(stats.kurtosis(x, fisher=True, bias=False)) if x.size >= 8 else np.nan,
                "energy": float(np.mean(x * x))}
    for k, v in vals.items(): out[f"{prefix}__{k}"] = v


def dt_from_time(t: np.ndarray, fallback_fps: float) -> np.ndarray:
    """
    タイムスタンプからフレーム間隔 dt の配列を計算する関数。

    Parameters
    ----------
    t : np.ndarray
        各フレームの時刻 [秒]。

    fallback_fps : float
        有効な dt が得られない場合に使う FPS。

    Returns
    -------
    np.ndarray
        各フレームの dt 配列（長さ = len(t)）。
        先頭要素は 0 番目と 1 番目の間隔として扱う。

    Notes
    -----
    - dt が NaN / inf / 0 以下の場合は中央値で補う。
    - 有効な dt が 1 つも無い場合は 1/fallback_fps を使う。
    - フレーム数が 1 以下の場合は 1/fallback_fps を 1 要素返す。
    """
    if len(t) < 2: return np.full(max(len(t), 1), 1.0 / fallback_fps)
    d = np.diff(t)
    good = np.isfinite(d) & (d > 0)
    fallback = 1.0 / fallback_fps
    med = float(np.median(d[good])) if np.any(good) else fallback
    d = np.where(good, d, med)
    return np.concatenate([[med], d])


def derivative_series(points: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    """
    """Return vector velocity, acceleration, jerk using timestamp-aware gradients."""
    p = np.asarray(points, dtype=np.float64)
    n = len(p)
    if n < 2: return np.full_like(p, np.nan), np.full_like(p, np.nan), np.full_like(p, np.nan)
    tt = np.asarray(t, dtype=np.float64)
    if np.any(~np.isfinite(tt)) or np.any(np.diff(tt) <= 0):
        tt = np.arange(n, dtype=np.float64)
    v = np.column_stack([np.gradient(p[:, d], tt) for d in range(p.shape[1])])
    a = np.column_stack([np.gradient(v[:, d], tt) for d in range(p.shape[1])])
    j = np.column_stack([np.gradient(a[:, d], tt) for d in range(p.shape[1])])
    return v, a, j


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
    return np.linalg.norm(x, axis=1)


def pair_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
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
    return norm_rows(a - b)


def angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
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
    """
    v1 = a - b; v2 = c - b
    n1 = norm_rows(v1); n2 = norm_rows(v2)
    den = n1 * n2
    out = np.full(len(a), np.nan)
    ok = np.isfinite(den) & (den > 1e-12)
    dot = np.sum(v1 * v2, axis=1)
    out[ok] = np.degrees(np.arccos(np.clip(dot[ok] / den[ok], -1.0, 1.0)))
    return out


def unit_vector(v: np.ndarray) -> np.ndarray:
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
    - 長さが 1e-12 以下の行は NaN として扱う。
    """
    n = norm_rows(v)
    out = np.full_like(v, np.nan)
    ok = np.isfinite(n) & (n > 1e-12)
    out[ok] = v[ok] / n[ok, None]
    return out


def angle_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    2 つのベクトル列のなす角（度数）を返す関数。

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
    - 単位ベクトル化してから内積を取る。
    - どちらかが NaN の場合は NaN。
    """
    ua = unit_vector(a); ub = unit_vector(b)
    dot = np.sum(ua * ub, axis=1)
    ok = np.all(np.isfinite(ua), axis=1) & np.all(np.isfinite(ub), axis=1)
    out = np.full(len(a), np.nan)
    out[ok] = np.degrees(np.arccos(np.clip(dot[ok], -1, 1)))
    return out


def trajectory_features(out: dict[str, Any], prefix: str, points: np.ndarray, t: np.ndarray, fps: float) -> np.ndarray:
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

    fps : float
        フォールバック FPS。

    Returns
    -------
    np.ndarray
        各フレームの速度ノルム。shape = (n,)。

    Notes
    -----
    - 経路長は速度 × dt の総和で計算する。
    - 直進性 = 正味変位 / 経路長。1 に近いほど直線的。
    - 低速/高速フラクションは下位/上位 20% の割合。
    """
    v, a, j = derivative_series(points, t)
    speed = norm_rows(v); acc = norm_rows(a); jerk = norm_rows(j)
    add_stats(out, f"{prefix}__speed", speed)
    add_stats(out, f"{prefix}__acceleration", acc)
    add_stats(out, f"{prefix}__jerk", jerk)
    if len(points) >= 2:
        finite_p = np.all(np.isfinite(points), axis=1)
        path = np.sum(speed[finite_p][1:] * np.diff(t[finite_p])) if np.sum(finite_p) > 1 else np.nan
        idx = np.flatnonzero(finite_p)
        displacement = np.nan
        if len(idx) >= 2: displacement = float(np.linalg.norm(points[idx[-1]] - points[idx[0]]))
        out[f"{prefix}__path_length"] = float(path) if np.isfinite(path) else np.nan
        out[f"{prefix}__net_displacement"] = displacement
        out[f"{prefix}__straightness"] = float(displacement / path) if np.isfinite(displacement) and np.isfinite(path) and path > 0 else np.nan
        q20 = np.nanpercentile(speed, 20) if np.isfinite(speed).any() else np.nan
        q80 = np.nanpercentile(speed, 80) if np.isfinite(speed).any() else np.nan
        out[f"{prefix}__low_speed_fraction"] = float(np.mean(speed <= q20)) if np.isfinite(q20) else np.nan
        out[f"{prefix}__high_speed_fraction"] = float(np.mean(speed >= q80)) if np.isfinite(q80) else np.nan
        out[f"{prefix}__speed_p95"] = float(np.nanpercentile(speed, 95)) if np.isfinite(speed).any() else np.nan
    else:
        for k in ("path_length", "net_displacement", "straightness", "low_speed_fraction", "high_speed_fraction", "speed_p95"):
            out[f"{prefix}__{k}"] = np.nan
    return speed


def resample_uniform(x: np.ndarray, t: np.ndarray, max_samples: int = MAX_SPECTRAL_SAMPLES) -> tuple[np.ndarray, float] | tuple[None, None]:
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
    - サンプリング間隔は中央値から推定する。
    - 補間は線形（interp1d）。
    """
    x = np.asarray(x, dtype=np.float64); t = np.asarray(t, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(t)
    if ok.sum() < 16: return None, None
    tt = t[ok]; xx = x[ok]
    if np.any(np.diff(tt) <= 0):
        order = np.argsort(tt); tt = tt[order]; xx = xx[order]
    if len(tt) < 16 or tt[-1] <= tt[0]: return None, None
    dt = float(np.median(np.diff(tt)))
    if not np.isfinite(dt) or dt <= 0: return None, None
    fs = 1.0 / dt
    n = min(max_samples, max(32, int(round((tt[-1] - tt[0]) * fs)) + 1))
    tu = np.linspace(tt[0], tt[-1], n)
    fn = interp1d(tt, xx, kind="linear", bounds_error=False, fill_value=(xx[0], xx[-1]))
    return np.asarray(fn(tu), dtype=np.float64), fs


def spectral_features(out: dict[str, Any], prefix: str, x: np.ndarray, t: np.ndarray) -> None:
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
    - 正の周波数のみを使用する。
    - 帯域パワーは FREQ_BANDS で定義された帯域ごとに計算。
    """
    xu, fs = resample_uniform(x, t)
    if xu is None: return
    xu = signal.detrend(xu)
    if np.allclose(xu, 0): return
    f, pxx = signal.periodogram(xu, fs=fs, scaling="density")
    if len(f) < 3: return
    pos = f > 0
    fp = f[pos]; pp = pxx[pos]
    if pp.size == 0 or np.sum(pp) <= 0: return
    ps = pp / np.sum(pp)
    dom = int(np.argmax(pp))
    centroid = float(np.sum(fp * ps))
    bandwidth = float(np.sqrt(np.sum(((fp - centroid) ** 2) * ps)))
    ent = float(-np.sum(ps * np.log(ps + 1e-12)) / np.log(len(ps)))
    out[f"{prefix}__spectral__dominant_freq_hz"] = float(fp[dom])
    out[f"{prefix}__spectral__centroid_hz"] = centroid
    out[f"{prefix}__spectral__bandwidth_hz"] = bandwidth
    out[f"{prefix}__spectral__entropy"] = ent
    out[f"{prefix}__spectral__dominant_power_ratio"] = float(pp[dom] / np.sum(pp))
    total_power = float(np.sum(pp))
    out[f"{prefix}__spectral__total_power"] = total_power
    for lo, hi in FREQ_BANDS:
        mask = fp >= lo
        if np.isfinite(hi): mask &= fp < hi
        out[f"{prefix}__spectral__bandpower_{lo:g}_{hi:g}hz"] = float(np.sum(pp[mask])) if np.any(mask) else 0.0


def autocorr_features(out: dict[str, Any], prefix: str, x: np.ndarray, t: np.ndarray, max_lag_sec: float = 5.0) -> None:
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
    - 自己相関は分散で正規化する。
    - ピークが無い場合は NaN。
    - 特定ラグ（0.5, 1, 2, 3, 5 秒）の値も記録。
    """
    xu, fs = resample_uniform(x, t, max_samples=MAX_SPECTRAL_SAMPLES)
    if xu is None or len(xu) < 20: return
    x0 = xu - np.mean(xu)
    var = np.dot(x0, x0)
    if var <= 1e-12: return
    ac = signal.correlate(x0, x0, mode="full")[len(x0)-1:] / var
    max_lag = min(len(ac) - 1, int(max_lag_sec * fs))
    if max_lag < 2: return
    seg = ac[1:max_lag+1]
    peaks, _ = signal.find_peaks(seg)
    if peaks.size:
        pk = peaks[np.argmax(seg[peaks])]
        lag_samples = int(pk + 1)
        out[f"{prefix}__autocorr__peak"] = float(seg[pk])
        out[f"{prefix}__autocorr__peak_lag_sec"] = float(lag_samples / fs)
        out[f"{prefix}__autocorr__peak_frequency_hz"] = float(fs / lag_samples) if lag_samples > 0 else np.nan
    else:
        out[f"{prefix}__autocorr__peak"] = np.nan
        out[f"{prefix}__autocorr__peak_lag_sec"] = np.nan
        out[f"{prefix}__autocorr__peak_frequency_hz"] = np.nan
    for sec in (0.5, 1.0, 2.0, 3.0, 5.0):
        lag = int(round(sec * fs))
        out[f"{prefix}__autocorr__lag_{sec:g}s"] = float(ac[lag]) if lag < len(ac) else np.nan


def permutation_entropy(x: np.ndarray, order: int = 3) -> float:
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
    """
    x = finite(x)
    if x.size < order + 2: return np.nan
    if x.size > MAX_ENTROPY_SAMPLES: x = x[np.linspace(0, len(x)-1, MAX_ENTROPY_SAMPLES).astype(int)]
    patterns = {}
    for i in range(len(x) - order + 1):
        pat = tuple(np.argsort(x[i:i+order], kind="mergesort"))
        patterns[pat] = patterns.get(pat, 0) + 1
    counts = np.asarray(list(patterns.values()), dtype=np.float64)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p + 1e-12)) / np.log(math.factorial(order)))


def sample_entropy(x: np.ndarray, m: int = 2, r_ratio: float = 0.2) -> float:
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
    """
    x = finite(x)
    if x.size < 50: return np.nan
    if x.size > 800: x = x[np.linspace(0, len(x)-1, 800).astype(int)]
    sd = float(np.std(x))
    if sd <= 1e-12: return 0.0
    r = r_ratio * sd
    def count(mv: int) -> int:
        arr = np.lib.stride_tricks.sliding_window_view(x, mv)
        c = 0
        for i in range(len(arr)-1):
            d = np.max(np.abs(arr[i+1:] - arr[i]), axis=1)
            c += int(np.sum(d <= r))
        return c
    b = count(m); a = count(m+1)
    if a <= 0 or b <= 0: return np.nan
    return float(-np.log(a / b))


def hjorth_features(out: dict[str, Any], prefix: str, x: np.ndarray) -> None:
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
    """
    x = finite(x)
    if x.size < 10: return
    d1 = np.diff(x); d2 = np.diff(d1)
    var0 = float(np.var(x)); var1 = float(np.var(d1)); var2 = float(np.var(d2))
    mobility = math.sqrt(var1 / var0) if var0 > 1e-12 else np.nan
    mobility_d1 = math.sqrt(var2 / var1) if var1 > 1e-12 else np.nan
    complexity = mobility_d1 / mobility if np.isfinite(mobility) and mobility > 1e-12 else np.nan
    out[f"{prefix}__hjorth__activity"] = var0
    out[f"{prefix}__hjorth__mobility"] = mobility
    out[f"{prefix}__hjorth__complexity"] = complexity


def temporal_entropy_features(out: dict[str, Any], prefix: str, x: np.ndarray) -> None:
    """
    時間領域の非線形特徴量（順列エントロピー、サンプルエントロピー、Hjorth）を
    まとめて計算する関数。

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
    out[f"{prefix}__permutation_entropy"] = permutation_entropy(x)
    out[f"{prefix}__sample_entropy"] = sample_entropy(x)
    hjorth_features(out, prefix, x)


def group_mean(points: np.ndarray, indices: list[int]) -> np.ndarray:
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
    """
    if not indices: return np.full((len(points), 3), np.nan)
    arr = points[:, indices]
    out = np.full((len(points), 3), np.nan)
    for i in range(len(points)):
        v = arr[i]
        ok = np.all(np.isfinite(v), axis=1)
        if np.any(ok): out[i] = np.mean(v[ok], axis=0)
    return out


def normalized_pose(points: np.ndarray, root: np.ndarray, scale: np.ndarray) -> np.ndarray:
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
    """
    out = points - root[:, None, :]
    s = np.asarray(scale, dtype=np.float64)
    s = np.where(np.isfinite(s) & (s > 1e-12), s, np.nan)
    return out / s[:, None, None]


def pca_pose_features(out: dict[str, Any], prefix: str, points: np.ndarray, root: np.ndarray) -> None:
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
    """
    y = points - root[:, None, :]
    flat = y.reshape(len(y), -1)
    ok = np.all(np.isfinite(flat), axis=1)
    flat = flat[ok]
    if flat.shape[0] < 10: return
    flat = flat - flat.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(flat, full_matrices=False)
    eig = s * s
    ratio = eig / np.sum(eig) if np.sum(eig) > 0 else np.zeros_like(eig)
    for i in range(min(8, len(ratio))): out[f"{prefix}__pca__pc{i+1}_explained_variance"] = float(ratio[i])
    out[f"{prefix}__pca__effective_dimension"] = float((np.sum(eig) ** 2) / np.sum(eig ** 2)) if np.sum(eig ** 2) > 0 else np.nan


def source_fraction(out: dict[str, Any], src: np.ndarray, prefix: str) -> None:
    """
    キーポイントの来歴ラベル（source）の出現比率を計算する関数。

    FMPose3D の各関節には「measurement（実測）」「interpolated（補間）」
    「held（保持）」「structural_fallback（構造的フォールバック）」
    「outlier_corrected（外れ値補正）」「weak_blend（弱ブレンド）」
    「unknown（不明）」といった来歴ラベルが付与される。
    この関数は各ラベルの割合を計算し、品質管理（QC）指標として使う。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    src : np.ndarray
        来歴ラベルの配列。shape = (n_frames, NUM_JOINTS)。
        dtype は object（文字列）。

    prefix : str
        特徴量名の接頭辞。

    Returns
    -------
    None
        out を直接更新する。
        キーは "{prefix}__source_fraction__{label}" の形式。

    Notes
    -----
    - src は 1 次元に平坦化してから集計する。
    - 空配列の場合はすべて NaN。
    - 「measurement」の割合が高いほど、実測に基づく信頼性の高い姿勢。
    """
    flat = src.reshape(-1)
    for label in ("measurement", "interpolated", "held", "structural_fallback", "outlier_corrected", "weak_blend", "unknown"):
        out[f"{prefix}__source_fraction__{label}"] = float(np.mean(flat == label)) if flat.size else np.nan


def coordination_lag(out: dict[str, Any], prefix: str, x: np.ndarray, y: np.ndarray, t: np.ndarray, max_lag_sec: float = 2.0) -> None:
    """
    2 つの時系列間の相互相関を計算し、最適ラグ（時間ずれ）を求める関数。

    左右の肉球や前後肢など、2 つの運動系列がどれだけ同期しているか、
    またどちらが先行しているかを評価する。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    x, y : np.ndarray
        比較する 2 つの時系列（例：速度列）。

    t : np.ndarray
        各点の時刻 [秒]。

    max_lag_sec : float, default 2.0
        探索する最大ラグ [秒]。

    Returns
    -------
    None
        out を直接更新する。
        キー：
          - {prefix}__lag_corr__max_abs_corr
          - {prefix}__lag_corr__best_lag_sec

    Notes
    -----
    - 両系列を等間隔にリサンプリングしてから比較する。
    - ラグは -maxlag 〜 +maxlag の範囲で探索。
    - 相関係数の絶対値が最大となるラグを採用。
    - best_lag_sec が正なら x が y より遅れている（y が先行）。
    """
    xu, fs = resample_uniform(x, t, max_samples=MAX_SPECTRAL_SAMPLES)
    yu, fs2 = resample_uniform(y, t, max_samples=MAX_SPECTRAL_SAMPLES)
    if xu is None or yu is None or fs is None or fs2 is None: return
    n = min(len(xu), len(yu)); xu = xu[:n] - np.mean(xu[:n]); yu = yu[:n] - np.mean(yu[:n])
    if np.std(xu) <= 1e-12 or np.std(yu) <= 1e-12: return
    maxlag = min(int(max_lag_sec * fs), n // 4)
    best_r = -np.inf; best_lag = 0
    for lag in range(-maxlag, maxlag + 1):
        if lag < 0: a, b = xu[:lag], yu[-lag:]
        elif lag > 0: a, b = xu[lag:], yu[:-lag]
        else: a, b = xu, yu
        if len(a) < 10: continue
        r = np.corrcoef(a, b)[0, 1]
        if np.isfinite(r) and abs(r) > abs(best_r): best_r = r; best_lag = lag
    out[f"{prefix}__lag_corr__max_abs_corr"] = float(best_r) if np.isfinite(best_r) else np.nan
    out[f"{prefix}__lag_corr__best_lag_sec"] = float(best_lag / fs)


def event_bout_features(out: dict[str, Any], prefix: str, signal_x: np.ndarray, t: np.ndarray) -> None:
    """
    信号の「低値/高値」区間（バウト）の特徴量を計算する関数。

    例：速度が下位 25% 以下の「低速バウト」、上位 25% 以上の「高速バウト」の
    発生回数と平均持続時間を求める。歩容分析や活動パターンの評価に使う。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    signal_x : np.ndarray
        入力信号（例：速度列）。

    t : np.ndarray
        各点の時刻 [秒]。

    Returns
    -------
    None
        out を直接更新する。
        キー（name = "low" or "high"）：
          - {prefix}__{name}_fraction
          - {prefix}__{name}_bout_count
          - {prefix}__{name}_bout_mean_duration_sec

    Notes
    -----
    - 閾値は 25 パーセンタイル（low）と 75 パーセンタイル（high）。
    - バウトは連続するインデックスの塊として検出する（diff > 1 で分割）。
    - 有効サンプルが 4 未満の場合は何もしない。
    """
    x = np.asarray(signal_x, dtype=np.float64)
    ok = np.isfinite(x)
    if ok.sum() < 4: return
    base = float(np.nanpercentile(x, 25)); high = float(np.nanpercentile(x, 75))
    for name, thr, mode in (("low", base, "low"), ("high", high, "high")):
        mask = (x <= thr) if mode == "low" else (x >= thr)
        idx = np.flatnonzero(mask & ok)
        out[f"{prefix}__{name}_fraction"] = float(np.mean(mask[ok]))
        if idx.size == 0:
            out[f"{prefix}__{name}_bout_count"] = 0
            out[f"{prefix}__{name}_bout_mean_duration_sec"] = np.nan
            continue
        splits = np.where(np.diff(idx) > 1)[0]
        starts = np.r_[0, splits + 1]; ends = np.r_[splits, len(idx)-1]
        durs = [float(t[idx[e]] - t[idx[s]]) for s, e in zip(starts, ends)]
        out[f"{prefix}__{name}_bout_count"] = int(len(durs))
        out[f"{prefix}__{name}_bout_mean_duration_sec"] = float(np.mean(durs)) if durs else np.nan


def add_axis_features(out: dict[str, Any], prefix: str, vec: np.ndarray, t: np.ndarray) -> None:
    """
    軸ベクトル（体軸・頭軸・肩軸など）の向き・長さ・角運動を計算する関数。

    単位ベクトルの成分、軸の長さ、仰角・方位角、角速度・角加速度・
    角変位を out に追加する。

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
        主なキー：
          - {prefix}__unit_x / unit_y / unit_z
          - {prefix}__length
          - {prefix}__elevation_deg / yaw_deg
          - {prefix}__angular_velocity_deg_s
          - {prefix}__angular_acceleration_deg_s2
          - {prefix}__angular_displacement_deg

    Notes
    -----
    - elevation（仰角）は Z 軸（垂直）とのなす角。
    - yaw（方位角）は XY 平面での角度。
    - 角速度はフレーム間の角度変化を dt で割って計算。
    """
    u = unit_vector(vec)
    add_stats(out, f"{prefix}__unit_x", u[:, 0]); add_stats(out, f"{prefix}__unit_y", u[:, 1]); add_stats(out, f"{prefix}__unit_z", u[:, 2])
    add_stats(out, f"{prefix}__length", norm_rows(vec))
    vertical = np.array([0.0, 0.0, 1.0]); front = np.array([1.0, 0.0, 0.0])
    vdot = np.clip(np.sum(u * vertical, axis=1), -1, 1); fdot = np.clip(np.sum(u * front, axis=1), -1, 1)
    elev = np.degrees(np.arcsin(np.clip(vdot, -1, 1))); yaw = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
    add_stats(out, f"{prefix}__elevation_deg", elev); add_stats(out, f"{prefix}__yaw_deg", yaw)
    if len(u) >= 2:
        ang = np.full(len(u), np.nan); ang[1:] = angle_between_vectors(u[1:], u[:-1])
        d = dt_from_time(t, 30.0); ang_vel = ang / d
        ang_acc = np.gradient(ang_vel, t) if len(t) > 2 else np.full(len(t), np.nan)
        add_stats(out, f"{prefix}__angular_velocity_deg_s", ang_vel)
        add_stats(out, f"{prefix}__angular_acceleration_deg_s2", ang_acc)
        add_stats(out, f"{prefix}__angular_displacement_deg", ang)


def add_relationship(out: dict[str, Any], prefix: str, a: np.ndarray, b: np.ndarray, t: np.ndarray) -> None:
    """
    2 点間の距離統計と、速度の相関を計算する関数。

    例：鼻と体中心の距離、その速度相関など。

    Parameters
    ----------
    out : dict[str, Any]
        特徴量を追加する辞書。

    prefix : str
        特徴量名の接頭辞。

    a, b : np.ndarray
        2 つの点列。shape = (n, 3)。

    t : np.ndarray
        各点の時刻 [秒]。

    Returns
    -------
    None
        out を直接更新する。
        主なキー：
          - {prefix}__* （距離の統計量、add_stats 経由）
          - {prefix}__speed_correlation

    Notes
    -----
    - 距離の統計量は add_stats により追加される。
    - speed_correlation は両点の速度ノルムのピアソン相関。
    - 有効サンプルが 3 未満、または標準偏差が 0 の場合は NaN。
    """
    d = pair_distance(a, b); add_stats(out, prefix, d)
    v1, _, _ = derivative_series(a, t); v2, _, _ = derivative_series(b, t)
    s1 = norm_rows(v1); s2 = norm_rows(v2)
    out[f"{prefix}__speed_correlation"] = float(np.corrcoef(s1[np.isfinite(s1)&np.isfinite(s2)], s2[np.isfinite(s1)&np.isfinite(s2)])[0,1]) if np.sum(np.isfinite(s1)&np.isfinite(s2)) >= 3 and np.std(s1[np.isfinite(s1)&np.isfinite(s2)]) > 0 and np.std(s2[np.isfinite(s1)&np.isfinite(s2)]) > 0 else np.nan


# ============================================================
# Main feature extraction
# ============================================================
# ============================================================
# 17. 位置・移動（2D 画像位置 + 推定 3D 並進）
# ============================================================
# 体の中心（2D）に使う関節: 尾の付け根・首・前後の太もも（胴体に近く, 推定が安定）
LOC_BODY_JOINTS = [7, 18, 8, 9, 10, 11]
# 画素/3D 比（= 1 体長が何画素か）の推定に使う, 姿勢で長さが変わりにくい骨
LOC_SCALE_BONES = [(18, 7), (12, 8), (13, 9), (8, 14), (9, 15), (10, 16), (11, 17), (7, 10), (7, 11), (24, 18)]
LOC_SCALE_SMOOTH_FRAMES = 31   # 画素/3D 比の移動中央値の窓（約 1 秒）. 向きの変化による短時間の揺れを抑える
LOC_POS_SMOOTH_FRAMES = 9      # 2D 位置の移動中央値の窓（約 0.3 秒）. 2D 推定のフレーム間ジッタ（中央値 約 20 px）を抑える


def _rolling_median(x: np.ndarray, win: int) -> np.ndarray:
    """列ごとの中心移動中央値（NaN は無視, 端は使える分だけで計算）."""
    return pd.DataFrame(x).rolling(win, center=True, min_periods=max(2, win // 3)).median().to_numpy()


def _first_valid(x: np.ndarray) -> float:
    idx = np.flatnonzero(np.isfinite(x))
    return float(x[idx[0]]) if idx.size else np.nan


def _last_valid(x: np.ndarray) -> float:
    idx = np.flatnonzero(np.isfinite(x))
    return float(x[idx[-1]]) if idx.size else np.nan


def _track_features(out: dict[str, Any], prefix: str, xs: dict[str, np.ndarray], t: np.ndarray) -> None:
    """位置の時系列（軸ごと）から, 開始時からの移動・正味の変位・速度・軌道長・直進性を計算する.

    movement_from_initial_<axis> = |p(t) - p(最初の有効フレーム)|（ViTPose と同じ定義）.
    速度は 1 秒あたり（試行長に依らない強度量）, 軌道長は道のりの合計（試行長に比例する累積量）.
    """
    dt = np.diff(t)
    dt = np.where(np.isfinite(dt) & (dt > 0), dt, np.nan)
    steps = []
    for axis, x in xs.items():
        add_stats(out, f"{prefix}__{axis}", x)
        x0, x1 = _first_valid(x), _last_valid(x)
        mv = np.abs(x - x0)
        add_stats(out, f"{prefix}__movement_from_initial_{axis}", mv)
        out[f"{prefix}__net_displacement_{axis}"] = x1 - x0
        out[f"{prefix}__abs_net_displacement_{axis}"] = abs(x1 - x0) if np.isfinite(x1 - x0) else np.nan
        out[f"{prefix}__max_excursion_{axis}"] = float(np.nanmax(mv)) if np.isfinite(mv).any() else np.nan
        v = np.diff(x) / dt
        add_stats(out, f"{prefix}__abs_velocity_{axis}", np.abs(v))
        steps.append(np.diff(x))
    step = np.sqrt(np.nansum(np.vstack(steps) ** 2, axis=0)) if steps else np.array([])
    step = np.where(np.all(np.isfinite(np.vstack(steps)), axis=0), step, np.nan) if steps else step
    path = float(np.nansum(step)) if np.isfinite(step).any() else np.nan
    net = np.sqrt(sum((_last_valid(x) - _first_valid(x)) ** 2 for x in xs.values()))
    add_stats(out, f"{prefix}__speed", step / dt if step.size else step)
    out[f"{prefix}__path_length"] = path
    out[f"{prefix}__net_displacement"] = float(net) if np.isfinite(net) else np.nan
    out[f"{prefix}__straightness"] = float(net / path) if np.isfinite(net) and np.isfinite(path) and path > 0 else np.nan
    dur = float(np.nansum(dt)) if dt.size else np.nan
    out[f"{prefix}__path_length_per_sec"] = path / dur if np.isfinite(path) and dur and dur > 0 else np.nan


def location_features(out: dict[str, Any], series: dict[str, Any]) -> None:
    """2D キーポイントと BBox から犬の位置・移動の特徴量を追加する（dog3d__loc2d__*, dog3d__loc3d__*）."""
    k2 = np.asarray(series.get("kp2d"), dtype=np.float64) if series.get("kp2d") is not None else None
    if k2 is None or k2.ndim != 3:
        return
    t = np.asarray(series["timestamp"], dtype=np.float64)
    W, H = float(series.get("width", np.nan)), float(series.get("height", np.nan))
    if not (np.isfinite(W) and np.isfinite(H) and W > 0 and H > 0):
        return
    bb = np.asarray(series.get("bbox"), dtype=np.float64)
    with np.errstate(all="ignore"):
        body = np.nanmean(k2[:, LOC_BODY_JOINTS, :], axis=1)              # (n, 2) 画素
        bbox_c = np.column_stack([(bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2])
    body = _rolling_median(body, LOC_POS_SMOOTH_FRAMES)
    bbox_c = _rolling_median(bbox_c, LOC_POS_SMOOTH_FRAMES)
    out["dog3d__loc__bbox_observed_fraction"] = float(np.mean(series.get("bbox_observed", np.zeros(len(t), bool))))
    out["dog3d__loc__image_width_px"] = W
    out["dog3d__loc__image_height_px"] = H

    # --- 画像上の位置（0〜1 に正規化） ---
    for name, p in (("body_center", body), ("bbox_center", bbox_c)):
        _track_features(out, f"dog3d__loc2d__{name}", {"x": p[:, 0] / W, "y": p[:, 1] / H}, t)

    # --- 推定 3D 並進（体長単位） ---
    cont = np.asarray(series["continuous"], dtype=np.float64)
    ratios = []
    for a, b in LOC_SCALE_BONES:
        l3 = pair_distance(cont[:, a], cont[:, b])
        l3m = float(np.nanmedian(l3)) if np.isfinite(l3).any() else np.nan
        l2 = np.linalg.norm(k2[:, a, :] - k2[:, b, :], axis=1)
        if np.isfinite(l3m) and l3m > 1e-9:
            ratios.append(l2 / l3m)                                           # 画素 / 3D 単位
    if not ratios:
        return
    with np.errstate(all="ignore"):
        s = np.nanmedian(np.vstack(ratios), axis=0)
    s = _rolling_median(s[:, None], LOC_SCALE_SMOOTH_FRAMES)[:, 0]
    trunk3 = pair_distance(cont[:, 18], cont[:, 7])
    trunk3m = float(np.nanmedian(trunk3)) if np.isfinite(trunk3).any() else np.nan
    if not (np.isfinite(trunk3m) and trunk3m > 1e-9):
        return
    body_px = s * trunk3m                                                    # 1 体長あたりの画素数
    body_px = np.where(np.isfinite(body_px) & (body_px > 1.0), body_px, np.nan)
    out["dog3d__loc3d__valid_scale_fraction"] = float(np.mean(np.isfinite(body_px)))
    add_stats(out, "dog3d__loc3d__body_length_px", body_px)
    lateral = (body[:, 0] - W / 2.0) / body_px                              # 画像中心からの横位置 [体長]
    vertical = (body[:, 1] - H / 2.0) / body_px                             # 画像中心からの縦位置 [体長]
    b0 = _first_valid(body_px)
    log_depth = np.log(b0 / body_px)                                         # >0: 開始時より遠い
    _track_features(out, "dog3d__loc3d", {"lateral_bl": lateral, "vertical_bl": vertical,
                                          "log_depth": log_depth}, t)
    _track_features(out, "dog3d__loc3d_plane", {"lateral_bl": lateral, "log_depth": log_depth}, t)
    add_stats(out, "dog3d__loc3d__depth_proxy", W / body_px)                # 画像幅に何体長入るか（奥行きに比例）


def extract_dog_features(series: dict[str, Any], fallback_fps: float = 30.0) -> dict[str, Any]:
    """
    犬の 3D 姿勢時系列から、運動学的特徴量を最大限に抽出する関数。

    26 関節の 3D 位置・速度・加速度・ジャーク、骨長、関節角度、
    体軸・頭軸の向き、左右対称性、歩容協調、周波数領域特徴、
    非線形時系列特徴、PCA 複雑度など、多面的な特徴量を計算する。

    Parameters
    ----------
    series : dict[str, Any]
        load_dog_json の戻り値。以下のキーを含む：
          - "timestamp"  : 各フレームの時刻 [秒]
          - "continuous" : 連続系列 (n, 26, 3)
          - "raw"        : 生系列 (n, 26, 3)
          - "source"     : 来歴ラベル (n, 26)
          - "confidence" : 信頼度 (n, 26)
          - "fps"        : FPS

    fallback_fps : float, default 30.0
        series に有効な FPS が無い場合に使う値。

    Returns
    -------
    dict[str, Any]
        特徴量を格納した辞書。キーは "dog3d__..." の形式。
        主なカテゴリ：
          - 基本メタ情報（n_frames, fps, duration_sec など）
          - 関節位置統計（joint, joint_raw, normalized_pose）
          - 関節運動学（speed, acceleration, jerk, path_length など）
          - 骨長（bone, bone_normalized）
          - 関節角度（angle, angular_velocity, ROM）
          - 解剖学的距離（distance）
          - 中心・軸（center, axis）
          - グループ分散・運動（spread, group）
          - 対称性（symmetry）
          - 歩容協調（gait, paw）
          - 姿勢複雑度（pose_complexity）
          - 部位間協調（coordination）

    Notes
    -----
    - 座標は FMPose3D の "world" 座標（モデル座標）であり、
      物理メートルとは限らない。単位は model-coordinate-units。
    - root は neck（関節 18）、scale は trunk 長（neck-tail_base 間距離）。
    - すべての統計は NaN 安全に処理される。
    """
    t = np.asarray(series["timestamp"], dtype=np.float64)
    cont = np.asarray(series["continuous"], dtype=np.float64)
    raw = np.asarray(series["raw"], dtype=np.float64)
    src = np.asarray(series["source"], dtype=object)
    conf = np.asarray(series["confidence"], dtype=np.float64)
    fps = float(series.get("fps", np.nan)); fps = fps if np.isfinite(fps) and fps > 0 else fallback_fps
    n = len(t); out: dict[str, Any] = {}

    out["dog3d__n_frames"] = n; out["dog3d__fps"] = fps; out["dog3d__duration_sec"] = float(t[-1] - t[0]) if n > 1 else 0.0
    out["dog3d__raw_valid_frame_fraction"] = float(np.mean(np.any(np.all(np.isfinite(raw), axis=2), axis=1))) if n else np.nan
    out["dog3d__continuous_valid_frame_fraction"] = float(np.mean(np.any(np.all(np.isfinite(cont), axis=2), axis=1))) if n else np.nan
    source_fraction(out, src, "dog3d")
    add_stats(out, "dog3d__confidence_mean_all_joints", conf.reshape(-1))

    # Coordinate statistics, continuous + raw.
    for j, name in enumerate(ANIMAL3D_KEYPOINTS):
        for d, axis in enumerate(("x", "y", "z")):
            add_stats(out, f"dog3d__joint__{name}__{axis}", cont[:, j, d])
            add_stats(out, f"dog3d__joint_raw__{name}__{axis}", raw[:, j, d])

    # Root and scale. Neck is used as root; torso length normalizes pose.
    root = cont[:, 18, :]
    trunk = pair_distance(cont[:, 18], cont[:, 7])
    scale = np.where(np.isfinite(trunk) & (trunk > 1e-9), trunk, np.nan)
    norm_pose = normalized_pose(cont, root, scale)
    for j, name in enumerate(ANIMAL3D_KEYPOINTS):
        for d, axis in enumerate(("x", "y", "z")):
            add_stats(out, f"dog3d__normalized_pose__{name}__{axis}", norm_pose[:, j, d])

    # Per-joint kinematics and trajectory descriptors.
    speeds: dict[str, np.ndarray] = {}
    for j, name in enumerate(ANIMAL3D_KEYPOINTS):
        sp = trajectory_features(out, f"dog3d__joint__{name}", cont[:, j, :], t, fps); speeds[name] = sp
        temporal_entropy_features(out, f"dog3d__joint__{name}__speed", sp)

    # Bones.
    for name, a, b in BONES:
        d = pair_distance(cont[:, a], cont[:, b]); add_stats(out, f"dog3d__bone__{name}", d)
        dn = d / np.nanmedian(trunk) if np.isfinite(np.nanmedian(trunk)) and np.nanmedian(trunk) > 0 else np.full_like(d, np.nan)
        add_stats(out, f"dog3d__bone_normalized__{name}", dn)

    # Angles, angular kinematics, ROM.
    angle_series: dict[str, np.ndarray] = {}
    for name, a, b, c in ANGLES:
        ang = angle_3d(cont[:, a], cont[:, b], cont[:, c]); angle_series[name] = ang
        add_stats(out, f"dog3d__angle__{name}", ang)
        v = np.gradient(ang, t) if n >= 3 else np.full(n, np.nan)
        aacc = np.gradient(v, t) if n >= 3 else np.full(n, np.nan)
        add_stats(out, f"dog3d__angle__{name}__angular_velocity_deg_s", v)
        add_stats(out, f"dog3d__angle__{name}__angular_acceleration_deg_s2", aacc)
        out[f"dog3d__angle__{name}__rom_deg"] = float(np.nanmax(ang) - np.nanmin(ang)) if np.isfinite(ang).any() else np.nan

    # Anatomical distances.
    relations = [
        ("eye_distance", 0, 1), ("shoulder_width", 12, 13), ("hip_width", 10, 11),
        ("front_paw_distance", 3, 4), ("back_paw_distance", 5, 6),
        ("front_left_to_back_left_paw", 3, 5), ("front_right_to_back_right_paw", 4, 6),
        ("nose_to_tail_base", 24, 7), ("nose_to_tail_end", 24, 19),
        ("nose_to_left_front_paw", 24, 3), ("nose_to_right_front_paw", 24, 4),
        ("nose_to_left_back_paw", 24, 5), ("nose_to_right_back_paw", 24, 6),
        ("tail_base_to_left_front_paw", 7, 3),      # 尾付け根 - 左前足
        ("tail_base_to_right_front_paw", 7, 4),     # 尾付け根 - 右前足
        ("tail_base_to_left_back_paw", 7, 5),       # 尾付け根 - 左後足
        ("tail_base_to_right_back_paw", 7, 6),      # 尾付け根 - 右後足
        ("tail_end_to_left_front_paw", 19, 3),      # 尾先端 - 左前足
        ("tail_end_to_right_front_paw", 19, 4),     # 尾先端 - 右前足
        ("tail_end_to_left_back_paw", 19, 5),       # 尾先端 - 左後足
        ("tail_end_to_right_back_paw", 19, 6),      # 尾先端 - 右後足
    ]
    for name, a, b in relations:
        add_stats(out, f"dog3d__distance__{name}", pair_distance(cont[:, a], cont[:, b]))

    # Centers / axes.
    neck = cont[:, 18]; tail_base = cont[:, 7]; nose = cont[:, 24]
    shoulder_center = group_mean(cont, [12, 13]); hip_center = group_mean(cont, [10, 11]); body_center = (neck + tail_base) / 2.0
    for name, pts in (("body_center", body_center), ("shoulder_center", shoulder_center), ("hip_center", hip_center), ("nose", nose)):
        sp = trajectory_features(out, f"dog3d__center__{name}", pts, t, fps)
        temporal_entropy_features(out, f"dog3d__center__{name}__speed", sp)
    add_relationship(out, "dog3d__center_relationship__nose_to_body_center", nose, body_center, t)

    axes = {
        "body_axis": tail_base - neck,
        "head_axis": nose - neck,
        "shoulder_axis": cont[:, 13] - cont[:, 12],
        "hip_axis": cont[:, 11] - cont[:, 10],
        "tail_axis": cont[:, 19] - tail_base,
    }
    for name, vec in axes.items(): add_axis_features(out, f"dog3d__axis__{name}", vec, t)
    out["dog3d__axis_relationship__body_head_angle_deg_mean"] = float(np.nanmean(angle_between_vectors(axes["body_axis"], axes["head_axis"]))) if np.isfinite(angle_between_vectors(axes["body_axis"], axes["head_axis"])).any() else np.nan
    tail_curv = angle_3d(neck, tail_base, cont[:, 25]); add_stats(out, "dog3d__tail__base_mid_angle_deg", tail_curv)
    tail_tip_curv = angle_3d(tail_base, cont[:, 25], cont[:, 19]); add_stats(out, "dog3d__tail__mid_tip_angle_deg", tail_tip_curv)

    # Group spread / energy.
    groups = {"head": HEAD, "front_limbs": FRONT_LIMBS, "back_limbs": BACK_LIMBS, "paws": PAWS, "tail": TAIL, "body": BODY}
    for gname, idxs in groups.items():
        gp = group_mean(cont, idxs); gv = gp[:, None, :] - cont[:, idxs, :]
        spread = np.nanmean(norm_rows(gv.reshape(-1, 3)).reshape(n, len(idxs)), axis=1)
        add_stats(out, f"dog3d__spread__{gname}", spread)
        gs = trajectory_features(out, f"dog3d__group__{gname}", gp, t, fps)
        spectral_features(out, f"dog3d__group__{gname}__speed", gs, t); autocorr_features(out, f"dog3d__group__{gname}__speed", gs, t); temporal_entropy_features(out, f"dog3d__group__{gname}__speed", gs)
        event_bout_features(out, f"dog3d__group__{gname}__speed", gs, t)

    # Symmetry.
    symmetry_pairs = [
        ("front_thigh", 8, 14, 9, 15), ("front_lower", 14, 3, 15, 4),
        ("back_thigh", 10, 16, 11, 17), ("back_lower", 16, 5, 17, 6),
        ("shoulder_leg", 12, 8, 13, 9),
    ]
    for name, a1, b1, a2, b2 in symmetry_pairs:
        left = pair_distance(cont[:, a1], cont[:, b1]); right = pair_distance(cont[:, a2], cont[:, b2])
        add_stats(out, f"dog3d__symmetry__{name}__difference", left-right); add_stats(out, f"dog3d__symmetry__{name}__abs_difference", np.abs(left-right)); add_stats(out, f"dog3d__symmetry__{name}__ratio", left / np.where(np.abs(right)>1e-12, right, np.nan))

    # Paw coordination / gait proxies.
    for n1, n2, label in (("left_front_paw", "right_front_paw", "front_paws"), ("left_back_paw", "right_back_paw", "back_paws"), ("left_front_paw", "right_back_paw", "diag_left_front_right_back"), ("right_front_paw", "left_back_paw", "diag_right_front_left_back")):
        x, y = speeds[n1], speeds[n2]; ok = np.isfinite(x)&np.isfinite(y)
        out[f"dog3d__gait__{label}__speed_correlation"] = float(np.corrcoef(x[ok], y[ok])[0,1]) if ok.sum()>=3 and np.std(x[ok])>0 and np.std(y[ok])>0 else np.nan
        coordination_lag(out, f"dog3d__gait__{label}", x, y, t, max_lag_sec=1.5)
    for name in ("left_front_paw", "right_front_paw", "left_back_paw", "right_back_paw"):
        spectral_features(out, f"dog3d__paw__{name}", speeds[name], t); autocorr_features(out, f"dog3d__paw__{name}", speeds[name], t)

    # Body center curvature / 3D turning.
    _, acc_bc, _ = derivative_series(body_center, t)
    v_bc, _, _ = derivative_series(body_center, t)
    cross = np.linalg.norm(np.cross(v_bc[:-1], v_bc[1:]), axis=1) if n > 2 else np.array([])
    den = np.maximum(np.linalg.norm(v_bc[:-1], axis=1) ** 3, 1e-12) if n > 2 else np.array([])
    curvature = cross / den if n > 2 else np.array([])
    add_stats(out, "dog3d__body_center__curvature", curvature)
    add_stats(out, "dog3d__body_center__acceleration_vector_norm", norm_rows(acc_bc))

    # PCA pose complexity.
    pca_pose_features(out, "dog3d__pose_complexity", cont, neck)

    # Motion coordination across representative body parts.
    rep = {"head": speeds["nose"], "front_paw_left": speeds["left_front_paw"], "front_paw_right": speeds["right_front_paw"], "back_paw_left": speeds["left_back_paw"], "back_paw_right": speeds["right_back_paw"], "tail_end": speeds["tail_end"]}
    for a_name, a_sig in rep.items():
        for b_name, b_sig in rep.items():
            if a_name >= b_name: continue
            ok = np.isfinite(a_sig) & np.isfinite(b_sig)
            r = float(np.corrcoef(a_sig[ok], b_sig[ok])[0,1]) if ok.sum()>=3 and np.std(a_sig[ok])>0 and np.std(b_sig[ok])>0 else np.nan
            out[f"dog3d__coordination__{a_name}__{b_name}__speed_corr"] = r

    location_features(out, series)
    return out



# ============================================================
# Excel
# ============================================================
def _feature_category(name: str) -> str:
    if name.startswith("dog3d__joint_raw__"): return "raw_joint_position"
    if name.startswith("dog3d__joint__"): return "joint_kinematics"
    if name.startswith("dog3d__normalized_pose__"): return "normalized_pose"
    if name.startswith("dog3d__bone_normalized__"): return "normalized_bone"
    if name.startswith("dog3d__bone__"): return "bone_geometry"
    if name.startswith("dog3d__angle__"): return "joint_angle"
    if name.startswith("dog3d__axis__"): return "orientation"
    if name.startswith("dog3d__spread__"): return "pose_spread"
    if name.startswith("dog3d__group__"): return "group_kinematics"
    if name.startswith("dog3d__gait__"): return "gait_coordination"
    if name.startswith("dog3d__coordination__"): return "coordination"
    if name.startswith("dog3d__symmetry__"): return "symmetry"
    if name.startswith("dog3d__pca__") or "__pca__" in name: return "pose_complexity"
    if "__spectral__" in name: return "frequency_domain"
    if "__autocorr__" in name: return "autocorrelation"
    if "__entropy" in name or "__hjorth__" in name: return "nonlinear_time_series"
    if "__source_fraction__" in name or name.startswith("dog3d__confidence"): return "provenance_qc"
    return "metadata_or_other"

def _write_feature_sheet(writer, df: pd.DataFrame, sheet_name: str, max_columns: int) -> None:
    import copy
    key_cols = [c for c in ("session", "phase", "camera", "result", "source_file", "status", "selected",
                            "selected_camera", "selected_untracked_ratio", "selected_switch_count",
                            "camera_candidates") if c in df.columns]
    feature_cols = [c for c in df.columns if c not in key_cols]
    chunks = [feature_cols[i:i + max_columns - len(key_cols)] for i in range(0, len(feature_cols), max_columns - len(key_cols))] or [[]]
    for chunk_idx, chunk in enumerate(chunks, 1):
        name = sheet_name if len(chunks) == 1 else f"{sheet_name}_{chunk_idx:02d}"
        sub = df[key_cols + chunk]
        sub.to_excel(writer, sheet_name=name, index=False)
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
    summary = df.groupby(["camera", "status"], dropna=False).size().reset_index(name="rows") if not df.empty else pd.DataFrame()
    catalog = pd.DataFrame({"feature_name": list(df.columns), "category": [_feature_category(str(c)) for c in df.columns]})
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        catalog.to_excel(writer, sheet_name="feature_catalog", index=False)
        for cam in cameras:
            sub = df[df["camera"] == cam].copy()
            if not sub.empty: sub = sub.sort_values(["session", "phase", "source_file"]).reset_index(drop=True)
            _write_feature_sheet(writer, sub, cam, max_columns_per_sheet)
        # 3d_human と同じカメラの行をカメラをまたいで 1 枚にまとめる (検定はこのシートを使う)
        if "selected" in df.columns:
            sel = df[df["selected"] == 1]
            if not sel.empty:
                _write_feature_sheet(writer, sel.sort_values(["session", "phase"]).reset_index(drop=True), "selected",
                                     max_columns_per_sheet)
    print(f"[DOG] workbook sheets: {len(writer.book.sheetnames) if hasattr(writer, 'book') else 'written'}")


# ============================================================
# Dataset
# ============================================================
def _process_one(job: tuple) -> dict[str, Any]:
    """1 ファイル分の特徴量抽出（並列実行用）. 失敗時は skip_errors に従う."""
    i, n, item, result, fallback_fps, skip_errors = job
    p = item["path"]
    print(f"[DOG {i}/{n}] {item['session']} | {item['phase']} | {item['camera']} | {p.name}", flush=True)
    base = {"session": item["session"], "phase": item["phase"], "camera": item["camera"], "result": result,
            "source_file": p.name, **item.get("selection", {})}
    try:
        feat = extract_dog_features(load_dog_json(p), fallback_fps)
        return {**base, "status": "success", **feat}
    except Exception as exc:
        print(f"[DOG ERROR] {p}: {type(exc).__name__}: {exc}", flush=True)
        if not skip_errors:
            raise
        return {**base, "status": f"error: {type(exc).__name__}: {exc}"}


def process_dataset(root: Path, output: Path, session_excel: Path, session: str | None, phase: str | None, direct_json: Path | None, fallback_fps: float, skip_errors: bool, max_columns_per_sheet: int = 14000, workers: int = 1) -> pd.DataFrame:
    mapping = load_session_results(session_excel)
    files = discover_pose_files(root, session, phase, direct_json)
    if not files: raise RuntimeError("No dog FMPose3D JSON files found.")
    # 3d_human と同じ選び方で、セッションごとに使うカメラ (web か camera) の動画に印を付ける
    table = load_switch_table(session_excel)
    selections = {s: select_camera(table, s) for s in {f["session"] for f in files}}
    for f in files:
        sel = selections[f["session"]]
        f["selection"] = {"selected": int(sel is not None and is_selected_file(f, files, sel)), **selection_qc(sel)}
    for s, sel in sorted(selections.items()):
        if sel is not None: print(f"[CAMERA] {s}: {sel['camera']} を使用 ({selection_qc(sel)['camera_candidates']})")
    jobs = [(i, len(files), item, mapping.get((item["session"], item["phase"]), np.nan), fallback_fps, skip_errors)
            for i, item in enumerate(files, 1)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_process_one, jobs, chunksize=1))
    else:
        rows = [_process_one(j) for j in jobs]
    df = pd.DataFrame(rows)
    write_workbook(df, output, max_columns_per_sheet=max_columns_per_sheet)
    print(f"[DOG] wrote: {output}")
    print(f"[DOG] rows: {len(df)} | columns: {len(df.columns)}")
    return df


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CRONOS maximum 3D dog feature extractor")
    ap.add_argument("--root", default=None)
    ap.add_argument("--session-excel", default=None)
    ap.add_argument("--output", default=None, help=f"Excel output; default {OUTPUT_FILENAME}")
    ap.add_argument("--session", default=None)
    ap.add_argument("--phase", default=None)
    ap.add_argument("--json", default=None, help="Direct dog FMPose3D JSON")
    ap.add_argument("--fallback-fps", type=float, default=30.0)
    ap.add_argument("--skip-errors", action="store_true")
    ap.add_argument("--max-columns-per-sheet", type=int, default=14000, help="Excel列数上限。複数sheetへ分割して保存")
    ap.add_argument("--workers", type=int, default=1, help="並列プロセス数（JSON 1 本あたり数 GB のメモリを使う）")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.root).expanduser().resolve() if args.root else detect_cronos_root()
    session_excel = Path(args.session_excel).expanduser().resolve() if args.session_excel else detect_session_excel()
    out_dir = detect_output_dir()
    output = Path(args.output).expanduser().resolve() if args.output else out_dir / OUTPUT_FILENAME
    if not root.exists() and args.json is None: raise FileNotFoundError(root)
    process_dataset(root, output, session_excel, args.session, args.phase, Path(args.json).expanduser().resolve() if args.json else None, args.fallback_fps, args.skip_errors, args.max_columns_per_sheet, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
