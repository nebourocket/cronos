# -*- coding: utf-8 -*-
"""試行時間に関係する特徴量（列）を見分けて除く（2026-10-10. ユーザー指定・絶対）.

失敗した試行は成功した試行より約 1.5 倍長いので, 試行の長さそのもの・フレーム数・標本数・
回数・区間の長さ・二乗和や合計・フェーズ開始からの経過時間は, 長さだけで成功と失敗の差が出る.
これらは特徴量の表（feature_extractor_*.py の出力）にも検定（test_*.py）にも入れない.

残すもの（試行の長さではない時間）の例:
    P 波の持続時間（p_duration_ms）, 重み付き平均（duration_weighted_*）, SCR の回復時間,
    遅れ（lag_sec・latency）, 1 秒あたり・1 分あたりの率（per_sec / per_min）, 区間の重なり率（bout_jaccard_overlap）
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# numpy 1 系でも抽出器が動くように（np.trapezoid は numpy 2 で np.trapz の名前を変えたもの. 計算は同じ）
if not hasattr(np, "trapezoid"):
    np.trapezoid = np.trapz

TIME_FEATURE_PATTERN = re.compile(
    r"duration_sec|bout_duration|duration_cv|n_frames|frame_count|frames_observed|n_samples|sample_count|n_valid"
    r"|_length_sec|sample_time_fine|count|n_activity|bouts?$|n_bouts|bout_sec|inactive_sec|n_events|n_peaks|n_beats"
    r"|(^|_)steps?(_|$)|l2_energy|(^|__)path_length$|_sum$|__n$|(^|_)first_\w*_sec$|overlap_sec|qc_overlap"
    r"|n_windows|n_records|n_duplicate|n_invalid|n_negative"  # 2026-10-11: 窓・レコード・時刻異常の数も試行長に比例
    # 2026-10-11: 拍の総数・角変位の累積・Empatica の二乗和と絶対値和（energy は合計）・DTW の累積距離
    r"|total_beats|total_angular_displacement|^human_\w+__(abs_)?energy$|__dtw_distance$"
    r"|last_end_sec",  # 2026-10-11: 音声の最後の語の終了時刻（フェーズ開始からの経過時間）
    re.I,
)

# 音声の品質・来歴の列（検定しない. 2026-10-11）: 信号の品質（クリップ率・DC・欠損率など）, 抽出環境の版, 有効区間の割合
AUDIO_QC_MARKERS = ("__qc__", "__provenance__", "valid_fraction", "feature_valid", "insufficient_samples", "__coverage")

# 表を結合・検定するためのキー列は消さない
KEY_COLUMNS = {"session", "phase", "result", "result_raw", "camera", "track_id", "status", "source_file", "view",
               "dog", "dog_name", "breed"}


def is_time_feature(name: str) -> bool:
    """試行時間に関係する列か."""
    return str(name) not in KEY_COLUMNS and bool(TIME_FEATURE_PATTERN.search(str(name)))


def drop_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """試行時間に関係する列を除いた表を返す."""
    drop = [c for c in df.columns if is_time_feature(c)]
    if drop:
        print(f"[time_features] 試行時間に関係する {len(drop)} 列を除く（例: {', '.join(map(str, drop[:3]))}）", flush=True)
    return df.drop(columns=drop)


SESSION_EXCEL_CANDIDATES = ["/cronos_data/SESSION.xlsx", "/mnt/c/cronos_data_edit/SESSION.xlsx", "C:/cronos_data_edit/SESSION.xlsx"]


def session_durations(excel: str | None = None) -> pd.DataFrame:
    """SESSION.xlsx の Sheet1 から (session, phase, duration, result) を返す.

    試行長は特徴量としては使わない. 試行長との相関の確認・統制と, 試行の基本統計の図にだけ使う.
    result は RESULT を 0/1 にしたもの（PRE は NaN）.
    """
    from pathlib import Path

    path = excel or next(p for p in SESSION_EXCEL_CANDIDATES if Path(p).exists())
    s = pd.read_excel(path)
    out = pd.DataFrame({
        "session": s["SESSION_ID"].astype(str).str.strip(),
        "phase": s["FOLDER_PATH"].astype(str).str.rstrip("/").str.split("/").str[-1].str.upper(),
        "duration": pd.to_numeric(s["DURATION_SEC"], errors="coerce"),
        "result": pd.to_numeric(s["RESULT"].replace({True: 1, False: 0, "True": 1, "False": 0}), errors="coerce"),
    })
    return out[out["phase"].str.startswith("PHASE")].reset_index(drop=True)
