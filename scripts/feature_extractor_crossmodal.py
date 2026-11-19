"""
CRONOS Research-Grade Human-Dog Cross-Modal Feature Extractor
================================================================

CRONOS プロジェクトにおける「研究グレード」のヒト-犬クロスモーダル特徴量抽出器。

このモジュールは、犬とヒトの複数モダリティ（動作・生理・音声）の時系列データを
厳密に時間整列し、二変量・多変量・因果・非線形・周波数領域の特徴量を
科学的妥当性を保ちながら抽出する。

This revision focuses on scientific validity of time alignment, missing-data
handling, multichannel audio, pose timing, and directional information.

本リビジョンでは、以下の科学的妥当性に重点を置いている：
  - 時間整列（time alignment）
  - 欠損データ処理（missing-data handling）
  - マルチチャンネル音声（multichannel audio）
  - 姿勢タイミング（pose timing）
  - 方向性情報（directional information）

Key rules
---------
* No extrapolation.
    → 外挿は一切行わない。観測範囲外は NaN のまま保持する。

* Long gaps are never collapsed into artificial temporal adjacency.
    → 長いギャップを人工的に隣接させない。
      非連続な区間を跨いだ時系列解析は行わない。

* All advanced time-series features are computed on contiguous valid segments.
    → 高度な時系列特徴量（ラグ相関・DTW・周波数解析など）は、
      連続した有効区間（contiguous valid segments）のみで計算する。

* Cross-sectional statistics may use all valid paired samples.
    → 一方、断面統計（平均・分散・相関など）は、
      有効なペアサンプル全体を使用してよい。

* Audio channels are preserved independently.
    → 音声チャンネルは独立に保持する。ミックスダウンしない。
      各チャンネルごとに別々の特徴量を抽出する。

* Lag sign convention: positive lag means X leads Y, i.e. corr(X[t], Y[t+lag]).
    → ラグの符号規約：正のラグは X が Y を先行することを意味する。
      すなわち corr(X[t], Y[t+lag]) を計算する。

* Granger direction labels are explicit: DOG->HUMAN and HUMAN->DOG.
    → グレンジャー因果の方向ラベルは明示的：
      DOG->HUMAN（犬→ヒト）と HUMAN->DOG（ヒト→犬）を区別する。

* "Gaussian TE" is reported only as the linear-Gaussian predictive information
  equivalent, never as a claim of nonlinear transfer entropy.
    → 「ガウス転送エントロピー」は、線形ガウス予測情報量としてのみ報告し、
      非線形転送エントロピーであるとは決して主張しない。

* Pose modality is 3D-only: human = RTMW3D-X (*_pose_rtmw3d.json, 133-joint,
  root-relative) and dog = FMPose3D (*_dog_pose_fmpose3d.json, 26-joint
  model-world coordinates). 2D skeleton inputs (ViTPose / DWPose / dog npy)
  are no longer read.
    → 姿勢モダリティは 3D のみ：ヒトは RTMW3D-X（*_pose_rtmw3d.json、133 関節・
      根元相対）、犬は FMPose3D（*_dog_pose_fmpose3d.json、26 関節・モデル
      ワールド座標）。2D 骨格入力（ViTPose / DWPose / 犬 npy）は読み込まない。

* Pose motion is median joint speed (model units/sec) using actual timestamps
  when available. Human RTMW3D motion uses the body-17 joints only.
    → 姿勢の motion は関節速度の中央値（モデル単位/秒）として計算する。
      実際のタイムスタンプが利用可能な場合はそれを使用する。
      ヒト RTMW3D の motion は body 17 関節のみを使用する。

* Pose JSONs are paired by the same source video (``Config.pose_view``,
  default webcamera), so dog and human never come from different cameras.
    → 犬とヒトの姿勢 JSON は同じ動画 (既定は webcamera) から作ったものを組にする。
      視点が混ざらない。

* RTMW3D axes are x = right, y = DOWN, z = depth. Heights use -y.
    → RTMW3D の軸は x = 右, y = 下, z = 奥行き。高さには -y を使う (z は高さではない)。

* Dog frames are used only when the detector observed the dog (bbox_observed).
    → 犬は検出器が犬を見つけたフレーム (bbox_observed) だけを使う。
      JSON の連続版は見失ったフレームを補間で埋めているため。

* Dog–human spatial interaction (image-plane distance, approach, gaze) lives in
  feature_extractor_interaction.py, not here.
    → 犬-ヒトの空間相互作用 (画像上の距離・接近・注視) は
      feature_extractor_interaction.py で扱う。

* Every pair carries overlap/coverage/segment QC and an explicit alignment mode.
    → すべてのペアは overlap/coverage/segment の QC と、
      明示的なアライメントモードを持つ。

Outputs
-------
- crossmodal.xlsx
    → 出力は crossmodal.xlsx の 1 ファイルのみ。
      特徴量本体、QC、再現性情報（config_hash など）を
      同一ブック内の別シート（crossmodal / QC / Metadata）に保存する。

Design philosophy
-----------------
このモジュールの設計思想は以下の 3 点に集約される：

1. **厳密性（Rigor）**
   - 外挿禁止、ギャップ跨ぎ禁止、連続区間のみでの時系列解析
   - すべてのペアに QC を付与
   - 方向性・因果性を明示的に扱う

2. **再現性（Reproducibility）**
   - config_json / config_hash を出力に含める
   - source_files を記録
   - アライメントモードを記録

3. **多面性（Multi-faceted）**
   - 二変量・多変量・周波数・非線形・因果・空間の各側面を網羅
   - 複数モダリティ（動作・生理・音声）を統合
   - ペアワイズ解析とクロスアキシャル解析の両方を実行

Scientific caution
------------------
- 各デバイスのクロックは外部同期されていないため、
  位相相対（phase-relative）のアライメントであることに注意。
- 転送エントロピーは線形ガウス近似のみ。
- ヒト姿勢は根元（骨盤）相対、犬姿勢は FMPose3D のモデルワールド座標であり、
  外部校正された物理メートルではない。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from time_features import drop_time_features  # 試行時間に関係する列は出力しない（2026-10-10）
from scipy import signal, stats

from person_id_switch import (
    ANALYSIS_CAMERAS,
    PARTICIPANT_TRACK_IDS,
    camera_key,
    coverage_summary,
    load_switch_table,
    participant_track_ids,
    select_camera,
    selection_qc,
)

try:
    avro_datafile = importlib.import_module("avro.datafile")
    avro_io = importlib.import_module("avro.io")
except ModuleNotFoundError:
    avro_datafile = None
    avro_io = None

try:
    import soundfile as sf
except ModuleNotFoundError:
    sf = None

try:
    from scipy.io import wavfile
except Exception:
    wavfile = None

try:
    from sklearn.cross_decomposition import CCA
    from sklearn.decomposition import PCA
except ModuleNotFoundError:
    CCA = None
    PCA = None

try:
    from statsmodels.tsa.stattools import grangercausalitytests
except ModuleNotFoundError:
    grangercausalitytests = None

try:
    import pyedflib
except ModuleNotFoundError:
    pyedflib = None

PHASES = ("PHASE1", "PHASE2", "PHASE3")
EPS = 1e-12

HUMAN3D_NUM_KPTS = 133
HUMAN3D_BODY17 = list(range(17))
HUMAN3D_NOSE = 0
HUMAN3D_LWRIST = 9
HUMAN3D_RWRIST = 10
DOG3D_NUM_JOINTS = 26

DOG3D_HEAD = [0, 1, 2, 20, 21, 22, 23, 24]  # eyes, mouth_mid, ears, mouths, nose
DOG3D_FRONT_LIMBS = [12, 13, 8, 9, 14, 15, 3, 4]  # shoulders, thighs, knees, paws
DOG3D_BACK_LIMBS = [10, 11, 16, 17, 5, 6]  # thighs, knees, paws
DOG3D_PAWS = [3, 4, 5, 6]
DOG3D_TAIL = [7, 25, 19]  # tail_base, tail_mid, tail_end
DOG3D_NOSE = 24
DOG3D_TAIL_BASE = 7
DOG3D_NECK = 18

DOG3D_ANGLES = [
    ("left_front", 12, 8, 14),
    ("right_front", 13, 9, 15),
    ("left_front_lower", 8, 14, 3),
    ("right_front_lower", 9, 15, 4),
    ("left_back", 7, 10, 16),
    ("right_back", 7, 11, 17),
    ("left_back_lower", 10, 16, 5),
    ("right_back_lower", 11, 17, 6),
    ("trunk", 24, 18, 7),
    ("left_shoulder", 24, 12, 8),
    ("right_shoulder", 24, 13, 9),
    ("tail_base", 18, 7, 25),
]

DOG3D_BONES = [
    ("nose_left_eye", 24, 0),
    ("nose_right_eye", 24, 1),
    ("left_eye_left_ear", 0, 20),
    ("right_eye_right_ear", 1, 21),
    ("nose_mouth_mid", 24, 2),
    ("mouth_mid_left_mouth", 2, 22),
    ("mouth_mid_right_mouth", 2, 23),
    ("nose_neck", 24, 18),
    ("neck_left_shoulder", 18, 12),
    ("neck_right_shoulder", 18, 13),
    ("left_shoulder_left_front_thigh", 12, 8),
    ("right_shoulder_right_front_thigh", 13, 9),
    ("left_front_thigh_left_front_knee", 8, 14),
    ("right_front_thigh_right_front_knee", 9, 15),
    ("left_front_knee_left_front_paw", 14, 3),
    ("right_front_knee_right_front_paw", 15, 4),
    ("neck_tail_base", 18, 7),
    ("tail_base_left_back_thigh", 7, 10),
    ("tail_base_right_back_thigh", 7, 11),
    ("left_back_thigh_left_back_knee", 10, 16),
    ("right_back_thigh_right_back_knee", 11, 17),
    ("left_back_knee_left_back_paw", 16, 5),
    ("right_back_knee_right_back_paw", 17, 6),
    ("tail_base_tail_mid", 7, 25),
    ("tail_mid_tail_end", 25, 19),
]


@dataclass(frozen=True)
class Config:
    """
    CRONOS クロスモーダル特徴抽出器の設定パラメータを保持する不変データクラス。

    frozen=True により、インスタンス生成後は変更不可。
    これにより config_hash が決定的になり、再現性が保証される。

    各パラメータは以下のカテゴリに分類される：
      - サンプリング周波数（kinematic_fs, physio_fs, pose_fps_fallback）
      - 時間単位（movella_time_unit）
      - ラグ・オーバーラップ制約（max_lag_sec, min_overlap_*）
      - 補間・信頼度（max_interp_gap_sec, confidence_threshold）
      - イベント検出（event_*）
      - 解析規模制限（dtw_max_len, crqa_max_len, mi_bins, granger_lag）
      - 音声・乱数（max_audio_channels_per_file, random_seed）
    """

    kinematic_fs: float = 10.0

    physio_fs: float = 4.0

    pose_fps_fallback: float = 30.0

    # 姿勢 JSON を取る視点。動画 stem にこの文字列 (区切り記号は無視) を含むものを使う。
    # webcamera は犬・ヒトの検出率が最も高い (S001〜S03x の中央値: 犬 0.76 / ヒト 0.99)。
    pose_view: str = "webcamera"

    # SampleTimeFine の 1 目盛りは 100 µs (60 Hz で約 167 ずつ増え、試行長と中央値 0.02 秒で一致)。
    # 2026-10-17 まで "us" と読んでいて、Movella の時間が 100 分の 1 に縮んでいた (#550)
    movella_time_unit: str = "100us"

    max_lag_sec: float = 10.0

    min_overlap_kin_sec: float = 5.0

    min_overlap_physio_sec: float = 20.0

    max_interp_gap_sec: float = 1.0

    confidence_threshold: float = 0.30

    event_percentile: float = 65.0

    event_min_distance_sec: float = 0.50

    event_response_sec: float = 2.0

    dtw_max_len: int = 500

    crqa_max_len: int = 250

    mi_bins: int = 10

    granger_lag: int = 2

    max_audio_channels_per_file: int = 16

    random_seed: int = 20260908


CFG = Config()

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
    Path("/mnt/c/knowledge/dev/cronos/data/output"),
    Path("C:/knowledge/dev/cronos/data/output"),
    Path("D:/knowledge/dev/cronos/data/output"),
]


def config_json(cfg: Config) -> str:
    return json.dumps(
        asdict(cfg), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def config_hash(cfg: Config) -> str:
    return hashlib.sha256(config_json(cfg).encode("utf-8")).hexdigest()[:16]


def detect_cronos_root() -> Path:
    env = os.getenv("CRONOS_SESSION_ROOT")
    if env and Path(env).exists():
        return Path(env)
    for p in CRONOS_ROOT_CANDIDATES:
        if p.exists():
            return p
    return CRONOS_ROOT_CANDIDATES[0]


def detect_session_excel() -> Path:
    env = os.getenv("CRONOS_SESSION_EXCEL")
    if env and Path(env).exists():
        return Path(env)
    for p in SESSION_EXCEL_CANDIDATES:
        if p.exists():
            return p
    return SESSION_EXCEL_CANDIDATES[0]


# 参加者の track_id 表 (PERSON_ID_SWITCH) を読む SESSION.xlsx。run() で設定する
PERSON_SWITCH_EXCEL: Optional[Path] = None
PARTICIPANT = "participant"


def _selected_camera(phase_dir: Path) -> Optional[dict]:
    """そのセッションで使うカメラ (person_id_switch.select_camera)。記録が無ければ None。"""
    table = load_switch_table(PERSON_SWITCH_EXCEL or detect_session_excel())
    return select_camera(table, phase_dir.parent.name)


def _human_pose_label(tid: Any) -> str:
    """特徴量名に使うヒトの呼び名 (track 1 → p1、参加者 → participant)。"""
    return PARTICIPANT if tid == PARTICIPANT else f"p{tid}"


def detect_output_dir() -> Path:
    env = os.getenv("CRONOS_OUTPUT_DIR")
    if env:
        p = Path(env)
        p.mkdir(parents=True, exist_ok=True)
        return p
    for p in OUTPUT_DIR_CANDIDATES:
        if p.parent.exists():
            p.mkdir(parents=True, exist_ok=True)
            return p
    p = Path("output")
    p.mkdir(parents=True, exist_ok=True)
    return p


def parse_result(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        return v if v in (0.0, 1.0) else np.nan
    v = str(value).strip().lower()
    if v in {"1", "1.0", "true", "yes", "y", "success", "succeeded"}:
        return 1.0
    if v in {"0", "0.0", "false", "no", "n", "failure", "failed"}:
        return 0.0
    return np.nan


def load_session_results(path: Path) -> dict[tuple[str, str], float]:
    if not path.exists():
        return {}
    try:
        df = pd.read_excel(path)
    except Exception as exc:
        print(f"[SESSION WARNING] {exc}")
        return {}
    df.columns = [str(c).strip() for c in df.columns]
    if not {"SESSION_ID", "FOLDER_PATH", "RESULT"}.issubset(df.columns):
        return {}
    df["SESSION_ID"] = df["SESSION_ID"].astype(str).str.strip()

    def phase_from_path(p: Any) -> Optional[str]:
        if pd.isna(p):
            return None
        parts = str(p).replace("\\", "/").split("/")
        return next((ph for ph in PHASES if ph in parts), None)

    df["phase"] = df["FOLDER_PATH"].map(phase_from_path)
    df["result_value"] = df["RESULT"].map(parse_result)
    return {
        (str(r.SESSION_ID), str(r.phase)): float(r.result_value)
        for r in df.dropna(subset=["phase"]).itertuples()
    }


def _merge_chunks(
    chunks: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    複数の (時刻, 値) チャンクを 1 つの時系列に統合する関数。

    Empatica / Movella などのデバイスは、データを複数のチャンク
    （記録セッション）に分けて出力することがある。
    この関数はそれらを連結し、時刻順にソート・重複除去する。

    Parameters
    ----------
    chunks : list[tuple[np.ndarray, np.ndarray]]
        (時刻, 値) のタプルのリスト。

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (時刻, 値) の統合済みペア。
        sanitize_time_values によりソート・重複除去済み。

    Notes
    -----
    - 空リストの場合は空配列を返す。
    - np.concatenate で連結した後、sanitize_time_values で
      ソート・重複集約・NaN 処理を行う。
    - 時刻の重複は平均で集約される。
    """
    if not chunks:
        return np.empty(0), np.empty(0)
    t = np.concatenate([c[0] for c in chunks])
    x = np.concatenate([c[1] for c in chunks])
    return sanitize_time_values(t, x)


def load_empatica_signals(phase_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Empatica（EmbracePlus）の Avro ファイルから各種生理信号を読み込む関数。

    読み込む信号：
      - 加速度（x, y, z）: ネイティブチャンネルを独立に保持
      - 加速度の大きさ（acc_mag）: 3 軸のノルム
      - EDA（皮膚電気活動）
      - 体温（temp）
      - 心拍（hr）: systolicPeaks から算出

    さらに、加速度を ENU 座標系に自動整列し、整列メタ情報も記録する。

    Parameters
    ----------
    phase_dir : Path
        フェーズのディレクトリ。*.avro ファイルを含む。

    Returns
    -------
    dict[str, tuple[np.ndarray, np.ndarray]]
        キーと (時刻, 値) のペアを持つ辞書。
        主なキー：
          - "acc_x", "acc_y", "acc_z" : ENU 座標系の加速度
          - "acc_mag"                 : 加速度の大きさ
          - "eda"                     : 皮膚電気活動
          - "temp"                    : 体温
          - "hr"                      : 心拍数 [bpm]
          - "emp_acc__align_*"        : 整列メタ情報

    Notes
    -----
    - avro ライブラリが無い場合は空辞書を返す。
    - タイムスタンプは ACCELEROMETER の timestampStart の最小値を基準とする
      （phase-relative time base）。
    - 加速度の変換係数はデフォルト 0.00048828125 g/count
      （EmbracePlus ±16g, 16-bit: 32g / 65536）。
    - 3 軸の加速度は独立に再構築した後、共通の有効区間で magnitude を計算する。
    - ENU 整列は重力ベクトルベース（_align_to_enu）で行う。
    - EDA / 体温は values 配列から読み込む。
    - 心拍は systolicPeaks の peaksTimeNanos から RR 間隔を計算し、
      0.25〜2.5 秒の範囲のもののみ採用する。
    """
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if avro_datafile is None or avro_io is None:
        return out
    files = sorted([*phase_dir.glob("*.avro"), *phase_dir.glob("*.AVRO")])
    if not files:
        return out

    records: list[dict[str, Any]] = []
    try:
        for path in files:
            with path.open("rb") as f:
                reader = avro_datafile.DataFileReader(f, avro_io.DatumReader())
                try:
                    records.extend([r for r in reader if isinstance(r, dict)])
                finally:
                    reader.close()
    except Exception as exc:
        print(f"[EMPATICA ERROR] {phase_dir}: {exc}")
        return out

    raw_records = [
        r.get("rawData", {}) for r in records if isinstance(r.get("rawData", {}), dict)
    ]
    accel_starts_us: list[float] = []
    for raw in raw_records:
        s = raw.get("accelerometer")
        if isinstance(s, dict):
            try:
                st = float(s.get("timestampStart", np.nan))
                if np.isfinite(st):
                    accel_starts_us.append(st)
            except Exception:
                pass
    if not accel_starts_us:
        return out
    base_us = min(accel_starts_us)

    acc_chunks: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        "x": [],
        "y": [],
        "z": [],
    }
    for raw in raw_records:
        s = raw.get("accelerometer")
        if not isinstance(s, dict):
            continue
        try:
            st = float(s.get("timestampStart", np.nan))
            fs0 = float(s.get("samplingFrequency", np.nan))
            if not np.isfinite(st) or not np.isfinite(fs0) or fs0 <= 0:
                continue
            arrays = {a: finite_array(s.get(a, [])) for a in "xyz"}
            n = min((len(v) for v in arrays.values()), default=0)
            if n <= 0:
                continue
            fac = s.get("conversionFactor", None)
            fac = 0.00048828125 if fac is None else float(fac)
            t = (st - base_us) / 1e6 + np.arange(n) / fs0
            for a in "xyz":
                acc_chunks[a].append((t, arrays[a][:n] * fac))
        except Exception:
            continue
    for a in "xyz":
        if acc_chunks[a]:
            out[f"acc_{a}"] = _merge_chunks(acc_chunks[a])
    if all(f"acc_{a}" in out for a in "xyz"):
        grid = np.arange(
            max(out[f"acc_{a}"][0][0] for a in "xyz"),
            min(out[f"acc_{a}"][0][-1] for a in "xyz") + 0.5 / 32.0,
            1 / 32.0,
        )
        vals = []
        masks = []
        for a in "xyz":
            v, m = interpolate_on_grid(*out[f"acc_{a}"], grid, 0.25)
            vals.append(v)
            masks.append(m)
        if vals:
            arr = np.column_stack(vals)
            valid = np.all(np.isfinite(arr), axis=1)
            out["acc_mag"] = (grid[valid], np.linalg.norm(arr[valid], axis=1))

    if all(f"acc_{a}" in out for a in "xyz"):
        t_grid = out["acc_x"][0]
        acc_3d = np.column_stack(
            [
                np.interp(
                    t_grid,
                    out[f"acc_{a}"][0],
                    out[f"acc_{a}"][1],
                    left=np.nan,
                    right=np.nan,
                )
                for a in "xyz"
            ]
        )
        fs_emp = 32.0  # Empatica accelerometer nominal fs
        arr_enu, _, R, align_info = _align_to_enu(acc_3d, fs_emp)

        out["emp_acc__align_R"] = (t_grid.copy(), R.flatten())
        gs = align_info.get("gravity_sensor", np.array([np.nan, np.nan, np.nan]))
        out["emp_acc__align_gravity_sensor_x"] = (
            t_grid.copy(),
            np.full(len(t_grid), gs[0]),
        )
        out["emp_acc__align_gravity_sensor_y"] = (
            t_grid.copy(),
            np.full(len(t_grid), gs[1]),
        )
        out["emp_acc__align_gravity_sensor_z"] = (
            t_grid.copy(),
            np.full(len(t_grid), gs[2]),
        )
        out["emp_acc__align_static_ratio"] = (
            t_grid.copy(),
            np.full(len(t_grid), align_info.get("static_ratio", np.nan)),
        )
        out["emp_acc__align_method"] = (
            t_grid.copy(),
            np.full(len(t_grid), "gravity_static"),
        )
        if "warning" in align_info:
            out["emp_acc__align_warning"] = (t_grid.copy(), np.full(len(t_grid), 1.0))
        for name, col in zip("xyz", range(3)):
            out[f"acc_{name}"] = (t_grid.copy(), arr_enu[:, col])
        out["acc_mag"] = (t_grid, np.linalg.norm(arr_enu, axis=1))

    for raw_key, out_key in (("eda", "eda"), ("temperature", "temp")):
        chunks: list[tuple[np.ndarray, np.ndarray]] = []
        for raw in raw_records:
            s = raw.get(raw_key)
            if not isinstance(s, dict):
                continue
            try:
                st = float(s.get("timestampStart", np.nan))
                fs0 = float(s.get("samplingFrequency", np.nan))
                vals = finite_array(s.get("values", []))
                if np.isfinite(st) and fs0 > 0 and len(vals):
                    t = (st - base_us) / 1e6 + np.arange(len(vals)) / fs0
                    chunks.append((t, vals))
            except Exception:
                continue
        if chunks:
            out[out_key] = _merge_chunks(chunks)

    peaks: list[float] = []
    for raw in raw_records:
        s = raw.get("systolicPeaks") or {}
        for p in s.get("peaksTimeNanos", []) or []:
            try:
                peaks.append(float(p) / 1e9 - base_us / 1e6)
            except Exception:
                pass
    if len(peaks) >= 4:
        peaks = np.unique(np.sort(np.asarray(peaks, float)))
        rr = np.diff(peaks)
        good = np.isfinite(rr) & (rr >= 0.25) & (rr <= 2.5)
        if np.count_nonzero(good) >= 3:
            out["hr"] = (peaks[1:][good], 60.0 / rr[good])
    return out


def _read_movella_csv(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header_idx = None
    for i, line in enumerate(lines[:20]):
        if "SampleTimeFine" in line:
            header_idx = i
            break
    if header_idx is None:
        return pd.read_csv(path)
    return pd.read_csv(path, skiprows=header_idx)


def load_movella_signals(
    phase_dir: Path, cfg: Config = CFG
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    path = phase_dir / "movella_dot.csv"
    if not path.exists():
        return out
    try:
        df = _read_movella_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        if "SampleTimeFine" in df.columns:
            t_raw = pd.to_numeric(df["SampleTimeFine"], errors="coerce").to_numpy(float)
            if np.isfinite(t_raw).sum() >= 2:
                unit = {"us": 1e-6, "100us": 1e-4, "ms": 1e-3, "s": 1.0}[cfg.movella_time_unit]
                t = (t_raw - np.nanmin(t_raw)) * unit
            else:
                t = np.arange(len(df), dtype=float) / 60.0
        else:
            t = np.arange(len(df), dtype=float) / 60.0

        acc_cols = next(
            (
                c
                for c in (
                    ("FreeAcc_X", "FreeAcc_Y", "FreeAcc_Z"),
                    ("Acc_X", "Acc_Y", "Acc_Z"),
                )
                if all(x in df.columns for x in c)
            ),
            None,
        )
        if acc_cols:
            arr = [
                pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in acc_cols
            ]
            for name, vals in zip("xyz", arr):
                out[f"acc_{name}"] = (t.copy(), vals)
            m = np.all(np.isfinite(np.column_stack(arr)), axis=1)
            out["acc_mag"] = (t[m], np.linalg.norm(np.column_stack(arr)[m], axis=1))

            if acc_cols == ("FreeAcc_X", "FreeAcc_Y", "FreeAcc_Z"):
                out["movella__align_method"] = (
                    t.copy(),
                    np.full(len(t), "freeacc_enu"),
                )
                out["movella__align_static_ratio"] = (t.copy(), np.full(len(t), 1.0))
                out["movella__align_gravity_sensor_x"] = (
                    t.copy(),
                    np.full(len(t), 0.0),
                )
                out["movella__align_gravity_sensor_y"] = (
                    t.copy(),
                    np.full(len(t), 0.0),
                )
                out["movella__align_gravity_sensor_z"] = (
                    t.copy(),
                    np.full(len(t), -1.0),
                )
            elif acc_cols == ("Acc_X", "Acc_Y", "Acc_Z"):
                arr_3d = np.column_stack(arr)
                fs_mov = 60.0  # Movella nominal fs
                arr_enu, _, R, align_info = _align_to_enu(arr_3d, fs_mov)

                out["mov_acc__align_R"] = (t.copy(), R.flatten())
                gs = align_info.get(
                    "gravity_sensor", np.array([np.nan, np.nan, np.nan])
                )
                out["mov_acc__align_gravity_sensor_x"] = (
                    t.copy(),
                    np.full(len(t), gs[0]),
                )
                out["mov_acc__align_gravity_sensor_y"] = (
                    t.copy(),
                    np.full(len(t), gs[1]),
                )
                out["mov_acc__align_gravity_sensor_z"] = (
                    t.copy(),
                    np.full(len(t), gs[2]),
                )
                out["mov_acc__align_static_ratio"] = (
                    t.copy(),
                    np.full(len(t), align_info.get("static_ratio", np.nan)),
                )
                out["mov_acc__align_method"] = (
                    t.copy(),
                    np.full(len(t), "gravity_static"),
                )
                if "warning" in align_info:
                    out["mov_acc__align_warning"] = (t.copy(), np.full(len(t), 1.0))
                for name, col in zip("xyz", range(3)):
                    out[f"acc_{name}"] = (t.copy(), arr_enu[:, col])
                out["acc_mag"] = (t, np.linalg.norm(arr_enu, axis=1))

        if all(c in df.columns for c in ("Gyr_X", "Gyr_Y", "Gyr_Z")):
            arr = [
                pd.to_numeric(df[c], errors="coerce").to_numpy(float)
                for c in ("Gyr_X", "Gyr_Y", "Gyr_Z")
            ]
            m = np.all(np.isfinite(np.column_stack(arr)), axis=1)
            out["gyr_mag"] = (t[m], np.linalg.norm(np.column_stack(arr)[m], axis=1))
    except Exception as exc:
        print(f"[MOVELLA ERROR] {path}: {exc}")
    return out


def _edf_raw_reader(
    path: Path,
) -> tuple[list[str], list[float], float, dict[str, np.ndarray]]:
    """Minimal EDF+ reader for ordinary int16 EDF files."""
    with path.open("rb") as f:
        version = f.read(8)
        if len(version) != 8:
            raise ValueError("Invalid EDF header")
        f.read(80)
        f.read(80)
        f.read(8)
        f.read(8)
        header_bytes = int(f.read(8).decode("ascii", errors="ignore").strip() or "0")
        f.read(44)  # reserved
        n_records = int(f.read(8).decode("ascii", errors="ignore").strip() or "-1")
        duration = float(f.read(8).decode("ascii", errors="ignore").strip() or "0")
        n_signals = int(f.read(4).decode("ascii", errors="ignore").strip() or "0")
        if header_bytes < 256 or n_signals <= 0 or n_records == 0 or duration <= 0:
            raise ValueError("Invalid EDF dimensions")

        def fields(width: int) -> list[str]:
            return [
                f.read(width).decode("ascii", errors="ignore").strip()
                for _ in range(n_signals)
            ]

        labels = fields(16)
        _ = fields(80)
        _ = fields(8)
        phys_min = [float(v or "0") for v in fields(8)]
        phys_max = [float(v or "1") for v in fields(8)]
        dig_min = [float(v or "-32768") for v in fields(8)]
        dig_max = [float(v or "32767") for v in fields(8)]
        _ = fields(80)
        spr = [int(v or "0") for v in fields(8)]
        _ = fields(32)
        raw = np.frombuffer(f.read(), dtype="<i2")

    per_record = sum(spr)
    if per_record <= 0:
        raise ValueError("EDF contains no samples")
    actual_records = (
        len(raw) // per_record
        if n_records < 0
        else min(n_records, len(raw) // per_record)
    )
    chunks: list[list[np.ndarray]] = [[] for _ in range(n_signals)]
    cur = 0
    for _ in range(actual_records):
        for i, ns in enumerate(spr):
            chunks[i].append(raw[cur : cur + ns])
            cur += ns

    signals: dict[str, np.ndarray] = {}
    for i, label in enumerate(labels):
        if not chunks[i]:
            continue
        digital = np.concatenate(chunks[i]).astype(float)
        if dig_max[i] == dig_min[i]:
            physical = digital
        else:
            gain = (phys_max[i] - phys_min[i]) / (dig_max[i] - dig_min[i])
            offset = phys_min[i] - gain * dig_min[i]
            physical = digital * gain + offset
        key = label or f"signal_{i:03d}"
        if key in signals:
            key = f"{key}__{i:03d}"
        signals[key] = physical
    return labels, spr, duration, signals


def _find_label(labels: Sequence[str], include: Sequence[str]) -> Optional[str]:
    for k in labels:
        lk = k.lower()
        if all(term.lower() in lk for term in include):
            return k
    return None


def _detect_hr_from_ecg(
    ecg: np.ndarray, fs: float
) -> tuple[np.ndarray, np.ndarray] | None:
    if len(ecg) < max(100, int(fs * 5)) or fs <= 20:
        return None
    try:
        nyq = fs / 2.0
        hi = min(35.0, nyq * 0.9)
        if 5.0 >= hi:
            return None
        b, a = signal.butter(3, [5.0 / nyq, hi / nyq], btype="bandpass")
        filt = signal.filtfilt(b, a, ecg)
        d = np.gradient(filt) * fs
        sq = d * d
        k = max(3, int(round(0.10 * fs)))
        integ = signal.fftconvolve(sq, np.ones(k) / k, mode="same")
        med = float(np.median(integ))
        mad = float(np.median(np.abs(integ - med)))
        height = med + 4.0 * max(mad, EPS)
        peaks, _ = signal.find_peaks(
            integ, height=height, distance=max(2, int(round(0.25 * fs)))
        )
        if len(peaks) < 4:
            return None
        t = peaks / fs
        rr = np.diff(t)
        good = np.isfinite(rr) & (rr >= 0.25) & (rr <= 2.5)
        if np.count_nonzero(good) < 3:
            return None
        return t[1:][good], 60.0 / rr[good]
    except Exception:
        return None


def load_dog_edf_signals(phase_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    candidates = [
        phase_dir / "dog_heart.edf",
        phase_dir / "Dog_Heart.edf",
        phase_dir / "dog_heart.EDF",
    ]
    target = next((p for p in candidates if p.exists()), None)
    if target is None:
        all_edf = sorted([*phase_dir.glob("*.edf"), *phase_dir.glob("*.EDF")])
        target = all_edf[0] if all_edf else None
    if target is None:
        return out
    try:
        if pyedflib is not None:
            reader = pyedflib.EdfReader(str(target))
            try:
                labels = [
                    str(reader.getLabel(i)).strip()
                    for i in range(reader.signals_in_file)
                ]
                signals = {
                    labels[i]: reader.readSignal(i).astype(float)
                    for i in range(reader.signals_in_file)
                }
                fs_by_label = {
                    labels[i]: float(reader.getSampleFrequency(i))
                    for i in range(reader.signals_in_file)
                }
                duration = float(
                    max(len(v) / max(fs_by_label[k], EPS) for k, v in signals.items())
                )
            finally:
                reader.close()
        else:
            labels, spr, duration, signals = _edf_raw_reader(target)
            fs_by_label = {labels[i]: spr[i] / duration for i in range(len(labels))}

        ecg_key = next((k for k in labels if "ecg" in k.lower()), None) or next(
            (k for k in labels if "heart" in k.lower()), None
        )
        if ecg_key and ecg_key in signals:
            hr = _detect_hr_from_ecg(signals[ecg_key], fs_by_label[ecg_key])
            if hr is not None:
                out["hr"] = hr

        ax = _find_label(labels, ("acc", "x"))
        ay = _find_label(labels, ("acc", "y"))
        az = _find_label(labels, ("acc", "z"))
        if ax and ay and az:
            fs_acc = min(fs_by_label[ax], fs_by_label[ay], fs_by_label[az])
            n = min(len(signals[ax]), len(signals[ay]), len(signals[az]))
            t = np.arange(n, dtype=float) / fs_acc
            arr = (
                np.column_stack([signals[ax][:n], signals[ay][:n], signals[az][:n]])
                / 1000.0
            )  # mg -> g

            arr_enu, _, R, align_info = _align_to_enu(arr, fs_acc)

            out["edf_acc__align_R"] = (t.copy(), R.flatten())
            gs = align_info.get("gravity_sensor", np.array([np.nan, np.nan, np.nan]))
            out["edf_acc__align_gravity_sensor_x"] = (t.copy(), np.full(n, gs[0]))
            out["edf_acc__align_gravity_sensor_y"] = (t.copy(), np.full(n, gs[1]))
            out["edf_acc__align_gravity_sensor_z"] = (t.copy(), np.full(n, gs[2]))
            out["edf_acc__align_static_ratio"] = (
                t.copy(),
                np.full(n, align_info.get("static_ratio", np.nan)),
            )
            out["edf_acc__align_method"] = (t.copy(), np.full(n, "gravity_static"))
            if "warning" in align_info:
                out["edf_acc__align_warning"] = (t.copy(), np.full(n, 1.0))

            for name, col in zip("xyz", range(3)):
                out[f"acc_{name}"] = (t.copy(), arr_enu[:, col])
            out["acc_mag"] = (t, np.linalg.norm(arr_enu, axis=1))
    except Exception as exc:
        print(f"[EDF ERROR] {target}: {exc}")
    return out


def _view_key(stem: str) -> str:
    """視点の照合用に、区切り記号を除いた小文字にする (web_camera → webcamera)。"""
    return stem.lower().replace("_", "").replace("-", "")


def find_pose_json_pair(
    phase_dir: Path, cfg: Config = CFG
) -> tuple[Optional[Path], Optional[Path]]:
    """同じ動画から作った (犬 FMPose3D JSON, ヒト RTMW3D JSON) を返す。

    ``cfg.pose_view`` を含む動画を優先する。その視点が無ければ、犬とヒトが
    両方そろっている最初の動画を使う。どちらも無ければ見つかった方だけを返す。
    以前は犬とヒトを別々にアルファベット順の先頭で選んでいたため、
    視点が混ざることがあった。
    """
    od = phase_dir / "output"
    if not od.exists():
        return None, None
    dogs = {p.name[: -len("_dog_pose_fmpose3d.json")]: p for p in od.glob("*_dog_pose_fmpose3d.json")}
    humans = {
        p.name[: -len("_pose_rtmw3d.json")]: p
        for p in od.glob("*_pose_rtmw3d.json")
        if "dog" not in p.name.lower()
    }
    view = _view_key(cfg.pose_view)
    stems = sorted(set(dogs) | set(humans))
    in_view = [s for s in stems if view in _view_key(s)]
    # PERSON_ID_SWITCH の記録があるセッションは、骨格がよく取れているカメラ (web か camera) を使う
    sel = _selected_camera(phase_dir)
    if sel is not None:
        # 選んだカメラがこのフェーズに無ければ、もう一方の解析用カメラ (ZED 以外) を使う
        in_view = [s for s in stems if camera_key(s) == sel["camera"]] or [
            s for s in stems if camera_key(s) in ANALYSIS_CAMERAS
        ]
    both = [s for s in stems if s in dogs and s in humans]
    for group in ([s for s in in_view if s in both], in_view, both, stems):
        if group:
            stem = group[0]
            return dogs.get(stem), humans.get(stem)
    return None, None


def _parse_xyz_records(records: Any, n_joints: int) -> np.ndarray:
    xyz = np.full((n_joints, 3), np.nan, dtype=np.float64)
    if not isinstance(records, list):
        return xyz
    for i in range(min(n_joints, len(records))):
        item = records[i]
        try:
            vals = (
                [item.get("x"), item.get("y"), item.get("z")]
                if isinstance(item, dict)
                else list(item[:3])
            )
            if all(v is not None and np.isfinite(float(v)) for v in vals):
                xyz[i] = np.asarray(vals, dtype=np.float64)
        except Exception:
            pass
    return xyz


def _pose3d_motion(
    data: np.ndarray,
    conf: np.ndarray,
    t: np.ndarray,
    conf_threshold: float,
    joint_idx: Optional[Sequence[int]] = None,
) -> np.ndarray:
    n = data.shape[0]
    motion = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return motion
    if joint_idx is not None:
        data = data[:, list(joint_idx), :]
        conf = conf[:, list(joint_idx)]
    dt = np.diff(t)
    disp = np.linalg.norm(np.diff(data, axis=0), axis=2)
    joint_ok = (
        (conf[:-1] >= conf_threshold)
        & (conf[1:] >= conf_threshold)
        & (dt[:, None] > EPS)
    )
    speed = np.divide(disp, dt[:, None], out=np.full_like(disp, np.nan), where=joint_ok)
    row_has_valid = np.any(np.isfinite(speed), axis=1)
    if np.any(row_has_valid):
        motion[1:][row_has_valid] = np.nanmedian(speed[row_has_valid], axis=1)
    return motion


def _valid_or_fallback_time(
    ts: np.ndarray, frame_idx: np.ndarray, cfg: Config
) -> np.ndarray:
    t = np.asarray(ts, dtype=np.float64)
    if len(t) == len(frame_idx) and np.isfinite(t).all() and np.all(np.diff(t) > 0):
        return t
    return (
        np.asarray(frame_idx, dtype=np.float64) - float(frame_idx[0])
    ) / cfg.pose_fps_fallback


def _scalar_summary(prefix: str, values: Optional[np.ndarray]) -> dict[str, float]:
    keys = ("mean", "std", "q25", "q50", "q75", "min", "max")
    out: dict[str, float] = {f"{prefix}__{k}": np.nan for k in keys}
    if values is None:
        return out
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 4:
        return out
    out[f"{prefix}__mean"] = float(np.mean(v))
    out[f"{prefix}__std"] = float(np.std(v, ddof=1))
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    out[f"{prefix}__q25"] = float(q25)
    out[f"{prefix}__q50"] = float(q50)
    out[f"{prefix}__q75"] = float(q75)
    out[f"{prefix}__min"] = float(np.min(v))
    out[f"{prefix}__max"] = float(np.max(v))
    return out


def _dog3d_kinematics(
    xyz: np.ndarray, conf: np.ndarray, t: np.ndarray, conf_threshold: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """FMPose3D 26 関節の 3D キーポイントから犬の運動学特徴を作る。

    Returns
    -------
    dict[str, tuple[np.ndarray, np.ndarray]]
        (時刻 [秒], 値) の組:
        - "motion_<region>_speed" : head / front / back / tail / paws の領域別速度
        - "angle_<name>"         : 12 関節角 (度)
        - "bone_<name>_len"      : 25 骨長 (そのフレームの中央値で正規化)

    Notes
    -----
    - すべての値は conf_threshold 未満の関節を NaN にする。
    - 骨長は体格差を抑えるため、フレーム内の有効骨長の中央値で割って正規化する。
    """
    bone_master: dict[str, np.ndarray] = {}
    for name, a, b in DOG3D_BONES:
        ok = conf[:, a] >= conf_threshold
        ok &= conf[:, b] >= conf_threshold
        seg = np.linalg.norm(xyz[:, a, :] - xyz[:, b, :], axis=1)
        bone_master[name] = np.where(ok, seg, np.nan)
    bone_mat = np.column_stack(list(bone_master.values()))
    row_ok = np.any(np.isfinite(bone_mat), axis=1)
    frame_scale = np.full(bone_mat.shape[0], np.nan)
    if np.any(row_ok):
        frame_scale[row_ok] = np.nanmedian(bone_mat[row_ok], axis=1)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    regions = {
        "head": DOG3D_HEAD,
        "front": DOG3D_FRONT_LIMBS,
        "back": DOG3D_BACK_LIMBS,
        "tail": DOG3D_TAIL,
        "paws": DOG3D_PAWS,
    }
    for rname, idx in regions.items():
        speed = _pose3d_motion(xyz, conf, t, conf_threshold, joint_idx=idx)
        out[f"motion_{rname}_speed"] = (t, speed)
    for name, a, b, c in DOG3D_ANGLES:
        ok = (
            (conf[:, a] >= conf_threshold)
            & (conf[:, b] >= conf_threshold)
            & (conf[:, c] >= conf_threshold)
        )
        ang = np.full(xyz.shape[0], np.nan)
        if np.any(ok):
            v1 = xyz[ok, a, :] - xyz[ok, b, :]
            v2 = xyz[ok, c, :] - xyz[ok, b, :]
            n1 = np.linalg.norm(v1, axis=1)
            n2 = np.linalg.norm(v2, axis=1)
            good = (n1 > EPS) & (n2 > EPS)
            cosv = np.full(int(np.sum(ok)), np.nan)
            cosv[good] = np.sum(v1[good] * v2[good], axis=1) / (n1[good] * n2[good])
            ang[ok] = np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0)))
        out[f"angle_{name}"] = (t, ang)
    for name, _a, _b in DOG3D_BONES:
        out[f"bone_{name}_len"] = (t, bone_master[name] / frame_scale)
    return out


def load_dog_pose_3d_signals(phase_dir: Path, cfg: Config = CFG) -> dict[str, Any]:
    """
    犬の 3D 姿勢 (FMPose3D: *_dog_pose_fmpose3d.json) を読み込む関数。

    Returns
    -------
    dict[str, Any]
        - "signals"  : {"motion": (時刻 [秒], 関節速度 [モデル単位/秒]),
                       "motion_<region>_speed": 領域別速度 (head/front/back/tail/paws),
                       "angle_<name>": 12 関節角 (度),
                       "bone_<name>_len": 25 骨長 (フレーム内中央値で正規化)}
        - "source"   : 使用した JSON のファイル名
        - "n_frames" : 読み込んだフレーム数
        - "observed_frames" : motion が有効なフレーム数
      読み込めない場合は空の辞書。

    Notes
    -----
    - 2D 骨格 (npy / ViTPose) は読み込まない。
    - motion は 26 関節すべての速度の中央値 (信頼度 >= confidence_threshold)。
    - 運動学は raw_feature_fmpose3d_dog.py の 26 関節配置に基づく
      (feature_extractor_3dpose_dog.py の領域・角度・骨長定義と共通)。
    - keypoint_3d_world は FMPose3D の推定ワールド座標であり、
      外部校正された物理メートルではない。
    """
    dog_path, _ = find_pose_json_pair(phase_dir, cfg)
    if dog_path is None:
        return {}
    try:
        with dog_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        frames = payload if isinstance(payload, list) else payload.get("frames", [])
        n = len(frames)
        if n < 4:
            return {}
        xyz = np.full((n, DOG3D_NUM_JOINTS, 3), np.nan, dtype=np.float64)
        conf = np.zeros((n, DOG3D_NUM_JOINTS), dtype=np.float64)
        ts = np.full(n, np.nan, dtype=np.float64)
        fidx = np.arange(n, dtype=np.float64)
        for i, fr in enumerate(frames):
            if not isinstance(fr, dict):
                continue
            ts[i] = float(fr.get("timestamp_sec", np.nan))
            # 検出器が犬を見つけていないフレームは、追跡器の予測と補間で埋めた値なので使わない
            if not fr.get("bbox_observed", True):
                continue
            xyz[i] = _parse_xyz_records(fr.get("keypoints_3d_world"), DOG3D_NUM_JOINTS)
            raw_conf = fr.get("keypoint_2d_confidence_raw")
            if isinstance(raw_conf, list) and len(raw_conf) >= DOG3D_NUM_JOINTS:
                conf[i] = np.nan_to_num(np.asarray(raw_conf[:DOG3D_NUM_JOINTS], dtype=np.float64))
                continue
            kp2 = fr.get("keypoints_2d", [])
            if isinstance(kp2, list):
                for j in range(min(DOG3D_NUM_JOINTS, len(kp2))):
                    try:
                        conf[i, j] = (
                            float(kp2[j].get("score", 0.0))
                            if isinstance(kp2[j], dict)
                            else float(kp2[j][2])
                        )
                    except Exception:
                        pass
        t = _valid_or_fallback_time(ts, fidx, cfg)
        motion = _pose3d_motion(xyz, conf, t, cfg.confidence_threshold)
        observed = int(np.sum(np.isfinite(motion)))
        if observed < 4:
            return {}
        kin = _dog3d_kinematics(xyz, conf, t, cfg.confidence_threshold)
        signals = {"motion": (t, motion), **kin}
        return {
            "signals": signals,
            "source": dog_path.name,
            "n_frames": n,
            "observed_frames": observed,
        }
    except Exception as exc:
        print(f"[DOG POSE3D ERROR] {phase_dir}: {exc}")
        return {}


def load_human_pose_3d_signals(phase_dir: Path, cfg: Config = CFG) -> dict[str, Any]:
    """
    ヒトの 3D 姿勢 (RTMW3D: *_pose_rtmw3d.json) を track_id ごとに読み込む関数。

    RTMW3D-X は実験室の 2 人を固定 ID (track_id 1 / 2) で追跡する。
    ID は途中で入れ替わることがあるため、SESSION.xlsx の PERSON_ID_SWITCH シートに
    その動画の記録があれば、track 1 / 2 の代わりに、参加者を追ってつなぎ替えた
    "participant" だけを返す (person_id_switch.py)。研究の対象は犬と参加者で、
    参加者だけを追う。記録が無い動画は従来どおり track 1 / 2 を返す。

    Returns
    -------
    dict[str, Any]
        - "tracks"  : {track_id (1 / 2 / "participant"): {"motion", "head_height", "hand_height", "hand_reach",
                      "observed_frames", "motion_frames", "coverage_ratio"}}
        - "source"  : 使用した JSON のファイル名
        - "n_frames": 読み込んだフレーム数
      読み込めない場合は空の辞書。

    Notes
    -----
    - 2D 骨格 (ViTPose / DWPose) は読み込まない。
    - keypoints_3d は根元 (骨盤) 相対の連続 3D 姿勢。軸は x = 右, y = 下, z = 奥行き。
    - motion は body 17 関節 (顔・手を除く) の速度の中央値。
    - head_height / hand_height (骨盤からの高さ = -y) と hand_reach (水平方向
      (x, z) の伸び) は骨盤相対の 3D 幾何の代表値で、
      断面統計としてのみ使う (絶対位置ではない)。
    """
    _, human_path = find_pose_json_pair(phase_dir, cfg)
    if human_path is None:
        return {}
    try:
        with human_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        frames = payload if isinstance(payload, list) else payload.get("frames", [])
        n = len(frames)
        if n < 4:
            return {}
        xyz_by_track: dict[int, list] = {}
        conf_by_track: dict[int, list] = {}
        ts = np.full(n, np.nan, dtype=np.float64)
        fidx = np.full(n, np.nan, dtype=np.float64)
        for idx, item in enumerate(frames):
            if not isinstance(item, dict):
                continue
            ts[idx] = float(item.get("timestamp_sec", np.nan))
            fidx[idx] = float(item.get("frame_idx", idx))
            people = item.get("people", [])
            for person in people if isinstance(people, list) else []:
                try:
                    tid = int(person.get("track_id", -1))
                except Exception:
                    continue
                if tid < 0:
                    continue
                xyz = _parse_xyz_records(person.get("keypoints_3d"), HUMAN3D_NUM_KPTS)
                conf = np.zeros(HUMAN3D_NUM_KPTS, dtype=np.float64)
                conf_raw = person.get("keypoint_confidence", [])
                if isinstance(conf_raw, list):
                    for j in range(min(HUMAN3D_NUM_KPTS, len(conf_raw))):
                        try:
                            v = float(conf_raw[j])
                            if np.isfinite(v):
                                conf[j] = v
                        except Exception:
                            pass
                xyz_by_track.setdefault(tid, [None] * n)[idx] = xyz
                conf_by_track.setdefault(tid, [None] * n)[idx] = conf
        t = _valid_or_fallback_time(ts, fidx, cfg)
        dense: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
        for tid in sorted(xyz_by_track):
            xyz = np.full((n, HUMAN3D_NUM_KPTS, 3), np.nan, dtype=np.float64)
            conf = np.zeros((n, HUMAN3D_NUM_KPTS), dtype=np.float64)
            for i in range(n):
                if xyz_by_track[tid][i] is not None:
                    xyz[i] = xyz_by_track[tid][i]
                    conf[i] = conf_by_track[tid][i]
            dense[tid] = (xyz, conf)
        # PERSON_ID_SWITCH に記録があれば、参加者を追ってつなぎ替えた "participant" を足す。
        # 参加者が映っていない・追跡ミスのフレームは信頼度 0 (欠損) にする。
        frame_numbers = np.where(np.isfinite(fidx), fidx, np.arange(n)).astype(np.int64)
        participant_ids = participant_track_ids(
            load_switch_table(PERSON_SWITCH_EXCEL or detect_session_excel()),
            phase_dir.parent.name,
            phase_dir.name,
            camera_key(human_path.name),
            frame_numbers,
        )
        if participant_ids is not None:
            xyz = np.full((n, HUMAN3D_NUM_KPTS, 3), np.nan, dtype=np.float64)
            conf = np.zeros((n, HUMAN3D_NUM_KPTS), dtype=np.float64)
            for tid in PARTICIPANT_TRACK_IDS:
                if tid in dense:
                    use = participant_ids == tid
                    xyz[use] = dense[tid][0][use]
                    conf[use] = dense[tid][1][use]
            dense = {PARTICIPANT: (xyz, conf)}
        tracks: dict[Any, dict[str, Any]] = {}
        for tid, (xyz, conf) in dense.items():
            observed_person = int(
                np.sum(np.any(conf >= cfg.confidence_threshold, axis=1))
            )
            if observed_person < 4:
                continue
            motion = _pose3d_motion(
                xyz, conf, t, cfg.confidence_threshold, joint_idx=HUMAN3D_BODY17
            )
            n_motion = int(np.sum(np.isfinite(motion)))
            if n_motion < 4:
                continue
            # RTMW3D の軸は x = 右, y = 下, z = 奥行き。高さは -y、水平の伸びは (x, z) で測る。
            ok = conf >= cfg.confidence_threshold
            head_height = np.where(ok[:, HUMAN3D_NOSE], -xyz[:, HUMAN3D_NOSE, 1], np.nan)
            hand_ok = ok[:, HUMAN3D_LWRIST] & ok[:, HUMAN3D_RWRIST]
            hand_height = np.full(n, np.nan, dtype=np.float64)
            hand_height[hand_ok] = -0.5 * (
                xyz[hand_ok, HUMAN3D_LWRIST, 1] + xyz[hand_ok, HUMAN3D_RWRIST, 1]
            )
            hand_reach = np.full(n, np.nan, dtype=np.float64)
            hand_reach[hand_ok] = 0.5 * (
                np.hypot(
                    xyz[hand_ok, HUMAN3D_LWRIST, 0], xyz[hand_ok, HUMAN3D_LWRIST, 2]
                )
                + np.hypot(
                    xyz[hand_ok, HUMAN3D_RWRIST, 0], xyz[hand_ok, HUMAN3D_RWRIST, 2]
                )
            )
            tracks[tid] = {
                "motion": (t, motion),
                "head_height": (t, head_height),
                "hand_height": (t, hand_height),
                "hand_reach": (t, hand_reach),
                "observed_frames": observed_person,
                "motion_frames": n_motion,
                "coverage_ratio": float(observed_person) / float(n),
            }
        if not tracks:
            return {}
        return {
            "tracks": tracks,
            "source": human_path.name,
            "n_frames": n,
            "participant_qc": coverage_summary(participant_ids),
        }
    except Exception as exc:
        print(f"[HUMAN POSE3D ERROR] {phase_dir}: {exc}")
        return {}


def _wav_channel_stem(path: Path) -> str:
    name = path.name.lower()
    if "shure" in name:
        return "shure"
    if "web_camera" in name or "webcam" in name or "camera" in name:
        return "web_camera"
    if "gopro" in name:
        return "gopro"
    if "tamago" in name:
        return "tamago"
    return path.stem[:40]


def _audio_energy_envelope(
    x: np.ndarray, sr: int, hop_sec: float = 0.10, win_sec: float = 0.20
) -> tuple[np.ndarray, np.ndarray]:
    x = finite_array(x)
    hop = max(1, int(round(sr * hop_sec)))
    win = max(hop, int(round(sr * win_sec)))
    if len(x) < max(16, win // 2):
        return np.empty(0), np.empty(0)
    centers = np.arange(0, len(x), hop, dtype=int)
    half = win // 2
    env = np.full(len(centers), np.nan)
    for i, c in enumerate(centers):
        s, e = max(0, c - half), min(len(x), c + half)
        seg = x[s:e]
        if len(seg):
            env[i] = float(np.sqrt(np.mean(seg * seg)))
    return centers / float(sr), env


def load_audio_signals(
    phase_dir: Path, cfg: Config = CFG
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    paths = sorted([*phase_dir.glob("*.wav"), *phase_dir.glob("*.WAV")])
    for path in paths:
        try:
            if sf is not None:
                data, sr = sf.read(str(path), always_2d=True)
                data = np.asarray(data, dtype=float)
            elif wavfile is not None:
                sr, raw = wavfile.read(str(path))
                data = np.asarray(raw, dtype=float)
                if data.ndim == 1:
                    data = data[:, None]
            else:
                continue
            sr = int(sr)
            stem = _wav_channel_stem(path)
            n_channels = min(data.shape[1], cfg.max_audio_channels_per_file)
            for ch in range(n_channels):
                t, env = _audio_energy_envelope(data[:, ch], sr)
                if len(t) < 8:
                    continue
                key = f"audio_{stem}__ch{ch}"
                if key in out:
                    key = f"{key}__{path.stem[:12]}"
                out[key] = (t, env)
        except Exception as exc:
            print(f"[AUDIO WARNING] {path}: {exc}")
    return out


def finite_array(x: Any) -> np.ndarray:
    """
    任意の入力を float 配列に変換し、非有限値を NaN に置換する関数。

    このモジュールの基本的なユーティリティであり、
    あらゆる入力（None・スカラー・リスト・多次元配列）を
    「1 次元の float 配列」に正規化する。

    Parameters
    ----------
    x : Any
        変換対象の入力。以下のいずれかを想定：
          - None         : 空配列を返す
          - スカラー     : 長さ 1 の配列を返す
          - リスト       : 1 次元配列を返す
          - 多次元配列   : 平坦化して 1 次元配列を返す
          - 文字列       : float 変換を試み、失敗すれば NaN

    Returns
    -------
    np.ndarray
        1 次元の float 配列。
        - 非有限値（NaN, +inf, -inf）は NaN に置換される
        - 常にコピーを返す（元の配列を変更しない）

    Notes
    -----
    - `np.asarray` はコピーを作らない場合があるため、
      明示的に `.copy()` を呼んで元配列への影響を防ぐ。
    - `reshape(-1)` により、任意の形状を 1 次元に平坦化。
    - `a[~np.isfinite(a)] = np.nan` により、
      inf も NaN に統一される（後段の統計計算で扱いやすくする）。
    - 文字列などで float 変換に失敗した場合は、
      `np.asarray(..., dtype=float)` の時点で例外が発生する。
      （呼び出し側で try/except するか、事前に数値化しておく想定）

    Examples
    --------
    >>> finite_array(None)
    array([], dtype=float64)

    >>> finite_array(3.14)
    array([3.14])

    >>> finite_array([1.0, 2.0, np.inf, np.nan, 5.0])
    array([ 1.,  2., nan, nan,  5.])

    >>> finite_array([[1, 2], [3, 4]])
    array([1., 2., 3., 4.])
    """
    if x is None:
        return np.empty(0, dtype=float)
    a = np.asarray(x, dtype=float).reshape(-1).copy()
    a[~np.isfinite(a)] = np.nan
    return a


def _align_to_enu(acc_3d: np.ndarray, fs: float, gyro_3d: np.ndarray | None = None):
    """
    3D 加速度計（およびオプションのジャイロ）を重力ベクトルで ENU 座標系に整列する関数。

    ENU 座標系：
        X = Forward (East)  - 進行方向（東）
        Y = Left (North)    - 左側（北）
        Z = Up              - 上方向（静止時 gravity = [0, 0, -1]）

    処理の流れ：
      1. 加速度の大きさを計算し、ハイパスフィルタで動的成分を抽出
      2. 動的成分のローリング標準偏差から静止区間を検出
      3. 静止区間の加速度中央値を重力ベクトルとする
      4. 重力ベクトルから Z 軸（上方向）を決定
      5. 世界座標の前方 [1,0,0] を Z 軸に直交するよう投影し X 軸を決定
      6. Y 軸 = Z × X（右手系）
      7. 回転行列 R を構築し、加速度とジャイロを ENU に変換

    Parameters
    ----------
    acc_3d : np.ndarray
        3D 加速度。shape = (n, 3)。単位は g を想定。

    fs : float
        サンプリング周波数 [Hz]。

    gyro_3d : np.ndarray | None, default None
        3D ジャイロ。shape = (n, 3)。None なら変換しない。

    Returns
    -------
    tuple
        (acc_enu, gyro_enu, R, align_info)
          - acc_enu   : ENU 座標系の加速度 (n, 3)
          - gyro_enu  : ENU 座標系のジャイロ (n, 3) または None
          - R         : 回転行列 (3, 3)。R @ sensor_vec = enu_vec
          - align_info: 整列メタ情報の dict

    Notes
    -----
    - データ不足（n < 4, fs <= 0）の場合は整列せず、単位行列 R と
      warning を返す。
    - 重力の大きさが 0.5〜1.5 g の範囲外なら異常として整列しない。
    - 静止区間が少なすぎる場合は全体の中央値で代用する。
    - 前方ベクトル [1,0,0] が Z 軸に平行な場合は [0,1,0] にフォールバック。
    - ENU 座標系では重力は [0, 0, -1]（静止時）。
    """
    n = acc_3d.shape[0]
    if n < 4 or fs <= 0:
        return acc_3d, gyro_3d, np.eye(3), {"warning": "insufficient_data"}

    mag = np.linalg.norm(acc_3d, axis=1)
    dynamic = butter_highpass(
        mag,
        fs,
        low=0.25,
        order=3,
    )

    window = max(5, int(fs * 1.0))
    if len(dynamic) >= window:
        rolling_std = (
            pd.Series(dynamic)
            .rolling(window, center=True, min_periods=window // 2)
            .std()
        )
        static_mask = rolling_std < 0.15
        static_ratio = float(static_mask.mean())
    else:
        static_mask = np.ones(len(dynamic), dtype=bool)
        static_ratio = 1.0

    if static_mask.sum() < max(4, int(fs * 0.5)):
        gravity_sensor = np.median(acc_3d, axis=0)
        static_ratio = 1.0
    else:
        gravity_sensor = np.median(acc_3d[static_mask], axis=0)

    g_norm = np.linalg.norm(gravity_sensor)
    if g_norm < 0.5 or g_norm > 1.5:
        return (
            acc_3d,
            gyro_3d,
            np.eye(3),
            {
                "warning": "gravity_magnitude_abnormal",
                "gravity_sensor": gravity_sensor,
                "static_ratio": static_ratio,
            },
        )

    z_sensor = -gravity_sensor / g_norm

    x_world = np.array([1.0, 0.0, 0.0])
    x_sensor = x_world - np.dot(x_world, z_sensor) * z_sensor
    if np.linalg.norm(x_sensor) < 0.1:
        x_world = np.array([0.0, 1.0, 0.0])
        x_sensor = x_world - np.dot(x_world, z_sensor) * z_sensor
    x_sensor = x_sensor / np.linalg.norm(x_sensor)

    y_sensor = np.cross(z_sensor, x_sensor)

    R = np.array([x_sensor, y_sensor, z_sensor])

    acc_enu = (R @ acc_3d.T).T
    gyro_enu = (R @ gyro_3d.T).T if gyro_3d is not None else None

    align_info = {
        "gravity_sensor": gravity_sensor,
        "static_ratio": static_ratio,
        "R": R,
    }
    return acc_enu, gyro_enu, R, align_info


def butter_highpass(x: np.ndarray, fs: float, low: float, order: int = 3) -> np.ndarray:
    """
    バターワースハイパスフィルタを適用する関数。

    filtfilt によりゼロ位相フィルタリングを行う（位相遅れなし）。
    カットオフ周波数 low より低い成分を除去する。

    Parameters
    ----------
    x : np.ndarray
        入力信号。

    fs : float
        サンプリング周波数 [Hz]。

    low : float
        カットオフ周波数 [Hz]。

    order : int, default 3
        フィルタ次数。

    Returns
    -------
    np.ndarray
        フィルタ適用後の信号。入力と同じ長さ。
        条件を満たさない場合はすべて NaN。

    Notes
    -----
    - サンプル数が max(32, order*6) 未満の場合は NaN を返す。
    - カットオフがナイキスト周波数に対して不正な場合も NaN。
    - filtfilt は前後方向に 2 回フィルタするため、
      実効次数は 2 倍、位相遅れはゼロになる。
    - フィルタ設計に失敗した場合は NaN を返す（例外は捕捉）。
    """
    x = finite_array(x)
    if len(x) < max(32, order * 6) or fs <= 0:
        return np.full(len(x), np.nan)
    nyq = fs / 2.0
    low = low / nyq
    if low <= 0 or low >= 1:
        return np.full(len(x), np.nan)
    try:
        b, a = signal.butter(order, low, btype="highpass")
        return signal.filtfilt(b, a, x)
    except Exception:
        return np.full(len(x), np.nan)


def sanitize_time_values(t: Any, x: Any) -> tuple[np.ndarray, np.ndarray]:
    """
    時刻と値のペアをクリーンアップする関数。

    処理の流れ：
      1. 両方を float 配列に変換（非有限値は NaN）
      2. 長さを短い方に揃える
      3. 時刻が有限なサンプルのみ残す
      4. 時刻でソート（安定ソート）
      5. 時刻の重複を平均で集約

    Parameters
    ----------
    t : Any
        時刻の配列。

    x : Any
        値の配列。

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (t, x) のクリーンアップ済みペア。
        ソート済み・重複除去済み・有限値のみ。

    Notes
    -----
    - 時刻の重複は「時間的に区別できない」ため、
      観測値を平均して集約する（後勝ちを避ける）。
    - 安定ソートにより、同時刻の相対順序を保持する。
    - 空配列の場合は空配列を返す。
    """
    t = finite_array(t)
    x = finite_array(x)
    n = min(len(t), len(x))
    if n == 0:
        return np.empty(0), np.empty(0)
    t, x = t[:n], x[:n]
    m = np.isfinite(t)
    t, x = t[m], x[m]
    if len(t) == 0:
        return t, x
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        tmp = pd.DataFrame({"t": t, "x": x})
        tmp = tmp.groupby("t", as_index=False, sort=True)["x"].mean()
        t = tmp["t"].to_numpy(float)
        x = tmp["x"].to_numpy(float)
    return t, x


def robust_z(x: np.ndarray) -> np.ndarray:
    """
    ロバスト z スコア（中央値ベース）を計算する関数。

    外れ値に強い標準化：
        z = (x - median) / (1.4826 * MAD)

    ここで MAD は中央絶対偏差（Median Absolute Deviation）。
    1.4826 は正規分布で MAD を標準偏差に一致させるための係数。

    Parameters
    ----------
    x : np.ndarray
        入力信号。

    Returns
    -------
    np.ndarray
        ロバスト z スコア。入力と同じ長さ。

    Notes
    -----
    - MAD がゼロの場合は標準偏差（ddof=1）で代用。
    - 標準偏差もゼロの場合はすべて 0 を返す。
    - 空配列の場合は空配列を返す。
    - NaN は NaN のまま伝播する。
    - 通常の z スコアと異なり、外れ値の影響を受けにくい。
    """
    x = finite_array(x)
    if len(x) == 0:
        return x
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    scale = 1.4826 * mad
    if scale <= EPS:
        sd = (
            float(np.nanstd(x, ddof=1)) if np.count_nonzero(np.isfinite(x)) > 1 else 0.0
        )
        scale = sd
    if scale <= EPS:
        return np.zeros_like(x)
    return (x - med) / scale


def safe_corr(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float:
    """
    NaN 安全な相関係数を計算する関数。

    前処理として NaN 除去・長さ揃え・有限値フィルタを行い、
    サンプル数と標準偏差をチェックしてから相関を計算する。

    Parameters
    ----------
    x, y : np.ndarray
        相関を計算する 2 つの時系列。

    method : str, default "pearson"
        相関の種類：
          - "pearson"  : 線形相関
          - "spearman" : 順位相関（単調関係）
          - "kendall"  : ケンドールのタウ（順位一致度）

    Returns
    -------
    float
        相関係数。計算不能な場合は NaN。

    Notes
    -----
    - サンプル数が 4 未満の場合は NaN。
    - どちらかの標準偏差がゼロに近い場合は NaN（定数信号）。
    - 未知の method を指定した場合は ValueError を送出。
    - scipy.stats の計算で例外が発生した場合は NaN を返す。
    """
    x, y = finite_array(x), finite_array(y)
    n = min(len(x), len(y))
    if n < 4:
        return np.nan
    x, y = x[:n], y[:n]
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 4 or np.std(x, ddof=1) <= EPS or np.std(y, ddof=1) <= EPS:
        return np.nan
    try:
        if method == "pearson":
            return float(np.corrcoef(x, y)[0, 1])
        if method == "spearman":
            return float(stats.spearmanr(x, y).statistic)
        if method == "kendall":
            return float(stats.kendalltau(x, y).statistic)
    except Exception:
        return np.nan
    raise ValueError(method)


def contiguous_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """
    ブールマスクから連続する True 区間（セグメント）を抽出する関数。

    Parameters
    ----------
    mask : np.ndarray
        ブール値のマスク。

    Returns
    -------
    list[tuple[int, int]]
        (開始インデックス, 終了インデックス) のリスト。
        終了インデックスは**排他的**（Python のスライス規約に一致）。

    Notes
    -----
    - 空配列や True が 1 つも無い場合は空リストを返す。
    - 差分を取ることで境界を検出する：
        False → True の位置 = セグメント開始
        True → False の位置 = セグメント終了
    - 前後に False を付加することで、端のセグメントも正しく検出する。

    Examples
    --------
    >>> contiguous_segments([False, True, True, False, True])
    [(1, 3), (4, 5)]
    """
    mask = np.asarray(mask, dtype=bool)
    if len(mask) == 0 or not np.any(mask):
        return []
    d = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts, ends))


def longest_contiguous(
    x: np.ndarray, y: np.ndarray, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    3 つの系列（x, y, t）から、最長の連続有効区間を抽出する関数。

    時系列解析では、非連続な区間を跨ぐと時間的隣接性が壊れるため、
    最長の連続区間のみを使用する。

    Parameters
    ----------
    x, y : np.ndarray
        解析対象の 2 つの系列。

    t : np.ndarray
        時刻。

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (t, x, y) の最長連続区間。有効区間が無い場合は空配列。

    Notes
    -----
    - 3 つすべてが有限なサンプルのみ有効。
    - 最長のセグメントを選ぶ（タイの場合は最初のもの）。
    - 有効区間が 1 つも無い場合は空配列を返す。
    """
    x = finite_array(x)
    y = finite_array(y)
    t = finite_array(t)
    n = min(len(x), len(y), len(t))
    if n == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    x, y, t = x[:n], y[:n], t[:n]
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(t)
    segs = contiguous_segments(mask)
    if not segs:
        return np.empty(0), np.empty(0), np.empty(0)
    s, e = max(segs, key=lambda z: z[1] - z[0])
    return t[s:e], x[s:e], y[s:e]


def interpolate_on_grid(
    t: np.ndarray, x: np.ndarray, grid: np.ndarray, max_gap_sec: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    観測支持範囲内かつ小さなギャップのみ線形補間する関数。

    外挿は行わない。max_gap_sec を超えるギャップは補間せず NaN のまま残す。

    Parameters
    ----------
    t, x : np.ndarray
        元の時系列。

    grid : np.ndarray
        補間先の時刻グリッド。

    max_gap_sec : float
        補間を許可する最大ギャップ [秒]。

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (補間値, 有効マスク)
          - 補間値   : grid と同じ長さ。範囲外・ギャップ超過は NaN。
          - 有効マスク: 有限値の位置が True。

    Notes
    -----
    - 観測範囲 [t[0], t[-1]] 外の grid 点は NaN。
    - 隣接する観測点の時間差が max_gap_sec を超える区間も NaN。
    - np.searchsorted で左右の観測点を効率的に特定する。
    """
    """Linear interpolation only within observed support and small source gaps."""
    t, x = sanitize_time_values(t, x)
    grid = finite_array(grid)
    out = np.full(len(grid), np.nan)
    if len(t) < 2 or len(grid) == 0:
        return out, np.zeros(len(grid), dtype=bool)
    support = (grid >= t[0]) & (grid <= t[-1])
    if not np.any(support):
        return out, np.zeros(len(grid), dtype=bool)
    g = grid[support]
    idx = np.searchsorted(t, g, side="right")
    idx = np.clip(idx, 1, len(t) - 1)
    left, right = t[idx - 1], t[idx]
    ok = (right - left) <= max_gap_sec + 1e-12
    vals = np.full(len(g), np.nan)
    if np.any(ok):
        vals[ok] = np.interp(g[ok], t, x)
    inds = np.flatnonzero(support)
    out[inds] = vals
    return out, np.isfinite(out)


def align_pair(
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
    fs: float,
    max_interp_gap_sec: float,
    min_overlap_sec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """
    2 つの時系列を共通時間グリッドに整列する関数。

    無効な位置は NaN のまま保持し、後の解析で連続区間のみを使用する。

    Parameters
    ----------
    a, b : tuple[np.ndarray, np.ndarray]
        (時刻, 値) のタプル。

    fs : float
        共通グリッドのサンプリング周波数 [Hz]。

    max_interp_gap_sec : float
        補間を許可する最大ギャップ [秒]。

    min_overlap_sec : float
        解析に必要な最小オーバーラップ [秒]。

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]
        (grid, xa_i, xb_i, qc)
          - grid : 共通時間グリッド
          - xa_i : a の補間値（無効位置は NaN）
          - xb_i : b の補間値（無効位置は NaN）
          - qc   : 品質管理指標の dict

    QC の内容
    ---------
    - overlap_start_sec / overlap_end_sec : オーバーラップ区間
    - overlap_duration_sec               : オーバーラップ長 [秒]
    - grid_n                             : グリッド点数
    - valid_pair_n                       : 両方が有効な点数
    - valid_ratio                        : 有効比率
    - valid_duration_sec                 : 有効時間 [秒]
    - longest_valid_segment_sec          : 最長有効区間 [秒]
    - valid_segment_count                : 有効区間の数
    - interp_ratio_a / interp_ratio_b    : 補間で埋まった割合

    Notes
    -----
    - オーバーラップが min_overlap_sec 未満の場合は空配列を返す。
    - グリッドは np.arange で生成（端点を含む）。
    - 無効位置は NaN のまま保持し、後の解析で連続区間のみを使用する。
    """
    ta, xa = sanitize_time_values(*a)
    tb, xb = sanitize_time_values(*b)
    qc: dict[str, float] = {
        "overlap_start_sec": np.nan,
        "overlap_end_sec": np.nan,
        "overlap_duration_sec": 0.0,
        "grid_n": 0.0,
        "valid_pair_n": 0.0,
        "valid_ratio": 0.0,
        "valid_duration_sec": 0.0,
        "longest_valid_segment_sec": 0.0,
        "valid_segment_count": 0.0,
        "interp_ratio_a": np.nan,
        "interp_ratio_b": np.nan,
    }
    if len(ta) < 2 or len(tb) < 2:
        return np.empty(0), np.empty(0), np.empty(0), qc
    start = max(float(ta[0]), float(tb[0]))
    end = min(float(ta[-1]), float(tb[-1]))
    overlap = end - start
    qc["overlap_start_sec"] = start
    qc["overlap_end_sec"] = end
    qc["overlap_duration_sec"] = max(0.0, overlap)
    if overlap < min_overlap_sec:
        return np.empty(0), np.empty(0), np.empty(0), qc

    step = 1.0 / fs
    grid = np.arange(start, end + step * 0.5, step)
    xa_i, va = interpolate_on_grid(ta, xa, grid, max_interp_gap_sec)
    xb_i, vb = interpolate_on_grid(tb, xb, grid, max_interp_gap_sec)
    pair = va & vb
    qc["grid_n"] = float(len(grid))
    qc["valid_pair_n"] = float(np.count_nonzero(pair))
    qc["valid_ratio"] = float(np.mean(pair)) if len(pair) else 0.0
    qc["valid_duration_sec"] = float(np.count_nonzero(pair) / fs)
    segs = contiguous_segments(pair)
    qc["valid_segment_count"] = float(len(segs))
    if segs:
        qc["longest_valid_segment_sec"] = float(max(e - s for s, e in segs) / fs)
    qc["interp_ratio_a"] = float(np.mean(va)) if len(va) else np.nan
    qc["interp_ratio_b"] = float(np.mean(vb)) if len(vb) else np.nan
    return grid, xa_i, xb_i, qc


def pair_analysis_arrays(
    t: np.ndarray, x: np.ndarray, y: np.ndarray, min_n: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    時間的解析に使用する最長連続有効区間を返す関数。

    非連続な区間を跨ぐと時間的隣接性が壊れるため、
    最長の連続区間のみを高度な時系列解析に使用する。

    Parameters
    ----------
    t, x, y : np.ndarray
        時刻と 2 つの系列。

    min_n : int, default 8
        解析に必要な最小サンプル数。

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (t, x, y) の最長連続区間。min_n 未満なら空配列。

    Notes
    -----
    - longest_contiguous の薄いラッパー。
    - min_n 未満の場合は空配列を返し、呼び出し側でスキップさせる。
    """
    tt, xx, yy = longest_contiguous(x, y, t)
    if len(tt) < min_n:
        return np.empty(0), np.empty(0), np.empty(0)
    return tt, xx, yy


def add_qc(features: dict[str, Any], prefix: str, qc: dict[str, float]) -> None:
    """
    QC（品質管理）指標を特徴量辞書に追加する関数。

    Parameters
    ----------
    features : dict[str, Any]
        特徴量を格納する辞書。

    prefix : str
        特徴量名の接頭辞。

    qc : dict[str, float]
        QC 指標の辞書。

    Returns
    -------
    None
        features を直接更新する。

    Notes
    -----
    - キーは "{prefix}__qc_{k}" の形式。
    - スカラーでない値は NaN として格納する。
    - すべてのペアに QC を付与することで、
      解析の信頼性を後から検証できる。
    """
    for k, v in qc.items():
        features[f"{prefix}__qc_{k}"] = float(v) if np.isscalar(v) else np.nan


def bivariate_features(x: np.ndarray, y: np.ndarray, prefix: str) -> dict[str, float]:
    """
    2 つの時系列の二変量関係を多角的に特徴量化する関数。

    線形・順位・距離・比率・方向など、17 種類の指標を計算する。

    Parameters
    ----------
    x, y : np.ndarray
        比較する 2 つの時系列。

    prefix : str
        特徴量名の接頭辞。

    Returns
    -------
    dict[str, float]
        二変量特徴量を格納した辞書。
        主なキー（{prefix}__ を前置）：
          - pearson_r          : ピアソン相関
          - spearman_rho       : スピアマン順位相関
          - kendall_tau        : ケンドールのタウ
          - covariance         : 共分散
          - z_covariance       : 標準化後の共分散（= 相関）
          - mean_diff          : 平均の差
          - mean_abs_diff      : 平均絶対差
          - ratio_mean         : 平均の比
          - log_ratio          : 平均比の対数
          - cosine_similarity  : コサイン類似度
          - euclidean_rmse     : ユークリッド RMSE
          - manhattan_mae      : マンハッタン MAE
          - rms_product        : RMS の積
          - rms_mean           : RMS の平均
          - rms_diff           : RMS の差
          - z_diff_mae         : 標準化差の MAE
          - z_disagreement_rate_gt1 : 標準化差が 1 を超える割合

    Notes
    -----
    - サンプル数が 4 未満の場合はすべて NaN。
    - ケンドールのタウは計算量 O(n²) のため、
      n > 2000 の場合は間引いて計算する。
    - 標準偏差がゼロに近い場合は相関系の指標をスキップ。
    - 平均が 0 に近い場合は比率系の指標をスキップ。
    - 負の値がある場合は log_ratio をスキップ。
    """

    names = (
        "pearson_r",
        "spearman_rho",
        "kendall_tau",
        "covariance",
        "z_covariance",
        "mean_diff",
        "mean_abs_diff",
        "ratio_mean",
        "log_ratio",
        "cosine_similarity",
        "euclidean_rmse",
        "manhattan_mae",
        "rms_product",
        "rms_mean",
        "rms_diff",
        "z_diff_mae",
        "z_disagreement_rate_gt1",
    )
    f = {f"{prefix}__{k}": np.nan for k in names}
    x, y = finite_array(x), finite_array(y)
    n = min(len(x), len(y))
    if n < 4:
        return f
    x, y = x[:n], y[:n]
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 4:
        return f
    sx = float(np.std(x, ddof=1))
    sy = float(np.std(y, ddof=1))
    mx = float(np.mean(x))
    my = float(np.mean(y))
    f[f"{prefix}__spearman_rho"] = safe_corr(x, y, "spearman")
    f[f"{prefix}__kendall_tau"] = (
        safe_corr(x, y, "kendall")
        if len(x) <= 2000
        else safe_corr(
            x[:: max(1, len(x) // 2000)], y[:: max(1, len(y) // 2000)], "kendall"
        )
    )
    f[f"{prefix}__mean_diff"] = mx - my
    f[f"{prefix}__mean_abs_diff"] = float(np.mean(np.abs(x - y)))
    if sx > EPS and sy > EPS:
        f[f"{prefix}__pearson_r"] = safe_corr(x, y)
        f[f"{prefix}__covariance"] = float(np.cov(x, y, ddof=1)[0, 1])
        zx, zy = (x - mx) / sx, (y - my) / sy
        f[f"{prefix}__z_covariance"] = float(np.mean(zx * zy))
        zd = np.abs(zx - zy)
        f[f"{prefix}__z_diff_mae"] = float(np.mean(zd))
        f[f"{prefix}__z_disagreement_rate_gt1"] = float(np.mean(zd > 1.0))
    if abs(my) > EPS:
        f[f"{prefix}__ratio_mean"] = mx / my
    if mx > 0 and my > 0:
        f[f"{prefix}__log_ratio"] = float(np.log(mx / my))
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx > EPS and ny > EPS:
        f[f"{prefix}__cosine_similarity"] = float(np.dot(x, y) / (nx * ny))
    f[f"{prefix}__euclidean_rmse"] = float(np.sqrt(np.mean((x - y) ** 2)))
    f[f"{prefix}__manhattan_mae"] = float(np.mean(np.abs(x - y)))
    rx, ry = np.sqrt(np.mean(x * x)), np.sqrt(np.mean(y * y))
    f[f"{prefix}__rms_product"] = float(rx * ry)
    f[f"{prefix}__rms_mean"] = float((rx + ry) / 2.0)
    f[f"{prefix}__rms_diff"] = float(abs(rx - ry))
    return f


def lag_correlation_features(
    x: np.ndarray, y: np.ndarray, fs: float, max_lag_sec: float, prefix: str
) -> dict[str, float]:
    """
    2 つの時系列のラグ相関（相互相関）を計算し、先行・遅延関係を特徴量化する関数。

    ラグの符号規約：
        正のラグ = X が Y を先行（lag/fs 秒）
        負のラグ = Y が X を先行

    Parameters
    ----------
    x, y : np.ndarray
        比較する 2 つの時系列。

    fs : float
        サンプリング周波数 [Hz]。

    max_lag_sec : float
        探索する最大ラグ [秒]。

    prefix : str
        特徴量名の接頭辞。

    Returns
    -------
    dict[str, float]
        ラグ相関特徴量を格納した辞書。
        主なキー（{prefix}__ を前置）：
          - max_cross_corr             : 最大相互相関（符号付き）
          - optimal_lag_sec            : 最大相関のラグ [秒]
          - zero_lag_corr              : ラグ 0 の相関
          - mean_lag_corr              : 全ラグの平均相関
          - dog_leads_human_peak_abs_corr : 正ラグ（X 先行）の最大絶対相関
          - human_leads_dog_peak_abs_corr : 負ラグ（Y 先行）の最大絶対相関
          - leadership_asymmetry       : 上記 2 つの差（正值なら X が優勢）

    Notes
    -----
    - サンプル数が max(8, fs*4) 未満の場合は NaN。
    - 最大ラグは max_lag_sec * fs と n-2 の小さい方。
    - 相関は絶対値で評価（正相関も負相関も「強い関係」）。
    - ラベル "dog_leads_human" はこのモジュール固有の命名。
    """
    keys = (
        "max_cross_corr",
        "optimal_lag_sec",
        "zero_lag_corr",
        "mean_lag_corr",
        "dog_leads_human_peak_abs_corr",
        "human_leads_dog_peak_abs_corr",
        "leadership_asymmetry",
    )
    f = {f"{prefix}__{k}": np.nan for k in keys}
    x, y = finite_array(x), finite_array(y)
    n = min(len(x), len(y))
    if n < max(8, int(fs * 4)):
        return f
    x, y = x[:n], y[:n]
    lmax = min(int(round(max_lag_sec * fs)), n - 2)
    lags = np.arange(-lmax, lmax + 1, dtype=int)
    corr = np.full(len(lags), np.nan)
    for i, lag in enumerate(lags):
        if lag > 0:
            a, b = x[: n - lag], y[lag:]
        elif lag < 0:
            k = -lag
            a, b = x[k:], y[: n - k]
        else:
            a, b = x, y
        corr[i] = safe_corr(a, b)
    valid = np.isfinite(corr)
    if not np.any(valid):
        return f
    lv, cv = lags[valid], corr[valid]
    k = int(np.argmax(np.abs(cv)))
    f[f"{prefix}__max_cross_corr"] = float(cv[k])
    f[f"{prefix}__optimal_lag_sec"] = float(lv[k] / fs)
    zero = np.flatnonzero(lv == 0)
    if len(zero):
        f[f"{prefix}__zero_lag_corr"] = float(cv[zero[0]])
    f[f"{prefix}__mean_lag_corr"] = float(np.mean(cv))
    pos = cv[lv > 0]
    neg = cv[lv < 0]
    if len(pos):
        f[f"{prefix}__dog_leads_human_peak_abs_corr"] = float(np.max(np.abs(pos)))
    if len(neg):
        f[f"{prefix}__human_leads_dog_peak_abs_corr"] = float(np.max(np.abs(neg)))
    if np.isfinite(f[f"{prefix}__dog_leads_human_peak_abs_corr"]) and np.isfinite(
        f[f"{prefix}__human_leads_dog_peak_abs_corr"]
    ):
        f[f"{prefix}__leadership_asymmetry"] = (
            f[f"{prefix}__dog_leads_human_peak_abs_corr"]
            - f[f"{prefix}__human_leads_dog_peak_abs_corr"]
        )
    return f


def dtw_features(
    x: np.ndarray, y: np.ndarray, prefix: str, max_len: int
) -> dict[str, float]:
    """
    動的時間伸縮（DTW: Dynamic Time Warping）による類似度を計算する関数。

    時間軸を柔軟に伸縮して 2 つの時系列を最もよく整列させ、
    その距離とワープ特性を特徴量化する。

    Parameters
    ----------
    x, y : np.ndarray
        比較する 2 つの時系列。

    prefix : str
        特徴量名の接頭辞。

    max_len : int
        DTW 計算に使用する最大サンプル数（O(n²) 対策）。

    Returns
    -------
    dict[str, float]
        DTW 特徴量を格納した辞書。
        主なキー（{prefix}__dtw_ を前置）：
          - distance           : DTW 距離（平方根）
          - mean_path_cost     : パス 1 点あたりの平均コスト
          - path_length_ratio  : パス長 / 対角線長
          - avg_warp           : 平均ワープ量
          - median_warp        : 中央ワープ量

    Notes
    -----
    - サンプル数が 8 未満の場合は NaN。
    - ロバスト z スコアで正規化してから計算する。
    - max_len を超える場合は間引く。
    - 帯域制約（radius = 最大長の 25%）で O(n²) の計算量を削減。
    - パスは終点から始点へ逆算し、最後に反転する。
    """
    f = {
        f"{prefix}__dtw_{k}": np.nan
        for k in (
            "distance",
            "mean_path_cost",
            "path_length_ratio",
            "avg_warp",
            "median_warp",
        )
    }
    x, y = finite_array(x), finite_array(y)
    n = min(len(x), len(y))
    if n < 8:
        return f
    x, y = robust_z(x[:n]), robust_z(y[:n])
    step = max(1, math.ceil(n / max_len))
    x, y = x[::step], y[::step]
    nx, ny = len(x), len(y)
    radius = max(4, int(max(nx, ny) * 0.25))
    cost = np.full((nx + 1, ny + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, nx + 1):
        for j in range(max(1, i - radius), min(ny, i + radius) + 1):
            c = (x[i - 1] - y[j - 1]) ** 2
            cost[i, j] = c + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    if not np.isfinite(cost[nx, ny]):
        return f
    i, j = nx, ny
    path = []
    while i > 0 or j > 0:
        path.append((i, j))
        opts = []
        if i and j:
            opts.append((cost[i - 1, j - 1], i - 1, j - 1))
        if i:
            opts.append((cost[i - 1, j], i - 1, j))
        if j:
            opts.append((cost[i, j - 1], i, j - 1))
        _, i, j = min(opts, key=lambda z: z[0])
    path.append((0, 0))
    path.reverse()
    warp = np.asarray([abs(i - j) for i, j in path], float)
    dist = float(np.sqrt(cost[nx, ny]))
    f[f"{prefix}__dtw_distance"] = dist
    f[f"{prefix}__dtw_mean_path_cost"] = float(cost[nx, ny] / max(len(path), 1))
    f[f"{prefix}__dtw_path_length_ratio"] = float(
        len(path) / max(np.sqrt(nx * nx + ny * ny), EPS)
    )
    f[f"{prefix}__dtw_avg_warp"] = float(np.mean(warp))
    f[f"{prefix}__dtw_median_warp"] = float(np.median(warp))
    return f


def rolling_dynamics(
    x: np.ndarray, y: np.ndarray, fs: float, window_sec: float, prefix: str
) -> dict[str, float]:
    """
    窓ごとの相関と回帰係数から、2 系列の動的カップリングを特徴量化する関数。

    非定常な関係（時間とともに変化する相関）を捉える。

    Parameters
    ----------
    x, y : np.ndarray
        比較する 2 つの時系列。

    fs : float
        サンプリング周波数 [Hz]。

    window_sec : float
        窓の長さ [秒]。

    prefix : str
        特徴量名の接頭辞。

    Returns
    -------
    dict[str, float]
        ローリング動態特徴量を格納した辞書。
        主なキー（{prefix}__ を前置）：
          - rolling_corr_mean / std / min / max / median / iqr
          - prop_positive_corr       : 正の相関を持つ窓の割合
          - coupling_slope_mean / std : 回帰係数の統計
          - coupling_slope_trend     : 回帰係数の時間トレンド

    Notes
    -----
    - 窓長が 4 サンプル未満、または n < 2*窓長の場合は NaN。
    - 窓は 50% オーバーラップでスライド。
    - 各窓で有限値かつ標準偏差がゼロでない場合のみ相関を計算。
    - coupling_slope = r * (sd_y / sd_x) で、回帰係数の推定値。
    - trend は線形回帰の傾きで、カップリングの時間変化を表す。
    """
    names = (
        "rolling_corr_mean",
        "rolling_corr_std",
        "rolling_corr_min",
        "rolling_corr_max",
        "rolling_corr_median",
        "rolling_corr_iqr",
        "prop_positive_corr",
        "coupling_slope_mean",
        "coupling_slope_std",
        "coupling_slope_trend",
    )
    f = {f"{prefix}__{k}": np.nan for k in names}
    n = min(len(x), len(y))
    w = int(round(window_sec * fs))
    hop = max(1, w // 2)
    if w < 4 or n < w * 2:
        return f
    rs, bs = [], []
    x, y = finite_array(x[:n]), finite_array(y[:n])
    for s in range(0, n - w + 1, hop):
        a, b = x[s : s + w], y[s : s + w]
        if np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
            sa, sb = np.std(a, ddof=1), np.std(b, ddof=1)
            if sa > EPS and sb > EPS:
                r = float(np.corrcoef(a, b)[0, 1])
                rs.append(r)
                bs.append(r * sb / sa)
    if len(rs) >= 3:
        r = np.asarray(rs)
        f[f"{prefix}__rolling_corr_mean"] = float(np.mean(r))
        f[f"{prefix}__rolling_corr_std"] = float(np.std(r, ddof=1))
        f[f"{prefix}__rolling_corr_min"] = float(np.min(r))
        f[f"{prefix}__rolling_corr_max"] = float(np.max(r))
        f[f"{prefix}__rolling_corr_median"] = float(np.median(r))
        f[f"{prefix}__rolling_corr_iqr"] = float(
            np.percentile(r, 75) - np.percentile(r, 25)
        )
        f[f"{prefix}__prop_positive_corr"] = float(np.mean(r > 0))
    if len(bs) >= 3:
        b = np.asarray(bs)
        tt = np.arange(len(b), dtype=float)
        f[f"{prefix}__coupling_slope_mean"] = float(np.mean(b))
        f[f"{prefix}__coupling_slope_std"] = float(np.std(b, ddof=1))
        f[f"{prefix}__coupling_slope_trend"] = float(stats.linregress(tt, b).slope)
    return f


def butter_bandpass(
    x: np.ndarray, fs: float, low: float, high: float, order: int = 3
) -> np.ndarray:
    """
    バターワースバンドパスフィルタを適用する関数。

    filtfilt によりゼロ位相フィルタリングを行う。
    low〜high の周波数帯域のみを通過させる。

    Parameters
    ----------
    x : np.ndarray
        入力信号。

    fs : float
        サンプリング周波数 [Hz]。

    low, high : float
        通過帯域の下限・上限 [Hz]。

    order : int, default 3
        フィルタ次数。

    Returns
    -------
    np.ndarray
        フィルタ適用後の信号。入力と同じ長さ。
        条件を満たさない場合はすべて NaN。

    Notes
    -----
    - high はナイキスト周波数の 95% に制限される（安定性確保）。
    - サンプル数が max(32, order*6) 未満の場合は NaN。
    - low <= 0 または high <= low の場合も NaN。
    - フィルタ設計に失敗した場合は NaN（例外は捕捉）。
    """
    x = finite_array(x)
    nyq = fs / 2.0
    high = min(high, nyq * 0.95)
    if low <= 0 or high <= low or len(x) < max(32, order * 6):
        return np.full(len(x), np.nan)
    try:
        b, a = signal.butter(order, [low / nyq, high / nyq], btype="bandpass")
        return signal.filtfilt(b, a, x)
    except Exception:
        return np.full(len(x), np.nan)


def frequency_phase_features(
    x: np.ndarray, y: np.ndarray, fs: float, prefix: str
) -> dict[str, float]:
    """
    2 つの時系列の周波数領域での同期を特徴量化する関数。

    周波数帯域ごとに：
      - コヒーレンス（振幅・位相の同期）
      - PLV（Phase Locking Value：位相同期）

    を計算する。

    Parameters
    ----------
    x, y : np.ndarray
        比較する 2 つの時系列。

    fs : float
        サンプリング周波数 [Hz]。

    prefix : str
        特徴量名の接頭辞。

    Returns
    -------
    dict[str, float]
        周波数・位相特徴量を格納した辞書。
        主なキー（{prefix}__ を前置）：
          - coherence_vlf / lf / mf / hf : 帯域別コヒーレンス
          - plv_vlf / lf / mf / hf       : 帯域別 PLV
          - peak_coherence_nonzero       : 正の周波数での最大コヒーレンス
          - peak_coherence_freq          : その周波数

    周波数帯域
    ----------
    - vlf : 0.01 - 0.15 Hz（超低周波）
    - lf  : 0.15 - 0.50 Hz（低周波）
    - mf  : 0.50 - 1.50 Hz（中周波）
    - hf  : 1.50 - min(4.0, fs/2) Hz（高周波）

    Notes
    -----
    - サンプル数が max(64, fs*8) 未満の場合は NaN。
    - どちらかの標準偏差がゼロに近い場合も NaN。
    - コヒーレンスは signal.coherence で計算。
    - PLV はヒルベルト変換で瞬時位相を求め、
      |mean(exp(i*dphi))| で計算。
    - 各帯域は中心周波数と帯域幅からバンドパスフィルタを設計。
    """
    bands = {
        "vlf": (0.01, 0.15),
        "lf": (0.15, 0.50),
        "mf": (0.50, 1.50),
        "hf": (1.50, min(4.0, fs / 2.0)),
    }
    f = {f"{prefix}__coherence_{b}": np.nan for b in bands}
    f.update({f"{prefix}__plv_{b}": np.nan for b in bands})
    f[f"{prefix}__peak_coherence_nonzero"] = np.nan
    f[f"{prefix}__peak_coherence_freq"] = np.nan
    x, y = finite_array(x), finite_array(y)
    n = min(len(x), len(y))
    if n < max(64, int(fs * 8)) or np.std(x, ddof=1) <= EPS or np.std(y, ddof=1) <= EPS:
        return f
    x, y = x[:n], y[:n]
    try:
        nperseg = min(n, max(64, int(round(fs * min(60.0, n / fs)))))
        freqs, coh = signal.coherence(
            x, y, fs=fs, nperseg=nperseg, noverlap=nperseg // 2
        )
        nz = freqs > 0
        if np.any(nz):
            ii = np.flatnonzero(nz)
            k = ii[np.argmax(coh[ii])]
            f[f"{prefix}__peak_coherence_nonzero"] = float(coh[k])
            f[f"{prefix}__peak_coherence_freq"] = float(freqs[k])
        for name, (lo, hi) in bands.items():
            m = (freqs >= lo) & (freqs < hi)
            if np.any(m):
                f[f"{prefix}__coherence_{name}"] = float(np.mean(coh[m]))
    except Exception:
        pass
    for name, (lo, hi) in bands.items():
        if hi <= lo or hi >= fs / 2.0 + EPS:
            continue
        center = math.sqrt(lo * hi)
        bw = max(hi - lo, center * 0.25)
        low = max(lo, center - bw / 2)
        high = min(hi, center + bw / 2, fs / 2 * 0.95)
        xf = butter_bandpass(x, fs, low, high)
        yf = butter_bandpass(y, fs, low, high)
        if not (np.all(np.isfinite(xf)) and np.all(np.isfinite(yf))):
            continue
        try:
            dphi = np.angle(signal.hilbert(xf)) - np.angle(signal.hilbert(yf))
            f[f"{prefix}__plv_{name}"] = float(np.abs(np.mean(np.exp(1j * dphi))))
        except Exception:
            pass
    return f


def mutual_information_features(
    x: np.ndarray, y: np.ndarray, prefix: str, bins: int
) -> dict[str, float]:
    """
    2 つの時系列の相互情報量（Mutual Information）を計算する関数。

    非線形な依存関係を捉える。線形相関では検出できない関係を評価できる。

    Parameters
    ----------
    x, y : np.ndarray
        比較する 2 つの時系列。

    prefix : str
        特徴量名の接頭辞。

    bins : int
        ヒストグラムのビン数（分位点ベース）。

    Returns
    -------
    dict[str, float]
        相互情報量特徴量を格納した辞書。
        主なキー（{prefix}__ を前置）：
          - mutual_information_hist        : 相互情報量 [nat]
          - joint_entropy                  : 結合エントロピー
          - conditional_entropy_x_given_y  : H(X|Y)
          - conditional_entropy_y_given_x  : H(Y|X)
          - normalized_mutual_information  : 正規化相互情報量
          - volatility_coupling            : 絶対変化量の相関
          - sample_entropy_abs_diff        : サンプルエントロピーの差

    Notes
    -----
    - サンプル数が 32 未満の場合は NaN。
    - 分位点ベースのビン分割で外れ値に強い。
    - 相互情報量は max(0, ...) で非負を保証。
    - volatility_coupling は |diff(x)| と |diff(y)| の相関。
    - sample_entropy_abs_diff は 2 系列の複雑さの差。
    """
    names = (
        "mutual_information_hist",
        "joint_entropy",
        "conditional_entropy_x_given_y",
        "conditional_entropy_y_given_x",
        "normalized_mutual_information",
        "volatility_coupling",
        "sample_entropy_abs_diff",
    )
    f = {f"{prefix}__{k}": np.nan for k in names}
    x, y = finite_array(x), finite_array(y)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 32 or np.std(x) <= EPS or np.std(y) <= EPS:
        return f
    try:
        ex = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        ey = np.unique(np.quantile(y, np.linspace(0, 1, bins + 1)))
        if len(ex) >= 3 and len(ey) >= 3:
            h, _, _ = np.histogram2d(x, y, bins=(ex, ey))
            pxy = h / max(h.sum(), 1.0)
            px = pxy.sum(1)
            py = pxy.sum(0)
            hxy = -np.sum(pxy[pxy > 0] * np.log(pxy[pxy > 0]))
            hx = -np.sum(px[px > 0] * np.log(px[px > 0]))
            hy = -np.sum(py[py > 0] * np.log(py[py > 0]))
            mi = max(0.0, hx + hy - hxy)
            f[f"{prefix}__mutual_information_hist"] = float(mi)
            f[f"{prefix}__joint_entropy"] = float(hxy)
            f[f"{prefix}__conditional_entropy_x_given_y"] = float(max(0, hxy - hy))
            f[f"{prefix}__conditional_entropy_y_given_x"] = float(max(0, hxy - hx))
            f[f"{prefix}__normalized_mutual_information"] = float(
                mi / max(math.sqrt(max(hx * hy, EPS)), EPS)
            )
    except Exception:
        pass
    f[f"{prefix}__volatility_coupling"] = safe_corr(
        np.abs(np.diff(x)), np.abs(np.diff(y))
    )
    f[f"{prefix}__sample_entropy_abs_diff"] = _sample_entropy_abs_diff(x, y)
    return f


def _sample_entropy_abs_diff(
    x: np.ndarray, y: np.ndarray, m: int = 2, r_ratio: float = 0.2
) -> float:
    """
    2 つの時系列のサンプルエントロピーの絶対差を計算する関数。

    サンプルエントロピーは時系列の複雑さを測る非線形指標。
    この関数は 2 系列の複雑さの差を返す。

    Parameters
    ----------
    x, y : np.ndarray
        比較する 2 つの時系列。

    m : int, default 2
        埋め込み次元。

    r_ratio : float, default 0.2
        許容誤差 r を標準偏差の何倍にするか。

    Returns
    -------
    float
        サンプルエントロピーの絶対差。計算不能なら NaN。

    Notes
    -----
    - 各系列は最大 250 サンプルに間引く（O(n²) 対策）。
    - サンプル数が 25 未満、または標準偏差がゼロの場合は NaN。
    - チェビシェフ距離で類似判定。
    - 自己マッチは除外する（arr[i+1:]）。
    """

    def sampen(a: np.ndarray) -> float:
        a = np.asarray(a, float)[:250]
        sd = np.std(a, ddof=1)
        if len(a) < 25 or sd <= EPS:
            return np.nan
        r = r_ratio * sd
        tm = np.lib.stride_tricks.sliding_window_view(a, m)
        tm1 = np.lib.stride_tricks.sliding_window_view(a, m + 1)

        def count(z: np.ndarray) -> int:
            c = 0
            for i in range(len(z) - 1):
                c += int(
                    np.count_nonzero(np.max(np.abs(z[i + 1 :] - z[i]), axis=1) <= r)
                )
            return c

        b = count(tm)
        a1 = count(tm1)
        return float(-np.log(a1 / b)) if b > 0 and a1 > 0 else np.nan

    sx, sy = sampen(x), sampen(y)
    return abs(sx - sy) if np.isfinite(sx) and np.isfinite(sy) else np.nan


def granger_features(
    dog: np.ndarray, human: np.ndarray, max_lag: int, prefix: str
) -> dict[str, float]:
    """
    グレンジャー因果と線形ガウス転送エントロピーを計算する関数。

    「DOG → HUMAN」と「HUMAN → DOG」の方向別に因果の強さを評価する。

    Parameters
    ----------
    dog, human : np.ndarray
        比較する 2 つの時系列（犬とヒト）。

    max_lag : int
        グレンジャー因果検定の最大ラグ（サンプル数）。

    prefix : str
        特徴量名の接頭辞。

    Returns
    -------
    dict[str, float]
        因果特徴量を格納した辞書。
        主なキー（{prefix}__ を前置）：
          - granger_dog_to_human_logvar       : 犬→ヒトの log 分散比
          - granger_human_to_dog_logvar       : ヒト→犬の log 分散比
          - granger_directional_asymmetry     : 方向性の非対称性
          - granger_dog_to_human_pvalue       : 犬→ヒトの p 値
          - granger_human_to_dog_pvalue       : ヒト→犬の p 値
          - linear_gaussian_te_dog_to_human   : 線形ガウス TE（犬→ヒト）
          - linear_gaussian_te_human_to_dog   : 線形ガウス TE（ヒト→犬）
          - linear_gaussian_te_net            : 純 TE（犬→ヒト - ヒト→犬）

    Notes
    -----
    - サンプル数が max(50, 12*max_lag) 未満の場合は NaN。
    - ロバスト z スコアで正規化してから計算。
    - logvar は制限モデルと無制限モデルの残差平方和の比の対数。
    - 「線形ガウス TE」は線形ガウス予測情報量の等価物であり、
      非線形転送エントロピーではない（科学的誠実さのため明記）。
    - statsmodels が無い場合は p 値のみ NaN になる。
    """
    names = (
        "granger_dog_to_human_logvar",
        "granger_human_to_dog_logvar",
        "granger_directional_asymmetry",
        "granger_dog_to_human_pvalue",
        "granger_human_to_dog_pvalue",
        "linear_gaussian_te_dog_to_human",
        "linear_gaussian_te_human_to_dog",
        "linear_gaussian_te_net",
    )
    f = {f"{prefix}__{k}": np.nan for k in names}
    n = min(len(dog), len(human))
    p = int(max_lag)
    if n < max(50, 12 * p):
        return f
    dog, human = robust_z(dog[:n]), robust_z(human[:n])

    def logvar(src: np.ndarray, tgt: np.ndarray) -> float:
        target = tgt[p:]
        yr = np.column_stack([tgt[p - k : len(tgt) - k] for k in range(1, p + 1)])
        yu = np.column_stack(
            [yr, *[src[p - k : len(src) - k] for k in range(1, p + 1)]]
        )
        yr = np.column_stack([np.ones(len(target)), yr])
        yu = np.column_stack([np.ones(len(target)), yu])
        br = np.linalg.lstsq(yr, target, rcond=None)[0]
        bu = np.linalg.lstsq(yu, target, rcond=None)[0]
        rss_r = float(np.sum((target - yr @ br) ** 2))
        rss_u = float(np.sum((target - yu @ bu) ** 2))
        return (
            float(max(0, np.log(rss_r / rss_u)))
            if rss_r > EPS and rss_u > EPS
            else np.nan
        )

    try:
        d2h, h2d = logvar(dog, human), logvar(human, dog)
        f[f"{prefix}__granger_dog_to_human_logvar"] = d2h
        f[f"{prefix}__granger_human_to_dog_logvar"] = h2d
        if np.isfinite(d2h) and np.isfinite(h2d):
            f[f"{prefix}__granger_directional_asymmetry"] = d2h - h2d
            f[f"{prefix}__linear_gaussian_te_dog_to_human"] = 0.5 * d2h
            f[f"{prefix}__linear_gaussian_te_human_to_dog"] = 0.5 * h2d
            f[f"{prefix}__linear_gaussian_te_net"] = 0.5 * (d2h - h2d)
    except Exception:
        pass
    if grangercausalitytests is not None:
        try:
            d2h_res = grangercausalitytests(np.column_stack([human, dog]), maxlag=p)
            h2d_res = grangercausalitytests(np.column_stack([dog, human]), maxlag=p)
            f[f"{prefix}__granger_dog_to_human_pvalue"] = float(
                d2h_res[p][0]["ssr_ftest"][1]
            )
            f[f"{prefix}__granger_human_to_dog_pvalue"] = float(
                h2d_res[p][0]["ssr_ftest"][1]
            )
        except Exception:
            pass
    return f


def joint_state_event_features(
    x: np.ndarray, y: np.ndarray, t: np.ndarray, fs: float, prefix: str, cfg: Config
) -> dict[str, float]:
    """
    2 つの時系列の同時状態とイベント同期を特徴量化する関数。

    アクティブ/休息の状態確率、遷移パターン、イベントの同時生起と
    遅延時間を計算する。

    Parameters
    ----------
    x, y : np.ndarray
        比較する 2 つの時系列。

    t : np.ndarray
        時刻。

    fs : float
        サンプリング周波数 [Hz]。

    prefix : str
        特徴量名の接頭辞。

    cfg : Config
        設定。event_percentile, event_min_distance_sec, event_response_sec を使用。

    Returns
    -------
    dict[str, float]
        同時状態・イベント特徴量を格納した辞書。
        主なキー（{prefix}__ を前置）：
          - joint_prob_both_active       : 両方がアクティブな割合
          - joint_prob_dog_only          : 犬のみアクティブ
          - joint_prob_human_only        : ヒトのみアクティブ
          - joint_prob_both_rest         : 両方が休息
          - transition_both_up_rate      : 両方が同時に上昇する割合
          - transition_same_direction_rate : 同方向に変化する割合
          - z_difference_mae             : 標準化差の MAE
          - z_disagreement_rate_gt1      : 標準化差 > 1 の割合
          - z_activity_share_dog         : 犬の活動シェア
          - event_coincidence_d_given_h  : ヒトのイベント後に犬のイベントが起きる確率
          - event_coincidence_h_given_d  : 犬のイベント後にヒトのイベントが起きる確率
          - event_latency_median/mean/std : イベント遅延の統計
          - bout_jaccard_overlap         : アクティブ区間の Jaccard 係数

    Notes
    -----
    - サンプル数が max(20, fs*4) 未満の場合は NaN。
    - アクティブ判定は cfg.event_percentile パーセンタイル超え。
    - イベントピークは signal.find_peaks で検出。
    - 遅延は cfg.event_response_sec 以内の最初のイベントで計算。
    """
    names = (
        "joint_prob_both_active",
        "joint_prob_dog_only",
        "joint_prob_human_only",
        "joint_prob_both_rest",
        "transition_both_up_rate",
        "transition_same_direction_rate",
        "z_difference_mae",
        "z_disagreement_rate_gt1",
        "z_activity_share_dog",
        "event_coincidence_d_given_h",
        "event_coincidence_h_given_d",
        "event_latency_median",
        "event_latency_mean",
        "event_latency_std",
        "bout_jaccard_overlap",
    )
    f = {f"{prefix}__{k}": np.nan for k in names}
    n = min(len(x), len(y), len(t))
    x, y, t = x[:n], y[:n], t[:n]
    if n < max(20, int(fs * 4)):
        return f
    zx, zy = robust_z(x), robust_z(y)
    thx, thy = (
        np.percentile(x, cfg.event_percentile),
        np.percentile(y, cfg.event_percentile),
    )
    ax, ay = x > thx, y > thy
    f[f"{prefix}__joint_prob_both_active"] = float(np.mean(ax & ay))
    f[f"{prefix}__joint_prob_dog_only"] = float(np.mean(ax & ~ay))
    f[f"{prefix}__joint_prob_human_only"] = float(np.mean(~ax & ay))
    f[f"{prefix}__joint_prob_both_rest"] = float(np.mean(~ax & ~ay))
    dx, dy = np.diff(x), np.diff(y)
    f[f"{prefix}__transition_both_up_rate"] = float(np.mean((dx > 0) & (dy > 0)))
    f[f"{prefix}__transition_same_direction_rate"] = float(
        np.mean(np.sign(dx) == np.sign(dy))
    )
    zd = np.abs(zx - zy)
    f[f"{prefix}__z_difference_mae"] = float(np.mean(zd))
    f[f"{prefix}__z_disagreement_rate_gt1"] = float(np.mean(zd > 1))
    posx, posy = np.maximum(zx, 0), np.maximum(zy, 0)
    denom = posx + posy
    good = denom > EPS
    f[f"{prefix}__z_activity_share_dog"] = (
        float(np.mean(posx[good] / denom[good])) if np.any(good) else np.nan
    )
    dist = max(1, int(round(fs * cfg.event_min_distance_sec)))
    px, _ = signal.find_peaks(
        x, height=thx, distance=dist, prominence=max(np.std(x) * 0.1, EPS)
    )
    py, _ = signal.find_peaks(
        y, height=thy, distance=dist, prominence=max(np.std(y) * 0.1, EPS)
    )
    tx, ty = t[px], t[py]
    if len(ty):
        hits = []
        for h in ty:
            future = tx[(tx > h) & (tx <= h + cfg.event_response_sec)]
            if len(future):
                hits.append(float(future[0] - h))
        f[f"{prefix}__event_coincidence_d_given_h"] = float(len(hits) / len(ty))
        if hits:
            f[f"{prefix}__event_latency_median"] = float(np.median(hits))
            f[f"{prefix}__event_latency_mean"] = float(np.mean(hits))
            f[f"{prefix}__event_latency_std"] = (
                float(np.std(hits, ddof=1)) if len(hits) > 1 else 0.0
            )
    if len(tx):
        f[f"{prefix}__event_coincidence_h_given_d"] = float(
            sum(np.any((ty > d) & (ty <= d + cfg.event_response_sec)) for d in tx)
            / len(tx)
        )
    union = np.count_nonzero(ax | ay)
    f[f"{prefix}__bout_jaccard_overlap"] = (
        float(np.count_nonzero(ax & ay) / union) if union else np.nan
    )
    return f


def crqa_features(
    x: np.ndarray, y: np.ndarray, prefix: str, max_len: int
) -> dict[str, float]:
    """
    クロス再帰定量化解析（CRQA: Cross-Recurrence Quantification Analysis）を計算する関数。

    2 つの時系列の状態空間における再帰構造を定量化する。
    非線形力学系の手法で、周期性・決定性・層流性を評価する。

    Parameters
    ----------
    x, y : np.ndarray
        比較する 2 つの時系列。

    prefix : str
        特徴量名の接頭辞。

    max_len : int
        CRQA 計算に使用する最大サンプル数（O(n²) 対策）。

    Returns
    -------
    dict[str, float]
        CRQA 特徴量を格納した辞書。
        主なキー（{prefix}__crqa_ を前置）：
          - recurrence_rate    : 再帰率（再帰点の割合）
          - determinism        : 決定性（対角線上の再帰点の割合）
          - laminarity         : 層流性（垂直線上の再帰点の割合）
          - avg_diagonal_len   : 平均対角線長
          - diagonal_entropy   : 対角線長のエントロピー

    Notes
    -----
    - サンプル数が 32 未満の場合は NaN。
    - ロバスト z スコアで正規化してから計算。
    - max_len を超える場合は間引く。
    - 再帰閾値 radius は距離分布の 10 パーセンタイル。
    - 対角線長 ≥ 2、垂直線長 ≥ 2 のみカウント。
    - 決定性 = 対角線上の点数 / 全再帰点。
    - 層流性 = 垂直線上の点数 / 全再帰点。
    """
    names = (
        "recurrence_rate",
        "determinism",
        "laminarity",
        "avg_diagonal_len",
        "diagonal_entropy",
    )
    f = {f"{prefix}__crqa_{k}": np.nan for k in names}
    n = min(len(x), len(y))
    if n < 32:
        return f
    x, y = robust_z(x[:n]), robust_z(y[:n])
    step = max(1, math.ceil(n / max_len))
    x, y = x[::step], y[::step]
    n = min(len(x), len(y))
    dist = np.abs(x[:, None] - y[None, :])
    radius = float(np.percentile(dist, 10))
    radius = radius if radius > EPS else 0.25 * float(np.std(dist))
    if radius <= EPS:
        return f
    R = dist <= radius
    rec = int(R.sum())
    f[f"{prefix}__crqa_recurrence_rate"] = rec / R.size
    diag = []
    vert = []
    for off in range(-n + 1, n):
        d = np.diagonal(R, offset=off).astype(np.int8)
        runs = np.diff(np.r_[0, d, 0])
        s = np.flatnonzero(runs == 1)
        e = np.flatnonzero(runs == -1)
        diag.extend([int(b - a) for a, b in zip(s, e) if b - a >= 2])
    for col in range(n):
        d = R[:, col].astype(np.int8)
        runs = np.diff(np.r_[0, d, 0])
        s = np.flatnonzero(runs == 1)
        e = np.flatnonzero(runs == -1)
        vert.extend([int(b - a) for a, b in zip(s, e) if b - a >= 2])
    if diag:
        da = np.asarray(diag, float)
        line_points = float(np.sum(da))
        f[f"{prefix}__crqa_determinism"] = line_points / rec if rec else np.nan
        f[f"{prefix}__crqa_avg_diagonal_len"] = float(np.mean(da))
        counts = np.bincount(np.asarray(diag, int))
        p = counts[counts > 0] / len(diag)
        f[f"{prefix}__crqa_diagonal_entropy"] = float(-np.sum(p * np.log(p)))
    if vert:
        va = np.asarray(vert, float)
        f[f"{prefix}__crqa_laminarity"] = float(np.sum(va) / rec) if rec else np.nan
    return f


def multivariate_features(
    dog: list[np.ndarray], human: list[np.ndarray], prefix: str
) -> dict[str, float]:
    """
    犬とヒトの多変量時系列間の関係を特徴量化する関数。

    CCA（正準相関分析）、PCA（主成分分析）、クロス相関行列を用いて、
    多対多のモダリティ関係を評価する。

    Parameters
    ----------
    dog : list[np.ndarray]
        犬の多変量時系列（複数チャンネル）。

    human : list[np.ndarray]
        ヒトの多変量時系列（複数チャンネル）。

    prefix : str
        特徴量名の接頭辞。

    Returns
    -------
    dict[str, float]
        多変量特徴量を格納した辞書。
        主なキー（{prefix}__ を前置）：
          - cca_rho_1/2/3       : 正準相関係数
          - cca_mean_rho        : 正準相関の平均
          - joint_pca_evr_pc1/2 : 結合 PCA の寄与率
          - joint_pca_dog_loading_share : 犬側の負荷シェア
          - cross_corr_mean_abs : クロス相関の平均絶対値
          - cross_corr_max_abs  : クロス相関の最大絶対値
          - cross_corr_frobenius: クロス相関のフロベニウスノルム

    Notes
    -----
    - 犬またはヒトの時系列が空の場合は NaN。
    - サンプル数が 50 未満の場合は NaN。
    - 標準偏差がゼロのチャンネルは除外。
    - CCA は sklearn が必要。無い場合は CCA 関連をスキップ。
    - PCA は sklearn が必要。無い場合は PCA 関連をスキップ。
    - クロス相関行列は標準化後の内積で計算。
    - CCA はサンプル数 > 10 × 成分数 の場合のみ実行。
    """
    names = (
        "cca_rho_1",
        "cca_rho_2",
        "cca_rho_3",
        "cca_mean_rho",
        "joint_pca_evr_pc1",
        "joint_pca_evr_pc2",
        "joint_pca_dog_loading_share",
        "cross_corr_mean_abs",
        "cross_corr_max_abs",
        "cross_corr_frobenius",
    )
    f = {f"{prefix}__{k}": np.nan for k in names}
    if not dog or not human:
        return f
    n = min(min(map(len, dog)), min(map(len, human)))
    X = np.column_stack([finite_array(a[:n]) for a in dog])
    Y = np.column_stack([finite_array(a[:n]) for a in human])
    good = np.all(np.isfinite(X), 1) & np.all(np.isfinite(Y), 1)
    X, Y = X[good], Y[good]
    if len(X) < 50:
        return f
    sx = np.std(X, 0, ddof=1)
    sy = np.std(Y, 0, ddof=1)
    X = X[:, sx > EPS]
    Y = Y[:, sy > EPS]
    if X.shape[1] == 0 or Y.shape[1] == 0:
        return f
    X = (X - X.mean(0)) / X.std(0, ddof=1)
    Y = (Y - Y.mean(0)) / Y.std(0, ddof=1)
    corr = (X.T @ Y) / max(len(X) - 1, 1)
    f[f"{prefix}__cross_corr_mean_abs"] = float(np.mean(np.abs(corr)))
    f[f"{prefix}__cross_corr_max_abs"] = float(np.max(np.abs(corr)))
    f[f"{prefix}__cross_corr_frobenius"] = float(np.linalg.norm(corr, "fro"))
    if CCA is not None:
        comps = min(X.shape[1], Y.shape[1], 3)
        if len(X) > 10 * comps:
            try:
                cca = CCA(n_components=comps, max_iter=2000)
                Xc, Yc = cca.fit_transform(X, Y)
                rhos = [
                    abs(float(np.corrcoef(Xc[:, i], Yc[:, i])[0, 1]))
                    for i in range(comps)
                ]
                for i, r in enumerate(rhos, 1):
                    f[f"{prefix}__cca_rho_{i}"] = r
                f[f"{prefix}__cca_mean_rho"] = float(np.mean(rhos))
            except Exception:
                pass
    if PCA is not None and X.shape[1] + Y.shape[1] >= 2:
        try:
            XY = np.column_stack([X, Y])
            pca = PCA(n_components=min(2, XY.shape[1])).fit(XY)
            ev = pca.explained_variance_ratio_
            f[f"{prefix}__joint_pca_evr_pc1"] = float(ev[0])
            if len(ev) > 1:
                f[f"{prefix}__joint_pca_evr_pc2"] = float(ev[1])
                load = pca.components_[0]
                nd = X.shape[1]
                f[f"{prefix}__joint_pca_dog_loading_share"] = float(
                    np.sum(load[:nd] ** 2) / max(np.sum(load**2), EPS)
                )
        except Exception:
            pass
    return f


def compute_pair(
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
    fs: float,
    prefix: str,
    cfg: Config,
) -> dict[str, Any]:
    """
    2 つの時系列ペアに対して、すべての二変量時系列解析を一括実行する関数。

    この関数は、モジュール内の主要な二変量解析を統合する「オーケストレーター」。
    各ペア（例：犬の加速度 vs ヒトの加速度）に対して以下を実行する：

      1. 時間整列（align_pair）
      2. 最長連続区間の抽出（pair_analysis_arrays）
      3. 二変量基本統計（bivariate_features）
      4. ラグ相関（lag_correlation_features）
      5. DTW（dtw_features）
      6. ローリング動態（rolling_dynamics）
      7. 周波数・位相（frequency_phase_features）
      8. 相互情報量（mutual_information_features）
      9. グレンジャー因果（granger_features）
     10. 関節状態イベント（joint_state_event_features）
     11. CRQA（crqa_features）

    Parameters
    ----------
    a, b : tuple[np.ndarray, np.ndarray]
        (時刻, 値) のタプル。比較する 2 つの時系列。

    fs : float
        共通グリッドのサンプリング周波数 [Hz]。

    prefix : str
        特徴量名の接頭辞。ペアの種類を示す。

    cfg : Config
        設定オブジェクト。

    Returns
    -------
    dict[str, Any]
        すべての二変量特徴量を格納した辞書。
        QC 指標も {prefix}__qc_* の形式で含まれる。

    Notes
    -----
    - fs に応じて最小オーバーラップを切り替える：
        fs >= 8   → min_overlap_kin_sec（運動学）
        fs <  8   → min_overlap_physio_sec（生理）
    - 時間整列に失敗した場合は QC のみ返す。
    - 有効区間が短すぎる場合も QC のみ返す。
    - 断面統計（bivariate, MI）は有効ペア全体を使用。
    - 時間解析（lag, DTW, rolling, freq, granger, event, CRQA）は
      最長連続区間のみを使用（非連続区間を跨がない）。
    - 解析ポリシーは QC に記録される：
        "cross-sectional=all-valid; temporal=longest-contiguous"
    """
    min_overlap = cfg.min_overlap_kin_sec if fs >= 8 else cfg.min_overlap_physio_sec
    t, x, y, qc = align_pair(a, b, fs, cfg.max_interp_gap_sec, min_overlap)
    f: dict[str, Any] = {}
    add_qc(f, prefix, qc)
    f[f"{prefix}__qc_alignment_mode"] = "phase-relative-common-overlap"
    f[f"{prefix}__qc_analysis_policy"] = (
        "cross-sectional=all-valid; temporal=longest-contiguous"
    )
    if len(t) == 0:
        return f
    valid = x[np.isfinite(x) & np.isfinite(y)]
    tt, xx, yy = pair_analysis_arrays(t, x, y, max(8, int(fs * 4)))
    if len(xx) < max(8, int(fs * min_overlap)):
        return f
    f.update(bivariate_features(valid, y[np.isfinite(x) & np.isfinite(y)], prefix))
    f.update(lag_correlation_features(xx, yy, fs, cfg.max_lag_sec, prefix))
    f.update(dtw_features(xx, yy, prefix, cfg.dtw_max_len))
    f.update(rolling_dynamics(xx, yy, fs, 10.0 if fs <= cfg.physio_fs else 5.0, prefix))
    f.update(frequency_phase_features(xx, yy, fs, prefix))
    f.update(
        mutual_information_features(
            valid, y[np.isfinite(x) & np.isfinite(y)], prefix, cfg.mi_bins
        )
    )
    f.update(granger_features(xx, yy, cfg.granger_lag, prefix))
    f.update(joint_state_event_features(xx, yy, tt, fs, prefix, cfg))
    f.update(crqa_features(xx, yy, prefix, cfg.crqa_max_len))
    return f


def audio_normalize(x: np.ndarray) -> np.ndarray:
    """
    音声エネルギーエンベロープを正規化する関数。

    処理：
      1. 負値を 0 にクリップ
      2. log1p で対数圧縮（0 付近の値を安定化）
      3. ロバスト z スコアで標準化

    Parameters
    ----------
    x : np.ndarray
        音声エネルギーエンベロープ。

    Returns
    -------
    np.ndarray
        正規化された音声特徴量。

    Notes
    -----
    - log1p(x) = log(1 + x) は x=0 で 0 を返し、負値でも安全。
    - ロバスト z スコアにより外れ値に強い標準化を行う。
    - 音声信号は非負（エネルギー）なので、負値クリップは安全。
    """
    x = finite_array(x)
    return robust_z(np.log1p(np.maximum(x, 0)))


def cross_axis_features(
    dog_axes: dict[str, tuple[np.ndarray, np.ndarray]],
    human_axes: dict[str, tuple[np.ndarray, np.ndarray]],
    fs: float,
    prefix_root: str,
    cfg: Config,
) -> dict[str, float]:
    """
    犬とヒトの各軸（x, y, z）間のクロス軸解析を実行する関数。

    犬の x/y/z とヒトの x/y/z の全組み合わせ（9 ペア）に対して
    compute_pair を実行し、軸間の関係を特徴量化する。

    Parameters
    ----------
    dog_axes : dict[str, tuple[np.ndarray, np.ndarray]]
        犬の軸別時系列。キーは "x", "y", "z"。

    human_axes : dict[str, tuple[np.ndarray, np.ndarray]]
        ヒトの軸別時系列。

    fs : float
        サンプリング周波数 [Hz]。

    prefix_root : str
        特徴量名の接頭辞のルート。

    cfg : Config
        設定。

    Returns
    -------
    dict[str, float]
        クロス軸特徴量を格納した辞書。
        キーは "{prefix_root}_{ad}__{ah}__..." の形式。

    Notes
    -----
    - 9 通りの組み合わせ（3 × 3）をすべて試す。
    - 片方に存在しない軸はスキップ。
    - 各ペアに対して compute_pair を実行するため、
      非常に多くの特徴量が生成される。
    - 用途：異なるデバイスの軸対応を検証する。
    """
    out = {}
    for ad in "xyz":
        for ah in "xyz":
            if ad in dog_axes and ah in human_axes:
                out.update(
                    compute_pair(
                        dog_axes[ad],
                        human_axes[ah],
                        fs,
                        f"{prefix_root}_{ad}__{ah}",
                        cfg,
                    )
                )
    return out


def extract_phase(phase_dir: Path, cfg: Config) -> dict[str, Any]:
    """
    1 つのフェーズ（PHASE1/2/3）のすべてのモダリティを読み込み、
    クロスモーダル特徴量を抽出する統合関数。

    処理の流れ：
      1. 各モダリティの読み込み
         - Empatica（ヒト生理）
         - Movella（犬運動）
         - EDF（犬生理）
         - 3D 姿勢（犬: FMPose3D / ヒト: RTMW3D, track_id ごと）
         - 音声
      2. QC メタ情報の収集
      3. ペアワイズ解析（主要モダリティ間）
      4. クロス軸解析（加速度）
      5. 音声 × 運動・生理
      6. 音声 × 音声
      7. 多変量解析

    Parameters
    ----------
    phase_dir : Path
        フェーズのディレクトリ。

    cfg : Config
        設定オブジェクト。

    Returns
    -------
    dict[str, Any]
        すべてのクロスモーダル特徴量を格納した辞書。
        主なカテゴリ：
          - QC メタ情報（qc_available_*, qc_source_files など）
          - 整列メタ情報（*__align_*）
          - ペアワイズ特徴量（crossmodal_*）
          - クロス軸特徴量（crossaxis_*）
          - 音声間特徴量（audio_audio_*）
          - 多変量特徴量（multivariate_kinematics__*）

    Notes
    -----
    - 各モダリティは独立に読み込まれ、存在しないものはスキップ。
    - すべてのペアに QC が付与される。
    - デバイスクロックは外部同期されていないため、
      位相相対（phase-relative）のアライメントである。
    - 整列メタ情報（R 行列・重力ベクトルなど）も特徴量として記録。
    """
    emp = load_empatica_signals(phase_dir)
    mov = load_movella_signals(phase_dir, cfg)
    edf = load_dog_edf_signals(phase_dir)
    dog_pose3d = load_dog_pose_3d_signals(phase_dir, cfg)
    human_pose3d = load_human_pose_3d_signals(phase_dir, cfg)
    audio = load_audio_signals(phase_dir, cfg)
    source_files = []
    source_files += [
        p.name for p in sorted([*phase_dir.glob("*.avro"), *phase_dir.glob("*.AVRO")])
    ]
    source_files += (
        ["movella_dot.csv"] if (phase_dir / "movella_dot.csv").exists() else []
    )
    source_files += [
        p.name for p in sorted([*phase_dir.glob("*.edf"), *phase_dir.glob("*.EDF")])
    ]
    source_files += [
        p.name for p in sorted([*phase_dir.glob("*.wav"), *phase_dir.glob("*.WAV")])
    ]
    source_files += (
        [p.name for p in sorted((phase_dir / "output").glob("*.json"))]
        if (phase_dir / "output").exists()
        else []
    )

    align_meta = {}
    for src_name, src_dict in [("edf", edf), ("emp", emp), ("mov", mov)]:
        prefixes = {
            "edf": "edf_acc__align_",
            "emp": "emp_acc__align_",
            "mov": "movella__align_",
        }
        prefix = prefixes[src_name]
        for k, v in src_dict.items():
            if k.startswith(prefix):
                if isinstance(v, tuple) and len(v) == 2:
                    align_meta[f"{k}"] = v[1][0] if len(v[1]) > 0 else np.nan
                elif isinstance(v, (int, float, str)):
                    align_meta[f"{k}"] = v

    dog_pose3d_signals = dog_pose3d.get("signals", {})
    human_pose3d_tracks = sorted(human_pose3d.get("tracks", {}).keys(), key=str)
    f: dict[str, Any] = {
        "qc_available_empatica": int(bool(emp)),
        "qc_available_movella": int(bool(mov)),
        "qc_available_dog_edf": int(bool(edf)),
        "qc_available_dog_pose": int(bool(dog_pose3d_signals)),
        "qc_available_human_pose": int(bool(human_pose3d_tracks)),
        "qc_human_pose3d_tracks": json.dumps(human_pose3d_tracks),
        **{f"qc_human_pose3d_{k}": v for k, v in human_pose3d.get("participant_qc", coverage_summary(None)).items()},
        **{f"qc_pose3d_{k}": v for k, v in selection_qc(_selected_camera(phase_dir)).items()},
        "qc_pose3d_source_dog": dog_pose3d.get("source", ""),
        "qc_pose3d_source_human": human_pose3d.get("source", ""),
        "qc_audio_channel_count": int(len(audio)),
        "qc_audio_channel_names": json.dumps(sorted(audio.keys()), ensure_ascii=False),
        "qc_source_files": json.dumps(sorted(set(source_files)), ensure_ascii=False),
        "qc_alignment_reference": "phase-relative",
        "qc_alignment_warning": "Independent device clocks are not externally synchronized by this extractor.",
    }
    f.update(align_meta)
    if "motion" in dog_pose3d_signals:
        for sig_name, sig in dog_pose3d_signals.items():
            f.update(_scalar_summary(f"dog_pose3d__{sig_name}", sig[1]))
        f["dog_pose3d__frames_observed"] = int(dog_pose3d.get("observed_frames", 0))
        f["dog_pose3d__coverage_ratio"] = float(
            dog_pose3d.get("observed_frames", 0)
        ) / max(int(dog_pose3d.get("n_frames", 1)), 1)
    for tid in human_pose3d_tracks:
        hsig = human_pose3d["tracks"][tid]
        p = f"human_pose3d_{_human_pose_label(tid)}"
        f.update(_scalar_summary(f"{p}__motion", hsig["motion"][1]))
        f.update(_scalar_summary(f"{p}__head_height", hsig["head_height"][1]))
        f.update(_scalar_summary(f"{p}__hand_height", hsig["hand_height"][1]))
        f.update(_scalar_summary(f"{p}__hand_reach", hsig["hand_reach"][1]))
        f[f"{p}__frames_observed"] = int(hsig["observed_frames"])
        f[f"{p}__coverage_ratio"] = float(hsig["coverage_ratio"])
    pairs = [
        (
            "crossmodal_movella_acc__empatica_acc",
            mov.get("acc_mag"),
            emp.get("acc_mag"),
            cfg.kinematic_fs,
        ),
        (
            "crossmodal_edf_acc__empatica_acc",
            edf.get("acc_mag"),
            emp.get("acc_mag"),
            cfg.kinematic_fs,
        ),
        ("crossmodal_dog_hr__human_hr", edf.get("hr"), emp.get("hr"), cfg.physio_fs),
        ("crossmodal_dog_hr__human_eda", edf.get("hr"), emp.get("eda"), cfg.physio_fs),
        (
            "crossmodal_dog_hr__human_temp",
            edf.get("hr"),
            emp.get("temp"),
            cfg.physio_fs,
        ),
    ]
    for p, a, b, fs in pairs:
        if a is not None and b is not None:
            f.update(compute_pair(a, b, fs, p, cfg))

    if "motion" in dog_pose3d_signals:
        dog_kin_keys = [
            k
            for k in (
                "motion",
                "motion_head_speed",
                "motion_front_speed",
                "motion_back_speed",
                "motion_tail_speed",
                "motion_paws_speed",
            )
            if k in dog_pose3d_signals
        ]
        for tid in human_pose3d_tracks:
            if "motion" in human_pose3d["tracks"][tid]:
                hsig = human_pose3d["tracks"][tid]["motion"]
                for dk in dog_kin_keys:
                    f.update(
                        compute_pair(
                            dog_pose3d_signals[dk],
                            hsig,
                            cfg.kinematic_fs,
                            f"crossmodal_dog_pose3d_{dk}__human_pose3d_{_human_pose_label(tid)}",
                            cfg,
                        )
                    )

    d_axes = {k: mov[f"acc_{k}"] for k in "xyz" if f"acc_{k}" in mov}
    h_axes = {k: emp[f"acc_{k}"] for k in "xyz" if f"acc_{k}" in emp}
    if d_axes and h_axes:
        f.update(
            cross_axis_features(
                d_axes,
                h_axes,
                cfg.kinematic_fs,
                "crossaxis_movella_acc__empatica_acc",
                cfg,
            )
        )

    if mov.get("acc_mag") is not None and emp.get("hr") is not None:
        f.update(
            compute_pair(
                mov["acc_mag"],
                emp["hr"],
                cfg.physio_fs,
                "crossmodal_dog_motion__human_hr",
                cfg,
            )
        )
    if emp.get("acc_mag") is not None and edf.get("hr") is not None:
        f.update(
            compute_pair(
                emp["acc_mag"],
                edf["hr"],
                cfg.physio_fs,
                "crossmodal_human_motion__dog_hr",
                cfg,
            )
        )

    audio_order = sorted(audio)
    for akey in audio_order:
        kin_targets = [
            ("dog_motion", mov.get("acc_mag")),
            ("human_motion", emp.get("acc_mag")),
        ]
        if "motion" in dog_pose3d_signals:
            kin_targets.append(("dog_pose3d_motion", dog_pose3d_signals["motion"]))
        for tid in human_pose3d_tracks:
            kin_targets.append(
                (f"human_pose3d_{_human_pose_label(tid)}_motion", human_pose3d["tracks"][tid]["motion"])
            )
        for target_key, target in kin_targets:
            if target is not None:
                f.update(
                    compute_pair(
                        audio[akey],
                        target,
                        cfg.kinematic_fs,
                        f"crossmodal_{akey}__{target_key}",
                        cfg,
                    )
                )
        for target_key, target in (
            ("dog_hr", edf.get("hr")),
            ("human_hr", emp.get("hr")),
            ("human_eda", emp.get("eda")),
        ):
            if target is not None:
                f.update(
                    compute_pair(
                        audio[akey],
                        target,
                        cfg.physio_fs,
                        f"crossmodal_{akey}__{target_key}",
                        cfg,
                    )
                )

    for i in range(len(audio_order)):
        for j in range(i + 1, len(audio_order)):
            a1, a2 = audio_order[i], audio_order[j]
            t, x, y, qc = align_pair(
                audio[a1],
                audio[a2],
                cfg.kinematic_fs,
                cfg.max_interp_gap_sec,
                cfg.min_overlap_kin_sec,
            )
            tt, xx, yy = pair_analysis_arrays(
                t, x, y, int(cfg.kinematic_fs * cfg.min_overlap_kin_sec)
            )
            if len(xx) < int(cfg.kinematic_fs * cfg.min_overlap_kin_sec):
                continue
            p = f"audio_audio_{a1}__{a2}"
            ff = {}
            add_qc(ff, p, qc)
            ff.update(bivariate_features(audio_normalize(xx), audio_normalize(yy), p))
            ff.update(
                lag_correlation_features(
                    audio_normalize(xx),
                    audio_normalize(yy),
                    cfg.kinematic_fs,
                    cfg.max_lag_sec,
                    p,
                )
            )
            ff.update(
                frequency_phase_features(
                    audio_normalize(xx), audio_normalize(yy), cfg.kinematic_fs, p
                )
            )
            f.update(ff)

    dog_mv = [mov[k] for k in ("acc_mag", "gyr_mag") if k in mov] + (
        [dog_pose3d_signals["motion"]] if "motion" in dog_pose3d_signals else []
    )
    human_mv = ([emp["acc_mag"]] if "acc_mag" in emp else []) + [
        human_pose3d["tracks"][tid]["motion"]
        for tid in human_pose3d_tracks
        if "motion" in human_pose3d["tracks"][tid]
    ]
    if dog_mv and human_mv:
        start = max(s[0][0] for s in dog_mv + human_mv)
        end = min(s[0][-1] for s in dog_mv + human_mv)
        if end - start >= cfg.min_overlap_kin_sec:
            grid = np.arange(start, end + 0.5 / cfg.kinematic_fs, 1 / cfg.kinematic_fs)
            dvals = []
            hvals = []
            for s in dog_mv:
                dvals.append(interpolate_on_grid(*s, grid, cfg.max_interp_gap_sec)[0])
            for s in human_mv:
                hvals.append(interpolate_on_grid(*s, grid, cfg.max_interp_gap_sec)[0])
            A = np.column_stack(dvals)
            B = np.column_stack(hvals)
            valid = np.all(np.isfinite(A), 1) & np.all(np.isfinite(B), 1)
            segs = contiguous_segments(valid)
            if segs:
                s, e = max(segs, key=lambda z: z[1] - z[0])
                if e - s >= 50:
                    f.update(
                        multivariate_features(
                            [v[s:e] for v in dvals],
                            [v[s:e] for v in hvals],
                            "multivariate_kinematics",
                        )
                    )
                    f["multivariate_kinematics__qc_valid_n"] = int(e - s)
                    f["multivariate_kinematics__qc_overlap_sec"] = float(
                        (e - s) / cfg.kinematic_fs
                    )
    return f


def process_dataset(
    root: Optional[Path | str] = None,
    output: Optional[Path | str] = None,
    excel: Optional[Path | str] = None,
    session_filter: Optional[str] = None,
    phase_filter: Optional[str] = None,
) -> pd.DataFrame:
    """
    データセット全体を処理し、クロスモーダル特徴量を抽出して Excel に保存する関数。

    この関数はモジュール全体のエントリーポイントであり、以下を実行する：
      1. ルート・出力・SESSION.xlsx のパスを解決
      2. SESSION.xlsx から評価結果を読み込み
      3. セッション × フェーズのタスクを列挙
      4. 各タスクで extract_phase を実行
      5. 結果を DataFrame に集約
      6. 3 シート構成の Excel（crossmodal / QC / Metadata）に保存

    Parameters
    ----------
    root : Optional[Path | str], default None
    CRONOS データのルートディレクトリ。
    None の場合は detect_cronos_root() で自動検出。

    output : Optional[Path | str], default None
    出力ディレクトリ。
    None の場合は detect_output_dir() で自動検出。

    excel : Optional[Path | str], default None
    SESSION.xlsx のパス。
    None の場合は detect_session_excel() で自動検出。

    session_filter : Optional[str], default None
    セッション名のフィルタ（部分一致、大文字小文字無視）。
    None の場合はすべてのセッションを処理。

    phase_filter : Optional[str], default None
    フェーズ名のフィルタ（完全一致）。
    None の場合はすべてのフェーズを処理。

    Returns
    -------
    pd.DataFrame
    各セッション × フェーズの特徴量を 1 行とする DataFrame。
    メタ列（session, phase, result, status, config_json, config_hash）と
    数千〜数万の特徴量列を含む。

    出力ファイル
    ------------
    {output}/crossmodal.xlsx
    - シート "crossmodal" : 全特徴量
    - シート "QC"        : QC 指標のみ
    - シート "Metadata"  : config_json, config_hash, alignment_mode など

    Notes
    -----
    - 出力は crossmodal.xlsx の 1 ファイルのみ。
      特徴量本体、QC、再現性情報を同一ブック内の別シートへ保存する。
    - 各タスクで例外が発生した場合、status に "error:..." を記録して継続。
    - 特徴量が空の場合は status に "warning:no_features" を記録。
    - DataFrame は session → phase_order でソートされる。
    - config_json と config_hash は各タスクで記録され、再現性を保証する。
    """
    cfg = CFG
    root = Path(root) if root else detect_cronos_root()
    output = Path(output) if output else detect_output_dir()
    excel = Path(excel) if excel else detect_session_excel()
    global PERSON_SWITCH_EXCEL
    PERSON_SWITCH_EXCEL = excel
    output.mkdir(parents=True, exist_ok=True)
    results = load_session_results(excel)
    sessions = sorted([d for d in root.glob("S*") if d.is_dir()])
    if session_filter:
        sessions = [d for d in sessions if session_filter.lower() in d.name.lower()]
    phases = [phase_filter] if phase_filter else list(PHASES)
    tasks = [
        (s.name, ph, s / ph) for s in sessions for ph in phases if (s / ph).is_dir()
    ]
    print(f"[CROSSMODAL] root={root}")
    print(f"[CROSSMODAL] tasks={len(tasks)}")
    rows = []
    for i, (sid, ph, pdir) in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] {sid} | {ph}")
        row = {
            "session": sid,
            "phase": ph,
            "result": results.get((sid, ph), np.nan),
            "status": "success",
            "config_json": config_json(cfg),
            "config_hash": config_hash(cfg),
        }
        try:
            feat = extract_phase(pdir, cfg)
            row.update(feat)
            if not feat:
                row["status"] = "warning:no_features"
        except Exception as exc:
            row["status"] = f"error:{type(exc).__name__}:{exc}"
            print(f"[ERROR] {sid}/{ph}: {exc}")
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    order = {p: i for i, p in enumerate(PHASES)}
    df["_phase_order"] = df["phase"].map(order).fillna(999)
    df = (
        df.sort_values(["session", "_phase_order"], kind="stable")
        .drop(columns="_phase_order")
        .reset_index(drop=True)
    )
    df = drop_time_features(df)
    xlsx = output / "crossmodal.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="crossmodal")
        qc_cols = [c for c in df.columns if c.startswith("qc_") or "__qc_" in c]
        base = [
            c for c in ("session", "phase", "status", "config_hash") if c in df.columns
        ]
        df[base + qc_cols].to_excel(writer, index=False, sheet_name="QC")
        pd.DataFrame(
            {
                "key": [
                    "config_json",
                    "config_hash",
                    "alignment_mode",
                    "alignment_note",
                ],
                "value": [
                    config_json(cfg),
                    config_hash(cfg),
                    "phase-relative-common-overlap",
                    "Independent device clocks are not externally synchronized by this extractor.",
                ],
            }
        ).to_excel(writer, index=False, sheet_name="Metadata")

    errors = int(df["status"].astype(str).str.startswith("error").sum())
    warnings = int(df["status"].astype(str).str.startswith("warning").sum())
    print(
        f"[COMPLETE] rows={len(df)} cols={len(df.columns)} "
        f"errors={errors} warnings={warnings}"
    )
    print(f"[SAVED] {xlsx}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CRONOS research-grade Human-Dog cross-modal feature extractor"
    )
    parser.add_argument("--root", default=None)
    parser.add_argument("--excel", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--session", default=None)
    parser.add_argument("--phase", default=None, choices=PHASES)
    args = parser.parse_args()
    process_dataset(args.root, args.output, args.excel, args.session, args.phase)


if __name__ == "__main__":
    main()
