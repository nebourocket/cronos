"""
Movella DOT (IMU) 特徴量抽出スクリプト
============================================================

目的
------------------------------------------------------------
CRONOS_SESSION/{Sxxx}/{PHASE1|PHASE2|PHASE3}/movella_dot.csv
から Movella DOT の特徴量を抽出し、

    SESSION.xlsx
        ↓
    SESSION_ID + PHASE + RESULT
        ↓
    Movella IMU features
        ↓
    output/movella_dot.xlsx

として出力する。

主な特徴量
------------------------------------------------------------
[Acceleration]
- X / Y / Z
- Magnitude
- Horizontal
- Vertical
- Mean / STD / Min / Max / Range
- Median / RMS
- Q05 / Q25 / Q75 / Q95
- IQR / MAD
- Skewness / Kurtosis
- SMA
- Crest Factor
- Acceleration impulse
- Zero crossing rate

[Jerk]
- Jerk X / Y / Z
- Jerk magnitude

[Orientation]
- Quaternion W / X / Y / Z
- Quaternion norm quality
- Yaw / Pitch / Roll
- Euler angle statistics

[Rotation]
- Relative rotation
- Angular velocity X / Y / Z
- Angular velocity magnitude
- Angular jerk
- Total angular displacement

[3D motion structure]
- PCA EVR
- PCA eigenvalues
- Anisotropy
- Cross-axis correlation

[Frequency]
- Dominant frequency
- Spectral entropy
- Spectral centroid
- Spectral bandwidth
- Peak power ratio
- Band power

[Temporal]
- Peak count
- Peak rate
- Peak prominence
- Peak distance
- Peak width
- Activity ratio
- Stationary ratio
- Activity bout count
- Activity/rest duration
- Window variability
- Autocorrelation period

[Complexity]
- Sample entropy

[Quality]
- NaN ratio
- Timestamp quality
- Quaternion norm quality
- Status bit mask
- Accelerometer/Gyroscope/Magnetometer clipping

重要な設計
------------------------------------------------------------
Movella DOT公式マニュアルでは、

    SampleTimeFine:
        1 MHz clock
        1 tick = 1 microsecond

とされる。

一方で、実データでは SampleTimeFine の差分が
公式60 Hzの16,667 tickと一致しないケースがあるため、

    1. SampleTimeFineからの実測rate
    2. MetaのOutputRate

を別々に評価する。

本コードでは、
「timestampがOutputRateと十分一致している場合」
だけ timestamp-derived rate を時系列解析に採用する。

一致しない場合は、
OutputRateを解析rateとして採用し、

    movella__timebase_warning

を1にする。

これにより、
SampleTimeFineの異常値によって
JerkやAngular velocityが数十倍・数百倍になる事故を防ぐ。
"""

from __future__ import annotations

from io import StringIO
from pathlib import Path
import os
import re

import numpy as np
import pandas as pd
from time_features import drop_time_features  # 試行時間に関係する列は出力しない（2026-10-10）
from scipy import signal as scipy_signal
from scipy.spatial.transform import Rotation as R


# ============================================================
# Configuration
# ============================================================

PHASES = [
    "PHASE1",
    "PHASE2",
    "PHASE3",
]

# ------------------------------------------------------------
# SampleTimeFine
# ------------------------------------------------------------

# Movella DOT official specification:
# 1 MHz clock = 1 microsecond / tick.
SAMPLE_TIME_FINE_TICK_SEC = 1.0e-6

# Timestamp-derived rate and metadata OutputRate are considered
# consistent if the relative difference is within this tolerance.
SAMPLE_RATE_TOLERANCE = 0.05  # 5%

# ------------------------------------------------------------
# Minimum sample counts
# ------------------------------------------------------------

MIN_SAMPLES_FOR_STATS = 4
MIN_SAMPLES_FOR_SHAPE_STATS = 20
MIN_SAMPLES_FOR_SPECTRAL = 120
MIN_SAMPLES_FOR_SAMPLE_ENTROPY = 200

# ------------------------------------------------------------
# Activity detection
# ------------------------------------------------------------

ACTIVITY_THRESHOLD_ON_M_S2 = 0.5
ACTIVITY_THRESHOLD_OFF_M_S2 = 0.4

# ------------------------------------------------------------
# Peak detection
# ------------------------------------------------------------

PEAK_MIN_SAMPLES = 60
PEAK_MIN_DISTANCE_SEC = 0.05
PEAK_PROMINENCE_ABS_M_S2 = 0.1

# ------------------------------------------------------------
# Window analysis
# ------------------------------------------------------------

WINDOW_SEC = 2.0
MIN_WINDOWS = 3

# ------------------------------------------------------------
# Numerical safety
# ------------------------------------------------------------

MIN_DT_SEC = 1.0e-7
QUAT_NORM_TOLERANCE = 0.05

# ------------------------------------------------------------
# Timestamp wrap
# ------------------------------------------------------------

UINT32_MODULO = 2**32
WRAP_THRESHOLD_TICK = 2**31

# ------------------------------------------------------------
# Status bit definitions
# ------------------------------------------------------------

STATUS_BIT_ACC_CLIP_X = 1 << 0
STATUS_BIT_ACC_CLIP_Y = 1 << 1
STATUS_BIT_ACC_CLIP_Z = 1 << 2

STATUS_BIT_GYRO_CLIP_X = 1 << 3
STATUS_BIT_GYRO_CLIP_Y = 1 << 4
STATUS_BIT_GYRO_CLIP_Z = 1 << 5

STATUS_BIT_MAG_CLIP_X = 1 << 6
STATUS_BIT_MAG_CLIP_Y = 1 << 7
STATUS_BIT_MAG_CLIP_Z = 1 << 8


# ============================================================
# Paths
# ============================================================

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

OUTPUT_DIR = Path(
    r"C:/knowledge/dev/cronos/data/output"
)
# スクリプトの置き場所の data/output を先に見る (worktree から動かしても main に書かない。#681)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "output"


# ============================================================
# Path detection
# ============================================================

def detect_cronos_root() -> Path:
    """
    CRONOS_SESSION のルートを自動検出する。
    """

    env_root = os.environ.get(
        "CRONOS_SESSION_ROOT"
    )

    if env_root:
        path = Path(env_root)

        print(
            f"[PATH] Using CRONOS_SESSION_ROOT: {path}"
        )

        return path

    for candidate in CRONOS_ROOT_CANDIDATES:

        if candidate.exists():

            print(
                f"[PATH] Detected CRONOS root: {candidate}"
            )

            return candidate

    print(
        "[PATH WARNING] "
        "No CRONOS root found. "
        f"Using default: {CRONOS_ROOT_CANDIDATES[0]}"
    )

    return CRONOS_ROOT_CANDIDATES[0]


def detect_session_excel() -> Path:
    """
    SESSION.xlsx を自動検出する。
    """

    env_excel = os.environ.get(
        "CRONOS_SESSION_EXCEL"
    )

    if env_excel:
        path = Path(env_excel)

        print(
            f"[PATH] Using CRONOS_SESSION_EXCEL: {path}"
        )

        return path

    for candidate in SESSION_EXCEL_CANDIDATES:

        if candidate.exists():

            print(
                f"[PATH] Detected SESSION.xlsx: {candidate}"
            )

            return candidate

    print(
        "[PATH WARNING] "
        "No SESSION.xlsx found. "
        f"Using default: {SESSION_EXCEL_CANDIDATES[0]}"
    )

    return SESSION_EXCEL_CANDIDATES[0]


# ============================================================
# SESSION.xlsx
# ============================================================

def load_session_results(
    excel_path: Path,
) -> dict:
    """
    SESSION.xlsxから

        (SESSION_ID, phase) -> result

    を生成する。
    """

    excel_path = Path(excel_path)

    if not excel_path.exists():

        raise FileNotFoundError(
            f"SESSION Excel not found: {excel_path}"
        )

    df = pd.read_excel(
        excel_path
    )

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    required_columns = [
        "SESSION_ID",
        "FOLDER_PATH",
        "RESULT",
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"SESSION.xlsx に {column} 列がありません。\n"
                f"Columns: {list(df.columns)}"
            )

    df["SESSION_ID"] = (
        df["SESSION_ID"]
        .astype(str)
        .str.strip()
    )

    def extract_phase(
        folder_path,
    ):

        if pd.isna(folder_path):
            return None

        parts = (
            str(folder_path)
            .replace("\\", "/")
            .split("/")
        )

        for phase in PHASES:

            if phase in parts:
                return phase

        return None

    df["phase"] = (
        df["FOLDER_PATH"]
        .apply(extract_phase)
    )

    def convert_result(
        value,
    ):

        if pd.isna(value):
            return np.nan

        if isinstance(
            value,
            bool,
        ):
            return int(value)

        if isinstance(
            value,
            (
                int,
                float,
                np.integer,
                np.floating,
            ),
        ):

            if value == 0:
                return 0

            if value == 1:
                return 1

            return np.nan

        text = (
            str(value)
            .strip()
            .lower()
        )

        if text in {
            "true",
            "1",
            "1.0",
            "yes",
            "y",
        }:

            return 1

        if text in {
            "false",
            "0",
            "0.0",
            "no",
            "n",
        }:

            return 0

        return np.nan

    df["result"] = (
        df["RESULT"]
        .apply(convert_result)
    )

    df = df[
        df["phase"].isin(PHASES)
    ].copy()

    duplicates = df[
        df.duplicated(
            subset=[
                "SESSION_ID",
                "phase",
            ],
            keep=False,
        )
    ]

    if not duplicates.empty:

        print()
        print(
            "[SESSION WARNING] "
            "SESSION_ID + phase が重複しています。"
        )

        print(
            duplicates[
                [
                    "SESSION_ID",
                    "phase",
                    "RESULT",
                    "FOLDER_PATH",
                ]
            ]
        )

    result_map = {}

    for _, row in df.iterrows():

        result_map[
            (
                row["SESSION_ID"],
                row["phase"],
            )
        ] = row["result"]

    print(
        f"[SESSION] Loaded mappings: "
        f"{len(result_map)}"
    )

    return result_map


# ============================================================
# File discovery
# ============================================================

def find_movella_files(
    root: Path,
) -> list[dict]:
    """
    全Session / PHASEから
    movella_dot.csv を探索する。
    """

    root = Path(root)

    results = []

    for session_dir in sorted(
        root.glob("S*")
    ):

        if not session_dir.is_dir():
            continue

        for phase in PHASES:

            csv_path = (
                session_dir
                / phase
                / "movella_dot.csv"
            )

            if not csv_path.exists():
                continue

            results.append(
                {
                    "session": session_dir.name,
                    "phase": phase,
                    "path": csv_path,
                }
            )

    return results


# ============================================================
# CSV parser
# ============================================================

_META_PATTERN = re.compile(
    r"([A-Za-z][A-Za-z0-9 _]*?)\s*:\s*([^,]+?)"
    r"(?=,\s*[A-Za-z][A-Za-z0-9 _]*?\s*:|$)"
)


def parse_movella_header(
    meta_line: str,
) -> dict:
    """
    1行目のMovella metadataをdict化する。
    """

    cleaned = (
        meta_line
        .lstrip("\ufeff")
        .strip()
    )

    metadata = {}

    for match in _META_PATTERN.finditer(
        cleaned
    ):

        key = match.group(1).strip()
        value = match.group(2).strip()

        metadata[key] = value

    return metadata


def load_movella_csv(
    csv_path: Path,
):
    """
    Movella DOT CSVをロードする。

    実ファイルの2行目をヘッダとして使うため、
    将来的な列追加にも対応しやすい。
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():

        raise FileNotFoundError(
            f"movella_dot.csv not found: {csv_path}"
        )

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
    ) as reader:

        meta_line = (
            reader.readline()
            .strip()
        )

        if not meta_line:

            raise ValueError(
                f"Metadata line is empty: {csv_path}"
            )

        metadata = parse_movella_header(
            meta_line
        )

        header_line = (
            reader.readline()
            .strip()
        )

        if not header_line:

            raise ValueError(
                f"CSV header is empty: {csv_path}"
            )

        header = [
            str(column).strip()
            for column in header_line.split(",")
        ]

        body = reader.read()

    df = pd.read_csv(
        StringIO(body),
        header=None,
        names=header,
    )

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    return df, metadata


# ============================================================
# Numeric utilities
# ============================================================

def safe_float(
    values: np.ndarray,
) -> np.ndarray:
    """
    NaN / inf を除外して1次元float arrayを返す。
    """

    values = np.asarray(
        values,
        dtype=np.float64,
    ).ravel()

    return values[
        np.isfinite(values)
    ]


def nan_ratio(
    values: np.ndarray,
) -> float:
    """
    NaN / inf の割合。
    """

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if values.size == 0:
        return np.nan

    return float(
        np.mean(
            ~np.isfinite(values)
        )
    )


# ============================================================
# Statistics
# ============================================================

def add_statistics(
    features: dict,
    prefix: str,
    values: np.ndarray,
    include_shape: bool = True,
):
    """
    基本統計量をfeaturesへ追加する。

    mean
    std
    min
    max
    range
    median
    rms
    q05
    q25
    q75
    q95
    iqr
    mad
    skew
    kurtosis
    """

    valid = safe_float(
        values
    )

    base_names = [
        "mean",
        "std",
        "min",
        "max",
        "range",
        "median",
        "rms",
        "q05",
        "q25",
        "q75",
        "q95",
        "iqr",
        "mad",
    ]

    if (
        len(valid)
        < MIN_SAMPLES_FOR_STATS
    ):

        for name in base_names:

            features[
                f"{prefix}__{name}"
            ] = np.nan

        if include_shape:

            features[
                f"{prefix}__skew"
            ] = np.nan

            features[
                f"{prefix}__kurtosis"
            ] = np.nan

        return

    q05, q25, q75, q95 = (
        np.percentile(
            valid,
            [
                5,
                25,
                75,
                95,
            ],
        )
    )

    median = float(
        np.median(valid)
    )

    mad = float(
        np.median(
            np.abs(
                valid - median
            )
        )
    )

    statistics = {

        "mean": float(
            np.mean(valid)
        ),

        "std": float(
            np.std(valid)
        ),

        "min": float(
            np.min(valid)
        ),

        "max": float(
            np.max(valid)
        ),

        "range": float(
            np.max(valid)
            - np.min(valid)
        ),

        "median": median,

        "rms": float(
            np.sqrt(
                np.mean(
                    valid ** 2
                )
            )
        ),

        "q05": float(q05),

        "q25": float(q25),

        "q75": float(q75),

        "q95": float(q95),

        "iqr": float(
            q75 - q25
        ),

        "mad": mad,
    }

    if include_shape:

        if (
            len(valid)
            >= MIN_SAMPLES_FOR_SHAPE_STATS
        ):

            series = pd.Series(
                valid
            )

            statistics[
                "skew"
            ] = float(
                series.skew()
            )

            statistics[
                "kurtosis"
            ] = float(
                series.kurt()
            )

        else:

            statistics[
                "skew"
            ] = np.nan

            statistics[
                "kurtosis"
            ] = np.nan

    for name, value in statistics.items():

        features[
            f"{prefix}__{name}"
        ] = value


# ============================================================
# SMA
# ============================================================

def sma_normalized(
    acceleration: np.ndarray,
) -> float:
    """
    Duration-independent SMA.

    SMA =
        mean(
            |ax| + |ay| + |az|
        )
    """

    acceleration = np.asarray(
        acceleration,
        dtype=np.float64,
    )

    valid = acceleration[
        np.all(
            np.isfinite(
                acceleration
            ),
            axis=1,
        )
    ]

    if len(valid) == 0:
        return np.nan

    magnitude_sum = np.sum(
        np.abs(valid),
        axis=1,
    )

    return float(
        np.mean(
            magnitude_sum
        )
    )


# ============================================================
# Crest factor
# ============================================================

def crest_factor(
    values: np.ndarray,
) -> float:

    valid = safe_float(
        values
    )

    if (
        len(valid)
        < MIN_SAMPLES_FOR_STATS
    ):
        return np.nan

    rms = float(
        np.sqrt(
            np.mean(
                valid ** 2
            )
        )
    )

    if rms <= 0:
        return np.nan

    return float(
        np.max(
            np.abs(valid)
        ) / rms
    )


# ============================================================
# Zero crossing
# ============================================================

def zero_crossing_rate(
    values: np.ndarray,
) -> float:

    valid = safe_float(
        values
    )

    if len(valid) < 2:
        return np.nan

    signs = np.sign(
        valid
    )

    nonzero = signs[
        signs != 0
    ]

    if len(nonzero) < 2:
        return np.nan

    crossings = np.sum(
        np.diff(nonzero) != 0
    )

    denominator = (
        len(nonzero) - 1
    )

    if denominator <= 0:
        return np.nan

    return float(
        crossings
        / denominator
    )


# ============================================================
# Timestamp
# ============================================================

def compute_dt_from_timestamps(
    timestamps_fine: np.ndarray,
    tick_sec: float,
):
    """
    SampleTimeFineからdt[sec]を計算する。

    32-bit wrapを処理する。

    無効dtはNaNとする。
    """

    timestamps_fine = np.asarray(
        timestamps_fine,
        dtype=np.float64,
    )

    if len(timestamps_fine) <= 1:

        return np.zeros(
            0,
            dtype=np.float64,
        )

    diff = np.diff(
        timestamps_fine
    )

    diff = diff.copy()

    wrapped = (
        diff < -WRAP_THRESHOLD_TICK
    )

    diff[wrapped] += (
        UINT32_MODULO
    )

    dt = (
        diff
        * tick_sec
    )

    invalid = (
        ~np.isfinite(dt)
        | (dt <= 0)
    )

    dt[invalid] = np.nan

    return dt


def measured_sample_rate(
    dt: np.ndarray,
) -> float:
    """
    median dtから実効sample rateを計算する。
    """

    valid = dt[
        np.isfinite(dt)
        & (dt > 0)
    ]

    if len(valid) == 0:
        return np.nan

    median_dt = float(
        np.median(valid)
    )

    if median_dt <= 0:
        return np.nan

    return float(
        1.0 / median_dt
    )


def parse_meta_output_rate(
    metadata: dict,
) -> float:

    if "OutputRate" not in metadata:
        return np.nan

    try:

        rate = float(
            metadata["OutputRate"]
        )

        if rate > 0:
            return rate

    except (
        TypeError,
        ValueError,
    ):

        pass

    return np.nan


def resolve_analysis_sample_rate(
    measured_rate: float,
    meta_rate: float,
):
    """
    解析に使用するsample rateを決定する。

    優先順位:
        1. measured rate と meta rate が一致
        2. meta rate
        3. measured rate

    Returns
    -------
    analysis_rate
    timestamp_consistent
    warning
    """

    if (
        np.isfinite(measured_rate)
        and np.isfinite(meta_rate)
        and meta_rate > 0
    ):

        relative_error = abs(
            measured_rate
            - meta_rate
        ) / meta_rate

        if (
            relative_error
            <= SAMPLE_RATE_TOLERANCE
        ):

            return (
                float(measured_rate),
                True,
                False,
            )

        # Timestamp and metadata disagree.
        # Prefer metadata because it is an explicit
        # sensor output configuration.
        return (
            float(meta_rate),
            False,
            True,
        )

    if np.isfinite(
        meta_rate
    ) and meta_rate > 0:

        return (
            float(meta_rate),
            False,
            False,
        )

    if (
        np.isfinite(measured_rate)
        and measured_rate > 0
    ):

        return (
            float(measured_rate),
            False,
            False,
        )

    return (
        60.0,
        False,
        True,
    )


def build_analysis_dt(
    dt_timestamp: np.ndarray,
    analysis_rate: float,
    timestamp_consistent: bool,
):
    """
    Jerk等の時系列微分に使用するdt。

    timestampとOutputRateが一致している場合:
        実測dt

    一致しない場合:
        1 / analysis_rate

    とする。
    """

    n = len(dt_timestamp)

    if n == 0:
        return np.zeros(
            0,
            dtype=np.float64,
        )

    if timestamp_consistent:

        return dt_timestamp.copy()

    if (
        not np.isfinite(
            analysis_rate
        )
        or analysis_rate <= 0
    ):

        return np.full(
            n,
            np.nan,
            dtype=np.float64,
        )

    return np.full(
        n,
        1.0 / analysis_rate,
        dtype=np.float64,
    )


# ============================================================
# Quaternion
# ============================================================

def normalize_quaternions(
    quaternions: np.ndarray,
):
    """
    Quaternionをnorm=1へ正規化する。

    不正なQuaternionはNaN。
    """

    q = np.asarray(
        quaternions,
        dtype=np.float64,
    )

    norms = np.linalg.norm(
        q,
        axis=1,
    )

    normalized = np.full_like(
        q,
        np.nan,
        dtype=np.float64,
    )

    valid = (
        np.isfinite(norms)
        & (norms > 1.0e-12)
    )

    normalized[valid] = (
        q[valid]
        / norms[valid, None]
    )

    return normalized, norms


def quat_to_continuous(
    quaternions: np.ndarray,
):
    """
    Quaternion double-coverによる符号反転を除去する。
    """

    q = np.asarray(
        quaternions,
        dtype=np.float64,
    )

    if len(q) == 0:
        return q.copy()

    continuous = q.copy()

    previous_index = None

    for i in range(len(q)):

        if not np.all(
            np.isfinite(q[i])
        ):
            continue

        if previous_index is None:

            previous_index = i

            continue

        if np.dot(
            continuous[previous_index],
            q[i],
        ) < 0:

            continuous[i] = -q[i]

        previous_index = i

    return continuous


# ============================================================
# Quaternion quality
# ============================================================

def quaternion_quality(
    quaternions: np.ndarray,
) -> dict:

    q = np.asarray(
        quaternions,
        dtype=np.float64,
    )

    norms = np.linalg.norm(
        q,
        axis=1,
    )

    finite = np.isfinite(
        norms
    )

    if not np.any(finite):

        return {
            "quat_norm_mean": np.nan,
            "quat_norm_std": np.nan,
            "quat_norm_max_deviation": np.nan,
            "quat_invalid_ratio": 1.0,
            "quat_bad_norm_ratio": np.nan,
        }

    valid_norms = norms[
        finite
    ]

    deviation = np.abs(
        valid_norms - 1.0
    )

    return {
        "quat_norm_mean": float(
            np.mean(valid_norms)
        ),
        "quat_norm_std": float(
            np.std(valid_norms)
        ),
        "quat_norm_max_deviation": float(
            np.max(deviation)
        ),
        "quat_invalid_ratio": float(
            np.mean(~finite)
        ),
        "quat_bad_norm_ratio": float(
            np.mean(
                deviation
                > QUAT_NORM_TOLERANCE
            )
        ),
    }


# ============================================================
# Euler
# ============================================================

def quat_to_euler_zyx(
    quaternions: np.ndarray,
):
    """
    Movella DOT公式:

        Yaw
        Pitch
        Roll

    ZYX Euler sequence
    Earth-fixed / Cardan / aerospace

    Returns
    -------
    yaw, pitch, roll [deg]
    """

    q = np.asarray(
        quaternions,
        dtype=np.float64,
    )

    n = len(q)

    yaw = np.full(
        n,
        np.nan,
    )

    pitch = np.full(
        n,
        np.nan,
    )

    roll = np.full(
        n,
        np.nan,
    )

    valid = np.all(
        np.isfinite(q),
        axis=1,
    )

    if not np.any(valid):

        return (
            yaw,
            pitch,
            roll,
        )

    try:

        rotation = R.from_quat(
            q[valid][
                :,
                [1, 2, 3, 0],
            ]
        )

        euler = rotation.as_euler(
            "ZYX",
            degrees=True,
        )

        yaw_values = euler[
            :,
            0
        ]

        pitch_values = euler[
            :,
            1
        ]

        roll_values = euler[
            :,
            2
        ]

        yaw[valid] = np.rad2deg(
            np.unwrap(
                np.deg2rad(
                    yaw_values
                )
            )
        )

        pitch[valid] = np.rad2deg(
            np.unwrap(
                np.deg2rad(
                    pitch_values
                )
            )
        )

        roll[valid] = np.rad2deg(
            np.unwrap(
                np.deg2rad(
                    roll_values
                )
            )
        )

    except Exception:

        pass

    return (
        yaw,
        pitch,
        roll,
    )


# ============================================================
# Angular velocity
# ============================================================

def quaternion_angular_velocity(
    quaternions: np.ndarray,
    dt: np.ndarray,
):
    """
    Quaternionから相対rotation vectorを計算し、
    angular velocity [rad/s] を求める。

    出力:
        N-1 x 3
    """

    q = np.asarray(
        quaternions,
        dtype=np.float64,
    )

    n = len(q)

    omega = np.full(
        (
            max(n - 1, 0),
            3,
        ),
        np.nan,
        dtype=np.float64,
    )

    if n <= 1:
        return omega

    for i in range(
        n - 1
    ):

        if (
            not np.isfinite(
                dt[i]
            )
            or dt[i]
            <= MIN_DT_SEC
        ):
            continue

        if not (
            np.all(
                np.isfinite(
                    q[i]
                )
            )
            and np.all(
                np.isfinite(
                    q[i + 1]
                )
            )
        ):
            continue

        try:

            r_prev = R.from_quat(
                q[
                    i,
                    [1, 2, 3, 0],
                ]
            )

            r_curr = R.from_quat(
                q[
                    i + 1,
                    [1, 2, 3, 0],
                ]
            )

            relative = (
                r_prev.inv()
                * r_curr
            )

            rotvec = (
                relative.as_rotvec()
            )

            omega[i] = (
                rotvec
                / dt[i]
            )

        except Exception:

            continue

    return omega


# ============================================================
# Acceleration impulse
# ============================================================

def acceleration_impulse(
    acceleration: np.ndarray,
    dt: np.ndarray,
):
    """
    ∫ |a| dt

    台形積分。
    """

    acceleration = np.asarray(
        acceleration,
        dtype=np.float64,
    )

    if len(acceleration) < 2:
        return np.nan

    magnitude = np.linalg.norm(
        acceleration,
        axis=1,
    )

    y0 = magnitude[:-1]
    y1 = magnitude[1:]

    valid = (
        np.isfinite(y0)
        & np.isfinite(y1)
        & np.isfinite(dt)
        & (dt > 0)
    )

    if not np.any(valid):
        return np.nan

    return float(
        np.sum(
            (
                y0[valid]
                + y1[valid]
            )
            * 0.5
            * dt[valid]
        )
    )


# ============================================================
# Jerk
# ============================================================

def compute_jerk(
    acceleration: np.ndarray,
    dt: np.ndarray,
):
    """
    Jerk = da/dt

    不正dtの区間はNaN。
    """

    acceleration = np.asarray(
        acceleration,
        dtype=np.float64,
    )

    if len(acceleration) <= 1:

        return np.zeros(
            (0, 3),
            dtype=np.float64,
        )

    jerk = np.full(
        (
            len(acceleration) - 1,
            3,
        ),
        np.nan,
        dtype=np.float64,
    )

    acceleration_diff = (
        np.diff(
            acceleration,
            axis=0,
        )
    )

    valid_dt = (
        np.isfinite(dt)
        & (dt > MIN_DT_SEC)
    )

    valid_acc = (
        np.all(
            np.isfinite(
                acceleration[:-1]
            ),
            axis=1,
        )
        & np.all(
            np.isfinite(
                acceleration[1:]
            ),
            axis=1,
        )
    )

    valid = (
        valid_dt
        & valid_acc
    )

    jerk[valid] = (
        acceleration_diff[valid]
        / dt[valid, None]
    )

    return jerk


# ============================================================
# Frequency analysis
# ============================================================

def contiguous_finite_segment(
    values: np.ndarray,
):
    """
    最長の連続有限区間を返す。

    NaNを単純除去して
    時間軸を詰めることを避ける。
    """

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    finite = np.isfinite(
        values
    )

    if not np.any(finite):

        return np.array(
            [],
            dtype=np.float64,
        )

    best_start = None
    best_end = None

    current_start = None

    for i, is_finite in enumerate(
        finite
    ):

        if is_finite:

            if current_start is None:
                current_start = i

        else:

            if current_start is not None:

                if (
                    best_start is None
                    or (
                        i
                        - current_start
                        >
                        best_end
                        - best_start
                    )
                ):

                    best_start = (
                        current_start
                    )

                    best_end = i

                current_start = None

    if current_start is not None:

        if (
            best_start is None
            or (
                len(values)
                - current_start
                >
                best_end
                - best_start
            )
        ):

            best_start = current_start
            best_end = len(values)

    return values[
        best_start:best_end
    ]


def compute_psd_welch(
    values: np.ndarray,
    sample_rate: float,
):
    """
    Welch PSD。

    window:
        Hann

    nperseg:
        min(256, N)
    """

    segment = (
        contiguous_finite_segment(
            values
        )
    )

    if (
        len(segment)
        < MIN_SAMPLES_FOR_SPECTRAL
        or sample_rate <= 0
    ):

        return None, None

    centered = (
        segment
        - np.mean(segment)
    )

    nperseg = min(
        256,
        len(centered),
    )

    frequencies, power = (
        scipy_signal.welch(
            centered,
            fs=sample_rate,
            window="hann",
            nperseg=nperseg,
            detrend="constant",
        )
    )

    return (
        frequencies,
        power,
    )


def spectral_components(
    values: np.ndarray,
    sample_rate: float,
):
    """
    PSDから主要なfrequency featuresを一度に計算する。
    """

    f, p = compute_psd_welch(
        values,
        sample_rate,
    )

    if (
        f is None
        or p is None
        or len(p) <= 1
    ):

        return {
            "dominant_freq_hz": np.nan,
            "spectral_entropy": np.nan,
            "spectral_centroid_hz": np.nan,
            "spectral_bandwidth_hz": np.nan,
            "peak_power_ratio": np.nan,
        }

    f = f[1:]
    p = p[1:]

    if len(p) == 0:

        return {
            "dominant_freq_hz": np.nan,
            "spectral_entropy": np.nan,
            "spectral_centroid_hz": np.nan,
            "spectral_bandwidth_hz": np.nan,
            "peak_power_ratio": np.nan,
        }

    total = float(
        np.sum(p)
    )

    if total <= 0:

        return {
            "dominant_freq_hz": np.nan,
            "spectral_entropy": np.nan,
            "spectral_centroid_hz": np.nan,
            "spectral_bandwidth_hz": np.nan,
            "peak_power_ratio": np.nan,
        }

    dominant_index = int(
        np.argmax(p)
    )

    dominant_frequency = float(
        f[dominant_index]
    )

    probability = (
        p / total
    )

    positive_probability = (
        probability[
            probability > 0
        ]
    )

    if len(
        positive_probability
    ) > 0:

        entropy = float(
            -np.sum(
                positive_probability
                * np.log2(
                    positive_probability
                )
            )
        )

        max_entropy = float(
            np.log2(
                len(
                    positive_probability
                )
            )
        )

        normalized_entropy = (
            entropy / max_entropy
            if max_entropy > 0
            else np.nan
        )

    else:

        normalized_entropy = np.nan

    centroid = float(
        np.sum(
            f * p
        ) / total
    )

    bandwidth = float(
        np.sqrt(
            np.sum(
                (
                    f
                    - centroid
                ) ** 2
                * p
            )
            / total
        )
    )

    peak_ratio = float(
        np.max(p)
        / total
    )

    return {
        "dominant_freq_hz": dominant_frequency,
        "spectral_entropy": normalized_entropy,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "peak_power_ratio": peak_ratio,
    }


def band_power(
    values: np.ndarray,
    sample_rate: float,
    low_hz: float,
    high_hz: float,
):
    """
    Welch PSDの帯域積分。
    """

    f, p = compute_psd_welch(
        values,
        sample_rate,
    )

    if f is None:

        return np.nan

    mask = (
        (f >= low_hz)
        & (f < high_hz)
    )

    if not np.any(mask):

        return np.nan

    return float(
        np.trapezoid(
            p[mask],
            f[mask],
        )
    )


# ============================================================
# Peak features
# ============================================================

def peak_features(
    values: np.ndarray,
    sample_rate: float,
) -> dict:
    """
    acc magnitudeのピーク特徴量。
    """

    segment = (
        contiguous_finite_segment(
            values
        )
    )

    empty = {
        "peak_count": np.nan,
        "peak_rate_per_sec": np.nan,
        "mean_prominence": np.nan,
        "mean_peak_height": np.nan,
        "mean_peak_distance_sec": np.nan,
        "mean_peak_width_sec": np.nan,
        "median_peak_width_sec": np.nan,
        "max_peak_width_sec": np.nan,
    }

    if (
        len(segment)
        < PEAK_MIN_SAMPLES
        or sample_rate <= 0
    ):

        return empty

    value_range = float(
        np.ptp(segment)
    )

    if value_range <= 0:

        return {
            **empty,
            "peak_count": 0.0,
            "peak_rate_per_sec": 0.0,
        }

    prominence = max(
        PEAK_PROMINENCE_ABS_M_S2,
        value_range * 0.05,
    )

    distance = max(
        2,
        int(
            sample_rate
            * PEAK_MIN_DISTANCE_SEC
        ),
    )

    peaks, properties = (
        scipy_signal.find_peaks(
            segment,
            prominence=prominence,
            distance=distance,
        )
    )

    count = len(peaks)

    duration_sec = (
        len(segment)
        / sample_rate
    )

    peak_rate = (
        count
        / duration_sec
        if duration_sec > 0
        else np.nan
    )

    if count == 0:

        return {
            **empty,
            "peak_count": 0.0,
            "peak_rate_per_sec": float(
                peak_rate
            ),
        }

    mean_prominence = float(
        np.mean(
            properties[
                "prominences"
            ]
        )
    )

    mean_height = float(
        np.mean(
            segment[peaks]
        )
    )

    if count >= 2:

        distances_sec = (
            np.diff(peaks)
            / sample_rate
        )

        mean_distance = float(
            np.mean(
                distances_sec
            )
        )

    else:

        mean_distance = np.nan

    try:

        widths = (
            scipy_signal
            .peak_widths(
                segment,
                peaks,
                rel_height=0.5,
            )[0]
        )

        widths_sec = (
            widths
            / sample_rate
        )

        mean_width = float(
            np.mean(widths_sec)
        )

        median_width = float(
            np.median(
                widths_sec
            )
        )

        max_width = float(
            np.max(
                widths_sec
            )
        )

    except Exception:

        mean_width = np.nan
        median_width = np.nan
        max_width = np.nan

    return {
        "peak_count": float(count),
        "peak_rate_per_sec": float(
            peak_rate
        ),
        "mean_prominence": mean_prominence,
        "mean_peak_height": mean_height,
        "mean_peak_distance_sec": mean_distance,
        "mean_peak_width_sec": mean_width,
        "median_peak_width_sec": median_width,
        "max_peak_width_sec": max_width,
    }


# ============================================================
# Activity bouts
# ============================================================

def activity_bout_features(
    values: np.ndarray,
    sample_rate: float,
) -> dict:
    """
    Hysteresis付きactivity bout。

    active:
        value > threshold_on

    resting:
        value < threshold_off

    threshold間:
        現在状態を維持する。
    """

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    valid = np.isfinite(
        values
    )

    if (
        np.sum(valid)
        < MIN_SAMPLES_FOR_STATS
        or sample_rate <= 0
    ):

        return {
            "active_ratio": np.nan,
            "stationary_ratio": np.nan,
            "n_activity_bouts": np.nan,
            "n_activity_onset": np.nan,
            "n_activity_offset": np.nan,
            "mean_activity_duration_sec": np.nan,
            "median_activity_duration_sec": np.nan,
            "max_activity_duration_sec": np.nan,
            "mean_rest_duration_sec": np.nan,
            "median_rest_duration_sec": np.nan,
            "max_rest_duration_sec": np.nan,
        }

    # NaNの位置を保存したまま、
    # 有効データだけを独立した連続系列として解析する。
    x = values[
        valid
    ]

    if len(x) == 0:

        return {
            "active_ratio": np.nan,
            "stationary_ratio": np.nan,
            "n_activity_bouts": np.nan,
            "n_activity_onset": np.nan,
            "n_activity_offset": np.nan,
            "mean_activity_duration_sec": np.nan,
            "median_activity_duration_sec": np.nan,
            "max_activity_duration_sec": np.nan,
            "mean_rest_duration_sec": np.nan,
            "median_rest_duration_sec": np.nan,
            "max_rest_duration_sec": np.nan,
        }

    active = False
    states = np.zeros(
        len(x),
        dtype=bool,
    )

    for i, value in enumerate(x):

        if not active:

            if (
                value
                > ACTIVITY_THRESHOLD_ON_M_S2
            ):

                active = True

        else:

            if (
                value
                < ACTIVITY_THRESHOLD_OFF_M_S2
            ):

                active = False

        states[i] = active

    # --------------------------------------------------------
    # State durations
    # --------------------------------------------------------

    transitions = np.diff(
        states.astype(np.int8)
    )

    starts = np.r_[
        0,
        np.where(
            transitions != 0
        )[0] + 1,
    ]

    ends = np.r_[
        starts[1:],
        len(states),
    ]

    state_values = states[
        starts
    ]

    active_durations = []
    rest_durations = []

    for start, end, is_active in zip(
        starts,
        ends,
        state_values,
    ):

        duration = (
            end - start
        ) / sample_rate

        if is_active:

            active_durations.append(
                duration
            )

        else:

            rest_durations.append(
                duration
            )

    active_durations = np.asarray(
        active_durations,
        dtype=np.float64,
    )

    rest_durations = np.asarray(
        rest_durations,
        dtype=np.float64,
    )

    total_duration = (
        len(x)
        / sample_rate
    )

    active_duration_total = (
        np.sum(
            active_durations
        )
        if len(
            active_durations
        ) > 0
        else 0.0
    )

    active_ratio = (
        active_duration_total
        / total_duration
        if total_duration > 0
        else np.nan
    )

    stationary_ratio = (
        1.0 - active_ratio
        if np.isfinite(active_ratio)
        else np.nan
    )

    if len(
        active_durations
    ) > 0:

        mean_active = float(
            np.mean(
                active_durations
            )
        )

        median_active = float(
            np.median(
                active_durations
            )
        )

        max_active = float(
            np.max(
                active_durations
            )
        )

    else:

        mean_active = np.nan
        median_active = np.nan
        max_active = np.nan

    if len(
        rest_durations
    ) > 0:

        mean_rest = float(
            np.mean(
                rest_durations
            )
        )

        median_rest = float(
            np.median(
                rest_durations
            )
        )

        max_rest = float(
            np.max(
                rest_durations
            )
        )

    else:

        mean_rest = np.nan
        median_rest = np.nan
        max_rest = np.nan

    return {
        "active_ratio": float(
            active_ratio
        ),
        "stationary_ratio": float(
            stationary_ratio
        ),
        "n_activity_bouts": float(
            len(active_durations)
        ),
        "n_activity_onset": float(
            len(active_durations)
        ),
        "n_activity_offset": float(
            len(active_durations)
        ),
        "mean_activity_duration_sec": mean_active,
        "median_activity_duration_sec": median_active,
        "max_activity_duration_sec": max_active,
        "mean_rest_duration_sec": mean_rest,
        "median_rest_duration_sec": median_rest,
        "max_rest_duration_sec": max_rest,
    }


# ============================================================
# Window variability
# ============================================================

def window_variability(
    values: np.ndarray,
    sample_rate: float,
) -> dict:
    """
    2秒windowごとのRMSから
    phase内の動作変動性を評価する。
    """

    segment = (
        contiguous_finite_segment(
            values
        )
    )

    empty = {
        "n_windows": np.nan,
        "window_rms_mean": np.nan,
        "window_rms_std": np.nan,
        "window_rms_cv": np.nan,
        "window_rms_min": np.nan,
        "window_rms_max": np.nan,
    }

    if (
        len(segment)
        < MIN_SAMPLES_FOR_STATS
        or sample_rate <= 0
    ):

        return empty

    window_size = max(
        2,
        int(
            WINDOW_SEC
            * sample_rate
        ),
    )

    n_windows = (
        len(segment)
        // window_size
    )

    if n_windows < MIN_WINDOWS:

        return {
            **empty,
            "n_windows": float(
                n_windows
            ),
        }

    rms_values = []

    for i in range(
        n_windows
    ):

        chunk = segment[
            i * window_size:
            (i + 1) * window_size
        ]

        rms_values.append(
            np.sqrt(
                np.mean(
                    chunk ** 2
                )
            )
        )

    rms_values = np.asarray(
        rms_values,
        dtype=np.float64,
    )

    mean_rms = float(
        np.mean(rms_values)
    )

    std_rms = float(
        np.std(rms_values)
    )

    cv = (
        std_rms / mean_rms
        if mean_rms > 0
        else np.nan
    )

    return {
        "n_windows": float(
            n_windows
        ),
        "window_rms_mean": mean_rms,
        "window_rms_std": std_rms,
        "window_rms_cv": cv,
        "window_rms_min": float(
            np.min(rms_values)
        ),
        "window_rms_max": float(
            np.max(rms_values)
        ),
    }


# ============================================================
# Autocorrelation
# ============================================================

def autocorrelation_features(
    values: np.ndarray,
    sample_rate: float,
    max_lag_sec: float = 2.0,
) -> dict:
    """
    自己相関の最初のピークを
    代表周期として返す。
    """

    segment = (
        contiguous_finite_segment(
            values
        )
    )

    if (
        len(segment)
        < MIN_SAMPLES_FOR_SPECTRAL
        or sample_rate <= 0
    ):

        return {
            "autocorr_period_sec": np.nan,
            "autocorr_peak_value": np.nan,
        }

    centered = (
        segment
        - np.mean(segment)
    )

    denominator = float(
        np.sum(
            centered ** 2
        )
    )

    if denominator <= 0:

        return {
            "autocorr_period_sec": np.nan,
            "autocorr_peak_value": np.nan,
        }

    autocorr = np.correlate(
        centered,
        centered,
        mode="full",
    )

    autocorr = autocorr[
        len(segment) - 1:
    ]

    autocorr = (
        autocorr
        / autocorr[0]
    )

    max_lag = min(
        int(
            max_lag_sec
            * sample_rate
        ),
        len(autocorr) - 1,
    )

    if max_lag < 4:

        return {
            "autocorr_period_sec": np.nan,
            "autocorr_peak_value": np.nan,
        }

    search = autocorr[
        1:
        max_lag + 1
    ]

    peaks, _ = scipy_signal.find_peaks(
        search,
        prominence=0.05,
    )

    if len(peaks) == 0:

        return {
            "autocorr_period_sec": np.nan,
            "autocorr_peak_value": np.nan,
        }

    first_peak = int(
        peaks[0]
    )

    return {
        "autocorr_period_sec": float(
            (first_peak + 1)
            / sample_rate
        ),
        "autocorr_peak_value": float(
            search[first_peak]
        ),
    }


# ============================================================
# Sample entropy
# ============================================================

def sample_entropy(
    values: np.ndarray,
    m: int = 2,
    r_factor: float = 0.2,
    max_samples: int = 500,
) -> float:
    """
    Sample entropy。

    短いデータではNaN。

    長いデータは等間隔samplingして
    O(N^2)コストを抑制する。
    """

    segment = (
        contiguous_finite_segment(
            values
        )
    )

    if (
        len(segment)
        < MIN_SAMPLES_FOR_SAMPLE_ENTROPY
    ):

        return np.nan

    if len(segment) > max_samples:

        indices = np.linspace(
            0,
            len(segment) - 1,
            max_samples,
        ).astype(int)

        segment = segment[
            indices
        ]

    std = float(
        np.std(segment)
    )

    if std <= 0:
        return np.nan

    radius = (
        r_factor
        * std
    )

    def count_matches(
        template_length: int,
    ):

        templates = (
            np.lib.stride_tricks
            .sliding_window_view(
                segment,
                template_length,
            )
        )

        n_templates = (
            len(templates)
        )

        count = 0

        for i in range(
            n_templates - 1
        ):

            distances = np.max(
                np.abs(
                    templates[
                        i + 1:
                    ]
                    - templates[i]
                ),
                axis=1,
            )

            count += int(
                np.sum(
                    distances
                    <= radius
                )
            )

        return count

    b = count_matches(m)

    if b == 0:
        return np.nan

    a = count_matches(
        m + 1
    )

    if a == 0:
        return np.nan

    return float(
        -np.log(
            a / b
        )
    )


# ============================================================
# PCA
# ============================================================

def pca_full(
    values_2d: np.ndarray,
) -> dict:
    """
    3軸AccelerationのPCA。

    出力:
        PC1/PC2/PC3 EVR
        eigenvalues
        anisotropy
    """

    values_2d = np.asarray(
        values_2d,
        dtype=np.float64,
    )

    valid = values_2d[
        np.all(
            np.isfinite(
                values_2d
            ),
            axis=1,
        )
    ]

    empty = {
        "pc1_evr": np.nan,
        "pc2_evr": np.nan,
        "pc3_evr": np.nan,
        "pc1_eig": np.nan,
        "pc2_eig": np.nan,
        "pc3_eig": np.nan,
        "anisotropy_13": np.nan,
    }

    if len(valid) < 4:
        return empty

    centered = (
        valid
        - np.mean(
            valid,
            axis=0,
        )
    )

    covariance = np.cov(
        centered,
        rowvar=False,
    )

    eigenvalues = np.linalg.eigvalsh(
        covariance
    )

    eigenvalues = np.sort(
        eigenvalues
    )[::-1]

    eigenvalues = np.maximum(
        eigenvalues,
        0.0,
    )

    total = float(
        np.sum(eigenvalues)
    )

    if total <= 0:
        return empty

    denominator = max(
        eigenvalues[2],
        1.0e-12,
    )

    return {
        "pc1_evr": float(
            eigenvalues[0] / total
        ),
        "pc2_evr": float(
            eigenvalues[1] / total
        ),
        "pc3_evr": float(
            eigenvalues[2] / total
        ),
        "pc1_eig": float(
            eigenvalues[0]
        ),
        "pc2_eig": float(
            eigenvalues[1]
        ),
        "pc3_eig": float(
            eigenvalues[2]
        ),
        "anisotropy_13": float(
            eigenvalues[0]
            / denominator
        ),
    }


# ============================================================
# Cross-axis correlation
# ============================================================

def cross_axis_correlation(
    values_2d: np.ndarray,
) -> dict:

    values_2d = np.asarray(
        values_2d,
        dtype=np.float64,
    )

    valid = values_2d[
        np.all(
            np.isfinite(
                values_2d
            ),
            axis=1,
        )
    ]

    if len(valid) < 4:

        return {
            "corr_xy": np.nan,
            "corr_yz": np.nan,
            "corr_zx": np.nan,
            "max_abs_corr": np.nan,
            "mean_abs_corr": np.nan,
        }

    correlation = np.corrcoef(
        valid.T
    )

    correlations = [
        correlation[0, 1],
        correlation[1, 2],
        correlation[2, 0],
    ]

    return {
        "corr_xy": float(
            correlations[0]
        ),
        "corr_yz": float(
            correlations[1]
        ),
        "corr_zx": float(
            correlations[2]
        ),
        "max_abs_corr": float(
            np.max(
                np.abs(
                    correlations
                )
            )
        ),
        "mean_abs_corr": float(
            np.mean(
                np.abs(
                    correlations
                )
            )
        ),
    }


# ============================================================
# Status
# ============================================================

def status_features(
    status: np.ndarray,
) -> dict:

    status_numeric = pd.to_numeric(
        pd.Series(status),
        errors="coerce",
    ).to_numpy(
        dtype=np.float64
    )

    valid = np.isfinite(
        status_numeric
    )

    if not np.any(valid):

        return {
            "status_nonzero_ratio": np.nan,
            "status_clip_acc_x_ratio": np.nan,
            "status_clip_acc_y_ratio": np.nan,
            "status_clip_acc_z_ratio": np.nan,
            "status_clip_gyro_x_ratio": np.nan,
            "status_clip_gyro_y_ratio": np.nan,
            "status_clip_gyro_z_ratio": np.nan,
            "status_clip_mag_x_ratio": np.nan,
            "status_clip_mag_y_ratio": np.nan,
            "status_clip_mag_z_ratio": np.nan,
        }

    s = status_numeric[
        valid
    ].astype(
        np.int64
    )

    return {
        "status_nonzero_ratio": float(
            np.mean(s != 0)
        ),

        "status_clip_acc_x_ratio": float(
            np.mean(
                (
                    s
                    & STATUS_BIT_ACC_CLIP_X
                ) != 0
            )
        ),

        "status_clip_acc_y_ratio": float(
            np.mean(
                (
                    s
                    & STATUS_BIT_ACC_CLIP_Y
                ) != 0
            )
        ),

        "status_clip_acc_z_ratio": float(
            np.mean(
                (
                    s
                    & STATUS_BIT_ACC_CLIP_Z
                ) != 0
            )
        ),

        "status_clip_gyro_x_ratio": float(
            np.mean(
                (
                    s
                    & STATUS_BIT_GYRO_CLIP_X
                ) != 0
            )
        ),

        "status_clip_gyro_y_ratio": float(
            np.mean(
                (
                    s
                    & STATUS_BIT_GYRO_CLIP_Y
                ) != 0
            )
        ),

        "status_clip_gyro_z_ratio": float(
            np.mean(
                (
                    s
                    & STATUS_BIT_GYRO_CLIP_Z
                ) != 0
            )
        ),

        "status_clip_mag_x_ratio": float(
            np.mean(
                (
                    s
                    & STATUS_BIT_MAG_CLIP_X
                ) != 0
            )
        ),

        "status_clip_mag_y_ratio": float(
            np.mean(
                (
                    s
                    & STATUS_BIT_MAG_CLIP_Y
                ) != 0
            )
        ),

        "status_clip_mag_z_ratio": float(
            np.mean(
                (
                    s
                    & STATUS_BIT_MAG_CLIP_Z
                ) != 0
            )
        ),
    }


# ============================================================
# Main feature extraction
# ============================================================

def extract_movella_features(
    data: pd.DataFrame,
    metadata: dict,
) -> dict:
    """
    1つのmovella_dot.csvから特徴量を抽出する。
    """

    required_columns = [
        "SampleTimeFine",
        "Quat_W",
        "Quat_X",
        "Quat_Y",
        "Quat_Z",
        "FreeAcc_X",
        "FreeAcc_Y",
        "FreeAcc_Z",
    ]

    for column in required_columns:

        if column not in data.columns:

            raise ValueError(
                f"Required column missing: {column}\n"
                f"Columns: {list(data.columns)}"
            )

    df = data.copy()

    numeric_columns = [
        "SampleTimeFine",
        "Quat_W",
        "Quat_X",
        "Quat_Y",
        "Quat_Z",
        "FreeAcc_X",
        "FreeAcc_Y",
        "FreeAcc_Z",
    ]

    if "Status" in df.columns:
        numeric_columns.append(
            "Status"
        )

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    features = {}

    n_frames = len(df)

    features[
        "movella__n_frames"
    ] = float(n_frames)

    # --------------------------------------------------------
    # Raw arrays
    # --------------------------------------------------------

    timestamps = df[
        "SampleTimeFine"
    ].to_numpy(
        dtype=np.float64
    )

    quaternions = df[
        [
            "Quat_W",
            "Quat_X",
            "Quat_Y",
            "Quat_Z",
        ]
    ].to_numpy(
        dtype=np.float64,
    )

    acceleration = df[
        [
            "FreeAcc_X",
            "FreeAcc_Y",
            "FreeAcc_Z",
        ]
    ].to_numpy(
        dtype=np.float64,
    )

    # --------------------------------------------------------
    # Metadata OutputRate
    # --------------------------------------------------------

    meta_rate = parse_meta_output_rate(
        metadata
    )

    # --------------------------------------------------------
    # Timestamp-derived rate
    # --------------------------------------------------------

    dt_timestamp = (
        compute_dt_from_timestamps(
            timestamps,
            tick_sec=SAMPLE_TIME_FINE_TICK_SEC,
        )
    )

    measured_rate = (
        measured_sample_rate(
            dt_timestamp
        )
    )

    analysis_rate, timestamp_consistent, timebase_warning = (
        resolve_analysis_sample_rate(
            measured_rate,
            meta_rate,
        )
    )

    dt_analysis = (
        build_analysis_dt(
            dt_timestamp,
            analysis_rate,
            timestamp_consistent,
        )
    )

    # --------------------------------------------------------
    # Timebase features
    # --------------------------------------------------------

    features[
        "movella__sample_rate_hz"
    ] = float(
        analysis_rate
    )

    features[
        "movella__meta_output_rate_hz"
    ] = (
        float(meta_rate)
        if np.isfinite(meta_rate)
        else np.nan
    )

    features[
        "movella__timestamp_measured_rate_hz"
    ] = (
        float(measured_rate)
        if np.isfinite(measured_rate)
        else np.nan
    )

    features[
        "movella__sample_time_fine_tick_sec"
    ] = SAMPLE_TIME_FINE_TICK_SEC

    features[
        "movella__timestamp_consistent_with_output_rate"
    ] = float(
        timestamp_consistent
    )

    features[
        "movella__timebase_warning"
    ] = float(
        timebase_warning
    )

    features[
        "movella__duration_sec"
    ] = (
        float(
            np.sum(
                dt_analysis[
                    np.isfinite(
                        dt_analysis
                    )
                    & (
                        dt_analysis
                        > 0
                    )
                ]
            )
        )
        if len(dt_analysis) > 0
        else np.nan
    )

    features[
        "movella__dt_mean_sec"
    ] = (
        float(
            np.mean(
                dt_timestamp[
                    np.isfinite(
                        dt_timestamp
                    )
                ]
            )
        )
        if np.any(
            np.isfinite(
                dt_timestamp
            )
        )
        else np.nan
    )

    features[
        "movella__dt_std_sec"
    ] = (
        float(
            np.std(
                dt_timestamp[
                    np.isfinite(
                        dt_timestamp
                    )
                ]
            )
        )
        if np.any(
            np.isfinite(
                dt_timestamp
            )
        )
        else np.nan
    )

    # --------------------------------------------------------
    # Timestamp quality
    # --------------------------------------------------------

    raw_diff = np.diff(
        timestamps
    )

    finite_diff = raw_diff[
        np.isfinite(raw_diff)
    ]

    features[
        "movella__timestamp_nan_ratio"
    ] = nan_ratio(
        timestamps
    )

    features[
        "movella__n_duplicate_timestamp"
    ] = float(
        np.sum(
            finite_diff == 0
        )
    )

    features[
        "movella__n_negative_timestamp_diff"
    ] = float(
        np.sum(
            finite_diff < 0
        )
    )

    features[
        "movella__n_invalid_timestamp_dt"
    ] = float(
        np.sum(
            ~np.isfinite(
                dt_timestamp
            )
        )
    )

    valid_dt = dt_timestamp[
        np.isfinite(
            dt_timestamp
        )
        & (
            dt_timestamp > 0
        )
    ]

    if len(valid_dt) > 0:

        median_dt = float(
            np.median(valid_dt)
        )

        features[
            "movella__dt_cv"
        ] = (
            float(
                np.std(valid_dt)
            )
            / median_dt
            if median_dt > 0
            else np.nan
        )

        features[
            "movella__dt_median_sec"
        ] = median_dt

        features[
            "movella__dt_large_gap_ratio"
        ] = float(
            np.mean(
                valid_dt
                > 3.0 * median_dt
            )
        )

    else:

        features[
            "movella__dt_cv"
        ] = np.nan

        features[
            "movella__dt_median_sec"
        ] = np.nan

        features[
            "movella__dt_large_gap_ratio"
        ] = np.nan

    # --------------------------------------------------------
    # Data quality
    # --------------------------------------------------------

    features[
        "movella__acc_nan_ratio"
    ] = nan_ratio(
        acceleration
    )

    features[
        "movella__quat_nan_ratio"
    ] = nan_ratio(
        quaternions
    )

    if "Status" in df.columns:

        status_values = df[
            "Status"
        ].to_numpy(
            dtype=np.float64
        )

        for key, value in (
            status_features(
                status_values
            ).items()
        ):

            features[
                f"movella__{key}"
            ] = value

    # --------------------------------------------------------
    # Quaternion quality
    # --------------------------------------------------------

    q_quality = quaternion_quality(
        quaternions
    )

    for key, value in q_quality.items():

        features[
            f"movella__{key}"
        ] = value

    # ---- Alignment verification: compute gravity from quaternion and verify FreeAcc ----
    # ENU convention: X=Forward (East), Y=Left (North), Z=Up (gravity = [0, 0, -1])
    # Output axes convention (ENU):
    #     X = Forward (East)      - direction of motion
    #     Y = Left (North)        - left side
    #     Z = Up                  - vertical up, gravity = [0, 0, -1] at rest
    from scipy.spatial.transform import Rotation as R
    normalized_q, _ = (
        normalize_quaternions(
            quaternions
        )
    )

    # Compute gravity vector in sensor frame from quaternion
    # Quaternion is W,X,Y,Z (scalar first), scipy expects X,Y,Z,W
    gravity_sensor_list = []
    for q in normalized_q:
        if np.all(np.isfinite(q)):
            r = R.from_quat([q[1], q[2], q[3], q[0]])
            # World gravity in ENU is [0, 0, -1] (Z up)
            g_sensor = r.inv().apply(np.array([0.0, 0.0, -1.0]))
            gravity_sensor_list.append(g_sensor)
        else:
            gravity_sensor_list.append([np.nan, np.nan, np.nan])
    gravity_sensor = np.array(gravity_sensor_list)

    # Static detection using FreeAcc magnitude
    freeacc_mag = np.linalg.norm(acceleration, axis=1)
    window = max(5, int(analysis_rate * 1.0))
    if len(freeacc_mag) >= window:
        rolling_std = pd.Series(freeacc_mag).rolling(window, center=True, min_periods=window // 2).std()
        static_mask = rolling_std < 0.15
        static_ratio = float(static_mask.mean())
    else:
        static_mask = np.ones(len(freeacc_mag), dtype=bool)
        static_ratio = 1.0

    if static_mask.sum() >= max(4, int(analysis_rate * 0.5)):
        gravity_sensor_median = np.median(gravity_sensor[static_mask], axis=0)
    else:
        gravity_sensor_median = np.median(gravity_sensor, axis=0)

    g_norm = np.linalg.norm(gravity_sensor_median)
    if g_norm > 0.5 and g_norm < 1.5:
        # Sensor frame "up" direction
        z_sensor = -gravity_sensor_median / g_norm
        x_world = np.array([1.0, 0.0, 0.0])
        x_sensor = x_world - np.dot(x_world, z_sensor) * z_sensor
        if np.linalg.norm(x_sensor) < 0.1:
            x_world = np.array([0.0, 1.0, 0.0])
            x_sensor = x_world - np.dot(x_world, z_sensor) * z_sensor
        x_sensor = x_sensor / np.linalg.norm(x_sensor)
        y_sensor = np.cross(z_sensor, x_sensor)
        R_align = np.array([x_sensor, y_sensor, z_sensor])
    else:
        R_align = np.eye(3)
        gravity_sensor_median = np.array([np.nan, np.nan, np.nan])

    # Verify FreeAcc: should have near-zero gravity component in static periods
    if static_mask.sum() > 0:
        freeacc_static_mean = np.mean(acceleration[static_mask], axis=0)
        freeacc_static_std = np.std(acceleration[static_mask], axis=0)
    else:
        freeacc_static_mean = np.array([np.nan, np.nan, np.nan])
        freeacc_static_std = np.array([np.nan, np.nan, np.nan])

    # Store alignment verification metadata
    features["movella__align_R"] = R_align.flatten()
    features["movella__align_gravity_sensor_x"] = gravity_sensor_median[0]
    features["movella__align_gravity_sensor_y"] = gravity_sensor_median[1]
    features["movella__align_gravity_sensor_z"] = gravity_sensor_median[2]
    features["movella__align_static_ratio"] = static_ratio
    features["movella__align_method"] = 'quaternion_gravity'
    features["movella__freeacc_static_mean_x"] = freeacc_static_mean[0]
    features["movella__freeacc_static_mean_y"] = freeacc_static_mean[1]
    features["movella__freeacc_static_mean_z"] = freeacc_static_mean[2]
    features["movella__freeacc_static_std_x"] = freeacc_static_std[0]
    features["movella__freeacc_static_std_y"] = freeacc_static_std[1]
    features["movella__freeacc_static_std_z"] = freeacc_static_std[2]
    # ------------------------------------------------------

    normalized_q, _ = (
        normalize_quaternions(
            quaternions
        )
    )

    continuous_q = (
        quat_to_continuous(
            normalized_q
        )
    )

    # --------------------------------------------------------
    # Acceleration
    # --------------------------------------------------------

    axis_names = [
        "x",
        "y",
        "z",
    ]

    for i, axis in enumerate(
        axis_names
    ):

        values = acceleration[
            :,
            i
        ]

        add_statistics(
            features,
            f"movella__acc_{axis}",
            values,
            include_shape=True,
        )

        features[
            f"movella__acc_{axis}_zcr"
        ] = zero_crossing_rate(
            values
        )

    # --------------------------------------------------------
    # Derived acceleration
    # --------------------------------------------------------

    acc_magnitude = np.linalg.norm(
        acceleration,
        axis=1,
    )

    # Free acceleration is provided in the
    # local earth-fixed ENU frame:
    #
    # X = East
    # Y = North
    # Z = Up

    acc_horizontal = np.linalg.norm(
        acceleration[
            :,
            0:2,
        ],
        axis=1,
    )

    acc_vertical = acceleration[
        :,
        2,
    ]

    derived_acceleration = {
        "magnitude": acc_magnitude,
        "horizontal": acc_horizontal,
        "vertical": acc_vertical,
    }

    for name, values in (
        derived_acceleration.items()
    ):

        add_statistics(
            features,
            f"movella__acc_{name}",
            values,
            include_shape=True,
        )

    features[
        "movella__acc_magnitude_sma"
    ] = sma_normalized(
        acceleration
    )

    features[
        "movella__acc_magnitude_crest_factor"
    ] = crest_factor(
        acc_magnitude
    )

    # --------------------------------------------------------
    # V/H relationships
    # --------------------------------------------------------

    valid_vh = (
        np.isfinite(
            acc_horizontal
        )
        & np.isfinite(
            acc_vertical
        )
    )

    if np.any(valid_vh):

        horizontal_rms = float(
            np.sqrt(
                np.mean(
                    acc_horizontal[
                        valid_vh
                    ] ** 2
                )
            )
        )

        vertical_rms = float(
            np.sqrt(
                np.mean(
                    acc_vertical[
                        valid_vh
                    ] ** 2
                )
            )
        )

        total_energy = float(
            np.sum(
                acceleration[
                    valid_vh
                ] ** 2
            )
        )

        vertical_energy = float(
            np.sum(
                acc_vertical[
                    valid_vh
                ] ** 2
            )
        )

        features[
            "movella__acc_vertical_horizontal_rms_ratio"
        ] = (
            vertical_rms
            / max(
                horizontal_rms,
                1.0e-12,
            )
        )

        features[
            "movella__acc_vertical_energy_ratio"
        ] = (
            vertical_energy
            / total_energy
            if total_energy > 0
            else np.nan
        )

    else:

        features[
            "movella__acc_vertical_horizontal_rms_ratio"
        ] = np.nan

        features[
            "movella__acc_vertical_energy_ratio"
        ] = np.nan

    # --------------------------------------------------------
    # Acceleration impulse
    # --------------------------------------------------------

    features[
        "movella__acc_magnitude_impulse"
    ] = acceleration_impulse(
        acceleration,
        dt_analysis,
    )

    # --------------------------------------------------------
    # Jerk
    # --------------------------------------------------------

    jerk = compute_jerk(
        acceleration,
        dt_analysis,
    )

    for i, axis in enumerate(
        axis_names
    ):

        add_statistics(
            features,
            f"movella__jerk_{axis}",
            jerk[:, i]
            if len(jerk) > 0
            else np.array([]),
            include_shape=True,
        )

    jerk_magnitude = (
        np.linalg.norm(
            jerk,
            axis=1,
        )
        if len(jerk) > 0
        else np.array([])
    )

    add_statistics(
        features,
        "movella__jerk_magnitude",
        jerk_magnitude,
        include_shape=True,
    )

    # --------------------------------------------------------
    # Euler angles
    # --------------------------------------------------------

    yaw, pitch, roll = (
        quat_to_euler_zyx(
            continuous_q
        )
    )

    for name, values in [
        ("yaw", yaw),
        ("pitch", pitch),
        ("roll", roll),
    ]:

        add_statistics(
            features,
            f"movella__euler_{name}",
            values,
            include_shape=True,
        )

    # --------------------------------------------------------
    # Quaternion components
    # --------------------------------------------------------

    for i, name in enumerate(
        [
            "w",
            "x",
            "y",
            "z",
        ]
    ):

        add_statistics(
            features,
            f"movella__quat_{name}",
            continuous_q[
                :,
                i
            ],
            include_shape=False,
        )

    # --------------------------------------------------------
    # Angular velocity
    # --------------------------------------------------------

    omega = (
        quaternion_angular_velocity(
            continuous_q,
            dt_analysis,
        )
    )

    for i, axis in enumerate(
        axis_names
    ):

        add_statistics(
            features,
            (
                "movella__angular_velocity_"
                f"{axis}"
            ),
            omega[
                :,
                i
            ]
            if len(omega) > 0
            else np.array([]),
            include_shape=True,
        )

    omega_magnitude = (
        np.linalg.norm(
            omega,
            axis=1,
        )
        if len(omega) > 0
        else np.array([])
    )

    add_statistics(
        features,
        "movella__angular_velocity_magnitude",
        omega_magnitude,
        include_shape=True,
    )

    # --------------------------------------------------------
    # Total angular displacement
    # --------------------------------------------------------

    if len(omega) > 0:

        valid_omega = (
            np.isfinite(
                omega_magnitude
            )
            & np.isfinite(
                dt_analysis
            )
            & (
                dt_analysis
                > MIN_DT_SEC
            )
        )

        if np.any(valid_omega):

            features[
                "movella__total_angular_displacement_rad"
            ] = float(
                np.sum(
                    omega_magnitude[
                        valid_omega
                    ]
                    * dt_analysis[
                        valid_omega
                    ]
                )
            )

        else:

            features[
                "movella__total_angular_displacement_rad"
            ] = np.nan

    else:

        features[
            "movella__total_angular_displacement_rad"
        ] = np.nan

    # --------------------------------------------------------
    # Angular jerk
    # --------------------------------------------------------

    if len(omega) >= 2:

        domega = np.diff(
            omega,
            axis=0,
        )

        if len(dt_analysis) >= 2:

            dt_mid = (
                dt_analysis[:-1]
                + dt_analysis[1:]
            ) / 2.0

            angular_jerk = np.full(
                domega.shape,
                np.nan,
                dtype=np.float64,
            )

            valid_mid = (
                np.isfinite(
                    dt_mid
                )
                & (
                    dt_mid
                    > MIN_DT_SEC
                )
                & np.all(
                    np.isfinite(
                        domega
                    ),
                    axis=1,
                )
            )

            angular_jerk[
                valid_mid
            ] = (
                domega[
                    valid_mid
                ]
                / dt_mid[
                    valid_mid,
                    None,
                ]
            )

            angular_jerk_magnitude = (
                np.linalg.norm(
                    angular_jerk,
                    axis=1,
                )
            )

            add_statistics(
                features,
                "movella__angular_jerk_magnitude",
                angular_jerk_magnitude,
                include_shape=True,
            )

        else:

            add_statistics(
                features,
                "movella__angular_jerk_magnitude",
                np.array([]),
                include_shape=False,
            )

    else:

        add_statistics(
            features,
            "movella__angular_jerk_magnitude",
            np.array([]),
            include_shape=False,
        )

    # --------------------------------------------------------
    # PCA
    # --------------------------------------------------------

    pca = pca_full(
        acceleration
    )

    for key, value in pca.items():

        features[
            f"movella__acc_{key}"
        ] = value

    # --------------------------------------------------------
    # Cross-axis correlation
    # --------------------------------------------------------

    correlations = (
        cross_axis_correlation(
            acceleration
        )
    )

    for key, value in (
        correlations.items()
    ):

        features[
            f"movella__acc_{key}"
        ] = value

    # --------------------------------------------------------
    # Frequency features
    # --------------------------------------------------------

    spectral_targets = {
        "magnitude": acc_magnitude,
        "horizontal": acc_horizontal,
        "vertical": acc_vertical,
    }

    for name, values in (
        spectral_targets.items()
    ):

        spectral = (
            spectral_components(
                values,
                analysis_rate,
            )
        )

        for key, value in (
            spectral.items()
        ):

            features[
                f"movella__acc_{name}_{key}"
            ] = value

    # --------------------------------------------------------
    # Band powers
    # --------------------------------------------------------

    bands = [
        (
            "0p5_3hz",
            0.5,
            3.0,
        ),
        (
            "3_8hz",
            3.0,
            8.0,
        ),
        (
            "8_20hz",
            8.0,
            20.0,
        ),
    ]

    for band_name, low, high in bands:

        features[
            (
                "movella__acc_magnitude_"
                f"power_{band_name}"
            )
        ] = band_power(
            acc_magnitude,
            analysis_rate,
            low,
            high,
        )

    # --------------------------------------------------------
    # Peaks
    # --------------------------------------------------------

    peaks = peak_features(
        acc_magnitude,
        analysis_rate,
    )

    for key, value in peaks.items():

        features[
            f"movella__acc_magnitude_{key}"
        ] = value

    # --------------------------------------------------------
    # Activity
    # --------------------------------------------------------

    activity = (
        activity_bout_features(
            acc_magnitude,
            analysis_rate,
        )
    )

    for key, value in (
        activity.items()
    ):

        features[
            f"movella__{key}"
        ] = value

    # --------------------------------------------------------
    # Window variability
    # --------------------------------------------------------

    window_features = (
        window_variability(
            acc_magnitude,
            analysis_rate,
        )
    )

    for key, value in (
        window_features.items()
    ):

        features[
            (
                "movella__acc_magnitude_"
                f"{key}"
            )
        ] = value

    # --------------------------------------------------------
    # Autocorrelation
    # --------------------------------------------------------

    autocorr = (
        autocorrelation_features(
            acc_magnitude,
            analysis_rate,
        )
    )

    for key, value in (
        autocorr.items()
    ):

        features[
            (
                "movella__acc_magnitude_"
                f"{key}"
            )
        ] = value

    # --------------------------------------------------------
    # Sample entropy
    # --------------------------------------------------------

    features[
        "movella__acc_magnitude_sample_entropy"
    ] = sample_entropy(
        acc_magnitude
    )

    return features


# ============================================================
# Dataset processing
# ============================================================

def process_movella_dataset(
    root_path,
    output_dir,
    session_result_excel,
):
    """
    全Session / PHASEについて特徴量を抽出して
    movella_dot.xlsxとして保存する。
    """

    root_path = Path(
        root_path
    )

    output_dir = Path(
        output_dir
    )

    session_result_excel = Path(
        session_result_excel
    )

    # --------------------------------------------------------
    # SESSION results
    # --------------------------------------------------------

    result_map = (
        load_session_results(
            session_result_excel
        )
    )

    # --------------------------------------------------------
    # Find files
    # --------------------------------------------------------

    files = find_movella_files(
        root_path
    )

    print()
    print(
        f"[MOVELLA] Found {len(files)} files"
    )

    if len(files) == 0:

        print(
            "[MOVELLA WARNING] "
            "movella_dot.csv が見つかりません。"
        )

        return pd.DataFrame()

    rows = []

    # --------------------------------------------------------
    # Process
    # --------------------------------------------------------

    for index, item in enumerate(
        files,
        start=1,
    ):

        session = item[
            "session"
        ]

        phase = item[
            "phase"
        ]

        path = item[
            "path"
        ]

        print(
            f"[MOVELLA {index}/{len(files)}] "
            f"{session} | {phase}"
        )

        try:

            data, metadata = (
                load_movella_csv(
                    path
                )
            )

            features = (
                extract_movella_features(
                    data,
                    metadata,
                )
            )

            result = result_map.get(
                (
                    session,
                    phase,
                ),
                np.nan,
            )

            if pd.isna(result):

                print(
                    "[MOVELLA WARNING] "
                    f"RESULT not found: "
                    f"{session} | {phase}"
                )

            row = {
                "session": session,
                "phase": phase,
                "result": result,
                "source_file": path.name,
                "status": "success",
            }

            row.update(
                features
            )

            rows.append(
                row
            )

        except Exception as error:

            print()
            print(
                f"[MOVELLA ERROR] {path}"
            )

            print(
                repr(error)
            )

            result = result_map.get(
                (
                    session,
                    phase,
                ),
                np.nan,
            )

            rows.append(
                {
                    "session": session,
                    "phase": phase,
                    "result": result,
                    "source_file": path.name,
                    "status": (
                        f"error: {error}"
                    ),
                }
            )

    # --------------------------------------------------------
    # DataFrame
    # --------------------------------------------------------

    result_df = pd.DataFrame(
        rows
    )

    if result_df.empty:

        print(
            "[MOVELLA] No rows generated."
        )

        return result_df

    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    phase_order = {
        "PHASE1": 1,
        "PHASE2": 2,
        "PHASE3": 3,
    }

    result_df[
        "_phase_order"
    ] = (
        result_df[
            "phase"
        ]
        .map(
            phase_order
        )
        .fillna(999)
    )

    result_df = (
        result_df
        .sort_values(
            by=[
                "session",
                "_phase_order",
            ]
        )
        .drop(
            columns=[
                "_phase_order"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / "movella_dot.xlsx"
    )

    result_df = drop_time_features(result_df)

    result_df.to_excel(
        output_path,
        sheet_name="movella_dot",
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    success_count = int(
        np.sum(
            result_df[
                "status"
            ]
            == "success"
        )
    )

    error_count = (
        len(result_df)
        - success_count
    )

    print()
    print("=" * 70)
    print(
        "[MOVELLA] Processing complete"
    )
    print("=" * 70)

    print(
        f"[MOVELLA] Files   : {len(files)}"
    )

    print(
        f"[MOVELLA] Rows    : {len(result_df)}"
    )

    print(
        f"[MOVELLA] Columns : {len(result_df.columns)}"
    )

    print(
        f"[MOVELLA] Success : {success_count}"
    )

    print(
        f"[MOVELLA] Errors  : {error_count}"
    )

    print(
        f"[MOVELLA] Output  : {output_path}"
    )

    print("=" * 70)

    return result_df


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    ROOT_PATH = (
        detect_cronos_root()
    )

    SESSION_RESULT_EXCEL = (
        detect_session_excel()
    )

    print()
    print("=" * 70)

    print(
        f"[MAIN] ROOT_PATH    = {ROOT_PATH}"
    )

    print(
        f"[MAIN] SESSION.xlsx = {SESSION_RESULT_EXCEL}"
    )

    print(
        f"[MAIN] OUTPUT_DIR   = {OUTPUT_DIR}"
    )

    print(
        f"[MAIN] SampleTimeFine tick = "
        f"{SAMPLE_TIME_FINE_TICK_SEC} sec"
    )

    print("=" * 70)
    print()

    process_movella_dataset(
        root_path=ROOT_PATH,
        output_dir=OUTPUT_DIR,
        session_result_excel=SESSION_RESULT_EXCEL,
    )