from __future__ import annotations

"""
Dog Heart EDF Feature Extraction
================================

目的
----
dog_heart.edf から犬の
    - ECG
    - HR / RR / HRV
    - ECG morphology (P-QRS-T)
    - ECG spectral / complexity
    - 3軸 accelerometer
    - movement / activity bouts
    - ECG × accelerometer multimodal coupling
    - signal quality / artifact
    - 5 s / 10 s window variability
をできるだけ包括的に抽出し、SESSION.xlsx の RESULT と結合して
output/edf.xlsx に保存する。

設計方針
--------
1. 外部EDF C-extensionに依存せず、標準ライブラリ + NumPy/SciPy/Pandas/OpenPyXL
   だけで動作する。
2. EDFのphysical dimensionをそのまま使う。
3. R-peak検出が不安定な場合に無理に特徴量を作らず、NaNを返す。
4. HRVの周波数特徴量は、raw ECGの周波数解析とは分離してRR tachogramから計算する。
5. P/QRS/T morphologyは自動ヒューリスティック推定であり、診断用の波形判定ではない。
6. 「計算できること」と「生理学的に意味があること」を混同しない。
"""

from dataclasses import dataclass
from pathlib import Path
import math
import os
from typing import Iterable

import numpy as np
import pandas as pd
from time_features import drop_time_features  # 試行時間に関係する列は出力しない（2026-10-10）
from scipy import signal


# =============================================================================
# Configuration
# =============================================================================

PHASES = ("PHASE1", "PHASE2", "PHASE3")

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

OUTPUT_DIR = Path(r"C:/dev/cronos/data/output")
# スクリプトの置き場所の data/output を先に見る (worktree から動かしても main に書かない。#681)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "output"

# ECG
# 波形帯域は scripts/ecg_band_selection.py で選んだ (見逃し・余分検出率、R 波 SNR、拍形の歪み)。
ECG_CLEAN_LOW_HZ = 1.0
ECG_CLEAN_HIGH_HZ = 60.0
ECG_QRS_LOW_HZ = 5.0
ECG_QRS_HIGH_HZ = 35.0

DOG_MIN_RR_SEC = 0.15      # 400 bpm
DOG_MAX_RR_SEC = 2.00      # 30 bpm
R_PEAK_MIN_DISTANCE_SEC = 0.18

# Activity
ACTIVITY_ON_THRESHOLD_MG = 200.0
ACTIVITY_OFF_THRESHOLD_MG = 150.0
ACTIVITY_MIN_BOUT_SEC = 0.40

# Minimum sample sizes
MIN_STATS = 4
MIN_SPECTRAL = 64
MIN_COMPLEXITY = 20

# HRV interpolation for frequency-domain HRV
HRV_INTERP_FS = 4.0

# Window lengths
WINDOW_SECONDS = (5.0, 10.0)

EPS = 1e-12


# =============================================================================
# Dataclasses
# =============================================================================

@dataclass
class EDFSignal:
    label: str
    unit: str
    fs: float
    data: np.ndarray


@dataclass
class PeakSeries:
    peaks: np.ndarray
    rri_sec: np.ndarray
    rri_ms: np.ndarray
    hr_bpm: np.ndarray
    rri_times_sec: np.ndarray


# =============================================================================
# Generic helpers
# =============================================================================

def safe_float_array(values: np.ndarray | Iterable[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


def safe_mean(values):
    v = safe_float_array(values)
    return float(np.mean(v)) if len(v) else np.nan


def safe_std(values, ddof=0):
    v = safe_float_array(values)
    return float(np.std(v, ddof=ddof)) if len(v) > ddof else np.nan


def safe_var(values, ddof=0):
    v = safe_float_array(values)
    return float(np.var(v, ddof=ddof)) if len(v) > ddof else np.nan


def safe_rms(values):
    v = safe_float_array(values)
    return float(np.sqrt(np.mean(v ** 2))) if len(v) else np.nan


def safe_skew(values):
    v = safe_float_array(values)
    if len(v) < 3 or np.std(v) <= EPS:
        return np.nan
    return float(pd.Series(v).skew())


def safe_kurtosis(values):
    v = safe_float_array(values)
    if len(v) < 4 or np.std(v) <= EPS:
        return np.nan
    return float(pd.Series(v).kurt())


def safe_correlation(x, y):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = min(len(x), len(y))
    if n < 4:
        return np.nan
    x = x[:n]
    y = y[:n]
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 4:
        return np.nan
    sx = np.std(x)
    sy = np.std(y)
    if sx <= EPS or sy <= EPS:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def safe_slope(y, x=None):
    y = safe_float_array(y)
    if x is None:
        x = np.arange(len(y), dtype=np.float64)
    else:
        x = np.asarray(x, dtype=np.float64).ravel()
        n = min(len(x), len(y))
        x = x[:n]
        y = y[:n]
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(y) < 3 or np.ptp(x) <= EPS:
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def zero_crossing_rate(values):
    v = safe_float_array(values)
    if len(v) < 2:
        return np.nan
    v = v - np.median(v)
    signs = np.sign(v)
    nz = signs[signs != 0]
    if len(nz) < 2:
        return np.nan
    return float(np.mean(np.diff(nz) != 0))


def _align_to_enu(acc_3d: np.ndarray, fs: float, gyro_3d: np.ndarray | None = None):
    """
    Align 3D accelerometer (and optional gyroscope) to ENU frame using gravity vector.
    ENU: X=Forward (East), Y=Left (North), Z=Up (gravity = [0, 0, -1] in ENU).
    Returns: (acc_enu, gyro_enu, R, align_info)

    Output axes convention (ENU):
        X = Forward (East)      - direction of motion
        Y = Left (North)        - left side
        Z = Up                  - vertical up, gravity = [0, 0, -1] at rest
    """
    n = acc_3d.shape[0]
    if n < 4 or fs <= 0:
        return acc_3d, gyro_3d, np.eye(3), {'warning': 'insufficient_data'}

    # Compute dynamic magnitude for static detection
    mag = np.linalg.norm(acc_3d, axis=1)
    dynamic = butter_filter(
        mag,
        fs,
        low_hz=0.25,
        high_hz=min(10.0, fs / 2 - 0.2),
        order=3,
    )

    # Static detection: low dynamic magnitude
    window = max(5, int(fs * 1.0))
    if len(dynamic) >= window:
        rolling_std = pd.Series(dynamic).rolling(window, center=True, min_periods=window // 2).std()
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
        return acc_3d, gyro_3d, np.eye(3), {'warning': 'gravity_magnitude_abnormal', 'gravity_sensor': gravity_sensor, 'static_ratio': static_ratio}

    # Sensor frame "up" direction (opposite to gravity)
    z_sensor = -gravity_sensor / g_norm

    # Choose X_sensor: project world forward [1,0,0] onto plane perpendicular to z_sensor
    x_world = np.array([1.0, 0.0, 0.0])
    x_sensor = x_world - np.dot(x_world, z_sensor) * z_sensor
    if np.linalg.norm(x_sensor) < 0.1:
        x_world = np.array([0.0, 1.0, 0.0])
        x_sensor = x_world - np.dot(x_world, z_sensor) * z_sensor
    x_sensor = x_sensor / np.linalg.norm(x_sensor)

    y_sensor = np.cross(z_sensor, x_sensor)

    # Rotation matrix: rows are sensor axes in ENU frame (R @ sensor_vec = enu_vec)
    R = np.array([x_sensor, y_sensor, z_sensor])

    acc_enu = (R @ acc_3d.T).T
    gyro_enu = (R @ gyro_3d.T).T if gyro_3d is not None else None

    align_info = {
        'gravity_sensor': gravity_sensor,
        'static_ratio': static_ratio,
        'R': R,
    }
    return acc_enu, gyro_enu, R, align_info


def add_statistics(
    features: dict,
    prefix: str,
    values,
    include_shape: bool = True,
    sample_std: bool = False,
):
    v = safe_float_array(values)
    base = [
        "mean", "std", "var", "min", "max", "range",
        "median", "rms", "q01", "q05", "q10", "q25",
        "q50", "q75", "q90", "q95", "q99", "iqr", "mad"
    ]

    if len(v) < MIN_STATS:
        for k in base:
            features[f"{prefix}__{k}"] = np.nan
        if include_shape:
            features[f"{prefix}__skew"] = np.nan
            features[f"{prefix}__kurtosis"] = np.nan
        return

    med = np.median(v)
    q = np.percentile(v, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    ddof = 1 if sample_std and len(v) > 1 else 0
    sd = np.std(v, ddof=ddof)

    vals = {
        "mean": np.mean(v),
        "std": sd,
        "var": np.var(v, ddof=ddof),
        "min": np.min(v),
        "max": np.max(v),
        "range": np.max(v) - np.min(v),
        "median": med,
        "rms": np.sqrt(np.mean(v ** 2)),
        "q01": q[0],
        "q05": q[1],
        "q10": q[2],
        "q25": q[3],
        "q50": q[4],
        "q75": q[5],
        "q90": q[6],
        "q95": q[7],
        "q99": q[8],
        "iqr": q[5] - q[3],
        "mad": np.median(np.abs(v - med)),
    }

    for k, val in vals.items():
        features[f"{prefix}__{k}"] = float(val)

    if include_shape:
        features[f"{prefix}__skew"] = safe_skew(v)
        features[f"{prefix}__kurtosis"] = safe_kurtosis(v)


# =============================================================================
# EDF parser
# =============================================================================

def _decode_field(raw: bytes) -> str:
    return raw.decode("ascii", errors="replace").strip()


def load_edf_file(filepath: Path | str) -> dict:
    """
    EDF/EDF+ parser.

    EDFの通常signalを読み込む。
    EDF Annotation/TALが存在してもsignal dataと同じint16 streamのまま扱う。
    Annotationチャンネルはsignalとして後段で無視する。
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(filepath)

    with filepath.open("rb") as f:
        header = f.read(256)
        if len(header) != 256:
            raise ValueError("Invalid EDF header")

        version = _decode_field(header[0:8])
        patient_id = _decode_field(header[8:88])
        recording_id = _decode_field(header[88:168])
        start_date = _decode_field(header[168:176])
        start_time = _decode_field(header[176:184])
        header_bytes = int(_decode_field(header[184:192]) or "0")
        reserved = _decode_field(header[192:236])
        n_records = int(_decode_field(header[236:244]) or "0")
        record_duration = float(_decode_field(header[244:252]) or "1")
        n_signals = int(_decode_field(header[252:256]) or "0")

        if n_signals <= 0 or n_records <= 0:
            raise ValueError(
                f"Invalid EDF dimensions: n_signals={n_signals}, n_records={n_records}"
            )

        labels = [_decode_field(f.read(16)) for _ in range(n_signals)]
        transducers = [_decode_field(f.read(80)) for _ in range(n_signals)]
        phys_dims = [_decode_field(f.read(8)) for _ in range(n_signals)]
        phys_min = [float(_decode_field(f.read(8)) or "0") for _ in range(n_signals)]
        phys_max = [float(_decode_field(f.read(8)) or "1") for _ in range(n_signals)]
        dig_min = [float(_decode_field(f.read(8)) or "-32768") for _ in range(n_signals)]
        dig_max = [float(_decode_field(f.read(8)) or "32767") for _ in range(n_signals)]
        prefilter = [_decode_field(f.read(80)) for _ in range(n_signals)]
        samples_per_record = [
            int(_decode_field(f.read(8)) or "0") for _ in range(n_signals)
        ]
        reserved_signal = [f.read(32) for _ in range(n_signals)]

        # Header length sanity check
        expected_header_bytes = 256 + 256 * n_signals
        if header_bytes and header_bytes != expected_header_bytes:
            # EDF spec permits header_bytes exactly 256 + 256*n_signals.
            # Do not fail unnecessarily; continue from current file position.
            pass

        gains = []
        offsets = []
        for i in range(n_signals):
            if dig_max[i] == dig_min[i]:
                gain = 1.0
                offset = 0.0
            else:
                gain = (phys_max[i] - phys_min[i]) / (dig_max[i] - dig_min[i])
                offset = phys_min[i] - gain * dig_min[i]
            gains.append(gain)
            offsets.append(offset)

        raw = np.frombuffer(f.read(), dtype="<i2")

    total_per_record = int(sum(samples_per_record))
    expected_samples = total_per_record * n_records

    if len(raw) < expected_samples:
        n_records = len(raw) // total_per_record

    signals = {}
    rates = {}
    units = {}

    cursor = 0
    signal_chunks = [[] for _ in range(n_signals)]

    for _ in range(n_records):
        for i, n in enumerate(samples_per_record):
            chunk = raw[cursor:cursor + n]
            cursor += n
            signal_chunks[i].append(chunk)

    for i in range(n_signals):
        if not signal_chunks[i]:
            continue
        raw_sig = np.concatenate(signal_chunks[i]).astype(np.float64)
        phys = raw_sig * gains[i] + offsets[i]
        signals[labels[i]] = phys
        rates[labels[i]] = samples_per_record[i] / record_duration
        units[labels[i]] = phys_dims[i]

    return {
        "version": version,
        "patient_id": patient_id,
        "recording_id": recording_id,
        "start_date": start_date,
        "start_time": start_time,
        "reserved": reserved,
        "signals": signals,
        "sample_rates": rates,
        "units": units,
        "n_records": n_records,
        "record_duration_sec": record_duration,
        "total_duration_sec": n_records * record_duration,
        "transducers": dict(zip(labels, transducers)),
        "prefilterings": dict(zip(labels, prefilter)),
        "samples_per_record": dict(zip(labels, samples_per_record)),
    }


# =============================================================================
# Paths / SESSION
# =============================================================================

def detect_cronos_root() -> Path:
    env = os.environ.get("CRONOS_SESSION_ROOT")
    if env:
        return Path(env)

    for p in CRONOS_ROOT_CANDIDATES:
        if p.exists():
            return p

    return CRONOS_ROOT_CANDIDATES[0]


def detect_session_excel() -> Path:
    env = os.environ.get("CRONOS_SESSION_EXCEL")
    if env:
        return Path(env)

    for p in SESSION_EXCEL_CANDIDATES:
        if p.exists():
            return p

    return SESSION_EXCEL_CANDIDATES[0]


def load_session_results(excel_path: Path | str) -> dict:
    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(excel_path)

    df = pd.read_excel(excel_path)
    df.columns = [str(c).strip() for c in df.columns]

    required = {"SESSION_ID", "FOLDER_PATH", "RESULT"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"SESSION.xlsx missing columns: {sorted(missing)}")

    df["SESSION_ID"] = df["SESSION_ID"].astype(str).str.strip()

    def phase_from_path(value):
        if pd.isna(value):
            return None
        parts = str(value).replace("\\", "/").split("/")
        for phase in PHASES:
            if phase in parts:
                return phase
        return None

    def result_value(value):
        if pd.isna(value):
            return np.nan
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float, np.integer, np.floating)):
            return int(value) if value in (0, 1) else np.nan
        text = str(value).strip().lower()
        if text in {"true", "1", "1.0", "yes", "y"}:
            return 1
        if text in {"false", "0", "0.0", "no", "n"}:
            return 0
        return np.nan

    df["phase"] = df["FOLDER_PATH"].apply(phase_from_path)
    df["result"] = df["RESULT"].apply(result_value)
    df = df[df["phase"].isin(PHASES)]

    result_map = {}
    for _, row in df.iterrows():
        result_map[(row["SESSION_ID"], row["phase"])] = row["result"]

    return result_map


def find_dog_heart_edf_files(root: Path | str) -> list[dict]:
    root = Path(root)
    result = []

    for session_dir in sorted(root.glob("S*")):
        if not session_dir.is_dir():
            continue

        for phase in PHASES:
            phase_dir = session_dir / phase
            if not phase_dir.exists():
                continue

            candidates = [
                phase_dir / "dog_heart.edf",
                phase_dir / "Dog_Heart.edf",
                phase_dir / "DOG_HEART.edf",
                phase_dir / "dog_heart.EDF",
            ]

            target = next((p for p in candidates if p.exists()), None)

            if target is None:
                all_edf = sorted(
                    list(phase_dir.glob("*.edf")) +
                    list(phase_dir.glob("*.EDF"))
                )
                if all_edf:
                    target = all_edf[0]

            if target is not None:
                result.append({
                    "session": session_dir.name,
                    "phase": phase,
                    "path": target,
                })

    return result


# =============================================================================
# Filtering
# =============================================================================

def butter_filter(
    x: np.ndarray,
    fs: float,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int = 3,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < max(16, order * 6):
        return x.copy()

    nyq = fs / 2.0

    try:
        if low_hz is not None and high_hz is not None:
            low = max(EPS, low_hz / nyq)
            high = min(0.999, high_hz / nyq)
            if low >= high:
                return x.copy()
            b, a = signal.butter(order, [low, high], btype="bandpass")
        elif low_hz is not None:
            low = max(EPS, low_hz / nyq)
            if low >= 1:
                return x.copy()
            b, a = signal.butter(order, low, btype="highpass")
        elif high_hz is not None:
            high = min(0.999, high_hz / nyq)
            if high <= 0:
                return x.copy()
            b, a = signal.butter(order, high, btype="lowpass")
        else:
            return x.copy()

        return signal.filtfilt(b, a, x)
    except Exception:
        return x.copy()


def preprocess_ecg(ecg: np.ndarray, fs: float):
    clean = butter_filter(
        ecg, fs, ECG_CLEAN_LOW_HZ, min(ECG_CLEAN_HIGH_HZ, fs / 2 - 0.5)
    )
    qrs = butter_filter(
        ecg, fs, ECG_QRS_LOW_HZ, min(ECG_QRS_HIGH_HZ, fs / 2 - 0.5)
    )
    return clean, qrs


# =============================================================================
# R-peak detection
# =============================================================================

def detect_r_peaks(ecg_clean: np.ndarray, ecg_qrs: np.ndarray, fs: float):
    if len(ecg_qrs) < int(fs * 2):
        return np.array([], dtype=np.int64)

    derivative = np.gradient(ecg_qrs) * fs
    squared = derivative ** 2

    integration_len = max(3, int(0.10 * fs))
    kernel = np.ones(integration_len, dtype=np.float64) / integration_len
    integrated = np.convolve(squared, kernel, mode="same")

    med = np.median(integrated)
    mad = np.median(np.abs(integrated - med))
    threshold = med + 4.0 * max(mad, EPS)

    min_distance = max(2, int(R_PEAK_MIN_DISTANCE_SEC * fs))
    candidates, _ = signal.find_peaks(
        integrated,
        height=threshold,
        distance=min_distance,
    )

    if len(candidates) == 0:
        # fallback
        threshold2 = np.percentile(integrated, 85)
        candidates, _ = signal.find_peaks(
            integrated,
            height=threshold2,
            distance=min_distance,
        )

    refined = []
    radius = max(2, int(0.08 * fs))

    for p in candidates:
        left = max(0, p - radius)
        right = min(len(ecg_clean), p + radius + 1)
        if right <= left:
            continue

        segment = ecg_clean[left:right]
        local = left + int(np.argmax(np.abs(segment)))
        refined.append(local)

    if not refined:
        return np.array([], dtype=np.int64)

    refined = np.unique(np.asarray(refined, dtype=np.int64))

    # Re-apply physiological distance after refinement.
    out = [int(refined[0])]
    min_distance = max(2, int(R_PEAK_MIN_DISTANCE_SEC * fs))
    for p in refined[1:]:
        if p - out[-1] >= min_distance:
            out.append(int(p))
        elif abs(ecg_clean[p]) > abs(ecg_clean[out[-1]]):
            out[-1] = int(p)

    return np.asarray(out, dtype=np.int64)


def build_peak_series(r_peaks: np.ndarray, fs: float) -> PeakSeries:
    if len(r_peaks) < 3:
        return PeakSeries(
            peaks=r_peaks,
            rri_sec=np.array([]),
            rri_ms=np.array([]),
            hr_bpm=np.array([]),
            rri_times_sec=np.array([]),
        )

    rr = np.diff(r_peaks) / fs
    valid = (rr >= DOG_MIN_RR_SEC) & (rr <= DOG_MAX_RR_SEC)

    rr_valid = rr[valid]
    # RRI timestamp = time of second beat.
    beat_times = r_peaks[1:] / fs
    rr_times = beat_times[valid]

    if len(rr_valid) < 3:
        rr_valid = rr
        rr_times = beat_times

    hr = 60.0 / rr_valid

    return PeakSeries(
        peaks=r_peaks,
        rri_sec=rr_valid,
        rri_ms=rr_valid * 1000.0,
        hr_bpm=hr,
        rri_times_sec=rr_times,
    )


# =============================================================================
# ECG amplitude / quality
# =============================================================================

def extract_ecg_amplitude_features(
    raw: np.ndarray,
    clean: np.ndarray,
    fs: float,
):
    f = {}

    add_statistics(f, "edf_ecg_raw", raw, include_shape=True)
    add_statistics(f, "edf_ecg_clean", clean, include_shape=True)

    rms = safe_rms(clean)
    f["edf_ecg_clean__crest_factor"] = (
        float(np.max(np.abs(clean)) / rms) if np.isfinite(rms) and rms > EPS else np.nan
    )
    f["edf_ecg_clean__zero_crossing_rate"] = zero_crossing_rate(clean)

    # Baseline wander proxy
    baseline = butter_filter(
        raw,
        fs,
        low_hz=None,
        high_hz=min(0.5, fs / 2 - 0.1),
        order=3,
    )
    add_statistics(f, "edf_ecg_baseline", baseline, include_shape=False)
    f["edf_ecg_quality__baseline_rms"] = safe_rms(baseline)
    f["edf_ecg_quality__baseline_to_signal_ratio"] = (
        safe_rms(baseline) / max(safe_rms(clean), EPS)
    )

    return f


def extract_ecg_quality_features(
    raw: np.ndarray,
    clean: np.ndarray,
    qrs: np.ndarray,
    fs: float,
):
    f = {}

    finite = np.isfinite(raw)
    f["edf_ecg_quality__missing_rate"] = float(1.0 - np.mean(finite))

    finite_raw = raw[finite]
    if len(finite_raw):
        p001, p999 = np.percentile(finite_raw, [0.1, 99.9])
        clip_tol = max((p999 - p001) * 0.001, EPS)
        near_low = np.abs(finite_raw - np.min(finite_raw)) <= clip_tol
        near_high = np.abs(finite_raw - np.max(finite_raw)) <= clip_tol
        f["edf_ecg_quality__clipping_rate"] = float(
            np.mean(near_low | near_high)
        )
    else:
        f["edf_ecg_quality__clipping_rate"] = np.nan

    if len(raw) > 1:
        dif = np.abs(np.diff(raw))
        f["edf_ecg_quality__flatline_rate"] = float(np.mean(dif <= EPS))
    else:
        f["edf_ecg_quality__flatline_rate"] = np.nan

    signal_power = np.mean(clean ** 2) if len(clean) else np.nan
    qrs_power = np.mean(qrs ** 2) if len(qrs) else np.nan
    residual = raw - clean
    noise_power = np.mean(residual ** 2) if len(residual) else np.nan

    f["edf_ecg_quality__signal_power"] = (
        float(signal_power) if np.isfinite(signal_power) else np.nan
    )
    f["edf_ecg_quality__qrs_power"] = (
        float(qrs_power) if np.isfinite(qrs_power) else np.nan
    )
    f["edf_ecg_quality__noise_power_proxy"] = (
        float(noise_power) if np.isfinite(noise_power) else np.nan
    )

    if (
        np.isfinite(signal_power)
        and np.isfinite(noise_power)
        and noise_power > EPS
    ):
        f["edf_ecg_quality__snr_db_proxy"] = float(
            10.0 * np.log10(signal_power / noise_power)
        )
    else:
        f["edf_ecg_quality__snr_db_proxy"] = np.nan

    return f


# =============================================================================
# Time-domain HRV
# =============================================================================

def extract_hrv_time_features(ps: PeakSeries):
    f = {}
    hr = ps.hr_bpm
    rr = ps.rri_ms

    add_statistics(f, "edf_ecg_hr_bpm", hr, include_shape=True)
    add_statistics(f, "edf_ecg_rri_ms", rr, include_shape=True)

    f["edf_ecg_total_beats"] = float(len(ps.peaks))
    f["edf_ecg_valid_rri_count"] = float(len(rr))

    if len(rr) < 3:
        for k in [
            "sdnn_ms", "rmssd_ms", "cv_rr", "cv_hr",
            "pnn20", "pnn30", "pnn50"
        ]:
            f[f"edf_ecg_hrv__{k}"] = np.nan
        return f

    # Standard sample SD for SDNN.
    sdnn = np.std(rr, ddof=1) if len(rr) >= 2 else np.nan
    diff_rr = np.diff(rr)

    rmssd = (
        np.sqrt(np.mean(diff_rr ** 2))
        if len(diff_rr)
        else np.nan
    )

    mean_rr = np.mean(rr)
    mean_hr = np.mean(hr)

    f["edf_ecg_hrv__mean_rr_ms"] = float(mean_rr)
    f["edf_ecg_hrv__mean_hr_bpm"] = float(mean_hr)
    f["edf_ecg_hrv__sdnn_ms"] = float(sdnn)
    f["edf_ecg_hrv__rmssd_ms"] = float(rmssd)
    f["edf_ecg_hrv__cv_rr"] = (
        float(sdnn / mean_rr) if mean_rr > EPS else np.nan
    )
    f["edf_ecg_hrv__cv_hr"] = (
        float(np.std(hr, ddof=1) / mean_hr)
        if len(hr) > 1 and mean_hr > EPS else np.nan
    )

    n = len(diff_rr)
    for threshold in (10, 20, 30, 40, 50):
        f[f"edf_ecg_hrv__pnn{threshold}"] = float(
            np.mean(np.abs(diff_rr) > threshold) * 100.0
        ) if n else np.nan

    return f


# =============================================================================
# Poincare / geometric HRV
# =============================================================================

def extract_poincare_features(rr_ms):
    f = {}
    rr = safe_float_array(rr_ms)

    keys = [
        "sd1_ms", "sd2_ms", "sd1_sd2_ratio",
        "ellipse_area_ms2", "triangular_index", "tinn_ms"
    ]

    if len(rr) < 4:
        for k in keys:
            f[f"edf_ecg_poincare__{k}"] = np.nan
        return f

    diff = np.diff(rr)

    sd1 = np.sqrt(0.5 * np.var(diff, ddof=1))
    var_rr = np.var(rr, ddof=1)
    sd2_sq = max(0.0, 2.0 * var_rr - 0.5 * np.var(diff, ddof=1))
    sd2 = np.sqrt(sd2_sq)

    f["edf_ecg_poincare__sd1_ms"] = float(sd1)
    f["edf_ecg_poincare__sd2_ms"] = float(sd2)
    f["edf_ecg_poincare__sd1_sd2_ratio"] = (
        float(sd1 / sd2) if sd2 > EPS else np.nan
    )
    f["edf_ecg_poincare__ellipse_area_ms2"] = float(np.pi * sd1 * sd2)

    # HRV triangular index using a conventional fixed ~7.8125 ms bin.
    bin_width = 1000.0 / 128.0
    lo = np.floor(np.min(rr) / bin_width) * bin_width
    hi = np.ceil(np.max(rr) / bin_width) * bin_width + bin_width
    edges = np.arange(lo, hi + bin_width, bin_width)
    if len(edges) >= 2:
        hist, _ = np.histogram(rr, bins=edges)
        max_bin = np.max(hist)
        f["edf_ecg_poincare__triangular_index"] = (
            float(len(rr) / max_bin) if max_bin > 0 else np.nan
        )
        nz = np.where(hist > 0)[0]
        if len(nz):
            f["edf_ecg_poincare__tinn_ms"] = float(
                edges[nz[-1] + 1] - edges[nz[0]]
            )
        else:
            f["edf_ecg_poincare__tinn_ms"] = np.nan
    else:
        f["edf_ecg_poincare__triangular_index"] = np.nan
        f["edf_ecg_poincare__tinn_ms"] = np.nan

    return f


# =============================================================================
# Entropy / DFA
# =============================================================================

def sample_entropy(x, m=2, r_ratio=0.2):
    x = safe_float_array(x)
    if len(x) <= m + 2:
        return np.nan

    sd = np.std(x)
    if sd <= EPS:
        return np.nan

    r = r_ratio * sd

    def count_matches(mm):
        templates = np.lib.stride_tricks.sliding_window_view(x, mm)
        count = 0
        for i in range(len(templates) - 1):
            d = np.max(
                np.abs(templates[i + 1:] - templates[i]),
                axis=1
            )
            count += int(np.sum(d <= r))
        return count

    b = count_matches(m)
    a = count_matches(m + 1)

    if b <= 0 or a <= 0:
        return np.nan

    return float(-np.log(a / b))


def approximate_entropy(x, m=2, r_ratio=0.2):
    """
    Conventional ApEn-style implementation using self matches.
    """
    x = safe_float_array(x)
    if len(x) <= m + 2:
        return np.nan

    sd = np.std(x)
    if sd <= EPS:
        return np.nan

    r = r_ratio * sd

    def phi(mm):
        templates = np.lib.stride_tricks.sliding_window_view(x, mm)
        logs = []
        for i in range(len(templates)):
            d = np.max(np.abs(templates - templates[i]), axis=1)
            c = np.mean(d <= r)
            if c <= 0:
                continue
            logs.append(np.log(c))
        return np.mean(logs) if logs else np.nan

    p1 = phi(m)
    p2 = phi(m + 1)

    if not np.isfinite(p1) or not np.isfinite(p2):
        return np.nan

    return float(p1 - p2)


def dfa_alpha(x):
    x = safe_float_array(x)
    if len(x) < 20:
        return np.nan

    y = np.cumsum(x - np.mean(x))
    max_scale = min(64, len(y) // 4)
    if max_scale < 4:
        return np.nan

    scales = np.unique(
        np.logspace(np.log10(4), np.log10(max_scale), num=10).astype(int)
    )

    valid_s = []
    flucts = []

    for s in scales:
        if s < 4 or len(y) < 2 * s:
            continue

        nseg = len(y) // s
        rms_segments = []

        for k in range(nseg):
            seg = y[k * s:(k + 1) * s]
            t = np.arange(s)
            coef = np.polyfit(t, seg, 1)
            trend = np.polyval(coef, t)
            rms_segments.append(np.sqrt(np.mean((seg - trend) ** 2)))

        if rms_segments:
            F = np.sqrt(np.mean(np.asarray(rms_segments) ** 2))
            if F > 0:
                valid_s.append(s)
                flucts.append(F)

    if len(valid_s) < 3:
        return np.nan

    alpha = np.polyfit(np.log10(valid_s), np.log10(flucts), 1)[0]
    return float(alpha)


def permutation_entropy(x, order=3):
    x = safe_float_array(x)
    if len(x) < order * 3:
        return np.nan

    windows = np.lib.stride_tricks.sliding_window_view(x, order)
    patterns = []
    for w in windows:
        patterns.append(tuple(np.argsort(w, kind="stable")))

    counts = {}
    for p in patterns:
        counts[p] = counts.get(p, 0) + 1

    probs = np.asarray(list(counts.values()), dtype=np.float64)
    probs /= np.sum(probs)

    H = -np.sum(probs * np.log2(probs + EPS))
    Hmax = np.log2(math.factorial(order))
    return float(H / Hmax) if Hmax > 0 else np.nan


def extract_complexity_features(rr_ms):
    rr = safe_float_array(rr_ms)
    f = {}

    f["edf_ecg_complexity__sample_entropy"] = sample_entropy(rr)
    f["edf_ecg_complexity__approximate_entropy"] = approximate_entropy(rr)
    f["edf_ecg_complexity__permutation_entropy"] = permutation_entropy(rr)
    f["edf_ecg_complexity__dfa_alpha1"] = dfa_alpha(rr)

    return f


# =============================================================================
# HR dynamics
# =============================================================================

def extract_hr_dynamic_features(ps: PeakSeries):
    f = {}
    hr = ps.hr_bpm
    times = ps.rri_times_sec

    if len(hr) < 4:
        for k in [
            "trend_slope_bpm_per_sec",
            "std_first_difference_bpm",
            "max_acceleration_bpm_per_sec",
            "max_deceleration_bpm_per_sec",
            "mean_acceleration_bpm_per_sec",
            "mean_deceleration_bpm_per_sec",
            "accel_event_count",
            "decel_event_count",
        ]:
            f[f"edf_ecg_hr_dynamic__{k}"] = np.nan
        return f

    f["edf_ecg_hr_dynamic__trend_slope_bpm_per_sec"] = safe_slope(
        hr, times
    )

    dt = np.diff(times)
    dhr = np.diff(hr)
    valid = dt > EPS
    dhrdt = dhr[valid] / dt[valid]

    add_statistics(
        f,
        "edf_ecg_hr_dynamic__hr_velocity_bpm_per_sec",
        dhrdt,
        include_shape=True,
    )

    f["edf_ecg_hr_dynamic__std_first_difference_bpm"] = (
        float(np.std(dhr, ddof=1)) if len(dhr) > 1 else np.nan
    )

    theta = max(3.0, 0.5 * np.std(hr, ddof=1))
    accel = dhrdt[dhrdt > theta]
    decel = dhrdt[dhrdt < -theta]

    f["edf_ecg_hr_dynamic__accel_event_count"] = float(len(accel))
    f["edf_ecg_hr_dynamic__decel_event_count"] = float(len(decel))
    f["edf_ecg_hr_dynamic__max_acceleration_bpm_per_sec"] = (
        float(np.max(accel)) if len(accel) else 0.0
    )
    f["edf_ecg_hr_dynamic__max_deceleration_bpm_per_sec"] = (
        float(np.abs(np.min(decel))) if len(decel) else 0.0
    )
    f["edf_ecg_hr_dynamic__mean_acceleration_bpm_per_sec"] = (
        float(np.mean(accel)) if len(accel) else 0.0
    )
    f["edf_ecg_hr_dynamic__mean_deceleration_bpm_per_sec"] = (
        float(np.abs(np.mean(decel))) if len(decel) else 0.0
    )

    # Rolling-ish local variability over a 5-beat span.
    if len(hr) >= 6:
        local_std = np.asarray(
            [np.std(hr[max(0, i - 2):min(len(hr), i + 3)])
             for i in range(len(hr))],
            dtype=np.float64
        )
        add_statistics(
            f,
            "edf_ecg_hr_dynamic__local_rolling_std_bpm",
            local_std,
            include_shape=False,
        )
    else:
        f["edf_ecg_hr_dynamic__local_rolling_std_bpm__mean"] = np.nan

    return f


# =============================================================================
# ECG morphology
# =============================================================================

def _local_extrema(segment, mode="max"):
    if len(segment) < 3:
        return None
    if mode == "max":
        idx = int(np.argmax(segment))
    elif mode == "min":
        idx = int(np.argmin(segment))
    elif mode == "abs":
        idx = int(np.argmax(np.abs(segment)))
    else:
        raise ValueError(mode)
    return idx


def _duration_by_threshold(
    wave,
    peak_idx,
    baseline,
    threshold_fraction=0.1,
    left_limit=0,
    right_limit=None,
):
    if right_limit is None:
        right_limit = len(wave) - 1

    amp = abs(wave[peak_idx] - baseline)
    if amp <= EPS:
        return np.nan, np.nan

    thr = threshold_fraction * amp

    left = peak_idx
    while left > left_limit and abs(wave[left - 1] - baseline) > thr:
        left -= 1

    right = peak_idx
    while right < right_limit and abs(wave[right + 1] - baseline) > thr:
        right += 1

    return left, right


def extract_ecg_morphology_features(ecg_clean, r_peaks, fs):
    f = {}

    if len(r_peaks) < 4:
        return f

    pre = int(0.20 * fs)
    post = int(0.35 * fs)
    beats = []

    R = []
    Q = []
    S = []
    QRS_area = []
    QRS_duration = []
    R_rise = []
    R_fall = []

    P_amp = []
    P_area = []
    P_duration = []

    T_amp = []
    T_area = []
    T_duration = []

    QT = []
    QTc_bazett = []
    QTc_fridericia = []

    for i, p in enumerate(r_peaks):
        left = p - pre
        right = p + post
        if left < 0 or right >= len(ecg_clean):
            continue

        beat = ecg_clean[left:right + 1]
        r_idx = pre
        beats.append(beat)

        baseline = np.median(
            beat[max(0, r_idx - int(0.18 * fs)):max(1, r_idx - int(0.12 * fs))]
        )

        # R
        r_amp = beat[r_idx] - baseline
        R.append(r_amp)

        # Q / S using local minima around R
        ql = max(0, r_idx - int(0.06 * fs))
        qr = r_idx
        sl = r_idx
        sr = min(len(beat), r_idx + int(0.06 * fs))

        q_idx = ql + _local_extrema(beat[ql:qr], mode="min") if qr > ql else r_idx
        s_idx = sl + _local_extrema(beat[sl:sr], mode="min") if sr > sl else r_idx

        Q.append(float(beat[q_idx] - baseline))
        S.append(float(beat[s_idx] - baseline))

        qrs_l = ql
        qrs_r = sr
        qrs_seg = beat[qrs_l:qrs_r + 1]
        QRS_area.append(float(np.trapezoid(np.abs(qrs_seg - baseline))))
        QRS_duration.append((qrs_r - qrs_l) / fs * 1000.0)

        # R rise/fall (time from threshold crossing to R)
        _, left_thr = _duration_by_threshold(
            beat, r_idx, baseline, threshold_fraction=0.1,
            left_limit=qrs_l, right_limit=r_idx
        )
        left_cross, _ = _duration_by_threshold(
            beat, r_idx, baseline, threshold_fraction=0.1,
            left_limit=qrs_l, right_limit=r_idx
        )
        _, right_cross = _duration_by_threshold(
            beat, r_idx, baseline, threshold_fraction=0.1,
            left_limit=r_idx, right_limit=qrs_r
        )
        if isinstance(left_cross, (int, np.integer)):
            R_rise.append((r_idx - left_cross) / fs * 1000.0)
        else:
            R_rise.append(np.nan)
        if isinstance(right_cross, (int, np.integer)):
            R_fall.append((right_cross - r_idx) / fs * 1000.0)
        else:
            R_fall.append(np.nan)

        # P-wave candidate: 120–40 ms before R
        p_l = max(0, r_idx - int(0.14 * fs))
        p_r = max(0, r_idx - int(0.04 * fs))
        if p_r > p_l + 2:
            p_seg = beat[p_l:p_r]
            p_idx_local = _local_extrema(p_seg, mode="abs")
            p_idx = p_l + p_idx_local
            p_amp = beat[p_idx] - baseline
            P_amp.append(float(p_amp))
            P_area.append(float(np.trapezoid(np.abs(p_seg - baseline))))
            pl, pr = _duration_by_threshold(
                beat, p_idx, baseline, 0.1, p_l, p_r - 1
            )
            if isinstance(pl, (int, np.integer)) and isinstance(pr, (int, np.integer)):
                P_duration.append((pr - pl) / fs * 1000.0)
            else:
                P_duration.append(np.nan)

        # T-wave candidate: 60–260 ms after R
        t_l = min(len(beat) - 1, r_idx + int(0.06 * fs))
        t_r = min(len(beat), r_idx + int(0.26 * fs))
        if t_r > t_l + 2:
            t_seg = beat[t_l:t_r]
            t_idx_local = _local_extrema(t_seg, mode="abs")
            t_idx = t_l + t_idx_local
            t_amp = beat[t_idx] - baseline
            T_amp.append(float(t_amp))
            T_area.append(float(np.trapezoid(np.abs(t_seg - baseline))))
            tl, tr = _duration_by_threshold(
                beat, t_idx, baseline, 0.1, t_l, t_r - 1
            )
            if isinstance(tl, (int, np.integer)) and isinstance(tr, (int, np.integer)):
                T_duration.append((tr - tl) / fs * 1000.0)
            else:
                T_duration.append(np.nan)

            # QT: Q onset proxy to T offset proxy
            q_on = qrs_l
            t_off = tr if isinstance(tr, (int, np.integer)) else t_idx
            qt = (t_off - q_on) / fs * 1000.0
            if 100.0 <= qt <= 800.0:
                QT.append(qt)

                if i + 1 < len(r_peaks):
                    rr_sec = (r_peaks[i + 1] - p) / fs
                    if rr_sec > 0:
                        QTc_bazett.append(qt / np.sqrt(rr_sec))
                        QTc_fridericia.append(qt / (rr_sec ** (1.0 / 3.0)))

    # Beat statistics
    add_statistics(f, "edf_ecg_morphology__r_amplitude", R, include_shape=True)
    add_statistics(f, "edf_ecg_morphology__q_amplitude", Q, include_shape=True)
    add_statistics(f, "edf_ecg_morphology__s_amplitude", S, include_shape=True)
    add_statistics(f, "edf_ecg_morphology__qrs_area", QRS_area, include_shape=True)
    add_statistics(f, "edf_ecg_morphology__qrs_duration_ms", QRS_duration, include_shape=False)
    add_statistics(f, "edf_ecg_morphology__r_rise_time_ms", R_rise, include_shape=False)
    add_statistics(f, "edf_ecg_morphology__r_fall_time_ms", R_fall, include_shape=False)

    add_statistics(f, "edf_ecg_morphology__p_amplitude", P_amp, include_shape=True)
    add_statistics(f, "edf_ecg_morphology__p_area", P_area, include_shape=False)
    add_statistics(f, "edf_ecg_morphology__p_duration_ms", P_duration, include_shape=False)

    add_statistics(f, "edf_ecg_morphology__t_amplitude", T_amp, include_shape=True)
    add_statistics(f, "edf_ecg_morphology__t_area", T_area, include_shape=False)
    add_statistics(f, "edf_ecg_morphology__t_duration_ms", T_duration, include_shape=False)

    add_statistics(f, "edf_ecg_morphology__qt_ms", QT, include_shape=False)
    add_statistics(f, "edf_ecg_morphology__qtc_bazett_ms", QTc_bazett, include_shape=False)
    add_statistics(f, "edf_ecg_morphology__qtc_fridericia_ms", QTc_fridericia, include_shape=False)

    # R peak sharpness proxy
    sharpness = []
    for amp, rt, ft in zip(R, R_rise, R_fall):
        denom = max((rt + ft) / 2.0, 1e-6)
        sharpness.append(abs(amp) / denom)
    add_statistics(f, "edf_ecg_morphology__r_peak_sharpness", sharpness, include_shape=False)

    # Ratios
    mr = safe_mean(R)
    mqrs = safe_mean(QRS_area)
    mp = safe_mean(P_amp)
    mt = safe_mean(T_amp)

    f["edf_ecg_morphology__r_amp_qrs_area_ratio"] = (
        mr / mqrs if np.isfinite(mr) and np.isfinite(mqrs) and abs(mqrs) > EPS else np.nan
    )
    f["edf_ecg_morphology__t_amp_r_amp_ratio"] = (
        mt / mr if np.isfinite(mr) and abs(mr) > EPS and np.isfinite(mt) else np.nan
    )
    f["edf_ecg_morphology__p_amp_r_amp_ratio"] = (
        mp / mr if np.isfinite(mr) and abs(mr) > EPS and np.isfinite(mp) else np.nan
    )

    # Beat template similarity
    if len(beats) >= 4:
        mat = np.asarray(beats, dtype=np.float64)
        template = np.median(mat, axis=0)
        corrs = []
        dists = []

        for beat in mat:
            c = safe_correlation(beat, template)
            if np.isfinite(c):
                corrs.append(c)
            dists.append(
                float(np.sqrt(np.mean((beat - template) ** 2)))
            )

        add_statistics(
            f,
            "edf_ecg_morphology__beat_template_corr",
            corrs,
            include_shape=True,
        )
        add_statistics(
            f,
            "edf_ecg_morphology__beat_template_rmse",
            dists,
            include_shape=False,
        )
        f["edf_ecg_morphology__low_template_corr_ratio"] = (
            float(np.mean(np.asarray(corrs) < 0.90))
            if corrs else np.nan
        )
    else:
        f["edf_ecg_morphology__low_template_corr_ratio"] = np.nan

    return f


# =============================================================================
# Generic PSD / spectral descriptors
# =============================================================================

def spectral_features(
    x,
    fs,
    prefix,
    bands: list[tuple[str, float, float]] | None = None,
    nperseg_seconds=2.0,
):
    fdict = {}
    x = safe_float_array(x)

    if len(x) < MIN_SPECTRAL or fs <= 0:
        return fdict

    nperseg = min(len(x), max(16, int(nperseg_seconds * fs)))

    freq, psd = signal.welch(
        x - np.mean(x),
        fs=fs,
        window="hann",
        nperseg=nperseg,
        detrend="constant",
    )

    # Remove DC only if present as exact 0.
    mask_nonzero = freq > 0
    freq = freq[mask_nonzero]
    psd = psd[mask_nonzero]

    if len(freq) == 0 or np.sum(psd) <= EPS:
        return fdict

    total = np.trapezoid(psd, freq)
    total = float(total)

    peak_idx = int(np.argmax(psd))
    dominant = float(freq[peak_idx])

    prob = psd / max(np.sum(psd), EPS)
    spectral_entropy = float(
        -np.sum(prob * np.log2(prob + EPS)) / np.log2(len(prob))
    ) if len(prob) > 1 else np.nan

    centroid = float(np.sum(freq * psd) / np.sum(psd))
    bandwidth = float(
        np.sqrt(
            np.sum(((freq - centroid) ** 2) * psd)
            / np.sum(psd)
        )
    )

    geometric = float(
        np.exp(np.mean(np.log(psd + EPS)))
    )
    arithmetic = float(np.mean(psd))
    flatness = geometric / arithmetic if arithmetic > EPS else np.nan

    cum = np.cumsum(psd)
    cum /= max(cum[-1], EPS)

    def edge(pct):
        idx = np.where(cum >= pct)[0]
        return float(freq[idx[0]]) if len(idx) else float(freq[-1])

    fdict[f"{prefix}__total_power"] = total
    fdict[f"{prefix}__dominant_freq_hz"] = dominant
    fdict[f"{prefix}__spectral_entropy"] = spectral_entropy
    fdict[f"{prefix}__spectral_centroid_hz"] = centroid
    fdict[f"{prefix}__spectral_bandwidth_hz"] = bandwidth
    fdict[f"{prefix}__spectral_flatness"] = flatness
    fdict[f"{prefix}__sef50_hz"] = edge(0.50)
    fdict[f"{prefix}__sef90_hz"] = edge(0.90)
    fdict[f"{prefix}__sef95_hz"] = edge(0.95)

    if bands:
        bp = {}
        for name, low, high in bands:
            m = (freq >= low) & (freq < high)
            if np.any(m):
                val = float(np.trapezoid(psd[m], freq[m]))
            else:
                val = 0.0
            bp[name] = val
            fdict[f"{prefix}__band_power_{name}"] = val
            fdict[f"{prefix}__rel_power_{name}"] = (
                val / total if total > EPS else np.nan
            )

        if "lf" in bp and "hf" in bp:
            fdict[f"{prefix}__lf_hf_ratio"] = (
                bp["lf"] / bp["hf"] if bp["hf"] > EPS else np.nan
            )

    return fdict


def extract_ecg_spectral_features(ecg_clean, fs):
    bands = [
        ("vlf", 0.04, 0.50),
        ("lf", 0.50, 2.0),
        ("hf", 2.0, 8.0),
        ("qrs_band", 8.0, 35.0),
    ]
    return spectral_features(
        ecg_clean,
        fs,
        "edf_ecg_spectral",
        bands=bands,
        nperseg_seconds=2.0,
    )


# =============================================================================
# HRV frequency-domain features
# =============================================================================

def interpolate_rr_tachogram(rr_ms, rr_times_sec, fs_out=HRV_INTERP_FS):
    rr_ms = safe_float_array(rr_ms)
    times = safe_float_array(rr_times_sec)

    n = min(len(rr_ms), len(times))
    rr_ms = rr_ms[:n]
    times = times[:n]

    if n < 5 or times[-1] <= times[0]:
        return np.array([]), np.array([])

    # Remove duplicated / non-increasing timestamps.
    order = np.argsort(times)
    times = times[order]
    rr_ms = rr_ms[order]

    unique = np.r_[True, np.diff(times) > EPS]
    times = times[unique]
    rr_ms = rr_ms[unique]

    if len(times) < 5:
        return np.array([]), np.array([])

    t = np.arange(times[0], times[-1], 1.0 / fs_out)
    if len(t) < 16:
        return np.array([]), np.array([])

    rr_interp = np.interp(t, times, rr_ms)
    return t, rr_interp


def extract_hrv_frequency_features(ps: PeakSeries):
    f = {}
    t, tach = interpolate_rr_tachogram(
        ps.rri_ms,
        ps.rri_times_sec,
        HRV_INTERP_FS,
    )

    if len(t) < 32:
        for k in [
            "vlf_power", "lf_power", "hf_power",
            "lf_hf_ratio", "total_power",
            "lf_nu", "hf_nu",
        ]:
            f[f"edf_ecg_hrv_spectral__{k}"] = np.nan
        return f

    freq, psd = signal.welch(
        tach - np.mean(tach),
        fs=HRV_INTERP_FS,
        window="hann",
        nperseg=min(len(tach), int(64 * HRV_INTERP_FS)),
        detrend="constant",
    )

    mask = freq > 0
    freq = freq[mask]
    psd = psd[mask]

    def power(lo, hi):
        m = (freq >= lo) & (freq < hi)
        return float(np.trapezoid(psd[m], freq[m])) if np.any(m) else 0.0

    vlf = power(0.0033, 0.04)
    lf = power(0.04, 0.15)
    hf = power(0.15, 0.40)
    total = vlf + lf + hf

    f["edf_ecg_hrv_spectral__vlf_power"] = vlf
    f["edf_ecg_hrv_spectral__lf_power"] = lf
    f["edf_ecg_hrv_spectral__hf_power"] = hf
    f["edf_ecg_hrv_spectral__total_power"] = total

    f["edf_ecg_hrv_spectral__lf_hf_ratio"] = (
        lf / hf if hf > EPS else np.nan
    )

    denom = lf + hf
    f["edf_ecg_hrv_spectral__lf_nu"] = (
        100.0 * lf / denom if denom > EPS else np.nan
    )
    f["edf_ecg_hrv_spectral__hf_nu"] = (
        100.0 * hf / denom if denom > EPS else np.nan
    )

    return f


# =============================================================================
# Accelerometer
# =============================================================================

def extract_activity_bouts(active_mask, fs, min_duration_sec=ACTIVITY_MIN_BOUT_SEC):
    active = np.asarray(active_mask, dtype=bool)
    if len(active) == 0:
        return np.array([])

    d = np.diff(active.astype(np.int8))
    starts = list(np.where(d == 1)[0] + 1)
    ends = list(np.where(d == -1)[0] + 1)

    if active[0]:
        starts.insert(0, 0)
    if active[-1]:
        ends.append(len(active))

    durations = []
    for s, e in zip(starts, ends):
        dur = (e - s) / fs
        if dur >= min_duration_sec:
            durations.append(dur)

    return np.asarray(durations, dtype=np.float64)


def extract_autocorrelation_features(x, fs, prefix):
    f = {}
    x = safe_float_array(x)

    if len(x) < max(16, int(fs * 2)):
        return f

    x = x - np.mean(x)
    ac = signal.correlate(x, x, mode="full", method="auto")
    ac = ac[len(ac) // 2:]
    if ac[0] <= EPS:
        return f

    ac = ac / ac[0]

    min_lag = max(1, int(0.20 * fs))
    max_lag = min(len(ac) - 1, int(5.0 * fs))
    if max_lag <= min_lag:
        return f

    segment = ac[min_lag:max_lag]
    peaks, props = signal.find_peaks(segment, prominence=0.05)

    if len(peaks):
        j = peaks[np.argmax(segment[peaks])]
        lag_samples = min_lag + j
        f[f"{prefix}__autocorr_peak_value"] = float(ac[lag_samples])
        f[f"{prefix}__autocorr_peak_lag_sec"] = float(lag_samples / fs)
        f[f"{prefix}__periodicity_strength"] = float(ac[lag_samples])
        f[f"{prefix}__autocorr_peak_count"] = float(len(peaks))
    else:
        f[f"{prefix}__autocorr_peak_value"] = 0.0
        f[f"{prefix}__autocorr_peak_lag_sec"] = np.nan
        f[f"{prefix}__periodicity_strength"] = 0.0
        f[f"{prefix}__autocorr_peak_count"] = 0.0

    return f


def extract_accelerometer_features(ax, ay, az, fs):
    f = {}

    n = min(len(ax), len(ay), len(az))
    if n < MIN_STATS or fs <= 0:
        return f, np.array([])

    ax = np.asarray(ax[:n], dtype=np.float64)
    ay = np.asarray(ay[:n], dtype=np.float64)
    az = np.asarray(az[:n], dtype=np.float64)

    # ---- Auto-align to ENU frame using gravity vector ----
    acc_3d = np.column_stack([ax, ay, az])
    acc_enu, _, R, align_info = _align_to_enu(acc_3d, fs)
    ax, ay, az = acc_enu.T

    # Store alignment metadata
    f["edf_acc__align_R"] = R.flatten()
    gs = align_info.get('gravity_sensor', np.array([np.nan, np.nan, np.nan]))
    f["edf_acc__align_gravity_sensor_x"] = gs[0]
    f["edf_acc__align_gravity_sensor_y"] = gs[1]
    f["edf_acc__align_gravity_sensor_z"] = gs[2]
    f["edf_acc__align_static_ratio"] = align_info.get('static_ratio', np.nan)
    f["edf_acc__align_method"] = 'gravity_static'
    if 'warning' in align_info:
        f["edf_acc__align_warning"] = 1.0
    # ------------------------------------------------------

    add_statistics(f, "edf_acc_x", ax, include_shape=True)
    add_statistics(f, "edf_acc_y", ay, include_shape=True)
    add_statistics(f, "edf_acc_z", az, include_shape=True)

    mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    add_statistics(f, "edf_acc_magnitude", mag, include_shape=True)

    dynamic = butter_filter(
        mag,
        fs,
        low_hz=0.25,
        high_hz=min(10.0, fs / 2 - 0.2),
        order=3,
    )
    add_statistics(f, "edf_acc_dynamic_magnitude", dynamic, include_shape=True)

    f["edf_acc__sma"] = float(
        np.mean(np.abs(ax) + np.abs(ay) + np.abs(az))
    )
    f["edf_acc__vector_magnitude_mean"] = float(np.mean(mag))
    f["edf_acc__vector_magnitude_rms"] = safe_rms(mag)
    f["edf_acc__magnitude_crest_factor"] = (
        float(np.max(np.abs(mag)) / max(safe_rms(mag), EPS))
    )

    # Jerk
    dt = 1.0 / fs
    jx = np.gradient(ax, dt)
    jy = np.gradient(ay, dt)
    jz = np.gradient(az, dt)
    jmag = np.sqrt(jx ** 2 + jy ** 2 + jz ** 2)

    add_statistics(f, "edf_acc_jerk_x", jx, include_shape=True)
    add_statistics(f, "edf_acc_jerk_y", jy, include_shape=True)
    add_statistics(f, "edf_acc_jerk_z", jz, include_shape=True)
    add_statistics(f, "edf_acc_jerk_magnitude", jmag, include_shape=True)

    # Activity detection with gravity-centered magnitude.
    dynamic_mag = np.abs(mag - np.median(mag))

    on = ACTIVITY_ON_THRESHOLD_MG
    off = ACTIVITY_OFF_THRESHOLD_MG

    state = np.zeros(n, dtype=bool)
    current = False
    for i, val in enumerate(dynamic_mag):
        if current:
            if val < off:
                current = False
        else:
            if val > on:
                current = True
        state[i] = current

    bout_durations = extract_activity_bouts(state, fs)

    active_ratio = np.mean(state)

    f["edf_acc__active_ratio"] = float(active_ratio)
    f["edf_acc__stationary_ratio"] = float(1.0 - active_ratio)
    f["edf_acc__activity_bout_count"] = float(len(bout_durations))
    f["edf_acc__total_active_duration_sec"] = float(np.sum(bout_durations))
    f["edf_acc__mean_bout_duration_sec"] = safe_mean(bout_durations)
    f["edf_acc__median_bout_duration_sec"] = float(np.median(bout_durations)) if len(bout_durations) else np.nan
    f["edf_acc__min_bout_duration_sec"] = float(np.min(bout_durations)) if len(bout_durations) else np.nan
    f["edf_acc__max_bout_duration_sec"] = float(np.max(bout_durations)) if len(bout_durations) else np.nan

    if len(bout_durations) >= 2:
        f["edf_acc__bout_duration_cv"] = (
            safe_std(bout_durations, ddof=1) / safe_mean(bout_durations)
            if safe_mean(bout_durations) > EPS else np.nan
        )
    else:
        f["edf_acc__bout_duration_cv"] = np.nan

    # Peaks
    peak_distance = max(1, int(0.2 * fs))
    pks, props = signal.find_peaks(
        dynamic_mag,
        height=on,
        distance=peak_distance,
        prominence=max(1.0, 0.1 * on),
    )
    f["edf_acc__peak_count"] = float(len(pks))
    f["edf_acc__peak_rate_per_sec"] = (
        float(len(pks) / (n / fs)) if n else np.nan
    )
    if len(pks):
        f["edf_acc__mean_peak_height_mg"] = float(
            np.mean(props["peak_heights"])
        )
        f["edf_acc__mean_peak_prominence_mg"] = float(
            np.mean(props["prominences"])
        )
        f["edf_acc__max_peak_prominence_mg"] = float(
            np.max(props["prominences"])
        )
        if len(pks) > 1:
            f["edf_acc__mean_peak_interval_sec"] = float(
                np.mean(np.diff(pks) / fs)
            )
            f["edf_acc__peak_interval_cv"] = float(
                np.std(np.diff(pks) / fs, ddof=1)
                / max(np.mean(np.diff(pks) / fs), EPS)
            )
        else:
            f["edf_acc__mean_peak_interval_sec"] = np.nan
            f["edf_acc__peak_interval_cv"] = np.nan
    else:
        f["edf_acc__mean_peak_height_mg"] = 0.0
        f["edf_acc__mean_peak_prominence_mg"] = 0.0
        f["edf_acc__max_peak_prominence_mg"] = 0.0
        f["edf_acc__mean_peak_interval_sec"] = np.nan
        f["edf_acc__peak_interval_cv"] = np.nan

    # Cross-axis correlations.
    f["edf_acc__corr_xy"] = safe_correlation(ax, ay)
    f["edf_acc__corr_yz"] = safe_correlation(ay, az)
    f["edf_acc__corr_zx"] = safe_correlation(az, ax)

    # Covariances
    for name, a, b in [
        ("xy", ax, ay), ("yz", ay, az), ("zx", az, ax)
    ]:
        c = np.cov(a, b, ddof=1)
        f[f"edf_acc__cov_{name}"] = float(c[0, 1])

    # PCA
    try:
        X = np.column_stack([ax, ay, az])
        Xc = X - np.mean(X, axis=0)
        cov = np.cov(Xc, rowvar=False, ddof=1)
        eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
        eigvals = np.maximum(eigvals, 0.0)
        total = np.sum(eigvals)

        for i in range(3):
            f[f"edf_acc__pca_eigenvalue{i+1}"] = float(eigvals[i])

        if total > EPS:
            for i in range(3):
                f[f"edf_acc__pc{i+1}_evr"] = float(eigvals[i] / total)
            f["edf_acc__anisotropy"] = float(
                eigvals[0] / max(eigvals[-1], EPS)
            )
            f["edf_acc__pca_pc1_pc2_ratio"] = float(
                eigvals[0] / max(eigvals[1], EPS)
            )
        else:
            for i in range(3):
                f[f"edf_acc__pc{i+1}_evr"] = np.nan
            f["edf_acc__anisotropy"] = np.nan
            f["edf_acc__pca_pc1_pc2_ratio"] = np.nan
    except Exception:
        for i in range(3):
            f[f"edf_acc__pca_eigenvalue{i+1}"] = np.nan
            f[f"edf_acc__pc{i+1}_evr"] = np.nan
        f["edf_acc__anisotropy"] = np.nan
        f["edf_acc__pca_pc1_pc2_ratio"] = np.nan

    # Acc spectral
    bands = [
        ("very_low", 0.04, 0.5),
        ("low", 0.5, 1.5),
        ("mid", 1.5, 3.0),
        ("high", 3.0, min(10.0, fs / 2.0)),
    ]
    f.update(
        spectral_features(
            dynamic,
            fs,
            "edf_acc_spectral",
            bands=bands,
            nperseg_seconds=4.0,
        )
    )

    f.update(
        extract_autocorrelation_features(
            dynamic,
            fs,
            "edf_acc"
        )
    )

    # Axis-specific spectral dominant frequency.
    for axis_name, axis_data in [
        ("x", ax), ("y", ay), ("z", az)
    ]:
        sf = spectral_features(
            axis_data,
            fs,
            f"edf_acc_{axis_name}_spectral",
            bands=None,
            nperseg_seconds=4.0,
        )
        f.update(sf)

    return f, mag


# =============================================================================
# Multimodal ECG × Accelerometer
# =============================================================================

def resample_hr_activity(
    ps: PeakSeries,
    acc_mag,
    fs_acc,
    duration_sec,
    out_fs=1.0,
):
    if len(ps.hr_bpm) < 2:
        return np.array([]), np.array([]), np.array([])

    t_common = np.arange(0, duration_sec, 1.0 / out_fs)
    if len(t_common) < 6:
        return np.array([]), np.array([]), np.array([])

    hr_t = ps.rri_times_sec
    hr = ps.hr_bpm

    hr_1 = np.interp(
        t_common,
        hr_t,
        hr,
        left=hr[0],
        right=hr[-1],
    )

    activity = np.empty(len(t_common), dtype=np.float64)

    for i, t in enumerate(t_common):
        a = int(t * fs_acc)
        b = int((t + 1.0 / out_fs) * fs_acc)
        chunk = acc_mag[a:b]
        activity[i] = np.std(chunk) if len(chunk) > 1 else 0.0

    return t_common, hr_1, activity


def extract_multimodal_features(
    ps: PeakSeries,
    acc_mag,
    fs_acc,
    ecg_clean,
    fs_ecg,
):
    f = {}

    if len(ps.hr_bpm) < 4 or len(acc_mag) < int(2 * fs_acc):
        return f

    duration = min(
        len(ecg_clean) / fs_ecg,
        len(acc_mag) / fs_acc,
    )

    t, hr, activity = resample_hr_activity(
        ps,
        acc_mag,
        fs_acc,
        duration,
        out_fs=1.0,
    )

    if len(t) < 6:
        return f

    f["edf_multi__hr_activity_corr"] = safe_correlation(hr, activity)

    # Lagged cross-correlation over 0–10 s.
    best_corr = -np.inf
    best_lag = np.nan

    max_lag = min(10, max(0, len(t) // 3))

    for lag in range(max_lag + 1):
        if lag == 0:
            c = safe_correlation(activity, hr)
        else:
            c = safe_correlation(activity[:-lag], hr[lag:])

        if np.isfinite(c) and c > best_corr:
            best_corr = c
            best_lag = float(lag)

    f["edf_multi__hr_activity_best_lag_sec"] = best_lag
    f["edf_multi__hr_activity_max_lagged_corr"] = (
        float(best_corr) if np.isfinite(best_corr) else np.nan
    )

    # Full signed range summary over both directions.
    lag_corrs = []
    lag_values = np.arange(-max_lag, max_lag + 1)

    for lag in lag_values:
        if lag < 0:
            c = safe_correlation(activity[-lag:], hr[:lag])
        elif lag == 0:
            c = safe_correlation(activity, hr)
        else:
            c = safe_correlation(activity[:-lag], hr[lag:])
        lag_corrs.append(c)

    lag_corrs = np.asarray(lag_corrs, dtype=np.float64)
    if np.any(np.isfinite(lag_corrs)):
        j = np.nanargmax(lag_corrs)
        f["edf_multi__crosscorr_peak_signed"] = float(lag_corrs[j])
        f["edf_multi__crosscorr_peak_lag_signed_sec"] = float(lag_values[j])
        f["edf_multi__crosscorr_abs_max"] = float(
            np.nanmax(np.abs(lag_corrs))
        )
    else:
        f["edf_multi__crosscorr_peak_signed"] = np.nan
        f["edf_multi__crosscorr_peak_lag_signed_sec"] = np.nan
        f["edf_multi__crosscorr_abs_max"] = np.nan

    # Movement onset response: activity z-score peaks.
    if np.std(activity) > EPS:
        peaks, props = signal.find_peaks(
            activity,
            height=np.mean(activity) + np.std(activity),
            distance=max(1, 3),
        )
    else:
        peaks = np.array([], dtype=np.int64)

    responses = []
    recovery_times = []
    recovery_slopes = []

    for p in peaks:
        pre_a = activity[max(0, p - 3):p]
        if len(pre_a) == 0:
            continue
        baseline_activity = np.mean(pre_a)

        pre_hr = np.mean(hr[max(0, p - 3):p])
        peak_hr = hr[p]
        response = peak_hr - pre_hr
        responses.append(response)

        # Recovery toward pre-HR within subsequent 10 s.
        target = pre_hr
        start = p
        end = min(len(hr), p + 11)
        rec_idx = None

        if end > start + 1:
            for j in range(start + 1, end):
                if abs(hr[j] - target) <= 0.05 * max(abs(response), 1.0):
                    rec_idx = j
                    break

        if rec_idx is not None:
            recovery_times.append(float(rec_idx - p))
        else:
            recovery_times.append(np.nan)

        if end - p >= 3:
            k = np.arange(p, end, dtype=np.float64)
            recovery_slopes.append(safe_slope(hr[p:end], k))

    add_statistics(
        f,
        "edf_multi__hr_response_to_movement_bpm",
        responses,
        include_shape=False,
    )
    add_statistics(
        f,
        "edf_multi__hr_recovery_time_sec",
        recovery_times,
        include_shape=False,
    )
    add_statistics(
        f,
        "edf_multi__hr_recovery_slope_bpm_per_sec",
        recovery_slopes,
        include_shape=False,
    )

    # Artifact proxy.
    # Compare high-frequency residual / clean ECG variability with motion activity.
    clean_var_1hz = []
    baseline_1hz = []

    for tc in t:
        a = int(tc * fs_ecg)
        b = int((tc + 1) * fs_ecg)
        chunk = ecg_clean[a:b]
        clean_var_1hz.append(np.std(chunk) if len(chunk) > 1 else np.nan)

        raw_chunk = ecg_clean[a:b]
        if len(raw_chunk) > 3:
            baseline_1hz.append(
                np.std(
                    butter_filter(
                        raw_chunk,
                        fs_ecg,
                        high_hz=min(0.5, fs_ecg / 2 - 0.1)
                    )
                )
            )
        else:
            baseline_1hz.append(np.nan)

    clean_var_1hz = np.asarray(clean_var_1hz)
    baseline_1hz = np.asarray(baseline_1hz)

    f["edf_multi__movement_artifact_index"] = safe_correlation(
        activity,
        clean_var_1hz
    )
    f["edf_multi__movement_baseline_wander_corr"] = safe_correlation(
        activity,
        baseline_1hz
    )

    # Coherence between activity and HR.
    try:
        nperseg = min(len(hr), 16)
        if nperseg >= 8:
            cf, coh = signal.coherence(
                activity - np.mean(activity),
                hr - np.mean(hr),
                fs=1.0,
                nperseg=nperseg,
            )
            valid = cf > 0
            cf = cf[valid]
            coh = coh[valid]
            if len(coh):
                f["edf_multi__coherence_mean"] = float(np.mean(coh))
                f["edf_multi__coherence_max"] = float(np.max(coh))
                f["edf_multi__coherence_peak_freq_hz"] = float(
                    cf[np.argmax(coh)]
                )
            else:
                f["edf_multi__coherence_mean"] = np.nan
                f["edf_multi__coherence_max"] = np.nan
                f["edf_multi__coherence_peak_freq_hz"] = np.nan
        else:
            raise ValueError
    except Exception:
        f["edf_multi__coherence_mean"] = np.nan
        f["edf_multi__coherence_max"] = np.nan
        f["edf_multi__coherence_peak_freq_hz"] = np.nan

    # Mutual information proxy using quantized bins.
    f["edf_multi__mutual_information_activity_hr"] = mutual_information(
        activity, hr, bins=8
    )

    return f


def mutual_information(x, y, bins=8):
    x = safe_float_array(x)
    y = safe_float_array(y)
    n = min(len(x), len(y))
    if n < 10:
        return np.nan

    x = x[:n]
    y = y[:n]

    try:
        hx, edges_x = np.histogram(x, bins=bins)
        hy, edges_y = np.histogram(y, bins=bins)
        hxy, _, _ = np.histogram2d(x, y, bins=[edges_x, edges_y])

        pxy = hxy / max(np.sum(hxy), 1.0)
        px = np.sum(pxy, axis=1, keepdims=True)
        py = np.sum(pxy, axis=0, keepdims=True)

        valid = pxy > 0
        mi = np.sum(
            pxy[valid]
            * np.log(
                pxy[valid]
                / (px @ py)[valid]
            )
        )
        return float(mi)
    except Exception:
        return np.nan


# =============================================================================
# Window variability
# =============================================================================

def extract_window_features(
    ps: PeakSeries,
    acc_mag,
    fs_acc,
    window_sec,
    duration_sec,
):
    f = {}

    if duration_sec < window_sec * 3 or len(ps.hr_bpm) < 5:
        return f

    nwin = int(duration_sec // window_sec)
    if nwin < 3:
        return f

    hr_means = []
    rmssds = []
    activities = []

    hr_times = ps.rri_times_sec

    for w in range(nwin):
        start = w * window_sec
        end = (w + 1) * window_sec

        mask = (hr_times >= start) & (hr_times < end)
        rr_local = ps.rri_ms[mask]
        hr_local = ps.hr_bpm[mask]

        if len(hr_local) >= 2:
            hr_means.append(np.mean(hr_local))
        else:
            hr_means.append(np.nan)

        if len(rr_local) >= 3:
            rmssds.append(
                np.sqrt(np.mean(np.diff(rr_local) ** 2))
            )
        else:
            rmssds.append(np.nan)

        a = int(start * fs_acc)
        b = int(end * fs_acc)
        chunk = acc_mag[a:b]

        activities.append(
            np.std(chunk) if len(chunk) > 1 else np.nan
        )

    series = {
        "hr_mean": np.asarray(hr_means),
        "rmssd": np.asarray(rmssds),
        "activity": np.asarray(activities),
    }

    for name, arr in series.items():
        v = safe_float_array(arr)
        prefix = f"edf_window_{int(window_sec)}s__{name}"

        if len(v) >= 2:
            mean = np.mean(v)
            std = np.std(v, ddof=1)
            f[f"{prefix}__mean"] = float(mean)
            f[f"{prefix}__std"] = float(std)
            f[f"{prefix}__var"] = float(std ** 2)
            f[f"{prefix}__cv"] = (
                float(std / mean) if abs(mean) > EPS else np.nan
            )
            f[f"{prefix}__min"] = float(np.min(v))
            f[f"{prefix}__max"] = float(np.max(v))
            f[f"{prefix}__range"] = float(np.ptp(v))
            f[f"{prefix}__q25"] = float(np.percentile(v, 25))
            f[f"{prefix}__q75"] = float(np.percentile(v, 75))

            x = np.arange(len(v), dtype=np.float64) * window_sec
            f[f"{prefix}__trend_slope_per_sec"] = safe_slope(v, x)
            f[f"{prefix}__first_last_change"] = (
                float(v[-1] - v[0])
            )
        else:
            for suffix in [
                "mean", "std", "var", "cv",
                "min", "max", "range",
                "q25", "q75",
                "trend_slope_per_sec",
                "first_last_change",
            ]:
                f[f"{prefix}__{suffix}"] = np.nan

    return f


# =============================================================================
# Master extraction
# =============================================================================

def extract_edf_features(edf_path: Path | str) -> dict:
    d = load_edf_file(edf_path)
    signals = d["signals"]
    rates = d["sample_rates"]
    units = d["units"]

    f = {
        "edf__total_duration_sec": d["total_duration_sec"],
        "edf__n_records": d["n_records"],
        "edf__record_duration_sec": d["record_duration_sec"],
    }

    # Signal metadata
    for label, arr in signals.items():
        key = label.lower().replace(" ", "_")
        f[f"edf_signal__{key}__sample_rate_hz"] = rates[label]
        f[f"edf_signal__{key}__n_samples"] = len(arr)
        f[f"edf_signal__{key}__unit"] = units[label]

    # -------------------------------------------------------------------------
    # ECG
    # -------------------------------------------------------------------------
    ecg_clean = np.array([])
    ecg_qrs = np.array([])
    ps = PeakSeries(
        peaks=np.array([], dtype=np.int64),
        rri_sec=np.array([]),
        rri_ms=np.array([]),
        hr_bpm=np.array([]),
        rri_times_sec=np.array([]),
    )
    fs_ecg = 250.0

    if "ECG" in signals:
        ecg_raw = signals["ECG"]
        fs_ecg = rates["ECG"]

        ecg_clean, ecg_qrs = preprocess_ecg(ecg_raw, fs_ecg)
        r_peaks = detect_r_peaks(ecg_clean, ecg_qrs, fs_ecg)
        ps = build_peak_series(r_peaks, fs_ecg)

        f.update(
            extract_ecg_amplitude_features(
                ecg_raw, ecg_clean, fs_ecg
            )
        )
        f.update(extract_ecg_quality_features(
            ecg_raw, ecg_clean, ecg_qrs, fs_ecg
        ))
        f.update(extract_hrv_time_features(ps))
        f.update(extract_poincare_features(ps.rri_ms))
        f.update(extract_complexity_features(ps.rri_ms))
        f.update(extract_hr_dynamic_features(ps))
        f.update(
            extract_ecg_morphology_features(
                ecg_clean,
                ps.peaks,
                fs_ecg,
            )
        )
        f.update(extract_ecg_spectral_features(ecg_clean, fs_ecg))
        f.update(extract_hrv_frequency_features(ps))

        f["edf_ecg__r_peak_count"] = float(len(ps.peaks))
        f["edf_ecg__r_peak_rate_per_sec"] = (
            float(len(ps.peaks) / (len(ecg_raw) / fs_ecg))
            if len(ecg_raw) else np.nan
        )

    # -------------------------------------------------------------------------
    # Accelerometer
    # -------------------------------------------------------------------------
    acc_mag = np.array([])
    fs_acc = 25.0

    if all(k in signals for k in [
        "Accelerometer_X",
        "Accelerometer_Y",
        "Accelerometer_Z",
    ]):
        ax = signals["Accelerometer_X"]
        ay = signals["Accelerometer_Y"]
        az = signals["Accelerometer_Z"]

        fs_acc = rates["Accelerometer_X"]

        acc_feats, acc_mag = extract_accelerometer_features(
            ax, ay, az, fs_acc
        )
        f.update(acc_feats)

    # -------------------------------------------------------------------------
    # Multimodal
    # -------------------------------------------------------------------------
    if len(ecg_clean) and len(acc_mag) and len(ps.hr_bpm):
        f.update(
            extract_multimodal_features(
                ps,
                acc_mag,
                fs_acc,
                ecg_clean,
                fs_ecg,
            )
        )

        duration = min(
            len(ecg_clean) / fs_ecg,
            len(acc_mag) / fs_acc,
        )

        for w in WINDOW_SECONDS:
            f.update(
                extract_window_features(
                    ps,
                    acc_mag,
                    fs_acc,
                    window_sec=w,
                    duration_sec=duration,
                )
            )

    return f


# =============================================================================
# Dataset batch processing
# =============================================================================

def process_edf_dataset(
    root_path: Path | str,
    output_dir: Path | str,
    session_result_excel: Path | str,
) -> pd.DataFrame:
    root_path = Path(root_path)
    output_dir = Path(output_dir)
    session_result_excel = Path(session_result_excel)

    result_map = load_session_results(session_result_excel)
    files = find_dog_heart_edf_files(root_path)

    print(f"[EDF] Found {len(files)} files")

    rows = []

    for idx, item in enumerate(files, start=1):
        session = item["session"]
        phase = item["phase"]
        path = item["path"]

        print(
            f"[EDF {idx:03d}/{len(files):03d}] "
            f"{session} | {phase} | {path.name}"
        )

        result = result_map.get((session, phase), np.nan)

        try:
            feats = extract_edf_features(path)

            row = {
                "session": session,
                "phase": phase,
                "result": result,
                "source_file": path.name,
                "status": "success",
            }
            row.update(feats)
            rows.append(row)

        except Exception as exc:
            print(f"[ERROR] {path}: {repr(exc)}")

            rows.append({
                "session": session,
                "phase": phase,
                "result": result,
                "source_file": path.name,
                "status": f"error: {exc}",
            })

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    phase_order = {"PHASE1": 1, "PHASE2": 2, "PHASE3": 3}
    df["_phase_order"] = df["phase"].map(phase_order).fillna(999)
    df = (
        df.sort_values(["session", "_phase_order"])
        .drop(columns=["_phase_order"])
        .reset_index(drop=True)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_excel = output_dir / "edf.xlsx"

    # Excel cannot store extremely large text / object columns reliably.
    # Convert unit metadata to strings and preserve numeric features as numeric.
    for col in df.columns:
        if col.startswith("edf_signal__") and col.endswith("__unit"):
            df[col] = df[col].astype(str)

    df = drop_time_features(df)
    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        df.to_excel(
            writer,
            sheet_name="dog_heart_edf",
            index=False,
        )

    success = int(np.sum(df["status"] == "success"))
    errors = len(df) - success

    print("=" * 80)
    print("Processing complete")
    print(f"Files    : {len(files)}")
    print(f"Rows     : {len(df)}")
    print(f"Columns  : {len(df.columns)}")
    print(f"Success  : {success}")
    print(f"Errors   : {errors}")
    print(f"Output   : {output_excel}")
    print("=" * 80)

    return df


# =============================================================================
# Single-file test helper
# =============================================================================

def extract_single_file_to_excel(
    edf_path: Path | str,
    output_path: Path | str | None = None,
):
    edf_path = Path(edf_path)

    feats = extract_edf_features(edf_path)
    df = pd.DataFrame([feats])

    if output_path is None:
        output_path = edf_path.with_name(
            edf_path.stem + "_features.xlsx"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_excel(output_path, index=False)

    print(f"[SINGLE EDF] {edf_path}")
    print(f"[OUTPUT] {output_path}")
    print(f"[FEATURE COUNT] {len(df.columns)}")

    return df


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    ROOT_PATH = detect_cronos_root()
    SESSION_EXCEL = detect_session_excel()

    print("=" * 80)
    print("Dog Heart EDF Feature Extraction")
    print("=" * 80)
    print(f"ROOT_PATH    : {ROOT_PATH}")
    print(f"SESSION.xlsx : {SESSION_EXCEL}")
    print(f"OUTPUT_DIR   : {OUTPUT_DIR}")
    print("=" * 80)

    process_edf_dataset(
        root_path=ROOT_PATH,
        output_dir=OUTPUT_DIR,
        session_result_excel=SESSION_EXCEL,
    )
