from __future__ import annotations

"""
Robust feature extraction for Empatica EmbracePlus CRONOS AVRO files.

Main design goals
-----------------
1. Read the official EmbracePlus AVRO structure, including multiple records per file.
2. Convert accelerometer ADC counts to physical units using AVRO's conversionFactor.
3. Preserve native timestamps and sampling frequencies.
4. Avoid invalid statistics caused by NaNs, irregular sampling, or empty sensors.
5. Extract comprehensive time-domain, frequency-domain, event, HR/HRV, EDA,
   activity, quality, windowed, and cross-modal features.
6. Never silently treat a missing sensor as zero.

Expected Python packages
------------------------
avro-python3 (or avro), numpy, pandas, scipy, openpyxl

The output is one row per session/phase and is written to empatica.xlsx.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
import importlib
import math
import os
import warnings

import numpy as np
import pandas as pd
from time_features import drop_time_features  # 試行時間に関係する列は出力しない（2026-10-10）
from scipy import signal, stats

# Keep AVRO import compatible with both common package names.
try:
    avro_datafile = importlib.import_module("avro.datafile")
    avro_io = importlib.import_module("avro.io")
except ModuleNotFoundError:  # pragma: no cover - depends on execution environment
    avro_datafile = None
    avro_io = None


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

PHASES = ("PHASE1", "PHASE2", "PHASE3")
SENSOR_KEYS = ("accelerometer", "bvp", "eda", "temperature", "steps")
WINDOW_SECONDS = (5.0, 10.0, 30.0)

MIN_STATS = 4
MIN_SPECTRAL_SAMPLES = 32
MIN_HRV_BEATS = 10
MIN_HRV_FD_SECONDS = 120.0
MAX_LAG_SECONDS = 10.0
EPS = 1e-12

CRONOS_ROOT_CANDIDATES = [
    Path(r"D:\cronos_data_edit\CRONOS_SESSION"),
    Path(r"C:\cronos_data_edit\CRONOS_SESSION"),
    Path(r"/mnt/c/cronos_data_edit/CRONOS_SESSION"),
    Path(r"/mnt/d/cronos_data_edit/CRONOS_SESSION"),
]
SESSION_EXCEL_CANDIDATES = [
    Path(r"D:\cronos_data_edit\SESSION.xlsx"),
    Path(r"C:\cronos_data_edit\SESSION.xlsx"),
    Path(r"/mnt/c/cronos_data_edit/SESSION.xlsx"),
    Path(r"/mnt/d/cronos_data_edit/SESSION.xlsx"),
]
OUTPUT_DIR = Path(r"C:\knowledge\dev\cronos\data\output")
# スクリプトの置き場所の data/output を先に見る (worktree から動かしても main に書かない。#681)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "output"


# Frequency bands. These are analytical bands, not claims that every band is
# physiologically meaningful for every sensor.
ACC_BANDS = (
    ("vlf", 0.04, 0.50),
    ("low", 0.50, 1.50),
    ("mid", 1.50, 3.00),
    ("high", 3.00, 10.00),
)
EDA_BANDS = (
    ("very_low", 0.01, 0.05),
    ("low", 0.05, 0.20),
    ("mid", 0.20, 0.50),
    ("high", 0.50, 1.00),
)


@dataclass(slots=True)
class Series:
    """A uniformly sampled signal with an absolute-to-phase-relative time axis."""

    time_sec: np.ndarray
    values: np.ndarray
    fs: float
    unit: str = ""

    @property
    def n(self) -> int:
        return int(len(self.time_sec))

    @property
    def duration_sec(self) -> float:
        if self.n < 2:
            return 0.0
        return float(self.time_sec[-1] - self.time_sec[0])


# -----------------------------------------------------------------------------
# Small numeric helpers
# -----------------------------------------------------------------------------


def finite(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


def finite_pairs(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = min(len(x), len(y))
    if n == 0:
        return np.array([]), np.array([])
    x, y = x[:n], y[:n]
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def safe_divide(a: float, b: float, default: float = np.nan) -> float:
    return default if not np.isfinite(b) or abs(b) <= EPS else float(a / b)


def coefficient_of_variation(values: np.ndarray) -> float:
    x = finite(values)
    if len(x) < MIN_STATS:
        return np.nan
    mean_abs = abs(float(np.mean(x)))
    return safe_divide(float(np.std(x, ddof=1)), mean_abs)


def robust_cv(values: np.ndarray) -> float:
    x = finite(values)
    if len(x) < MIN_STATS:
        return np.nan
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    return safe_divide(1.4826 * mad, abs(med))


def zero_crossing_rate(values: np.ndarray) -> float:
    x = finite(values)
    if len(x) < 2:
        return np.nan
    # Ignore exact zeros by carrying the previous sign forward.
    signs = np.sign(x)
    for i in range(1, len(signs)):
        if signs[i] == 0:
            signs[i] = signs[i - 1]
    valid = signs != 0
    signs = signs[valid]
    if len(signs) < 2:
        return np.nan
    return float(np.mean(signs[1:] != signs[:-1]))


def slope(values: np.ndarray, time: np.ndarray | None = None) -> float:
    y = np.asarray(values, dtype=np.float64).ravel()
    x = np.arange(len(y), dtype=np.float64) if time is None else np.asarray(time, dtype=np.float64).ravel()
    n = min(len(x), len(y))
    if n < 3:
        return np.nan
    x, y = x[:n], y[:n]
    mask = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(mask) < 3 or np.ptp(x[mask]) <= EPS:
        return np.nan
    try:
        return float(stats.linregress(x[mask], y[mask]).slope)
    except (ValueError, FloatingPointError):
        return np.nan


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    x, y = finite_pairs(x, y)
    if len(x) < 4:
        return np.nan
    sx, sy = np.std(x, ddof=1), np.std(y, ddof=1)
    if sx <= EPS or sy <= EPS:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def fill_nan_linear(values: np.ndarray, limit: int | None = None) -> np.ndarray:
    """Fill internal NaN gaps linearly; never extrapolate at the edges."""
    x = np.asarray(values, dtype=np.float64).copy()
    if x.ndim != 1 or len(x) == 0:
        return x
    good = np.isfinite(x)
    if np.all(good) or np.count_nonzero(good) < 2:
        return x
    idx = np.arange(len(x))
    missing_idx = idx[~good]
    interp = np.interp(missing_idx, idx[good], x[good])
    if limit is not None:
        # Only fill gaps at or below the requested size.
        runs = _nan_runs(good)
        for start, end in runs:
            if end - start <= limit:
                x[start:end] = interp[(missing_idx >= start) & (missing_idx < end)]
    else:
        x[~good] = interp
    return x


def _nan_runs(good: np.ndarray) -> list[tuple[int, int]]:
    missing = ~good
    if not np.any(missing):
        return []
    padded = np.r_[False, missing, False]
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def longest_finite_segment(values: np.ndarray) -> tuple[int, int]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        arr = arr.ravel()
    good = np.isfinite(arr)
    if not np.any(good):
        return 0, 0
    best_start = best_end = 0
    start = None
    for i, ok in enumerate(good):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start > best_end - best_start:
                best_start, best_end = start, i
            start = None
    if start is not None and len(arr) - start > best_end - best_start:
        best_start, best_end = start, len(arr)
    return best_start, best_end


# -----------------------------------------------------------------------------
# Descriptive statistics
# -----------------------------------------------------------------------------

STAT_NAMES = (
    "mean", "std", "variance", "min", "max", "range", "median", "rms",
    "q01", "q05", "q10", "q25", "q75", "q90", "q95", "q99", "iqr",
    "mad", "cv", "robust_cv", "skew", "kurtosis",
)


def add_stat_nan(features: dict, prefix: str) -> None:
    for name in STAT_NAMES:
        features[f"{prefix}__{name}"] = np.nan


def stat(features: dict, prefix: str, values: Iterable[float]) -> None:
    x = finite(values)
    if len(x) < MIN_STATS:
        add_stat_nan(features, prefix)
        return

    q01, q05, q10, q25, q75, q90, q95, q99 = np.percentile(
        x, [1, 5, 10, 25, 75, 90, 95, 99]
    )
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))

    try:
        skew = float(stats.skew(x, bias=False))
    except Exception:
        skew = np.nan
    try:
        kurt = float(stats.kurtosis(x, fisher=True, bias=False))
    except Exception:
        kurt = np.nan

    result = {
        "mean": mean,
        "std": std,
        "variance": float(std * std),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "range": float(np.ptp(x)),
        "median": med,
        "rms": float(np.sqrt(np.mean(x * x))),
        "q01": float(q01),
        "q05": float(q05),
        "q10": float(q10),
        "q25": float(q25),
        "q75": float(q75),
        "q90": float(q90),
        "q95": float(q95),
        "q99": float(q99),
        "iqr": float(q75 - q25),
        "mad": mad,
        "cv": coefficient_of_variation(x),
        "robust_cv": robust_cv(x),
        "skew": skew,
        "kurtosis": kurt,
    }
    for name, value in result.items():
        features[f"{prefix}__{name}"] = float(value) if np.isfinite(value) else np.nan


def add_shape_features(features: dict, prefix: str, values: np.ndarray) -> None:
    x = finite(values)
    if len(x) < MIN_STATS:
        for name in ("zcr", "energy", "abs_energy", "crest_factor"):
            features[f"{prefix}__{name}"] = np.nan
        return
    rms = np.sqrt(np.mean(x * x))
    features[f"{prefix}__zcr"] = zero_crossing_rate(x)
    features[f"{prefix}__energy"] = float(np.sum(x * x))
    features[f"{prefix}__abs_energy"] = float(np.sum(np.abs(x)))
    features[f"{prefix}__crest_factor"] = safe_divide(float(np.max(np.abs(x))), float(rms))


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
    dynamic = safe_filter(
        mag,
        fs,
        low=0.25,
        high=min(10.0, fs / 2 - 0.2),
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


# -----------------------------------------------------------------------------
# Filtering and spectral features
# -----------------------------------------------------------------------------


def safe_filter(
    values: np.ndarray,
    fs: float,
    low: float | None = None,
    high: float | None = None,
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth filtering with conservative NaN handling."""
    x = np.asarray(values, dtype=np.float64).copy()
    if len(x) < max(16, order * 6) or fs <= 0:
        return x
    if np.mean(~np.isfinite(x)) > 0.05:
        return x

    finite_part = x[np.isfinite(x)]
    if len(finite_part) < 16:
        return x

    x_filled = fill_nan_linear(x)
    nyquist = fs / 2.0
    try:
        if low is not None and high is not None:
            low_n = max(EPS, float(low) / nyquist)
            high_n = min(0.999, float(high) / nyquist)
            if not 0 < low_n < high_n < 1:
                return x
            b, a = signal.butter(order, [low_n, high_n], btype="bandpass")
        elif low is not None:
            cutoff = max(EPS, float(low) / nyquist)
            if cutoff >= 1:
                return x
            b, a = signal.butter(order, cutoff, btype="highpass")
        elif high is not None:
            cutoff = min(0.999, float(high) / nyquist)
            if not 0 < cutoff < 1:
                return x
            b, a = signal.butter(order, cutoff, btype="lowpass")
        else:
            return x
        filtered = signal.filtfilt(b, a, x_filled)
        filtered[~np.isfinite(x)] = np.nan
        return filtered
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return x


def spectral(
    features: dict,
    prefix: str,
    values: np.ndarray,
    fs: float,
    bands: Sequence[tuple[str, float, float]] | None = None,
) -> None:
    raw = np.asarray(values, dtype=np.float64).ravel()
    missing_rate = float(np.mean(~np.isfinite(raw))) if len(raw) else 1.0
    if len(raw) < MIN_SPECTRAL_SAMPLES or fs <= 0 or missing_rate > 0.05:
        return
    x = fill_nan_linear(raw)
    if not np.all(np.isfinite(x)):
        return

    x = signal.detrend(x, type="constant")
    nperseg = min(len(x), max(16, int(round(fs * 4.0))))
    frequency, power = signal.welch(x, fs=fs, nperseg=nperseg, scaling="density")
    positive = frequency > 0
    frequency, power = frequency[positive], power[positive]
    if len(frequency) < 2 or not np.any(np.isfinite(power)):
        return

    power = np.maximum(np.nan_to_num(power, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    total = float(np.trapezoid(power, frequency))
    if total <= EPS:
        return

    power_sum = float(np.sum(power))
    p = power / max(power_sum, EPS)
    centroid = float(np.sum(frequency * power) / max(power_sum, EPS))
    bandwidth = float(np.sqrt(np.sum((frequency - centroid) ** 2 * power) / max(power_sum, EPS)))
    entropy = float(-np.sum(p * np.log2(p + EPS)) / max(np.log2(len(p)), EPS))
    geometric = float(np.exp(np.mean(np.log(power + EPS))))
    arithmetic = float(np.mean(power))

    features[f"{prefix}__total_power"] = total
    features[f"{prefix}__dominant_freq_hz"] = float(frequency[int(np.argmax(power))])
    features[f"{prefix}__spectral_centroid_hz"] = centroid
    features[f"{prefix}__spectral_bandwidth_hz"] = bandwidth
    features[f"{prefix}__spectral_entropy"] = entropy
    features[f"{prefix}__spectral_flatness"] = safe_divide(geometric, arithmetic)

    cumulative = np.cumsum(power) / max(power_sum, EPS)
    for fraction, label in ((0.50, "rolloff50"), (0.85, "rolloff85"), (0.95, "rolloff95")):
        idx = int(np.searchsorted(cumulative, fraction, side="left"))
        idx = min(idx, len(frequency) - 1)
        features[f"{prefix}__spectral_{label}_hz"] = float(frequency[idx])

    if bands:
        for name, low, high in bands:
            mask = (frequency >= low) & (frequency < high)
            if np.count_nonzero(mask) >= 2:
                bp = float(np.trapezoid(power[mask], frequency[mask]))
            else:
                bp = 0.0
            features[f"{prefix}__band_power_{name}"] = bp
            features[f"{prefix}__rel_power_{name}"] = safe_divide(bp, total)


# -----------------------------------------------------------------------------
# AVRO parsing
# -----------------------------------------------------------------------------


def _numeric_sensor(sensor: object) -> bool:
    return isinstance(sensor, dict) and float(sensor.get("samplingFrequency", 0) or 0) > 0


def _physical_inertial_values(sensor: dict, key: str) -> np.ndarray | None:
    arrays = [sensor.get(axis, []) for axis in ("x", "y", "z")]
    n = min(len(axis) for axis in arrays) if arrays else 0
    if n <= 0:
        return None
    values = np.column_stack([
        np.asarray(axis[:n], dtype=np.float64) for axis in arrays
    ])

    params = sensor.get("imuParams") or {}
    factor = params.get("conversionFactor")
    try:
        factor = float(factor)
    except (TypeError, ValueError):
        factor = np.nan

    # EmbracePlus schema documents inertial x/y/z as ADC counts and provides a
    # conversionFactor to physical units. For accelerometer this is g/count.
    if np.isfinite(factor) and abs(factor) > EPS:
        values = values * factor
    return values


def sensor_series(raw: dict, key: str, base_micros: int) -> Series | None:
    sensor = raw.get(key)
    if not _numeric_sensor(sensor):
        return None

    fs = float(sensor.get("samplingFrequency", 0) or 0)
    start = sensor.get("timestampStart")
    if fs <= 0 or start is None or int(start) <= 0:
        return None

    try:
        start_sec = float(start) / 1_000_000.0 - float(base_micros) / 1_000_000.0
    except (TypeError, ValueError):
        return None

    if key in {"accelerometer", "gyroscope", "magnetometer"}:
        values = _physical_inertial_values(sensor, key)
        if values is None:
            return None
        if key == "accelerometer":
            unit = "g"
        elif key == "gyroscope":
            unit = "physical"
        else:
            unit = "uT"
    else:
        values = np.asarray(sensor.get("values", []), dtype=np.float64).ravel()
        if len(values) == 0:
            return None
        unit = {"bvp": "nW", "eda": "uS", "temperature": "C", "steps": "count"}.get(key, "")

    times = start_sec + np.arange(len(values), dtype=np.float64) / fs
    return Series(times, values, fs, unit)


def merge_series(items: list[Series]) -> Series | None:
    if not items:
        return None
    if len(items) == 1:
        item = items[0]
        return Series(item.time_sec.copy(), item.values.copy(), item.fs, item.unit)

    fs = max(item.fs for item in items)
    unit = next((item.unit for item in items if item.unit), "")
    times = np.concatenate([item.time_sec for item in items])
    values = np.concatenate([item.values for item in items], axis=0)
    order = np.argsort(times)
    times, values = times[order], values[order]

    if len(times) > 1:
        dt_tol = 1.0 / (fs * 20.0)
        keep = np.r_[True, np.diff(times) > dt_tol]
        times, values = times[keep], values[keep]
    return Series(times, values, fs, unit)


def read_avro_records(path: Path) -> list[dict]:
    if avro_datafile is None or avro_io is None:
        raise ImportError(
            "AVRO support is not installed. Install with `pip install avro` "
            "or `pip install avro-python3`."
        )
    with path.open("rb") as handle:
        reader = avro_datafile.DataFileReader(handle, avro_io.DatumReader())
        try:
            records = list(reader)
        finally:
            reader.close()
    if not records:
        raise ValueError(f"AVRO contains no records: {path}")
    return records


def load_phase_series(paths: Sequence[Path]) -> tuple[dict[str, Series | None], np.ndarray, int, dict]:
    records: list[dict] = []
    for path in paths:
        records.extend(read_avro_records(path))

    raw_records = [record.get("rawData", {}) for record in records if isinstance(record, dict)]
    starts: list[int] = []
    for raw in raw_records:
        if not isinstance(raw, dict):
            continue
        for sensor in raw.values():
            if isinstance(sensor, dict):
                start = sensor.get("timestampStart")
                fs = float(sensor.get("samplingFrequency", 0) or 0)
                if start is not None and int(start) > 0 and fs > 0:
                    starts.append(int(start))
    if not starts:
        raise ValueError("No timestamped Empatica sensor found")

    base = min(starts)
    merged: dict[str, Series | None] = {}

    for key in SENSOR_KEYS:
        pieces: list[Series] = []
        for raw in raw_records:
            item = sensor_series(raw, key, base)
            if item is not None:
                pieces.append(item)
        merged[key] = merge_series(pieces)

    peaks: list[float] = []
    tags: list[float] = []
    for raw in raw_records:
        systolic = raw.get("systolicPeaks") or {}
        raw_peaks = systolic.get("peaksTimeNanos", [])
        peaks.extend(
            (np.asarray(raw_peaks, dtype=np.float64) / 1_000_000_000.0)
            - base / 1_000_000.0
        )
        raw_tags = (raw.get("tags") or {}).get("tagsTimeMicros", [])
        tags.extend(
            (np.asarray(raw_tags, dtype=np.float64) / 1_000_000.0)
            - base / 1_000_000.0
        )

    peaks_arr = np.unique(np.sort(np.asarray(peaks, dtype=np.float64))) if peaks else np.array([])
    tags_arr = np.unique(np.sort(np.asarray(tags, dtype=np.float64))) if tags else np.array([])

    metadata = {
        "record_count": len(records),
        "device_models": sorted({
            str(record.get("deviceModel")) for record in records
            if record.get("deviceModel") is not None
        }),
        "schema_versions": sorted({
            str(record.get("schemaVersion")) for record in records
            if record.get("schemaVersion") is not None
        }),
        "device_sns": sorted({
            str(record.get("deviceSn")) for record in records
            if record.get("deviceSn")
        }),
    }
    return merged, peaks_arr, tags_arr, base, metadata


# -----------------------------------------------------------------------------
# Time series / resampling helpers
# -----------------------------------------------------------------------------


def resample_series(series: Series, time: np.ndarray) -> np.ndarray:
    t = np.asarray(series.time_sec, dtype=np.float64)
    target = np.asarray(time, dtype=np.float64)
    values = np.asarray(series.values, dtype=np.float64)
    if len(t) < 2:
        if values.ndim == 1:
            return np.full(len(target), np.nan)
        return np.full((len(target), values.shape[1]), np.nan)

    if values.ndim == 1:
        good = np.isfinite(t) & np.isfinite(values)
        if np.count_nonzero(good) < 2:
            return np.full(len(target), np.nan)
        out = np.interp(target, t[good], values[good], left=np.nan, right=np.nan)
        return out

    out = np.full((len(target), values.shape[1]), np.nan)
    for j in range(values.shape[1]):
        out[:, j] = resample_series(Series(t, values[:, j], series.fs, series.unit), target)
    return out


def common_overlap(series: dict[str, Series | None]) -> tuple[float, float] | None:
    available = [item for item in series.values() if item is not None and item.n >= 2]
    if len(available) < 2:
        return None
    start = max(item.time_sec[0] for item in available)
    end = min(item.time_sec[-1] for item in available)
    if not np.isfinite(start) or not np.isfinite(end) or end <= start:
        return None
    return float(start), float(end)


def lagged_correlation(x: np.ndarray, y: np.ndarray, fs: float, max_lag_sec: float) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = min(len(x), len(y))
    if n < 8 or fs <= 0:
        return np.nan, np.nan
    x, y = x[:n], y[:n]
    max_lag = int(round(max_lag_sec * fs))
    best_corr = np.nan
    best_lag = np.nan
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            xx, yy = x[:-lag], y[lag:]
        elif lag < 0:
            k = -lag
            xx, yy = x[k:], y[:-k]
        else:
            xx, yy = x, y
        c = correlation(xx, yy)
        if np.isfinite(c) and (not np.isfinite(best_corr) or c > best_corr):
            best_corr = float(c)
            best_lag = float(lag / fs)
    return best_corr, best_lag


# -----------------------------------------------------------------------------
# Nonlinear features
# -----------------------------------------------------------------------------


def sample_entropy(values: np.ndarray, m: int = 2, r_ratio: float = 0.2) -> float:
    """Sample entropy with a bounded O(N^2) implementation for moderate N."""
    x = finite(values)
    n = len(x)
    if n < max(20, m + 3):
        return np.nan
    if n > 5000:
        # Downsample deterministically to keep feature extraction tractable.
        idx = np.linspace(0, n - 1, 5000).astype(int)
        x = x[idx]
        n = len(x)
    sd = float(np.std(x, ddof=1))
    if sd <= EPS:
        return 0.0
    r = r_ratio * sd

    def count_matches(mm: int) -> int:
        templates = np.lib.stride_tricks.sliding_window_view(x, mm)
        count = 0
        for i in range(len(templates) - 1):
            d = np.max(np.abs(templates[i + 1:] - templates[i]), axis=1)
            count += int(np.count_nonzero(d <= r))
        return count

    b = count_matches(m)
    a = count_matches(m + 1)
    if b == 0 or a == 0:
        return np.nan
    return float(-math.log(a / b))


# -----------------------------------------------------------------------------
# Quality features
# -----------------------------------------------------------------------------


def add_quality(features: dict, prefix: str, values: np.ndarray) -> None:
    arr = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    total = arr.size
    features[f"{prefix}__missing_rate"] = float(1.0 - np.mean(finite_mask)) if total else np.nan

    if arr.ndim == 1:
        if len(arr) > 1:
            features[f"{prefix}__flatline_rate"] = float(np.mean(np.diff(arr[np.isfinite(arr)]) == 0)) if np.count_nonzero(finite_mask) > 1 else np.nan
        else:
            features[f"{prefix}__flatline_rate"] = np.nan
    else:
        finite_rows = np.all(np.isfinite(arr), axis=1)
        if np.count_nonzero(finite_rows) > 1:
            x = arr[finite_rows]
            features[f"{prefix}__flatline_rate"] = float(np.mean(np.all(np.diff(x, axis=0) == 0, axis=1)))
        else:
            features[f"{prefix}__flatline_rate"] = np.nan


def add_saturation_rate(features: dict, prefix: str, values: np.ndarray, low: float | None, high: float | None) -> None:
    x = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(x)
    if not np.any(finite_mask) or low is None or high is None:
        features[f"{prefix}__saturation_rate"] = np.nan
        return
    sat = finite_mask & ((x <= low) | (x >= high))
    features[f"{prefix}__saturation_rate"] = float(np.mean(sat[finite_mask]))


# -----------------------------------------------------------------------------
# Accelerometer features
# -----------------------------------------------------------------------------


def add_bout_features(features: dict, prefix: str, activity: np.ndarray, fs: float, threshold: float) -> None:
    x = np.asarray(activity, dtype=np.float64)
    active = np.isfinite(x) & (x > threshold)
    if len(x) == 0 or fs <= 0:
        for name in (
            "active_ratio", "bout_count", "mean_bout_sec", "median_bout_sec",
            "max_bout_sec", "inactive_ratio", "max_inactive_sec",
        ):
            features[f"{prefix}__{name}"] = np.nan
        return

    durations: list[float] = []
    inactive_durations: list[float] = []
    start = None
    for i, is_active in enumerate(active):
        if is_active and start is None:
            start = i
        elif not is_active and start is not None:
            durations.append((i - start) / fs)
            start = None
    if start is not None:
        durations.append((len(active) - start) / fs)

    start = None
    for i, is_active in enumerate(active):
        if not is_active and start is None:
            start = i
        elif is_active and start is not None:
            inactive_durations.append((i - start) / fs)
            start = None
    if start is not None:
        inactive_durations.append((len(active) - start) / fs)

    features[f"{prefix}__active_ratio"] = float(np.mean(active))
    features[f"{prefix}__bout_count"] = float(len(durations))
    features[f"{prefix}__mean_bout_sec"] = float(np.mean(durations)) if durations else np.nan
    features[f"{prefix}__median_bout_sec"] = float(np.median(durations)) if durations else np.nan
    features[f"{prefix}__max_bout_sec"] = float(np.max(durations)) if durations else np.nan
    features[f"{prefix}__inactive_ratio"] = float(1.0 - np.mean(active))
    features[f"{prefix}__max_inactive_sec"] = float(np.max(inactive_durations)) if inactive_durations else np.nan


def extract_accelerometer(features: dict, series: Series) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(series.values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Accelerometer must have shape (N, 3)")

    # ---- Auto-align to ENU frame using gravity vector ----
    acc_enu, _, R, align_info = _align_to_enu(values, series.fs)
    ax, ay, az = acc_enu.T

    # Store alignment metadata
    features["human_acc__align_R"] = R.flatten()
    gs = align_info.get('gravity_sensor', np.array([np.nan, np.nan, np.nan]))
    features["human_acc__align_gravity_sensor_x"] = gs[0]
    features["human_acc__align_gravity_sensor_y"] = gs[1]
    features["human_acc__align_gravity_sensor_z"] = gs[2]
    features["human_acc__align_static_ratio"] = align_info.get('static_ratio', np.nan)
    features["human_acc__align_method"] = 'gravity_static'
    if 'warning' in align_info:
        features["human_acc__align_warning"] = 1.0
    # ------------------------------------------------------

    imu = acc_enu
    for name, axis in zip(("x", "y", "z"), imu.T):
        prefix = f"human_acc_{name}"
        stat(features, prefix, axis)
        add_shape_features(features, prefix, axis)
        add_quality(features, prefix, axis)

    magnitude = np.sqrt(np.sum(values ** 2, axis=1))
    stat(features, "human_acc_magnitude", magnitude)
    add_shape_features(features, "human_acc_magnitude", magnitude)

    # Remove quasi-static gravity from each axis, not from the magnitude.
    dyn_axes = np.column_stack([
        safe_filter(ax, series.fs, low=0.25),
        safe_filter(ay, series.fs, low=0.25),
        safe_filter(az, series.fs, low=0.25),
    ])
    dynamic_magnitude = np.sqrt(np.sum(dyn_axes ** 2, axis=1))

    stat(features, "human_acc_dynamic_magnitude", dynamic_magnitude)
    add_shape_features(features, "human_acc_dynamic_magnitude", dynamic_magnitude)

    gravity_magnitude = np.sqrt(np.sum((values - dyn_axes) ** 2, axis=1))
    stat(features, "human_acc_gravity_magnitude", gravity_magnitude)
    features["human_acc__mean_gravity_g"] = float(np.nanmean(gravity_magnitude))
    features["human_acc__gravity_error_from_1g"] = float(np.nanmean(np.abs(gravity_magnitude - 1.0)))

    # Signal magnitude area (SMA), both raw and dynamic.
    raw_sma = np.nanmean(np.nansum(np.abs(values), axis=1))
    dynamic_sma = np.nanmean(np.nansum(np.abs(dyn_axes), axis=1))
    features["human_acc__sma_raw"] = float(raw_sma)
    features["human_acc__sma_dynamic"] = float(dynamic_sma)

    jerk = np.column_stack([
        np.gradient(dyn_axes[:, i], 1.0 / series.fs) for i in range(3)
    ])
    jerk_magnitude = np.sqrt(np.sum(jerk ** 2, axis=1))
    stat(features, "human_acc_jerk_magnitude", jerk_magnitude)
    add_shape_features(features, "human_acc_jerk_magnitude", jerk_magnitude)

    # Axis relationships.
    features["human_acc__corr_xy"] = correlation(ax, ay)
    features["human_acc__corr_yz"] = correlation(ay, az)
    features["human_acc__corr_zx"] = correlation(az, ax)

    # Zero-crossing rates of dynamic components.
    for name, axis in zip(("x", "y", "z"), dyn_axes.T):
        features[f"human_acc_dynamic_{name}__zcr"] = zero_crossing_rate(axis)

    # PCA of centered, finite 3-D acceleration.
    finite_rows = np.all(np.isfinite(values), axis=1)
    if np.count_nonzero(finite_rows) >= 4:
        centered = values[finite_rows] - np.mean(values[finite_rows], axis=0, keepdims=True)
        cov = np.cov(centered, rowvar=False, ddof=1)
        eigenvalues = np.sort(np.linalg.eigvalsh(cov))[::-1]
        total = float(np.sum(np.maximum(eigenvalues, 0.0)))
        for i, value in enumerate(eigenvalues, start=1):
            v = max(float(value), 0.0)
            features[f"human_acc__pca_eigenvalue{i}"] = v
            features[f"human_acc__pca_pc{i}_evr"] = safe_divide(v, total)
        features["human_acc__pca_anisotropy"] = safe_divide(eigenvalues[0], eigenvalues[-1] + EPS)
    else:
        for i in range(1, 4):
            features[f"human_acc__pca_eigenvalue{i}"] = np.nan
            features[f"human_acc__pca_pc{i}_evr"] = np.nan
        features["human_acc__pca_anisotropy"] = np.nan

    # Orientation estimates under a quasi-static acceleration assumption.
    roll = np.degrees(np.arctan2(ay, az))
    pitch = np.degrees(np.arctan2(-ax, np.sqrt(ay * ay + az * az)))
    stat(features, "human_acc_orientation_roll_deg", roll)
    stat(features, "human_acc_orientation_pitch_deg", pitch)

    # Activity thresholds are expressed in g so that values remain comparable
    # across sessions. Keep the adaptive quantile as a separate feature, rather
    # than using it as the main activity ratio (which would force the ratio
    # toward the chosen quantile by construction).
    activity = np.abs(dynamic_magnitude)
    valid_activity = activity[np.isfinite(activity)]
    adaptive_threshold = (
        float(np.percentile(valid_activity, 75))
        if len(valid_activity) >= MIN_STATS else np.nan
    )
    features["human_acc__activity_threshold_g_p75"] = adaptive_threshold

    for threshold, label in ((0.05, "low"), (0.15, "high")):
        features[f"human_acc__activity_threshold_g_{label}"] = threshold
        add_bout_features(
            features,
            f"human_acc_activity_{label}",
            activity,
            series.fs,
            threshold,
        )

    spectral(
        features,
        "human_acc_dynamic_spectral",
        dynamic_magnitude,
        series.fs,
        bands=ACC_BANDS,
    )

    for name, axis in zip(("x", "y", "z"), dyn_axes.T):
        spectral(features, f"human_acc_dynamic_{name}_spectral", axis, series.fs, bands=ACC_BANDS)

    features["human_acc__duration_sec"] = series.duration_sec
    features["human_acc__sample_count"] = float(series.n)
    features["human_acc__sampling_frequency_hz"] = float(series.fs)
    return magnitude, dynamic_magnitude


# -----------------------------------------------------------------------------
# BVP, peaks, HR and HRV
# -----------------------------------------------------------------------------


def derive_systolic_peaks(bvp: Series) -> np.ndarray:
    """Fallback peak detector used only when AVRO peak timestamps are absent."""
    x = np.asarray(bvp.values, dtype=np.float64)
    if len(x) < int(bvp.fs * 5):
        return np.array([])
    band = safe_filter(x, bvp.fs, low=0.5, high=min(5.0, bvp.fs / 2 - 0.1))
    valid = finite(band)
    if len(valid) < int(bvp.fs * 5) or np.std(valid, ddof=1) <= EPS:
        return np.array([])
    prominence = max(0.25 * float(np.std(valid, ddof=1)), EPS)
    distance = max(1, int(round(bvp.fs * 0.30)))  # >200 bpm excluded
    peaks, _ = signal.find_peaks(band, prominence=prominence, distance=distance)
    return bvp.time_sec[peaks]


def valid_ibi_from_peaks(peak_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    peaks = np.asarray(peak_times, dtype=np.float64)
    peaks = peaks[np.isfinite(peaks)]
    peaks = np.unique(np.sort(peaks))
    if len(peaks) < 2:
        return np.array([]), np.array([])
    ibi = np.diff(peaks)
    valid = (ibi >= 0.30) & (ibi <= 2.00)  # 30-200 bpm
    return ibi[valid], peaks[:-1][valid]


def hrv_frequency_features(features: dict, ibi_sec: np.ndarray, beat_times: np.ndarray) -> None:
    if len(ibi_sec) < MIN_HRV_BEATS:
        for name in (
            "vlf_power_ms2", "lf_power_ms2", "hf_power_ms2", "total_power_ms2",
            "lf_hf_ratio", "lf_nu_percent", "hf_nu_percent",
        ):
            features[f"human_hrv__{name}"] = np.nan
        return

    duration = float(beat_times[-1] - beat_times[0]) if len(beat_times) >= 2 else 0.0
    if duration < MIN_HRV_FD_SECONDS:
        for name in (
            "vlf_power_ms2", "lf_power_ms2", "hf_power_ms2", "total_power_ms2",
            "lf_hf_ratio", "lf_nu_percent", "hf_nu_percent",
        ):
            features[f"human_hrv__{name}"] = np.nan
        features["human_hrv__frequency_domain_available"] = 0.0
        features["human_hrv__frequency_domain_duration_sec"] = duration
        return

    # Interpolate NN intervals at 4 Hz, then Welch PSD.
    sample_times = beat_times[:-1] + ibi_sec / 2.0
    fs_interp = 4.0
    grid = np.arange(sample_times[0], sample_times[-1], 1.0 / fs_interp)
    if len(grid) < 64:
        return
    rr_ms = ibi_sec * 1000.0
    rr_grid = np.interp(grid, sample_times, rr_ms)
    rr_grid -= np.mean(rr_grid)
    nperseg = min(len(rr_grid), int(fs_interp * 120))
    f, p = signal.welch(rr_grid, fs=fs_interp, nperseg=nperseg, detrend="constant")

    def power_between(low: float, high: float) -> float:
        m = (f >= low) & (f < high)
        return float(np.trapezoid(p[m], f[m])) if np.count_nonzero(m) >= 2 else 0.0

    vlf = power_between(0.0033, 0.04)
    lf = power_between(0.04, 0.15)
    hf = power_between(0.15, 0.40)
    total = vlf + lf + hf
    features["human_hrv__vlf_power_ms2"] = vlf
    features["human_hrv__lf_power_ms2"] = lf
    features["human_hrv__hf_power_ms2"] = hf
    features["human_hrv__total_power_ms2"] = total
    features["human_hrv__lf_hf_ratio"] = safe_divide(lf, hf)
    features["human_hrv__lf_nu_percent"] = safe_divide(lf, lf + hf) * 100.0
    features["human_hrv__hf_nu_percent"] = safe_divide(hf, lf + hf) * 100.0
    features["human_hrv__frequency_domain_available"] = 1.0
    features["human_hrv__frequency_domain_duration_sec"] = duration


def extract_bvp(features: dict, series: Series, provided_peak_times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bvp = np.asarray(series.values, dtype=np.float64)
    stat(features, "human_bvp", bvp)
    add_shape_features(features, "human_bvp", bvp)
    add_quality(features, "human_bvp", bvp)
    spectral(features, "human_bvp_spectral", bvp, series.fs)

    peaks = np.asarray(provided_peak_times, dtype=np.float64)
    peaks = peaks[(peaks >= series.time_sec[0]) & (peaks <= series.time_sec[-1])]
    peaks = np.unique(np.sort(peaks[np.isfinite(peaks)]))

    peak_source = "provided"
    if len(peaks) < 3:
        derived = derive_systolic_peaks(series)
        if len(derived) >= 3:
            peaks = derived
            peak_source = "derived"

    ibi_sec, interval_start_times = valid_ibi_from_peaks(peaks)
    rr_ms = ibi_sec * 1000.0
    hr_bpm = (60.0 / ibi_sec) if len(ibi_sec) else np.array([], dtype=np.float64)
    hr_mid_times = interval_start_times + ibi_sec / 2.0

    features["human_bvp__systolic_peak_count"] = float(len(peaks))
    features["human_bvp__peak_source_provided"] = 1.0 if peak_source == "provided" else 0.0
    features["human_bvp__peak_source_derived"] = 1.0 if peak_source == "derived" else 0.0
    features["human_bvp__valid_ibi_count"] = float(len(ibi_sec))
    features["human_bvp__valid_ibi_ratio"] = safe_divide(float(len(ibi_sec)), float(max(len(peaks) - 1, 1)))

    stat(features, "human_hr_bpm", hr_bpm)
    stat(features, "human_ibi_ms", rr_ms)
    add_shape_features(features, "human_hr_bpm", hr_bpm)

    # Pulse-to-pulse amplitude using local minima around each systolic peak.
    band = safe_filter(bvp, series.fs, low=0.5, high=min(5.0, series.fs / 2 - 0.1))
    if len(peaks) >= 3 and np.all(np.isfinite(band)):
        peak_indices = np.searchsorted(series.time_sec, peaks)
        amplitudes: list[float] = []
        for i in range(1, len(peak_indices) - 1):
            left = peak_indices[i - 1]
            right = peak_indices[i + 1]
            center = peak_indices[i]
            if right <= left or center <= left or center >= right:
                continue
            trough_left = float(np.min(band[left:center + 1]))
            trough_right = float(np.min(band[center:right + 1]))
            baseline = max(trough_left, trough_right)
            amplitudes.append(float(band[center] - baseline))
        stat(features, "human_bvp_pulse_amplitude", amplitudes)

    # Time-domain HRV.
    if len(rr_ms) >= MIN_HRV_BEATS:
        diff_ms = np.diff(rr_ms)
        sdnn = float(np.std(rr_ms, ddof=1))
        sdsd = float(np.std(diff_ms, ddof=1)) if len(diff_ms) >= 2 else np.nan
        rmssd = float(np.sqrt(np.mean(diff_ms * diff_ms))) if len(diff_ms) else np.nan
        features["human_hrv__mean_hr_bpm"] = float(np.mean(hr_bpm))
        features["human_hrv__mean_nn_ms"] = float(np.mean(rr_ms))
        features["human_hrv__sdnn_ms"] = sdnn
        features["human_hrv__sdsd_ms"] = sdsd
        features["human_hrv__rmssd_ms"] = rmssd
        features["human_hrv__pnn20_percent"] = float(np.mean(np.abs(diff_ms) > 20.0) * 100.0)
        features["human_hrv__pnn30_percent"] = float(np.mean(np.abs(diff_ms) > 30.0) * 100.0)
        features["human_hrv__pnn50_percent"] = float(np.mean(np.abs(diff_ms) > 50.0) * 100.0)
        features["human_hrv__mad_nn_ms"] = float(np.median(np.abs(rr_ms - np.median(rr_ms))))

        sd1 = math.sqrt(max(0.0, 0.5 * np.var(diff_ms, ddof=1))) if len(diff_ms) >= 2 else np.nan
        sd2 = math.sqrt(max(0.0, 2.0 * sdnn * sdnn - sd1 * sd1)) if np.isfinite(sd1) else np.nan
        features["human_hrv__poincare_sd1_ms"] = sd1
        features["human_hrv__poincare_sd2_ms"] = sd2
        features["human_hrv__poincare_sd1_sd2_ratio"] = safe_divide(sd1, sd2)
        features["human_hrv__sample_entropy"] = sample_entropy(rr_ms)
        hrv_frequency_features(features, ibi_sec, interval_start_times)
    else:
        for name in (
            "mean_hr_bpm", "mean_nn_ms", "sdnn_ms", "sdsd_ms", "rmssd_ms",
            "pnn20_percent", "pnn30_percent", "pnn50_percent", "mad_nn_ms",
            "poincare_sd1_ms", "poincare_sd2_ms", "poincare_sd1_sd2_ratio", "sample_entropy",
        ):
            features[f"human_hrv__{name}"] = np.nan
        hrv_frequency_features(features, np.array([]), np.array([]))

    features["human_bvp__duration_sec"] = series.duration_sec
    features["human_bvp__sample_count"] = float(series.n)
    features["human_bvp__sampling_frequency_hz"] = float(series.fs)
    return bvp, hr_mid_times, hr_bpm


# -----------------------------------------------------------------------------
# EDA features
# -----------------------------------------------------------------------------


def detect_scr_events(phasic: np.ndarray, fs: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x = np.asarray(phasic, dtype=np.float64)
    finite_x = finite(x)
    if len(finite_x) < 8 or fs <= 0:
        return np.array([], dtype=int), {}
    sd = float(np.std(finite_x, ddof=1)) if len(finite_x) >= 2 else 0.0
    prominence = max(0.5 * sd, 0.002)
    distance = max(1, int(round(fs * 1.0)))
    peaks, props = signal.find_peaks(
        np.nan_to_num(x, nan=np.nanmedian(finite_x)),
        prominence=prominence,
        distance=distance,
    )
    return peaks, props


def scr_morphology(phasic: np.ndarray, peaks: np.ndarray, fs: float) -> tuple[list[float], list[float], list[float]]:
    amplitudes: list[float] = []
    rise_times: list[float] = []
    recovery_times: list[float] = []
    if len(peaks) == 0 or fs <= 0:
        return amplitudes, rise_times, recovery_times

    x = np.asarray(phasic, dtype=np.float64)
    for peak in peaks:
        peak = int(peak)
        peak_value = x[peak]
        # Baseline: minimum in the preceding 4 seconds.
        left = max(0, peak - int(round(4 * fs)))
        baseline_idx = left + int(np.nanargmin(x[left:peak + 1])) if peak >= left else peak
        baseline = x[baseline_idx]
        amplitude = float(peak_value - baseline)
        if not np.isfinite(amplitude) or amplitude <= 0:
            continue
        amplitudes.append(amplitude)

        half = baseline + 0.5 * amplitude
        rise_idx = None
        for i in range(baseline_idx, peak + 1):
            if np.isfinite(x[i]) and x[i] >= half:
                rise_idx = i
                break
        if rise_idx is not None:
            rise_times.append(float((peak - rise_idx) / fs))

        recovery_idx = None
        max_recovery = min(len(x), peak + int(round(10 * fs)))
        for i in range(peak + 1, max_recovery):
            if np.isfinite(x[i]) and x[i] <= half:
                recovery_idx = i
                break
        if recovery_idx is not None:
            recovery_times.append(float((recovery_idx - peak) / fs))

    return amplitudes, rise_times, recovery_times


def extract_eda(features: dict, series: Series) -> tuple[np.ndarray, np.ndarray]:
    eda = np.asarray(series.values, dtype=np.float64)
    stat(features, "human_eda_raw", eda)
    add_quality(features, "human_eda", eda)

    # Tonic SCL is the low-frequency component; phasic SCR is the residual.
    tonic = safe_filter(eda, series.fs, high=0.05)
    phasic = eda - tonic
    stat(features, "human_eda_tonic_scl", tonic)
    stat(features, "human_eda_phasic_scr", phasic)

    features["human_eda__slope_per_sec"] = slope(tonic, series.time_sec)
    features["human_eda__phasic_rms"] = float(np.sqrt(np.nanmean(phasic * phasic))) if np.any(np.isfinite(phasic)) else np.nan
    features["human_eda__duration_sec"] = series.duration_sec
    features["human_eda__sample_count"] = float(series.n)
    features["human_eda__sampling_frequency_hz"] = float(series.fs)

    derivative = np.gradient(fill_nan_linear(eda), 1.0 / series.fs) if len(eda) > 1 else np.array([])
    stat(features, "human_eda_derivative", derivative)
    features["human_eda__positive_derivative_ratio"] = float(np.mean(derivative > 0)) if len(derivative) else np.nan
    features["human_eda__negative_derivative_ratio"] = float(np.mean(derivative < 0)) if len(derivative) else np.nan

    peaks, properties = detect_scr_events(phasic, series.fs)
    amplitudes, rise_times, recovery_times = scr_morphology(phasic, peaks, series.fs)
    features["human_eda_scr__count"] = float(len(peaks))
    features["human_eda_scr__rate_per_min"] = safe_divide(float(len(peaks)), series.duration_sec) * 60.0
    stat(features, "human_eda_scr_amplitude", amplitudes)
    stat(features, "human_eda_scr_rise_time_sec", rise_times)
    stat(features, "human_eda_scr_recovery_time_sec", recovery_times)
    if properties.get("prominences") is not None:
        stat(features, "human_eda_scr_prominence", properties["prominences"])

    spectral(features, "human_eda_phasic_spectral", phasic, series.fs, bands=EDA_BANDS)
    features["human_eda__sample_entropy"] = sample_entropy(phasic)
    return eda, tonic


# -----------------------------------------------------------------------------
# Temperature features
# -----------------------------------------------------------------------------


def extract_temperature(features: dict, series: Series) -> np.ndarray:
    temperature = np.asarray(series.values, dtype=np.float64)
    stat(features, "human_temp", temperature)
    add_quality(features, "human_temp", temperature)
    features["human_temp__slope_per_sec"] = slope(temperature, series.time_sec)
    features["human_temp__net_change_c"] = float(temperature[-1] - temperature[0]) if len(temperature) >= 2 else np.nan

    clean = fill_nan_linear(temperature)
    derivative = np.gradient(clean, 1.0 / series.fs) if len(clean) > 1 else np.array([])
    stat(features, "human_temp_derivative_c_per_sec", derivative)
    features["human_temp__max_heating_rate_c_per_sec"] = float(np.nanmax(derivative)) if len(derivative) else np.nan
    features["human_temp__max_cooling_rate_c_per_sec"] = float(np.nanmin(derivative)) if len(derivative) else np.nan

    spectral(features, "human_temp_spectral", temperature, series.fs)
    features["human_temp__duration_sec"] = series.duration_sec
    features["human_temp__sample_count"] = float(series.n)
    features["human_temp__sampling_frequency_hz"] = float(series.fs)
    return temperature


# -----------------------------------------------------------------------------
# Steps
# -----------------------------------------------------------------------------


def extract_steps(features: dict, series: Series) -> np.ndarray:
    steps = np.asarray(series.values, dtype=np.float64)
    stat(features, "human_steps", steps)
    features["human_steps__total"] = float(np.nansum(steps))
    features["human_steps__rate_per_min"] = safe_divide(float(np.nansum(steps)), series.duration_sec) * 60.0
    features["human_steps__zero_rate"] = float(np.mean(steps == 0)) if len(steps) else np.nan
    features["human_steps__nonzero_rate"] = float(np.mean(steps > 0)) if len(steps) else np.nan
    features["human_steps__active_seconds_approx"] = float(np.count_nonzero(steps > 0) / series.fs) if series.fs > 0 else np.nan
    spectral(features, "human_steps_spectral", steps, series.fs)
    features["human_steps__duration_sec"] = series.duration_sec
    features["human_steps__sample_count"] = float(series.n)
    features["human_steps__sampling_frequency_hz"] = float(series.fs)
    return steps


# -----------------------------------------------------------------------------
# Tags / event features
# -----------------------------------------------------------------------------


def extract_tags(features: dict, tags: np.ndarray, duration_sec: float) -> None:
    tags = np.asarray(tags, dtype=np.float64)
    tags = tags[np.isfinite(tags)]
    features["human_tags__count"] = float(len(tags))
    features["human_tags__rate_per_min"] = safe_divide(float(len(tags)), duration_sec) * 60.0
    if len(tags) >= 2:
        intervals = np.diff(tags)
        stat(features, "human_tags__inter_event_interval_sec", intervals)
    else:
        add_stat_nan(features, "human_tags__inter_event_interval_sec")


# -----------------------------------------------------------------------------
# Cross-modal features
# -----------------------------------------------------------------------------


def extract_multimodal(
    features: dict,
    series: dict[str, Series | None],
    dynamic_acc: np.ndarray | None,
    hr_times: np.ndarray | None,
    hr_values: np.ndarray | None,
) -> None:
    overlap = common_overlap(series)
    if overlap is None:
        return
    start, end = overlap
    if end - start < 10.0:
        return

    # 1 Hz common grid is appropriate for cross-modal envelopes and avoids
    # comparing raw 64-Hz BVP waveform shape to low-rate physiology.
    time = np.arange(start, end, 1.0)
    if len(time) < 10:
        return

    signals: dict[str, np.ndarray] = {}
    for name, item in series.items():
        if item is None:
            continue
        if name == "accelerometer" and dynamic_acc is not None:
            dyn = Series(item.time_sec, dynamic_acc, item.fs, "g")
            # Activity envelope = 1-s RMS.
            raw = resample_series(dyn, time)
            signals["activity"] = raw
        elif name == "bvp":
            # Do not correlate raw pulse waveform against activity. Use HR instead.
            continue
        elif name == "eda":
            raw = resample_series(item, time)
            signals["eda"] = raw
        elif name == "temperature":
            signals["temperature"] = resample_series(item, time)
        elif name == "steps":
            signals["steps"] = resample_series(item, time)

    if hr_times is not None and hr_values is not None and len(hr_times) >= 2:
        good = np.isfinite(hr_times) & np.isfinite(hr_values)
        if np.count_nonzero(good) >= 2:
            signals["hr"] = np.interp(time, hr_times[good], hr_values[good], left=np.nan, right=np.nan)

    pairs = (
        ("activity", "hr"),
        ("activity", "eda"),
        ("activity", "temperature"),
        ("hr", "eda"),
        ("hr", "temperature"),
        ("eda", "temperature"),
    )
    for left, right in pairs:
        if left not in signals or right not in signals:
            continue
        features[f"human_multi__{left}_{right}_corr"] = correlation(signals[left], signals[right])
        best_corr, best_lag = lagged_correlation(signals[left], signals[right], 1.0, MAX_LAG_SECONDS)
        features[f"human_multi__{left}_{right}__max_lagged_corr"] = best_corr
        features[f"human_multi__{left}_{right}__best_lag_sec"] = best_lag

    # Activity-adjusted physiology: regression residuals remove the linear
    # contribution of movement from HR/EDA, which is often useful analytically.
    if "activity" in signals:
        activity = signals["activity"]
        for target in ("hr", "eda"):
            if target not in signals:
                continue
            x, y = finite_pairs(activity, signals[target])
            if len(x) < 8 or np.std(x, ddof=1) <= EPS:
                features[f"human_multi__{target}_activity_regression_slope"] = np.nan
                features[f"human_multi__{target}_activity_adjusted_std"] = np.nan
                continue
            fit = stats.linregress(x, y)
            residual = y - (fit.intercept + fit.slope * x)
            features[f"human_multi__{target}_activity_regression_slope"] = float(fit.slope)
            features[f"human_multi__{target}_activity_adjusted_std"] = float(np.std(residual, ddof=1))


# -----------------------------------------------------------------------------
# Windowed features
# -----------------------------------------------------------------------------


def _window_stat(features: dict, prefix: str, values: np.ndarray, time: np.ndarray) -> None:
    stat(features, prefix, values)
    features[f"{prefix}__slope"] = slope(values, time)


def extract_window_features(
    features: dict,
    series: dict[str, Series | None],
    peak_times: np.ndarray,
    window_sec: float,
) -> None:
    available = [item for item in series.values() if item is not None and item.n >= 2]
    if not available:
        return
    start = max(item.time_sec[0] for item in available)
    end = min(item.time_sec[-1] for item in available)
    if end - start < window_sec:
        return

    n_windows = int(math.floor((end - start) / window_sec))
    window_prefix = f"human_window_{int(window_sec)}s"

    # Native-rate window summaries.
    for sensor_name, item in series.items():
        if item is None:
            continue
        times = item.time_sec
        values = item.values
        for w in range(n_windows):
            w0 = start + w * window_sec
            w1 = w0 + window_sec
            mask = (times >= w0) & (times < w1)
            if not np.any(mask):
                continue
            if values.ndim == 2:
                scalar = np.sqrt(np.sum(values[mask] ** 2, axis=1))
            else:
                scalar = values[mask]
            # Aggregate all windows into across-window statistics below.
            key = f"{sensor_name}__w{w:04d}"
            features.setdefault("__window_cache", {})[(window_sec, sensor_name, key)] = (
                float(np.nanmean(scalar)) if np.any(np.isfinite(scalar)) else np.nan
            )

    # Build deterministic vectors of per-window means, then summarize those.
    cache = features.pop("__window_cache", {})
    for sensor_name in SENSOR_KEYS:
        vals = [
            v for (sec, name, _), v in cache.items()
            if sec == window_sec and name == sensor_name
        ]
        if not vals:
            continue
        vals_arr = np.asarray(vals, dtype=np.float64)
        prefix = f"{window_prefix}__{sensor_name}_mean_across_windows"
        stat(features, prefix, vals_arr)
        features[f"{prefix}__trend_per_sec"] = slope(
            vals_arr, np.arange(len(vals_arr), dtype=np.float64) * window_sec
        )

    # HR-specific window summaries from peak-derived HR.
    if len(peak_times) >= 3:
        ibi, _ = valid_ibi_from_peaks(peak_times)
        if len(ibi):
            hr = 60.0 / ibi
            peak_mask_times = peak_times[:-1]
            valid = (np.diff(peak_times) >= 0.30) & (np.diff(peak_times) <= 2.00)
            hr_times = peak_mask_times[valid] + ibi / 2.0
            window_means = []
            for w in range(n_windows):
                w0 = start + w * window_sec
                w1 = w0 + window_sec
                m = (hr_times >= w0) & (hr_times < w1)
                if np.any(m):
                    window_means.append(float(np.mean(hr[m])))
                else:
                    window_means.append(np.nan)
            vals = np.asarray(window_means, dtype=np.float64)
            stat(features, f"{window_prefix}__hr_bpm_mean_across_windows", vals)
            features[f"{window_prefix}__hr_bpm_mean_across_windows__trend_per_sec"] = slope(
                vals, np.arange(len(vals), dtype=np.float64) * window_sec
            )


# -----------------------------------------------------------------------------
# Feature extraction for one phase
# -----------------------------------------------------------------------------


def extract_empatica_features(paths: Sequence[Path]) -> dict:
    series, peaks, tags, base, metadata = load_phase_series(paths)
    features: dict = {
        "empatica__avro_file_count": float(len(paths)),
        "empatica__avro_record_count": float(metadata["record_count"]),
        "empatica__base_timestamp_micros": float(base),
        "empatica__device_model": ",".join(metadata["device_models"]),
        "empatica__schema_version": ",".join(metadata["schema_versions"]),
        "empatica__device_sn_count": float(len(metadata["device_sns"])),
    }

    dynamic_acc = None
    hr_times = np.array([])
    hr_values = np.array([])

    if series["accelerometer"] is not None:
        _, dynamic_acc = extract_accelerometer(features, series["accelerometer"])
    if series["bvp"] is not None:
        _, hr_times, hr_values = extract_bvp(features, series["bvp"], peaks)
        used_peak_times = peaks
        # If provided peaks were absent and fallback detector was used, recover
        # the actual times from the HR intervals where possible.
        if len(peaks) < 3:
            used_peak_times = derive_systolic_peaks(series["bvp"])
    else:
        used_peak_times = peaks
    if series["eda"] is not None:
        extract_eda(features, series["eda"])
    if series["temperature"] is not None:
        extract_temperature(features, series["temperature"])
    if series["steps"] is not None:
        extract_steps(features, series["steps"])

    # Tags and overall duration.
    all_valid_series = [item for item in series.values() if item is not None]
    duration = max((item.duration_sec for item in all_valid_series), default=np.nan)
    features["empatica__duration_sec"] = float(duration) if np.isfinite(duration) else np.nan
    features["empatica__sensor_count"] = float(sum(item is not None for item in series.values()))
    extract_tags(features, tags, duration if np.isfinite(duration) else 0.0)

    # Cross-modal and windowed analysis.
    extract_multimodal(
        features,
        series,
        dynamic_acc,
        hr_times if len(hr_times) else None,
        hr_values if len(hr_values) else None,
    )
    for window_sec in WINDOW_SECONDS:
        extract_window_features(features, series, used_peak_times, window_sec)

    # Sensor presence flags make missingness explicit and stable across rows.
    for sensor_name in SENSOR_KEYS:
        item = series[sensor_name]
        features[f"empatica__has_{sensor_name}"] = 1.0 if item is not None else 0.0
        if item is not None:
            features[f"empatica__{sensor_name}_duration_sec"] = item.duration_sec
            features[f"empatica__{sensor_name}_sample_count"] = float(item.n)
            features[f"empatica__{sensor_name}_sampling_frequency_hz"] = float(item.fs)

    return features


# -----------------------------------------------------------------------------
# Dataset discovery / labels
# -----------------------------------------------------------------------------


def normalize_result(value: object) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y", "positive", "pos"}:
            return 1.0
        if text in {"0", "false", "no", "n", "negative", "neg"}:
            return 0.0
        try:
            numeric = float(text)
        except ValueError:
            return np.nan
    else:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return np.nan
    return numeric if numeric in (0.0, 1.0) else np.nan


def load_session_results(path: Path) -> dict[tuple[str, str], float]:
    df = pd.read_excel(path)
    df.columns = [str(column).strip() for column in df.columns]
    required = {"SESSION_ID", "FOLDER_PATH", "RESULT"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"SESSION.xlsx missing columns: {sorted(missing)}")

    result_map: dict[tuple[str, str], float] = {}
    for _, row in df.iterrows():
        parts = [part for part in str(row["FOLDER_PATH"]).replace("\\", "/").split("/") if part]
        phase = next((value for value in PHASES if value in parts), None)
        if phase is None:
            continue
        session = str(row["SESSION_ID"]).strip()
        result_map[(session, phase)] = normalize_result(row["RESULT"])
    return result_map


def find_empatica_files(root: Path) -> list[dict]:
    if not root.exists():
        raise FileNotFoundError(f"CRONOS root does not exist: {root}")
    found: list[dict] = []
    for session_dir in sorted(root.glob("S*")):
        if not session_dir.is_dir():
            continue
        for phase in PHASES:
            phase_dir = session_dir / phase
            if not phase_dir.is_dir():
                continue
            files = sorted(path for path in phase_dir.glob("*.avro") if path.is_file())
            if files:
                found.append({"session": session_dir.name, "phase": phase, "paths": files})
    return found


def detect_root() -> Path:
    configured = os.environ.get("CRONOS_SESSION_ROOT")
    if configured:
        return Path(configured)
    return next((path for path in CRONOS_ROOT_CANDIDATES if path.exists()), CRONOS_ROOT_CANDIDATES[0])


def detect_session_excel() -> Path:
    configured = os.environ.get("CRONOS_SESSION_EXCEL")
    if configured:
        return Path(configured)
    return next((path for path in SESSION_EXCEL_CANDIDATES if path.exists()), SESSION_EXCEL_CANDIDATES[0])


# -----------------------------------------------------------------------------
# Dataset processing
# -----------------------------------------------------------------------------


def process_empatica_dataset(
    root_path: Path | str | None = None,
    output_dir: Path | str = OUTPUT_DIR,
    session_result_excel: Path | str | None = None,
) -> pd.DataFrame:
    root = Path(root_path) if root_path else detect_root()
    excel = Path(session_result_excel) if session_result_excel else detect_session_excel()
    output = Path(output_dir)

    result_map = load_session_results(excel)
    groups = find_empatica_files(root)
    print(f"[EMPATICA] Found {len(groups)} session-phase groups under {root}")

    rows: list[dict] = []
    for index, item in enumerate(groups, start=1):
        session = item["session"]
        phase = item["phase"]
        paths: list[Path] = item["paths"]
        print(f"[EMPATICA {index}/{len(groups)}] {session} | {phase} | {len(paths)} AVRO")

        row = {
            "session": session,
            "phase": phase,
            "result": result_map.get((session, phase), np.nan),
            "source_file": ";".join(path.name for path in paths),
            "source_file_count": len(paths),
            "status": "success",
        }
        try:
            row.update(extract_empatica_features(paths))
        except Exception as error:
            row["status"] = f"error: {type(error).__name__}: {error}"
            print(f"[EMPATICA ERROR] {paths[0]}: {error!r}")
        rows.append(row)

    dataframe = pd.DataFrame(rows)
    if dataframe.empty:
        output.mkdir(parents=True, exist_ok=True)
        dataframe.to_excel(output / "empatica.xlsx", sheet_name="empatica", index=False)
        return dataframe

    phase_order = {phase: i for i, phase in enumerate(PHASES)}
    dataframe["_phase_order"] = dataframe["phase"].map(phase_order).fillna(999)
    dataframe = (
        dataframe.sort_values(["session", "_phase_order"], kind="stable")
        .drop(columns=["_phase_order"])
        .reset_index(drop=True)
    )

    dataframe = drop_time_features(dataframe)
    output.mkdir(parents=True, exist_ok=True)
    output_path = output / "empatica.xlsx"
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        dataframe.to_excel(writer, sheet_name="empatica", index=False)

    error_count = int((dataframe["status"] != "success").sum())
    print(
        f"[EMPATICA] Rows={len(dataframe)}, Columns={len(dataframe.columns)}, "
        f"Errors={error_count}, Output={output_path}"
    )
    return dataframe


def validate_single_file(path: Path) -> dict:
    """Run a lightweight validation on one AVRO without requiring CRONOS folders."""
    series, peaks, tags, _, metadata = load_phase_series([path])
    summary = {
        "path": str(path),
        "records": metadata["record_count"],
        "device_model": metadata["device_models"],
        "schema_version": metadata["schema_versions"],
        "sensors": {
            key: None if series[key] is None else {
                "samples": series[key].n,
                "fs": series[key].fs,
                "duration_sec": series[key].duration_sec,
                "unit": series[key].unit,
            }
            for key in SENSOR_KEYS
        },
        "systolic_peaks": int(len(peaks)),
        "tags": int(len(tags)),
    }
    return summary


if __name__ == "__main__":
    # Normal CRONOS execution.
    process_empatica_dataset()
