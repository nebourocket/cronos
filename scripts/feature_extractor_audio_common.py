from __future__ import annotations

"""
CRONOS 研究用 WAV / Audio 特徴量抽出器 v2
=============================================

提示されたWAV抽出器を研究用途向けに整理した実装である。

重要な適用範囲
---------------
元のレビューにはPose、CCA、DTW、Granger、CRQAなど、別のクロスモーダル抽出器に属する
指摘が混在していた。そのため、このWAV専用実装へ存在しない概念を捏造して追加していない。
実際にWAVコードに存在する数値計算、QC、モデルbackend、クロスマイク解析、Excel出力を修正している。
近似実装やモデル依存特徴量は、列名と状態情報から識別できるようにしている。

設計原則
--------
1. 元の音声と解析用音声を分離して保持する。
2. QCは有限値を優先し、チャンネル単位で評価する。全NaN入力にも配慮する。
3. 音響特徴量は明示的な品質ゲートを通過した場合だけ計算する。
4. 欠損フレームをまたぐ差分統計を暗黙に計算しない。
5. スペクトル帯域積分はNyquist周波数と帯域境界を考慮する。
6. クロスマイク特徴量はpairwiseな有限区間を使い、overlapとQCを記録する。
7. モデルbackendでは実際の入力SRとモデル想定SRを分離して記録する。
8. 任意backendの失敗が他の特徴量や行全体を破壊しないようにする。
9. 近似特徴量には``__approx``を付けて区別する。
10. この段階では特徴量選択を行わず、抽出層として振る舞う。
11. provenance情報はプロセス単位でキャッシュし、不要な再計算を避ける。
12. セッション集約ではsource単位の値とduration-weighted集約を保持する。

主な必須依存:
    numpy pandas scipy soundfile openpyxl

主な任意依存:
    librosa opensmile openai-whisper torch transformers speechbrain pyannote.audio

実行例:
    python cronos_wav_feature_extractor_v2.py --mode file --input sample.wav
    python cronos_wav_feature_extractor_v2.py --mode session --root C:/cronos_data_edit/CRONOS_SESSION

環境変数:
    CRONOS_SESSION_ROOT / CRONOS_SESSION_EXCEL / CRONOS_OUTPUT_DIR
    WHISPER_MODEL / SSL_MODEL / SPEAKER_MODEL / EMOTION_MODEL / EVENT_MODEL
    PYANNOTE_MODEL / HF_TOKEN / CRONOS_SOURCE_GROUP_REGEX
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence
import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import warnings

from feature_model import resolve_model


def _load_local_dotenv() -> None:
    """プロジェクト直下等の.envから未設定の環境変数を読み込む。"""
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"]
    env_path = next((p for p in candidates if p.is_file()), None)
    if env_path is None:
        return
    try:
        for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"\"", "'"}:
                value = value[1:-1]
            os.environ.setdefault(key, value)
    except OSError:
        pass


_load_local_dotenv()

# ---------------------------------------------------------------------------
# CPU並列化の初期設定
# ---------------------------------------------------------------------------
# 24個の外側workerとBLAS内部スレッドが二重に増殖しないようにする。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from time_features import drop_time_features  # 試行時間に関係する列は出力しない（2026-10-10）
from scipy import linalg, signal, stats
from scipy.fft import dct
from scipy.signal import find_peaks

EPS = 1e-12
PHASES = ("PHASE1", "PHASE2", "PHASE3")
CROSSMIC_MAX_SECONDS = 10.0
CROSSMIC_TARGET_SR = 2000
COHERENCE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("0_250", 0.0, 250.0),
    ("250_1000", 250.0, 1000.0),
    ("1000_4000", 1000.0, 4000.0),
    ("4000_8000", 4000.0, 8000.0),
)

ROOT_CANDIDATES = (
    Path(r"C:/cronos_data_edit/CRONOS_SESSION"),
    Path(r"D:/cronos_data_edit/CRONOS_SESSION"),
    Path(r"/mnt/c/cronos_data_edit/CRONOS_SESSION"),
    Path(r"/mnt/d/cronos_data_edit/CRONOS_SESSION"),
)
SESSION_CANDIDATES = (
    Path(r"C:/cronos_data_edit/SESSION.xlsx"),
    Path(r"D:/cronos_data_edit/SESSION.xlsx"),
    Path(r"/mnt/c/cronos_data_edit/SESSION.xlsx"),
    Path(r"/mnt/d/cronos_data_edit/SESSION.xlsx"),
)
OUTPUT_CANDIDATES = (
    # スクリプトの置き場所の data/output を先に見る (worktree から動かしても main に書かない。#681)
    Path(__file__).resolve().parent.parent / "data" / "output",
    Path("/mnt/c/dev/cronos/data/output"),
    Path("C:/dev/cronos/data/output"),
    Path("D:/knowledge/dev/cronos/data/output"),
)

SOURCE_GROUP_PATTERNS: tuple[tuple[str, str], ...] = (
    ("trailing_dash_digits", r"-(\d+)$"),
    ("trailing_underscore_digits", r"_(\d+)$"),
)


# ---------------------------------------------------------------------------
# 設定と実行状態
# ---------------------------------------------------------------------------


@dataclass
class AudioConfig:
    target_sr: int | None = None
    preserve_native_sr: bool = False
    mono_for_core: bool = True
    mono_strategy: str = "mean"  # 平均 / ch0 / RMS最大のチャンネル

    frame_ms: float = 25.0
    hop_ms: float = 10.0
    n_fft: int = 1024
    n_mels: int = 64
    n_mfcc: int = 13
    fmin: float = 20.0
    fmax: float | None = None
    rolloffs: tuple[float, ...] = (0.50, 0.85, 0.95)

    spectral_bands: tuple[tuple[str, float, float | None], ...] = (
        ("sub", 20.0, 80.0),
        ("low", 80.0, 250.0),
        ("low_mid", 250.0, 500.0),
        ("mid", 500.0, 1000.0),
        ("high_mid", 1000.0, 2000.0),
        ("high", 2000.0, 4000.0),
        ("presence", 4000.0, 8000.0),
        ("brilliance", 8000.0, None),
    )
    spectral_slope_bands: tuple[tuple[str, float, float], ...] = (
        ("20_500", 20.0, 500.0),
        ("500_4000", 500.0, 4000.0),
        ("4000_8000", 4000.0, 8000.0),
    )

    normalize_peak: bool = False
    apply_preemphasis: bool = False
    preemphasis_coef: float = 0.97
    clip_threshold: float = 0.999

    min_valid_samples: int = 32
    min_finite_fraction: float = 0.5
    min_frame_valid_fraction: float = 0.80
    max_interpolation_gap_sec: float = 0.05
    energy_vad_multiplier: float = 2.0
    energy_vad_floor_dbfs: float = -45.0

    max_audio_seconds_for_models: float | None = None
    min_model_chunk_valid_fraction: float = 0.80
    emotion_segment_seconds: float = 5.0  # 感情分類の窓長 [秒]
    event_segment_seconds: float = 10.24  # AST の音イベント分類。開発者公開実装の規定入力長 [秒]
    event_probability_threshold: float = 0.5

    use_opensmile: bool = True
    opensmile_feature_set: str = "eGeMAPSv02"
    opensmile_feature_level: str = "Functionals"

    whisper_model: str | None = None
    # None = 30 秒の窓ごとに whisper_languages の中から言語を判定する (実験では英語と日本語の両方を使う, #672)
    whisper_language: str | None = None
    whisper_languages: tuple[str, ...] = ("ja", "en")
    # Whisper の空耳 (無音の窓の「おやすみなさい」「Thank you.」) を除く (#677)。Whisper の区間を残すのは,
    # pyannote の発話区間と少しでも重なり, かつ no_speech_prob <= whisper_heard_max_no_speech のときだけ。
    # 0.7 は 2026-10-24 に 9 試行の区間ごとの値を見て決めた (発話区間と重なる本当の発話は 0.605 以下,
    # 重なる空耳は 0.78 以上)。no_speech_prob だけでは分けられない (空耳 0.45〜0.48 と部屋のマイクの
    # 小さい声 0.40 が重なる) ので発話区間を使う。発話区間の外の音を 0 にして入れると, 別の空耳
    # (「ご視聴ありがとうございました」) が出るのでしない
    whisper_heard_max_no_speech: float = 0.7
    # 発話区間と no_speech_prob をすり抜ける決まった空耳の文 (#681)。部屋のマイクは雑音でも発話区間が出るので,
    # 「おやすみなさい」が Wallcam の 5 試行に残っていた。単語の時刻をつけると区間が短く直され, 単語の確からしさも
    # 本当の発話と重なるので数値では分けられない。犬との実験で言うことの無い文だけを入れる (「Thank you」は
    # 参加者が本当に言うことがあるので入れない)。比べるときは記号と空白を除く
    whisper_hallucination_texts: tuple[str, ...] = ("おやすみなさい", "ご視聴ありがとうございました")
    whisper_word_timestamps: bool = True

    ssl_model: str | None = None
    speaker_model: str | None = None
    emotion_model: str | None = None
    event_model: str | None = None
    pyannote_model: str | None = None
    hf_token: str | None = None

    model_device: str = "auto"  # 自動 / CPU / CUDA
    use_fp16_on_cuda: bool = True
    gpu_batch_size: int = 16
    runtime_cpu_workers: int = 24

    f0_min_hz: float = 50.0
    f0_max_hz: float = 600.0
    f0_frame_ms: float = 80.0
    f0_hop_ms: float = 10.0
    formant_lpc_order: int = 18
    formant_min_hz: float = 90.0
    formant_max_hz: float = 5000.0

    compute_channel_features: bool = True
    compute_multimic_features: bool = True
    assume_crossmic_synchronized: bool = False
    crossmic_align_by_gcc: bool = True
    crossmic_max_tdoa_sec: float = 0.05

    save_long_form: bool = False
    compute_cpp: bool = True
    native_acoustic_path: bool = True
    hash_inputs: bool = False
    save_parquet: bool = False



@dataclass
class AudioRecord:
    signal: np.ndarray
    native_signal: np.ndarray
    analysis_valid_mask: np.ndarray
    native_valid_mask: np.ndarray
    sample_rate: int
    original_sample_rate: int
    channels: int
    subtype: str
    path: Path


@dataclass
class ModelCache:
    whisper_models: dict[str, Any]
    ssl_models: dict[str, tuple[Any, Any]]
    speaker_models: dict[str, Any]
    classifier_models: dict[str, Any]
    pyannote_models: dict[str, Any]


MODEL_CACHE = ModelCache({}, {}, {}, {}, {})

# モデルの初期化・cache更新を直列化する。
import threading
MODEL_CACHE_LOCK = threading.RLock()
# GPU推論そのものを直列化し、同一GPUでのVRAM急増や競合を防ぐ。
MODEL_INFERENCE_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# 汎用ユーティリティ
# ---------------------------------------------------------------------------


def optional_import(name: str):
    try:
        return __import__(name)
    except ImportError:
        return None


def sanitize_name(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9_]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "unknown"


def finite(x: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def finite_mask(x: np.ndarray | Sequence[float]) -> np.ndarray:
    return np.isfinite(np.asarray(x, dtype=np.float64))


def safe_db(value: float | np.ndarray, floor_db: float = -160.0):
    arr = np.asarray(value, dtype=np.float64)
    result = 20.0 * np.log10(np.maximum(np.abs(arr), EPS))
    result = np.maximum(result, floor_db)
    return result.item() if result.ndim == 0 else result


def safe_power_db(value: float | np.ndarray, floor_db: float = -160.0):
    arr = np.asarray(value, dtype=np.float64)
    result = 10.0 * np.log10(np.maximum(np.abs(arr), EPS))
    result = np.maximum(result, floor_db)
    return result.item() if result.ndim == 0 else result


def zero_fill_invalid(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def robust_positive(value: float, default: float = EPS) -> float:
    return float(value) if np.isfinite(value) and value > 0 else default


def version_of(module_name: str) -> str:
    module = optional_import(module_name)
    if module is None:
        return "unavailable"
    return str(getattr(module, "__version__", "unknown"))


# ---------------------------------------------------------------------------
# パス設定
# ---------------------------------------------------------------------------
# 要求仕様の候補順序（Windows表記 → WSL表記）を厳守する。
# Windowsネイティブ実行では C:/... が、WSL実行では /mnt/c/... が存在する。
# どちらで実行しても先に存在する候補へフォールバックできるよう4件/4件/3件を保持する。


def _expand_path_variants(path: Path) -> list[Path]:
    """Windows表記とWSL表記を相互変換した候補を返す。"""
    candidates: list[Path] = [path]
    text = str(path).replace("\\", "/")
    # C:/... -> /mnt/c/...
    win_match = re.match(r"^([A-Za-z]):/(.*)$", text)
    if win_match:
        drive = win_match.group(1).lower()
        rest = win_match.group(2)
        candidates.append(Path(f"/mnt/{drive}/{rest}"))
    # /mnt/c/... -> C:/... / c:/...
    mnt_match = re.match(r"^/mnt/([A-Za-z])/(.*)$", text)
    if mnt_match:
        drive = mnt_match.group(1)
        rest = mnt_match.group(2)
        candidates.append(Path(f"{drive.upper()}:/{rest}"))
        candidates.append(Path(f"{drive.lower()}:/{rest}"))
    # 重複除去（順序保持）
    seen: set[str] = set()
    unique: list[Path] = []
    for cand in candidates:
        key = str(cand)
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        for variant in _expand_path_variants(path):
            if variant.exists():
                return variant
    return None


def detect_root() -> Path:
    configured = os.environ.get("CRONOS_SESSION_ROOT")
    if configured:
        found = _first_existing([Path(configured)])
        if found is not None:
            return found
        print(
            f"[WARN] CRONOS_SESSION_ROOT={configured!r} は存在しないため候補へフォールバックする。",
            file=sys.stderr,
        )
    found = _first_existing(ROOT_CANDIDATES)
    if found is not None:
        return found
    raise FileNotFoundError(
        "CRONOS_SESSION が見つからない。候補="
        + ", ".join(str(p) for p in ROOT_CANDIDATES)
        + "。--root か CRONOS_SESSION_ROOT で実在パスを指定すること。"
    )


def detect_session_excel() -> Path:
    configured = os.environ.get("CRONOS_SESSION_EXCEL")
    if configured:
        found = _first_existing([Path(configured)])
        if found is not None:
            return found
        print(
            f"[WARN] CRONOS_SESSION_EXCEL={configured!r} は存在しないため候補へフォールバックする。",
            file=sys.stderr,
        )
    found = _first_existing(SESSION_CANDIDATES)
    if found is not None:
        return found
    raise FileNotFoundError(
        "SESSION.xlsx が見つからない。候補="
        + ", ".join(str(p) for p in SESSION_CANDIDATES)
        + "。--session-excel か CRONOS_SESSION_EXCEL で実在パスを指定すること。"
    )


def detect_output_dir() -> Path:
    configured = os.environ.get("CRONOS_OUTPUT_DIR")
    if configured:
        # 出力先は存在しなくても作成可能なため、親ディレクトリの実在性だけ確認する。
        # 環境変数が WSL/Windows の逆表記で書かれていた場合は実在する表記へ読み替える。
        found = _first_existing([Path(configured)])
        if found is not None:
            return found
        for variant in _expand_path_variants(Path(configured)):
            try:
                variant.mkdir(parents=True, exist_ok=True)
            except OSError:
                continue
            if variant.exists():
                return variant
        return Path(configured)
    found = _first_existing(OUTPUT_CANDIDATES)
    if found is not None:
        return found
    # どれも存在しない場合は要求仕様の先頭（/mnt/c/...）を作成して返す。
    # 従来は存在しない C:/... を返して相対パス「C:/...」フォルダを誤生成していた。
    first = OUTPUT_CANDIDATES[0]
    first.mkdir(parents=True, exist_ok=True)
    return first


# ---------------------------------------------------------------------------
# 音声入出力とリサンプリング
# ---------------------------------------------------------------------------


def resample_audio(
    data: np.ndarray, sr_in: int, sr_out: int
) -> tuple[np.ndarray, np.ndarray]:
    """NaNを周辺へ拡散させずにリサンプリングし、出力有効マスクも返す。"""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if sr_in <= 0 or sr_out <= 0:
        raise ValueError(f"Invalid sample rate: {sr_in} -> {sr_out}")
    if int(sr_in) == int(sr_out):
        mask = np.isfinite(arr).astype(np.float64)
        return arr.copy(), mask

    finite_mask_in = np.isfinite(arr)
    filled = arr.copy()
    # 補間値はresampling filterの入力を安定化するためだけに利用する。
    # 出力では有効マスクに基づき元来不正だった領域を再びNaN化する。
    for c in range(arr.shape[1]):
        m = finite_mask_in[:, c]
        if not np.any(m):
            filled[:, c] = 0.0
            continue
        idx = np.arange(arr.shape[0])
        valid_idx = idx[m]
        valid_vals = arr[m, c]
        filled[:, c] = np.interp(idx, valid_idx, valid_vals)

    g = math.gcd(int(sr_in), int(sr_out))
    up = int(sr_out // g)
    down = int(sr_in // g)
    out = signal.resample_poly(filled, up, down, axis=0)
    mask = signal.resample_poly(finite_mask_in.astype(np.float64), up, down, axis=0)
    # filter端部の微小な負値/1超過を抑え、十分な被覆率だけをvalidとする。
    mask = np.clip(mask, 0.0, 1.0)
    valid_out = mask >= 0.999
    out = np.asarray(out, dtype=np.float64)
    out[~valid_out] = np.nan
    return out, mask


def load_audio(path: Path, config: AudioConfig) -> AudioRecord:
    sf = optional_import("soundfile")
    if sf is None:
        raise ImportError("soundfile is required: pip install soundfile")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    data, sr = sf.read(str(path), always_2d=True, dtype="float64")
    info = sf.info(str(path))
    subtype = str(getattr(info, "subtype", "unknown"))
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        data = data[:, None]
    if data.shape[0] == 0:
        raise ValueError(f"Empty audio file: {path}")

    original_sr = int(sr)
    channels = int(data.shape[1])
    native_data = data.copy()

    analysis_data = data.copy()
    analysis_valid_mask = np.isfinite(analysis_data).astype(np.float64)
    if config.normalize_peak:
        finite_values = finite(analysis_data)
        peak = float(np.max(np.abs(finite_values))) if finite_values.size else 0.0
        if peak > EPS:
            analysis_data = analysis_data / peak

    target_sr = original_sr if config.preserve_native_sr or config.target_sr is None else int(config.target_sr)
    if target_sr != original_sr:
        analysis_data, analysis_valid_mask = resample_audio(analysis_data, original_sr, target_sr)
    else:
        analysis_valid_mask = np.isfinite(analysis_data).astype(np.float64)

    return AudioRecord(
        signal=analysis_data,
        native_signal=native_data,
        analysis_valid_mask=np.asarray(analysis_valid_mask, dtype=np.float64),
        native_valid_mask=np.isfinite(native_data).astype(np.float64),
        sample_rate=int(target_sr),
        original_sample_rate=original_sr,
        channels=channels,
        subtype=subtype,
        path=path,
    )


def downmix_channels_with_mask(
    data: np.ndarray,
    valid_mask: np.ndarray | None = None,
    strategy: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """モノ化した信号と、モノ化後の有効率マスクを同時に返す。"""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("Audio data must be a non-empty 1-D/2-D array")
    if valid_mask is None:
        vm = np.isfinite(arr).astype(np.float64)
    else:
        vm = np.asarray(valid_mask, dtype=np.float64)
        if vm.ndim == 1:
            vm = vm[:, None]
        if vm.shape != arr.shape:
            raise ValueError(f"valid_mask shape mismatch: {vm.shape} != {arr.shape}")
        vm = np.where(np.isfinite(vm), np.clip(vm, 0.0, 1.0), 0.0)

    finite_arr = np.where(np.isfinite(arr), arr, 0.0)
    strategy = strategy.lower()

    if strategy == "channel0":
        return finite_arr[:, 0].copy(), vm[:, 0].copy()

    if strategy == "max_rms":
        rms = np.full(arr.shape[1], -np.inf, dtype=np.float64)
        for c in range(arr.shape[1]):
            valid = vm[:, c] >= 0.999
            vals = arr[valid, c]
            if vals.size:
                rms[c] = math.sqrt(float(np.mean(vals * vals)))
        idx = int(np.argmax(rms))
        return finite_arr[:, idx].copy(), vm[:, idx].copy()

    if strategy != "mean":
        raise ValueError(f"Unknown mono strategy: {strategy}")

    numerator = np.sum(finite_arr * vm, axis=1)
    denominator = np.sum(vm, axis=1)
    mono = np.divide(numerator, denominator, out=np.full(arr.shape[0], np.nan), where=denominator > 0)
    # 「何chが有効だったか」を0..1へ正規化してvalidityとして保存する。
    mono_valid = denominator / float(arr.shape[1])
    return mono, mono_valid


def downmix_channels(data: np.ndarray, strategy: str = "mean") -> np.ndarray:
    """後方互換用のモノ化関数。"""
    mono, _ = downmix_channels_with_mask(data, np.isfinite(np.asarray(data)).astype(np.float64), strategy)
    return mono


def fill_short_invalid_gaps(
    x: np.ndarray,
    valid_mask: np.ndarray,
    sr: int,
    max_gap_sec: float,
) -> np.ndarray:
    """短い欠損runだけを線形補間し、長い欠損・端部欠損は保持する。"""
    arr = np.asarray(x, dtype=np.float64).reshape(-1).copy()
    mask = np.asarray(valid_mask, dtype=np.float64).reshape(-1) >= 0.999
    mask &= np.isfinite(arr)
    if arr.size == 0 or not np.any(mask):
        return arr
    max_gap = int(round(max(float(max_gap_sec), 0.0) * max(int(sr), 1)))
    if max_gap <= 0:
        return arr
    invalid = ~mask
    edges = np.diff(np.r_[False, invalid, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    result = arr.copy()
    for start_idx, end_idx_exclusive in zip(starts, ends):
        end_idx = int(end_idx_exclusive) - 1
        gap_len = int(end_idx - start_idx + 1)
        if gap_len > max_gap or start_idx == 0 or end_idx == arr.size - 1:
            continue
        left = int(start_idx - 1)
        right = int(end_idx + 1)
        if not mask[left] or not mask[right]:
            continue
        result[start_idx:end_idx + 1] = np.interp(
            np.arange(start_idx, end_idx + 1),
            np.asarray([left, right]),
            np.asarray([arr[left], arr[right]]),
        )
    return result


# ---------------------------------------------------------------------------
# 統計量とフレーム分割
# ---------------------------------------------------------------------------


def safe_stat_dict(values: np.ndarray, prefix: str, include_cv: bool = True) -> dict[str, float]:
    names = (
        "mean", "std", "min", "max", "range", "median", "rms",
        "q01", "q05", "q25", "q75", "q95", "q99", "iqr", "mad",
        "cv", "skew", "kurtosis", "l2_energy", "abs_mean",
    )
    out = {f"{prefix}__{name}": np.nan for name in names}
    x = finite(values)
    if x.size < 2:
        if x.size == 1:
            value = float(x[0])
            for name in ("mean", "min", "max", "median", "q01", "q05", "q25", "q75", "q95", "q99", "rms", "abs_mean"):
                out[f"{prefix}__{name}"] = value
            out[f"{prefix}__range"] = 0.0
            out[f"{prefix}__l2_energy"] = value * value
        return out

    med = float(np.median(x))
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))
    q01, q05, q25, q75, q95, q99 = np.percentile(x, [1, 5, 25, 75, 95, 99])
    out.update({
        f"{prefix}__mean": mean,
        f"{prefix}__std": std,
        f"{prefix}__min": float(np.min(x)),
        f"{prefix}__max": float(np.max(x)),
        f"{prefix}__range": float(np.ptp(x)),
        f"{prefix}__median": med,
        f"{prefix}__rms": float(np.sqrt(np.mean(x * x))),
        f"{prefix}__q01": float(q01),
        f"{prefix}__q05": float(q05),
        f"{prefix}__q25": float(q25),
        f"{prefix}__q75": float(q75),
        f"{prefix}__q95": float(q95),
        f"{prefix}__q99": float(q99),
        f"{prefix}__iqr": float(q75 - q25),
        f"{prefix}__mad": float(np.median(np.abs(x - med))),
        f"{prefix}__cv": float(std / abs(mean)) if include_cv and abs(mean) > 1e-8 else np.nan,
        f"{prefix}__skew": float(stats.skew(x, bias=False)) if x.size >= 3 and std > EPS else np.nan,
        f"{prefix}__kurtosis": float(stats.kurtosis(x, fisher=True, bias=False)) if x.size >= 4 and std > EPS else np.nan,
        f"{prefix}__l2_energy": float(np.sum(x * x)),
        f"{prefix}__abs_mean": float(np.mean(np.abs(x))),
    })
    return out


def _frame_signal(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    frame = max(1, int(frame))
    hop = max(1, int(hop))
    if arr.size == 0:
        return np.zeros((0, frame), dtype=np.float64)
    if arr.size < frame:
        return np.pad(arr, (0, frame - arr.size))[None, :]
    count = 1 + (arr.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(count)[:, None]
    return arr[idx]


def _frame_times(n_frames: int, hop: int, sr: int) -> np.ndarray:
    return np.arange(n_frames, dtype=np.float64) * hop / max(float(sr), EPS)


def temporal_summary(
    values: np.ndarray,
    prefix: str,
    fs_hz: float,
    mask: np.ndarray | None = None,
    include_cv: bool = True,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    valid = np.isfinite(arr)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool).reshape(-1)
    positions = np.flatnonzero(valid)
    x = arr[valid]
    out = safe_stat_dict(x, prefix, include_cv=include_cv)
    if x.size < 2:
        out[f"{prefix}__slope_per_sec"] = np.nan
        return out

    if x.size >= 3:
        out[f"{prefix}__slope_per_sec"] = float(np.polyfit(positions / max(fs_hz, EPS), x, 1)[0])
    else:
        out[f"{prefix}__slope_per_sec"] = np.nan

    # 欠損フレームをまたいだ差分は計算しない。
    contiguous_pairs = np.diff(positions) == 1
    dx = np.diff(x)[contiguous_pairs]
    out.update(safe_stat_dict(dx, f"{prefix}__delta", include_cv=False))

    # 2次差分は実際に連続している3フレームからのみ計算する。
    if x.size >= 3:
        p0, p1, p2 = positions[:-2], positions[1:-1], positions[2:]
        triple = (p1 == p0 + 1) & (p2 == p1 + 1)
        ddx = x[2:] - 2.0 * x[1:-1] + x[:-2]
        ddx = ddx[triple]
    else:
        ddx = np.array([], dtype=np.float64)
    out.update(safe_stat_dict(ddx, f"{prefix}__delta2", include_cv=False))
    return out


# ---------------------------------------------------------------------------
# 品質管理と波形統計
# ---------------------------------------------------------------------------


def waveform_quality_features(
    data: np.ndarray,
    sr: int,
    prefix: str,
    clip_threshold: float = 0.999,
    min_valid_samples: int = 32,
    min_finite_fraction: float = 0.5,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    x = np.asarray(data, dtype=np.float64).reshape(-1)
    finite_indicator = np.isfinite(x)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=np.float64).reshape(-1)
        if vm.shape != x.shape:
            raise ValueError(f"valid_mask shape mismatch: {vm.shape} != {x.shape}")
        valid_indicator = finite_indicator & (vm >= 0.999)
    else:
        valid_indicator = finite_indicator
    finite_x = x[valid_indicator]
    n_total = int(x.size)
    n_valid = int(finite_x.size)
    finite_fraction = float(n_valid / n_total) if n_total else np.nan
    insufficient = (n_valid < int(min_valid_samples)) or (
        np.isfinite(finite_fraction) and finite_fraction < float(min_finite_fraction)
    )

    out: dict[str, float] = {
        f"{prefix}__sample_count": float(n_total),
        f"{prefix}__duration_sec": float(n_total / sr) if sr else np.nan,
        f"{prefix}__nan_count": float(n_total - n_valid),
        f"{prefix}__nan_rate": float(1.0 - finite_fraction) if np.isfinite(finite_fraction) else np.nan,
        f"{prefix}__finite_fraction": finite_fraction,
        f"{prefix}__dc_offset": float(np.mean(finite_x)) if n_valid else np.nan,
        f"{prefix}__peak_dbfs": float(safe_db(np.max(np.abs(finite_x)))) if n_valid else np.nan,
        f"{prefix}__clipping_rate": float(np.mean(np.abs(finite_x) >= clip_threshold)) if n_valid else np.nan,
        f"{prefix}__quality__valid_sample_count": float(n_valid),
        f"{prefix}__quality__insufficient_samples": float(insufficient),
        f"{prefix}__quality__feature_valid": 0.0 if insufficient else 1.0,
    }
    out.update(safe_stat_dict(finite_x, f"{prefix}__waveform"))

    for suffix in ("noise_floor_rms", "noise_floor_dbfs", "dynamic_range_db"):
        out[f"{prefix}__quality__{suffix}"] = np.nan

    if insufficient:
        return out

    # フレーム長は固定し、無効サンプルの0置換はQC用RMSの計算に限定する。
    frame = max(256, int(round(sr * 0.025)))
    hop = max(1, int(round(sr * 0.010)))
    frames = _frame_signal(zero_fill_invalid(fill_short_invalid_gaps(x, valid_indicator.astype(np.float64), sr, 0.05)), frame, hop)
    if frames.size == 0:
        return out
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    if rms.size:
        quiet = rms <= np.percentile(rms, 20)
        floor_rms = float(np.median(rms[quiet])) if np.any(quiet) else float(np.percentile(rms, 20))
        low_rms = max(float(np.percentile(rms, 5)), EPS)
        high_rms = max(float(np.percentile(rms, 95)), low_rms)
        out[f"{prefix}__quality__noise_floor_rms"] = floor_rms
        out[f"{prefix}__quality__noise_floor_dbfs"] = float(safe_db(floor_rms))
        out[f"{prefix}__quality__dynamic_range_db"] = float(safe_db(high_rms / low_rms))
    return out


def channel_features(record: AudioRecord, prefix: str, config: AudioConfig) -> dict[str, float]:
    out: dict[str, float] = {}
    for c in range(record.channels):
        out.update(waveform_quality_features(
            record.signal[:, c],
            record.sample_rate,
            f"{prefix}__qc__analysis__ch{c}",
            config.clip_threshold,
            config.min_valid_samples,
            config.min_finite_fraction,
        ))

    for i in range(record.channels):
        for j in range(i + 1, record.channels):
            a = record.signal[:, i]
            b = record.signal[:, j]
            valid = np.isfinite(a) & np.isfinite(b)
            key = f"{prefix}__channels__pair_{i}_{j}"
            out[f"{key}__valid_sample_count"] = float(np.count_nonzero(valid))
            out[f"{key}__valid_ratio"] = float(np.mean(valid)) if valid.size else np.nan
            if not np.any(valid):
                out[f"{key}__rms_ratio"] = np.nan
                out[f"{key}__correlation"] = np.nan
                continue
            av = a[valid]
            bv = b[valid]
            ar = math.sqrt(float(np.mean(av * av)))
            br = math.sqrt(float(np.mean(bv * bv)))
            out[f"{key}__rms_ratio"] = float(ar / max(br, EPS))
            out[f"{key}__correlation"] = (
                float(np.corrcoef(av, bv)[0, 1])
                if np.std(av) > EPS and np.std(bv) > EPS and av.size >= 3
                else np.nan
            )
    return out


# ---------------------------------------------------------------------------
# PSDとスペクトル特徴
# ---------------------------------------------------------------------------


def _continuous_valid_segments(x: np.ndarray, valid_mask: np.ndarray | None = None, min_samples: int = 4):
    """連続した有効区間だけを返す。欠損を跨いだ信号連結を防ぐ。"""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    valid = np.isfinite(arr)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=np.float64).reshape(-1)
        if vm.shape != arr.shape:
            raise ValueError(f"valid_mask shape mismatch: {vm.shape} != {arr.shape}")
        valid &= vm >= 0.999
    if not np.any(valid):
        return []
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [arr[s:e] for s, e in zip(starts, ends) if (e - s) >= min_samples]


def welch_psd(
    x: np.ndarray,
    sr: int,
    n_fft: int,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """連続valid区間ごとにWelch PSDを計算し、共通周波数軸へ長さ重み平均する。"""
    segments = _continuous_valid_segments(x, valid_mask, min_samples=4)
    if not segments:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    requested_nfft = max(16, int(n_fft))
    max_seg_len = max(len(seg) for seg in segments)
    common_nperseg = min(max(256, requested_nfft), max_seg_len)
    common_nperseg = max(4, int(common_nperseg))
    common_nfft = max(requested_nfft, common_nperseg)
    target_freq = np.fft.rfftfreq(common_nfft, 1.0 / float(sr))
    psds = []
    weights = []
    for seg in segments:
        nperseg = min(common_nperseg, len(seg))
        if nperseg < 4:
            continue
        noverlap = nperseg // 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            f, p = signal.welch(
                seg, fs=sr, window="hann", nperseg=nperseg,
                noverlap=noverlap, nfft=common_nfft, detrend="constant",
                scaling="density",
            )
        if f.size == target_freq.size:
            pi = p
        else:
            pi = np.interp(target_freq, f, p, left=np.nan, right=np.nan)
        if np.isfinite(pi).any():
            psds.append(np.nan_to_num(pi, nan=0.0, posinf=0.0, neginf=0.0))
            weights.append(float(len(seg)))
    if not psds:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    P = np.asarray(psds, dtype=np.float64)
    W = np.asarray(weights, dtype=np.float64)
    p_mean = np.average(P, axis=0, weights=W)
    return target_freq.astype(np.float64), p_mean.astype(np.float64)


def integrate_band(f: np.ndarray, p: np.ndarray, low: float, high: float) -> float:
    if high <= low or f.size < 2:
        return np.nan
    lo = max(float(low), float(f[0]))
    hi = min(float(high), float(f[-1]))
    if hi <= lo:
        return np.nan
    mask = (f >= lo) & (f <= hi)
    xs = f[mask]
    ys = p[mask]
    if xs.size < 2 or xs[0] > lo + EPS:
        xs = np.insert(xs, 0, lo)
        ys = np.insert(ys, 0, float(np.interp(lo, f, p)))
    elif abs(xs[0] - lo) > EPS:
        xs = np.insert(xs, 0, lo)
        ys = np.insert(ys, 0, float(np.interp(lo, f, p)))
    if xs[-1] < hi - EPS:
        xs = np.append(xs, hi)
        ys = np.append(ys, float(np.interp(hi, f, p)))
    elif abs(xs[-1] - hi) > EPS:
        xs = np.append(xs, hi)
        ys = np.append(ys, float(np.interp(hi, f, p)))
    if xs.size < 2:
        return np.nan
    return float(np.trapezoid(ys, xs) if hasattr(np, "trapezoid") else np.trapz(ys, xs))


def spectral_features(
    x: np.ndarray,
    sr: int,
    config: AudioConfig,
    prefix: str,
    valid_mask: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    out: dict[str, float] = {}
    extras: dict[str, np.ndarray] = {}
    f, p = welch_psd(x, sr, config.n_fft, valid_mask=valid_mask)
    if f.size < 2:
        return out, extras

    nyquist = float(sr) / 2.0
    max_f = min(float(config.fmax) if config.fmax is not None else nyquist, nyquist)
    min_f = max(0.0, float(config.fmin))
    keep = (f >= min_f) & (f <= max_f) & np.isfinite(p) & (p >= 0)
    f = f[keep]
    p = p[keep]
    if f.size < 2 or np.sum(p) <= EPS:
        return out, extras

    p_sum = float(np.sum(p))
    total = integrate_band(f, p, float(f[0]), float(f[-1]))
    prob = p / max(p_sum, EPS)
    centroid = float(np.sum(f * p) / p_sum)
    bandwidth = float(np.sqrt(np.sum((f - centroid) ** 2 * p) / p_sum))
    flatness = float(np.exp(np.mean(np.log(p + EPS))) / (np.mean(p) + EPS))
    entropy = float(-np.sum(prob * np.log2(prob + EPS)) / max(np.log2(len(prob)), EPS))
    cumulative = np.cumsum(p) / max(p_sum, EPS)
    dominant_idx = int(np.argmax(p))
    positive_power = p > EPS
    slope = (
        float(np.polyfit(np.log10(f[positive_power]), np.log10(p[positive_power]), 1)[0])
        if np.count_nonzero(positive_power) >= 3 and np.all(f[positive_power] > 0)
        else np.nan
    )

    out.update({
        f"{prefix}__spectral__frequency_axis_source": "wav_file_or_explicit_analysis_rate",
        f"{prefix}__spectral__sample_rate_hz": float(sr),
        f"{prefix}__spectral__psd_integral": total,
        f"{prefix}__spectral__nyquist_hz": nyquist,
        f"{prefix}__spectral__analysis_fmin_hz": float(f[0]),
        f"{prefix}__spectral__analysis_fmax_hz": float(f[-1]),
        f"{prefix}__spectral__dominant_frequency_hz": float(f[dominant_idx]),
        f"{prefix}__spectral__centroid_hz": centroid,
        f"{prefix}__spectral__bandwidth_hz": bandwidth,
        f"{prefix}__spectral__flatness": flatness,
        f"{prefix}__spectral__frequency_bin_entropy": entropy,
        f"{prefix}__spectral__peak_psd_db": float(safe_power_db(p[dominant_idx])),
        f"{prefix}__spectral__log_frequency_slope": slope,
    })

    for q in config.rolloffs:
        q = float(q)
        if 0.0 < q <= 1.0:
            idx = min(int(np.searchsorted(cumulative, q, side="left")), len(f) - 1)
            out[f"{prefix}__spectral__rolloff_{int(round(q * 100)):02d}_hz"] = float(f[idx])

    if bandwidth > EPS:
        out[f"{prefix}__spectral__skewness"] = float(np.sum(((f - centroid) / bandwidth) ** 3 * p) / p_sum)
        out[f"{prefix}__spectral__kurtosis"] = float(np.sum(((f - centroid) / bandwidth) ** 4 * p) / p_sum - 3.0)
    else:
        out[f"{prefix}__spectral__skewness"] = np.nan
        out[f"{prefix}__spectral__kurtosis"] = np.nan

    for band_name, low, high in config.spectral_slope_bands:
        hi = min(float(high), max_f)
        lo = max(float(low), min_f)
        mask = (f >= lo) & (f <= hi) & positive_power & (f > 0)
        if np.count_nonzero(mask) >= 3:
            out[f"{prefix}__spectral__log_frequency_slope_{band_name}"] = float(
                np.polyfit(np.log10(f[mask]), np.log10(p[mask]), 1)[0]
            )
        else:
            out[f"{prefix}__spectral__log_frequency_slope_{band_name}"] = np.nan

    # 上限が未指定の帯域はNyquist周波数までとし、意図した帯域幅に対する被覆率を計算する。
    for name, low, high in config.spectral_bands:
        requested_high = nyquist if high is None else float(high)
        requested_low = float(low)
        requested_width = max(requested_high - requested_low, EPS)
        observed_low = max(requested_low, min_f, 0.0)
        observed_high = min(requested_high, max_f, nyquist)
        coverage = max(0.0, min(1.0, (observed_high - observed_low) / requested_width)) if observed_high > observed_low else 0.0
        out[f"{prefix}__spectral__band_{name}__coverage"] = float(coverage)
        val = integrate_band(f, p, observed_low, observed_high) if coverage > 0 else np.nan
        out[f"{prefix}__spectral__band_{name}__power"] = val
        out[f"{prefix}__spectral__band_{name}__power_db"] = (
            float(safe_power_db(val)) if np.isfinite(val) and val > 0 else np.nan
        )
        out[f"{prefix}__spectral__band_{name}__relative"] = (
            float(val / total) if np.isfinite(val) and np.isfinite(total) and total > EPS else np.nan
        )

    # alpha ratioは1-4 kHzと50 Hz-1 kHzの電力比をdBで定義する。
    e_high = integrate_band(f, p, 1000.0, min(4000.0, max_f))
    e_low = integrate_band(f, p, 50.0, min(1000.0, max_f))
    out[f"{prefix}__spectral__alpha_ratio_db"] = (
        float(10.0 * np.log10(e_high / max(e_low, EPS)))
        if np.isfinite(e_high) and e_high > 0 and np.isfinite(e_low) and e_low > 0
        else np.nan
    )

    # 近似spectral contrast：6つの対数帯域について、対数電力の上位分位点と下位分位点の差を求める。
    contrast_low = max(200.0, float(f[1]))
    contrast_high = max_f
    if contrast_high > contrast_low:
        edges = np.geomspace(contrast_low, contrast_high, 7)
    else:
        edges = np.array([], dtype=np.float64)
    for b in range(6):
        key = f"{prefix}__spectral__contrast_{b}"
        if edges.size != 7:
            out[key] = np.nan
            continue
        mask = (f >= edges[b]) & (f < edges[b + 1]) & positive_power
        out[key] = (
            float(np.percentile(np.log10(p[mask] + EPS), 80) - np.percentile(np.log10(p[mask] + EPS), 10))
            if np.count_nonzero(mask) >= 4 else np.nan
        )

    extras["psd_frequency_hz"] = f
    extras["psd_density"] = p
    return out, extras


def frame_spectral_features(
    frames: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
    prefix: str,
    valid_frame_mask: np.ndarray | None = None,
) -> dict[str, float]:
    x = np.asarray(frames, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        return {}
    n_fft = max(int(n_fft), int(x.shape[1]))
    win = np.hanning(x.shape[1])
    X = np.fft.rfft(x * win[None, :], n=n_fft, axis=1)
    P = np.abs(X) ** 2
    F = np.fft.rfftfreq(n_fft, 1.0 / sr)
    sums = np.sum(P, axis=1) + EPS
    centroids = np.sum(P * F[None, :], axis=1) / sums
    bandwidths = np.sqrt(np.sum(P * (F[None, :] - centroids[:, None]) ** 2, axis=1) / sums)
    normalized = P / sums[:, None]
    if x.shape[0] >= 2:
        d_spec = np.diff(normalized, axis=0)
        flux_l2 = np.sqrt(np.sum(d_spec * d_spec, axis=1))
        flux_l1 = np.sum(np.abs(d_spec), axis=1)
        flux_pos = np.sum(np.maximum(d_spec, 0.0), axis=1)
    else:
        flux_l2 = flux_l1 = flux_pos = np.array([], dtype=np.float64)
    frame_rate = float(sr) / max(int(hop), 1)
    out: dict[str, float] = {}
    out.update(temporal_summary(centroids, f"{prefix}__frame_spectral_centroid", frame_rate, mask=valid_frame_mask))
    out.update(temporal_summary(bandwidths, f"{prefix}__frame_spectral_bandwidth", frame_rate, mask=valid_frame_mask))
    for name, flux in (("l2", flux_l2), ("l1", flux_l1), ("positive", flux_pos)):
        flux_mask = None
        if valid_frame_mask is not None:
            vm = np.asarray(valid_frame_mask, dtype=bool).reshape(-1)
            flux_mask = (vm[:-1] & vm[1:]) if vm.size > 1 else np.zeros(0, dtype=bool)
        out.update(temporal_summary(flux, f"{prefix}__frame_spectral_flux_{name}", frame_rate, mask=flux_mask, include_cv=False))

    if flux_pos.size:
        threshold = max(float(np.percentile(flux_pos, 75)), EPS)
        peaks, _ = find_peaks(flux_pos, height=threshold, prominence=threshold * 0.25)
        duration = max(float(len(frames) * hop / max(sr, 1)), EPS)
        out[f"{prefix}__onset_rate_per_sec__approx"] = float(len(peaks) / duration)
    else:
        out[f"{prefix}__onset_rate_per_sec__approx"] = np.nan
    return out


def native_acoustic_features(native_mono: np.ndarray, native_valid_mask: np.ndarray, original_sr: int, prefix: str, config: AudioConfig) -> dict[str, float]:
    x = np.asarray(native_mono, dtype=np.float64).reshape(-1)
    out = {f"{prefix}__native__sample_rate_hz": float(original_sr)}
    spec_out, _ = spectral_features(x, original_sr, config, f"{prefix}__native", native_valid_mask)
    out.update(spec_out)
    frame = max(16, int(round(original_sr * config.frame_ms / 1000.0)))
    hop = max(1, int(round(original_sr * config.hop_ms / 1000.0)))
    if x.size >= frame:
        frames = _frame_signal(zero_fill_invalid(x), frame, hop)
        native_frames_mask = _frame_signal(native_valid_mask, frame, hop) >= float(config.min_frame_valid_fraction)
        out.update(frame_spectral_features(frames, original_sr, max(config.n_fft, frame), hop, prefix, native_frames_mask))
    return out


# ---------------------------------------------------------------------------
# MelスペクトルとMFCC
# ---------------------------------------------------------------------------


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float | None) -> np.ndarray:
    nyquist = sr / 2.0
    high = nyquist if fmax is None else min(float(fmax), nyquist)
    low = max(0.0, min(float(fmin), high))
    if high <= low:
        raise ValueError("Invalid mel range")
    points = np.linspace(hz_to_mel(low), hz_to_mel(high), int(n_mels) + 2)
    bins = np.floor((n_fft + 1) * mel_to_hz(points) / sr).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)
    # 可能な範囲でbin番号を単調増加にし、幅0のフィルタは0のままにして不正な値を生成しない。
    for i in range(1, len(bins)):
        bins[i] = max(bins[i], bins[i - 1])
    bank = np.zeros((int(n_mels), n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, int(n_mels) + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center > left:
            bank[m - 1, left:center + 1] = np.linspace(0.0, 1.0, center - left + 1)
        if right > center:
            bank[m - 1, center:right + 1] = np.maximum(
                bank[m - 1, center:right + 1],
                np.linspace(1.0, 0.0, right - center + 1),
            )
    return bank


def mel_mfcc_features(x: np.ndarray, sr: int, config: AudioConfig, prefix: str, valid_frame_mask: np.ndarray | None = None) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    frame = max(16, int(round(sr * config.frame_ms / 1000.0)))
    hop = max(1, int(round(sr * config.hop_ms / 1000.0)))
    n_fft = max(int(config.n_fft), 2 ** int(math.ceil(math.log2(frame))))
    frames = _frame_signal(zero_fill_invalid(x), frame, hop)
    if frames.size == 0:
        return {}, {}
    win = np.hanning(frame)
    power = np.abs(np.fft.rfft(frames * win[None, :], n=n_fft, axis=1)) ** 2
    mel = mel_filterbank(sr, n_fft, config.n_mels, config.fmin, config.fmax)
    energy = power @ mel.T
    log_mel = np.log(np.maximum(energy, EPS))

    if valid_frame_mask is None:
        frame_ok = np.ones(len(frames), dtype=bool)
    else:
        frame_ok = np.asarray(valid_frame_mask, dtype=bool).reshape(-1)
        if frame_ok.size != len(frames):
            raise ValueError(f"valid_frame_mask length mismatch: {frame_ok.size} != {len(frames)}")
    log_mel_valid = log_mel[frame_ok] if np.any(frame_ok) else np.empty((0, log_mel.shape[1]), dtype=np.float64)

    out: dict[str, float] = {}
    mean = np.mean(log_mel_valid, axis=0) if log_mel_valid.shape[0] else np.full(log_mel.shape[1], np.nan)
    std = np.std(log_mel_valid, axis=0, ddof=1) if log_mel_valid.shape[0] > 1 else np.full(log_mel.shape[1], np.nan)
    for i, (mu, sd) in enumerate(zip(mean, std)):
        out[f"{prefix}__mel__band_{i:02d}__mean"] = float(mu) if np.isfinite(mu) else np.nan
        out[f"{prefix}__mel__band_{i:02d}__std"] = float(sd) if np.isfinite(sd) else np.nan
    out.update(safe_stat_dict(mean, f"{prefix}__mel_log_energy"))

    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, : int(config.n_mfcc)]

    def delta(values: np.ndarray, width: int = 2) -> np.ndarray:
        if len(values) == 0:
            return np.empty_like(values)
        padded = np.pad(values, ((width, width), (0, 0)), mode="edge")
        numerator = np.zeros_like(values)
        denominator = 2.0 * sum(i * i for i in range(1, width + 1))
        for i in range(1, width + 1):
            numerator += i * (padded[width + i:width + i + len(values)] - padded[width - i:width - i + len(values)])
        return numerator / denominator

    mfcc_delta = delta(mfcc)
    mfcc_delta2 = delta(mfcc_delta)
    frame_rate = sr / max(hop, 1)
    for name, arr in (("mfcc", mfcc), ("mfcc_delta", mfcc_delta), ("mfcc_delta2", mfcc_delta2)):
        for k in range(arr.shape[1]):
            out.update(temporal_summary(arr[:, k], f"{prefix}__{name}__{k:02d}", frame_rate, mask=valid_frame_mask,
                                        include_cv=(name == "mfcc")))

    extra = {
        "mel_frames": log_mel,
        "mfcc_frames": mfcc,
        "mel_times_sec": _frame_times(len(frames), hop, sr),
    }
    return out, extra


# ---------------------------------------------------------------------------
# エネルギーとVAD
# ---------------------------------------------------------------------------


def energy_vad(frames: np.ndarray, sr: int, config: AudioConfig) -> tuple[np.ndarray, float]:
    if frames.ndim != 2 or frames.shape[0] == 0:
        return np.zeros(0, dtype=bool), np.nan
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    floor = max(10 ** (config.energy_vad_floor_dbfs / 20.0), EPS)
    baseline = float(np.percentile(rms, 25))
    threshold = max(floor, baseline * config.energy_vad_multiplier)
    return rms > threshold, threshold


def activity_features(active: np.ndarray, hop: int, sr: int, prefix: str, frame_length: int | None = None) -> dict[str, float]:
    a = np.asarray(active, dtype=bool).reshape(-1)
    out = {
        f"{prefix}__active_ratio": float(np.mean(a)) if a.size else np.nan,
        f"{prefix}__inactive_ratio": float(1.0 - np.mean(a)) if a.size else np.nan,
        f"{prefix}__transition_rate_per_sec": float(np.mean(np.diff(a.astype(np.int8)) != 0) * sr / hop) if a.size > 1 else np.nan,
    }
    if not a.size:
        return out
    diff = np.diff(np.r_[False, a, False].astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    extension = max(0, int(frame_length or hop) - int(hop))
    active_durations = ((ends - starts) * hop + extension) / max(sr, 1)
    inactive_durations = ((starts[1:] - ends[:-1]) * hop / max(sr, 1)) if starts.size > 1 else np.array([], dtype=np.float64)
    out.update(safe_stat_dict(active_durations, f"{prefix}__active_bout_duration_sec"))
    out.update(safe_stat_dict(inactive_durations, f"{prefix}__inactive_bout_duration_sec"))
    out[f"{prefix}__bout_count"] = float(len(active_durations))
    out[f"{prefix}__total_active_duration_sec"] = float(np.sum(active_durations))
    out[f"{prefix}__max_active_bout_duration_sec"] = float(np.max(active_durations)) if active_durations.size else np.nan
    out[f"{prefix}__mean_active_bout_duration_sec"] = float(np.mean(active_durations)) if active_durations.size else np.nan
    return out


def temporal_energy_features(frames: np.ndarray, sr: int, hop: int, prefix: str, config: AudioConfig) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = np.max(np.abs(frames), axis=1)
    zcr = np.mean(np.diff(np.signbit(frames), axis=1) != 0, axis=1) if frames.shape[1] >= 2 else np.zeros(frames.shape[0])
    crest = peak / np.maximum(rms, EPS)
    active, threshold = energy_vad(frames, sr, config)
    out: dict[str, float] = {f"{prefix}__vad_threshold_rms": float(threshold)}
    for name, arr in (("rms", rms), ("peak", peak), ("zcr", zcr), ("crest", crest), ("rms_dbfs", safe_db(rms))):
        out.update(temporal_summary(arr, f"{prefix}__{name}", sr / max(hop, 1)))
    out[f"{prefix}__rms_dbfs__active_mean"] = float(np.mean(safe_db(rms[active]))) if np.any(active) else np.nan
    out.update(activity_features(active, hop, sr, f"{prefix}__activity", frames.shape[1]))
    return out, rms, active


# ---------------------------------------------------------------------------
# 音声・声質特徴
# ---------------------------------------------------------------------------


def estimate_f0_autocorr(frames: np.ndarray, sr: int, fmin: float, fmax: float) -> np.ndarray:
    """
    自己相関法（Autocorrelation Method）による基本周波数（F0 / ピッチ）推定関数。

    音声信号を短い時間区間（フレーム）に分割したデータを受け取り、
    各フレームごとに「どれくらい周期的か」を自己相関で調べ、
    最も強い周期性を示すラグ（遅延）から基本周波数を推定する。

    処理の概要
    ----------
    1. 各フレームにハニング窓をかけ、直流成分を除去する
    2. 自己相関を計算し、正規化する（ラグ0の値を1にする）
    3. 指定した周波数範囲（fmin〜fmax）に対応するラグ範囲内でピークを検出する
    4. 最も高いピークのラグから周波数を計算する（F0 = sr / lag）
    5. エネルギーが低い、または相関が弱い場合は信頼できないと判断し NaN を返す

    Parameters
    ----------
    frames : np.ndarray
        フレーム化された音声信号。
        shape = (フレーム数, フレーム長)
        各行が1フレーム分の波形データ。
        フレーム長は通常、数10ms〜数100ms程度のサンプル数。

    sr : int
        サンプリングレート [Hz]。
        例: 16000, 22050, 44100 など。
        ラグと周波数の変換に使用する（F0 = sr / lag）。

    fmin : float
        推定する基本周波数の下限 [Hz]。
        これより低い周波数は検出しない。
        例: 人の声なら 50〜80 Hz 程度を設定することが多い。

    fmax : float
        推定する基本周波数の上限 [Hz]。
        これより高い周波数は検出しない。
        例: 人の声なら 400〜500 Hz 程度を設定することが多い。

    Returns
    -------
    np.ndarray
        各フレームの推定基本周波数 [Hz]。
        shape = (フレーム数,)
        推定に成功したフレームには正の周波数値が入り、
        以下の場合は NaN が入る：
        - フレームがほぼ無音（エネルギーが極めて低い）
        - 自己相関のピークが弱い（周期性が低い）
        - 指定した周波数範囲内に有効なピークが見つからない
        - 入力データの形状が不正な場合
    """
    out = np.full(frames.shape[0], np.nan, dtype=np.float64)
    if frames.ndim != 2 or frames.shape[1] < 8:
        return out
    min_lag = max(1, int(math.floor(sr / max(fmax, EPS))))
    max_lag = min(frames.shape[1] - 1, int(math.ceil(sr / max(fmin, EPS))))
    if max_lag <= min_lag:
        return out
    window = np.hanning(frames.shape[1])
    for i, frame in enumerate(frames):
        x = frame * window
        x = x - np.mean(x)
        energy = float(np.dot(x, x))
        if energy <= EPS:
            continue
        ac = signal.fftconvolve(x, x[::-1], mode="full")[len(x) - 1:]
        if ac[0] <= EPS:
            continue
        ac /= ac[0]
        segment = ac[min_lag:max_lag + 1]
        if segment.size < 3:
            continue
        peaks, props = find_peaks(segment, prominence=0.02)
        if peaks.size == 0:
            continue
        p = peaks[np.argmax(segment[peaks])]
        quality = float(segment[p])
        if quality < 0.10:
            continue
        out[i] = sr / float(min_lag + int(p))
    return out


def estimate_f0(x: np.ndarray, sr: int, frame_length: int, hop_length: int, target_frame_count: int,
                fmin_hz: float, fmax_hz: float) -> tuple[np.ndarray, np.ndarray, str]:
    """
    基本周波数（F0）推定の上位ラッパー関数。

    優先的に librosa の pyin（高精度な確率的YIN法）を使用し、
    librosa が使えない、または処理に失敗した場合は
    自己相関法（estimate_f0_autocorr）にフォールバックする。

    処理の優先順位
    --------------
    1. 周波数範囲の妥当性チェック
    2. librosa.pyin による推定（成功すればこれを採用）
    3. 自己相関法による推定（フォールバック）

    Parameters
    ----------
    x : np.ndarray
        入力音声信号（1次元配列）。
        無効値（NaN/Inf）は内部でゼロ埋めされる。

    sr : int
        サンプリングレート [Hz]。

    frame_length : int
        1フレームの長さ（サンプル数）。
        pyin では最低32に制限される。

    hop_length : int
        フレーム間のシフト量（サンプル数）。
        フレームがどれだけ重なるかを決める。

    target_frame_count : int
        出力したいフレーム数。
        pyin や自己相関法の結果がこの長さと一致しない場合、
        短い場合は後ろを NaN で埋め、長い場合は切り捨てる。

    fmin_hz : float
        推定する基本周波数の下限 [Hz]。

    fmax_hz : float
        推定する基本周波数の上限 [Hz]。
        ナイキスト周波数を超えないように内部で制限される。

    Returns
    -------
    tuple[np.ndarray, np.ndarray, str]
        以下の3つを返す：

        1. F0配列 (np.ndarray)
           shape = (target_frame_count,)
           各フレームの推定基本周波数 [Hz]。
           推定できなかったフレームは NaN。

        2. 有声確率配列 (np.ndarray)
           shape = (target_frame_count,)
           - pyin 使用時: 0.0〜1.0 の有声確率
           - 自己相関法使用時: 有限値なら 1.0、NaN なら NaN

        3. 使用手法名 (str)
           - "pyin"           : librosa.pyin を使用
           - "autocorr"       : 自己相関法を使用
           - "invalid_range"  : 周波数範囲が無効だった場合
    """
    fmax_hz = min(float(fmax_hz), sr / 2.0 - 1.0)
    if fmax_hz <= fmin_hz:
        return np.full(target_frame_count, np.nan), np.full(target_frame_count, np.nan), "invalid_range"
    librosa = optional_import("librosa")
    if librosa is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                f0, voiced_flag, voiced_prob = librosa.pyin(
                    zero_fill_invalid(x),
                    fmin=fmin_hz,
                    fmax=fmax_hz,
                    sr=sr,
                    frame_length=max(frame_length, 32),
                    hop_length=hop_length,
                    center=False,
                )
            aligned = np.full(target_frame_count, np.nan, dtype=np.float64)
            aligned_prob = np.full(target_frame_count, np.nan, dtype=np.float64)
            count = min(len(f0), target_frame_count)
            aligned[:count] = np.asarray(f0[:count], dtype=np.float64)
            aligned_prob[:min(len(voiced_prob), target_frame_count)] = np.asarray(voiced_prob[:target_frame_count], dtype=np.float64)
            return aligned, aligned_prob, "pyin"
        except Exception:
            pass
    frames = _frame_signal(zero_fill_invalid(x), frame_length, hop_length)
    raw = estimate_f0_autocorr(frames, sr, fmin_hz, fmax_hz)
    aligned = np.full(target_frame_count, np.nan, dtype=np.float64)
    aligned[:min(len(raw), target_frame_count)] = raw[:target_frame_count]
    return aligned, np.where(np.isfinite(aligned), 1.0, np.nan), "autocorr"


def cpp_features(frames: np.ndarray, sr: int, hop: int, prefix: str, fmin_hz: float, fmax_hz: float) -> dict[str, float]:
    """
    Cepstral Peak Prominence（CPP）特徴量を計算する関数。

    CPPは「声の明瞭さ・周期性の強さ」を表す指標で、
    ケプストラムのピークが回帰直線からどれだけ突出しているかを測る。
    値が高いほどクリアで周期的な声、低いほどかすれ声・息混じりの声になりやすい。

    処理の流れ
    ----------
    1. 周波数範囲（fmin〜fmax）に対応するケフレンシー範囲を決定
    2. 各フレームで：
       - ハミング窓 + 直流除去
       - 振幅スペクトル → 対数 → 逆FFT でケプストラムを計算
       - 指定範囲内のピークを検出
       - その範囲に直線回帰を当てはめ、ピークの突出度（CPP）を計算
    3. 全フレームのCPP値を時系列として統計量にまとめて返す

    Parameters
    ----------
    frames : np.ndarray
        フレーム化された音声信号。shape = (フレーム数, フレーム長)

    sr : int
        サンプリングレート [Hz]

    hop : int
        フレームシフト量（サンプル数）。時系列の実時間換算に使用

    prefix : str
        出力する特徴量名の接頭辞
        例: "utt" → "utt__voice__cpp_db__approx_mean" などになる

    fmin_hz : float
        注目する基本周波数の下限 [Hz]
        これに対応するケフレンシーが上限になる

    fmax_hz : float
        注目する基本周波数の上限 [Hz]
        これに対応するケフレンシーが下限になる

    Returns
    -------
    dict[str, float]
        CPPの統計量を格納した辞書。
        temporal_summary により、平均・標準偏差などのキーが生成される。
        例:
          - {prefix}__voice__cpp_db__approx_mean
          - {prefix}__voice__cpp_db__approx_std
          など
        計算できなかった場合は空辞書、または NaN を含む辞書を返す。
    """
    out: dict[str, float] = {}
    if frames.ndim != 2 or frames.shape[0] == 0:
        return out
    q_lo = max(1, int(math.floor(sr / max(fmax_hz, EPS))))
    q_hi = min(frames.shape[1] - 2, int(math.ceil(sr / max(fmin_hz, EPS))))
    if q_hi <= q_lo + 2:
        out[f"{prefix}__voice__cpp_db__approx"] = np.nan
        return out
    quef = np.arange(q_lo, q_hi + 1, dtype=np.float64)
    mean_q = float(np.mean(quef))
    denom = float(np.sum((quef - mean_q) ** 2))
    values: list[float] = []
    for frame in frames:
        x = np.asarray(frame, dtype=np.float64)
        x = x * np.hamming(len(x))
        x -= np.mean(x)
        if np.dot(x, x) <= EPS:
            continue
        spectrum = np.abs(np.fft.rfft(x)) + EPS
        cep = np.fft.irfft(np.log(spectrum), n=len(x))
        segment = cep[q_lo:q_hi + 1]
        if segment.size != quef.size:
            continue
        idx = int(np.argmax(segment))
        seg_mean = float(np.mean(segment))
        slope = float(np.sum((quef - mean_q) * (segment - seg_mean)) / max(denom, EPS))
        intercept = seg_mean - slope * mean_q
        values.append(float(segment[idx] - (slope * quef[idx] + intercept)))
    out.update(temporal_summary(np.asarray(values), f"{prefix}__voice__cpp_db__approx", sr / max(hop, 1), include_cv=False))
    return out


def jitter_shimmer_hnr(f0: np.ndarray, frames: np.ndarray, sr: int, hop: int, prefix: str,
                       fmin_hz: float, fmax_hz: float, include_cpp: bool = True) -> dict[str, float]:
    """
    声のゆらぎ・安定性に関する音響特徴量をまとめて計算する関数。

    主に以下の指標を算出する：
      - Jitter   : 基本周期のゆらぎ（声の高さの不安定さ）
      - Shimmer  : 振幅のゆらぎ（声の大きさの不安定さ）
      - HNR      : 調波対雑音比（声のクリアさ）
      - F0統計   : 基本周波数の平均・ばらつきなど
      - F0ジャンプ率 : 急激な音程の飛びの割合
      - 有声フレーム比率
      - CPP      : ケプストラムピーク突出度（オプション）

    Parameters
    ----------
    f0 : np.ndarray
        各フレームの基本周波数 [Hz]。NaN は無声として扱う。

    frames : np.ndarray
        フレーム化された音声信号。shape = (フレーム数, フレーム長)

    sr : int
        サンプリングレート [Hz]

    hop : int
        フレームシフト量（サンプル数）

    prefix : str
        出力特徴量名の接頭辞

    fmin_hz : float
        CPP計算時に使う周波数下限 [Hz]

    fmax_hz : float
        CPP計算時に使う周波数上限 [Hz]

    include_cpp : bool, default True
        True の場合、cpp_features も呼び出して結果に含める

    Returns
    -------
    dict[str, float]
        各種特徴量を格納した辞書。
        主なキー例：
          - {prefix}__voice__jitter_local__approx
          - {prefix}__voice__shimmer_local__approx
          - {prefix}__voice__hnr_db__approx_mean など
          - {prefix}__voice__f0_hz_mean など
          - {prefix}__voice__f0_jump_rate
          - {prefix}__voice__voiced_frame_ratio
          - CPP関連（include_cpp=True の場合）
    """
    out: dict[str, float] = {}
    voiced = np.isfinite(f0) & (f0 > 0)
    # jitterとshimmerは隣接する有声フレーム間だけで計算し、欠損区間をまたがない。
    idx = np.flatnonzero(voiced)
    adjacent = (np.diff(idx) == 1) if idx.size > 1 else np.array([], dtype=bool)
    if idx.size >= 2 and np.any(adjacent):
        fseq0 = f0[idx[:-1]][adjacent]
        fseq1 = f0[idx[1:]][adjacent]
        periods0 = 1.0 / np.maximum(fseq0, EPS)
        periods1 = 1.0 / np.maximum(fseq1, EPS)
        mean_period = float(np.mean(np.r_[periods0, periods1]))
        out[f"{prefix}__voice__jitter_local__approx"] = float(np.mean(np.abs(periods1 - periods0)) / max(mean_period, EPS))
        amps = np.sqrt(np.mean(frames * frames, axis=1))
        a0 = amps[idx[:-1]][adjacent]
        a1 = amps[idx[1:]][adjacent]
        mean_amp = float(np.mean(np.r_[a0, a1]))
        out[f"{prefix}__voice__shimmer_local__approx"] = float(np.mean(np.abs(a1 - a0)) / max(mean_amp, EPS))
    else:
        out[f"{prefix}__voice__jitter_local__approx"] = np.nan
        out[f"{prefix}__voice__shimmer_local__approx"] = np.nan

    hnr_values: list[float] = []
    for frame, f0_value in zip(frames, f0):
        if not np.isfinite(f0_value) or f0_value <= 0:
            continue
        x = np.asarray(frame, dtype=np.float64) * np.hanning(len(frame))
        x -= np.mean(x)
        r0 = float(np.dot(x, x))
        if r0 <= EPS:
            continue
        ac = signal.fftconvolve(x, x[::-1], mode="full")[len(x) - 1:] / r0
        lag0 = int(round(sr / f0_value))
        lo = max(1, int(math.floor(lag0 * 0.9)))
        hi = min(len(ac) - 1, int(math.ceil(lag0 * 1.1)))
        if hi <= lo:
            continue
        r = float(np.max(ac[lo:hi + 1]))
        if not np.isfinite(r):
            continue
        r = min(max(r, EPS), 1.0 - EPS)
        hnr_values.append(10.0 * math.log10(r / (1.0 - r)))
    out.update(temporal_summary(np.asarray(hnr_values), f"{prefix}__voice__hnr_db__approx", sr / max(hop, 1)))
    out.update(temporal_summary(f0, f"{prefix}__voice__f0_hz", sr / max(hop, 1)))
    if idx.size >= 2:
        pairs = idx[1:][adjacent]
        prev = idx[:-1][adjacent]
        ratios = f0[pairs] / np.maximum(f0[prev], EPS)
        jumps = np.abs(np.log2(np.maximum(ratios, EPS))) > 1.0
        out[f"{prefix}__voice__f0_jump_rate"] = float(np.mean(jumps)) if jumps.size else np.nan
    else:
        out[f"{prefix}__voice__f0_jump_rate"] = np.nan
    if include_cpp:
        out.update(cpp_features(frames, sr, hop, prefix, fmin_hz, fmax_hz))
    out[f"{prefix}__voice__voiced_frame_ratio"] = float(np.mean(voiced)) if voiced.size else np.nan
    return out


def approximate_formant_features(frames: np.ndarray, sr: int, hop: int, prefix: str,
                                  order: int, min_hz: float, max_hz: float) -> dict[str, float]:
    """
    LPC（線形予測符号化）の根を用いて、フォルマント（声道共鳴）特徴量を近似的に計算する関数。

    主に以下の指標を算出する：
      - F1〜F4 周波数     : 各フォルマントの中心周波数 [Hz]
      - F1〜F4 帯域幅     : 各フォルマントの帯域幅 [Hz]（ピークの鋭さの目安）
      - フォルマント分散  : F1 と F4（または F3）の平均間隔 [Hz]
      - 上記の時間統計量  : 平均・標準偏差・変化率など（temporal_summary 経由）

    処理の流れ：
      1. 各フレームにハミング窓を掛け、DC 成分を除去
      2. 自己相関を FFT 畳み込みで計算
      3. テプリッツ方程式を解いて LPC 係数を求める
      4. LPC 多項式の根を求め、各根の偏角→周波数、絶対値→帯域幅に変換
      5. 周波数範囲・帯域幅でフィルタし、近接候補を間引いて F1〜F4 を選択
      6. 全フレームにわたる統計量とフォルマント分散を出力

    Parameters
    ----------
    frames : np.ndarray
        フレーム化された音声信号。shape = (フレーム数, フレーム長)
        各フレームは時間領域の波形。

    sr : int
        サンプリングレート [Hz]

    hop : int
        フレームシフト量（サンプル数）
        フレームレート = sr / hop として時間統計量の計算に使う。

    prefix : str
        出力特徴量名の接頭辞。
        例： "vowel" なら "vowel__formant_f1_hz__approx__mean" のようなキーになる。

    order : int
        LPC の次数。内部的に 4〜48 の範囲にクリップされる。
        次数が高いほど多くのフォルマントを表現できるが、推定が不安定になりやすい。

    min_hz : float
        フォルマントとして採用する周波数の下限 [Hz]。
        これ未満の根は無視される。

    max_hz : float
        フォルマントとして採用する周波数の上限 [Hz]。
        実際には min(max_hz, sr/2) でナイキスト周波数に制限される。

    Returns
    -------
    dict[str, float]
        各種特徴量を格納した辞書。
        主なキー例（prefix="vowel" の場合）：
          - vowel__formant_f1_hz__approx__mean
          - vowel__formant_f1_hz__approx__std
          - vowel__formant_f1_bandwidth_hz__approx__mean
          - vowel__formant_f2_hz__approx__mean
          - vowel__formant_f3_hz__approx__mean
          - vowel__formant_f4_hz__approx__mean
          - vowel__formant_dispersion_hz__approx
        各フォルマントの周波数・帯域幅について、
        temporal_summary による平均・標準偏差・変化率などが含まれる。
        フォルマントが1つも得られなかった場合は NaN が入る。

    Notes
    -----
    - 根の選別は簡易的で、近接候補（80 Hz 以内）を同一フォルマントとみなして間引く。
      そのため推定精度は限定的で、接尾辞 "__approx" が付いている。
    - 有声/無声の判定は行わず、全フレームに対して処理を試みる。
    - LPC 求解に失敗したフレーム（数値的不安定など）はスキップされる。
    - 帯域幅が 500 Hz 以上の根はフォルマントとして採用しない。
    - フォルマント分散は F1 と F4 が取れれば (F4-F1)/3、
      なければ F1 と F3 から (F3-F1)/2 で計算する。
    """
    frame_rate = sr / max(hop, 1)
    per_formant_freq: list[list[float]] = [[] for _ in range(4)]
    per_formant_bw: list[list[float]] = [[] for _ in range(4)]
    order = max(4, min(48, int(order)))

    for frame in frames:
        x = np.asarray(frame, dtype=np.float64) * np.hamming(len(frame))
        x -= np.mean(x)
        ac = signal.fftconvolve(x, x[::-1], mode="full")[len(x) - 1:]
        if ac.size <= order or ac[0] <= EPS:
            continue
        try:
            a = linalg.solve_toeplitz((ac[:order], ac[:order]), -ac[1:order + 1])
            coeffs = np.r_[1.0, a]
            roots = np.roots(coeffs)
        except (ValueError, np.linalg.LinAlgError):
            continue
        candidates: list[tuple[float, float]] = []
        for root in roots:
            if root.imag <= 0 or abs(root) <= EPS:
                continue
            freq = abs(np.angle(root)) * sr / (2.0 * np.pi)
            bw = -np.log(max(abs(root), EPS)) * sr / np.pi
            if min_hz <= freq <= min(max_hz, sr / 2.0) and 0.0 < bw < 500.0:
                candidates.append((freq, bw))
        candidates.sort(key=lambda z: z[0])
        selected = []
        for cand in candidates:
            if not selected or abs(cand[0] - selected[-1][0]) > 80.0:
                selected.append(cand)
            if len(selected) >= 4:
                break
        for i, (freq, bw) in enumerate(selected):
            per_formant_freq[i].append(freq)
            per_formant_bw[i].append(bw)

    out: dict[str, float] = {}
    mean_frequencies: dict[int, float] = {}
    for i in range(4):
        idx = i + 1
        f_arr = np.asarray(per_formant_freq[i], dtype=np.float64)
        bw_arr = np.asarray(per_formant_bw[i], dtype=np.float64)
        if f_arr.size:
            mean_frequencies[idx] = float(np.mean(f_arr))
        out.update(temporal_summary(f_arr, f"{prefix}__formant_f{idx}_hz__approx", frame_rate))
        out.update(temporal_summary(bw_arr, f"{prefix}__formant_f{idx}_bandwidth_hz__approx", frame_rate))

    f1 = mean_frequencies.get(1)
    f3 = mean_frequencies.get(3)
    f4 = mean_frequencies.get(4)
    if f1 is not None and f4 is not None:
        out[f"{prefix}__formant_dispersion_hz__approx"] = float((f4 - f1) / 3.0)
    elif f1 is not None and f3 is not None:
        out[f"{prefix}__formant_dispersion_hz__approx"] = float((f3 - f1) / 2.0)
    else:
        out[f"{prefix}__formant_dispersion_hz__approx"] = np.nan
    return out


# ---------------------------------------------------------------------------
# openSMILEと再現性情報
# ---------------------------------------------------------------------------


def opensmile_features(path: Path, config: AudioConfig, prefix: str) -> dict[str, Any]:
    """
    openSMILE を使って音声ファイルから音響特徴量を抽出する関数。

    openSMILE の FeatureSet / FeatureLevel を config から取得し、
    指定された音声ファイルを処理して、得られた特徴量を
    {prefix}__opensmile__<特徴量名> の形式で辞書に格納して返す。

    主な処理：
      1. openSMILE のオプショナルインポート（未インストールなら ImportError）
      2. config で指定された FeatureSet / FeatureLevel を取得
      3. Smile インスタンスを生成し、ファイルを処理
      4. 得られた DataFrame の先頭行から数値特徴量を抽出
      5. 特徴量名を sanitize_name で正規化して辞書に格納

    Parameters
    ----------
    path : Path
        入力音声ファイルのパス。

    config : AudioConfig
        設定オブジェクト。以下の属性を参照する：
          - opensmile_feature_set  : FeatureSet 名（例 "eGeMAPSv02"）
          - opensmile_feature_level: FeatureLevel 名（例 "Functionals"）

    prefix : str
        出力特徴量名の接頭辞。
        例： "vowel" なら "vowel__opensmile__<特徴量名>" になる。

    Returns
    -------
    dict[str, Any]
        openSMILE 特徴量を格納した辞書。
        主なキー例：
          - {prefix}__opensmile__feature_set
          - {prefix}__opensmile__feature_level
          - {prefix}__opensmile__status  ("success" or "empty")
          - {prefix}__opensmile__<sanitized特徴量名> : float

    Raises
    ------
    ImportError
        opensmile がインストールされていない場合。
    Exception
        ファイル処理や特徴量抽出に失敗した場合（再送出される）。

    Notes
    -----
    - DataFrame が空の場合は status="empty" を返し、特徴量は格納しない。
    - 数値かつ有限な値のみを float として採用する。
    - 特徴量名は sanitize_name で正規化される（記号の置換など）。
    - 例外は捕捉しているが再送出しているため、呼び出し側でハンドリングが必要。
    """
    opensmile = optional_import("opensmile")
    if opensmile is None:
        raise ImportError("opensmile is not installed")
    try:
        feature_set = getattr(opensmile.FeatureSet, config.opensmile_feature_set)
        level = getattr(opensmile.FeatureLevel, config.opensmile_feature_level)
        smile = opensmile.Smile(feature_set=feature_set, feature_level=level)
        df = smile.process_file(str(path))
        out: dict[str, Any] = {
            f"{prefix}__opensmile__feature_set": config.opensmile_feature_set,
            f"{prefix}__opensmile__feature_level": config.opensmile_feature_level,
        }
        if df.empty:
            out[f"{prefix}__opensmile__status"] = "empty"
            return out
        out[f"{prefix}__opensmile__status"] = "success"
        row = df.iloc[0]
        for col, value in row.items():
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
                out[f"{prefix}__opensmile__{sanitize_name(str(col))}"] = float(value)
        return out
    except Exception as exc:
        raise


def _extractor_code_hash() -> str:
    """
    このファイル（特徴量抽出コード）の SHA-256 ハッシュを返す関数。

    再現性・来歴管理（provenance）のために、
    抽出コードのバージョンを識別するハッシュを計算する。

    Returns
    -------
    str
        このファイルの SHA-256 ハッシュ（16進文字列）。
        ファイル読み込みに失敗した場合は "unknown" を返す。

    Notes
    -----
    - __file__ が指すファイル全体のバイト列をハッシュ化する。
    - コード変更を検知する目的で使用される。
    """
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except Exception:
        return "unknown"


PROVENANCE_CACHE: dict[str, Any] | None = None


def _jsonable(value: Any) -> Any:
    """
    任意の値を JSON シリアライズ可能な形式に再帰的に変換する関数。

    dict / list / tuple / Path / NumPy スカラー型を
    JSON で扱える型に変換する。それ以外はそのまま返す。

    Parameters
    ----------
    value : Any
        変換対象の値。

    Returns
    -------
    Any
        JSON シリアライズ可能な値。
          - dict   → キーを str にした dict（値も再帰変換）
          - list/tuple → list（要素も再帰変換）
          - Path   → str
          - np.integer/np.floating/np.bool_ → Python のスカラー
          - その他 → そのまま

    Notes
    -----
    config_fingerprint で config を安定にハッシュ化するために使われる。
    """
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def redacted_config_dict(config: AudioConfig) -> dict[str, Any]:
    """
    manifest・fingerprint 用に、シークレットを除去した config 辞書を返す関数。

    config の __dict__ をコピーし、hf_token などのシークレットフィールドは
    値を削除したうえで、設定有無のみを "<field>_set": bool として残す。

    Parameters
    ----------
    config : AudioConfig
        設定オブジェクト。

    Returns
    -------
    dict[str, Any]
        シークレットを除去した config 辞書。
        シークレットフィールドは "<field>_set" キーに置き換えられる。

    Notes
    -----
    - manifest は git 管理対象のため、平文トークンを出力してはならない。
    - 現在のシークレットフィールドは "hf_token" のみ。
    """
    payload: dict[str, Any] = dict(config.__dict__)
    for secret_field in ("hf_token",):
        value = payload.pop(secret_field, None)
        payload[f"{secret_field}_set"] = bool(value)
    return payload


def config_fingerprint(config: AudioConfig) -> str:
    """
    config の内容から安定なフィンガープリント（SHA-256）を計算する関数。

    redacted_config_dict でシークレットを除去したうえで、
    キーをソートして JSON 化し、その SHA-256 を返す。
    同じ設定なら常に同じハッシュになる（決定的）。

    Parameters
    ----------
    config : AudioConfig
        設定オブジェクト。

    Returns
    -------
    str
        config の SHA-256 ハッシュ（16進文字列）。

    Notes
    -----
    - シークレットは含まれないため、安全に manifest に記録できる。
    - sort_keys=True により、キー順に依存しない安定なハッシュになる。
    """
    payload = json.dumps(_jsonable(redacted_config_dict(config)), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """
    ファイル全体の SHA-256 ハッシュをチャンク単位で計算する関数。

    大きなファイルでもメモリを圧迫しないよう、
    chunk_size ごとに読み込んでハッシュを更新する。

    Parameters
    ----------
    path : Path
        ハッシュ対象のファイルパス。

    chunk_size : int, default 8 * 1024 * 1024 (8 MiB)
        一度に読み込むバイト数。

    Returns
    -------
    str
        ファイル内容の SHA-256 ハッシュ（16進文字列）。

    Notes
    -----
    - 入力音声ファイルの同一性確認（provenance）に使われる。
    - ファイルが存在しない場合は OSError が送出される。
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def provenance_features(prefix: str, config: AudioConfig, record: AudioRecord | None = None) -> dict[str, Any]:
    """
    特徴量抽出の来歴（provenance）情報をまとめて計算する関数。

    主に以下の情報を出力する：
      - 実行環境    : Python / platform / NumPy / SciPy / pandas などのバージョン
      - ライブラリ  : soundfile / librosa / opensmile / whisper / torch など
      - 抽出コード  : このファイルの SHA-256 ハッシュ
      - モデル設定  : whisper / ssl / speaker / emotion / event / pyannote のモデル名
      - config      : シークレットを除いた config の SHA-256
      - 入力音声    : 元のサンプルレート、解析サンプルレート、リサンプル有無、
                      有効フレーム比率、入力ファイルの SHA-256（オプション）

    環境情報はモジュールレベルの PROVENANCE_CACHE に一度だけ構築し、
    以降の呼び出しでは再利用する（毎回のバージョン取得を避けるため）。

    Parameters
    ----------
    prefix : str
        出力特徴量名の接頭辞。
        例： "vowel" なら "vowel__provenance__<キー>" になる。

    config : AudioConfig
        設定オブジェクト。以下の属性を参照する：
          - whisper_model, ssl_model, speaker_model,
            emotion_model, event_model, pyannote_model
          - hash_inputs : True なら入力ファイルの SHA-256 も計算

    record : AudioRecord | None, default None
        音声レコード。指定された場合、以下の情報を追加する：
          - original_sample_rate / sample_rate
          - resampled（リサンプル有無）
          - analysis_valid_mask の平均（有効フレーム比率）
          - input_sha256（config.hash_inputs が True の場合）

    Returns
    -------
    dict[str, Any]
        来歴情報を格納した辞書。
        主なキー例（prefix="vowel" の場合）：
          - vowel__provenance__python_version
          - vowel__provenance__platform
          - vowel__provenance__numpy_version
          - vowel__provenance__extractor_code_sha256
          - vowel__provenance__whisper_model
          - vowel__provenance__config_sha256
          - vowel__provenance__original_sample_rate_hz
          - vowel__provenance__analysis_sample_rate_hz
          - vowel__provenance__resampled
          - vowel__provenance__analysis_valid_fraction
          - vowel__provenance__input_sha256（hash_inputs=True 時）

    Notes
    -----
    - PROVENANCE_CACHE はグローバル変数で、初回呼び出し時に構築される。
    - モデル名が None の場合は空文字列に置き換えられる。
    - 入力ファイルのハッシュ計算に失敗した場合は "unavailable" を格納する。
    - resampled は bool を float に変換して格納している（0.0 / 1.0）。
    """
    global PROVENANCE_CACHE
    if PROVENANCE_CACHE is None:
        PROVENANCE_CACHE = {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "scipy_version": version_of("scipy"),
            "pandas_version": pd.__version__,
            "soundfile_version": version_of("soundfile"),
            "librosa_version": version_of("librosa"),
            "opensmile_version": version_of("opensmile"),
            "whisper_version": version_of("whisper"),
            "torch_version": version_of("torch"),
            "transformers_version": version_of("transformers"),
            "speechbrain_version": version_of("speechbrain"),
            "pyannote_version": version_of("pyannote.audio"),
            "parselmouth_version": version_of("parselmouth"),
            "extractor_code_sha256": _extractor_code_hash(),
        }
    out: dict[str, Any] = {f"{prefix}__provenance__{k}": v for k, v in PROVENANCE_CACHE.items()}
    model_fields = {
        "whisper_model": config.whisper_model or "",
        "ssl_model": config.ssl_model or "",
        "speaker_model": config.speaker_model or "",
        "emotion_model": config.emotion_model or "",
        "event_model": config.event_model or "",
        "pyannote_model": config.pyannote_model or "",
    }
    out.update({f"{prefix}__provenance__{k}": v for k, v in model_fields.items()})
    out[f"{prefix}__provenance__config_sha256"] = config_fingerprint(config)
    if record is not None:
        out[f"{prefix}__provenance__original_sample_rate_hz"] = float(record.original_sample_rate)
        out[f"{prefix}__provenance__analysis_sample_rate_hz"] = float(record.sample_rate)
        out[f"{prefix}__provenance__resampled"] = float(record.sample_rate != record.original_sample_rate)
        out[f"{prefix}__provenance__analysis_valid_fraction"] = float(np.mean(record.analysis_valid_mask))
        if config.hash_inputs:
            try:
                out[f"{prefix}__provenance__input_sha256"] = file_sha256(record.path)
            except OSError:
                out[f"{prefix}__provenance__input_sha256"] = "unavailable"
    return out


# ---------------------------------------------------------------------------
# Whisperによる文字起こし・音響表現
# ---------------------------------------------------------------------------


def get_whisper(model_name: str, config: AudioConfig):
    """
    Whisper モデルをデバイス単位でキャッシュして返す関数。

    Whisper モデルのロードはコストが高いため、
    (モデル名, デバイス) の組み合わせをキーとして MODEL_CACHE にキャッシュし、
    同じ条件での再ロードを避ける。

    Parameters
    ----------
    model_name : str
        ロードする Whisper モデル名（例 "large-v3", "medium" など）。

    config : AudioConfig
        設定オブジェクト。_torch_device(config) で使用デバイスを決定する。

    Returns
    -------
    whisper.model.Whisper
        ロード済みの Whisper モデル（eval モード）。

    Raises
    ------
    ImportError
        openai-whisper がインストールされていない場合。

    Notes
    -----
    - キャッシュキーは "{model_name}::{device}" の形式。
    - MODEL_CACHE_LOCK でスレッドセーフにキャッシュを操作する。
    - モデルは eval() モードに設定される（推論用）。
    """
    device = _torch_device(config)
    key = f"{model_name}::{device}"
    with MODEL_CACHE_LOCK:
        if key in MODEL_CACHE.whisper_models:
            return MODEL_CACHE.whisper_models[key]
        whisper = optional_import("whisper")
        if whisper is None:
            raise ImportError("openai-whisper is not installed")
        model = whisper.load_model(model_name, device=device)
        model.eval()
        MODEL_CACHE.whisper_models[key] = model
        return model


def _transcribe_by_window(model: Any, whisper: Any, audio: np.ndarray, sample_rate: int,
                          config: AudioConfig, speech: list[tuple[float, float]]
                          ) -> tuple[list[dict[str, Any]], str, list[str]]:
    """30 秒の窓ごとに言語を決めて書き起こし，区間と単語の時刻を音声全体の時刻に直して返す。

    openai-whisper の transcribe は言語を最初の 30 秒で 1 回しか決めないため，英語と日本語が
    混ざる試行では窓ごとに detect_language し，候補 (config.whisper_languages) の中で確率が
    最大の言語を使う。whisper_language を指定したときは全部の窓でその言語を使う。
    窓の境目をまたぐ発話は 2 つに分かれる。

    無音の窓でも言語は ja か en に決まり，Whisper は空耳を出すので，speech (pyannote の発話区間 [秒]) と
    no_speech_prob で区間を選ぶ (AudioConfig.whisper_heard_max_no_speech のコメント)。
    発話区間で拾えない小さい声 (部屋のマイク) は消え, 発話区間と重なる空耳の一部は残る。区間が 1 つも残らない
    窓の言語は "-" (話していない)。
    """
    n_mels = int(getattr(getattr(model, "dims", None), "n_mels", 80) or 80)
    win = 30 * sample_rate
    segments: list[dict[str, Any]] = []
    texts: list[str] = []
    langs: list[str] = []
    for start in range(0, len(audio), win):
        chunk = np.asarray(audio[start:start + win], dtype=np.float32)
        if len(chunk) < sample_rate:   # 1 秒未満の端は使わない
            continue
        lang = config.whisper_language
        if lang is None:
            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(chunk), n_mels=n_mels).to(model.device)
            _, probs = model.detect_language(mel)
            lang = max(config.whisper_languages, key=lambda k: float(probs.get(k, 0.0)))
        result = model.transcribe(
            chunk,
            language=lang,
            word_timestamps=config.whisper_word_timestamps,
            fp16=(_torch_device(config) == "cuda" and config.use_fp16_on_cuda),
            verbose=False,
            condition_on_previous_text=False,
        )
        offset = start / sample_rate
        kept = []
        for seg in result.get("segments", []) or []:
            nsp = float(seg.get("no_speech_prob", 0.0))
            s0, e0 = float(seg.get("start", 0.0)) + offset, float(seg.get("end", 0.0)) + offset
            heard = any(min(e, e0) > max(s, s0) for s, e in speech)
            # 記号と空白を除き，決まった空耳の文だけでできている (繰り返しも含む) 区間を捨てる
            body = re.sub(r"[\W_]", "", str(seg.get("text", "")))
            rest = body
            for h in config.whisper_hallucination_texts:
                rest = rest.replace(h, "")
            stock = bool(body) and not rest
            if heard and nsp <= config.whisper_heard_max_no_speech and not stock:
                kept.append(seg)
        for seg in kept:
            seg = dict(seg)
            seg["start"] = float(seg.get("start", np.nan)) + offset
            seg["end"] = float(seg.get("end", np.nan)) + offset
            seg["words"] = [dict(w, start=float(w.get("start", np.nan)) + offset,
                                 end=float(w.get("end", np.nan)) + offset)
                            for w in (seg.get("words", []) or [])]
            seg["language"] = lang
            segments.append(seg)
        texts.append("".join(str(seg.get("text", "")) for seg in kept).strip())
        langs.append(lang if kept else "-")
    return segments, " ".join(t for t in texts if t), langs


def whisper_features(path: Path, config: AudioConfig, prefix: str, native_input_sr: int) -> dict[str, Any]:
    """
    Whisper を使って音声ファイルを文字起こしし、その結果から各種特徴量を計算する関数。

    主に以下の指標を算出する：
      - 文字起こしテキスト         : 全文、文字数
      - セグメント統計             : セグメント数、発話数、発話時間、間隔
      - 発話速度                   : 発話レート、単語数/秒
      - 信頼度指標                 : avg_logprob, no_speech_prob, temperature, compression_ratio
      - 単語統計（word_timestamps 時）: 単語数、単語時間、単語間ギャップ、単語確率
      - エンコーダ埋め込み         : 30秒窓ごとの Whisper encoder embedding の要約統計

    処理の流れ：
      1. モデルをキャッシュから取得
      2. Whisper で音声をロード（内部で 16 kHz に標準化）
      3. max_audio_seconds_for_models があれば先頭のみ使用
      4. model.transcribe で文字起こし
      5. セグメント・単語・埋め込みから統計量を計算

    Parameters
    ----------
    path : Path
        入力音声ファイルのパス。

    config : AudioConfig
        設定オブジェクト。以下の属性を参照する：
          - whisper_model              : 使用モデル名
          - whisper_language           : 言語指定（None で自動）
          - whisper_word_timestamps    : 単語タイムスタンプを取得するか
          - max_audio_seconds_for_models : モデル入力の最大秒数（None で無制限）
          - use_fp16_on_cuda           : CUDA 時に fp16 を使うか

    prefix : str
        出力特徴量名の接頭辞。
        例： "vowel" なら "vowel__whisper__<キー>" になる。

    native_input_sr : int
        入力音声の元サンプルレート [Hz]。
        メタ情報として記録する（Whisper 内部では 16 kHz に標準化される）。

    Returns
    -------
    dict[str, Any]
        Whisper 特徴量を格納した辞書。
        主なキー例（prefix="vowel" の場合）：
          - vowel__whisper__backend_input_sr_hz
          - vowel__whisper__backend_expected_sr_hz
          - vowel__whisper__model_name
          - vowel__whisper__processed_duration_sec
          - vowel__whisper__text
          - vowel__whisper__text_char_count
          - vowel__whisper__segment_count
          - vowel__whisper__status
          - vowel__whisper__transcribed_segment_duration_sec
          - vowel__whisper__first_start_sec / last_end_sec
          - vowel__whisper__utterance_count / voiced_utterance_count
          - vowel__whisper__utterance_duration_sec__mean など
          - vowel__whisper__utterance_gap_sec__mean など
          - vowel__whisper__utterance_rate_per_min
          - vowel__whisper__avg_logprob__mean など
          - vowel__whisper__no_speech_prob__mean など
          - vowel__whisper__temperature__mean など
          - vowel__whisper__compression_ratio__mean など
          - vowel__whisper__word_count（word_timestamps 時）
          - vowel__whisper__word_duration_sec__mean など
          - vowel__whisper__interword_gap_sec__mean など
          - vowel__whisper__word_probability__mean など
          - vowel__whisper__total_word_duration_sec
          - vowel__whisper__words_per_speech_sec
          - vowel__whisper__words_per_span_sec
          - vowel__whisper_encoder__* （埋め込み要約統計）

    Raises
    ------
    Exception
        文字起こしや特徴量計算に失敗した場合（再送出される）。

    Notes
    -----
    - Whisper は内部で音声を 16 kHz に標準化するため、
      入力が別レートでも backend_input_sr_hz として元レートを記録する。
    - max_audio_seconds_for_models が指定された場合、先頭のみを処理対象とする。
    - fp16 は CUDA かつ use_fp16_on_cuda が True のときのみ有効。
    - condition_on_previous_text=False により、前文脈への依存を避ける。
    - セグメントや単語の統計は safe_stat_dict で NaN 安全に計算される。
    - 埋め込みは 30 秒窓ごとに 1 つ計算し、summarize_embedding_collection で要約する。
    - large-v3 など n_mels=128 のモデルにも対応する。
    [1] メタ情報の初期化
      ↓
    [2] Whisper モデルを取得（キャッシュ）
        ↓
    [3] 音声をロード（16 kHz に標準化）
        ↓
    [4] 最大秒数で切り詰め（オプション）
        ↓
    [5] model.transcribe で文字起こし
        ↓
    [6] テキスト・セグメント情報を格納
        ↓
    [7] セグメントがある場合 → セグメント統計を計算
        ↓
    [8] 単語タイムスタンプがある場合 → 単語統計を計算
        ↓
    [9] エンコーダ埋め込みを計算
        ↓
    [10] 辞書を返す
    """
    out: dict[str, Any] = {
        f"{prefix}__whisper__backend_input_sr_hz": float(native_input_sr),
        f"{prefix}__whisper__backend_expected_sr_hz": 16000.0,
        f"{prefix}__whisper__model_name": config.whisper_model,
    }
    try:
        model = get_whisper(config.whisper_model, config)
        whisper = optional_import("whisper")
        if whisper is None:
            raise ImportError("openai-whisper unavailable")
        # whisper.load_audio と同じくモノラル・16 kHz にする。ffmpeg の無い環境でも動くよう soundfile で読む (#672)
        sample_rate = int(getattr(whisper.audio, "SAMPLE_RATE", 16000))
        sf = optional_import("soundfile")
        wave, file_sr = sf.read(str(path), always_2d=True)
        mono = np.mean(np.asarray(wave, dtype=np.float64), axis=1)
        if int(file_sr) != sample_rate:
            mono = resample_audio(mono[:, None], int(file_sr), sample_rate)[0].reshape(-1)
        audio = np.asarray(zero_fill_invalid(mono), dtype=np.float32)
        total_duration = float(len(audio) / sample_rate)
        processed_duration = total_duration
        if config.max_audio_seconds_for_models is not None:
            max_n = int(config.max_audio_seconds_for_models * sample_rate)
            audio = audio[:max_n]
            processed_duration = float(len(audio) / sample_rate)
        speech = speech_regions(audio, sample_rate, config)
        segments, text, window_langs = _transcribe_by_window(model, whisper, audio, sample_rate, config, speech)
        out[f"{prefix}__whisper__vad_speech_ratio"] = (
            float(sum(e - s for s, e in speech) / processed_duration) if processed_duration > 0 else np.nan)
        out[f"{prefix}__whisper__language_mode"] = config.whisper_language or "per_window:" + "/".join(config.whisper_languages)
        out[f"{prefix}__whisper__window_languages"] = ",".join(window_langs)
        seg_lang_dur: dict[str, float] = {}
        for seg in segments:
            d = max(float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)), 0.0)
            seg_lang_dur[seg["language"]] = seg_lang_dur.get(seg["language"], 0.0) + d
        total_seg = sum(seg_lang_dur.values())
        speech_windows = [w for w in window_langs if w != "-"]   # 話している窓だけを分母にする
        for lang in (config.whisper_languages if config.whisper_language is None else (config.whisper_language,)):
            out[f"{prefix}__whisper__lang_{lang}_window_ratio"] = (
                float(np.mean([w == lang for w in speech_windows])) if speech_windows else np.nan)
            out[f"{prefix}__whisper__lang_{lang}_speech_ratio"] = (
                float(seg_lang_dur.get(lang, 0.0) / total_seg) if total_seg > 0 else np.nan)
        out.update({
            f"{prefix}__whisper__processed_duration_sec": processed_duration,
            f"{prefix}__whisper__text": text,
            f"{prefix}__whisper__text_char_count": float(len(text)),
            f"{prefix}__whisper__segment_count": float(len(segments)),
            f"{prefix}__whisper__status": "success",
        })
        if segments:
            starts = np.asarray([float(s.get("start", np.nan)) for s in segments])
            ends = np.asarray([float(s.get("end", np.nan)) for s in segments])
            good = np.isfinite(starts) & np.isfinite(ends) & (ends >= starts)
            starts = starts[good]
            ends = ends[good]
            durations = np.maximum(ends - starts, 0.0)
            out[f"{prefix}__whisper__transcribed_segment_duration_sec"] = float(np.sum(durations))
            out[f"{prefix}__whisper__first_start_sec"] = float(np.min(starts)) if starts.size else np.nan
            out[f"{prefix}__whisper__last_end_sec"] = float(np.max(ends)) if ends.size else np.nan
            out[f"{prefix}__whisper__utterance_count"] = float(len(durations))
            out[f"{prefix}__whisper__voiced_utterance_count"] = float(np.count_nonzero(durations > 0.05))
            out.update(safe_stat_dict(durations, f"{prefix}__whisper__utterance_duration_sec"))
            gaps = np.maximum(starts[1:] - ends[:-1], 0.0) if len(starts) > 1 else np.array([], dtype=np.float64)
            out.update(safe_stat_dict(gaps, f"{prefix}__whisper__utterance_gap_sec"))
            out[f"{prefix}__whisper__utterance_rate_per_min"] = float(len(durations) / max(processed_duration / 60.0, EPS))

            for field in ("avg_logprob", "no_speech_prob", "temperature", "compression_ratio"):
                arr = np.asarray([float(s.get(field, np.nan)) for s in segments], dtype=np.float64)
                out.update(safe_stat_dict(arr, f"{prefix}__whisper__{field}"))

            words: list[dict[str, Any]] = []
            if config.whisper_word_timestamps:
                for seg in segments:
                    words.extend(seg.get("words", []) or [])
            # 時刻の壊れた単語だけの試行で np.max(空) にならないよう，先に有効な単語だけにする (#681)
            words = [w for w in words if np.isfinite(float(w.get("start", np.nan))) and np.isfinite(float(w.get("end", np.nan)))
                     and float(w.get("end", np.nan)) >= float(w.get("start", np.nan))]
            if words:
                w_starts = np.asarray([float(w.get("start", np.nan)) for w in words])
                w_ends = np.asarray([float(w.get("end", np.nan)) for w in words])
                w_durations = w_ends - w_starts
                word_probs = np.asarray([float(w.get("probability", np.nan)) for w in words])
                valid_words = np.isfinite(w_starts) & np.isfinite(w_ends) & (w_ends >= w_starts)
                w_starts, w_ends, w_durations, word_probs = (
                    arr[valid_words] for arr in (w_starts, w_ends, w_durations, word_probs)
                )
                gaps = w_starts[1:] - w_ends[:-1] if len(w_starts) > 1 else np.array([], dtype=np.float64)
                out[f"{prefix}__whisper__word_count"] = float(len(w_starts))
                out[f"{prefix}__whisper__word_probability_missing_count"] = float(np.count_nonzero(~np.isfinite(word_probs)))
                out.update(safe_stat_dict(w_durations, f"{prefix}__whisper__word_duration_sec"))
                out.update(safe_stat_dict(gaps, f"{prefix}__whisper__interword_gap_sec"))
                out.update(safe_stat_dict(word_probs, f"{prefix}__whisper__word_probability"))
                out[f"{prefix}__whisper__total_word_duration_sec"] = float(np.sum(w_durations)) if w_durations.size else 0.0
                speech_time = max(float(np.sum(durations)), EPS)
                span = max(float(np.max(w_ends) - np.min(w_starts)), EPS)
                out[f"{prefix}__whisper__words_per_speech_sec"] = float(len(w_starts) / speech_time)
                out[f"{prefix}__whisper__words_per_span_sec"] = float(len(w_starts) / span)
        else:
            # 話している区間が 0 でも，話した試行と同じ列を出す (値は 0 か NaN。#681)
            empty = np.array([], dtype=np.float64)
            out[f"{prefix}__whisper__transcribed_segment_duration_sec"] = 0.0
            out[f"{prefix}__whisper__first_start_sec"] = np.nan
            out[f"{prefix}__whisper__last_end_sec"] = np.nan
            out[f"{prefix}__whisper__utterance_count"] = 0.0
            out[f"{prefix}__whisper__voiced_utterance_count"] = 0.0
            for name in ("utterance_duration_sec", "utterance_gap_sec", "avg_logprob", "no_speech_prob",
                         "temperature", "compression_ratio"):
                out.update(safe_stat_dict(empty, f"{prefix}__whisper__{name}"))
            out[f"{prefix}__whisper__utterance_rate_per_min"] = 0.0
        if config.whisper_word_timestamps and f"{prefix}__whisper__word_count" not in out:
            # 単語が 0 個のときも単語の列を出す
            empty = np.array([], dtype=np.float64)
            out[f"{prefix}__whisper__word_count"] = 0.0
            out[f"{prefix}__whisper__word_probability_missing_count"] = 0.0
            for name in ("word_duration_sec", "interword_gap_sec", "word_probability"):
                out.update(safe_stat_dict(empty, f"{prefix}__whisper__{name}"))
            out[f"{prefix}__whisper__total_word_duration_sec"] = 0.0
            out[f"{prefix}__whisper__words_per_speech_sec"] = np.nan
            out[f"{prefix}__whisper__words_per_span_sec"] = np.nan

        # encoder embeddingはWhisperの30秒窓ごとに1つ計算する。
        if hasattr(model, "embed_audio"):
            # large-v3などは128 melを使用するため、モデル側のn_melsに合わせる。
            model_n_mels = int(getattr(getattr(model, "dims", None), "n_mels", 80) or 80)
            chunk_size = 30 * sample_rate
            embeddings = []
            for start in range(0, len(audio), chunk_size):
                # 書き起こしと同じく 1 秒未満の端は使わない (先頭は残す。音声全体が 1 秒未満でも列を出すため)
                if start > 0 and len(audio[start:start + chunk_size]) < sample_rate:
                    continue
                chunk = whisper.pad_or_trim(audio[start:start + chunk_size])
                mel = whisper.log_mel_spectrogram(chunk, n_mels=model_n_mels).to(model.device)
                emb = model.embed_audio(mel.unsqueeze(0)).detach().float().cpu().numpy().reshape(-1)
                embeddings.append(emb)
            if embeddings:
                out.update(summarize_embedding_collection(np.asarray(embeddings), f"{prefix}__whisper_encoder"))
        return out
    except Exception as exc:
        raise


# ---------------------------------------------------------------------------
# Hugging Face SSLと分類モデル
# ---------------------------------------------------------------------------


def _torch_device(config: AudioConfig) -> str:
    """
    設定と CUDA 利用可否に基づいて、使用する torch デバイス名を返す関数。

    config.model_device の値に応じて以下のように決定する：
      - "cuda" かつ CUDA が利用可能 → "cuda"
      - "auto" かつ CUDA が利用可能 → "cuda"
      - それ以外                     → "cpu"

    Parameters
    ----------
    config : AudioConfig
        設定オブジェクト。model_device 属性を参照する。

    Returns
    -------
    str
        使用デバイス名（"cuda" または "cpu"）。

    Notes
    -----
    - torch がインストールされていない場合は常に "cpu" を返す。
    - モデルのロードやキャッシュキーの一部として使われる。
    """
    torch = optional_import("torch")
    if torch is None:
        return "cpu"
    if config.model_device == "cuda" and torch.cuda.is_available():
        return "cuda"
    if config.model_device == "auto" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_ssl(model_name: str, config: AudioConfig):
    """
    SSL（自己教師あり学習）モデルをデバイス単位でキャッシュして返す関数。

    WavLM / wav2vec2 などの SSL モデルと、その前処理用の processor を
    (モデル名, デバイス) の組み合わせでキャッシュし、再ロードを避ける。

    Parameters
    ----------
    model_name : str
        ロードする SSL モデル名（HuggingFace のモデル ID）。

    config : AudioConfig
        設定オブジェクト。_torch_device(config) でデバイスを決定する。

    Returns
    -------
    tuple
        (processor, model) のタプル。
          - processor : AutoProcessor または AutoFeatureExtractor
          - model     : AutoModel（eval モード、指定デバイス上）

    Raises
    ------
    ImportError
        torch または transformers がインストールされていない場合。

    Notes
    -----
    - キャッシュキーは "{model_name}::{device}" の形式。
    - MODEL_CACHE_LOCK でスレッドセーフにキャッシュを操作する。
    - WavLM / wav2vec2 の事前学習リポジトリは tokenizer を持たないことがあるため、
      AutoProcessor が失敗した場合は AutoFeatureExtractor にフォールバックする。
    - モデルは eval() モードに設定される（推論用）。
    """
    key = f"{model_name}::{_torch_device(config)}"
    with MODEL_CACHE_LOCK:
        if key in MODEL_CACHE.ssl_models:
            return MODEL_CACHE.ssl_models[key]
        torch = optional_import("torch")
        transformers = optional_import("transformers")
        if torch is None or transformers is None:
            raise ImportError("torch and transformers are required for SSL features")
        try:
            processor = transformers.AutoProcessor.from_pretrained(model_name)
        except Exception:
            # WavLM/wav2vec2の事前学習リポジトリはtokenizerを持たないことがあるため、
            # feature extractorのみでフォールバックする（processorの音声入力契約と同等）。
            processor = transformers.AutoFeatureExtractor.from_pretrained(model_name)
        model = transformers.AutoModel.from_pretrained(model_name)
        model.to(_torch_device(config))
        model.eval()
        MODEL_CACHE.ssl_models[key] = (processor, model)
        return processor, model


def _feature_level_attention_mask(model: Any, attention_mask: Any, hidden_len: int):
    """
    サンプル単位の attention mask を、特徴量（隠れ状態）レベルの長さに変換する関数。

    SSL モデルでは、入力音声のサンプル数と、出力される隠れ状態のフレーム数が
    異なる（ダウンサンプリングされる）ため、マスクの長さを合わせる必要がある。

    Parameters
    ----------
    model : Any
        SSL モデル。_get_feature_vector_attention_mask を持つ場合がある。

    attention_mask : Any
        入力音声に対する attention mask（torch.Tensor）。
        None の場合は None を返す。

    hidden_len : int
        隠れ状態のフレーム数（時間方向の長さ）。

    Returns
    -------
    torch.Tensor or None
        隠れ状態の長さに合わせた attention mask。
        torch が無い、または attention_mask が None の場合は None。

    Notes
    -----
    - モデルが _get_feature_vector_attention_mask を持つ場合はそれを使う（最も正確）。
    - 失敗した場合は最近傍補間で長さを合わせるフォールバックを行う。
    - マスクは元の dtype / device を維持する。
    """
    torch = optional_import("torch")
    if torch is None or attention_mask is None:
        return None
    getter = getattr(model, "_get_feature_vector_attention_mask", None)
    if callable(getter):
        try:
            mask = getter(hidden_len, attention_mask)
            return mask.to(dtype=attention_mask.dtype, device=attention_mask.device)
        except Exception:
            pass
    mask = attention_mask.float()
    if mask.shape[-1] != hidden_len:
        mask = torch.nn.functional.interpolate(mask.unsqueeze(1), size=hidden_len, mode="nearest").squeeze(1)
    return mask.to(dtype=attention_mask.dtype)


def ssl_features(x: np.ndarray, sr: int, model_name: str | None, prefix: str,
                 max_seconds: float | None, config: AudioConfig, valid_mask: np.ndarray | None = None) -> dict[str, Any]:
    """
    SSL（自己教師あり学習）モデルで音声を複数チャンクに分けて GPU 推論し、特徴量を計算する関数。

    主に以下の指標を算出する：
      - バックエンド情報  : 入力 SR、デバイス、fp16 使用有無
      - 有効性指標        : source_valid_fraction、チャンク有効比率
      - 埋め込み要約      : チャンク埋め込みの平均・標準偏差・コサイン類似度など

    処理の流れ：
      1. SSL モデルと processor を取得
      2. 入力音声の無効区間をゼロ埋めし、必要ならリサンプリング
      3. チャンク分割（10 秒単位）と有効性フィルタ
      4. バッチ単位でモデル推論し、attention mask で重み付き平均プーリング
      5. 埋め込みコレクションを要約統計に変換

    Parameters
    ----------
    x : np.ndarray
        入力音声波形（1次元）。

    sr : int
        入力音声のサンプルレート [Hz]。

    model_name : str | None
        使用する SSL モデル名。None の場合はエラーになる。

    prefix : str
        出力特徴量名の接頭辞。

    max_seconds : float | None
        処理する最大秒数。None で無制限。

    config : AudioConfig
        設定オブジェクト。以下の属性を参照する：
          - use_fp16_on_cuda
          - gpu_batch_size
          - min_model_chunk_valid_fraction

    valid_mask : np.ndarray | None, default None
        有効区間を示すマスク。None の場合は全て有効として扱う。

    Returns
    -------
    dict[str, Any]
        SSL 特徴量を格納した辞書。
        主なキー例（prefix="vowel" の場合）：
          - vowel__ssl__model_name
          - vowel__ssl__backend_input_sr_hz / pre_backend_input_sr_hz
          - vowel__ssl__device / fp16
          - vowel__ssl__source_valid_fraction
          - vowel__ssl__min_chunk_valid_fraction
          - vowel__ssl__usable_chunk_valid_fraction_mean
          - vowel__ssl__status ("success" or "no_valid_chunks")
          - vowel__ssl__batch_size / chunk_count
          - vowel__ssl__* （埋め込み要約統計）

    Raises
    ------
    Exception
        モデルロードや推論に失敗した場合（再送出される）。

    Notes
    -----
    - 無効区間は zero_fill_invalid でゼロ埋めされる。
    - 入力 SR がモデル期待 SR と異なる場合は resample_audio で変換する。
    - チャンクは 10 秒単位で分割され、0.5 秒未満や有効比率が低いチャンクは除外される。
    - attention mask がある場合は重み付き平均プーリング、無い場合は単純平均。
    - fp16 は CUDA かつ use_fp16_on_cuda が True のときのみ有効。
    - 埋め込みは summarize_embedding_collection で要約される。
    """
    out: dict[str, Any] = {f"{prefix}__ssl__model_name": model_name}
    try:
        torch = optional_import("torch")
        processor, model = _load_ssl(model_name, config)
        expected_sr = int(getattr(processor, "sampling_rate", sr) or sr)
        device = next(model.parameters()).device
        ssl_audio = np.asarray(zero_fill_invalid(x), dtype=np.float64)
        if int(sr) != expected_sr:
            ssl_audio, valid_2d = resample_audio(ssl_audio[:, None], int(sr), expected_sr)
            # resample_audio は端を NaN にして返す．NaN のままモデルに入れると埋め込み全体が NaN になる (#672)
            ssl_audio = zero_fill_invalid(ssl_audio.reshape(-1))
            valid_resampled = np.asarray(valid_2d).reshape(-1).astype(np.float64)
        else:
            valid_resampled = np.ones_like(ssl_audio, dtype=np.float64)
        out[f"{prefix}__ssl__backend_input_sr_hz"] = float(expected_sr)
        out[f"{prefix}__ssl__pre_backend_input_sr_hz"] = float(sr)
        out[f"{prefix}__ssl__device"] = str(device)
        out[f"{prefix}__ssl__fp16"] = float(device.type == "cuda" and config.use_fp16_on_cuda)

        audio = np.asarray(ssl_audio, dtype=np.float32)
        working_sr = expected_sr
        if max_seconds is not None:
            audio = audio[:int(max_seconds * working_sr)]
            valid_resampled = valid_resampled[:int(max_seconds * working_sr)]

        chunk_len = max(int(0.5 * working_sr), int(10.0 * working_sr))
        chunks: list[np.ndarray] = []
        chunk_valid_ratios: list[float] = []
        min_chunk_samples = max(1, int(0.5 * working_sr))
        min_ratio = float(config.min_model_chunk_valid_fraction)
        for start in range(0, len(audio), chunk_len):
            chunk = audio[start:start + chunk_len]
            vchunk = valid_resampled[start:start + chunk_len]
            if len(chunk) < min_chunk_samples:
                continue
            ratio = float(np.mean(vchunk >= 0.999)) if len(vchunk) else 0.0
            if ratio < min_ratio:
                continue
            chunks.append(chunk)
            chunk_valid_ratios.append(ratio)

        out[f"{prefix}__ssl__source_valid_fraction"] = float(np.mean(valid_resampled >= 0.999)) if len(valid_resampled) else np.nan
        out[f"{prefix}__ssl__min_chunk_valid_fraction"] = min_ratio
        out[f"{prefix}__ssl__usable_chunk_valid_fraction_mean"] = float(np.mean(chunk_valid_ratios)) if chunk_valid_ratios else np.nan

        if not chunks:
            out[f"{prefix}__ssl__status"] = "no_valid_chunks"
            return out

        embeddings: list[np.ndarray] = []
        batch_size = max(1, int(config.gpu_batch_size))
        use_half = device.type == "cuda" and config.use_fp16_on_cuda
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            inputs = processor(batch, sampling_rate=expected_sr, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.inference_mode():
                if use_half:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        result = model(**inputs)
                else:
                    result = model(**inputs)
                hidden = getattr(result, "last_hidden_state", None)
                if hidden is None:
                    hidden = result[0]
                attention = inputs.get("attention_mask")
                mask = _feature_level_attention_mask(model, attention, int(hidden.shape[1])) if attention is not None else None
                if mask is not None:
                    weights = mask.unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
                else:
                    pooled = hidden.mean(dim=1)
            embeddings.extend(pooled.detach().float().cpu().numpy().astype(np.float64))

        out[f"{prefix}__ssl__status"] = "success"
        out[f"{prefix}__ssl__batch_size"] = float(batch_size)
        out[f"{prefix}__ssl__chunk_count"] = float(len(embeddings))
        out.update(summarize_embedding_collection(np.asarray(embeddings), f"{prefix}__ssl"))
        return out
    except Exception as exc:
        raise


def summarize_embedding(embedding: np.ndarray, prefix: str, keep_dimensions: bool = False, max_dims: int = 2048) -> dict[str, float]:
    """
    単一の埋め込みベクトルを要約統計に変換する関数。

    Parameters
    ----------
    embedding : np.ndarray
        要約対象の埋め込みベクトル。

    prefix : str
        出力特徴量名の接頭辞。

    keep_dimensions : bool, default False
        True の場合、各次元の値も出力する。

    max_dims : int, default 2048
        keep_dimensions=True のときに出力する最大次元数。

    Returns
    -------
    dict[str, float]
        要約統計を格納した辞書。
        主なキー：
          - {prefix}__mean, __std など（safe_stat_dict 経由）
          - {prefix}__dimension
          - {prefix}__l2_norm
          - {prefix}__dim_0000 ... （keep_dimensions=True 時）

    Notes
    -----
    - NaN は finite() で除去される。
    - dimension は元の埋め込みサイズ、l2_norm は有限値のみで計算。
    """
    e = finite(embedding)
    out = safe_stat_dict(e, prefix)
    out[f"{prefix}__dimension"] = float(np.asarray(embedding).size)
    out[f"{prefix}__l2_norm"] = float(np.linalg.norm(e)) if e.size else np.nan
    if keep_dimensions:
        for i, value in enumerate(np.asarray(embedding).reshape(-1)[:max_dims]):
            out[f"{prefix}__dim_{i:04d}"] = float(value)
    return out


def summarize_embedding_collection(embeddings: np.ndarray, prefix: str) -> dict[str, float]:
    """
    複数チャンクの埋め込みコレクションを要約統計に変換する関数。

    チャンクごとの埋め込みの平均（中心）を要約し、さらに
    各チャンクが中心とどれだけ似ているか（コサイン類似度・距離）を計算する。

    Parameters
    ----------
    embeddings : np.ndarray
        埋め込みの配列。shape = (チャンク数, 次元数) または (次元数,)。

    prefix : str
        出力特徴量名の接頭辞。

    Returns
    -------
    dict[str, float]
        要約統計を格納した辞書。
        主なキー：
          - {prefix}__* （中心埋め込みの要約統計）
          - {prefix}__chunk_count
          - {prefix}__chunk_embedding_std_mean
          - {prefix}__chunk_cosine_to_mean / _std / _q95 / _min / _max
          - {prefix}__chunk_cosine_distance_mean / _std / _q95 / _max

    Notes
    -----
    - 1次元の場合は summarize_embedding に委譲する。
    - 空の場合は chunk_count=0 のみ返す。
    - チャンクが1つの場合、チャンク間統計は NaN で埋められる。
    - コサイン類似度は中心ベクトルとの類似度で、話者・内容の一貫性の指標になる。
    """
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim == 1:
        return summarize_embedding(values, prefix)
    if values.size == 0:
        return {f"{prefix}__chunk_count": 0.0}
    center = np.mean(values, axis=0)
    result = summarize_embedding(center, prefix)
    result[f"{prefix}__chunk_count"] = float(values.shape[0])
    if values.shape[0] > 1:
        result[f"{prefix}__chunk_embedding_std_mean"] = float(np.mean(np.std(values, axis=0, ddof=1)))
        center_norm = np.linalg.norm(center)
        norms = np.linalg.norm(values, axis=1)
        cosine = (values @ center) / np.maximum(norms * center_norm, EPS)
        dist = 1.0 - cosine
        result[f"{prefix}__chunk_cosine_to_mean"] = float(np.mean(cosine))
        result[f"{prefix}__chunk_cosine_to_mean_std"] = float(np.std(cosine, ddof=1))
        result[f"{prefix}__chunk_cosine_to_mean_q95"] = float(np.percentile(cosine, 95))
        result[f"{prefix}__chunk_cosine_to_mean_min"] = float(np.min(cosine))
        result[f"{prefix}__chunk_cosine_to_mean_max"] = float(np.max(cosine))
        result[f"{prefix}__chunk_cosine_distance_mean"] = float(np.mean(dist))
        result[f"{prefix}__chunk_cosine_distance_std"] = float(np.std(dist, ddof=1))
        result[f"{prefix}__chunk_cosine_distance_q95"] = float(np.percentile(dist, 95))
        result[f"{prefix}__chunk_cosine_distance_max"] = float(np.max(dist))
    else:
        for suffix in (
            "chunk_embedding_std_mean", "chunk_cosine_to_mean", "chunk_cosine_to_mean_std",
            "chunk_cosine_to_mean_q95", "chunk_cosine_to_mean_min", "chunk_cosine_to_mean_max",
            "chunk_cosine_distance_mean", "chunk_cosine_distance_std",
            "chunk_cosine_distance_q95", "chunk_cosine_distance_max",
        ):
            result[f"{prefix}__{suffix}"] = np.nan
    return result


def _hf_audio_classifier(model_name: str, config: AudioConfig):
    """
    HuggingFace の audio-classification パイプラインをデバイス単位でキャッシュして返す関数。

    Parameters
    ----------
    model_name : str
        使用する音声分類モデル名（HuggingFace のモデル ID）。

    config : AudioConfig
        設定オブジェクト。以下の属性を参照する：
          - use_fp16_on_cuda

    Returns
    -------
    transformers.Pipeline
        audio-classification パイプライン。

    Raises
    ------
    ImportError
        transformers がインストールされていない場合。

    Notes
    -----
    - キャッシュキーは "{model_name}::{device}" の形式。
    - CUDA かつ use_fp16_on_cuda の場合は float16 を使用する。
    - transformers 5.x では torch_dtype が dtype に改名されたため、
      TypeError を捕捉して旧版向けフォールバックを行う。
    """
    key = f"{model_name}::{_torch_device(config)}"
    with MODEL_CACHE_LOCK:
        if key in MODEL_CACHE.classifier_models:
            return MODEL_CACHE.classifier_models[key]
    transformers = optional_import("transformers")
    if transformers is None:
        raise ImportError("transformers is required")
    device_name = _torch_device(config)
    device = 0 if device_name == "cuda" else -1
    kwargs: dict[str, Any] = {"device": device}
    if device_name == "cuda" and config.use_fp16_on_cuda:
        torch = optional_import("torch")
        if torch is not None:
            # transformers 5.x では torch_dtype が dtype へ改名された（旧版向けフォールバック付き）。
            try:
                pipe = transformers.pipeline(
                    "audio-classification", model=model_name, dtype=torch.float16, **kwargs
                )
            except TypeError:
                pipe = transformers.pipeline(
                    "audio-classification", model=model_name, torch_dtype=torch.float16, **kwargs
                )
            MODEL_CACHE.classifier_models[key] = pipe
            return pipe
    pipe = transformers.pipeline("audio-classification", model=model_name, **kwargs)
    MODEL_CACHE.classifier_models[key] = pipe
    return pipe


def _classifier_call(pipe: Any, audio: np.ndarray, sr: int) -> list[dict[str, Any]]:
    """
    分類パイプラインを呼び出し、結果を list[dict] 形式に正規化する関数。

    Parameters
    ----------
    pipe : Any
        audio-classification パイプライン。

    audio : np.ndarray
        入力音声波形。

    sr : int
        サンプルレート [Hz]。

    Returns
    -------
    list[dict[str, Any]]
        分類結果のリスト。各要素は {"label": ..., "score": ...} を含む。

    Notes
    -----
    - top_k=None が未対応の場合は引数なしで再試行する。
    - 戻り値が list / tuple / dict のいずれでも正規化する。
    """
    payload = {"raw": audio, "sampling_rate": int(sr)}
    try:
        result = pipe(payload, top_k=None)
    except (TypeError, ValueError):
        result = pipe(payload)
    if isinstance(result, list):
        return result
    if isinstance(result, tuple):
        return list(result)
    return [result] if isinstance(result, dict) else []


def _classifier_expected_sr(pipe: Any, fallback: int = 16000) -> int:
    """
    分類パイプラインが期待するサンプルレートを取得する関数。

    Parameters
    ----------
    pipe : Any
        audio-classification パイプライン。

    fallback : int, default 16000
        取得できなかった場合のデフォルト SR。

    Returns
    -------
    int
        期待サンプルレート [Hz]。

    Notes
    -----
    - feature_extractor または processor の sampling_rate を参照する。
    - 取得できない場合は fallback を返す。
    """
    for obj in (
        getattr(pipe, "feature_extractor", None),
        getattr(pipe, "processor", None),
    ):
        sr_value = getattr(obj, "sampling_rate", None) if obj is not None else None
        if sr_value:
            try:
                return int(sr_value)
            except (TypeError, ValueError):
                pass
    return int(fallback)


def classifier_features(x: np.ndarray, sr: int, model_name: str | None, prefix: str,
                        segment_seconds: float, max_seconds: float | None,
                        probability_threshold: float, config: AudioConfig,
                        valid_mask: np.ndarray | None = None) -> dict[str, Any]:
    """
    音声分類モデルを複数セグメントに分けてバッチ推論し、ラベルごとの統計量を計算する関数。

    主に以下の指標を算出する：
      - 各ラベルの確率統計  : 平均・標準偏差・最大・95パーセンタイル
      - アクティブ率        : 閾値超えの割合、アクティブセグメント数
      - バウト（連続区間）  : バウト数、発現率（1分あたり）
      - 合計アクティブ時間  : 閾値を超えた合計秒数

    処理の流れ：
      1. 分類パイプラインを取得
      2. 入力音声を必要ならリサンプリングし、無効区間をゼロ埋め
      3. セグメント分割と有効性フィルタ
      4. バッチ単位で推論し、ラベルごとにスコアを集約
      5. ラベルごとに統計量を計算

    Parameters
    ----------
    x : np.ndarray
        入力音声波形。

    sr : int
        入力音声のサンプルレート [Hz]。

    model_name : str | None
        使用する分類モデル名。

    prefix : str
        出力特徴量名の接頭辞。

    segment_seconds : float
        セグメント長 [秒]。

    max_seconds : float | None
        処理する最大秒数。None で無制限。

    probability_threshold : float
        アクティブと判定する確率閾値。

    config : AudioConfig
        設定オブジェクト。以下の属性を参照する：
          - gpu_batch_size
          - min_model_chunk_valid_fraction

    valid_mask : np.ndarray | None, default None
        有効区間を示すマスク。None の場合は全て有効として扱う。

    Returns
    -------
    dict[str, Any]
        分類特徴量を格納した辞書。
        主なキー例（prefix="vowel", label="speech" の場合）：
          - vowel__model_name
          - vowel__segment_seconds / probability_threshold
          - vowel__backend_input_sr_hz
          - vowel__source_valid_fraction / min_chunk_valid_fraction
          - vowel__segment_count / batch_size
          - vowel__status ("success" or "no_valid_chunks")
          - vowel__speech__prob_mean / _std / _max / _q95
          - vowel__speech__prob_active_ratio / _active_chunk_count
          - vowel__speech__prob_bout_count
          - vowel__speech__prob_total_active_duration_sec
          - vowel__speech__prob_onset_rate_per_min

    Raises
    ------
    Exception
        推論や特徴量計算に失敗した場合（再送出される）。

    Notes
    -----
    - 無効区間は zero_fill_invalid でゼロ埋めされる。
    - 入力 SR がモデル期待 SR と異なる場合は resample_audio で変換する。
    - セグメントは segment_seconds 単位で分割され、0.5 秒未満や有効比率が低いものは除外される。
    - バウト数は、アクティブなセグメントのインデックスが連続しているかを diff で判定する。
    - 発現率は解析対象時間（分）あたりのバウト数。
    """
    out = {
        f"{prefix}__model_name": model_name,
        f"{prefix}__segment_seconds": float(segment_seconds),
        f"{prefix}__probability_threshold": float(probability_threshold),
        f"{prefix}__backend_input_sr_hz": float(sr),
    }
    try:
        pipe = _hf_audio_classifier(model_name, config)
        expected_sr = _classifier_expected_sr(pipe, 16000)
        audio_source = np.asarray(x, dtype=np.float64).reshape(-1)
        source_mask = (np.asarray(valid_mask, dtype=np.float64).reshape(-1) >= 0.999) if valid_mask is not None else np.isfinite(audio_source)
        source_mask &= np.isfinite(audio_source)
        audio_source = zero_fill_invalid(audio_source)
        if int(sr) != expected_sr:
            audio_2d, mask_2d = resample_audio(audio_source[:, None], int(sr), expected_sr)
            audio = np.asarray(zero_fill_invalid(audio_2d[:, 0]), dtype=np.float32)  # 端の NaN を 0 に (#672)
            valid_backend = np.asarray(mask_2d[:, 0], dtype=np.float64)
        else:
            audio = audio_source.astype(np.float32)
            valid_backend = source_mask.astype(np.float64)
        backend_sr = expected_sr
        if max_seconds is not None:
            audio = audio[:int(max_seconds * backend_sr)]
        seg_len = max(1, int(round(segment_seconds * backend_sr)))

        payloads: list[dict[str, Any]] = []
        meta: list[tuple[int, float]] = []
        min_chunk_samples = max(1, int(0.5 * backend_sr))
        min_ratio = float(config.min_model_chunk_valid_fraction)
        for chunk_index, start in enumerate(range(0, len(audio), seg_len)):
            segment = audio[start:start + seg_len]
            vsegment = valid_backend[start:start + seg_len]
            if len(segment) < min_chunk_samples:
                continue
            ratio = float(np.mean(vsegment >= 0.999)) if len(vsegment) else 0.0
            if ratio < min_ratio:
                continue
            payloads.append({"raw": segment, "sampling_rate": int(backend_sr)})
            meta.append((chunk_index, len(segment) / backend_sr))
        out[f"{prefix}__source_valid_fraction"] = float(np.mean(valid_backend >= 0.999)) if len(valid_backend) else np.nan
        out[f"{prefix}__min_chunk_valid_fraction"] = min_ratio

        out[f"{prefix}__segment_count"] = float(len(payloads))
        out[f"{prefix}__batch_size"] = float(max(1, int(config.gpu_batch_size)))
        if not payloads:
            out[f"{prefix}__status"] = "no_valid_chunks"
            return out

        scores: dict[str, list[tuple[int, float, float]]] = {}
        batch_size = max(1, int(config.gpu_batch_size))
        for start in range(0, len(payloads), batch_size):
            batch_payloads = payloads[start:start + batch_size]
            try:
                batch_result = pipe(batch_payloads, top_k=None, batch_size=batch_size)
            except (TypeError, ValueError):
                batch_result = pipe(batch_payloads, batch_size=batch_size)

            if len(batch_payloads) == 1 and batch_result and isinstance(batch_result[0], dict):
                batch_result = [batch_result]
            for local_index, result in enumerate(batch_result):
                items = result if isinstance(result, list) else ([result] if isinstance(result, dict) else [])
                global_index = start + local_index
                if global_index >= len(meta):
                    continue
                chunk_index, duration = meta[global_index]
                for item in items:
                    label = sanitize_name(str(item.get("label", "unknown")))
                    score = float(item.get("score", np.nan))
                    scores.setdefault(label, []).append((chunk_index, score, duration))

        analyzed_duration = len(audio) / max(backend_sr, 1)
        analyzed_minutes = max(analyzed_duration / 60.0, EPS) if len(audio) else np.nan
        for label, observations in scores.items():
            values = np.asarray([v for _, v, _ in observations], dtype=np.float64)
            indices = np.asarray([i for i, _, _ in observations], dtype=np.int64)
            finite_v = np.isfinite(values)
            values_valid = values[finite_v]
            indices_valid = indices[finite_v]
            above = values_valid > probability_threshold
            active_idx = indices_valid[above]
            bout_count = int(np.count_nonzero(np.diff(active_idx) > 1) + 1) if active_idx.size else 0
            out[f"{prefix}__{label}__prob_mean"] = float(np.mean(values_valid)) if values_valid.size else np.nan
            out[f"{prefix}__{label}__prob_std"] = float(np.std(values_valid, ddof=1)) if values_valid.size > 1 else np.nan
            out[f"{prefix}__{label}__prob_max"] = float(np.max(values_valid)) if values_valid.size else np.nan
            out[f"{prefix}__{label}__prob_q95"] = float(np.percentile(values_valid, 95)) if values_valid.size else np.nan
            out[f"{prefix}__{label}__prob_active_ratio"] = float(np.mean(above)) if values_valid.size else np.nan
            out[f"{prefix}__{label}__prob_active_chunk_count"] = float(np.count_nonzero(above))
            out[f"{prefix}__{label}__prob_bout_count"] = float(bout_count)
            out[f"{prefix}__{label}__prob_total_active_duration_sec"] = float(
                sum(duration for (_, score, duration) in observations if np.isfinite(score) and score > probability_threshold)
            )
            out[f"{prefix}__{label}__prob_onset_rate_per_min"] = float(bout_count / analyzed_minutes) if np.isfinite(analyzed_minutes) else np.nan
        out[f"{prefix}__status"] = "success"
        return out
    except Exception as exc:
        raise


# ---------------------------------------------------------------------------
# 話者embeddingと話者区間推定
# ---------------------------------------------------------------------------


def _load_speaker_model(config: AudioConfig):
    """
    話者埋め込みモデル（SpeechBrain の EncoderClassifier）を
    デバイス単位でキャッシュして返す関数。

    Parameters
    ----------
    config : AudioConfig
        設定オブジェクト。以下の属性を参照する：
          - speaker_model : 使用する話者モデル名（HuggingFace / SpeechBrain のモデル ID）

    Returns
    -------
    speechbrain.inference.speaker.EncoderClassifier
        ロード済みの話者埋め込みモデル。

    Raises
    ------
    ValueError
        speaker_model が未設定の場合。
    ImportError
        speechbrain がインストールされていない場合。

    Notes
    -----
    - キャッシュキーは "{speaker_model}::{device}" の形式。
    - MODEL_CACHE_LOCK でスレッドセーフにキャッシュを操作する。
    - モデルは _torch_device(config) で指定されたデバイスに配置される。
    """
    if not config.speaker_model:
        raise ValueError("speaker_model not configured")
    key = f"{config.speaker_model}::{_torch_device(config)}"
    with MODEL_CACHE_LOCK:
        if key in MODEL_CACHE.speaker_models:
            return MODEL_CACHE.speaker_models[key]
        speechbrain = optional_import("speechbrain")
        if speechbrain is None:
            raise ImportError("speechbrain is required for speaker embeddings")
        from speechbrain.inference.speaker import EncoderClassifier
        model = EncoderClassifier.from_hparams(source=config.speaker_model, run_opts={"device": _torch_device(config)})
        MODEL_CACHE.speaker_models[key] = model
        return model


def _speaker_expected_sr(model: Any, default: int = 16000) -> int:
    """
    SpeechBrain の話者モデルが期待するサンプルレートを取得する関数。

    モデルが公開する sampling_rate / hparams.sample_rate / mods.sample_rate を
    順に参照し、最初に見つかった正の整数値を返す。見つからなければ default を返す。

    Parameters
    ----------
    model : Any
        SpeechBrain の話者モデル。

    default : int, default 16000
        取得できなかった場合のデフォルト SR。

    Returns
    -------
    int
        期待サンプルレート [Hz]。

    Notes
    -----
    - SpeechBrain のバージョンによって属性の場所が異なるため、
      複数の候補を順に試す。
    - 取得値が 0 以下や変換不能な場合は次の候補へ進む。
    """
    candidates = [
        getattr(model, "sampling_rate", None),
        getattr(getattr(model, "hparams", None), "sample_rate", None),
        getattr(getattr(model, "mods", None), "sample_rate", None),
    ]
    for value in candidates:
        try:
            value_int = int(value)
            if value_int > 0:
                return value_int
        except (TypeError, ValueError):
            continue
    return int(default)


def speaker_features(path: Path, config: AudioConfig, prefix: str, native_input_sr: int) -> dict[str, Any]:
    """
    音声ファイル全体から話者埋め込み（speaker embedding）を抽出する関数。

    処理の流れ：
      1. 話者モデルを取得
      2. soundfile で音声を読み込み、モノラル化
      3. 必要ならモデル期待 SR にリサンプリング
      4. encode_batch で埋め込みを計算
      5. summarize_embedding で要約統計に変換

    Parameters
    ----------
    path : Path
        入力音声ファイルのパス。

    config : AudioConfig
        設定オブジェクト。speaker_model を参照する。

    prefix : str
        出力特徴量名の接頭辞。

    native_input_sr : int
        入力音声の元サンプルレート [Hz]（メタ情報として記録）。

    Returns
    -------
    dict[str, Any]
        話者埋め込みの要約統計を格納した辞書。
        主なキー例（prefix="vowel" の場合）：
          - vowel__speaker__* （summarize_embedding の出力）
          - vowel__speaker__model_name
          - vowel__speaker__backend_input_sr_hz
          - vowel__speaker__backend_expected_sr_hz
          - vowel__speaker__status ("success")

    Raises
    ------
    ImportError
        torch または soundfile がインストールされていない場合。
    Exception
        読み込みや推論に失敗した場合（再送出される）。

    Notes
    -----
    - SpeechBrain 1.x では encode_file が削除されたため、
      手動で音声を読み込み encode_batch を使う。
    - ステレオ音声はチャンネル平均でモノラル化する。
    - 埋め込みは summarize_embedding により統計量に要約される。
    """
    try:
        model = _load_speaker_model(config)
        # SpeechBrain 1.xではencode_fileが削除されているため、音声を手動で読み込みencode_batchを使用する。
        torch = optional_import("torch")
        if torch is None:
            raise ImportError("torch is required for speaker embeddings")
        sf = optional_import("soundfile")
        if sf is None:
            raise ImportError("soundfile is required for speaker embeddings")
        expected_sr = _speaker_expected_sr(model, default=16000)
        wave, file_sr = sf.read(str(path))
        wav = np.asarray(wave, dtype=np.float64)
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        wav = wav.reshape(-1)
        if int(file_sr) != int(expected_sr):
            wav_2d, _ = resample_audio(wav[:, None], int(file_sr), int(expected_sr))
            wav = zero_fill_invalid(np.asarray(wav_2d, dtype=np.float64).reshape(-1))  # 端の NaN を 0 に (#672)
        tensor = torch.tensor(wav, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            emb = model.encode_batch(tensor).detach().cpu().numpy().reshape(-1)
        out = summarize_embedding(emb, f"{prefix}__speaker")
        out[f"{prefix}__speaker__model_name"] = config.speaker_model
        out[f"{prefix}__speaker__backend_input_sr_hz"] = float(native_input_sr)
        out[f"{prefix}__speaker__backend_expected_sr_hz"] = float(expected_sr)
        out[f"{prefix}__speaker__status"] = "success"
        return out
    except Exception as exc:
        raise


def _load_pyannote(config: AudioConfig):
    """
    pyannote の話者ダイアライゼーションパイプラインを
    デバイス単位でキャッシュして返す関数。

    Parameters
    ----------
    config : AudioConfig
        設定オブジェクト。以下の属性を参照する：
          - pyannote_model : 使用する pyannote モデル名
          - hf_token       : HuggingFace トークン（None なら環境変数 HF_TOKEN を使用）

    Returns
    -------
    pyannote.audio.Pipeline
        ロード済みのダイアライゼーションパイプライン。

    Raises
    ------
    ValueError
        pyannote_model が未設定の場合。
    RuntimeError
        HF_TOKEN が設定されていない場合。
    ImportError
        pyannote.audio がインストールされていない場合。

    Notes
    -----
    - キャッシュキーは "{pyannote_model}::{device}" の形式。
    - MODEL_CACHE_LOCK でスレッドセーフにキャッシュを操作する。
    - CUDA が使える場合はパイプラインを GPU に転送する。
    - トークンは config.hf_token を優先し、無ければ環境変数 HF_TOKEN を使う。
    """
    if not config.pyannote_model:
        raise ValueError("pyannote_model not configured")
    cache_key = f"{config.pyannote_model}::{_torch_device(config)}"
    with MODEL_CACHE_LOCK:
        if cache_key in MODEL_CACHE.pyannote_models:
            return MODEL_CACHE.pyannote_models[cache_key]
        torch = optional_import("torch")
        from pyannote.audio import Pipeline
        token = config.hf_token or os.environ.get("HF_TOKEN")
        if not token and config.hf_token is None:
            raise RuntimeError("HF_TOKEN is required for pyannote model access")
        pipeline = Pipeline.from_pretrained(config.pyannote_model, token=token)
        if torch is not None and _torch_device(config) == "cuda":
            pipeline.to(torch.device("cuda"))
        MODEL_CACHE.pyannote_models[cache_key] = pipeline
        return pipeline


def speech_regions(audio: np.ndarray, sample_rate: int, config: AudioConfig) -> list[tuple[float, float]]:
    """pyannote の区間分けモデル (config.pyannote_model の segmentation) で発話区間 [秒] を返す (#677)。

    Whisper の空耳を見分けるためだけに使う。モデルは話者分けと同じものを MODEL_CACHE に置く。
    """
    if not config.pyannote_model:
        raise ValueError("pyannote_model not configured")
    cache_key = f"vad::{config.pyannote_model}::{_torch_device(config)}"
    with MODEL_CACHE_LOCK:
        vad = MODEL_CACHE.pyannote_models.get(cache_key)
        if vad is None:
            torch = optional_import("torch")
            from pyannote.audio import Model
            from pyannote.audio.pipelines import VoiceActivityDetection
            token = config.hf_token or os.environ.get("HF_TOKEN")
            seg_model = Model.from_pretrained(config.pyannote_model, subfolder="segmentation", token=token)
            vad = VoiceActivityDetection(segmentation=seg_model)
            vad.instantiate({"min_duration_on": 0.0, "min_duration_off": 0.0})   # 短い発話も消さない
            if torch is not None and _torch_device(config) == "cuda":
                vad.to(torch.device("cuda"))
            MODEL_CACHE.pyannote_models[cache_key] = vad
    import torch as _torch
    ann = vad({"waveform": _torch.from_numpy(np.asarray(audio, dtype=np.float32))[None], "sample_rate": sample_rate})
    return [(float(seg.start), float(seg.end)) for seg in ann.get_timeline().support()]


def load_diarization_turns(path: Path, config: AudioConfig) -> tuple[list[tuple[float, float, str]], str]:
    """
    pyannote で話者ダイアライゼーションを実行し、話者ターンを取得する関数。

    Parameters
    ----------
    path : Path
        入力音声ファイルのパス。

    config : AudioConfig
        設定オブジェクト。pyannote_model を参照する。

    Returns
    -------
    tuple[list[tuple[float, float, str]], str]
        (turns, variant) のタプル。
          - turns   : (開始秒, 終了秒, 話者ラベル) のリスト（時刻順にソート済み）
          - variant : "exclusive"（非重複）または "overlap"（重複含む）

    Notes
    -----
    - 非重複ターン（exclusive）を優先する。
      後段の話者埋め込み集約は 1 ターン = 1 話者を前提とするため、
      重複発話を含む通常の diarization より排他的ターンの方が適する
      （pyannote 4.x の DiarizeOutput）。
    - pyannote のバージョンによって出力形式が異なるため、
      exclusive_speaker_diarization / speaker_diarization / dict 形式に対応する。
    - 各ターンは turn.end > turn.start のもののみ採用する。
    """
    pipeline = _load_pyannote(config)
    output = pipeline(str(path))
    # 非重複ターン（exclusive）を優先する。後段の話者埋め込み集約は1ターン=1話者を前提とするため、
    # 重複発話を含む通常のdiarizationより排他的ターンの方が適する（pyannote 4.x の DiarizeOutput）。
    variant = "exclusive"
    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", None)
        variant = "overlap"
    if annotation is None and isinstance(output, dict):
        annotation = output.get("exclusive_speaker_diarization") or output.get("exclusive_diarization")
        if annotation is None:
            annotation = output.get("speaker_diarization") or output.get("diarization")
            variant = "overlap"
    if annotation is None:
        annotation = output
    turns: list[tuple[float, float, str]] = []
    if hasattr(annotation, "itertracks"):
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            if turn.end > turn.start:
                turns.append((float(turn.start), float(turn.end), str(speaker)))
    elif hasattr(annotation, "__iter__"):
        for item in annotation:
            try:
                turn, speaker = item
                turns.append((float(turn.start), float(turn.end), str(speaker)))
            except Exception:
                continue
    return sorted(turns, key=lambda z: (z[0], z[1], z[2])), variant


def diarization_features_from_turns(turns: list[tuple[float, float, str]], prefix: str) -> dict[str, float]:
    """
    話者ターンのリストからダイアライゼーション特徴量を計算する関数。

    主に以下の指標を算出する：
      - 話者数・ターン数
      - ターン長の統計（平均・標準偏差など）
      - 話者ごとの発話時間、dominant speaker ratio
      - 話者エントロピー・バランス
      - 話者スイッチ数、ターンレート
      - 重複発話時間・回数・比率
      - 割り込み回数・発生率
      - 応答潜時（話者交代時の間隔）

    Parameters
    ----------
    turns : list[tuple[float, float, str]]
        (開始秒, 終了秒, 話者ラベル) のリスト。

    prefix : str
        出力特徴量名の接頭辞。

    Returns
    -------
    dict[str, float]
        ダイアライゼーション特徴量を格納した辞書。
        主なキー例（prefix="vowel" の場合）：
          - vowel__diarization__speaker_count
          - vowel__diarization__turn_count
          - vowel__diarization__turn_duration_sec__mean など
          - vowel__diarization__total_speech_duration_sec
          - vowel__diarization__dominant_speaker_ratio
          - vowel__diarization__speaker_entropy_bits / speaker_balance
          - vowel__diarization__speaker_switch_count
          - vowel__diarization__turn_rate_per_min
          - vowel__diarization__overlap_duration_sec / overlap_count / overlap_ratio
          - vowel__diarization__interruption_count / interruption_rate_per_min
          - vowel__diarization__response_latency_sec__mean など

    Notes
    -----
    - turns が空の場合は、関連キーを NaN で埋めて返す。
    - 重複区間は union として計算し、3 者重複を 3 重には数えない。
    - 割り込みは「重複かつ話者が異なる」ペアとして数える。
    - 応答潜時は「話者交代時かつ重複しない」区間の開始間隔。
    """

    out: dict[str, float] = {
        f"{prefix}__diarization__speaker_count": float(len({spk for _, _, spk in turns})),
        f"{prefix}__diarization__turn_count": float(len(turns)),
    }
    if not turns:
        for key in (
            "speaker_switch_count", "turn_rate_per_min", "overlap_duration_sec", "overlap_count",
            "overlap_ratio", "interruption_count", "interruption_rate_per_min",
        ):
            out[f"{prefix}__diarization__{key}"] = np.nan
        return out

    durations = np.asarray([max(e - s, 0.0) for s, e, _ in turns])
    out.update(safe_stat_dict(durations, f"{prefix}__diarization__turn_duration_sec"))
    span = max(turns[-1][1] - turns[0][0], EPS)
    out[f"{prefix}__diarization__total_speech_duration_sec"] = float(np.sum(durations))

    by_speaker: dict[str, float] = {}
    for s, e, spk in turns:
        by_speaker[spk] = by_speaker.get(spk, 0.0) + max(e - s, 0.0)
    values = np.asarray(list(by_speaker.values()), dtype=np.float64)
    probs = values / max(np.sum(values), EPS)
    out[f"{prefix}__diarization__dominant_speaker_ratio"] = float(np.max(probs))
    if probs.size >= 2:
        entropy = float(-np.sum(probs * np.log2(np.maximum(probs, EPS))))
        out[f"{prefix}__diarization__speaker_entropy_bits"] = entropy
        out[f"{prefix}__diarization__speaker_balance"] = float(entropy / math.log2(probs.size))
    else:
        out[f"{prefix}__diarization__speaker_entropy_bits"] = np.nan
        out[f"{prefix}__diarization__speaker_balance"] = np.nan

    switches = sum(a[2] != b[2] for a, b in zip(turns[:-1], turns[1:]))
    out[f"{prefix}__diarization__speaker_switch_count"] = float(switches)
    out[f"{prefix}__diarization__turn_rate_per_min"] = float(len(turns) / max(span / 60.0, EPS))

    # 重複区間はunionとして計算し、3者重複を3重には数えない。
    events: list[tuple[float, int]] = []
    for s, e, _ in turns:
        events.append((s, 1))
        events.append((e, -1))
    events.sort(key=lambda z: (z[0], -z[1]))
    active_count = 0
    previous_t = events[0][0]
    overlap_duration = 0.0
    for t, delta in events:
        if t > previous_t and active_count >= 2:
            overlap_duration += t - previous_t
        active_count += delta
        previous_t = t
    overlap_pairs = 0
    interruption_count = 0
    for i in range(len(turns)):
        s_i, e_i, spk_i = turns[i]
        for j in range(i + 1, len(turns)):
            s_j, e_j, spk_j = turns[j]
            if s_j >= e_i:
                break
            if min(e_i, e_j) > s_j:
                overlap_pairs += 1
                if spk_i != spk_j:
                    interruption_count += 1

    out[f"{prefix}__diarization__overlap_duration_sec"] = float(overlap_duration)
    out[f"{prefix}__diarization__overlap_count"] = float(overlap_pairs)
    out[f"{prefix}__diarization__overlap_ratio"] = float(overlap_duration / span)
    out[f"{prefix}__diarization__interruption_count"] = float(interruption_count)
    out[f"{prefix}__diarization__interruption_rate_per_min"] = float(interruption_count / max(span / 60.0, EPS))

    latencies = np.asarray([
        s_j - e_i
        for (_, e_i, spk_i), (s_j, _, spk_j) in zip(turns[:-1], turns[1:])
        if spk_i != spk_j and s_j >= e_i
    ], dtype=np.float64)
    out.update(safe_stat_dict(latencies, f"{prefix}__diarization__response_latency_sec"))
    return out


def diarization_features(path: Path, config: AudioConfig, prefix: str) -> tuple[dict[str, Any], list[tuple[float, float, str]] | None]:
    """
    音声ファイルからダイアライゼーションを実行し、特徴量と話者ターンを返す関数。

    Parameters
    ----------
    path : Path
        入力音声ファイルのパス。

    config : AudioConfig
        設定オブジェクト。pyannote_model を参照する。

    prefix : str
        出力特徴量名の接頭辞。

    Returns
    -------
    tuple[dict[str, Any], list[tuple[float, float, str]] | None]
        (特徴量辞書, 話者ターンリスト) のタプル。

    Raises
    ------
    Exception
        ダイアライゼーションや特徴量計算に失敗した場合（再送出される）。

    Notes
    -----
    - from_turns の戻り値で辞書が置き換わるため、provenance は明示的に再付与する。
    - モデル名、turn_variant（"exclusive" or "overlap"）、status を追加する。
    """
    try:
        turns, variant = load_diarization_turns(path, config)
        out = diarization_features_from_turns(turns, prefix)
        # from_turns の戻り値で辞書が置き換わるため、provenanceは明示的に再付与する。
        out[f"{prefix}__diarization__model_name"] = config.pyannote_model
        out[f"{prefix}__diarization__turn_variant"] = variant
        out[f"{prefix}__diarization__status"] = "success"
        return out, turns
    except Exception as exc:
        raise


def diarized_speaker_features(native_signal: np.ndarray, original_sr: int,
                               turns: list[tuple[float, float, str]] | None,
                               config: AudioConfig, prefix: str) -> dict[str, Any]:
    """
    ダイアライゼーション結果の話者ターンごとに話者埋め込みを計算し、
    話者ごとの平均埋め込みと話者間類似度を求める関数。

    主に以下の指標を算出する：
      - 話者ごとの平均埋め込みの要約統計
      - 話者内コサイン類似度（同一話者の一貫性）
      - 話者間コサイン類似度（話者の分離度）
      - 埋め込み話者数

    Parameters
    ----------
    native_signal : np.ndarray
        入力音声信号（ネイティブ SR）。

    original_sr : int
        入力音声の元サンプルレート [Hz]。

    turns : list[tuple[float, float, str]] | None
        (開始秒, 終了秒, 話者ラベル) のリスト。None または空なら {} を返す。

    config : AudioConfig
        設定オブジェクト。speaker_model, mono_strategy を参照する。

    prefix : str
        出力特徴量名の接頭辞。

    Returns
    -------
    dict[str, Any]
        話者ごとの埋め込み要約と話者間類似度を格納した辞書。
        主なキー例（prefix="vowel" の場合）：
          - vowel__speaker_diarized__model_name
          - vowel__speaker_diarized__backend_input_sr_hz
          - vowel__speaker_diarized__pre_backend_input_sr_hz
          - vowel__speaker_diarized__{speaker}__turn_count
          - vowel__speaker_diarized__{speaker}__mean_embedding__* （要約統計）
          - vowel__speaker_diarized__{speaker}__within_speaker_cosine_mean / _std
          - vowel__speaker_diarized__speaker_count_embedded
          - vowel__speaker_diarized__inter_speaker_cosine_mean / _min
          - vowel__speaker_diarized__status ("success" or "no_valid_turns")

    Raises
    ------
    ImportError
        torch がインストールされていない場合。
    Exception
        埋め込み計算に失敗した場合（再送出される）。

    Notes
    -----
    - ターンが短すぎる（0.4 秒未満）場合はスキップする。
    - モノラル化は downmix_channels で config.mono_strategy に従う。
    - 無効区間は zero_fill_invalid でゼロ埋めする。
    - 話者ごとに複数ターンの埋め込みを平均し、その平均埋め込みを要約する。
    - 話者内コサイン類似度は「同一話者の複数ターンがどれだけ似ているか」の指標。
    - 話者間コサイン類似度は「異なる話者がどれだけ分離されているか」の指標。
    """
    if not turns:
        return {}
    try:
        torch = optional_import("torch")
        if torch is None:
            raise ImportError("torch is required")
        model = _load_speaker_model(config)
        data = downmix_channels(native_signal, config.mono_strategy)
        speaker_embeddings: dict[str, list[np.ndarray]] = {}
        min_turn_samples = int(0.4 * original_sr)
        for start, end, speaker in turns:
            s = max(0, int(round(start * original_sr)))
            e = min(len(data), int(round(end * original_sr)))
            if e <= s or (e - s) < min_turn_samples:
                continue
            crop = zero_fill_invalid(data[s:e])
            speaker_sr = _speaker_expected_sr(model, default=16000)
            if original_sr != speaker_sr:
                crop, _ = resample_audio(crop[:, None], original_sr, speaker_sr)
            crop = zero_fill_invalid(crop.reshape(-1))  # 端の NaN を 0 に (#672)
            tensor = torch.tensor(crop, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                emb = model.encode_batch(tensor).detach().cpu().numpy().reshape(-1)
            speaker_embeddings.setdefault(sanitize_name(speaker), []).append(emb)

        out: dict[str, Any] = {
            f"{prefix}__speaker_diarized__model_name": config.speaker_model,
            f"{prefix}__speaker_diarized__backend_input_sr_hz": float(_speaker_expected_sr(model, default=16000)),
            f"{prefix}__speaker_diarized__pre_backend_input_sr_hz": float(original_sr),
        }
        if not speaker_embeddings:
            out[f"{prefix}__speaker_diarized__status"] = "no_valid_turns"
            return out

        means: dict[str, np.ndarray] = {}
        for speaker, embs in speaker_embeddings.items():
            arr = np.asarray(embs, dtype=np.float64)
            mean_emb = np.mean(arr, axis=0)
            means[speaker] = mean_emb
            out[f"{prefix}__speaker_diarized__{speaker}__turn_count"] = float(arr.shape[0])
            out.update(summarize_embedding(mean_emb, f"{prefix}__speaker_diarized__{speaker}__mean_embedding"))
            if arr.shape[0] > 1:
                denom = np.linalg.norm(arr, axis=1) * max(np.linalg.norm(mean_emb), EPS)
                cos = (arr @ mean_emb) / np.maximum(denom, EPS)
                out[f"{prefix}__speaker_diarized__{speaker}__within_speaker_cosine_mean"] = float(np.mean(cos))
                out[f"{prefix}__speaker_diarized__{speaker}__within_speaker_cosine_std"] = float(np.std(cos, ddof=1))

        similarities = []
        names = sorted(means)
        for i, a_name in enumerate(names):
            for b_name in names[i + 1:]:
                a, b = means[a_name], means[b_name]
                similarities.append(float((a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), EPS)))
        out[f"{prefix}__speaker_diarized__speaker_count_embedded"] = float(len(names))
        out[f"{prefix}__speaker_diarized__inter_speaker_cosine_mean"] = float(np.mean(similarities)) if similarities else np.nan
        out[f"{prefix}__speaker_diarized__inter_speaker_cosine_min"] = float(np.min(similarities)) if similarities else np.nan
        out[f"{prefix}__speaker_diarized__status"] = "success"
        return out
    except Exception as exc:
        raise


# ---------------------------------------------------------------------------
# クロスマイク特徴
# ---------------------------------------------------------------------------



def parse_result(value: Any) -> tuple[float, float]:
    """
    アンケートや評価結果のセル値を、二値スコアと生スコアのタプルに変換する関数。

    文字列（"true", "yes", "1", "false", "no", "0"）は対応する 0.0/1.0 に変換し、
    数値はそのまま float に変換する。それ以外は NaN とする。
    さらに、生スコアが 0.0 または 1.0 に近い場合のみ二値スコアとして採用する。

    Parameters
    ----------
    value : Any
        変換対象の値。文字列、数値、その他。

    Returns
    -------
    tuple[float, float]
        (binary, raw) のタプル。
          - binary : 二値スコア（0.0 / 1.0 / NaN）。0 か 1 に近い場合のみ有効。
          - raw    : 生スコア（float または NaN）。

    Notes
    -----
    - 文字列マッピングは {"true","yes","1"} → 1.0, {"false","no","0"} → 0.0。
    - 大文字小文字・前後空白は正規化される。
    - np.isclose により、0.0 や 1.0 に極めて近い値も二値として扱う。
    """
    if isinstance(value, str):
        mapping = {"true": 1.0, "yes": 1.0, "1": 1.0, "false": 0.0, "no": 0.0, "0": 0.0}
        raw = mapping.get(value.strip().lower(), np.nan)
    else:
        try:
            raw = float(value)
        except (TypeError, ValueError):
            raw = np.nan
    binary = raw if np.isfinite(raw) and (np.isclose(raw, 0.0) or np.isclose(raw, 1.0)) else np.nan
    return binary, raw


def load_results(path: Path) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    if not path.exists():
        return {}, {}
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    required = {"SESSION_ID", "FOLDER_PATH", "RESULT"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"SESSION.xlsx missing columns: {sorted(missing)}")
    result_map: dict[tuple[str, str], float] = {}
    raw_map: dict[tuple[str, str], float] = {}
    for _, row in df.iterrows():
        parts = str(row["FOLDER_PATH"]).replace("\\", "/").split("/")
        phase = next((p for p in PHASES if p in parts), None)
        if phase is None:
            continue
        binary, raw = parse_result(row["RESULT"])
        key = (str(row["SESSION_ID"]).strip(), phase)
        result_map[key] = binary
        raw_map[key] = raw
    return result_map, raw_map


def aggregate_files(items: list[tuple[str, dict[str, Any]]], prefix: str) -> dict[str, Any]:
    if not items:
        return {f"{prefix}__source_count": 0.0}
    if len(items) == 1:
        result = dict(items[0][1])
        result[f"{prefix}__source_count"] = 1.0
        return result

    result: dict[str, Any] = {f"{prefix}__source_count": float(len(items))}
    prefix_body = f"{prefix}__"
    used_labels: dict[str, int] = {}
    for label, feats in items:
        base_label = sanitize_name(label)
        used_labels[base_label] = used_labels.get(base_label, 0) + 1
        unique_label = base_label if used_labels[base_label] == 1 else f"{base_label}_{used_labels[base_label]:02d}"
        for key, value in feats.items():
            short_key = key[len(prefix_body):] if key.startswith(prefix_body) else key
            result[f"{prefix}__source__{unique_label}__{short_key}"] = value

    all_keys = sorted(set().union(*(set(f.keys()) for _, f in items)))
    duration_keys = (f"{prefix}__qc__analysis__duration_sec", f"{prefix}__duration_sec")
    weights = np.ones(len(items), dtype=np.float64)
    for i, (_, feats) in enumerate(items):
        for candidate in duration_keys:
            value = feats.get(candidate, np.nan)
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value) and value > 0:
                weights[i] = float(value)
                break

    for key in all_keys:
        arr = np.asarray([
            float(feats.get(key)) if isinstance(feats.get(key), (int, float, np.integer, np.floating)) and np.isfinite(feats.get(key)) else np.nan
            for _, feats in items
        ], dtype=np.float64)
        mask = np.isfinite(arr)
        if not np.any(mask):
            continue
        result[f"{prefix}__aggregate__{key}__mean"] = float(np.mean(arr[mask]))
        result[f"{prefix}__aggregate__{key}__std"] = float(np.std(arr[mask], ddof=1)) if np.count_nonzero(mask) > 1 else np.nan
        w = weights * mask
        wsum = float(np.sum(w))
        if wsum > 0:
            wmean = float(np.sum(arr[mask] * w[mask]) / wsum)
            result[f"{prefix}__aggregate__{key}__duration_weighted_mean"] = wmean
            result[f"{prefix}__aggregate__{key}__duration_weighted_std"] = (
                float(math.sqrt(max(np.sum(w[mask] * (arr[mask] - wmean) ** 2) / wsum, 0.0)))
                if np.count_nonzero(mask) > 1 else np.nan
            )
    return result


# ---------------------------------------------------------------------------
# モダリティ定義
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# モダリティ固有設定
# ---------------------------------------------------------------------------

# モダリティ固有値は共通モジュールを使用する薄い実行ファイルが
# AudioModality インスタンスを供給し、共通処理へ明示的に引き渡す。
@dataclass
class AudioModality:
    name: str
    patterns: tuple[str, ...]
    preserve_native_sr: bool
    enable_f0: bool
    enable_formant: bool
    enable_whisper: bool
    enable_speaker: bool
    enable_diarization: bool
    enable_emotion: bool
    enable_event: bool
    enable_opensmile: bool
    enable_ssl: bool
    f0_min_hz: float
    f0_max_hz: float
    output_xlsx_name: str
    gpu_batch_size: int
    cpu_workers: int


SELF_TEST_MODALITY = AudioModality(
    name="self_test",
    patterns=(),
    preserve_native_sr=True,
    enable_f0=True,
    enable_formant=True,
    enable_whisper=False,
    enable_speaker=False,
    enable_diarization=False,
    enable_emotion=False,
    enable_event=False,
    enable_opensmile=False,
    enable_ssl=False,
    f0_min_hz=50.0,
    f0_max_hz=600.0,
    output_xlsx_name="self_test.xlsx",
    gpu_batch_size=1,
    cpu_workers=1,
)


# ---------------------------------------------------------------------------
# 音声抽出
# ---------------------------------------------------------------------------

def _release_gpu_cache() -> None:
    """推論で残った GPU のキャッシュを空ける。全部のモデルを載せたままキャッシュが積み上がると
    16 GB の GPU があふれ，後のモデル (pyannote など) が共有メモリで遅くなる (#672)。"""
    torch = optional_import("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def extract_one(path: Path, config: AudioConfig, modality: AudioModality) -> tuple[dict[str, Any], dict[str, Any]]:
    record = load_audio(path, config)
    if config.mono_for_core:
        x, x_valid_mask = downmix_channels_with_mask(record.signal, record.analysis_valid_mask, config.mono_strategy)
    else:
        x = np.asarray(record.signal[:, 0], dtype=np.float64).copy()
        x_valid_mask = np.asarray(record.analysis_valid_mask[:, 0], dtype=np.float64).copy()
    voice_x = fill_short_invalid_gaps(x, x_valid_mask, record.sample_rate, config.max_interpolation_gap_sec)
    if config.apply_preemphasis and len(voice_x) > 1:
        voice_x = signal.lfilter([1.0, -config.preemphasis_coef], [1.0], zero_fill_invalid(voice_x))

    prefix = modality.name
    features: dict[str, Any] = {
        f"{prefix}__file_name": path.name,
        f"{prefix}__file_path": str(path),
        f"{prefix}__sample_rate_hz": float(record.sample_rate),
        f"{prefix}__original_sample_rate_hz": float(record.original_sample_rate),
        f"{prefix}__channels": float(record.channels),
        f"{prefix}__duration_sec": float(len(x) / record.sample_rate) if record.sample_rate else np.nan,
        f"{prefix}__audio_subtype": record.subtype,
        f"{prefix}__preprocessing__target_sr_hz": float(record.sample_rate),
        f"{prefix}__preprocessing__normalize_peak": float(config.normalize_peak),
        f"{prefix}__preprocessing__preemphasis": float(config.apply_preemphasis),
        f"{prefix}__preprocessing__mono_strategy": config.mono_strategy,
    }
    features.update(provenance_features(prefix, config, record))

    for c in range(record.channels):
        features.update(waveform_quality_features(
            record.native_signal[:, c], record.original_sample_rate,
            f"{prefix}__qc__native__ch{c}", config.clip_threshold,
            config.min_valid_samples, config.min_finite_fraction, record.native_valid_mask[:, c],
        ))
    clip_values = np.asarray([
        features.get(f"{prefix}__qc__native__ch{c}__clipping_rate", np.nan)
        for c in range(record.channels)
    ], dtype=np.float64)
    finite_clips = clip_values[np.isfinite(clip_values)]
    features[f"{prefix}__qc__native__clipping_rate_max_channels"] = float(np.max(finite_clips)) if finite_clips.size else np.nan
    native_mono, native_mono_mask = downmix_channels_with_mask(record.native_signal, record.native_valid_mask, config.mono_strategy)
    features.update(waveform_quality_features(
        native_mono, record.original_sample_rate,
        f"{prefix}__qc__native__mono", config.clip_threshold,
        config.min_valid_samples, config.min_finite_fraction, native_mono_mask,
    ))
    features[f"{prefix}__qc__native__primary"] = "channel_level"
    features[f"{prefix}__qc__native__mono_role"] = "auxiliary_only"

    features.update(waveform_quality_features(
        x, record.sample_rate, f"{prefix}__qc__analysis", config.clip_threshold,
        config.min_valid_samples, config.min_finite_fraction, x_valid_mask,
    ))
    features[f"{prefix}__qc__analysis__valid_fraction_explicit"] = float(np.mean(x_valid_mask)) if x_valid_mask.size else np.nan
    features[f"{prefix}__qc__analysis__short_gap_interpolation_sec"] = float(config.max_interpolation_gap_sec)
    feature_valid = features.get(f"{prefix}__qc__analysis__quality__feature_valid", 0.0) >= 0.5
    features[f"{prefix}__acoustic__feature_valid"] = float(feature_valid)
    features[f"{prefix}__acoustic__skip_reason"] = "" if feature_valid else "insufficient_finite_samples"

    if config.compute_channel_features and record.channels > 1 and feature_valid:
        features.update(channel_features(record, prefix, config))

    if config.native_acoustic_path and record.original_sample_rate != record.sample_rate and feature_valid:
        features[f"{prefix}__native__enabled"] = 1.0
        features.update(native_acoustic_features(native_mono, native_mono_mask, record.original_sample_rate, prefix, config))
    else:
        features[f"{prefix}__native__enabled"] = 0.0

    frames = np.zeros((0, 1), dtype=np.float64)
    frame_valid_fraction = np.array([], dtype=np.float64)
    voice_frames = np.zeros((0, 1), dtype=np.float64)
    frame_rms = np.array([], dtype=np.float64)
    active = np.array([], dtype=bool)
    f0 = np.array([], dtype=np.float64)
    hop = 1

    if feature_valid:
        frame = max(16, int(round(record.sample_rate * config.frame_ms / 1000.0)))
        hop = max(1, int(round(record.sample_rate * config.hop_ms / 1000.0)))
        feature_signal = fill_short_invalid_gaps(x, x_valid_mask, record.sample_rate, config.max_interpolation_gap_sec)
        frames = _frame_signal(zero_fill_invalid(feature_signal), frame, hop)
        voice_frames = _frame_signal(zero_fill_invalid(voice_x), frame, hop)
        mask_frames = _frame_signal(x_valid_mask, frame, hop)
        frame_valid_fraction = np.mean(mask_frames >= 0.999, axis=1) if mask_frames.size else np.array([], dtype=np.float64)
        frame_ok = frame_valid_fraction >= float(config.min_frame_valid_fraction)
        energy_out, frame_rms, active = temporal_energy_features(frames, record.sample_rate, hop, prefix, config)
        if frame_ok.size:
            active = active & frame_ok
            features[f"{prefix}__qc__analysis__frame_valid_fraction_mean"] = float(np.mean(frame_valid_fraction))
            features[f"{prefix}__qc__analysis__frame_valid_ratio_ge_threshold"] = float(np.mean(frame_ok))
        features.update(energy_out)
        spec_out, _ = spectral_features(feature_signal, record.sample_rate, config, prefix, x_valid_mask)
        features.update(spec_out)
        features.update(frame_spectral_features(frames, record.sample_rate, config.n_fft, hop, prefix, frame_ok if frame_ok.size else None))
        mel_out, _ = mel_mfcc_features(voice_x, record.sample_rate, config, prefix, frame_ok if frame_ok.size else None)
        features.update(mel_out)

        if modality.enable_formant:
            features[f"{prefix}__voice__formant_backend"] = "lpc_approx"
            features.update(approximate_formant_features(
                voice_frames, record.sample_rate, hop, prefix,
                config.formant_lpc_order, config.formant_min_hz, config.formant_max_hz,
            ))
        if modality.enable_f0:
            f0_frame = max(32, int(round(record.sample_rate * config.f0_frame_ms / 1000.0)))
            f0_hop = max(1, int(round(record.sample_rate * config.f0_hop_ms / 1000.0)))
            f0_frames = _frame_signal(zero_fill_invalid(voice_x), f0_frame, f0_hop)
            f0_raw, f0_voiced_prob, backend = estimate_f0(
                voice_x, record.sample_rate, f0_frame, f0_hop, len(f0_frames),
                float(modality.f0_min_hz), float(modality.f0_max_hz),
            )
            # Jitter/HNR等の時間特性はF0専用の時間格子上で計算する。
            f0_quality_mask = np.isfinite(f0_raw) & np.isfinite(f0_voiced_prob) & (f0_voiced_prob >= 0.5)
            f0_for_quality = np.where(f0_quality_mask, f0_raw, np.nan)
            features.update(jitter_shimmer_hnr(
                f0_for_quality, f0_frames, record.sample_rate, f0_hop, prefix,
                float(modality.f0_min_hz), float(modality.f0_max_hz), config.compute_cpp,
            ))
            features[f"{prefix}__voice__f0_frame_ms"] = float(config.f0_frame_ms)
            features[f"{prefix}__voice__f0_hop_ms"] = float(config.f0_hop_ms)
            features.update(temporal_summary(f0_voiced_prob, f"{prefix}__voice__f0_voiced_probability", record.sample_rate / max(f0_hop, 1)))
            features[f"{prefix}__voice__f0_valid_ratio"] = float(np.mean(f0_quality_mask)) if f0_quality_mask.size else np.nan
            features[f"{prefix}__voice__f0_voiced_probability_ge_0_5_ratio"] = float(np.mean(f0_voiced_prob >= 0.5)) if np.isfinite(f0_voiced_prob).any() else np.nan

            # long-formへ保存できるよう、主音響フレーム時系列へ最近傍対応する。
            main_times = _frame_times(len(frames), hop, record.sample_rate)
            f0_times = _frame_times(len(f0_raw), f0_hop, record.sample_rate)
            if f0_raw.size and f0_times.size:
                idx = np.searchsorted(f0_times, main_times, side="left")
                idx = np.clip(idx, 0, len(f0_raw) - 1)
                left = np.clip(idx - 1, 0, len(f0_raw) - 1)
                choose_left = np.abs(main_times - f0_times[left]) <= np.abs(main_times - f0_times[idx])
                aligned_f0 = f0_raw[idx].copy()
                aligned_f0[choose_left] = f0_raw[left[choose_left]]
                margin = max(config.f0_frame_ms / 2000.0, 0.0)
                valid_time = (main_times >= f0_times[0] - margin) & (main_times <= f0_times[-1] + margin)
                aligned_f0[~valid_time] = np.nan
            else:
                aligned_f0 = np.full(len(frames), np.nan, dtype=np.float64)
            f0 = aligned_f0
            if f0_raw.size:
                aligned_prob = f0_voiced_prob[np.clip(np.searchsorted(f0_times, main_times, side="left"), 0, len(f0_voiced_prob)-1)]
                f0[aligned_prob < 0.5] = np.nan
            features[f"{prefix}__voice__f0_backend"] = backend
        else:
            features[f"{prefix}__voice__f0_backend"] = "disabled"
            features[f"{prefix}__voice__voiced_frame_ratio"] = np.nan

    # openSMILEはCPU側で処理し、GPUモデルのみ推論ロックを取得する。
    if feature_valid and modality.enable_opensmile:
        features.update(opensmile_features(path, config, prefix))

    if feature_valid and modality.enable_whisper:
        with MODEL_INFERENCE_LOCK:
            _release_gpu_cache()
            features.update(whisper_features(path, config, prefix, record.original_sample_rate))
    if feature_valid and modality.enable_ssl:
        with MODEL_INFERENCE_LOCK:
            _release_gpu_cache()
            features.update(ssl_features(voice_x, record.sample_rate, config.ssl_model, prefix,
                                         config.max_audio_seconds_for_models, config))
    if feature_valid and modality.enable_speaker:
        with MODEL_INFERENCE_LOCK:
            _release_gpu_cache()
            features.update(speaker_features(path, config, prefix, record.original_sample_rate))

    turns = None
    if feature_valid and modality.enable_diarization and config.pyannote_model:
        try:
            with MODEL_INFERENCE_LOCK:
                _release_gpu_cache()
                diar_out, turns = diarization_features(path, config, prefix)
            features.update(diar_out)
            if turns and modality.enable_speaker:
                features.update(diarized_speaker_features(
                    record.native_signal, record.original_sample_rate, turns, config, prefix,
                ))
        except Exception as exc:
            # 設計原則8: diarizationの失敗が他の特徴量や行全体を破壊しないようにする。
            features[f"{prefix}__diarization__status"] = f"error: {type(exc).__name__}: {exc}"

    if feature_valid and modality.enable_emotion:
        with MODEL_INFERENCE_LOCK:
            _release_gpu_cache()
            features.update(classifier_features(
                voice_x, record.sample_rate, config.emotion_model,
                f"{prefix}__emotion", config.emotion_segment_seconds,
                config.max_audio_seconds_for_models, config.event_probability_threshold, config, x_valid_mask,
            ))
    if feature_valid and modality.enable_event:
        with MODEL_INFERENCE_LOCK:
            _release_gpu_cache()
            features.update(classifier_features(
                voice_x, record.sample_rate, config.event_model,
                f"{prefix}__event", config.event_segment_seconds,
                config.max_audio_seconds_for_models, config.event_probability_threshold, config, x_valid_mask,
            ))

    features[f"{prefix}__speech__energy_vad_active_ratio"] = float(np.mean(active)) if active.size else np.nan
    features[f"{prefix}__speech__energy_vad_pause_ratio"] = float(1.0 - np.mean(active)) if active.size else np.nan
    features[f"{prefix}__speech__energy_vad_inactive_ratio"] = float(1.0 - np.mean(active)) if active.size else np.nan

    long_form: dict[str, Any] = {}
    if config.save_long_form and feature_valid and frames.size:
        times = _frame_times(len(frames), hop, record.sample_rate)
        peak = np.max(np.abs(frames), axis=1)
        zcr = np.mean(np.diff(np.signbit(frames), axis=1) != 0, axis=1) if frames.shape[1] >= 2 else np.zeros(len(frames))
        crest = peak / np.maximum(frame_rms, EPS)
        long_nfft = max(config.n_fft, frames.shape[1])
        spectrum = np.abs(np.fft.rfft(frames * np.hanning(frames.shape[1])[None, :], n=long_nfft, axis=1)) ** 2
        freq = np.fft.rfftfreq(long_nfft, 1.0 / record.sample_rate)
        p_sum = np.sum(spectrum, axis=1) + EPS
        centroid = np.sum(spectrum * freq[None, :], axis=1) / p_sum
        bandwidth = np.sqrt(np.sum(spectrum * (freq[None, :] - centroid[:, None]) ** 2, axis=1) / p_sum)
        long_form = {
            "time_sec": times.astype(float), "rms": frame_rms.astype(float),
            "peak": peak.astype(float), "zcr": zcr.astype(float), "crest": crest.astype(float),
            "rms_dbfs": safe_db(frame_rms).astype(float),
            "spectral_centroid_hz": centroid.astype(float),
            "spectral_bandwidth_hz": bandwidth.astype(float),
            "active": active.astype(bool),
            "f0_hz": np.asarray([f0[i] if i < len(f0) else np.nan for i in range(len(frames))]),
        }
    return features, long_form


# ---------------------------------------------------------------------------
# 24コアCPUを利用したファイル並列処理
# ---------------------------------------------------------------------------

def _process_one_file_task(path: Path, config: AudioConfig, modality: AudioModality) -> tuple[str, str, dict[str, Any], str | None]:
    label = sanitize_name(path.stem.replace("mic_", ""))
    try:
        feats, _ = extract_one(path, config, modality)
        return str(path), label, feats, None
    except Exception as exc:
        return str(path), label, {}, f"{path.name}: {type(exc).__name__}: {exc}"


def process_files_parallel(paths: list[Path], config: AudioConfig, modality: AudioModality, workers: int) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if not paths:
        return [], []
    max_workers = max(1, min(int(workers), len(paths), modality.cpu_workers))
    results = []
    if max_workers == 1:
        results = [_process_one_file_task(p, config, modality) for p in paths]
    else:
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=f"{modality.name}_cpu") as executor:
            futures = [executor.submit(_process_one_file_task, p, config, modality) for p in paths]
            for future in as_completed(futures):
                results.append(future.result())
    good: dict[str, tuple[str, dict[str, Any]]] = {}
    errors: list[str] = []
    for path_key, label, feats, error in results:
        if error:
            errors.append(error)
        else:
            good[path_key] = (label, feats)
    ordered = []
    for path in paths:
        item = good.get(str(path))
        if item is not None:
            ordered.append(item)
    return ordered, errors


# ---------------------------------------------------------------------------
# 自己テスト
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    rng = np.random.default_rng(42)
    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    x = 0.2 * np.sin(2 * np.pi * 440 * t) + 0.01 * rng.normal(size=sr)
    assert np.isfinite(safe_stat_dict(x, "x")["x__mean"])
    assert len(_frame_signal(x, 400, 160)) > 0
    f, p = welch_psd(x, sr, 1024)
    assert f.size == p.size and f.size > 0
    sp, _ = spectral_features(x, sr, AudioConfig(), "audio")
    assert "audio__spectral__centroid_hz" in sp
    mel, _ = mel_mfcc_features(x, sr, AudioConfig(), "audio")
    assert "audio__mfcc__00__mean" in mel
    q = waveform_quality_features(np.array([np.nan, np.nan]), sr, "q", min_valid_samples=1, min_finite_fraction=0.1)
    assert q["q__quality__feature_valid"] == 0.0
    test = x.copy()
    test[100] = np.nan
    rs, mask = resample_audio(test[:, None], sr, 8000)
    assert rs.shape[0] > 0 and mask.shape == rs.shape
    assert np.isfinite(rs).any() and np.isnan(rs).any()
    assert sanitize_name("abc-01") == "abc_01"
    cfg = build_config(argparse.Namespace(
        target_sr=16000, frame_ms=25.0, hop_ms=10.0, n_fft=1024, n_mels=64, n_mfcc=13,
        mono_strategy="mean", whisper_model=None, ssl_model=None, speaker_model=None, emotion_model=None,
        event_model=None, pyannote_model=None, hf_token=None, f0_min_hz=None, f0_max_hz=None, f0_frame_ms=80.0, f0_hop_ms=10.0,
        max_audio_seconds_for_models=None, emotion_segment_seconds=5.0, event_segment_seconds=10.24, event_prob_threshold=0.5,
        save_long_form=False, no_cpp=False, no_native_acoustic=False, device="cpu", no_fp16=True, gpu_batch_size=1, workers=1,
        max_interpolation_gap_sec=0.05, min_model_chunk_valid_fraction=0.8, min_frame_valid_fraction=0.8, hash_inputs=False, save_parquet=False
    ), SELF_TEST_MODALITY
    )
    assert cfg.f0_frame_ms == 80.0
    assert cfg.emotion_segment_seconds == 5.0
    assert cfg.event_segment_seconds == 10.24
    print("SELF-TEST PASSED")


# ---------------------------------------------------------------------------
# セッション / フォルダ / 単一ファイル処理
# ---------------------------------------------------------------------------

def _find_modality_files(phase_dir: Path, modality: AudioModality) -> list[Path]:
    """phase直下のWAVからモダリティ対象だけを抽出する。

    - 大文字小文字の違い（GoPro/gopro等）を吸収するため fnmatch で大小無視照合する。
    - ``output/`` サブフォルダや ``*_whisper_emb.wav`` / ``*_whisper_mel.wav`` 等の
      派生成果物は入力として拾わない（0件誤検出・二重計上の防止）。
    """
    import fnmatch

    if not phase_dir.is_dir():
        return []
    exclude_markers = ("_whisper_emb", "_whisper_mel", "shure_feature")
    found: dict[str, Path] = {}
    for path in sorted(phase_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".wav":
            continue
        name = path.name
        lowered = name.lower()
        if any(marker in lowered for marker in exclude_markers):
            continue
        matched = any(
            fnmatch.fnmatchcase(lowered, pattern.lower())
            for pattern in modality.patterns
        )
        if matched:
            found.setdefault(lowered, path)
    return [found[key] for key in sorted(found)]


# Excel 1シートあたりの列数には16,384列という上限がある。
# 余裕を確保するため、実際の書き込み上限は16,000列とする。
EXCEL_MAX_COLUMNS = 16384
EXCEL_SAFE_COLUMNS = 16000


def _excel_sheet_name(base: str, part: int | None = None) -> str:
    """Excelの31文字制限を守ったシート名を作る。"""
    clean = str(base).replace("/", "_").replace("\\", "_").strip() or "features"
    if part is None:
        return clean[:31]
    suffix = f"_{part:02d}"
    return f"{clean[:31 - len(suffix)]}{suffix}"


def _style_excel_worksheet(ws: Any) -> None:
    """freeze_panes / autofilter を openpyxl 側で付与する。

    pandas の ``DataFrame.to_excel()`` には ``autofilter`` 引数が存在しない
    バージョンがあるため、書式は writer.book 経由で付ける。書式失敗は
    データ書き込みを壊さないよう握りつぶす。
    """
    try:
        ws.freeze_panes = "A2"
    except Exception:
        pass
    try:
        # 1行1列だけの場合はフィルタ不要。dimensions が不正でも落とさない。
        if getattr(ws, "max_row", 0) and getattr(ws, "max_column", 0):
            if ws.max_row > 1 and ws.max_column >= 1:
                ws.auto_filter.ref = ws.dimensions
    except Exception:
        pass


def _write_dataframe_sheets(
    writer: Any,
    df: pd.DataFrame,
    sheet_name: str,
    fixed_columns: Sequence[str] | None = None,
) -> int:
    """既に開いているExcelWriterへDataFrameを安全に書き込む。"""
    # 空DataFrameでも「At least one sheet must be visible」を避けるため、
    # 最低1シート・最低1列を保証する。
    if len(df.columns) == 0:
        placeholder = pd.DataFrame([{"note": "no columns"}])
        name = _excel_sheet_name(sheet_name)
        placeholder.to_excel(
            writer,
            sheet_name=name,
            index=False,
        )
        _style_excel_worksheet(writer.book[name])
        return 1
    if len(df.columns) <= EXCEL_SAFE_COLUMNS:
        name = _excel_sheet_name(sheet_name)
        df.to_excel(
            writer,
            sheet_name=name,
            index=False,
        )
        _style_excel_worksheet(writer.book[name])
        return 1

    requested_fixed = [c for c in (fixed_columns or ()) if c in df.columns]
    feature_columns = [c for c in df.columns if c not in requested_fixed]
    capacity = EXCEL_SAFE_COLUMNS - len(requested_fixed)
    if capacity <= 0:
        raise ValueError(
            f"固定列数({len(requested_fixed)})がExcel安全上限({EXCEL_SAFE_COLUMNS})以上です。"
        )

    sheet_count = 0
    for start in range(0, len(feature_columns), capacity):
        cols = requested_fixed + feature_columns[start:start + capacity]
        chunk = df.loc[:, cols]
        sheet_count += 1
        name = _excel_sheet_name(sheet_name, sheet_count)
        chunk.to_excel(
            writer,
            sheet_name=name,
            index=False,
        )
        _style_excel_worksheet(writer.book[name])
    if sheet_count == 0:
        # 特徴量0列でも空Workbookを作らない。識別列だけは残す。
        fallback_cols = requested_fixed if requested_fixed else ["note"]
        fallback = (
            df.loc[:, fallback_cols]
            if requested_fixed
            else pd.DataFrame([{"note": "no feature columns"}])
        )
        name = _excel_sheet_name(sheet_name, 1)
        fallback.to_excel(writer, sheet_name=name, index=False)
        _style_excel_worksheet(writer.book[name])
        return 1
    return sheet_count


def write_dataframe_excel(
    df: pd.DataFrame,
    path: Path,
    sheet_name: str = "features",
    fixed_columns: Sequence[str] | None = None,
) -> None:
    """DataFrameをExcelへ安全に保存する。\n\n    Excelの1シートあたり16,384列制限を超える場合は複数シートへ分割する。\n    fixed_columnsで指定した識別列は各シートへ再掲する。\n    一時ファイルへ完全に書き込んだ後で本番ファイルへ置換するため、\n    書き込み失敗時に空のWorkbookを残さない。\n    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.stem + ".tmp.xlsx")
    try:
        with pd.ExcelWriter(temp_path, engine="openpyxl") as writer:
            sheet_count = _write_dataframe_sheets(
                writer, df, sheet_name, fixed_columns=fixed_columns
            )
        os.replace(temp_path, path)
    except Exception:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass
        raise

    if sheet_count > 1:
        print(
            f"[Excel] {path.name}: {len(df.columns):,}列を "
            f"{sheet_count}シートへ分割して保存しました。"
        )



def write_reproducibility_manifest(
    output_path: Path,
    config: AudioConfig,
    modality: AudioModality,
    df: pd.DataFrame,
    extra: dict[str, Any] | None = None,
) -> Path:
    """抽出条件・列スキーマ・コードhashをJSONへ固定保存する。"""
    manifest = {
        "schema_version": "cronos-audio-v3",
        "modality": modality.name,
        "output_file": str(output_path),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "config": _jsonable(redacted_config_dict(config)),
        "config_sha256": config_fingerprint(config),
        "extractor_code_sha256": _extractor_code_hash(),
    }
    if extra:
        manifest.update(_jsonable(extra))
    manifest_path = Path(output_path).with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path

def process_session(root: Path, session_excel: Path, output_dir: Path, config: AudioConfig, modality: AudioModality, workers: int) -> pd.DataFrame:
    # 環境変数・候補の表記ゆれ（C:/ vs /mnt/c/）を吸収して実在パスへ読み替える。
    root = _first_existing([Path(root)]) or Path(root)
    session_excel = _first_existing([Path(session_excel)]) or Path(session_excel)
    if not root.is_dir():
        raise FileNotFoundError(
            f"CRONOS_SESSION が存在しない: {root}。"
            f"候補={', '.join(str(p) for p in ROOT_CANDIDATES)}"
        )
    if not Path(session_excel).is_file():
        raise FileNotFoundError(
            f"SESSION.xlsx が存在しない: {session_excel}。"
            f"候補={', '.join(str(p) for p in SESSION_CANDIDATES)}"
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{modality.name}] root={root} excel={session_excel} output={output_dir}")
    print(f"[{modality.name}] patterns={list(modality.patterns)}")
    result_map, raw_map = load_results(Path(session_excel))
    sessions = [p for p in sorted(root.glob("S*")) if p.is_dir()]
    if not sessions:
        raise FileNotFoundError(
            f"{root} 直下に S* セッションが0件。root指定ミス（WSLでは /mnt/c/... が必要）を確認すること。"
        )

    # 24コアを活かすため、phase単位ではなくセッション全体のWAVを一括でworkerへ投入する。
    jobs: list[tuple[str, str, Path]] = []
    phase_files: dict[tuple[str, str], list[Path]] = {}
    for session_dir in sessions:
        for phase in PHASES:
            key = (session_dir.name, phase)
            paths = _find_modality_files(session_dir / phase, modality)
            phase_files[key] = paths
            for path in paths:
                jobs.append((session_dir.name, phase, path))

    results_by_phase: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
    errors_by_phase: dict[tuple[str, str], list[str]] = {}

    from concurrent.futures import ThreadPoolExecutor, as_completed
    if jobs:
        max_workers = max(1, min(int(workers), len(jobs), modality.cpu_workers))
        if max_workers == 1:
            completed = [_process_one_file_task(path, config, modality) for _, _, path in jobs]
            job_iter = zip(jobs, completed)
            for (session, phase, path), (path_key, label, feats, error) in job_iter:
                key = (session, phase)
                if error:
                    errors_by_phase.setdefault(key, []).append(error)
                else:
                    results_by_phase.setdefault(key, []).append((label, feats))
        else:
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=f"{modality.name}_cpu") as executor:
                future_to_job = {
                    executor.submit(_process_one_file_task, path, config, modality): (session, phase, path)
                    for session, phase, path in jobs
                }
                for future in as_completed(future_to_job):
                    session, phase, path = future_to_job[future]
                    key = (session, phase)
                    try:
                        path_key, label, feats, error = future.result()
                    except Exception as exc:
                        errors_by_phase.setdefault(key, []).append(
                            f"{path.name}: {type(exc).__name__}: {exc}"
                        )
                        continue
                    if error:
                        errors_by_phase.setdefault(key, []).append(error)
                    else:
                        results_by_phase.setdefault(key, []).append((label, feats))

    rows: list[dict[str, Any]] = []
    for session_dir in sessions:
        for phase in PHASES:
            key = (session_dir.name, phase)
            paths = phase_files[key]
            items = results_by_phase.get(key, [])
            errors = errors_by_phase.get(key, [])
            # 並列実行で順序が変わってもsource単位の列順を安定させる。
            items.sort(key=lambda item: item[0])
            valid_flags = [
                float(feats.get(f"{modality.name}__acoustic__feature_valid", 0.0))
                for _, feats in items
            ]
            any_low_quality = bool(items) and (not any(v >= 0.5 for v in valid_flags))
            row: dict[str, Any] = {
                "session": session_dir.name,
                "phase": phase,
                "result": result_map.get(key, np.nan),
                "result_raw": raw_map.get(key, np.nan),
                "modality": modality.name,
                "source_file": ";".join(p.name for p in paths),
                "source_file_count": len(paths),
                "status": "missing" if not paths else ("success_low_quality" if any_low_quality else "success"),
            }
            if items:
                row.update(aggregate_files(items, modality.name))
            if errors:
                row["status"] = "partial_error" if items else "error"
                row["error"] = " | ".join(errors)[:5000]
            rows.append(row)
            print(f"[{modality.name}] {session_dir.name} | {phase} | files={len(paths)} | completed={len(items)}")

    df = pd.DataFrame(rows)
    out = output_dir / modality.output_xlsx_name
    df = drop_time_features(df)
    # Excel失敗時に数時間のGPU推論を失わないよう、常に先にparquetを保存する。
    parquet_path = out.with_suffix(".parquet")
    parquet_saved = False
    try:
        df.to_parquet(parquet_path, index=False)
        print(f"[{modality.name}] parquet={parquet_path}")
        parquet_saved = True
    except Exception as exc:
        print(f"[{modality.name}] parquet skipped: {type(exc).__name__}: {exc}")
    try:
        write_dataframe_excel(
            df,
            out,
            modality.name,
            fixed_columns=("session", "phase", "result", "result_raw", "modality", "source_file", "source_file_count", "status", "error"),
        )
    except Exception as exc:
        # Excel失敗時もparquetが残っていれば再集計なしで復旧できる。
        print(f"[{modality.name}] excel failed: {type(exc).__name__}: {exc} (parquet_saved={parquet_saved})")
        raise
    manifest = write_reproducibility_manifest(out, config, modality, df, {"session_root": str(root), "session_excel": str(session_excel)})
    print(f"[{modality.name}] rows={len(df):,}, columns={len(df.columns):,}, output={out}, manifest={manifest}")
    if "status" in df.columns:
        print(df["status"].value_counts(dropna=False).to_string())
    return df


def process_folder(folder: Path, output_path: Path, config: AudioConfig, modality: AudioModality, workers: int, pattern: str = "*.wav") -> pd.DataFrame:
    paths = sorted(Path(folder).glob(pattern))
    items, errors = process_files_parallel(paths, config, modality, workers)
    rows = [feats for _, feats in items]
    rows.extend({f"{modality.name}__file_name": e.split(":", 1)[0], "status": "error", "error": e} for e in errors)
    df = pd.DataFrame(rows)
    write_dataframe_excel(df, Path(output_path), modality.name)
    if config.save_parquet:
        parquet_path = Path(output_path).with_suffix(".parquet")
        try:
            df.to_parquet(parquet_path, index=False)
        except Exception as exc:
            print(f"[{modality.name}] parquet skipped: {type(exc).__name__}: {exc}")
    write_reproducibility_manifest(Path(output_path), config, modality, df, {"input_folder": str(folder)})
    print(f"rows={len(df):,}, columns={len(df.columns):,}, output={output_path}")
    return df


def process_file(path: Path, output_path: Path, config: AudioConfig, modality: AudioModality) -> pd.DataFrame:
    feats, long_form = extract_one(Path(path), config, modality)
    df = pd.DataFrame([feats])
    write_dataframe_excel(df, Path(output_path), modality.name)
    if long_form and config.save_long_form:
        long_path = Path(output_path).with_name(Path(output_path).stem + "_long_form.xlsx")
        pd.DataFrame(long_form).to_excel(long_path, index=False, sheet_name="long_form")
    if config.save_parquet:
        parquet_path = Path(output_path).with_suffix(".parquet")
        try:
            df.to_parquet(parquet_path, index=False)
        except Exception as exc:
            print(f"[{modality.name}] parquet skipped: {type(exc).__name__}: {exc}")
    write_reproducibility_manifest(Path(output_path), config, modality, df, {"input_file": str(path)})
    print(f"rows=1, columns={len(df.columns):,}, output={output_path}")
    return df


def validate_config(config: AudioConfig, modality: AudioModality) -> AudioConfig:
    if config.target_sr is not None and int(config.target_sr) <= 0:
        raise ValueError("target_sr must be positive or None")
    if config.frame_ms <= 0 or config.hop_ms <= 0 or config.hop_ms > config.frame_ms:
        raise ValueError("Require 0 < hop_ms <= frame_ms")
    if config.n_fft < 16 or config.n_mels < 4 or config.n_mfcc < 1:
        raise ValueError("Invalid FFT/Mel/MFCC configuration")
    if not (0.0 < config.min_finite_fraction <= 1.0):
        raise ValueError("min_finite_fraction must be in (0, 1]")
    if not (0.0 < config.min_frame_valid_fraction <= 1.0):
        raise ValueError("min_frame_valid_fraction must be in (0, 1]")
    if config.max_interpolation_gap_sec < 0:
        raise ValueError("max_interpolation_gap_sec must be >= 0")
    if not (0.0 < config.min_model_chunk_valid_fraction <= 1.0):
        raise ValueError("min_model_chunk_valid_fraction must be in (0, 1]")
    if config.emotion_segment_seconds <= 0 or config.event_segment_seconds <= 0:
        raise ValueError("Classifier segment lengths must be positive")
    if config.f0_min_hz <= 0 or config.f0_max_hz <= config.f0_min_hz:
        raise ValueError("Invalid F0 range")
    if config.f0_frame_ms <= 0 or config.f0_hop_ms <= 0 or config.f0_hop_ms > config.f0_frame_ms:
        raise ValueError("Require 0 < f0_hop_ms <= f0_frame_ms")
    if config.gpu_batch_size < 1 or config.runtime_cpu_workers < 1:
        raise ValueError("gpu_batch_size and runtime_cpu_workers must be >= 1")
    if config.model_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("model_device must be auto/cpu/cuda")
    missing_models = [
        required
        for feature, attr, required in (
            ("whisper", "whisper_model", "WHISPER_MODEL"),
            ("ssl", "ssl_model", "SSL_MODEL"),
            ("speaker", "speaker_model", "SPEAKER_MODEL"),
            ("emotion", "emotion_model", "EMOTION_MODEL"),
            ("event", "event_model", "EVENT_MODEL"),
            ("diarization", "pyannote_model", "PYANNOTE_MODEL"),
        )
        if getattr(modality, f"enable_{feature}") and not getattr(config, attr)
    ]
    if missing_models:
        raise RuntimeError(
            f"[{modality.name}] 有効なfeatureの対応モデルが未設定: {', '.join(sorted(missing_models))}"
            "（環境変数またはCLI引数で指定してください）"
        )
    if modality.enable_opensmile and optional_import("opensmile") is None:
        raise RuntimeError(f"[{modality.name}] opensmile featureが有効だが opensmile が未インストール")
    return config


def build_config(args: argparse.Namespace, modality: AudioModality) -> AudioConfig:
    config = AudioConfig(
        target_sr=args.target_sr,
        preserve_native_sr=(args.target_sr is None),
        frame_ms=args.frame_ms,
        hop_ms=args.hop_ms,
        n_fft=args.n_fft,
        n_mels=args.n_mels,
        n_mfcc=args.n_mfcc,
        mono_strategy=args.mono_strategy,
        whisper_model=resolve_model("WHISPER_MODEL", args.whisper_model),
        ssl_model=resolve_model("SSL_MODEL", args.ssl_model),
        speaker_model=resolve_model("SPEAKER_MODEL", args.speaker_model),
        emotion_model=resolve_model("EMOTION_MODEL", args.emotion_model),
        event_model=resolve_model("EVENT_MODEL", args.event_model),
        pyannote_model=resolve_model("PYANNOTE_MODEL", args.pyannote_model),
        hf_token=args.hf_token or os.environ.get("HF_TOKEN"),
        f0_min_hz=(float(args.f0_min_hz) if args.f0_min_hz is not None else float(modality.f0_min_hz)),
        f0_max_hz=(float(args.f0_max_hz) if args.f0_max_hz is not None else float(modality.f0_max_hz)),
        f0_frame_ms=max(2.0, float(args.f0_frame_ms)),
        f0_hop_ms=max(1.0, float(args.f0_hop_ms)),
        max_audio_seconds_for_models=args.max_audio_seconds_for_models,
        emotion_segment_seconds=args.emotion_segment_seconds,
        event_segment_seconds=args.event_segment_seconds,
        event_probability_threshold=args.event_prob_threshold,
        save_long_form=args.save_long_form,
        compute_multimic_features=False,
        compute_cpp=not args.no_cpp,
        native_acoustic_path=not args.no_native_acoustic,
        max_interpolation_gap_sec=max(0.0, float(args.max_interpolation_gap_sec)),
        min_model_chunk_valid_fraction=min(1.0, max(0.01, float(args.min_model_chunk_valid_fraction))),
        min_frame_valid_fraction=min(1.0, max(0.01, float(args.min_frame_valid_fraction))),
        hash_inputs=args.hash_inputs,
        save_parquet=args.save_parquet,
        model_device=args.device,
        use_fp16_on_cuda=not args.no_fp16,
        gpu_batch_size=max(1, int(args.gpu_batch_size)),
        runtime_cpu_workers=max(1, int(args.workers)),
    )
    return validate_config(config, modality)


def main(modality: AudioModality) -> None:
    parser = argparse.ArgumentParser(description=f"CRONOS {modality.name} WAV特徴量抽出器")
    parser.add_argument("--mode", choices=("file", "folder", "session", "self-test"), default="session")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--session-excel", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--target-sr", type=int, default=None, help="解析用SR。省略時はWAVファイルのnative SRを使用する。")
    parser.add_argument("--mono-strategy", choices=("mean", "channel0", "max_rms"), default="mean")
    parser.add_argument("--frame-ms", type=float, default=25.0)
    parser.add_argument("--hop-ms", type=float, default=10.0)
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--n-mfcc", type=int, default=13)
    parser.add_argument("--f0-frame-ms", type=float, default=80.0, help="F0推定専用窓長ms。低いF0では長めにする。")
    parser.add_argument("--f0-min-hz", type=float, default=None, help="F0推定下限Hz。省略時はmodality既定値を使用する。")
    parser.add_argument("--f0-max-hz", type=float, default=None, help="F0推定上限Hz。省略時はmodality既定値を使用する。")
    parser.add_argument("--f0-hop-ms", type=float, default=10.0, help="F0推定専用hop長ms。")
    parser.add_argument("--max-audio-seconds-for-models", type=float, default=None)
    parser.add_argument("--emotion-segment-seconds", type=float, default=5.0,
                        help="感情分類の区間長 [秒]。既定は5秒。")
    parser.add_argument("--event-segment-seconds", type=float, default=10.24,
                        help="音イベント分類（AST）の区間長 [秒]。既定はAST公開実装の入力長10.24秒。")
    parser.add_argument("--whisper-model", default=None)
    parser.add_argument("--ssl-model", default=None)
    parser.add_argument("--speaker-model", default=None)
    parser.add_argument("--emotion-model", default=None)
    parser.add_argument("--event-model", default=None)
    parser.add_argument("--pyannote-model", default=None)
    parser.add_argument("--hf-token", default=None, help="省略時は環境変数HF_TOKENを使用する。")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=modality.cpu_workers, help="CPU並列数。既定値はmodality.cpu_workers。")
    parser.add_argument("--torch-threads", type=int, default=None,
                        help="torch のスレッド数。省略時はコア数。複数のマイクを同時に動かすときはコア数 ÷ 本数にする。"
                             "--device cuda のときは 1 に固定され効かない (#681)")
    parser.add_argument("--gpu-batch-size", type=int, default=modality.gpu_batch_size, help="GPU推論バッチサイズ。")
    parser.add_argument("--no-fp16", action="store_true", help="CUDA上のFP16推論を無効にする。")
    parser.add_argument("--save-long-form", action="store_true")
    parser.add_argument("--event-prob-threshold", type=float, default=0.5)
    parser.add_argument("--no-native-acoustic", action="store_true")
    parser.add_argument("--no-cpp", action="store_true")
    parser.add_argument("--max-interpolation-gap-sec", type=float, default=0.05, help="短い欠損のみ線形補間する最大長")
    parser.add_argument("--min-model-chunk-valid-fraction", type=float, default=0.80, help="モデル入力chunkの最小valid率")
    parser.add_argument("--min-frame-valid-fraction", type=float, default=0.80)
    parser.add_argument("--hash-inputs", action="store_true", help="入力WAVのSHA-256をprovenanceへ記録")
    parser.add_argument("--save-parquet", action="store_true", help="Excelに加えてParquetも保存")
    args = parser.parse_args()

    if args.mode == "self-test":
        run_self_test()
        return

    # OMP_NUM_THREADS=1 のままだと torch も 1 スレッドになり，pyannote の CPU の処理が 1 本あたり数百秒かかる．
    # torch の推論は MODEL_INFERENCE_LOCK で 1 つずつしか走らないので，torch だけコア数のスレッドを使う (#672)
    torch = optional_import("torch")
    if torch is not None:
        torch.set_num_threads(args.torch_threads or os.cpu_count() or 1)
    config = build_config(args, modality)
    if config.model_device == "cuda":
        torch = optional_import("torch")
        if torch is None or not bool(torch.cuda.is_available()):
            raise RuntimeError("--device cuda was requested but CUDA is unavailable")
        try:
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    if args.mode == "file":
        if not args.input:
            parser.error("--inputは必須である。")
        output = args.output or (detect_output_dir() / f"{args.input.stem}_{modality.name}_features.xlsx")
        process_file(args.input, output, config, modality)
    elif args.mode == "folder":
        if not args.input:
            parser.error("--inputは必須である。")
        output = args.output or (detect_output_dir() / f"{modality.name}_features.xlsx")
        process_folder(args.input, output, config, modality, args.workers)
    else:
        root = args.root or detect_root()
        excel = args.session_excel or detect_session_excel()
        output_dir = args.output_dir or detect_output_dir()
        process_session(root, excel, output_dir, config, modality, args.workers)


if __name__ == "__main__":
    main(SELF_TEST_MODALITY)
