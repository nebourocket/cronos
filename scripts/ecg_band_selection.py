"""
犬心電図 (dog_heart.edf) の波形帯域 (ECG_CLEAN_LOW_HZ / ECG_CLEAN_HIGH_HZ) を計算で選ぶ。

比べる指標 (帯域ごと・録画ごと):
  - n_peaks / hr_med: R 波の数と心拍数の中央値 (現行の検出器をそのまま使う)
  - local_out: 隣接 5 拍の中央値から ±20 % 外れる RR の割合 (取り違え・検出ミスの目安)
  - range_out: 0.15〜2.00 s の外にある RR の割合
  - snr_db: R 波の振幅 / 基線ノイズ (R 波から ±0.3 s の外の録画の頑健な標準偏差) [dB]
            R 波の位置は帯域に依存しない 5〜35 Hz で決めた基準を使う
  - fid_corr: 帯域の波形と参照波形 (0.05〜124 Hz, ほぼ生波形) の拍ごとの相関の中央値。
            R 波の前後 [-0.10, +0.35] s。低すぎる・狭すぎる帯域で T 波・ST が歪むと下がる
  - 生波形の PSD 比: 0.5 Hz 未満・40 Hz 以上・50/60 Hz 付近の電力割合 (何を削る帯域か)

使い方:
  python3 scripts/ecg_band_selection.py [--data-root /mnt/c/cronos_data_edit/CRONOS_SESSION]
出力:
  data/output/ecg_band_selection/ecg_band_per_file.csv   (録画 × 帯域)
  data/output/ecg_band_selection/ecg_band_summary.csv    (帯域ごとの録画中央値)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import feature_extractor_edf as edf  # noqa: E402

DEFAULT_ROOT = Path("/mnt/c/cronos_data_edit/CRONOS_SESSION")
OUT_DIR = SCRIPT_DIR.parent / "data" / "output" / "ecg_band_selection"

# 歪みを測る窓 (R 波の前後, 秒)
FID_PRE_SEC = 0.10
FID_POST_SEC = 0.35

# R 波の振幅を測る窓 (基準 R 波の前後, 秒) と、基線ノイズを測るために除く範囲 (秒)
AMP_WIN_SEC = 0.08
NOISE_EXCL_SEC = 0.30

LOW_CANDIDATES = [0.05, 0.1, 0.3, 0.5, 1.0, 2.0]
HIGH_CANDIDATES = [20.0, 30.0, 40.0, 60.0, 124.0]  # 124 Hz は実質ローパスなし (fs=250 のナイキスト 125 Hz 手前)


def load_ecg(path: Path) -> tuple[np.ndarray, float]:
    d = edf.load_edf_file(path)
    x = np.asarray(d["signals"]["ECG"], dtype=np.float64)
    fs = float(d["sample_rates"]["ECG"])
    return x, fs


def clean_band(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    return edf.butter_filter(x, fs, lo, min(hi, fs / 2 - 0.5))


def rr_stats(r_peaks: np.ndarray, fs: float) -> dict:
    nan = float("nan")
    if len(r_peaks) < 6:
        return {"n_peaks": len(r_peaks), "hr_med": nan, "local_out": nan, "range_out": nan}
    rr = np.diff(r_peaks) / fs
    local_med = median_filter(rr, size=5, mode="nearest")
    local_out = float(np.mean(np.abs(rr - local_med) / local_med > 0.20))
    range_out = float(np.mean((rr < edf.DOG_MIN_RR_SEC) | (rr > edf.DOG_MAX_RR_SEC)))
    rr_ok = rr[(rr >= edf.DOG_MIN_RR_SEC) & (rr <= edf.DOG_MAX_RR_SEC)]
    hr_med = float(np.median(60.0 / rr_ok)) if len(rr_ok) else nan
    return {
        "n_peaks": len(r_peaks),
        "hr_med": hr_med,
        "local_out": local_out,
        "range_out": range_out,
    }


def snr_db(sig: np.ndarray, ref_peaks: np.ndarray, fs: float) -> float:
    """R 波振幅 (基準 R 波の前後 AMP_WIN_SEC の |sig| の最大値の中央値) と基線ノイズの比 [dB]。"""
    amp_w = int(AMP_WIN_SEC * fs)
    amps = []
    keep = np.zeros(len(sig), dtype=bool)
    excl = int(NOISE_EXCL_SEC * fs)
    for p in ref_peaks:
        a, b = max(0, p - amp_w), min(len(sig), p + amp_w + 1)
        if b > a:
            amps.append(np.max(np.abs(sig[a:b])))
        keep[max(0, p - excl) : min(len(sig), p + excl + 1)] = True
    noise_samples = sig[~keep]
    if len(amps) < 6 or len(noise_samples) < 100:
        return float("nan")
    med = np.median(noise_samples)
    noise = 1.4826 * np.median(np.abs(noise_samples - med))
    return float(20.0 * np.log10(np.median(amps) / noise)) if noise > 0 else float("nan")


def fidelity_corr(sig: np.ndarray, ref: np.ndarray, ref_peaks: np.ndarray, fs: float) -> float:
    pre = int(FID_PRE_SEC * fs)
    post = int(FID_POST_SEC * fs)
    cs = []
    for p in ref_peaks:
        if p - pre < 0 or p + post > len(sig):
            continue
        a, b = sig[p - pre : p + post], ref[p - pre : p + post]
        if a.std() > 0 and b.std() > 0:
            cs.append(np.corrcoef(a, b)[0, 1])
    return float(np.median(cs)) if len(cs) >= 6 else float("nan")


def psd_shares(x: np.ndarray, fs: float) -> dict:
    """生波形の電力割合 (0 Hz を除く全帯域に対する比)。"""
    nper = min(2048, len(x))
    f, pxx = signal.welch(x, fs=fs, nperseg=nper)
    total = np.sum(pxx[f > 0])

    def share(lo: float, hi: float) -> float:
        m = (f >= lo) & (f < hi)
        return float(np.sum(pxx[m]) / total) if total > 0 else float("nan")

    return {
        "psd_below_0p5": share(0.0, 0.5),
        "psd_0p5_to_40": share(0.5, 40.0),
        "psd_above_40": share(40.0, fs / 2 + 1e-9),
        "psd_mains_50": share(49.0, 51.0),
        "psd_mains_60": share(59.0, 61.0),
    }


def find_files(root: Path) -> list[Path]:
    return sorted(root.glob("S*/PHASE*/dog_heart.edf"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    files = find_files(args.data_root)
    if not files:
        raise SystemExit(f"dog_heart.edf が見つからない: {args.data_root}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    default_lo, default_hi = edf.ECG_CLEAN_LOW_HZ, edf.ECG_CLEAN_HIGH_HZ
    bands = [(lo, hi) for lo in LOW_CANDIDATES for hi in HIGH_CANDIDATES]
    assert (default_lo, default_hi) in bands, "現行の帯域が候補に無い"

    rows: list[dict] = []
    for i, path in enumerate(files, 1):
        x, fs = load_ecg(path)
        _, qrs = edf.preprocess_ecg(x, fs)  # 検出用の 5〜35 Hz (帯域に依存しない)
        ref_peaks = edf.detect_r_peaks(qrs, qrs, fs)  # 基準 R 波
        ref = clean_band(x, fs, 0.05, 124.0)  # 歪みの参照 (ほぼ生波形)
        psd = psd_shares(x, fs)
        for lo, hi in bands:
            clean = clean_band(x, fs, lo, hi)
            r = edf.detect_r_peaks(clean, qrs, fs)
            rows.append({
                "file": f"{path.parent.parent.name}/{path.parent.name}",
                "fs": fs,
                "low_hz": lo,
                "high_hz": hi,
                "is_default": int((lo, hi) == (default_lo, default_hi)),
                **rr_stats(r, fs),
                "snr_db": snr_db(clean, ref_peaks, fs),
                "fid_corr": fidelity_corr(clean, ref, ref_peaks, fs),
                **psd,
            })
        if i % 20 == 0:
            print(f"  {i}/{len(files)} 録画", flush=True)

    with (OUT_DIR / "ecg_band_per_file.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for lo, hi in bands:
        sub = [r for r in rows if r["low_hz"] == lo and r["high_hz"] == hi]
        s = {
            "band": f"{lo:g}-{hi:g}",
            "low_hz": lo,
            "high_hz": hi,
            "is_default": int((lo, hi) == (default_lo, default_hi)),
            "n_files": len(sub),
        }
        for k in ["n_peaks", "hr_med", "local_out", "range_out", "snr_db", "fid_corr"]:
            s[k] = float(np.nanmedian([r[k] for r in sub]))
        s["files_with_range_out"] = sum(1 for r in sub if r["range_out"] > 0)
        summary.append(s)
    with (OUT_DIR / "ecg_band_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    psd_keys = ["psd_below_0p5", "psd_0p5_to_40", "psd_above_40", "psd_mains_50", "psd_mains_60"]
    psd_med = {k: float(np.nanmedian([r[k] for r in rows if r["low_hz"] == LOW_CANDIDATES[0]
                                        and r["high_hz"] == HIGH_CANDIDATES[0]])) for k in psd_keys}

    print(f"録画数: {len(files)}  fs: {rows[0]['fs']:g} Hz")
    print("生波形の電力割合 (録画の中央値):")
    for k, v in psd_med.items():
        print(f"  {k:16s} {v:.5f}")
    print()
    print(f"{'band':>12s} {'def':>3s} {'n_peaks':>8s} {'hr_med':>7s} {'local_out':>10s} "
          f"{'range_out':>10s} {'snr_db':>7s} {'fid_corr':>9s} {'files_range':>11s}")
    for s in summary:
        print(f"{s['band']:>12s} {('*' if s['is_default'] else ''):>3s} {s['n_peaks']:8.0f} "
              f"{s['hr_med']:7.1f} {s['local_out']:10.4f} {s['range_out']:10.4f} "
              f"{s['snr_db']:7.2f} {s['fid_corr']:9.4f} {s['files_with_range_out']:11d}")
    print(f"\n出力: {OUT_DIR}")


if __name__ == "__main__":
    main()
