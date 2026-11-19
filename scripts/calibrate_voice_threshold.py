# -*- coding: utf-8 -*-
"""参加者の声を拾う「無音より何 dB 大きいか」のしきい値を，解析に使う音声だけで決めます (#834).

音声は GoPro，GoPro の無いセッションは壁カメラです (feature_extractor_interaction.voice_wav)。
基準は同じ音声の Whisper の単語の区間です。同じファイルなので時刻のずれはありません。
10 ms ごとに「声あり」と「Whisper の単語の中か」を比べた F1 を全試行を合わせて求めます。
F1 は低いしきい値の範囲でほぼ同じで，その範囲の中は区別できません。Whisper は離れた人の声の単語も拾い，F1 自体も低いので，
この比較は声の検出の正しさを保証しません。F1 が最大値の KEEP_F1 以上の範囲の上端を使います。この決め方は表を見た後に決めたので，
しきい値を変えた結果を make_voice_sensitivity.py で示します。

出力:
  data/others/voice_threshold.csv : しきい値ごとの F1・適合率・再現率 (全体・GoPro・壁カメラ)

実行例 (重い):
    bash dev/cronos/scripts/heavy.sh ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/calibrate_voice_threshold.py
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from feature_extractor_interaction import WHISPER_CACHE_DIR, Config, load_mono_16k, voice_wav

ROOT = Path("/mnt/c/cronos_data_edit/CRONOS_SESSION")
OUT = Path(__file__).resolve().parent.parent / "data" / "others" / "voice_threshold.csv"
THRESHOLDS = np.arange(4, 31)
KEEP_F1 = 0.97  # F1 が最大値のこの割合以上の範囲を「ほぼ同じ」とみなす


def word_mask(trial: str, n: int, cfg: Config) -> np.ndarray:
    """Whisper の単語の区間を 10 ms ごとの真偽に直します (発話らしくない区間は feature_extractor と同じ条件で捨てます)."""
    mask = np.zeros(n, dtype=bool)
    payload = json.loads((WHISPER_CACHE_DIR / f"{trial}.json").read_text(encoding="utf-8"))
    for seg in payload["segments"]:
        if seg["no_speech_prob"] > cfg.whisper_no_speech_prob and seg["avg_logprob"] < cfg.whisper_min_logprob:
            continue
        for w in seg.get("words", []):
            mask[int(w["start"] / cfg.voice_hop_sec): int(np.ceil(w["end"] / cfg.voice_hop_sec))] = True
    return mask


def one(phase_dir: Path) -> dict | None:
    """1 試行の，しきい値ごとの一致の数 (TP・FP・FN) を返します."""
    wav = voice_wav(phase_dir)
    trial = f"{phase_dir.parent.name}_{phase_dir.name}"
    if wav is None or not (WHISPER_CACHE_DIR / f"{trial}.json").exists():
        return None
    cfg = Config()
    y, sr = load_mono_16k(wav)
    hop = int(round(cfg.voice_hop_sec * sr))
    f0, voiced, vprob = librosa.pyin(y, fmin=cfg.voice_fmin, fmax=cfg.voice_fmax, sr=sr, frame_length=1024, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=4 * hop, hop_length=hop)[0][: len(f0)]
    db = 20 * np.log10(rms + 1e-9)
    noise = np.percentile(db[db > -150], 10)
    m = len(db)
    base = voiced[:m] & (vprob[:m] >= cfg.voice_min_prob) & (f0[:m] > cfg.voice_fmin * 1.06)
    ref = word_mask(trial, m, cfg)
    counts = []
    for t in THRESHOLDS:
        v = base & (db > noise + t)
        counts.append(((v & ref).sum(), (v & ~ref).sum(), (~v & ref).sum()))
    return {"trial": trial, "source": "gopro" if wav.name.startswith("gopro") else "wallcam", "counts": np.array(counts)}


def scores(c: np.ndarray) -> tuple[float, float, float]:
    """TP・FP・FN の合計から F1・適合率・再現率を求めます."""
    tp, fp, fn = c
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return 2 * prec * rec / (prec + rec), prec, rec


def main() -> None:
    dirs = sorted(p for p in ROOT.glob("S*/PHASE[123]") if p.is_dir())
    with ProcessPoolExecutor(6) as ex:
        res = [r for r in ex.map(one, dirs) if r is not None]
    rows = []
    for j, t in enumerate(THRESHOLDS):
        row = {"threshold_db": int(t)}
        for name, keep in (("all", ("gopro", "wallcam")), ("gopro", ("gopro",)), ("wallcam", ("wallcam",))):
            sub = [r["counts"][j] for r in res if r["source"] in keep]
            row[f"f1_{name}"], row[f"precision_{name}"], row[f"recall_{name}"] = scores(np.sum(sub, axis=0))
            row[f"n_{name}"] = len(sub)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    print(table.round(4).to_string())
    chosen = int(table.loc[table.f1_all >= KEEP_F1 * table.f1_all.max(), "threshold_db"].max())
    print("使うしきい値:", chosen)
    assert chosen == Config().voice_min_db_above_noise, "feature_extractor_interaction.Config と合いません"


if __name__ == "__main__":
    main()
