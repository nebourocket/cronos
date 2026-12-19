# -*- coding: utf-8 -*-
"""壁のカメラ音声の区間ごとに AST の確率を出す（閾値の感度分析の入力）。

音声は 48 kHz モノラルの wav（wave モジュールで読む）。AST の入力は 16 kHz にそろえ，
区間長 5 秒（既存の解析の設定）と 10.24 秒（AST の既定の入力長）の 2 通りで，重なりなしに区切る。
既存の解析（feature_extractor_audio_common.classifier_features）と同じく，0.5 秒未満の末尾は捨てず，
0.5 秒以上なら残す。確率は transformers の audio-classification パイプライン（top_k=None）の出力で，
AST は多ラベルなのでシグモイドの値になる。

出力: data/others/ast_threshold_sensitivity/segments.csv（1 行 = 1 区間）
実行例:
    python scripts/extract_ast_threshold_segments.py --data-root /mnt/c/cronos_data_edit/CRONOS_SESSION
"""
from __future__ import annotations

import argparse
import csv
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
TARGET_SR = 16000
SEGMENT_SECONDS = (5.0, 10.24)
LABELS = ("Speech", "Dog", "Bark", "Laughter")
MIN_CHUNK_SEC = 0.5


def read_wav_16k(path: Path) -> np.ndarray:
    """wav を読み，モノラルの float32 を 16 kHz にする。"""
    with wave.open(str(path), "rb") as w:
        sr, channels, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        # 24 bit リトルエンディアン。下位 3 バイトを符号付きにする。
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"未対応のサンプル幅: {path} (width={width})")
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    if sr != TARGET_SR:
        g = np.gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)
    return x


def chunks(x: np.ndarray, seg_seconds: float):
    """重なりなしの区間。末尾が 0.5 秒未満なら捨てる。"""
    seg = int(round(seg_seconds * TARGET_SR))
    for index, start in enumerate(range(0, len(x), seg)):
        piece = x[start:start + seg]
        if len(piece) < int(MIN_CHUNK_SEC * TARGET_SR):
            continue
        yield index, start / TARGET_SR, len(piece) / TARGET_SR, piece


def main() -> None:
    import torch
    from transformers import pipeline

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("data/others/ast_threshold_sensitivity"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="検証用に先頭 N ファイルだけ処理する（0 で全部）")
    args = ap.parse_args()

    files = sorted(args.data_root.glob("S*/*/*camera*A1*.wav"))
    if args.limit:
        files = files[:args.limit]
    device = 0 if torch.cuda.is_available() else -1
    clf = pipeline("audio-classification", model=MODEL_NAME, device=device)
    id2label = clf.model.config.id2label
    missing = sorted(set(LABELS) - set(id2label.values()))
    if missing:
        raise RuntimeError(f"AudioSet のラベル名が見つからない: {missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "segments.csv"
    fields = ["session", "phase", "file", "segment_seconds", "chunk_index", "chunk_start_sec",
              "chunk_duration_sec", *[f"p_{name}" for name in LABELS]]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for k, path in enumerate(files, 1):
            session, phase = path.parts[-3], path.parts[-2]
            x = read_wav_16k(path)
            for seg_seconds in SEGMENT_SECONDS:
                meta, payloads = [], []
                for index, start_sec, dur_sec, piece in chunks(x, seg_seconds):
                    meta.append((index, start_sec, dur_sec))
                    payloads.append({"raw": piece, "sampling_rate": TARGET_SR})
                for b in range(0, len(payloads), args.batch_size):
                    results = clf(payloads[b:b + args.batch_size], top_k=None, batch_size=args.batch_size)
                    for (index, start_sec, dur_sec), scores in zip(meta[b:b + args.batch_size], results):
                        by_label = {s["label"]: float(s["score"]) for s in scores}
                        writer.writerow({"session": session, "phase": phase, "file": path.name,
                                         "segment_seconds": seg_seconds, "chunk_index": index,
                                         "chunk_start_sec": round(start_sec, 3),
                                         "chunk_duration_sec": round(dur_sec, 3),
                                         **{f"p_{name}": by_label[name] for name in LABELS}})
            print(f"[{k}/{len(files)}] {session}/{phase}/{path.name}: {len(x) / TARGET_SR / 60:.1f} 分", flush=True)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
