"""CRONOS audio_tamago モダリティ用薄実行ファイル。

共通処理は feature_extractor_audio_common に集約し、本ファイルは
AudioModality 定義とエントリポイントのみを持つ。
"""

from __future__ import annotations

import os

from feature_extractor_audio_common import AudioModality, main

MODALITY = AudioModality(
    name="audio_tamago",
    patterns=("mic_tamago_*.wav", "*tamago*.wav"),
    preserve_native_sr=True,
    enable_f0=True,
    enable_formant=False,
    enable_whisper=False,
    enable_speaker=False,
    enable_diarization=False,
    enable_emotion=True,
    enable_event=False,
    enable_opensmile=True,
    enable_ssl=True,
    f0_min_hz=30.0,
    f0_max_hz=1200.0,
    output_xlsx_name="audio_tamago.xlsx",
    gpu_batch_size=16,
    cpu_workers=min(24, os.cpu_count() or 1),
)

if __name__ == "__main__":
    main(MODALITY)