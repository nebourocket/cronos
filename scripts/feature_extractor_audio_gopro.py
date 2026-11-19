"""CRONOS audio_gopro モダリティ用薄実行ファイル。

共通処理は feature_extractor_audio_common に集約し、本ファイルは
AudioModality 定義とエントリポイントのみを持つ。
"""

from __future__ import annotations

import os

from feature_extractor_audio_common import AudioModality, main

MODALITY = AudioModality(
    name="audio_gopro",
    patterns=("gopro_*.wav", "GoPro_*.wav", "*_gopro*.wav"),
    preserve_native_sr=True,
    enable_f0=False,
    enable_formant=False,
    enable_whisper=False,
    enable_speaker=False,
    enable_diarization=False,
    enable_emotion=True,
    enable_event=False,
    enable_opensmile=True,
    enable_ssl=True,
    f0_min_hz=50.0,
    f0_max_hz=600.0,
    output_xlsx_name="audio_gopro.xlsx",
    gpu_batch_size=16,
    cpu_workers=min(24, os.cpu_count() or 1),
)

if __name__ == "__main__":
    main(MODALITY)