"""CRONOS audio_shure モダリティ用薄実行ファイル。

共通処理は feature_extractor_audio_common に集約し、本ファイルは
AudioModality 定義とエントリポイントのみを持つ。
"""

from __future__ import annotations

import os

from feature_extractor_audio_common import AudioModality, main

MODALITY = AudioModality(
    name="audio_shure",
    patterns=("mic_shure_*.wav", "*shure*.wav"),
    preserve_native_sr=True,
    enable_f0=True,
    enable_formant=True,
    enable_whisper=True,
    enable_speaker=True,
    enable_diarization=False,
    enable_emotion=True,
    enable_event=True,
    enable_opensmile=True,
    enable_ssl=True,
    f0_min_hz=50.0,
    f0_max_hz=600.0,
    output_xlsx_name="audio_shure.xlsx",
    gpu_batch_size=16,
    cpu_workers=min(24, os.cpu_count() or 1),
)

if __name__ == "__main__":
    main(MODALITY)