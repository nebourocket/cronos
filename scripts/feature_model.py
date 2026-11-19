# CRONOS 特徴量抽出器のモデル定義（git管理対象）。
#
# モデル名の単一ソース・オブ・トゥルース。各抽出器の設定解決は
#   CLI引数 > 環境変数 > 本モジュールの既定値
# の優先順位で行う（resolve_model / resolve_setting を参照）。
#
# シークレット（HF_TOKEN・APIキー等）は本ファイルに含めない。.env を使用すること。
# .env は .gitignore 対象のためモデル名を書くとリポジトリへ引き継げない。
#
# モダリティ別に辞書を分けている。新しいモダリティ（pose / edf / empatica 等）を
# 追加する場合は、対応する辞書を定義し DEFAULTS_GROUPS へ登録する。
#
# 選定根拠（2026-09時点の公開ベンチマーク）:
# - Whisper large-v3: 汎用ASRの実質SOTA。日本語CERでもParakeet等より優れる報告。
# - WavLM-Large: WavLM系の最上位。94k時間のspeech事前学習で話者・韻律表現が豊富。
# - ECAPA-TDNN (VoxCeleb): 話者埋め込みの標準的強ベースライン（SpeechBrain）。
# - pyannote community-1: speaker-diarization-3.1の後継。公式ベンチマークでDER改善
#   （例: AMI IHM 18.8% -> 17.0%、AliMeeting ch1 24.5% -> 20.3%）。
# - wav2vec2-base-superb-er: SUPERB-ER (IEMOCAP 4感情) の標準モデル。
#   transformers audio-classification パイプラインで直接利用可能。
#   ※ emotion2vec+ 系は FunASR 依存のため、現行のtransformersパイプライン構成では不採用。
# - AST (AudioSet): 527クラスの汎用音響イベント検知。BEATs等は別ロード機構のため不採用。

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# 音声（audio_* モダリティ共通）
# ---------------------------------------------------------------------------
AUDIO_MODELS: dict[str, str] = {
    # 音声認識（OpenAI Whisper / openai-whisper）
    "WHISPER_MODEL": "large-v3",
    # 音声表現学習（transformers AutoModel / AutoFeatureExtractor）
    "SSL_MODEL": "microsoft/wavlm-large",
    # 話者埋め込み（SpeechBrain EncoderClassifier）
    "SPEAKER_MODEL": "speechbrain/spkrec-ecapa-voxceleb",
    # 話者ダイアライゼーション（pyannote.audio Pipeline / 要HF_TOKEN）
    "PYANNOTE_MODEL": "pyannote/speaker-diarization-community-1",
    # 感情認識（transformers audio-classification）
    "EMOTION_MODEL": "superb/wav2vec2-base-superb-er",
    # 音響イベント検知（transformers audio-classification）
    "EVENT_MODEL": "mit/ast-finetuned-audioset-10-10-0.4593",
}

# ---------------------------------------------------------------------------
# モダリティ別辞書の登録（未知キーの解決と一覧表示に使用）
# ---------------------------------------------------------------------------
DEFAULTS_GROUPS: dict[str, dict[str, str]] = {
    "audio": AUDIO_MODELS,
}

# 全モダリティを横断した既定値ビュー。
# 同一キーが複数モダリティに存在する場合は後勝ちになるため、
# モダリティ固有キーの命名は先頭にドメイン名を付けること（例: DOG_SSL_MODEL）。
FALLBACK_SETTINGS: dict[str, str] = {}
for _group in DEFAULTS_GROUPS.values():
    FALLBACK_SETTINGS.update(_group)
del _group


def resolve_model(key: str, override: str | None = None) -> str | None:
    """モデル名を解決する。

    優先順位は override（CLI引数等）→ 環境変数 → 本モジュールの既定値。

    Args:
        key: WHISPER_MODEL / SSL_MODEL / SPEAKER_MODEL /
             PYANNOTE_MODEL / EMOTION_MODEL / EVENT_MODEL など。
        override: CLI引数など、環境変数より優先したい明示値。

    Returns:
        解決されたモデル名。どこにも定義が無ければ None。
    """
    if override:
        return override
    env_value = os.environ.get(key)
    if env_value:
        return env_value
    return FALLBACK_SETTINGS.get(key)