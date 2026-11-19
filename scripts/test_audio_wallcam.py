"""Wallcam (Webcam) 音声特徴量に対する0/1群間統計検定。

検定ロジックとExcel出力は ``test_movella.py`` と共有し、
Wallcam音声固有の入力シート・特徴量選択・表示ラベルを設定する。
既存の ``statistical_tests.xlsx`` は保持したまま、Wallcam音声用シートを追記する。
"""

from pathlib import Path

import test_movella as shared
from time_features import AUDIO_QC_MARKERS  # 品質・来歴の列は検定しない（2026-10-11）


# =============================================================================
# Path Configuration
# =============================================================================

def detect_base_dir() -> Path:
    candidates = [
        # このスクリプトの置き場所を先に見る (worktree から動かしたとき main のデータを読まないように。#672)
        Path(__file__).resolve().parent.parent,
        Path("/mnt/c/knowledge/dev/cronos"),
        Path("/workspace/dev/cronos"),
        Path("C:/knowledge/dev/cronos"),
        Path("D:/knowledge/dev/cronos"),
        Path("."),
    ]
    for c in candidates:
        if (c / "data" / "output").exists():
            return c
    return candidates[1]


BASE_DIR = detect_base_dir()

shared.INPUT_EXCEL = BASE_DIR / "data/output/audio_wallcam.xlsx"
shared.OUTPUT_EXCEL = BASE_DIR / "data/output/test_audio_wallcam.xlsx"
shared.INPUT_SHEET_NAMES = ["audio_wallcam"]
shared.REQUIRED_META_COLUMNS = {
    "session",
    "phase",
    "result",
}
shared.SHEET_PREFIX = "audio_wallcam_"
shared.CATEGORY_LABEL = "Audio_Wallcam"


# =============================================================================
# Feature Selection & Human-Readable Japanese Labels
# =============================================================================

def select_audio_feature_columns(headers: list[str]) -> list[tuple[int, str]]:
    """Wallcam音声由来の数値特徴量列を選択する。"""
    exclude_prefixes = (
        "session",
        "phase",
        "result",
        "result_raw",
        "modality",
        "source_file",
        "source_file_count",
        "status",
        "error",
        "_",
    )
    return [
        (index, header)
        for index, header in enumerate(headers)
        if not header.lower().startswith(exclude_prefixes)
        and not header.endswith("__unit")
        and not any(m in header.lower() for m in AUDIO_QC_MARKERS)
    ]


def audio_feature_label(feature: str) -> str:
    """Wallcam音声特徴量名をExcel表示用の簡潔な日本語ラベルへ変換する。"""
    f = feature.strip().lower()

    if f.startswith("audio_wallcam__waveform"):
        core = f.replace("audio_wallcam__waveform__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・波形統計・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__spectral"):
        core = f.replace("audio_wallcam__spectral__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・スペクトル・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__mfcc"):
        core = f.replace("audio_wallcam__mfcc__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・MFCC・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__vad"):
        core = f.replace("audio_wallcam__vad__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・発話区間VAD・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__energy"):
        core = f.replace("audio_wallcam__energy__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・エネルギー・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__f0"):
        core = f.replace("audio_wallcam__f0__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・基本周波数F0・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__voice_quality"):
        core = f.replace("audio_wallcam__voice_quality__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・声質(Jitter/Shimmer/HNR)・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__formant"):
        core = f.replace("audio_wallcam__formant__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・フォルマント・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__opensmile"):
        core = f.replace("audio_wallcam__opensmile__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・openSMILE・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__whisper"):
        core = f.replace("audio_wallcam__whisper__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・Whisper特徴・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__ssl"):
        core = f.replace("audio_wallcam__ssl__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・自己教師あり学習SSL・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__emotion"):
        core = f.replace("audio_wallcam__emotion__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・感情認識・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__event"):
        core = f.replace("audio_wallcam__event__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・音響イベント・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__speaker"):
        core = f.replace("audio_wallcam__speaker__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・話者特徴・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__diarization"):
        core = f.replace("audio_wallcam__diarization__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・話者分離・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__crossmic"):
        core = f.replace("audio_wallcam__crossmic__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・クロスマイク相関・{core.replace('_', ' ')}"
    elif f.startswith("audio_wallcam__quality"):
        core = f.replace("audio_wallcam__quality__", "").replace("audio_wallcam__", "")
        return f"Wallcam音声・録音品質・{core.replace('_', ' ')}"

    return f"Wallcam音声・{feature}"


shared.select_feature_columns = select_audio_feature_columns
# 試行時間に関係する列は検定しない（2026-10-10, test_movella.is_time_feature）
shared.select_feature_columns = shared.without_time_features(shared.select_feature_columns)
shared.feature_label = audio_feature_label


# =============================================================================
# Main Execution Pipeline
# =============================================================================

def run() -> None:
    """Wallcam音声特徴量を検定し、既存の統計検定Workbookへ追記する。"""
    print("=" * 72)
    print("Wallcam Audio Statistical Analysis")
    print("=" * 72)
    print(f"Input : {shared.INPUT_EXCEL}")
    print(f"Output: {shared.OUTPUT_EXCEL}")
    print()

    if not shared.INPUT_EXCEL.exists():
        raise FileNotFoundError(f"Input file not found: {shared.INPUT_EXCEL}")

    input_tables = shared.load_input_tables(shared.INPUT_EXCEL)
    headers = shared.validate_sheet_headers(input_tables)
    feature_columns = shared.select_feature_columns(headers)
    shared.validate_feature_columns(feature_columns)

    print(f"Loaded sheets: {', '.join(input_tables.keys())}")
    print(f"Detected Wallcam Audio features: {len(feature_columns)}")

    workbook = shared.open_or_create_workbook(shared.OUTPUT_EXCEL)
    output_columns = shared.build_output_columns()
    result_index = headers.index(shared.RESULT_COLUMN)

    for input_sheet_name, (input_headers, data_rows) in input_tables.items():
        for condition in shared.ANALYSIS_SHEETS:
            valid_rows = shared.filter_rows_by_condition(
                input_headers,
                data_rows,
                condition,
            )
            labels = [
                shared.normalize_result(row[result_index])
                for row in valid_rows
            ]
            labels_int = [int(label) for label in labels if label is not None]
            sheet_name = f"{shared.SHEET_PREFIX}{condition.replace(',', '_')}"

            print(
                f"[{sheet_name}] rows={len(valid_rows)}, "
                f"success={labels_int.count(1)}, "
                f"failure={labels_int.count(0)}"
            )

            rows = []
            for index, feature in feature_columns:
                values = [row[index] for row in valid_rows]
                rows.append(
                    shared.build_full_row(
                        feature,
                        values,
                        labels_int,
                        len(valid_rows),
                        phase_label=condition,
                        modality_label=input_sheet_name,
                    )
                )

            shared.attach_fdr_columns(rows)
            shared.write_individual_sheet(
                workbook,
                sheet_name,
                rows,
                output_columns,
            )

    shared.add_master_sheet(workbook, output_columns)
    shared.OUTPUT_EXCEL.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(shared.OUTPUT_EXCEL)
    workbook.close()

    print("=" * 72)
    print(f"Saved: {shared.OUTPUT_EXCEL}")
    print("=" * 72)


if __name__ == "__main__":
    run()
