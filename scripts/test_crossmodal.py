"""CRONOS クロスモーダル特徴量に対する 0/1 群間統計検定。

検定ロジックとExcel出力は ``test_movella.py`` と共有し、
Cross-Modal（人間-犬マルチモーダル相互作用）固有の入力シート・特徴量選択・表示ラベルを設定する。
既存の ``statistical_tests.xlsx`` は保持したまま、Cross-Modal用シートを追記する。
"""

import os
from pathlib import Path
import re

import test_movella as shared


# =============================================================================
# Path Configuration
# =============================================================================

# 2026-09-30 の構成変更で出力先は cronos/data/output/ になった
# (feature_extractor_crossmodal.py もここに crossmodal.xlsx を書く)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "output"

shared.INPUT_EXCEL = OUTPUT_DIR / "crossmodal.xlsx"
shared.OUTPUT_EXCEL = OUTPUT_DIR / "test_crossmodal.xlsx"
shared.INPUT_SHEET_NAMES = ["crossmodal"]
shared.REQUIRED_META_COLUMNS = {
    "session",
    "phase",
    "result",
}
shared.SHEET_PREFIX = "crossmodal_"
shared.CATEGORY_LABEL = "CrossModal_Interaction"
# 試行の長さで調整した検定 (p_LRT_logdur) も出す (test_movella.duration_adjusted_p)
shared.DURATION_ADJUST = True


# =============================================================================
# Feature Selection & Human-Readable Japanese Labels
# =============================================================================

# 品質確認 (QC) の列は特徴量ではないので検定しません (使えたフレーム数・重なりの長さなど)
QC_SUFFIXES = ("__unit", "__frames_observed", "__coverage_ratio")
# ヒト 3D の track 1 / 2 は ID が入れ替わって人物が混ざるので検定しません。
# 参加者は PERSON_ID_SWITCH で追った human_pose3d_participant の列を使います。
HUMAN_TRACK_PATTERN = re.compile(r"human_pose3d_p\d+(_|$)")


def select_crossmodal_feature_columns(headers: list[str]) -> list[tuple[int, str]]:
    """Select numeric cross-modal interaction features and exclude metadata / QC columns."""
    exclude_prefixes = ("session", "phase", "result", "status", "source_file", "_", "qc_", "config_")
    # Shure は時刻がずれる試行があるので検定しない (#831)
    return [
        (index, header)
        for index, header in enumerate(headers)
        if not header.lower().startswith(exclude_prefixes) and "audio_shure" not in header.lower()
        and "__qc_" not in header.lower()
        and not header.lower().endswith(QC_SUFFIXES)
        and not HUMAN_TRACK_PATTERN.search(header.lower())
    ]


def _human3d_who(token: str) -> str:
    """human_pose3d_ の後ろ (participant / p1) を表示名にします。"""
    return "参加者" if token == "participant" else f"track{token.lstrip('p')}"


def pose3d_feature_label(f: str) -> str | None:
    """3D 姿勢 (犬 FMPose3D / 人 RTMW3D) が関わる列の表示名です。該当しなければ None。"""
    m = re.match(r"crossmodal_dog_pose3d_(\w+?)__human_pose3d_(participant|p\d+)__(.+)", f)
    if m:
        return f"犬3D{m[1]}×人3D運動({_human3d_who(m[2])})・{m[3].replace('__', '・').replace('_', ' ')}"
    m = re.match(r"crossmodal_(.+?)__human_pose3d_(participant|p\d+)_motion__(.+)", f)
    if m:
        return f"{m[1].replace('__', '・').replace('_', ' ')}×人3D運動({_human3d_who(m[2])})・{m[3].replace('__', '・').replace('_', ' ')}"
    m = re.match(r"crossmodal_(.+?)__dog_pose3d_motion__(.+)", f)
    if m:
        return f"{m[1].replace('__', '・').replace('_', ' ')}×犬3D運動・{m[2].replace('__', '・').replace('_', ' ')}"
    m = re.match(r"human_pose3d_(participant|p\d+)__(.+)", f)
    if m:
        return f"人3D姿勢({_human3d_who(m[1])})・{m[2].replace('__', '・').replace('_', ' ')}"
    if f.startswith("dog_pose3d__"):
        return f"犬3D姿勢・{f[len('dog_pose3d__'):].replace('__', '・').replace('_', ' ')}"
    return None


def crossmodal_feature_label(feature: str) -> str:
    """Convert a cross-modal feature name into a compact Japanese description."""
    f = feature.strip().lower()

    label = pose3d_feature_label(f)
    if label is not None:
        return label

    # Category prefixes
    if f.startswith("crossmodal_movella_acc__empatica_acc"):
        core = f.replace("crossmodal_movella_acc__empatica_acc__", "")
        return f"犬Movella加速度×人Empatica加速度・{core.replace('_', ' ')}"
    elif f.startswith("crossaxis_movella_"):
        core = f.replace("crossaxis_movella_", "")
        return f"犬Movella×人Empatica3軸相関・{core.replace('_', ' ')}"
    elif f.startswith("crossmodal_edf_acc__empatica_acc"):
        core = f.replace("crossmodal_edf_acc__empatica_acc__", "")
        return f"犬EDF加速度×人Empatica加速度・{core.replace('_', ' ')}"
    elif f.startswith("crossmodal_dog_pose__human_pose"):
        core = f.replace("crossmodal_dog_pose__human_pose__", "")
        return f"犬ViTPose運動×人Pose運動・{core.replace('_', ' ')}"
    elif f.startswith("crossmodal_dog_hr__human_hr"):
        core = f.replace("crossmodal_dog_hr__human_hr__", "")
        return f"種間心拍同期(犬HR×人HR)・{core.replace('_', ' ')}"
    elif f.startswith("crossmodal_dog_hr__human_eda"):
        core = f.replace("crossmodal_dog_hr__human_eda__", "")
        return f"犬心拍×人EDA自律神経連動・{core.replace('_', ' ')}"
    elif f.startswith("crossmodal_dog_hr__human_temp"):
        core = f.replace("crossmodal_dog_hr__human_temp__", "")
        return f"犬心拍×人皮膚温連動・{core.replace('_', ' ')}"
    elif f.startswith("crossmodal_dog_motion__human_hr"):
        core = f.replace("crossmodal_dog_motion__human_hr__", "")
        return f"犬運動×人心拍反応・{core.replace('_', ' ')}"
    elif f.startswith("crossmodal_human_motion__dog_hr"):
        core = f.replace("crossmodal_human_motion__dog_hr__", "")
        return f"人運動×犬心拍反応・{core.replace('_', ' ')}"
    elif f.startswith("crossmodal_audio_energy__"):
        core = f.replace("crossmodal_audio_energy__", "")
        return f"音響エネルギー×生体行動連動・{core.replace('_', ' ')}"
    elif f.startswith("spatial_interaction__"):
        core = f.replace("spatial_interaction__", "")
        return f"人間-犬2D空間相互作用・{core.replace('_', ' ')}"
    elif f.startswith("multivariate_kinematics__"):
        core = f.replace("multivariate_kinematics__", "")
        return f"多変量運動分解(CCA/PCA)・{core.replace('_', ' ')}"

    return f"クロスモーダル・{feature}"


shared.select_feature_columns = select_crossmodal_feature_columns
shared.feature_label = crossmodal_feature_label


# =============================================================================
# Main Execution Pipeline
# =============================================================================

def run() -> None:
    """Run cross-modal group tests and append sheets to statistical_tests.xlsx."""
    print("=" * 72)
    print("CRONOS Cross-Modal & Interspecies Interaction Statistical Analysis")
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
    print(f"Detected Cross-Modal features: {len(feature_columns)}")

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

            durations = shared.row_durations(input_headers, valid_rows)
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
                        durations=durations,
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
