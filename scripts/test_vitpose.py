from __future__ import annotations

"""
CRONOS - Dog ViTPose 0/1 Group Statistical Analysis
====================================================

Purpose
-------
For every dog_vitpose__* feature, compare result=1 vs result=0.

Mann-Whitney U + Cliff's delta + BH-FDR を実施する。

Analysis units
--------------
1 row = 1 (session, phase, camera)

Important statistical note
--------------------------
The same session can occur across multiple cameras and phases.
Therefore observations may not be independent and pseudo-replication
may exist.

This script is intended for exploratory analysis.

For confirmatory analysis, consider a mixed-effects model such as:

    outcome ~ result + phase + camera + (1 | session)

or an appropriate generalized/multilevel model depending on the
scientific target and distribution of the outcome.

Performance design
------------------
This version is intentionally optimized for large Excel files.

1. NO per-cell body Font assignment.
2. NO per-cell body Alignment assignment.
3. NO full-sheet auto-fit scan.
4. Only headers receive formatting.
5. p/q number formats are applied while writing.
6. Master is constructed simultaneously with individual sheets.
7. Output is saved through a temporary file and atomically replaced.
8. Statistical calculations retain full floating-point precision.
9. Excel display rounding is separated from statistical computation.
"""

from dataclasses import dataclass

from test_movella import is_time_feature
import math
import os
from pathlib import Path
import tempfile
import warnings
from typing import Callable, Iterable, Sequence

import numpy as np
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy import stats


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_EXCEL = BASE_DIR / "data/output/dog_vitpose_features.xlsx"
OUTPUT_EXCEL = BASE_DIR / "data/output/test_dog_vitpose_features.xlsx"

# ------------------------------------------------------------
# Input sheets
# ------------------------------------------------------------

INPUT_SHEET_NAMES: list[str] = [
    "web",
    "zed",
    "gopro",
    "camera",
]

# ------------------------------------------------------------
# Analysis conditions
# ------------------------------------------------------------

ANALYSIS_CONDITIONS: list[str] = [
    "phase2,3",
    "phase1",
    "phase2",
    "phase3",
    "all",
]

# ------------------------------------------------------------
# Columns
# ------------------------------------------------------------

RESULT_COLUMN = "result"

REQUIRED_META_COLUMNS: set[str] = {
    "session",
    "phase",
    "camera",
    "result",
}

META_COLUMNS: set[str] = {
    "session",
    "phase",
    "camera",
    "result",
    "source_file",
    "status",
}

DOG_VITPOSE_PREFIX = "dog_vitpose__"

# ------------------------------------------------------------
# Output
# ------------------------------------------------------------

SHEET_PREFIX = "vitpose_dog_"
MASTER_SHEET_NAME = "Master"

CATEGORY_LABEL = "Pose_Dog_ViTPose_17kp"

# ------------------------------------------------------------
# Statistical thresholds
# ------------------------------------------------------------

FDR_ALPHA = 0.05

# Cliff's delta
CLIFF_SMALL = 0.147
CLIFF_MEDIUM = 0.330
CLIFF_LARGE = 0.474


# Excel display formats
SCIENTIFIC_FORMAT = "0.00E+00"
DECIMAL_4_FORMAT = "0.0000"
DECIMAL_6_FORMAT = "0.000000"
INTEGER_FORMAT = "0"


# ============================================================
# Excel styling
# ============================================================

HEADER_FONT = Font(
    name="Segoe UI",
    size=10,
    bold=True,
)

HEADER_FILL = PatternFill(
    fill_type="solid",
    fgColor="D9EAF7",
)

HEADER_ALIGNMENT = Alignment(
    horizontal="center",
    vertical="center",
    wrap_text=True,
)


# ============================================================
# Numerical helpers
# ============================================================


def finite_values(values: Iterable[object]) -> np.ndarray:
    """
    Convert input values to float64 and retain finite numbers only.

    Removed:
        - None
        - strings that cannot be converted
        - NaN
        - +Inf
        - -Inf
    """

    converted: list[float] = []

    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue

        if math.isfinite(number):
            converted.append(number)

    return np.asarray(
        converted,
        dtype=np.float64,
    )


def rounded(
    value: float | None,
    digits: int = 6,
) -> float | None:
    """
    Round finite values for Excel display/storage.

    This function must NOT be used for p-values/q-values before FDR.
    """

    if value is None:
        return None

    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(value_float):
        return None

    return round(
        value_float,
        digits,
    )


# ============================================================
# Benjamini-Hochberg FDR
# ============================================================


def bh_adjust(
    p_values: Sequence[float | None],
) -> list[float | None]:
    """
    Benjamini-Hochberg FDR correction.

    Important
    ---------
    Raw p-values are used without rounding.

    None / non-finite p-values are excluded from the FDR family
    and remain None in the output.

    Parameters
    ----------
    p_values:
        Raw p-values.

    Returns
    -------
    list
        BH-adjusted q-values in the original order.
    """

    valid: list[tuple[int, float]] = []

    for index, value in enumerate(p_values):
        if value is None:
            continue

        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue

        if math.isfinite(numeric):
            valid.append(
                (
                    index,
                    numeric,
                )
            )

    if not valid:
        return [None] * len(p_values)

    order = np.argsort(
        np.asarray(
            [item[1] for item in valid],
            dtype=np.float64,
        ),
        kind="mergesort",
    )

    sorted_p = np.asarray(
        [
            valid[index][1]
            for index in order
        ],
        dtype=np.float64,
    )

    n = len(sorted_p)

    ranks = np.arange(
        1,
        n + 1,
        dtype=np.float64,
    )

    adjusted = sorted_p * n / ranks

    # BH monotonicity
    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(
        adjusted,
        0.0,
        1.0,
    )

    result: list[float | None] = [None] * len(p_values)

    for sorted_position, valid_position in enumerate(order):
        original_index = valid[valid_position][0]

        result[original_index] = float(
            adjusted[sorted_position]
        )

    return result


# ============================================================
# Mann-Whitney U + Cliff's delta
# ============================================================


def mann_whitney_u_test(
    success: np.ndarray,
    failure: np.ndarray,
) -> tuple[
    float | None,
    float | None,
    float | None,
    str | None,
]:
    """
    Two-sided Mann-Whitney U test.

    U:
        U statistic for success group.

    Cliff's delta:
        delta = 2U / (n_success*n_failure) - 1

    Sign:
        delta > 0 -> success tends to be larger
        delta < 0 -> success tends to be smaller
        delta = 0 -> no ordinal dominance

    Ties:
        scipy's U formulation naturally assigns 0.5 to ties.
    """

    ns = len(success)
    nf = len(failure)

    if ns == 0 or nf == 0:
        return (
            None,
            None,
            None,
            None,
        )

    try:
        result = stats.mannwhitneyu(
            success,
            failure,
            alternative="two-sided",
            method="auto",
            use_continuity=True,
        )

        u_stat = float(
            result.statistic
        )

        p_value = float(
            result.pvalue
        )

        if not (
            math.isfinite(u_stat)
            and math.isfinite(p_value)
        ):
            return (
                None,
                None,
                None,
                None,
            )

        cliffs_delta = (
            2.0
            * u_stat
            / (ns * nf)
            - 1.0
        )

        absolute_delta = abs(
            cliffs_delta
        )

        if absolute_delta >= CLIFF_LARGE:
            magnitude = "Large"

        elif absolute_delta >= CLIFF_MEDIUM:
            magnitude = "Medium"

        elif absolute_delta >= CLIFF_SMALL:
            magnitude = "Small"

        else:
            magnitude = "Negligible"

        return (
            u_stat,
            p_value,
            float(cliffs_delta),
            magnitude,
        )

    except Exception:
        return (
            None,
            None,
            None,
            None,
        )


# ============================================================
# Statistical test registry
# ============================================================


@dataclass(frozen=True)
class Statistic:
    fn: Callable
    columns: tuple[str, ...]
    p_value_index: int | None
    short_name: str
    primary: bool = False
    secondary: bool = False
    diagnostic: bool = False


STATISTICAL_TESTS: dict[str, Statistic] = {
    # --------------------------------------------------------
    # Primary
    # --------------------------------------------------------

    "MannWhitney": Statistic(
        fn=mann_whitney_u_test,
        columns=(
            "U_MWU",
            "p_MWU",
            "Cliffs_Delta",
            "Magnitude_Cliff",
        ),
        p_value_index=1,
        short_name="MannWhitney",
        primary=True,
    ),

}


def run_all_tests(
    success: np.ndarray,
    failure: np.ndarray,
) -> dict[str, tuple]:
    """
    Run all registered tests.
    """

    results: dict[str, tuple] = {}

    for name, entry in STATISTICAL_TESTS.items():
        results[name] = entry.fn(
            success,
            failure,
        )

    return results


# ============================================================
# Japanese labels
# ============================================================


JOINT_LABELS: dict[str, str] = {
    "left_eye": "左目",
    "right_eye": "右目",
    "nose": "鼻",
    "left_ear": "左耳",
    "right_ear": "右耳",
    "neck": "首",
    "root_of_tail": "尾の付け根",
    "left_shoulder": "左肩",
    "right_shoulder": "右肩",
    "left_elbow": "左肘",
    "right_elbow": "右肘",
    "left_front_paw": "左前足",
    "right_front_paw": "右前足",
    "left_hip": "左股関節",
    "right_hip": "右股関節",
    "left_knee": "左膝",
    "right_knee": "右膝",
    "left_back_paw": "左後足",
    "right_back_paw": "右後足",
}


STAT_LABELS: dict[str, str] = {
    "mean": "平均",
    "std": "標準偏差",
    "var": "分散",
    "min": "最小値",
    "max": "最大値",
    "median": "中央値",
    "range": "範囲",
    "q25": "25パーセンタイル",
    "q75": "75パーセンタイル",
    "iqr": "四分位範囲",
}


METRIC_LABELS: dict[str, str] = {
    "speed": "速度",
    "acceleration": "加速度",
    "aspect_ratio": "縦横比",
    "orientation": "向き",
    "speed_correlation": "速度相関",
    "eye_distance": "両目の距離",
    "shoulder_width": "肩幅",
    "hip_width": "股関節幅",
    "front_paw_distance": "前足間距離",
    "back_paw_distance": "後足間距離",

    # 尾の付け根 <-> 各足 の距離
    # (尻尾の先端は17keypointsに存在しないため付け根基準)
    "root_of_tail_to_left_front_paw": "尾の付け根と左前足の距離",
    "root_of_tail_to_right_front_paw": "尾の付け根と右前足の距離",
    "root_of_tail_to_left_back_paw": "尾の付け根と左後足の距離",
    "root_of_tail_to_right_back_paw": "尾の付け根と右後足の距離",

    # 鼻と床の距離 (床 = そのフレームで最も低い足のy座標)
    "nose_to_floor": "鼻と床の距離",
    "nose_to_floor_normalized": "鼻と床の距離・体軸長正規化",
}


BONE_LABELS: dict[str, str] = {
    "left_eye_nose": "左目と鼻",
    "right_eye_nose": "右目と鼻",
    "nose_neck": "鼻と首",
    "neck_left_shoulder": "首と左肩",
    "neck_right_shoulder": "首と右肩",
    "left_shoulder_left_elbow": "左肩と左肘",
    "left_elbow_left_front_paw": "左肘と左前足",
    "right_shoulder_right_elbow": "右肩と右肘",
    "right_elbow_right_front_paw": "右肘と右前足",
    "neck_root_of_tail": "首と尾の付け根",
    "root_of_tail_left_hip": "尾の付け根と左股関節",
    "root_of_tail_right_hip": "尾の付け根と右股関節",
    "left_hip_left_knee": "左股関節と左膝",
    "left_knee_left_back_paw": "左膝と左後足",
    "right_hip_right_knee": "右股関節と右膝",
    "right_knee_right_back_paw": "右膝と右後足",
}


GROUP_LABELS: dict[str, str] = {
    "body_center": "体の中心",
    "motion_energy": "全身の運動量",
    "body_width": "体の幅",
    "body_height": "体の高さ",
    "body": "体",
    "pose_spread": "姿勢の広がり",
    "orientation": "体の向き",
    "coordination": "関節間の運動協調",
}


# ============================================================
# Feature label
# ============================================================


def feature_label(
    feature: str,
) -> str:
    """
    Convert dog_vitpose__... feature name into a Japanese label.
    """

    parts = (
        feature
        .strip()
        .lower()
        .split("__")
    )

    if (
        len(parts) < 2
        or parts[0] != "dog_vitpose"
    ):
        return feature

    # --------------------------------------------------------
    # n_frames
    # --------------------------------------------------------

    if parts[1] == "n_frames":
        return "犬ViTPose・解析フレーム数"

    # --------------------------------------------------------
    # Four or more components
    # --------------------------------------------------------

    if len(parts) >= 4:
        first = parts[1]
        second = parts[2]
        third = parts[3]

        statistic_label = STAT_LABELS.get(
            third,
            third,
        )

        # ----------------------------------------------------
        # Joint
        # ----------------------------------------------------

        if first in JOINT_LABELS:
            joint_label = JOINT_LABELS[first]

            if second.startswith(
                "movement_from_initial_"
            ):
                axis = (
                    second
                    .rsplit("_", 1)[-1]
                    .upper()
                )

                return (
                    f"犬ViTPose・"
                    f"{joint_label}の初期位置からの"
                    f"{axis}座標移動量・"
                    f"{statistic_label}"
                )

            if second in {
                "normalized_x",
                "normalized_y",
            }:
                axis = (
                    "X"
                    if second.endswith("_x")
                    else "Y"
                )

                return (
                    f"犬ViTPose・"
                    f"{joint_label}の正規化{axis}座標・"
                    f"{statistic_label}"
                )

            if second in {
                "x",
                "y",
            }:
                axis = second.upper()

                return (
                    f"犬ViTPose・"
                    f"{joint_label}の{axis}・"
                    f"{statistic_label}"
                )

            if second == "speed":
                return (
                    f"犬ViTPose・"
                    f"{joint_label}の速度・"
                    f"{statistic_label}"
                )

            if second == "acceleration":
                return (
                    f"犬ViTPose・"
                    f"{joint_label}の加速度・"
                    f"{statistic_label}"
                )

        # ----------------------------------------------------
        # Group
        # ----------------------------------------------------

        if first in GROUP_LABELS:
            metric_label = METRIC_LABELS.get(
                second,
                second.replace(
                    "_",
                    " ",
                ),
            )

            return (
                f"犬ViTPose・"
                f"{GROUP_LABELS[first]}・"
                f"{metric_label}・"
                f"{statistic_label}"
            )

        # ----------------------------------------------------
        # Bone
        # ----------------------------------------------------

        if first == "bone":
            bone_label = BONE_LABELS.get(
                second,
                second.replace(
                    "_",
                    "と",
                ),
            )

            return (
                f"犬ViTPose・"
                f"骨格の{bone_label}の距離・"
                f"{statistic_label}"
            )

        # ----------------------------------------------------
        # Distance
        # ----------------------------------------------------

        if first == "distance":
            distance_label = METRIC_LABELS.get(
                second,
                second.replace(
                    "_",
                    " ",
                ),
            )

            return (
                f"犬ViTPose・"
                f"{distance_label}・"
                f"{statistic_label}"
            )

        # ----------------------------------------------------
        # Angle
        # ----------------------------------------------------

        if first == "angle":
            angle_label = JOINT_LABELS.get(
                second,
                second,
            )

            return (
                f"犬ViTPose・"
                f"{angle_label}の関節角度・"
                f"{statistic_label}"
            )

        # ----------------------------------------------------
        # Symmetry
        # ----------------------------------------------------

        if first == "symmetry":
            return (
                f"犬ViTPose・"
                f"{second.replace('_', ' ')}の左右差・"
                f"{statistic_label}"
            )

        # ----------------------------------------------------
        # Absolute symmetry
        # ----------------------------------------------------

        if first == "symmetry_abs":
            return (
                f"犬ViTPose・"
                f"{second.replace('_', ' ')}"
                f"の左右差の絶対値・"
                f"{statistic_label}"
            )

    # --------------------------------------------------------
    # Three components
    # --------------------------------------------------------

    if len(parts) >= 3:
        group = parts[1]
        statistic = parts[2]

        statistic_label = STAT_LABELS.get(
            statistic,
            statistic,
        )

        if group in GROUP_LABELS:
            return (
                f"犬ViTPose・"
                f"{GROUP_LABELS[group]}・"
                f"{statistic_label}"
            )

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    return "犬ViTPose・" + "・".join(
        STAT_LABELS.get(
            part,
            METRIC_LABELS.get(
                part,
                part.replace(
                    "_",
                    " ",
                ),
            ),
        )
        for part in parts[1:]
    )


# ============================================================
# Input handling
# ============================================================


def normalize_header(
    header: object,
) -> str:
    """
    Normalize Excel header names.
    """

    if header is None:
        return ""

    return str(
        header
    ).strip().lower()


def normalize_result(
    value: object,
) -> int | None:
    """
    Convert result strictly to 0 or 1.
    """

    if value in (
        0,
        0.0,
        1,
        1.0,
    ):
        return int(value)

    # Robustness against Excel strings
    if isinstance(
        value,
        str,
    ):
        normalized = value.strip()

        if normalized == "0":
            return 0

        if normalized == "1":
            return 1

    return None


def load_input_tables(
    input_path: Path,
) -> dict[
    str,
    tuple[
        list[str],
        list[tuple],
    ],
]:
    """
    Load all requested input sheets.
    """

    if not input_path.exists():
        raise FileNotFoundError(
            f"入力Excelが見つかりません: {input_path}"
        )

    workbook = openpyxl.load_workbook(
        input_path,
        data_only=True,
        read_only=True,
    )

    tables: dict[
        str,
        tuple[
            list[str],
            list[tuple],
        ],
    ] = {}

    try:
        for sheet_name in INPUT_SHEET_NAMES:
            if sheet_name not in workbook.sheetnames:
                continue

            worksheet = workbook[sheet_name]

            rows = worksheet.iter_rows(
                values_only=True
            )

            try:
                first_row = next(rows)
            except StopIteration:
                continue

            headers = [
                normalize_header(value)
                for value in first_row
            ]

            header_set = set(headers)

            missing_required = (
                REQUIRED_META_COLUMNS
                - header_set
            )

            if missing_required:
                raise ValueError(
                    f"シート '{sheet_name}' に "
                    f"必須列がありません: "
                    f"{sorted(missing_required)}"
                )

            data_rows = list(rows)

            tables[sheet_name] = (
                headers,
                data_rows,
            )

    finally:
        workbook.close()

    if not tables:
        raise ValueError(
            "犬ViTPose入力Excelに対象シートがありません。"
        )

    return tables


def validate_sheet_headers(
    tables: dict[
        str,
        tuple[
            list[str],
            list[tuple],
        ],
    ],
) -> list[str]:
    """
    Verify that all input sheets have identical headers.
    """

    first_sheet = next(
        iter(tables)
    )

    reference_headers = tables[
        first_sheet
    ][0]

    for sheet_name, (
        headers,
        _,
    ) in tables.items():

        if headers != reference_headers:
            raise ValueError(
                "入力シート間でヘッダ構成が一致していません。\n"
                f"基準: {first_sheet}\n"
                f"不一致: {sheet_name}"
            )

    return reference_headers


def select_feature_columns(
    headers: list[str],
) -> list[tuple[int, str]]:
    """
    Select only dog_vitpose__* columns.
    """

    return [
        (
            index,
            header,
        )
        for index, header in enumerate(headers)
        if (
            header
            and header.startswith(
                DOG_VITPOSE_PREFIX
            )
            and header not in META_COLUMNS
            # 試行時間に関係する列は検定しない（2026-10-10, test_movella.is_time_feature）
            and not is_time_feature(header)
        )
    ]


def validate_feature_columns(
    feature_columns: list[tuple[int, str]],
) -> None:
    """
    Ensure dog ViTPose features exist.
    """

    if not feature_columns:
        raise ValueError(
            "dog_vitpose__ で始まる特徴量列が見つかりません。"
        )


# ============================================================
# Row filtering
# ============================================================


def filter_rows_by_condition(
    headers: list[str],
    data_rows: Sequence[tuple],
    condition: str,
) -> list[tuple]:
    """
    Filter input rows by phase condition.
    """

    if condition not in {
        "all",
        "phase1",
        "phase2",
        "phase3",
        "phase2,3",
    }:
        raise ValueError(
            f"未知の解析条件: {condition}"
        )

    result_index = headers.index(
        RESULT_COLUMN
    )

    phase_index = headers.index(
        "phase"
    )

    filtered: list[tuple] = []

    for row in data_rows:

        # Safety against malformed row length
        if (
            result_index >= len(row)
            or phase_index >= len(row)
        ):
            continue

        result_value = normalize_result(
            row[result_index]
        )

        if result_value is None:
            continue

        if condition == "all":
            filtered.append(row)
            continue

        phase = str(
            row[phase_index]
        ).strip().lower()

        if condition in {
            "phase1",
            "phase2",
            "phase3",
        }:
            if phase == condition:
                filtered.append(row)

            continue

        if condition == "phase2,3":
            if phase in {
                "phase2",
                "phase3",
            }:
                filtered.append(row)

    return filtered


# ============================================================
# FDR column utilities
# ============================================================


def _fdr_column_name(
    p_column: str,
) -> str:
    """
    p_MWU   -> FDR_q_MWU
    """

    if not p_column.startswith("p_"):
        raise ValueError(
            f"p値列ではありません: {p_column}"
        )

    return (
        f"FDR_q_{p_column[2:]}"
    )


def _sig_column_name(
    fdr_column: str,
) -> str:
    """
    FDR_q_MWU -> Sig_MWU_FDR05
    """

    if not fdr_column.startswith(
        "FDR_q_"
    ):
        raise ValueError(
            f"FDR列ではありません: {fdr_column}"
        )

    suffix = fdr_column[
        len("FDR_q_"):
    ]

    return (
        f"Sig_{suffix}_FDR05"
    )


def get_fdr_specs() -> list[
    tuple[
        str,
        str,
        str,
    ]
]:
    """
    Return FDR families.

    One independent BH family per test type within each
    individual output sheet.
    """

    specs: list[
        tuple[
            str,
            str,
            str,
        ]
    ] = []

    for entry in STATISTICAL_TESTS.values():

        if not (
            entry.primary
            or entry.secondary
        ):
            continue

        if entry.p_value_index is None:
            continue

        p_column = entry.columns[
            entry.p_value_index
        ]

        fdr_column = _fdr_column_name(
            p_column
        )

        sig_column = _sig_column_name(
            fdr_column
        )

        specs.append(
            (
                p_column,
                fdr_column,
                sig_column,
            )
        )

    return specs


def attach_fdr_columns(
    rows: list[dict[str, object]],
) -> None:
    """
    Apply BH-FDR independently for each registered FDR family.
    """

    for (
        p_column,
        fdr_column,
        sig_column,
    ) in get_fdr_specs():

        raw_p_values = [
            row.get(p_column)
            for row in rows
        ]

        q_values = bh_adjust(
            raw_p_values
        )

        for row, q_value in zip(
            rows,
            q_values,
        ):
            if q_value is None:
                row[fdr_column] = None
                row[sig_column] = None
            else:
                row[fdr_column] = float(
                    q_value
                )
                row[sig_column] = bool(
                    q_value <= FDR_ALPHA
                )


# ============================================================
# Statistical value formatting
# ============================================================


def format_stat_value(
    column: str,
    value: object,
) -> object:
    """
    Prepare a value for Excel.

    p/q values:
        Keep raw floating-point values.

    Other statistics:
        Round only for output representation.

    Statistical calculations themselves are NEVER performed
    on rounded values.
    """

    if value is None:
        return None

    if isinstance(
        value,
        str,
    ):
        return value

    if isinstance(
        value,
        (
            int,
            float,
            np.integer,
            np.floating,
        ),
    ):
        value_float = float(value)

        if not math.isfinite(
            value_float
        ):
            return None

        # p/q: preserve raw precision
        if (
            column.startswith("p_")
            or column.startswith("FDR_q_")
        ):
            return value_float

        # Effect sizes / statistics
        if column.endswith("_Delta"):
            return round(
                value_float,
                4,
            )

        return round(
            value_float,
            6,
        )

    return value


# ============================================================
# Build one feature result row
# ============================================================


def build_full_row(
    feature: str,
    values: Sequence[object],
    labels: Sequence[int],
    total_rows: int,
    phase_label: str,
    modality_label: str,
) -> dict[str, object]:
    """
    Build all statistics for one feature.
    """

    if len(values) != len(labels):
        raise ValueError(
            f"values と labels の長さが一致しません: "
            f"{len(values)} != {len(labels)}"
        )

    success_values = [
        value
        for value, label
        in zip(values, labels)
        if label == 1
    ]

    failure_values = [
        value
        for value, label
        in zip(values, labels)
        if label == 0
    ]

    success = finite_values(
        success_values
    )

    failure = finite_values(
        failure_values
    )

    n_success = len(success)
    n_failure = len(failure)

    n_total = (
        n_success + n_failure
    )

    missing_rate = (
        100.0
        * (
            total_rows
            - n_total
        )
        / total_rows
        if total_rows > 0
        else 100.0
    )

    # --------------------------------------------------------
    # Basic statistics
    # --------------------------------------------------------

    row: dict[str, object] = {
        "Feature": feature,
        "Feature Label": feature_label(
            feature
        ),
        "Category": CATEGORY_LABEL,
        "Phase": phase_label,
        "Modality": modality_label,

        "N_Total": (
            n_total
            if n_total > 0
            else None
        ),

        "Missing_Rate_Pct": rounded(
            missing_rate,
            2,
        ),

        "N_Success": (
            n_success
            if n_success > 0
            else None
        ),

        "N_Failure": (
            n_failure
            if n_failure > 0
            else None
        ),

        "Mean_Success": (
            round(
                float(np.mean(success)),
                6,
            )
            if n_success > 0
            else None
        ),

        "Std_Success": (
            round(
                float(
                    np.std(
                        success,
                        ddof=1,
                    )
                ),
                6,
            )
            if n_success >= 2
            else None
        ),

        "Mean_Failure": (
            round(
                float(np.mean(failure)),
                6,
            )
            if n_failure > 0
            else None
        ),

        "Std_Failure": (
            round(
                float(
                    np.std(
                        failure,
                        ddof=1,
                    )
                ),
                6,
            )
            if n_failure >= 2
            else None
        ),
    }

    # --------------------------------------------------------
    # Registered statistical tests
    # --------------------------------------------------------

    test_results = run_all_tests(
        success,
        failure,
    )

    for name, result_tuple in test_results.items():

        entry = STATISTICAL_TESTS[name]

        if len(result_tuple) != len(
            entry.columns
        ):
            raise RuntimeError(
                f"検定 '{name}' の戻り値の列数が一致しません。"
                f" expected={len(entry.columns)},"
                f" actual={len(result_tuple)}"
            )

        for column, value in zip(
            entry.columns,
            result_tuple,
        ):
            row[column] = format_stat_value(
                column,
                value,
            )

    return row


# ============================================================
# Output column construction
# ============================================================


def build_output_columns() -> list[str]:
    """
    Construct output columns in a fixed and reproducible order.
    """

    columns: list[str] = [
        "Feature",
        "Feature Label",
        "Category",
        "Phase",
        "Modality",
        "N_Total",
        "Missing_Rate_Pct",
        "N_Success",
        "N_Failure",
        "Mean_Success",
        "Std_Success",
        "Mean_Failure",
        "Std_Failure",

    ]

    for entry in STATISTICAL_TESTS.values():

        for index, column in enumerate(
            entry.columns
        ):
            columns.append(column)

            if (
                entry.p_value_index is not None
                and index == entry.p_value_index
            ):
                fdr_column = (
                    _fdr_column_name(
                        column
                    )
                )

                sig_column = (
                    _sig_column_name(
                        fdr_column
                    )
                )

                columns.append(
                    fdr_column
                )

                columns.append(
                    sig_column
                )

    # Prevent accidental duplicates
    if len(columns) != len(set(columns)):
        raise RuntimeError(
            "出力列に重複があります。"
        )

    return columns


# ============================================================
# Excel output helpers
# ============================================================


def style_header(
    worksheet,
) -> None:
    """
    Style only the header row.

    Deliberately does NOT style body cells.
    """

    for cell in worksheet[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HEADER_ALIGNMENT


def configure_sheet(
    worksheet,
    columns: list[str],
    master: bool = False,
) -> None:
    """
    Configure basic worksheet presentation.

    No full-sheet body styling.
    No full-sheet auto-fit.
    """

    style_header(
        worksheet
    )

    worksheet.freeze_panes = "A2"

    worksheet.auto_filter.ref = (
        worksheet.dimensions
    )

    # --------------------------------------------------------
    # Sensible fixed widths
    #
    # Avoid expensive full-cell auto-fit.
    # --------------------------------------------------------

    width_map: dict[str, int] = {
        "Feature": 50,
        "Feature Label": 45,
        "Category": 28,
        "Phase": 14,
        "Modality": 14,
        "N_Total": 10,
        "Missing_Rate_Pct": 16,
        "N_Success": 12,
        "N_Failure": 12,

        "Mean_Success": 15,
        "Std_Success": 15,
        "Mean_Failure": 15,
        "Std_Failure": 15,

        "U_MWU": 14,
        "p_MWU": 18,
        "FDR_q_MWU": 18,
        "Sig_MWU_FDR05": 16,
        "Cliffs_Delta": 16,
        "Magnitude_Cliff": 18,

    }

    if master:
        width_map["Source_Sheet"] = 32

    for index, column in enumerate(
        columns,
        start=1,
    ):
        column_letter = get_column_letter(
            index
        )

        width = width_map.get(
            column,
            14,
        )

        worksheet.column_dimensions[
            column_letter
        ].width = width

    worksheet.row_dimensions[1].height = 42


def excel_value(
    column: str,
    value: object,
) -> object:
    """
    Final Excel-safe value conversion.

    This function does NOT round p/q values.
    """

    if value is None:
        return None

    if isinstance(
        value,
        (
            np.integer,
            np.floating,
        ),
    ):
        value = value.item()

    if isinstance(
        value,
        float,
    ):
        if not math.isfinite(value):
            return None

    return value


def write_row(
    worksheet,
    row_dict: dict[str, object],
    columns: list[str],
    column_indices_requiring_scientific: set[int],
) -> None:
    """
    Append one result row and apply p/q number formatting immediately.

    This avoids a second full-sheet pass.
    """

    row_values = [
        excel_value(
            column,
            row_dict.get(column),
        )
        for column in columns
    ]

    worksheet.append(
        row_values
    )

    row_index = worksheet.max_row

    for column_index in (
        column_indices_requiring_scientific
    ):
        worksheet.cell(
            row=row_index,
            column=column_index,
        ).number_format = (
            SCIENTIFIC_FORMAT
        )


def get_scientific_column_indices(
    columns: Sequence[str],
) -> set[int]:
    """
    Return 1-based column indices of p/q columns.
    """

    return {
        index
        for index, column in enumerate(
            columns,
            start=1,
        )
        if (
            column.startswith("p_")
            or column.startswith("FDR_q_")
        )
    }


# ============================================================
# Workbook generation
# ============================================================


def create_output_workbook(
    input_tables: dict[
        str,
        tuple[
            list[str],
            list[tuple],
        ],
    ],
    headers: list[str],
    feature_columns: list[
        tuple[int, str]
    ],
) -> Workbook:
    """
    Build the complete output workbook.

    Important performance design:
    -----------------------------
    Master is created first and populated simultaneously with
    individual sheets. We do NOT traverse individual sheets
    again to construct Master.
    """

    workbook = Workbook()

    default_sheet = workbook.active

    workbook.remove(
        default_sheet
    )

    output_columns = build_output_columns()

    scientific_column_indices = (
        get_scientific_column_indices(
            output_columns
        )
    )

    # --------------------------------------------------------
    # Master
    # --------------------------------------------------------

    master = workbook.create_sheet(
        MASTER_SHEET_NAME,
        0,
    )

    master_columns = [
        "Source_Sheet",
        *output_columns,
    ]

    master.append(
        master_columns
    )

    # --------------------------------------------------------
    # Input metadata
    # --------------------------------------------------------

    result_index = headers.index(
        RESULT_COLUMN
    )

    total_features = len(
        feature_columns
    )

    total_jobs = (
        len(input_tables)
        * len(ANALYSIS_CONDITIONS)
    )

    completed_jobs = 0

    # --------------------------------------------------------
    # Process each camera / condition
    # --------------------------------------------------------

    for input_sheet_name, (
        input_headers,
        data_rows,
    ) in input_tables.items():

        print("-" * 72)
        print(
            f"Input sheet: {input_sheet_name}"
        )

        for condition in ANALYSIS_CONDITIONS:

            valid_rows = (
                filter_rows_by_condition(
                    input_headers,
                    data_rows,
                    condition,
                )
            )

            # ------------------------------------------------
            # Labels
            # ------------------------------------------------

            labels = [
                normalize_result(
                    row[result_index]
                )
                for row in valid_rows
            ]

            # The filter guarantees 0/1
            labels_int: list[int] = []

            for label in labels:
                if label is None:
                    raise RuntimeError(
                        "内部エラー: filter_rows_by_condition "
                        "を通過した行に無効なresultがあります。"
                    )

                labels_int.append(
                    int(label)
                )

            success_count = labels_int.count(
                1
            )

            failure_count = labels_int.count(
                0
            )

            output_sheet_name = (
                f"{SHEET_PREFIX}"
                f"{input_sheet_name}_"
                f"{condition.replace(',', '_')}"
            )

            if len(output_sheet_name) > 31:
                raise ValueError(
                    f"Excelシート名が31文字を超えています: "
                    f"{output_sheet_name}"
                )

            print(
                f"[{output_sheet_name}] "
                f"rows={len(valid_rows)}, "
                f"success={success_count}, "
                f"failure={failure_count}"
            )

            # ------------------------------------------------
            # Create output sheet
            # ------------------------------------------------

            worksheet = workbook.create_sheet(
                output_sheet_name
            )

            worksheet.append(
                output_columns
            )

            total_rows = len(
                valid_rows
            )

            # ------------------------------------------------
            # Feature analysis
            # ------------------------------------------------

            for feature_number, (
                feature_index,
                feature,
            ) in enumerate(
                feature_columns,
                start=1,
            ):

                values = [
                    row[feature_index]
                    if feature_index < len(row)
                    else None
                    for row in valid_rows
                ]

                result_row = build_full_row(
                    feature=feature,
                    values=values,
                    labels=labels_int,
                    total_rows=total_rows,
                    phase_label=condition,
                    modality_label=input_sheet_name,
                )

                # Store q-values only after ALL raw p-values
                # of this output sheet have been calculated.
                #
                # Therefore write is performed after the loop.
                # This section intentionally accumulates rows.
                #
                # For 2,200 features this is small enough and
                # vastly cheaper than cell-level styling.
                #
                # The list is created lazily.
                if feature_number == 1:
                    current_rows: list[
                        dict[str, object]
                    ] = []

                current_rows.append(
                    result_row
                )

                # Progress every 250 features
                if (
                    feature_number % 250 == 0
                    or feature_number
                    == total_features
                ):
                    print(
                        f"    feature "
                        f"{feature_number:,}/"
                        f"{total_features:,}",
                        end="\r",
                    )

            print()

            # ------------------------------------------------
            # FDR
            # ------------------------------------------------

            attach_fdr_columns(
                current_rows
            )

            # ------------------------------------------------
            # Write individual + Master
            # ------------------------------------------------

            for result_row in current_rows:

                write_row(
                    worksheet,
                    result_row,
                    output_columns,
                    scientific_column_indices,
                )

                # Master column indices are shifted by one.
                master_scientific_indices = {
                    index + 1
                    for index
                    in scientific_column_indices
                }

                master_row_values = [
                    input_sheet_name
                    + "_"
                    + condition
                ]

                master_row_values.extend(
                    [
                        excel_value(
                            column,
                            result_row.get(
                                column
                            ),
                        )
                        for column in output_columns
                    ]
                )

                master.append(
                    master_row_values
                )

                master_row_index = (
                    master.max_row
                )

                for column_index in (
                    master_scientific_indices
                ):
                    master.cell(
                        row=master_row_index,
                        column=column_index,
                    ).number_format = (
                        SCIENTIFIC_FORMAT
                    )

            # Explicitly release per-sheet rows
            del current_rows

            completed_jobs += 1

            print(
                f"Completed "
                f"{completed_jobs}/{total_jobs}: "
                f"{output_sheet_name}"
            )

    # --------------------------------------------------------
    # Sheet configuration
    # --------------------------------------------------------

    print()
    print(
        "Applying lightweight worksheet formatting..."
    )

    configure_sheet(
        master,
        master_columns,
        master=True,
    )

    for worksheet in workbook.worksheets:
        if worksheet.title == MASTER_SHEET_NAME:
            continue

        configure_sheet(
            worksheet,
            output_columns,
            master=False,
        )

    # --------------------------------------------------------
    # Workbook properties
    # --------------------------------------------------------

    workbook.properties.creator = (
        "CRONOS"
    )

    workbook.properties.title = (
        "Dog ViTPose Statistical Analysis"
    )

    workbook.properties.subject = (
        "Mann-Whitney U, Cliff's delta, "
        "and BH-FDR"
    )

    return workbook


# ============================================================
# Safe save
# ============================================================


def save_workbook_atomic(
    workbook: Workbook,
    output_path: Path,
) -> None:
    """
    Save to a temporary .xlsx and atomically replace the target.

    This prevents an existing output workbook from being destroyed
    if serialization fails halfway through.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            prefix="vitpose_tmp_",
            suffix=".xlsx",
            dir=output_path.parent,
            delete=False,
        ) as temporary_file:

            temporary_path = Path(
                temporary_file.name
            )

        print(
            f"Saving temporary workbook: "
            f"{temporary_path}"
        )

        workbook.save(
            temporary_path
        )

        # Ensure data reaches the filesystem.
        try:
            with open(
                temporary_path,
                "rb",
            ) as file_handle:
                os.fsync(
                    file_handle.fileno()
                )
        except OSError:
            # fsync failure is not necessarily fatal on all FS.
            pass

        # Atomic replacement on same filesystem.
        os.replace(
            temporary_path,
            output_path,
        )

        temporary_path = None

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            try:
                temporary_path.unlink()
            except OSError:
                pass


# ============================================================
# Main
# ============================================================


def run() -> None:
    """
    Execute complete dog ViTPose statistical analysis.
    """

    print("=" * 72)
    print(
        "CRONOS - Dog ViTPose statistical analysis"
    )
    print("=" * 72)

    print(
        f"Input : {INPUT_EXCEL}"
    )

    print(
        f"Output: {OUTPUT_EXCEL}"
    )

    print()

    # --------------------------------------------------------
    # 1. Load input
    # --------------------------------------------------------

    print(
        "Loading input workbook..."
    )

    input_tables = load_input_tables(
        INPUT_EXCEL
    )

    print(
        "Loaded sheets:",
        ", ".join(
            input_tables.keys()
        ),
    )

    # --------------------------------------------------------
    # 2. Validate headers
    # --------------------------------------------------------

    print(
        "Validating input headers..."
    )

    headers = validate_sheet_headers(
        input_tables
    )

    feature_columns = (
        select_feature_columns(
            headers
        )
    )

    validate_feature_columns(
        feature_columns
    )

    print(
        f"Detected dog ViTPose features: "
        f"{len(feature_columns):,}"
    )

    print()

    # --------------------------------------------------------
    # 3. Create workbook
    # --------------------------------------------------------

    workbook = create_output_workbook(
        input_tables=input_tables,
        headers=headers,
        feature_columns=feature_columns,
    )

    # --------------------------------------------------------
    # 4. Save
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print(
        "Writing final Excel workbook..."
    )

    save_workbook_atomic(
        workbook,
        OUTPUT_EXCEL,
    )

    workbook.close()

    print()
    print("=" * 72)
    print(
        "Completed successfully."
    )
    print(
        f"Saved: {OUTPUT_EXCEL}"
    )
    print("=" * 72)


# ============================================================
# Entry point
# ============================================================


if __name__ == "__main__":
    run()