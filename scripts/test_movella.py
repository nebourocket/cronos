from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font
from scipy import special, stats


# ============================================================
# Movella DOT (IMU) 特徴量に対する 0/1 群間統計検定
# ============================================================
#
# 本スクリプトでは、各 movella__... 特徴量について
#
#   Mann-Whitney U + Cliff's delta + BH-FDR
#
# を実施する。
#
# 解析単位:
#   1行 = 1 (session, phase)
#
# 注意:
#   同一 session が複数 phase に出現するため、
#   観測値間に依存性があり得る（擬似反復）。
#   本スクリプトは探索的解析を目的とし、
#   最終的な確認解析では session をランダム効果とした
#   Mixed-Effects Model 等を検討する。
#
# test_vitpose.py と同じ規則性で動作する。
# 出力先は test_vitpose.py と共通の
#   output/statistical_tests.xlsx
# とし、既存シートは保持したまま movella 用シートを追加する。
# Master シートは全individual sheet を縦結合して再構築する。
#
# FDR:
#   同じ output sheet 内の全 feature の p_MWU を
#   BH-FDR で補正する。
#
# p値:
#   内部では生の float 値を保持する。
#   BH-FDRにも丸め前の生 p 値を使用する。
#   Excel表示時のみ number_format により指数表記する。
#
# ============================================================


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_EXCEL = BASE_DIR / "data/output/movella_dot.xlsx"
OUTPUT_EXCEL = BASE_DIR / "data/output/test_movella_dot.xlsx"

# 入力 Excel の対象シート
INPUT_SHEET_NAMES: list[str] = [
    "movella_dot",
]

# 解析条件
#
# Primary:
#   phase2,3
#
# Secondary:
#   phase1 / phase2 / phase3
#
# Exploratory:
#   all
#
ANALYSIS_SHEETS: list[str] = [
    "phase2,3",
    "phase1",
    "phase2",
    "phase3",
    "all",
]

# 0 / 1 ラベル列
RESULT_COLUMN = "result"

# 必須メタ列
REQUIRED_META_COLUMNS: set[str] = {
    "session",
    "phase",
    "result",
}

# 検定対象外の列
META_COLUMNS: set[str] = {
    "session",
    "phase",
    "result",
    "source_file",
    "status",
}

# Movella DOT 特徴量 prefix
MOVELLA_PREFIX = "movella__"

# 出力シート prefix
SHEET_PREFIX = "movella_dot_"

# Master sheet
MASTER_SHEET_NAME = "Master"

# Category label
CATEGORY_LABEL = "Movella_DOT_IMU"

# FDR significance threshold
FDR_ALPHA = 0.05

# Cliff's delta magnitude thresholds
CLIFF_SMALL = 0.147
CLIFF_MEDIUM = 0.330
CLIFF_LARGE = 0.474

# Excel p/q 値の表示形式
SCIENTIFIC_FORMAT = "0.00E+00"


# ============================================================
# Excel Style
# ============================================================

DATA_FONT = Font(
    name="Segoe UI",
    size=10,
)

HEADER_FONT = Font(
    name="Segoe UI",
    size=10,
    bold=True,
)

DATA_ALIGNMENT = Alignment(
    horizontal="center",
    vertical="center",
)

HEADER_ALIGNMENT = Alignment(
    horizontal="center",
    vertical="center",
)


# ============================================================
# Block 1: Numerical helpers
# ============================================================


def finite_values(values: Iterable[object]) -> np.ndarray:
    """
    Excel列から有限な数値だけを float64 ndarray として抽出する。

    None / 文字列 / 変換失敗 / NaN / ±Inf は除外する。
    """
    converted: list[float] = []

    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue

        if math.isfinite(number):
            converted.append(number)

    return np.asarray(converted, dtype=np.float64)


def rounded(
    value: float | None,
    digits: int = 6,
) -> float | None:
    """
    有限値のみ指定桁数に丸める。
    """
    if value is None:
        return None

    if not np.isfinite(value):
        return None

    return round(float(value), digits)


def bh_adjust(
    p_values: list[float | None],
) -> list[float | None]:
    """
    Benjamini-Hochberg 法による FDR 補正。

    注意:
        入力p値は必ず生値を渡す。
        丸めたp値を渡してはいけない。

    None / 非有限値は補正対象から除外し、
    元位置には None を返す。
    """
    valid = [
        (index, float(value))
        for index, value in enumerate(p_values)
        if value is not None and np.isfinite(value)
    ]

    if not valid:
        return [None] * len(p_values)

    # p値昇順
    order = np.argsort(
        [value for _, value in valid],
        kind="mergesort",
    )

    sorted_p = np.asarray(
        [valid[index][1] for index in order],
        dtype=np.float64,
    )

    n = len(sorted_p)

    ranks = np.arange(
        1,
        n + 1,
        dtype=np.float64,
    )

    # BH:
    # q_i = p_i * n / rank_i
    adjusted = sorted_p * n / ranks

    # 単調性制約
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]

    adjusted = np.clip(
        adjusted,
        0.0,
        1.0,
    )

    result: list[float | None] = [None] * len(p_values)

    for sorted_position, valid_position in enumerate(order):
        original_index = valid[valid_position][0]
        result[original_index] = float(adjusted[sorted_position])

    return result


# ============================================================
# Block 2: Mann-Whitney U + Cliff's delta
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
    Mann-Whitney U 検定（両側）と Cliff's delta。

    Returns:
        (
            U_statistic,
            p_value,
            cliffs_delta,
            magnitude_label,
        )

    U:
        success側のMann-Whitney U統計量。

    Cliff's delta:
        δ = 2U / (n_success * n_failure) - 1

    符号:
        δ > 0 -> success の値が failure より大きい傾向
        δ < 0 -> success の値が failure より小さい傾向
        δ = 0 -> 順序関係に差なし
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

        u_stat = float(result.statistic)

        p_value = float(result.pvalue)

        cliffs_delta = 2.0 * u_stat / (ns * nf) - 1.0

        abs_delta = abs(cliffs_delta)

        if abs_delta >= CLIFF_LARGE:
            magnitude = "Large"

        elif abs_delta >= CLIFF_MEDIUM:
            magnitude = "Medium"

        elif abs_delta >= CLIFF_SMALL:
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
    """
    1つの統計検定を表す登録情報。
    """

    fn: Callable[
        [np.ndarray, np.ndarray],
        tuple,
    ]

    columns: tuple[str, ...]

    p_value_index: int | None

    short_name: str

    primary: bool = False

    secondary: bool = False

    diagnostic: bool = False


STATISTICAL_TESTS: dict[
    str,
    Statistic,
] = {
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
    登録済みの全検定を実行する。
    """
    return {
        name: entry.fn(
            success,
            failure,
        )
        for name, entry in STATISTICAL_TESTS.items()
    }


# ============================================================
# Feature labels
# ============================================================

# --------------------------------------------------------
# 基本統計量
# --------------------------------------------------------

MOVELLA_STAT_LABELS: dict[str, str] = {
    "mean": "平均",
    "std": "標準偏差",
    "min": "最小値",
    "max": "最大値",
    "range": "範囲",
    "median": "中央値",
    "rms": "RMS",
    "q05": "5パーセンタイル",
    "q25": "25パーセンタイル",
    "q75": "75パーセンタイル",
    "q95": "95パーセンタイル",
    "iqr": "四分位範囲",
    "mad": "中央絶対偏差",
    "skew": "歪度",
    "kurtosis": "尖度",
}


# --------------------------------------------------------
# 時間基準 / タイムスタンプ品質
# --------------------------------------------------------

MOVELLA_TIMEBASE_LABELS: dict[str, str] = {
    "n_frames": "解析フレーム数",
    "sample_rate_hz": "解析サンプルレート",
    "meta_output_rate_hz": "メタ設定OutputRate",
    "timestamp_measured_rate_hz": "タイムスタンプ実測レート",
    "sample_time_fine_tick_sec": "SampleTimeFine 1tick秒",
    "timestamp_consistent_with_output_rate": "タイムスタンプとOutputRate一致",
    "timebase_warning": "タイムベース警告",
    "duration_sec": "解析時間長",
    "dt_mean_sec": "dt平均",
    "dt_std_sec": "dt標準偏差",
    "dt_cv": "dt変動係数",
    "dt_median_sec": "dt中央値",
    "dt_large_gap_ratio": "dt大ギャップ比",
}


# --------------------------------------------------------
# タイムスタンプ品質
# --------------------------------------------------------

MOVELLA_TIMESTAMP_QUALITY_LABELS: dict[str, str] = {
    "timestamp_nan_ratio": "タイムスタンプNaN比",
    "n_duplicate_timestamp": "重複タイムスタンプ数",
    "n_negative_timestamp_diff": "負のタイムスタンプ差分数",
    "n_invalid_timestamp_dt": "不正dt数",
}


# --------------------------------------------------------
# データ品質
# --------------------------------------------------------

MOVELLA_DATA_QUALITY_LABELS: dict[str, str] = {
    "acc_nan_ratio": "加速度NaN比",
    "quat_nan_ratio": "クォータニオンNaN比",
}


# --------------------------------------------------------
# クォータニオン品質
# --------------------------------------------------------

MOVELLA_QUAT_QUALITY_LABELS: dict[str, str] = {
    "quat_norm_mean": "クォータニオンノルム平均",
    "quat_norm_std": "クォータニオンノルム標準偏差",
    "quat_norm_max_deviation": "クォータニオンノルム最大偏差",
    "quat_invalid_ratio": "クォータニオン無効比",
    "quat_bad_norm_ratio": "クォータニオン規格外比",
}


# --------------------------------------------------------
# Status
# --------------------------------------------------------

MOVELLA_STATUS_LABELS: dict[str, str] = {
    "status_nonzero_ratio": "Status非ゼロ比",
    "status_clip_acc_x_ratio": "加速度クリッピングX比",
    "status_clip_acc_y_ratio": "加速度クリッピングY比",
    "status_clip_acc_z_ratio": "加速度クリッピングZ比",
    "status_clip_gyro_x_ratio": "角速度クリッピングX比",
    "status_clip_gyro_y_ratio": "角速度クリッピングY比",
    "status_clip_gyro_z_ratio": "角速度クリッピングZ比",
    "status_clip_mag_x_ratio": "磁力計クリッピングX比",
    "status_clip_mag_y_ratio": "磁力計クリッピングY比",
    "status_clip_mag_z_ratio": "磁力計クリッピングZ比",
}


# --------------------------------------------------------
# Activity bout
# --------------------------------------------------------

MOVELLA_ACTIVITY_LABELS: dict[str, str] = {
    "active_ratio": "活動比",
    "stationary_ratio": "静止比",
    "n_activity_bouts": "活動区間数",
    "n_activity_onset": "活動開始数",
    "n_activity_offset": "活動終了数",
    "mean_activity_duration_sec": "活動区間平均長",
    "median_activity_duration_sec": "活動区間中央値長",
    "max_activity_duration_sec": "活動区間最大長",
    "mean_rest_duration_sec": "静止区間平均長",
    "median_rest_duration_sec": "静止区間中央値長",
    "max_rest_duration_sec": "静止区間最大長",
}


# --------------------------------------------------------
# 軸ラベル
# --------------------------------------------------------

MOVELLA_ACC_AXIS_LABELS: dict[str, str] = {
    "x": "X軸",
    "y": "Y軸",
    "z": "Z軸",
}

MOVELLA_EULER_AXIS_LABELS: dict[str, str] = {
    "yaw": "ヨー角",
    "pitch": "ピッチ角",
    "roll": "ロール角",
}

MOVELLA_QUAT_COMP_LABELS: dict[str, str] = {
    "w": "W成分",
    "x": "X成分",
    "y": "Y成分",
    "z": "Z成分",
}


# --------------------------------------------------------
# 加速度派生量 (magnitude / horizontal / vertical)
# --------------------------------------------------------

MOVELLA_ACC_DERIVED_LABELS: dict[str, str] = {
    "magnitude": "合成",
    "horizontal": "水平方向",
    "vertical": "垂直方向",
}


# --------------------------------------------------------
# SMA / crest factor / impulse / zcr / V/H 比
# --------------------------------------------------------

MOVELLA_ACC_SCALAR_LABELS: dict[str, str] = {
    "sma": "平均信号振幅 (SMA)",
    "crest_factor": "クレストファクタ",
    "impulse": "インパルス",
    "zcr": "ゼロ交差率",
    "vertical_horizontal_rms_ratio": "垂直/水平 RMS比",
    "vertical_energy_ratio": "垂直方向エネルギー比",
}


# --------------------------------------------------------
# 加速度 PCA
# --------------------------------------------------------

MOVELLA_ACC_PCA_LABELS: dict[str, str] = {
    "pc1_evr": "PC1 寄与率",
    "pc2_evr": "PC2 寄与率",
    "pc3_evr": "PC3 寄与率",
    "pc1_eig": "PC1 固有値",
    "pc2_eig": "PC2 固有値",
    "pc3_eig": "PC3 固有値",
    "anisotropy_13": "異方性 (PC1/PC3)",
}


# --------------------------------------------------------
# 加速度 軸間相関
# --------------------------------------------------------

MOVELLA_ACC_CORR_LABELS: dict[str, str] = {
    "corr_xy": "XY相関",
    "corr_yz": "YZ相関",
    "corr_zx": "ZX相関",
    "max_abs_corr": "軸間最大絶対相関",
    "mean_abs_corr": "軸間平均絶対相関",
}


# --------------------------------------------------------
# 加速度 スペクトル
# --------------------------------------------------------

MOVELLA_ACC_SPECTRAL_LABELS: dict[str, str] = {
    "dominant_freq_hz": "dominant_freq_hz",
    "spectral_entropy": "スペクトルエントロピー",
    "spectral_centroid_hz": "スペクトル重心",
    "spectral_bandwidth_hz": "スペクトル帯域幅",
    "peak_power_ratio": "ピークパワー比",
}


# --------------------------------------------------------
# 加速度 ピーク
# --------------------------------------------------------

MOVELLA_ACC_PEAK_LABELS: dict[str, str] = {
    "peak_count": "ピーク数",
    "peak_rate_per_sec": "ピーク頻度",
    "mean_prominence": "平均プロミネンス",
    "mean_peak_height": "平均ピーク高",
    "mean_peak_distance_sec": "平均ピーク間隔",
    "mean_peak_width_sec": "平均ピーク幅",
    "median_peak_width_sec": "ピーク幅中央値",
    "max_peak_width_sec": "ピーク幅最大値",
}


# --------------------------------------------------------
# 加速度 ウィンドウ変動性
# --------------------------------------------------------

MOVELLA_ACC_WINDOW_LABELS: dict[str, str] = {
    "n_windows": "ウィンドウ数",
    "window_rms_mean": "ウィンドウRMS平均",
    "window_rms_std": "ウィンドウRMS標準偏差",
    "window_rms_cv": "ウィンドウRMS変動係数",
    "window_rms_min": "ウィンドウRMS最小値",
    "window_rms_max": "ウィンドウRMS最大値",
}


# --------------------------------------------------------
# 加速度 自己相関
# --------------------------------------------------------

MOVELLA_ACC_AUTOCORR_LABELS: dict[str, str] = {
    "autocorr_period_sec": "自己相関周期",
    "autocorr_peak_value": "自己相関ピーク値",
}


# --------------------------------------------------------
# 加速度 バンドパワー
# --------------------------------------------------------

MOVELLA_ACC_BAND_POWER_LABELS: dict[str, str] = {
    "power_0p5_3hz": "バンドパワー 0.5-3 Hz",
    "power_3_8hz": "バンドパワー 3-8 Hz",
    "power_8_20hz": "バンドパワー 8-20 Hz",
}


# --------------------------------------------------------
# 加速度 サンプルエントロピー
# --------------------------------------------------------

MOVELLA_ACC_ENTROPY_LABELS: dict[str, str] = {
    "sample_entropy": "サンプルエントロピー",
}


# --------------------------------------------------------
# 角速度 / 角ジャーク / 全角変位
# --------------------------------------------------------

MOVELLA_ANGULAR_LABELS: dict[str, str] = {
    "total_angular_displacement_rad": "全角変位",
}


def feature_label(
    feature: str,
) -> str:
    """
    movella__... の特徴量名を日本語表示ラベルへ変換する。
    """
    parts = feature.strip().lower().split("__")

    if len(parts) < 2 or parts[0] != "movella":
        return feature

    # --------------------------------------------------------
    # 4要素 (基本):
    #
    # movella__<group>__<key>__<stat>
    #
    # 例:
    #   movella__acc_x__mean
    #   movella__acc_magnitude__std
    #   movella__jerk_y__std
    #   movella__euler_yaw__mean
    #   movella__quat_w__std
    #   movella__angular_velocity_x__mean
    #   movella__angular_jerk_magnitude__mean
    # --------------------------------------------------------

    if len(parts) >= 4:
        first = parts[1]
        second = parts[2]
        third = parts[3]

        statistic_label = MOVELLA_STAT_LABELS.get(
            third,
            third,
        )

        # ================================================
        # 加速度 (軸 / 派生)
        # ================================================

        if first == "acc":
            # 軸加速度
            if second in MOVELLA_ACC_AXIS_LABELS:
                axis_label = MOVELLA_ACC_AXIS_LABELS[second]

                return (
                    f"Movella DOT・"
                    f"加速度{axis_label}"
                    f"・{statistic_label}"
                )

            # 派生加速度 (magnitude / horizontal / vertical)
            if second in MOVELLA_ACC_DERIVED_LABELS:
                derived_label = MOVELLA_ACC_DERIVED_LABELS[second]

                return (
                    f"Movella DOT・"
                    f"{derived_label}加速度"
                    f"・{statistic_label}"
                )

        # ================================================
        # ジャーク (軸 / 合成)
        # ================================================

        if first == "jerk":
            if second in MOVELLA_ACC_AXIS_LABELS:
                axis_label = MOVELLA_ACC_AXIS_LABELS[second]

                return (
                    f"Movella DOT・"
                    f"ジャーク{axis_label}"
                    f"・{statistic_label}"
                )

            if second == "magnitude":
                return (
                    f"Movella DOT・"
                    f"合成ジャーク"
                    f"・{statistic_label}"
                )

        # ================================================
        # オイラー角
        # ================================================

        if first == "euler":
            if second in MOVELLA_EULER_AXIS_LABELS:
                axis_label = MOVELLA_EULER_AXIS_LABELS[second]

                return (
                    f"Movella DOT・"
                    f"{axis_label}"
                    f"・{statistic_label}"
                )

        # ================================================
        # クォータニオン成分
        # ================================================

        if first == "quat":
            if second in MOVELLA_QUAT_COMP_LABELS:
                comp_label = MOVELLA_QUAT_COMP_LABELS[second]

                return (
                    f"Movella DOT・"
                    f"クォータニオン{comp_label}"
                    f"・{statistic_label}"
                )

        # ================================================
        # 角速度
        # ================================================

        if first == "angular":
            if second == "velocity" and third_argument_is_velocity_axis(parts):
                axis_label = MOVELLA_ACC_AXIS_LABELS[parts[3]]

                return (
                    f"Movella DOT・"
                    f"角速度{axis_label}"
                    f"・{MOVELLA_STAT_LABELS.get(parts[4], parts[4])}"
                )

            if second == "jerk":
                # angular_jerk_magnitude__<stat>
                return (
                    f"Movella DOT・"
                    f"合成角ジャーク"
                    f"・{statistic_label}"
                )

        # ================================================
        # 上記いずれにも該当しない場合
        # ================================================

        return (
            "Movella DOT・"
            + "・".join(
                MOVELLA_STAT_LABELS.get(
                    part,
                    part.replace(
                        "_",
                        " ",
                    ),
                )
                for part in parts[1:]
            )
        )

    # --------------------------------------------------------
    # 3要素:
    #
    # movella__<group>__<key>
    # --------------------------------------------------------

    if len(parts) >= 3:
        first = parts[1]
        second = parts[2]

        # ================================================
        # 加速度 (派生 + 特殊スカラー)
        # ================================================

        if first == "acc":
            # 派生 (magnitude / horizontal / vertical) は
            # 4要素側で処理済みだが、稀に 3要素が来る場合に備える
            if second in MOVELLA_ACC_DERIVED_LABELS:
                return (
                    f"Movella DOT・"
                    f"{MOVELLA_ACC_DERIVED_LABELS[second]}加速度"
                )

            # 派生 + 特殊スカラー
            if (
                len(parts) >= 4
                and second in MOVELLA_ACC_DERIVED_LABELS
            ):
                third = parts[3]

                # magnitude + SMA / crest / impulse / zcr
                scalar_label = MOVELLA_ACC_SCALAR_LABELS.get(
                    third,
                    third,
                )

                return (
                    f"Movella DOT・"
                    f"{MOVELLA_ACC_DERIVED_LABELS[second]}加速度・"
                    f"{scalar_label}"
                )

        # ================================================
        # movella__<group>__<key> 単純形
        # ================================================

        key_label = (
            MOVELLA_TIMEBASE_LABELS.get(
                second,
                MOVELLA_TIMESTAMP_QUALITY_LABELS.get(
                    second,
                    MOVELLA_DATA_QUALITY_LABELS.get(
                        second,
                        MOVELLA_QUAT_QUALITY_LABELS.get(
                            second,
                            MOVELLA_STATUS_LABELS.get(
                                second,
                                MOVELLA_ACTIVITY_LABELS.get(
                                    second,
                                    MOVELLA_ANGULAR_LABELS.get(
                                        second,
                                        second.replace(
                                            "_",
                                            " ",
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
        )

        if first in {
            "sample_rate",
            "dt",
            "duration",
            "timestamp",
            "timebase",
        }:
            return f"Movella DOT・{key_label}"

        if first == "acc":
            # 加速度の特殊キー
            if second in MOVELLA_ACC_SCALAR_LABELS:
                return (
                    f"Movella DOT・加速度・"
                    f"{MOVELLA_ACC_SCALAR_LABELS[second]}"
                )

            # PCA
            if second in MOVELLA_ACC_PCA_LABELS:
                return (
                    f"Movella DOT・加速度・"
                    f"{MOVELLA_ACC_PCA_LABELS[second]}"
                )

            # 軸間相関
            if second in MOVELLA_ACC_CORR_LABELS:
                return (
                    f"Movella DOT・加速度・"
                    f"{MOVELLA_ACC_CORR_LABELS[second]}"
                )

            # スペクトル
            if second in MOVELLA_ACC_SPECTRAL_LABELS:
                return (
                    f"Movella DOT・加速度・"
                    f"{MOVELLA_ACC_SPECTRAL_LABELS[second]}"
                )

            # ピーク
            if second in MOVELLA_ACC_PEAK_LABELS:
                return (
                    f"Movella DOT・合成加速度・"
                    f"{MOVELLA_ACC_PEAK_LABELS[second]}"
                )

            # ウィンドウ
            if second in MOVELLA_ACC_WINDOW_LABELS:
                return (
                    f"Movella DOT・合成加速度・"
                    f"{MOVELLA_ACC_WINDOW_LABELS[second]}"
                )

            # 自己相関
            if second in MOVELLA_ACC_AUTOCORR_LABELS:
                return (
                    f"Movella DOT・合成加速度・"
                    f"{MOVELLA_ACC_AUTOCORR_LABELS[second]}"
                )

            # エントロピー
            if second in MOVELLA_ACC_ENTROPY_LABELS:
                return (
                    f"Movella DOT・合成加速度・"
                    f"{MOVELLA_ACC_ENTROPY_LABELS[second]}"
                )

            return f"Movella DOT・加速度・{key_label}"

        return f"Movella DOT・{key_label}"

    # --------------------------------------------------------
    # 2要素:
    #
    # movella__<key>
    # --------------------------------------------------------

    if len(parts) >= 2:
        key = parts[1]

        key_label = (
            MOVELLA_TIMEBASE_LABELS.get(
                key,
                MOVELLA_TIMESTAMP_QUALITY_LABELS.get(
                    key,
                    MOVELLA_DATA_QUALITY_LABELS.get(
                        key,
                        MOVELLA_QUAT_QUALITY_LABELS.get(
                            key,
                            MOVELLA_STATUS_LABELS.get(
                                key,
                                MOVELLA_ACTIVITY_LABELS.get(
                                    key,
                                    MOVELLA_ANGULAR_LABELS.get(
                                        key,
                                        key.replace(
                                            "_",
                                            " ",
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
        )

        return f"Movella DOT・{key_label}"

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    return feature


def third_argument_is_velocity_axis(
    parts: list[str],
) -> bool:
    """
    角速度 (angular_velocity_x__<stat>) の判定用。
    """
    return (
        len(parts) >= 5
        and parts[3] in MOVELLA_ACC_AXIS_LABELS
    )


# ============================================================
# Input handling
# ============================================================


def normalize_header(
    header: object,
) -> str:
    """
    Excelヘッダを正規化する。

    例:
        " result " -> "result"
        "Phase "   -> "phase"
    """
    if header is None:
        return ""

    return str(header).strip().lower()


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
    入力Excelを読み込む。

    INPUT_SHEET_NAMES に指定されたシート名を探す。
    指定名で単一または複数の独立シートが存在する場合はそのまま読み込む。
    もし指定名のシートが無く連番分割シート（例: audio_tamago_01, audio_tamago_02...）
    が存在する場合は、行を結合（各行のメタ列をキーにして横結合、または同順行を横結合）して
    1つのテーブルとして統合して返す。

    Returns:
        {
            sheet_name:
                (
                    headers,
                    data_rows,
                )
        }
    """
    if not input_path.exists():
        raise FileNotFoundError(f"入力Excelが見つかりません: {input_path}")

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

    for name in INPUT_SHEET_NAMES:
        if name in workbook.sheetnames:
            worksheet = workbook[name]
            rows = list(worksheet.iter_rows(values_only=True))
            if rows:
                headers = [normalize_header(value) for value in rows[0]]
                tables[name] = (headers, rows[1:])
        else:
            # 連番分割シート (例: name_01, name_02, ...)
            part_sheets = sorted([
                s for s in workbook.sheetnames
                if s.startswith(f"{name}_") and s[len(name)+1:].isdigit()
            ])
            if part_sheets:
                combined_headers: list[str] = []
                combined_data: list[list[object]] = []
                for idx, ps in enumerate(part_sheets):
                    ws = workbook[ps]
                    part_rows = list(ws.iter_rows(values_only=True))
                    if not part_rows:
                        continue
                    p_headers = [normalize_header(v) for v in part_rows[0]]
                    p_data = part_rows[1:]
                    if idx == 0:
                        combined_headers = list(p_headers)
                        combined_data = [list(r) for r in p_data]
                    else:
                        # 2枚目以降はメタ列以外の特徴量列を追加
                        meta_cols = {
                            "session", "phase", "result", "result_raw",
                            "modality", "source_file", "source_file_count",
                            "status", "error"
                        }
                        feat_indices = [
                            i for i, h in enumerate(p_headers)
                            if h not in meta_cols
                        ]
                        for i in feat_indices:
                            combined_headers.append(p_headers[i])
                        for row_idx, r in enumerate(p_data):
                            if row_idx < len(combined_data):
                                for i in feat_indices:
                                    combined_data[row_idx].append(r[i] if i < len(r) else None)
                if combined_headers:
                    tables[name] = (
                        combined_headers,
                        [tuple(r) for r in combined_data],
                    )

    # 万が一指定名で一致しない場合は全シートを探索
    if not tables:
        for sheet_name in workbook.sheetnames:
            if sheet_name in {"Metadata", "QC"}:
                continue
            worksheet = workbook[sheet_name]
            rows = list(worksheet.iter_rows(values_only=True))
            if not rows:
                continue
            headers = [normalize_header(value) for value in rows[0]]
            if REQUIRED_META_COLUMNS - set(headers):
                continue
            tables[sheet_name] = (headers, rows[1:])

    workbook.close()

    if not tables:
        raise ValueError(f"入力Excel ({input_path.name}) に対象シートがありません。")

    return tables


# 試行時間に関係する列（2026-10-10: 検定に入れない. ユーザー指定・絶対）.
# 失敗試行は約 1.5 倍長いので, 試行の長さ・フレーム数・標本数・回数・区間の長さ・二乗和・合計は
# 長さだけで差が出る. P 波の持続時間（p_duration_ms）や重み付き平均（duration_weighted）・
# SCR の回復時間のような「試行の長さではない時間」は残す.
from time_features import TIME_FEATURE_PATTERN, is_time_feature  # noqa: E402  （共通の定義）


def without_time_features(select: Callable[[list[str]], list[tuple[int, str]]]):
    """列選びの関数を包み, 試行時間に関係する列を除く."""

    def wrapped(headers: list[str]) -> list[tuple[int, str]]:
        return [(i, h) for i, h in select(headers) if not is_time_feature(h)]

    return wrapped


def select_feature_columns(
    headers: list[str],
) -> list[tuple[int, str]]:
    """
    movella__ で始まる特徴量列だけを選択する（試行時間に関係する列は除く）。
    """
    return [
        (
            index,
            header,
        )
        for index, header in enumerate(headers)
        if (
            header
            and header.startswith(MOVELLA_PREFIX)
            and header not in META_COLUMNS
            and not is_time_feature(header)
        )
    ]


# ============================================================
# Row filtering
# ============================================================


def normalize_result(
    value: object,
) -> int | None:
    """
    result を厳密に 0 / 1 へ変換する。
    """
    if value in (
        0,
        0.0,
        1,
        1.0,
    ):
        return int(value)

    return None


def filter_rows_by_condition(
    headers: list[str],
    data_rows: list[tuple],
    condition: str,
) -> list[tuple]:
    """
    指定した phase 条件に従って行を抽出する。

    条件:
        all
        phase1
        phase2
        phase3
        phase2,3
    """
    result_index = headers.index(RESULT_COLUMN)

    phase_index = headers.index("phase")

    filtered: list[tuple] = []

    for row in data_rows:
        result_value = normalize_result(row[result_index])

        # result が 0/1 以外なら除外
        if result_value is None:
            continue

        phase = str(row[phase_index]).strip().lower()

        if condition == "all":
            filtered.append(row)
            continue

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

            continue

        raise ValueError(f"未知の解析条件: {condition}")

    return filtered


# ============================================================
# Value formatting
# ============================================================


def format_stat_value(
    column: str,
    value: object,
) -> object:
    """
    Excelに保存する統計値を整形する。

    重要:
        p値 / q値は丸めない。

    その他の統計量:
        基本4桁 or 6桁。

    注意:
        これは内部計算精度よりも
        「Excelに保存するデータの表示用精度」
        を目的とした処理。
    """
    if value is None:
        return None

    if isinstance(
        value,
        str,
    ):
        return value

    if not isinstance(
        value,
        (
            int,
            float,
            np.integer,
            np.floating,
        ),
    ):
        return value

    float_value = float(value)

    if not np.isfinite(float_value):
        return None

    # p / q は生値
    if column.startswith("p_") or column.startswith("FDR_q_"):
        return float_value

    # 効果量
    if column.endswith("_Delta"):
        return rounded(
            float_value,
            4,
        )

    # その他
    return rounded(
        float_value,
        6,
    )


# ============================================================
# Build one feature result row
# ============================================================


def build_full_row(
    feature: str,
    values: list[object],
    labels: list[int],
    total_rows: int,
    phase_label: str = "",
    modality_label: str = "",
    durations: list[float] | None = None,
) -> dict:
    """
    1 feature について全統計量を計算し、
    Excel 1行分のdictを返す。

    phase_label:
        Excelフィルタで絞り込みやすいように
        解析条件（phase1 / phase2 / phase3 / phase2,3 / all）を
        そのまま文字列として保持する。

    modality_label:
        入力シート名（movella_dot）を
        そのまま文字列として保持する。

    durations:
        行ごとの試行の長さ [秒] (row_durations)。渡すと、長さで調整した検定
        (p_LRT_logdur) の列を足す。
    """

    # --------------------------------------------------------
    # Group separation
    # --------------------------------------------------------

    success_values = [value for value, label in zip(values, labels) if label == 1]

    failure_values = [value for value, label in zip(values, labels) if label == 0]

    success = finite_values(success_values)

    failure = finite_values(failure_values)

    n_success = len(success)
    n_failure = len(failure)

    n_total = n_success + n_failure

    # 欠損率
    missing_rate = (
        100.0 * (total_rows - n_total) / total_rows if total_rows > 0 else 100.0
    )

    # --------------------------------------------------------
    # Basic statistics
    # --------------------------------------------------------

    row: dict = {
        "Feature": feature,
        "Feature Label": feature_label(feature),
        "Category": CATEGORY_LABEL,
        "Phase": phase_label,
        "Modality": modality_label,
        "N_Total": (n_total if n_total > 0 else None),
        "Missing_Rate_Pct": rounded(
            missing_rate,
            2,
        ),
        "N_Success": (n_success if n_success > 0 else None),
        "N_Failure": (n_failure if n_failure > 0 else None),
        "Mean_Success": (rounded(float(np.mean(success))) if n_success > 0 else None),
        "Std_Success": (
            rounded(
                float(
                    np.std(
                        success,
                        ddof=1,
                    )
                )
            )
            if n_success >= 2
            else None
        ),
        "Mean_Failure": (rounded(float(np.mean(failure))) if n_failure > 0 else None),
        "Std_Failure": (
            rounded(
                float(
                    np.std(
                        failure,
                        ddof=1,
                    )
                )
            )
            if n_failure >= 2
            else None
        ),
    }

    # --------------------------------------------------------
    # Statistical tests
    # --------------------------------------------------------

    results = run_all_tests(
        success,
        failure,
    )

    for name, result_tuple in results.items():
        entry = STATISTICAL_TESTS[name]

        # 戻り値の長さチェック
        if len(result_tuple) != len(entry.columns):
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

    if durations is not None:
        row[DURATION_P_COLUMN] = format_stat_value(
            DURATION_P_COLUMN,
            duration_adjusted_p(values, labels, durations),
        )

    return row


# ============================================================
# 試行の長さで調整した検定 (感度分析)
# ============================================================
#
# 成功した試行は犬が早く食べて短く終わるため、長さに比例する値や、標本数で偏りが変わる
# 推定量 (ヒストグラムの相互情報量など) は、成功/失敗の差ではなく長さの差を拾うことがある。
# 「result ~ log(長さ) + 特徴量」と「result ~ log(長さ)」のロジスティック回帰を比べる
# 尤度比検定 (自由度 1) の p を、主解析 (Mann-Whitney U) とは別の列に出す。
# 長さは SESSION.xlsx の DURATION_SEC (フェーズの開始〜終了) を使う。

DURATION_ADJUST = False  # True にすると build_output_columns が下の列を足す (各 test_*.py で設定)
DURATION_P_COLUMN = "p_LRT_logdur"
SESSION_EXCEL_CANDIDATES = [
    Path("/cronos_data/SESSION.xlsx"),
    Path("/mnt/c/cronos_data_edit/SESSION.xlsx"),
    Path("C:/cronos_data_edit/SESSION.xlsx"),
    Path("D:/cronos_data_edit/SESSION.xlsx"),
]
_DURATION_CACHE: dict[tuple[str, str], float] | None = None


def load_durations() -> dict[tuple[str, str], float]:
    """SESSION.xlsx の Sheet1 から (セッション, フェーズ) → DURATION_SEC を読む。"""
    global _DURATION_CACHE
    if _DURATION_CACHE is not None:
        return _DURATION_CACHE
    import os

    env = os.getenv("CRONOS_SESSION_EXCEL")
    candidates = ([Path(env)] if env else []) + SESSION_EXCEL_CANDIDATES
    path = next((c for c in candidates if c.exists()), None)
    if path is None:
        raise FileNotFoundError("SESSION.xlsx が見つかりません (CRONOS_SESSION_EXCEL で指定してください)")
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(workbook.worksheets[0].iter_rows(values_only=True))
    workbook.close()
    headers = [str(h).strip() for h in rows[0]]
    i_session, i_folder, i_duration = (headers.index(c) for c in ("SESSION_ID", "FOLDER_PATH", "DURATION_SEC"))
    _DURATION_CACHE = {
        (str(r[i_session]).strip(), str(r[i_folder]).rstrip("/").split("/")[-1].strip().upper()): float(r[i_duration])
        for r in rows[1:]
        if r[i_session] and r[i_folder] and r[i_duration] is not None
    }
    return _DURATION_CACHE


def row_durations(headers: list[str], rows: list[tuple]) -> list[float]:
    """各行の試行の長さ [秒]。SESSION.xlsx に無い行は NaN。"""
    durations = load_durations()
    i_session, i_phase = headers.index("session"), headers.index("phase")
    return [durations.get((str(r[i_session]).strip(), str(r[i_phase]).strip().upper()), np.nan) for r in rows]


def _logistic_deviance(x: np.ndarray, y: np.ndarray) -> float:
    """ロジスティック回帰 (IRLS) の逸脱度。"""
    beta = np.zeros(x.shape[1])
    for _ in range(100):
        z = x @ beta
        p = special.expit(z)  # 1 / (1 + exp(-z)) を、z が大きくてもあふれずに計算する
        w = p * (1.0 - p) + 1e-9
        step = np.linalg.solve(x.T @ (x * w[:, None]) + 1e-8 * np.eye(x.shape[1]), x.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    z = x @ beta
    return float(2.0 * np.sum(np.logaddexp(0.0, z) - y * z))


def duration_adjusted_p(values: list[object], labels: list[int], durations: list[float]) -> float | None:
    """log(長さ) で調整したときの特徴量の尤度比検定の p。計算できなければ None。"""
    x = np.array([v if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan for v in values], float)
    d = np.asarray(durations, float)
    y = np.asarray(labels, float)
    ok = np.isfinite(x) & np.isfinite(d) & (d > 0)
    x, d, y = x[ok], np.log(d[ok]), y[ok]
    if len(y) < 10 or min(np.sum(y == 1), np.sum(y == 0)) < 3 or np.std(x) == 0:
        return None
    x = (x - x.mean()) / x.std()
    base = np.column_stack([np.ones(len(y)), d])
    stat = _logistic_deviance(base, y) - _logistic_deviance(np.column_stack([base, x]), y)
    return float(stats.chi2.sf(max(stat, 0.0), 1))


# ============================================================
# FDR columns
# ============================================================


def get_fdr_specs() -> list[
    tuple[
        str,
        str,
        str,
    ]
]:
    """
    FDR対象となる検定の仕様を返す。

    現在:
        MannWhitney
    """
    specs: list[
        tuple[
            str,
            str,
            str,
        ]
    ] = []

    for entry in STATISTICAL_TESTS.values():
        if not (entry.primary or entry.secondary):
            continue

        if entry.p_value_index is None:
            continue

        p_column = entry.columns[entry.p_value_index]

        fdr_column = _fdr_column_name(p_column)

        sig_column = _sig_column_name(fdr_column)

        specs.append(
            (
                p_column,
                fdr_column,
                sig_column,
            )
        )

    return specs


def _fdr_column_name(
    p_column: str,
) -> str:
    """
    p_MWU -> FDR_q_MWU
    """
    if not p_column.startswith("p_"):
        raise ValueError(f"p値列ではありません: {p_column}")

    suffix = p_column[2:]

    return f"FDR_q_{suffix}"


def _sig_column_name(
    fdr_column: str,
) -> str:
    """
    FDR_q_MWU -> Sig_MWU_FDR05
    """
    if not fdr_column.startswith("FDR_q_"):
        raise ValueError(f"FDR列ではありません: {fdr_column}")

    suffix = fdr_column[len("FDR_q_") :]

    return f"Sig_{suffix}_FDR05"


def attach_fdr_columns(
    rows: list[dict],
) -> None:
    """
    rows 内の生p値に対して
    検定種類ごとにBenjamini-Hochberg FDR補正を行う。
    """

    specs = get_fdr_specs()
    if any(DURATION_P_COLUMN in row for row in rows):
        specs.append(
            (
                DURATION_P_COLUMN,
                _fdr_column_name(DURATION_P_COLUMN),
                _sig_column_name(_fdr_column_name(DURATION_P_COLUMN)),
            )
        )

    for (
        p_column,
        fdr_column,
        sig_column,
    ) in specs:
        p_values = [row.get(p_column) for row in rows]

        # 生p値を使ってBH
        q_values = bh_adjust(p_values)

        for row, q_value in zip(
            rows,
            q_values,
        ):
            row[fdr_column] = q_value if q_value is not None else None

            if q_value is None:
                row[sig_column] = None

            else:
                row[sig_column] = bool(q_value <= FDR_ALPHA)


# ============================================================
# Excel column construction
# ============================================================


def build_output_columns() -> list[str]:
    """
    出力Excelの列順を生成する。
    """
    columns = [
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
        for index, column in enumerate(entry.columns):
            columns.append(column)

            if entry.p_value_index is not None and index == entry.p_value_index:
                fdr_column = _fdr_column_name(column)

                sig_column = _sig_column_name(fdr_column)

                if fdr_column not in columns:
                    columns.append(fdr_column)

                if sig_column not in columns:
                    columns.append(sig_column)

    if DURATION_ADJUST:
        fdr_column = _fdr_column_name(DURATION_P_COLUMN)
        columns += [DURATION_P_COLUMN, fdr_column, _sig_column_name(fdr_column)]

    return columns


# ============================================================
# Excel formatting
# ============================================================


def style_header(
    worksheet,
) -> None:
    """
    ヘッダーを整形する。
    """
    for cell in worksheet[1]:
        cell.font = HEADER_FONT

        cell.alignment = HEADER_ALIGNMENT


def style_body(
    worksheet,
) -> None:
    """
    本文を整形する。
    """
    for row in worksheet.iter_rows():
        for cell in row:
            cell.font = DATA_FONT

            cell.alignment = DATA_ALIGNMENT


def apply_number_formats(
    worksheet,
    columns: list[str],
) -> None:
    """
    p値 / q値をExcel上で指数表記する。
    """

    for column_index, column_name in enumerate(
        columns,
        start=1,
    ):
        if column_name.startswith("p_") or column_name.startswith("FDR_q_"):
            for cell in worksheet.iter_cols(
                min_col=column_index,
                max_col=column_index,
                min_row=2,
            ):
                for target_cell in cell:
                    target_cell.number_format = SCIENTIFIC_FORMAT


def auto_fit_columns(
    worksheet,
    max_width: int = 45,
) -> None:
    """
    列幅を自動調整する。

    極端に巨大な列幅にならないよう
    max_width を設定する。
    """

    for column_cells in worksheet.columns:
        column_letter = column_cells[0].column_letter

        max_length = 0

        for cell in column_cells:
            if cell.value is None:
                continue

            text = str(cell.value)

            max_length = max(
                max_length,
                len(text),
            )

        worksheet.column_dimensions[column_letter].width = min(
            max(
                max_length + 2,
                10,
            ),
            max_width,
        )


# ============================================================
# Individual sheet
# ============================================================


def write_individual_sheet(
    workbook,
    sheet_name: str,
    rows: list[dict],
    columns: list[str],
):
    """
    個別解析シートを書き出す。

    既存シートが存在する場合は削除して作り直す。
    """
    if sheet_name in workbook.sheetnames:
        del workbook[sheet_name]

    worksheet = workbook.create_sheet(sheet_name)

    # Header
    worksheet.append(columns)

    style_header(worksheet)

    # Body
    for row in rows:
        worksheet.append([row.get(column) for column in columns])

    style_body(worksheet)

    apply_number_formats(
        worksheet,
        columns,
    )

    worksheet.freeze_panes = "A2"

    if worksheet.max_row >= 1:
        worksheet.auto_filter.ref = worksheet.dimensions

    auto_fit_columns(worksheet)

    return worksheet


# ============================================================
# Master sheet
# ============================================================


def add_master_sheet(
    workbook,
    columns: list[str],
) -> None:
    """
    全individual sheetを縦結合したMasterを再構築する。

    既存の Master は削除し、
    ワークブック内の Master 以外のシートを
    上から順に縦結合して再生成する。
    """

    if MASTER_SHEET_NAME in workbook.sheetnames:
        del workbook[MASTER_SHEET_NAME]

    master = workbook.create_sheet(
        MASTER_SHEET_NAME,
        0,
    )

    master_columns = [
        "Source_Sheet",
        *columns,
    ]

    master.append(master_columns)

    # individual sheets are everything except Master
    for worksheet in workbook.worksheets[1:]:
        source_sheet = worksheet.title

        for row in worksheet.iter_rows(
            min_row=2,
            values_only=True,
        ):
            master.append(
                (
                    source_sheet,
                    *row,
                )
            )

    style_header(master)

    style_body(master)

    apply_number_formats(
        master,
        master_columns,
    )

    master.freeze_panes = "A2"

    if master.max_row >= 1:
        master.auto_filter.ref = master.dimensions

    auto_fit_columns(master)


# ============================================================
# Validation
# ============================================================


def validate_feature_columns(
    feature_columns: list[tuple[int, str]],
) -> None:
    """
    Movella DOT 特徴量が存在することを確認する。
    """

    if not feature_columns:
        raise ValueError("movella__ で始まる特徴量列が見つかりません。")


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
    全入力シートのヘッダ構成が一致していることを確認する。
    """

    first_sheet = next(iter(tables))

    reference_headers = tables[first_sheet][0]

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


# ============================================================
# Workbook I/O
# ============================================================


def open_or_create_workbook(
    output_path: Path,
):
    """
    出力Excelを開く。

    存在しない場合は新規 Workbook を作成する。
    """
    if output_path.exists():
        workbook = openpyxl.load_workbook(
            output_path,
        )

    else:
        workbook = openpyxl.Workbook()

        # default worksheet removal
        default_sheet = workbook.active
        workbook.remove(default_sheet)

    return workbook


# ============================================================
# Main
# ============================================================


def run() -> None:
    """
    Movella DOT特徴量について
    0/1群間統計検定を実行し、
    既存の statistical_tests.xlsx に追加する。
    """

    print("=" * 72)
    print("Movella DOT statistical analysis")
    print("=" * 72)

    print(f"Input : {INPUT_EXCEL}")

    print(f"Output: {OUTPUT_EXCEL}")

    print()

    # --------------------------------------------------------
    # 1. Input
    # --------------------------------------------------------

    input_tables = load_input_tables(INPUT_EXCEL)

    print(
        "Loaded sheets:",
        ", ".join(input_tables.keys()),
    )

    # --------------------------------------------------------
    # 2. Header validation
    # --------------------------------------------------------

    headers = validate_sheet_headers(input_tables)

    feature_columns = select_feature_columns(headers)

    validate_feature_columns(feature_columns)

    print(f"Detected Movella DOT features: {len(feature_columns)}")

    print()

    # --------------------------------------------------------
    # 3. Output workbook
    # --------------------------------------------------------

    workbook = open_or_create_workbook(OUTPUT_EXCEL)

    output_columns = build_output_columns()

    # --------------------------------------------------------
    # 4. Sheet × Condition
    # --------------------------------------------------------

    result_index = headers.index(RESULT_COLUMN)

    for input_sheet_name, (
        input_headers,
        data_rows,
    ) in input_tables.items():
        print("-" * 72)

        print(f"Input sheet: {input_sheet_name}")

        for condition in ANALYSIS_SHEETS:
            # ------------------------------------------------
            # Filter rows
            # ------------------------------------------------

            valid_rows = filter_rows_by_condition(
                input_headers,
                data_rows,
                condition,
            )

            labels = [normalize_result(row[result_index]) for row in valid_rows]

            # normalize_resultはfilterで
            # 0/1のみ通過するためNoneはない
            labels_int = [int(label) for label in labels if label is not None]

            success_count = labels_int.count(1)

            failure_count = labels_int.count(0)

            sheet_name = (
                f"{SHEET_PREFIX}{condition.replace(',', '_')}"
            )

            print(
                f"[{sheet_name}] "
                f"rows={len(valid_rows)}, "
                f"success={success_count}, "
                f"failure={failure_count}"
            )

            # ------------------------------------------------
            # Build feature rows
            # ------------------------------------------------

            rows: list[dict] = []

            total_rows = len(valid_rows)

            for index, feature in feature_columns:
                values = [row[index] for row in valid_rows]

                result_row = build_full_row(
                    feature,
                    values,
                    labels_int,
                    total_rows,
                    phase_label=condition,
                    modality_label=input_sheet_name,
                )

                rows.append(result_row)

            # ------------------------------------------------
            # FDR
            # ------------------------------------------------

            attach_fdr_columns(rows)

            # ------------------------------------------------
            # Excel
            # ------------------------------------------------

            write_individual_sheet(
                workbook,
                sheet_name,
                rows,
                output_columns,
            )

    # --------------------------------------------------------
    # 5. Master
    # --------------------------------------------------------

    add_master_sheet(
        workbook,
        output_columns,
    )

    # --------------------------------------------------------
    # 6. Save
    # --------------------------------------------------------

    OUTPUT_EXCEL.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    workbook.save(OUTPUT_EXCEL)

    workbook.close()

    print()
    print("=" * 72)
    print(f"Saved: {OUTPUT_EXCEL}")
    print("=" * 72)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    run()