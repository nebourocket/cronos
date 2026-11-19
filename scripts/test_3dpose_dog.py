"""犬3D姿勢（FMPose3D）特徴量に対する0/1群間統計検定。

検定ロジックとExcel出力は ``test_movella.py`` と共有し、
犬3D姿勢固有の入力シート・特徴量選択・表示ラベルを設定する。
入力 ``output/3d_dog.xlsx`` はカメラ別5シート（web/zed/gopro/camera/unknown）と、
3d_human と同じカメラの行をまとめた ``selected`` シートを持つ。
``selected`` があればそれだけを検定し（犬とヒトを同じカメラの母集団で比べるため）、
無ければ従来どおりカメラ別に検定する。
出力 ``output/test_3d_dog.xlsx`` にはMaster＋シート別×条件別シートを書き出す。

感度分析 (壁カメラだけで検定する): ``--sheet camera --output data/output/test_3d_dog_camera.xlsx``
(本番と同じ検定のコードで、選んだシートだけを別のファイルに書く。本番の test_3d_dog.xlsx は変えない)
"""

from pathlib import Path

import test_movella as shared


# =============================================================================
# Path Configuration
# =============================================================================

def detect_base_dir() -> Path:
    candidates = [
        # このスクリプトの置き場所を先に見る (worktree から動かしたとき main のデータを読まないように。#672・#677)
        Path(__file__).resolve().parent.parent,
        Path("/mnt/c/knowledge/dev/cronos"),
        Path("/workspace/dev/cronos"),
        Path("C:/knowledge/dev/cronos"),
        Path("D:/knowledge/dev/cronos"),
        Path("."),
    ]
    # 2026-09-30 の構成変更で出力先は cronos/data/output/ になった
    for c in candidates:
        if (c / "data" / "output").exists():
            return c
    return candidates[1]


BASE_DIR = detect_base_dir()

shared.INPUT_EXCEL = BASE_DIR / "data/output/3d_dog.xlsx"
shared.OUTPUT_EXCEL = BASE_DIR / "data/output/test_3d_dog.xlsx"
shared.INPUT_SHEET_NAMES = ["selected", "web", "zed", "gopro", "camera", "unknown"]
shared.REQUIRED_META_COLUMNS = {
    "session",
    "phase",
    "result",
}
shared.SHEET_PREFIX = "3d_dog_"
shared.CATEGORY_LABEL = "3d_dog_Interaction"
# 試行の長さで調整した検定 (p_LRT_logdur) も出す (test_movella.duration_adjusted_p)
shared.DURATION_ADJUST = True


# =============================================================================
# Feature Selection & Human-Readable Japanese Labels
# =============================================================================

DOG3D_PREFIX = "dog3d__"

DOG3D_GROUP_LABELS = {
    "n_frames": "解析フレーム数",
    "fps": "フレームレート",
    "duration_sec": "解析時間長",
    "raw_valid_frame_fraction": "生座標有効フレーム比",
    "continuous_valid_frame_fraction": "補正座標有効フレーム比",
    "confidence_mean_all_joints": "全関節の推定信頼度",
    "source_fraction": "データ由来割合",
    "joint_raw": "生関節座標",
    "joint": "関節運動学",
    "normalized_pose": "正規化姿勢座標",
    "bone_normalized": "正規化骨長",
    "bone": "骨長",
    "angle": "関節角度",
    "axis": "体部位の向き",
    "axis_relationship": "体軸間角度",
    "spread": "姿勢の広がり",
    "group": "部位グループ運動",
    "gait": "歩様",
    "coordination": "関節間の運動協調",
    "symmetry": "左右対称性",
    "pose_complexity": "姿勢複雑度PCA",
    "distance": "部位間距離",
    "center": "部位中心の運動",
    "center_relationship": "部位中心間の距離",
    "body_center": "重心の運動",
    "paw": "足先運動",
    "tail": "尾の運動",
    # 2026-10-01 追加: 位置・移動（2D 画像位置 + 推定 3D 並進）
    "loc": "位置QC",
    "loc2d": "画像上の位置",
    "loc3d": "推定3D並進",
    "loc3d_plane": "推定3D並進（水平面）",
}

DOG3D_TOKEN_LABELS = {
    # 統計語尾
    "n": "標本数",
    "mean": "平均",
    "std": "標準偏差",
    "var": "分散",
    "rms": "RMS",
    "mad": "中央絶対偏差",
    "robust_cv": "頑健変動係数",
    "cv": "変動係数",
    "min": "最小値",
    "max": "最大値",
    "median": "中央値",
    "range": "範囲",
    "q05": "5パーセンタイル",
    "q25": "25パーセンタイル",
    "q75": "75パーセンタイル",
    "q95": "95パーセンタイル",
    "iqr": "四分位範囲",
    "skew": "歪度",
    "kurtosis": "尖度",
    "energy": "エネルギー",
    # 運動量
    "speed": "速度",
    "acceleration": "加速度",
    "jerk": "ジャーク",
    "curvature": "曲率",
    "angular_velocity_deg_s": "角速度",
    "angular_acceleration_deg_s2": "角加速度",
    "angular_displacement_deg": "角変位",
    # 軸・座標
    "x": "X軸",
    "y": "Y軸",
    "z": "Z軸",
    # その他
    "speed_corr": "速度相関",
    "speed_correlation": "速度相関",
    "lag_corr": "ラグ相関",
    "best_lag_sec": "最大ラグ秒",
    "abs_difference": "絶対差",
    "ratio": "比率",
    "explained_variance": "寄与率",
    "dominant_freq_hz": "卓越周波数",
    "low_bout_count": "低速区間数",
    "spectral": "スペクトル",
    "bandpower_0_0.5hz": "帯域電力0-0.5Hz",
    "bandpower_0.5_2hz": "帯域電力0.5-2Hz",
    "bandpower_2_5hz": "帯域電力2-5Hz",
    "bandpower_5_infhz": "帯域電力5Hz以上",
    "measurement": "実測",
    "interpolated": "補間",
    "held": "保持",
    "structural_fallback": "構造補完",
    "outlier_corrected": "外れ値補正",
    "weak_blend": "弱ブレンド",
    "unknown": "不明",
    # 位置・移動（2026-10-01 追加）
    "body_center": "体中心",
    "bbox_center": "BBox中心",
    "lateral_bl": "横位置[体長]",
    "vertical_bl": "縦位置[体長]",
    "log_depth": "奥行き変化(log)",
    "path_length": "軌道長",
    "path_length_per_sec": "1秒あたり軌道長",
    "straightness": "直進性",
    "net_displacement": "正味の変位",
    "body_length_px": "1体長の画素数",
    "depth_proxy": "奥行き指標",
    "valid_scale_fraction": "スケール有効比",
    "bbox_observed_fraction": "BBox観測比",
    "image_width_px": "画像幅",
    "image_height_px": "画像高さ",
    **{f"{kind}_{axis}": f"{label}（{alabel}）"
       for kind, label in (("movement_from_initial", "開始位置からの移動"), ("net_displacement", "正味の変位"),
                           ("abs_net_displacement", "正味の変位の絶対値"), ("max_excursion", "最大の離れ"),
                           ("abs_velocity", "速さ"))
       for axis, alabel in (("x", "X"), ("y", "Y"), ("lateral_bl", "横[体長]"), ("vertical_bl", "縦[体長]"),
                            ("log_depth", "奥行き"))},
    # サブグループ
    "pca": "PCA",
    "pc1": "第1主成分",
    "pc2": "第2主成分",
    "pc3": "第3主成分",
    "pc4": "第4主成分",
    "pc5": "第5主成分",
    "pc6": "第6主成分",
    "pc7": "第7主成分",
    "pc8": "第8主成分",
}


# 特徴量ではない列 (試行の長さ・データの質) は検定しません。
# 成功した試行は犬が早く食べて短く終わるので、長さに比例する値は「成功/失敗の差」ではなく
# 「試行の長さの差」を拾ってしまいます (2026-10-10 の結果で duration_sec が最上位だった)。
#   - 長さ・fps・有効フレーム比・データ由来割合・推定信頼度 (QC)
#   - 標本数 ``__n`` (ほぼフレーム数)・合計の移動距離 ``__path_length``・速度区間の数と長さ (1 秒あたりの版と速度は残す)
DOG3D_QC_GROUPS = ("n_frames", "fps", "duration_sec", "raw_valid_frame_fraction", "continuous_valid_frame_fraction",
                   "tracking_valid_fraction", "detected_frame_fraction", "source_fraction", "confidence")
# 速度区間の数と長さも試行が長いほど大きくなるので除く（2026-10-10: 試行時間に関係する特徴量は検定しない）
DOG3D_LENGTH_SUFFIXES = ("__n", "__path_length", "_bout_count", "_bout_mean_duration_sec")


def is_dog3d_feature(name: str) -> bool:
    """検定する dog3d 特徴量か (QC・試行の長さに比例する列は除く)。"""
    if not name.startswith(DOG3D_PREFIX):
        return False
    group = name[len(DOG3D_PREFIX):].split("__")[0]
    return not group.startswith(DOG3D_QC_GROUPS) and not name.endswith(DOG3D_LENGTH_SUFFIXES)


def select_dog3d_feature_columns(headers: list[str]) -> list[tuple[int, str]]:
    """犬3D姿勢由来（dog3d__ プレフィックス）の数値特徴量列を選択する（QC・試行の長さに比例する列は除く）。"""
    return [
        (index, header)
        for index, header in enumerate(headers)
        if is_dog3d_feature(header.lower())
    ]


def dog3d_feature_label(feature: str) -> str:
    """犬3D姿勢特徴量名をExcel表示用の簡潔な日本語ラベルへ変換する。"""
    f = feature.strip().lower()
    if not f.startswith(DOG3D_PREFIX):
        return f"犬3D姿勢・{feature}"

    parts = f[len(DOG3D_PREFIX):].split("__")
    group = parts[0]
    group_label = DOG3D_GROUP_LABELS.get(group, group.replace("_", " "))

    tail_tokens = [
        DOG3D_TOKEN_LABELS.get(token, token.replace("_", " "))
        for token in parts[1:]
    ]

    if not tail_tokens:
        return f"犬3D姿勢・{group_label}"
    return f"犬3D姿勢・{group_label}・{'・'.join(tail_tokens)}"


shared.select_feature_columns = select_dog3d_feature_columns
shared.feature_label = dog3d_feature_label


# =============================================================================
# Main Execution Pipeline
# =============================================================================

def run(sheet: str | None = None) -> None:
    """犬3D姿勢特徴量を検定し、統計検定Workbookへ書き出す。sheet を指定するとそのシートだけを検定する。"""
    print("=" * 72)
    print("3D Pose Dog Statistical Analysis")
    print("=" * 72)
    print(f"Input : {shared.INPUT_EXCEL}")
    print(f"Output: {shared.OUTPUT_EXCEL}")
    print()

    if not shared.INPUT_EXCEL.exists():
        raise FileNotFoundError(f"Input file not found: {shared.INPUT_EXCEL}")

    input_tables = shared.load_input_tables(shared.INPUT_EXCEL)
    if sheet is not None:
        print(f"[{sheet}] 感度分析: このシートだけを検定: {len(input_tables[sheet][1])} 行")
        input_tables = {sheet: input_tables[sheet]}
    elif "selected" in input_tables:
        print(f"[selected] 3d_human と同じカメラの行で検定: {len(input_tables['selected'][1])} 行")
        input_tables = {"selected": input_tables["selected"]}
    headers = shared.validate_sheet_headers(input_tables)
    feature_columns = shared.select_feature_columns(headers)
    shared.validate_feature_columns(feature_columns)

    print(f"Loaded sheets: {', '.join(input_tables.keys())}")
    print(f"Detected Dog 3D pose features: {len(feature_columns)}")

    workbook = shared.open_or_create_workbook(shared.OUTPUT_EXCEL)
    # 前回のカメラ別の検定シートが残ると Master に混ざるので、今回使わないシートは消す
    for name in list(workbook.sheetnames):
        if name.startswith(shared.SHEET_PREFIX) and not any(
            name.startswith(f"{shared.SHEET_PREFIX}{sheet}_") for sheet in input_tables
        ):
            del workbook[name]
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
            sheet_name = (
                f"{shared.SHEET_PREFIX}{input_sheet_name}_"
                f"{condition.replace(',', '_')}"
            )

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
    import argparse

    ap = argparse.ArgumentParser(description="犬 3D 姿勢の成功 / 失敗の群間検定")
    ap.add_argument("--sheet", choices=shared.INPUT_SHEET_NAMES, help="このシートだけを検定する (感度分析)")
    ap.add_argument("--output", type=Path, help="出力先 (既定 data/output/test_3d_dog.xlsx)")
    args = ap.parse_args()
    if args.output:
        shared.OUTPUT_EXCEL = args.output
    run(args.sheet)
