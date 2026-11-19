"""ヒト3D姿勢（RTMW3D）特徴量に対する0/1群間統計検定。

検定ロジックとExcel出力は ``test_movella.py`` と共有し、
ヒト3D姿勢固有の入力シート・特徴量選択・表示ラベルを設定する。
入力 ``output/3d_human.xlsx`` はカメラ別5シート（web/zed/gopro/camera/unknown）構成。
出力 ``output/test_3d_human.xlsx`` にはMaster＋カメラ別×条件別シートを書き出す。
実行前に ``feature_extractor_3dpose_human.py`` で入力Workbookを生成しておくこと。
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

shared.INPUT_EXCEL = BASE_DIR / "data/output/3d_human.xlsx"
shared.OUTPUT_EXCEL = BASE_DIR / "data/output/test_3d_human.xlsx"
shared.INPUT_SHEET_NAMES = ["participant", "web", "zed", "gopro", "camera", "unknown"]
shared.REQUIRED_META_COLUMNS = {
    "session",
    "phase",
    "result",
}
shared.SHEET_PREFIX = "3d_human_"
shared.CATEGORY_LABEL = "3d_human_Interaction"
# 試行の長さで調整した検定 (p_LRT_logdur) も出す (test_movella.duration_adjusted_p)
shared.DURATION_ADJUST = True


# =============================================================================
# Feature Selection & Human-Readable Japanese Labels
# =============================================================================

HUMAN3D_PREFIX = "human3d__"

HUMAN3D_GROUP_LABELS = {
    "n_frames": "解析フレーム数",
    "fps": "フレームレート",
    "duration_sec": "解析時間長",
    "raw_valid_frame_fraction": "生座標有効フレーム比",
    "continuous_valid_frame_fraction": "補正座標有効フレーム比",
    "tracking_valid_fraction": "追跡有効フレーム比",
    "detected_frame_fraction": "検出フレーム比",
    "confidence_all_joints": "全関節の推定信頼度",
    "confidence": "推定信頼度",
    "source_fraction": "データ由来割合",
    "joint_raw": "生関節座標",
    "joint": "関節運動学",
    "normalized_pose": "正規化姿勢座標",
    "bone_normalized": "正規化骨長",
    "bone": "骨長",
    "angle": "関節角度",
    "axis": "体部位の向き",
    "orientation": "体幹・頭の角度",
    "spread": "姿勢の広がり",
    "group": "部位グループ運動",
    "coordination": "関節間の運動協調",
    "symmetry": "左右対称性",
    "pose_complexity": "姿勢複雑度PCA",
    "distance": "部位間距離",
    "center": "部位中心の運動",
    "body_center": "重心の運動",
    # 2026-10-01 追加: 位置・移動（2D 画像位置 + 推定 3D 並進）
    "loc2d": "画像上の位置",
    "loc3d": "推定3D並進",
    "loc3d_plane": "推定3D並進（水平面）",
}

HUMAN3D_TOKEN_LABELS = {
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
    "abs_difference": "絶対差",
    "ratio": "比率",
    "explained_variance": "寄与率",
    "spectral": "スペクトル",
    "measurement": "実測",
    "interpolated": "補間",
    "held": "保持",
    "structural_fallback": "構造補完",
    "outlier_corrected": "外れ値補正",
    "weak_blend": "弱ブレンド",
    "unknown": "不明",
    "pca": "PCA",
    # 位置・移動（2026-10-01 追加. test_3dpose_dog.py と同じ）
    "body_center": "体中心",
    "bbox_center": "BBox中心",
    "lateral_bl": "横位置[体幹長]",
    "vertical_bl": "縦位置[体幹長]",
    "log_depth": "奥行き変化(log)",
    "path_length": "軌道長",
    "path_length_per_sec": "1秒あたり軌道長",
    "straightness": "直進性",
    "net_displacement": "正味の変位",
    "torso_length_px": "体幹長の画素数",
    "valid_scale_fraction": "スケール有効比",
    **{f"{kind}_{axis}": f"{label}（{alabel}）"
       for kind, label in (("movement_from_initial", "開始位置からの移動"), ("net_displacement", "正味の変位"),
                           ("abs_net_displacement", "正味の変位の絶対値"), ("max_excursion", "最大の離れ"),
                           ("abs_velocity", "速さ"))
       for axis, alabel in (("x", "X"), ("y", "Y"), ("lateral_bl", "横[体幹長]"), ("vertical_bl", "縦[体幹長]"),
                            ("log_depth", "奥行き"))},
}


# 特徴量ではない列 (試行の長さ・データの質) は検定しません。
# 成功した試行は犬が早く食べて短く終わるので、長さに比例する値は「成功/失敗の差」ではなく
# 「試行の長さの差」を拾ってしまいます (2026-10-10 の結果で duration_sec が最上位だった)。
#   - 長さ・fps・有効フレーム比・データ由来割合・推定信頼度 (QC)
#   - 標本数 ``__n`` (ほぼフレーム数)・合計の移動距離 ``__path_length``・速度区間の数と長さ (1 秒あたりの版と速度は残す)
HUMAN3D_QC_GROUPS = ("n_frames", "fps", "duration_sec", "raw_valid_frame_fraction", "continuous_valid_frame_fraction",
                     "tracking_valid_fraction", "detected_frame_fraction", "source_fraction", "confidence")
# 速度区間の数と長さも試行が長いほど大きくなるので除く（2026-10-10: 試行時間に関係する特徴量は検定しない）
HUMAN3D_LENGTH_SUFFIXES = ("__n", "__path_length", "_bout_count", "_bout_mean_duration_sec")


def is_human3d_feature(name: str) -> bool:
    """検定する human3d 特徴量か (QC・試行の長さに比例する列は除く)。"""
    if not name.startswith(HUMAN3D_PREFIX):
        return False
    group = name[len(HUMAN3D_PREFIX):].split("__")[0]
    return not group.startswith(HUMAN3D_QC_GROUPS) and not name.endswith(HUMAN3D_LENGTH_SUFFIXES)


def select_human3d_feature_columns(headers: list[str]) -> list[tuple[int, str]]:
    """ヒト3D姿勢由来（human3d__ プレフィックス）の数値特徴量列を選択する（QC・試行の長さに比例する列は除く）。"""
    return [
        (index, header)
        for index, header in enumerate(headers)
        if is_human3d_feature(header.lower())
    ]


def human3d_feature_label(feature: str) -> str:
    """ヒト3D姿勢特徴量名をExcel表示用の簡潔な日本語ラベルへ変換する。"""
    f = feature.strip().lower()
    if not f.startswith(HUMAN3D_PREFIX):
        return f"ヒト3D姿勢・{feature}"

    parts = f[len(HUMAN3D_PREFIX):].split("__")
    group = parts[0]
    group_label = HUMAN3D_GROUP_LABELS.get(group, group.replace("_", " "))

    tail_tokens = [
        HUMAN3D_TOKEN_LABELS.get(token, token.replace("_", " "))
        for token in parts[1:]
    ]

    if not tail_tokens:
        return f"ヒト3D姿勢・{group_label}"
    return f"ヒト3D姿勢・{group_label}・{'・'.join(tail_tokens)}"


def keep_participant_rows(tables: dict) -> dict:
    """参加者を追った行 (track_id = "participant") が 1 行でもあれば、全シートでその行だけを検定する。

    track 1 / 2 の行は ID が入れ替わって人物が混ざり、同じフェーズも重複するため。
    シートごとに判断するとカメラ間で母集団がずれるので、判断はブック全体で 1 回にする。
    participant 行が 1 行も無い (PERSON_ID_SWITCH 未記入) ときは従来どおり全行を使う。
    """
    if "participant" in tables:
        # セッションごとに選んだカメラの参加者行をまとめたシート (feature_extractor_3dpose_human.py)
        print(f"[participant] 選んだカメラの参加者行で検定: {len(tables['participant'][1])} 行")
        return {"participant": tables["participant"]}

    def is_par(headers: list[str], row: tuple) -> bool:
        return "track_id" in headers and str(row[headers.index("track_id")]) == "participant"

    if not any(is_par(h, r) for h, rows in tables.values() for r in rows):
        return tables
    out = {}
    for name, (headers, rows) in tables.items():
        par = [r for r in rows if is_par(headers, r)]
        print(f"[{name}] participant 行のみ使用: {len(par)}/{len(rows)} (残りは未記入の動画・track 1/2・エラー行)")
        out[name] = (headers, par)
    return out


shared.select_feature_columns = select_human3d_feature_columns
shared.feature_label = human3d_feature_label


# =============================================================================
# Main Execution Pipeline
# =============================================================================

def run() -> None:
    """ヒト3D姿勢特徴量を検定し、統計検定Workbookへ書き出す。"""
    print("=" * 72)
    print("3D Pose Human Statistical Analysis")
    print("=" * 72)
    print(f"Input : {shared.INPUT_EXCEL}")
    print(f"Output: {shared.OUTPUT_EXCEL}")
    print()

    if not shared.INPUT_EXCEL.exists():
        raise FileNotFoundError(f"Input file not found: {shared.INPUT_EXCEL}")

    input_tables = keep_participant_rows(shared.load_input_tables(shared.INPUT_EXCEL))
    headers = shared.validate_sheet_headers(input_tables)
    feature_columns = shared.select_feature_columns(headers)
    shared.validate_feature_columns(feature_columns)

    print(f"Loaded sheets: {', '.join(input_tables.keys())}")
    print(f"Detected Human 3D pose features: {len(feature_columns)}")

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
    run()
