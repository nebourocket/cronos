from pathlib import Path
import os

import numpy as np
import pandas as pd
from time_features import drop_time_features  # 試行時間に関係する列は出力しない（2026-10-10）


# ============================================================
# Configuration
# ============================================================

PHASES = [
    "PHASE1",
    "PHASE2",
    "PHASE3",
]


# ============================================================
# Cross-PC path detection
# ============================================================

# 両 PC の候補パス。
# 優先順位は上のものから順。
#
# Main PC : C:\cronos_data_edit\CRONOS_SESSION
# Sub  PC : D:\cronos_data_edit\CRONOS_SESSION
#
# 環境変数 CRONOS_SESSION_ROOT が定義されていれば
# そちらを最優先で使う。

CRONOS_ROOT_CANDIDATES = [
    Path(r"C:/cronos_data_edit/CRONOS_SESSION"),
    Path(r"D:/cronos_data_edit/CRONOS_SESSION"),
    Path(r"/mnt/c/cronos_data_edit/CRONOS_SESSION"),
    Path(r"/mnt/d/cronos_data_edit/CRONOS_SESSION"),
]

SESSION_EXCEL_CANDIDATES = [
    Path(r"C:/cronos_data_edit/SESSION.xlsx"),
    Path(r"D:/cronos_data_edit/SESSION.xlsx"),
    Path(r"/mnt/c/cronos_data_edit/SESSION.xlsx"),
    Path(r"/mnt/d/cronos_data_edit/SESSION.xlsx"),
]


def detect_cronos_root() -> Path:
    """
    CRONOS_SESSION のルートディレクトリを自動検出する。

    優先順位:
        1. 環境変数 CRONOS_SESSION_ROOT
        2. CRONOS_ROOT_CANDIDATES を順に走査し、
           存在する最初のディレクトリ
        3. どれも無ければ先頭候補を返す
           (呼び出し側で FileNotFoundError)

    Returns
    -------
    Path
    """

    env_root = os.environ.get(
        "CRONOS_SESSION_ROOT"
    )

    if env_root:

        env_path = Path(
            env_root
        )

        print(
            f"[PATH] Using CRONOS_SESSION_ROOT "
            f"from env: {env_path}"
        )

        return env_path

    for candidate in CRONOS_ROOT_CANDIDATES:

        if candidate.exists():

            print(
                f"[PATH] Detected CRONOS root: "
                f"{candidate}"
            )

            return candidate

    print(
        "[PATH WARNING] "
        "No CRONOS root found. "
        "Using first candidate."
    )

    return CRONOS_ROOT_CANDIDATES[0]


def detect_session_excel() -> Path:
    """
    SESSION.xlsx のパスを自動検出する。

    優先順位:
        1. 環境変数 CRONOS_SESSION_EXCEL
        2. SESSION_EXCEL_CANDIDATES を順に走査
        3. どれも無ければ先頭候補を返す

    Returns
    -------
    Path
    """

    env_excel = os.environ.get(
        "CRONOS_SESSION_EXCEL"
    )

    if env_excel:

        env_path = Path(
            env_excel
        )

        print(
            f"[PATH] Using CRONOS_SESSION_EXCEL "
            f"from env: {env_path}"
        )

        return env_path

    for candidate in SESSION_EXCEL_CANDIDATES:

        if candidate.exists():

            print(
                f"[PATH] Detected SESSION.xlsx: "
                f"{candidate}"
            )

            return candidate

    print(
        "[PATH WARNING] "
        "No SESSION.xlsx found. "
        "Using first candidate."
    )

    return SESSION_EXCEL_CANDIDATES[0]


# ============================================================
# Default output directory
# ============================================================

OUTPUT_DIR = Path(
    r"C:/knowledge/dev/cronos/data/output"
)


# ============================================================
# Dog ViTPose keypoint definition


# ============================================================
# Dog ViTPose keypoint definition
#
# index:
#
#  0  left_eye
#  1  right_eye
#  2  nose
#  3  neck
#  4  root_of_tail
#  5  left_shoulder
#  6  left_elbow
#  7  left_front_paw
#  8  right_shoulder
#  9  right_elbow
# 10  right_front_paw
# 11  left_hip
# 12  left_knee
# 13  left_back_paw
# 14  right_hip
# 15  right_knee
# 16  right_back_paw
# ============================================================

DOG_KEYPOINTS = [
    "left_eye",
    "right_eye",
    "nose",
    "neck",
    "root_of_tail",
    "left_shoulder",
    "left_elbow",
    "left_front_paw",
    "right_shoulder",
    "right_elbow",
    "right_front_paw",
    "left_hip",
    "left_knee",
    "left_back_paw",
    "right_hip",
    "right_knee",
    "right_back_paw",
]


# ============================================================
# Skeleton definition
# ============================================================

DOG_BONES = [
    ("left_eye_nose", 0, 2),
    ("right_eye_nose", 1, 2),

    ("nose_neck", 2, 3),

    ("neck_left_shoulder", 3, 5),
    ("neck_right_shoulder", 3, 8),

    ("left_shoulder_left_elbow", 5, 6),
    ("left_elbow_left_front_paw", 6, 7),

    ("right_shoulder_right_elbow", 8, 9),
    ("right_elbow_right_front_paw", 9, 10),

    ("neck_root_of_tail", 3, 4),

    ("root_of_tail_left_hip", 4, 11),
    ("root_of_tail_right_hip", 4, 14),

    ("left_hip_left_knee", 11, 12),
    ("left_knee_left_back_paw", 12, 13),

    ("right_hip_right_knee", 14, 15),
    ("right_knee_right_back_paw", 15, 16),
]


# ============================================================
# File Detection
# ============================================================

def detect_camera(filename: str):
    """
    ファイル名からカメラを判定する。

    web系の表記はすべて "web" に統一する。

    例:
        web_camera -> web
        webcamera  -> web
        web-camera -> web
        web        -> web

    その他:
        zed_rgb -> zed
        zed     -> zed
        gopro   -> gopro
        camera  -> camera
    """

    name = filename.lower()

    # --------------------------------------------------------
    # WEB
    # --------------------------------------------------------
    # web_camera / webcamera には "camera" が含まれるため、
    # generic camera より先に判定する。
    # --------------------------------------------------------

    web_patterns = [
        "web_camera",
        "webcamera",
        "web-camera",
        "web",
    ]

    if any(
        pattern in name
        for pattern in web_patterns
    ):
        return "web"

    # --------------------------------------------------------
    # ZED
    # --------------------------------------------------------

    if "zed_rgb" in name:
        return "zed"

    if "zed" in name:
        return "zed"

    # --------------------------------------------------------
    # GoPro
    # --------------------------------------------------------

    if "gopro" in name:
        return "gopro"

    # --------------------------------------------------------
    # Generic camera
    # --------------------------------------------------------

    if "camera" in name:
        return "camera"

    return None


def find_dog_pose_files(root: Path):
    """
    全Session / PHASEから
    dog_pose_vitpose_huge.npyを探索する。

    PREは対象外。
    """

    results = []

    for session_dir in sorted(root.glob("S*")):

        if not session_dir.is_dir():
            continue

        session = session_dir.name

        for phase in PHASES:

            output_dir = (
                session_dir
                / phase
                / "output"
            )

            if not output_dir.exists():
                continue

            for file_path in output_dir.glob(
                "*_dog_pose_vitpose_huge.npy"
            ):

                camera = detect_camera(
                    file_path.name
                )

                if camera is None:

                    print(
                        "[DOG WARNING] "
                        f"Camera not detected: {file_path}"
                    )

                    continue

                results.append(
                    {
                        "session": session,
                        "phase": phase,
                        "camera": camera,
                        "path": file_path,
                    }
                )

    return results


# ============================================================
# SESSION RESULTS
# ============================================================

def load_session_results(excel_path: Path):
    """
    SESSION.xlsxから
    SESSION_ID + PHASEごとのRESULTを読み込む。

    例:
        S003 + PHASE1 -> 1
        S003 + PHASE2 -> 1
        S003 + PHASE3 -> 0

    PREはRESULTが空欄なので対象外。

    Returns
    -------
    dict

        {
            ("S001", "PHASE1"): 0,
            ("S001", "PHASE2"): 0,
            ("S001", "PHASE3"): 0,

            ("S003", "PHASE1"): 1,
            ("S003", "PHASE2"): 1,
            ("S003", "PHASE3"): 0,
            ...
        }
    """

    excel_path = Path(
        excel_path
    )

    if not excel_path.exists():
        raise FileNotFoundError(
            f"SESSION Excel not found: {excel_path}"
        )

    dataframe = pd.read_excel(
        excel_path
    )

    dataframe.columns = [
        str(column).strip()
        for column in dataframe.columns
    ]

    # --------------------------------------------------------
    # 必須列
    # --------------------------------------------------------

    required_columns = [
        "SESSION_ID",
        "FOLDER_PATH",
        "RESULT",
    ]

    for column in required_columns:

        if column not in dataframe.columns:

            raise ValueError(
                f"SESSION.xlsx に {column} 列がありません。\n"
                f"Columns: {list(dataframe.columns)}"
            )

    # --------------------------------------------------------
    # SESSION_ID
    # --------------------------------------------------------

    dataframe["SESSION_ID"] = (
        dataframe["SESSION_ID"]
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------
    # PHASE
    #
    # FOLDER_PATH:
    # CRONOS_SESSION/S003/PHASE1
    #
    # -> PHASE1
    # --------------------------------------------------------

    def extract_phase(folder_path):

        if pd.isna(folder_path):
            return None

        parts = str(
            folder_path
        ).replace(
            "\\",
            "/",
        ).split("/")

        for phase in PHASES:

            if phase in parts:
                return phase

        return None

    dataframe["phase"] = (
        dataframe["FOLDER_PATH"]
        .apply(extract_phase)
    )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    def convert_result(value):

        if pd.isna(value):
            return np.nan

        if isinstance(value, bool):
            return int(value)

        if isinstance(
            value,
            (
                int,
                float,
                np.integer,
                np.floating,
            ),
        ):

            if value == 0:
                return 0

            if value == 1:
                return 1

            return np.nan

        value_str = (
            str(value)
            .strip()
            .lower()
        )

        if value_str in {
            "true",
            "1",
            "1.0",
            "yes",
            "y",
        }:
            return 1

        if value_str in {
            "false",
            "0",
            "0.0",
            "no",
            "n",
        }:
            return 0

        return np.nan

    dataframe["result"] = (
        dataframe["RESULT"]
        .apply(convert_result)
    )

    # --------------------------------------------------------
    # PHASEがない行を除外
    #
    # PREはここで除外される。
    # --------------------------------------------------------

    phase_dataframe = dataframe[
        dataframe["phase"].isin(PHASES)
    ].copy()

    # --------------------------------------------------------
    # SESSION_ID + PHASE の重複チェック
    # --------------------------------------------------------

    duplicated = phase_dataframe[
        phase_dataframe.duplicated(
            subset=[
                "SESSION_ID",
                "phase",
            ],
            keep=False,
        )
    ]

    if not duplicated.empty:

        print()
        print(
            "[SESSION WARNING] "
            "SESSION_ID + PHASE が重複しています。"
        )

        print(
            duplicated[
                [
                    "SESSION_ID",
                    "phase",
                    "RESULT",
                    "FOLDER_PATH",
                ]
            ]
        )

    # --------------------------------------------------------
    # RESULT dictionary
    # --------------------------------------------------------

    result_dict = {}

    for _, row in phase_dataframe.iterrows():

        session = row["SESSION_ID"]
        phase = row["phase"]
        result = row["result"]

        key = (
            session,
            phase,
        )

        result_dict[key] = result

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print(
        f"[SESSION] Loaded mappings: "
        f"{len(result_dict)}"
    )

    print()

    for key in sorted(result_dict):

        print(
            f"{key[0]} | "
            f"{key[1]} -> "
            f"{result_dict[key]}"
        )

    return result_dict

# ============================================================
# Utility Functions
# ============================================================

def add_statistics(
    features: dict,
    prefix: str,
    values: np.ndarray,
):
    """
    1次元データから統計量を追加する。

    NaN / inf は除外する。
    """

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    valid = values[
        np.isfinite(values)
    ]

    if len(valid) == 0:

        statistics = {
            "mean": np.nan,
            "std": np.nan,
            "var": np.nan,
            "min": np.nan,
            "max": np.nan,
            "median": np.nan,
            "range": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "iqr": np.nan,
        }

    else:

        q25, median, q75 = np.percentile(
            valid,
            [25, 50, 75],
        )

        minimum = np.min(valid)
        maximum = np.max(valid)

        statistics = {
            "mean": np.mean(valid),
            "std": np.std(valid),
            "var": np.var(valid),
            "min": minimum,
            "max": maximum,
            "median": median,
            "range": (
                maximum
                - minimum
            ),
            "q25": q25,
            "q75": q75,
            "iqr": (
                q75
                - q25
            ),
        }

    for name, value in statistics.items():

        features[
            f"{prefix}__{name}"
        ] = value


def calculate_distance(
    point_a: np.ndarray,
    point_b: np.ndarray,
):
    """
    フレームごとのユークリッド距離。

    point_a / point_b:
        shape = (frames, 2)
    """

    difference = (
        point_a
        - point_b
    )

    valid = np.all(
        np.isfinite(difference),
        axis=1,
    )

    distance = np.full(
        len(difference),
        np.nan,
        dtype=np.float64,
    )

    distance[valid] = np.linalg.norm(
        difference[valid],
        axis=1,
    )

    return distance


def calculate_angle(
    point_a: np.ndarray,
    point_b: np.ndarray,
    point_c: np.ndarray,
):
    """
    Bを頂点とする角度ABCを計算する。

    point_a / point_b / point_c:
        shape = (frames, 2)
    """

    vector_ba = (
        point_a
        - point_b
    )

    vector_bc = (
        point_c
        - point_b
    )

    dot_product = np.sum(
        vector_ba
        * vector_bc,
        axis=1,
    )

    norm_ba = np.linalg.norm(
        vector_ba,
        axis=1,
    )

    norm_bc = np.linalg.norm(
        vector_bc,
        axis=1,
    )

    denominator = (
        norm_ba
        * norm_bc
    )

    angle = np.full(
        len(point_a),
        np.nan,
        dtype=np.float64,
    )

    valid = (
        np.isfinite(denominator)
        & (denominator > 0)
        & np.isfinite(dot_product)
    )

    cos_theta = np.full(
        len(point_a),
        np.nan,
        dtype=np.float64,
    )

    cos_theta[valid] = (
        dot_product[valid]
        / denominator[valid]
    )

    cos_theta[valid] = np.clip(
        cos_theta[valid],
        -1.0,
        1.0,
    )

    angle[valid] = np.degrees(
        np.arccos(
            cos_theta[valid]
        )
    )

    return angle


def safe_correlation(
    x: np.ndarray,
    y: np.ndarray,
):
    """
    NaN / inf を除外して
    Pearson相関を計算する。
    """

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    if np.sum(valid) < 3:
        return np.nan

    x_valid = x[valid]
    y_valid = y[valid]

    if np.std(x_valid) == 0:
        return np.nan

    if np.std(y_valid) == 0:
        return np.nan

    return np.corrcoef(
        x_valid,
        y_valid,
    )[0, 1]


def framewise_nanmean(
    values: np.ndarray,
):
    """
    各フレームについて
    有効な値の平均を計算する。

    shape:
        (n_joints, n_frames)
    """

    result = np.full(
        values.shape[1],
        np.nan,
        dtype=np.float64,
    )

    for frame_idx in range(
        values.shape[1]
    ):

        frame_values = values[
            :,
            frame_idx
        ]

        valid = frame_values[
            np.isfinite(frame_values)
        ]

        if len(valid) > 0:
            result[frame_idx] = np.mean(
                valid
            )

    return result


def framewise_nanmax(
    values: np.ndarray,
):
    """
    各フレームについて
    有効な値の最大値を計算する。

    床 (足ライン) の定義などで
    「最も低い足のy座標」を取る用途を想定。

    画像座標系では y が下向き正なので、
    y の最大値 = 画面最下位 = 最も床に近い点。

    全フレームで値が無効 (NaN) の場合は
    NaN のまま返す。

    shape:
        (n_points, n_frames)
    """

    result = np.full(
        values.shape[1],
        np.nan,
        dtype=np.float64,
    )

    for frame_idx in range(
        values.shape[1]
    ):

        frame_values = values[
            :,
            frame_idx
        ]

        valid = frame_values[
            np.isfinite(frame_values)
        ]

        if len(valid) > 0:
            result[frame_idx] = np.max(
                valid
            )

    return result


# ============================================================
# Video FPS detection (ffprobe)
# ============================================================

import json
import shutil
import subprocess


VIDEO_EXTENSIONS = [
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".m4v",
    ".svo",
    ".svo2",
]


def find_source_video(
    npy_path: Path,
    camera: str,
) -> Path | None:
    """
    *_dog_pose_vitpose_huge.npy と
    同名の動画ファイルを探索する。

    Parameters
    ----------
    npy_path : Path
        ポーズ .npy の絶対パス。
    camera : str
        detect_camera() の戻り値
        ("web" / "zed" / "gopro" / "camera")。
        拡張子の優先順位決定に使う。

    Returns
    -------
    Path | None
        最初に見つかった動画ファイル。
        見つからない場合は None。
    """

    npy_path = Path(
        npy_path
    )

    # ------------------------------------------------
    # 1. 同名 + 拡張子候補
    #
    # 例:
    #   xxx_dog_pose_vitpose_huge.npy
    #   -> xxx.mp4
    # ------------------------------------------------

    stem = npy_path.name.replace(
        "_dog_pose_vitpose_huge.npy",
        "",
    )

    parent = npy_path.parent

    grandparent = npy_path.parent.parent

    # カメラ別の優先拡張子
    camera_priority = {

        # web は mp4 / webm が多いので両方探す
        "web": [".mp4", ".webm", ".mov"],

        # zed は mp4 取り出しが基本
        "zed": [".mp4", ".mov", ".svo", ".svo2"],

        # gopro は mp4
        "gopro": [".mp4", ".mov"],

        # generic camera
        "camera": [".mp4", ".mov", ".avi"],
    }

    priority = camera_priority.get(
        camera,
        VIDEO_EXTENSIONS,
    )

    # ------------------------------------------------
    # 探索ディレクトリの優先順位
    #
    # 1) npy と同じフォルダ (output/)
    #    -> 稀に動画もここにある
    #
    # 2) npy の親フォルダ (PHASE*/)
    #    -> 実際の現場構成 (確認済み)
    #
    # 3) grandparent (Sxxx/) の rglob
    #    -> 最終手段
    # ------------------------------------------------

    search_dirs = [

        # 1. npy と同フォルダ
        parent,

        # 2. npy の親フォルダ
        grandparent,
    ]

    for search_dir in search_dirs:

        # ------------------------------------------------
        # A. 優先拡張子から完全一致
        # ------------------------------------------------

        for ext in priority:

            candidate = (
                search_dir
                / f"{stem}{ext}"
            )

            if candidate.exists():

                return candidate

        # ------------------------------------------------
        # B. 全拡張子から完全一致
        # ------------------------------------------------

        for ext in VIDEO_EXTENSIONS:

            candidate = (
                search_dir
                / f"{stem}{ext}"
            )

            if candidate.exists():

                return candidate

    # ------------------------------------------------
    # 3. grandparent 配下を部分一致で走査 (最後の手段)
    #
    # 例:
    #   動画が xxx_camA.mp4 で
    #   .npy が xxx_dog_pose_vitpose_huge.npy
    # ------------------------------------------------

    for ext in VIDEO_EXTENSIONS:

        for candidate in grandparent.glob(
            f"{stem}*{ext}"
        ):

            return candidate

    return None


def probe_video_fps(
    video_path: Path,
    fallback_fps: float = 30.0,
) -> float:
    """
    ffprobe で動画の平均 fps を取得する。

    Parameters
    ----------
    video_path : Path
        動画ファイルのパス。
    fallback_fps : float, default 30.0
        ffprobe が無い / 失敗 / 値が異常な場合に返す fps。

    Returns
    -------
    float
        frames per second。

    Notes
    -----
    - r_frame_rate を優先（VFR に強い avg_frame_rate ではない）
      → 一定 fps の動画はこちらで安定。
    - ffprobe は PATH に存在することを前提とする。
      無い場合は fallback を返す。
    """

    video_path = Path(
        video_path
    )

    if not video_path.exists():

        print(
            "[FPS WARNING] "
            f"video not found: {video_path} "
            f"-> fallback {fallback_fps}"
        )

        return fallback_fps

    if shutil.which(
        "ffprobe"
    ) is None:

        print(
            "[FPS WARNING] "
            "ffprobe not found in PATH "
            f"-> fallback {fallback_fps}"
        )

        return fallback_fps

    command = [

        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate,r_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(video_path),
    ]

    try:

        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=15,
        )

    except subprocess.TimeoutExpired:

        print(
            "[FPS WARNING] "
            f"ffprobe timeout: {video_path} "
            f"-> fallback {fallback_fps}"
        )

        return fallback_fps

    except Exception as error:

        print(
            "[FPS WARNING] "
            f"ffprobe error: {error} "
            f"-> fallback {fallback_fps}"
        )

        return fallback_fps

    if completed.returncode != 0:

        print(
            "[FPS WARNING] "
            f"ffprobe rc={completed.returncode} "
            f"for {video_path} "
            f"-> fallback {fallback_fps}"
        )

        return fallback_fps

    try:

        payload = json.loads(
            completed.stdout
        )

    except json.JSONDecodeError as error:

        print(
            "[FPS WARNING] "
            f"ffprobe json parse error: {error} "
            f"-> fallback {fallback_fps}"
        )

        return fallback_fps

    streams = (
        payload
        .get(
            "streams",
            [],
        )
    )

    if not streams:

        print(
            "[FPS WARNING] "
            "ffprobe: no video stream "
            f"for {video_path} "
            f"-> fallback {fallback_fps}"
        )

        return fallback_fps

    stream = streams[0]

    # ------------------------------------------------
    # r_frame_rate = "30000/1001" のような分数表記
    # ------------------------------------------------

    rate_string = (
        stream.get(
            "r_frame_rate",
        )
        or stream.get(
            "avg_frame_rate",
        )
        or ""
    )

    if not rate_string:

        print(
            "[FPS WARNING] "
            "ffprobe: empty frame rate "
            f"for {video_path} "
            f"-> fallback {fallback_fps}"
        )

        return fallback_fps

    if "/" in rate_string:

        numerator, denominator = (
            rate_string.split(
                "/",
            )
        )

        try:

            numerator = float(
                numerator
            )

            denominator = float(
                denominator
            )

        except ValueError:

            print(
                "[FPS WARNING] "
                f"ffprobe: bad rate '{rate_string}' "
                f"-> fallback {fallback_fps}"
            )

            return fallback_fps

        if denominator <= 0:

            print(
                "[FPS WARNING] "
                f"ffprobe: zero denominator "
                f"-> fallback {fallback_fps}"
            )

            return fallback_fps

        fps = (
            numerator
            / denominator
        )

    else:

        try:

            fps = float(
                rate_string
            )

        except ValueError:

            print(
                "[FPS WARNING] "
                f"ffprobe: bad rate '{rate_string}' "
                f"-> fallback {fallback_fps}"
            )

            return fallback_fps

    if fps <= 0 or not np.isfinite(fps):

        print(
            "[FPS WARNING] "
            f"ffprobe: invalid fps={fps} "
            f"-> fallback {fallback_fps}"
        )

        return fallback_fps

    return fps


def probe_video_meta(
    video_path: Path,
    fallback_fps: float = 30.0,
    fallback_width: int = 1920,
    fallback_height: int = 1080,
):
    """
    ffprobe で動画の fps / width / height を 1 回で取得する。

    Parameters
    ----------
    video_path : Path
        動画ファイルのパス。
    fallback_fps : float, default 30.0
        取得失敗時の fps。
    fallback_width : int, default 1920
        取得失敗時の width (pixels)。
    fallback_height : int, default 1080
        取得失敗時の height (pixels)。

    Returns
    -------
    tuple[float, int, int]
        (fps, width, height)。
        全て ffprobe から取れなかった場合は
        fallback 値を返す。
    """

    video_path = Path(
        video_path
    )

    fallback = (
        float(
            fallback_fps
        ),
        int(
            fallback_width
        ),
        int(
            fallback_height
        ),
    )

    if not video_path.exists():

        print(
            "[META WARNING] "
            f"video not found: {video_path} "
            f"-> fallback {fallback}"
        )

        return fallback

    if shutil.which(
        "ffprobe"
    ) is None:

        print(
            "[META WARNING] "
            "ffprobe not found in PATH "
            f"-> fallback {fallback}"
        )

        return fallback

    command = [

        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        (
            "stream="
            "avg_frame_rate,"
            "r_frame_rate,"
            "width,"
            "height"
        ),
        "-of",
        "json",
        str(video_path),
    ]

    try:

        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=15,
        )

    except subprocess.TimeoutExpired:

        print(
            "[META WARNING] "
            f"ffprobe timeout: {video_path} "
            f"-> fallback {fallback}"
        )

        return fallback

    except Exception as error:

        print(
            "[META WARNING] "
            f"ffprobe error: {error} "
            f"-> fallback {fallback}"
        )

        return fallback

    if completed.returncode != 0:

        print(
            "[META WARNING] "
            f"ffprobe rc={completed.returncode} "
            f"for {video_path} "
            f"-> fallback {fallback}"
        )

        return fallback

    try:

        payload = json.loads(
            completed.stdout
        )

    except json.JSONDecodeError as error:

        print(
            "[META WARNING] "
            f"ffprobe json parse error: {error} "
            f"-> fallback {fallback}"
        )

        return fallback

    streams = (
        payload
        .get(
            "streams",
            [],
        )
    )

    if not streams:

        print(
            "[META WARNING] "
            "ffprobe: no video stream "
            f"for {video_path} "
            f"-> fallback {fallback}"
        )

        return fallback

    stream = streams[0]

    # ------------------------------------------------
    # fps (fraction / float)
    # ------------------------------------------------

    rate_string = (
        stream.get(
            "r_frame_rate",
        )
        or stream.get(
            "avg_frame_rate",
        )
        or ""
    )

    fps = fallback_fps

    if rate_string:

        if "/" in rate_string:

            try:

                num_str, den_str = (
                    rate_string.split(
                        "/",
                    )
                )

                numerator = float(
                    num_str
                )

                denominator = float(
                    den_str
                )

                if denominator > 0:

                    fps = (
                        numerator
                        / denominator
                    )

            except ValueError:

                pass

        else:

            try:

                fps = float(
                    rate_string
                )

            except ValueError:

                pass

    if (
        fps <= 0
        or not np.isfinite(fps)
    ):

        fps = fallback_fps

    # ------------------------------------------------
    # width / height
    # ------------------------------------------------

    try:

        width = int(
            stream.get(
                "width",
                fallback_width,
            )
        )

    except (
        TypeError,
        ValueError,
    ):

        width = fallback_width

    try:

        height = int(
            stream.get(
                "height",
                fallback_height,
            )
        )

    except (
        TypeError,
        ValueError,
    ):

        height = fallback_height

    if width <= 0:

        width = fallback_width

    if height <= 0:

        height = fallback_height

    return (
        float(
            fps
        ),
        int(
            width
        ),
        int(
            height
        ),
    )


# ============================================================
# Dog Feature Extraction
# ============================================================

def extract_dog_features(
    data: np.ndarray,
    fps: float = 30.0,
    image_width: int = 1920,
    image_height: int = 1080,
):
    """
    犬ViTPose特徴量抽出。

    入力:
        shape = (frames, 17, 3)

    channels:
        0 = x
        1 = y
        2 = confidence

    ただし、本関数では
        x
        y
    のみを使用し、
    confidenceは完全に無視する。

    Parameters
    ----------
    data : np.ndarray
        入力ポーズ配列。shape = (frames, 17, 3)
    fps : float, default 30.0
        フレームレート (frames / sec)。
        速度・加速度を
            pixels / sec
            pixels / sec²
        の物理単位へ変換するために使用する。
        実際の fps が分かっている場合は呼び出し側で必ず指定すること。
    image_width : int, default 1920
        画像全体の幅 (pixels)。
        グローバル正規化 (x / image_width) で使う。
    image_height : int, default 1080
        画像全体の高さ (pixels)。
        グローバル正規化 (y / image_height) で使う。

    Returns
    -------
    dict
    """

    # ========================================================
    # Validation
    # ========================================================

    if data.ndim != 3:

        raise ValueError(
            "Expected 3D array, "
            f"got shape={data.shape}"
        )

    if data.shape[1] != 17:

        raise ValueError(
            "Expected 17 keypoints, "
            f"got {data.shape[1]}"
        )

    if data.shape[2] < 2:

        raise ValueError(
            "Expected at least [x, y], "
            f"got {data.shape[2]} channels"
        )

    # ========================================================
    # Time step
    #
    # 速度・加速度を物理単位 (sec) へ変換するための dt。
    # 1サンプル = 1/fps 秒と仮定する。
    # ========================================================

    if fps <= 0:

        raise ValueError(
            "fps must be > 0, "
            f"got {fps}"
        )

    dt = 1.0 / float(
        fps
    )

    # ========================================================
    # Image size
    #
    # グローバル正規化用。
    # 0以下なら fallback 扱い。
    # ========================================================

    if image_width <= 0:

        print(
            "[GLOBAL WARNING] "
            f"image_width={image_width} <= 0 "
            "-> global features will be NaN"
        )

    if image_height <= 0:

        print(
            "[GLOBAL WARNING] "
            f"image_height={image_height} <= 0 "
            "-> global features will be NaN"
        )

    # ========================================================
    # Basic information
    # ========================================================

    features = {}

    n_frames = data.shape[0]

    # 監査用
    features[
        "dog_vitpose__image_width"
    ] = image_width

    features[
        "dog_vitpose__image_height"
    ] = image_height

    features[
        "dog_vitpose__n_frames"
    ] = n_frames

    # ========================================================
    # Split coordinates
    #
    # confidenceは意図的に使用しない。
    # ========================================================

    x = data[:, :, 0].astype(
        np.float64
    )

    y = data[:, :, 1].astype(
        np.float64
    )

    # ========================================================
    # Detection mask
    #
    # x = 0 AND y = 0
    # を未検出 / 無効値として扱う。
    # ========================================================

    detected_mask = ~(
        (x == 0)
        & (y == 0)
    )

    # --------------------------------------------------------
    # NaN / inf も無効
    # --------------------------------------------------------

    finite_mask = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    valid_mask = (
        detected_mask
        & finite_mask
    )

    # ========================================================
    # Convert invalid coordinates to NaN
    # ========================================================

    x_valid = np.where(
        valid_mask,
        x,
        np.nan,
    )

    y_valid = np.where(
        valid_mask,
        y,
        np.nan,
    )

    points = np.stack(
        [
            x_valid,
            y_valid,
        ],
        axis=2,
    )

    # ========================================================
    # 1. Raw Position Features
    # ========================================================

    for joint_idx, joint_name in enumerate(
        DOG_KEYPOINTS
    ):

        add_statistics(
            features,
            (
                f"dog_vitpose__{joint_name}"
                "__x"
            ),
            x_valid[
                :,
                joint_idx
            ],
        )

        add_statistics(
            features,
            (
                f"dog_vitpose__{joint_name}"
                "__y"
            ),
            y_valid[
                :,
                joint_idx
            ],
        )

    # ========================================================
    # Movement from Initial Position
    #
    # 各関節について、最初に検出できた座標を基準にする。
    # ========================================================

    for joint_idx, joint_name in enumerate(
        DOG_KEYPOINTS
    ):

        joint_x = x_valid[
            :,
            joint_idx
        ]

        joint_y = y_valid[
            :,
            joint_idx
        ]

        valid_x_indices = np.flatnonzero(
            np.isfinite(joint_x)
        )

        valid_y_indices = np.flatnonzero(
            np.isfinite(joint_y)
        )

        if len(valid_x_indices) == 0:

            movement_x = np.array(
                [],
                dtype=np.float64,
            )

        else:

            initial_x = joint_x[
                valid_x_indices[0]
            ]

            movement_x = np.abs(
                joint_x
                - initial_x
            )

        if len(valid_y_indices) == 0:

            movement_y = np.array(
                [],
                dtype=np.float64,
            )

        else:

            initial_y = joint_y[
                valid_y_indices[0]
            ]

            movement_y = np.abs(
                joint_y
                - initial_y
            )

        add_statistics(
            features,
            (
                f"dog_vitpose__{joint_name}"
                "__movement_from_initial_x"
            ),
            movement_x,
        )

        add_statistics(
            features,
            (
                f"dog_vitpose__{joint_name}"
                "__movement_from_initial_y"
            ),
            movement_y,
        )

    # ========================================================
    # 2. Body Center
    #
    # neck と root_of_tail の中点
    # ========================================================

    neck = points[
        :,
        3,
        :
    ]

    root_of_tail = points[
        :,
        4,
        :
    ]

    body_center = (
        neck
        + root_of_tail
    ) / 2.0

    # ========================================================
    # 3. Relative Position Features
    # ========================================================

    for joint_idx, joint_name in enumerate(
        DOG_KEYPOINTS
    ):

        relative = (
            points[
                :,
                joint_idx,
                :
            ]
            - body_center
        )

        add_statistics(
            features,
            (
                f"dog_vitpose__{joint_name}"
                "__relative_x"
            ),
            relative[
                :,
                0
            ],
        )

        add_statistics(
            features,
            (
                f"dog_vitpose__{joint_name}"
                "__relative_y"
            ),
            relative[
                :,
                1
            ],
        )

    # ========================================================
    # 4. Skeleton Distance Features
    # ========================================================

    for (
        bone_name,
        index_a,
        index_b,
    ) in DOG_BONES:

        distance = calculate_distance(
            points[
                :,
                index_a,
                :
            ],
            points[
                :,
                index_b,
                :
            ],
        )

        add_statistics(
            features,
            (
                "dog_vitpose__bone"
                f"__{bone_name}"
            ),
            distance,
        )

    # ========================================================
    # 5. Additional Anatomical Distances
    # ========================================================

    anatomical_distances = [

        (
            "eye_distance",
            0,
            1,
        ),

        (
            "shoulder_width",
            5,
            8,
        ),

        (
            "hip_width",
            11,
            14,
        ),

        (
            "left_front_to_left_back_paw",
            7,
            13,
        ),

        (
            "right_front_to_right_back_paw",
            10,
            16,
        ),

        (
            "front_paw_distance",
            7,
            10,
        ),

        (
            "back_paw_distance",
            13,
            16,
        ),

        # ------------------------------------------------
        # 尻尾の付け根 <-> 各足 の距離
        #
        # index:
        #   4  root_of_tail (尾の付け根)
        #   7  left_front_paw
        #   10 right_front_paw
        #   13 left_back_paw
        #   16 right_back_paw
        #
        # 「尻尾の先端」は 17 keypoints に存在しないため、
        # 測れるのは付け根基準の距離のみ。
        # ------------------------------------------------

        (
            "root_of_tail_to_left_front_paw",
            4,
            7,
        ),

        (
            "root_of_tail_to_right_front_paw",
            4,
            10,
        ),

        (
            "root_of_tail_to_left_back_paw",
            4,
            13,
        ),

        (
            "root_of_tail_to_right_back_paw",
            4,
            16,
        ),
    ]

    for (
        distance_name,
        index_a,
        index_b,
    ) in anatomical_distances:

        distance = calculate_distance(
            points[
                :,
                index_a,
                :
            ],
            points[
                :,
                index_b,
                :
            ],
        )

        add_statistics(
            features,
            (
                "dog_vitpose__distance"
                f"__{distance_name}"
            ),
            distance,
        )

    # ========================================================
    # 5.5 Nose-to-Floor Distance (鼻と床の距離)
    #
    # 「床」の定義 (ユーザー確定):
    #   そのフレームで最も低い足の y 座標 (足ライン)
    #
    #   画像座標系は y 下向き正なので、
    #   y の最大値 = 画面最下位 = 最も床に近い足。
    #
    #   d_floor(t) = max(y_LF, y_RF, y_LB, y_RB) - y_nose
    #
    # 想定される挙動:
    #   立位 / 通常姿勢    -> 正の値 (鼻は足ラインより上)
    #   床をクンクン嗅ぐ    -> 0 に近づく
    #   頭を足の間に入れる  -> 負にもなり得る
    #
    # 素のピクセル距離は犬とカメラの距離で
    # スケールが変わるため、
    # 体軸長 (neck <-> root_of_tail 距離) で
    # 正規化した版も併せて出力する。
    # ========================================================

    # --------------------------------------------------------
    # 4つの足の y 座標を (4, n_frames) に積む
    #
    # index:
    #   7  left_front_paw
    #   10 right_front_paw
    #   13 left_back_paw
    #   16 right_back_paw
    # --------------------------------------------------------

    paw_y_stack = np.stack(
        [
            y_valid[:, 7],
            y_valid[:, 10],
            y_valid[:, 13],
            y_valid[:, 16],
        ],
        axis=0,
    )

    # --------------------------------------------------------
    # フレームごとの足ライン (床の推定 y 座標)
    #
    # 有効な足の中で最大の y (= 最も低い足)。
    # 全ての足が未検出のフレームは NaN のまま。
    # --------------------------------------------------------

    floor_y = framewise_nanmax(
        paw_y_stack
    )

    # --------------------------------------------------------
    # 鼻と床の距離 (ピクセル)
    #
    # 画像座標系で y 下向き正なので、
    # floor_y - nose_y が「鼻が足ラインより何ピクセル上か」
    # を表す。
    # --------------------------------------------------------

    nose_floor_distance = (
        floor_y
        - y_valid[:, 2]
    )

    add_statistics(
        features,
        (
            "dog_vitpose__distance"
            "__nose_to_floor"
        ),
        nose_floor_distance,
    )

    # --------------------------------------------------------
    # 体軸長 (neck <-> root_of_tail) で正規化した版
    #
    # カメラ距離によるスケール変動への対策。
    # 体軸長が取得できないフレームは NaN。
    # --------------------------------------------------------

    body_axis_length = calculate_distance(
        points[:, 3, :],
        points[:, 4, :],
    )

    nose_floor_normalized = np.full(
        n_frames,
        np.nan,
        dtype=np.float64,
    )

    valid_normalized = (
        np.isfinite(nose_floor_distance)
        & np.isfinite(body_axis_length)
        & (body_axis_length > 0)
    )

    nose_floor_normalized[valid_normalized] = (
        nose_floor_distance[valid_normalized]
        / body_axis_length[valid_normalized]
    )

    add_statistics(
        features,
        (
            "dog_vitpose__distance"
            "__nose_to_floor_normalized"
        ),
        nose_floor_normalized,
    )

    # ========================================================
    # 6. Joint Angle Features
    # ========================================================

    angle_definitions = [

        (
            "left_elbow",
            5,
            6,
            7,
        ),

        (
            "right_elbow",
            8,
            9,
            10,
        ),

        (
            "left_knee",
            11,
            12,
            13,
        ),

        (
            "right_knee",
            14,
            15,
            16,
        ),

        (
            "left_shoulder",
            2,
            3,
            5,
        ),

        (
            "right_shoulder",
            2,
            3,
            8,
        ),

        (
            "left_hip",
            3,
            4,
            11,
        ),

        (
            "right_hip",
            3,
            4,
            14,
        ),
    ]

    for (
        angle_name,
        index_a,
        index_b,
        index_c,
    ) in angle_definitions:

        angle = calculate_angle(
            points[
                :,
                index_a,
                :
            ],
            points[
                :,
                index_b,
                :
            ],
            points[
                :,
                index_c,
                :
            ],
        )

        add_statistics(
            features,
            (
                "dog_vitpose__angle"
                f"__{angle_name}"
            ),
            angle,
        )

    # ========================================================
    # 7. Motion Features
    # ========================================================

    all_joint_speed = []

    for joint_idx, joint_name in enumerate(
        DOG_KEYPOINTS
    ):

        joint_points = points[
            :,
            joint_idx,
            :
        ]

        if n_frames < 2:

            speed = np.array(
                [],
                dtype=np.float64,
            )

            acceleration = np.array(
                [],
                dtype=np.float64,
            )

        else:

            # ------------------------------------------------
            # displacement:
            #   shape = (n_frames - 1, 2)
            #   unit   = pixels / frame
            # ------------------------------------------------

            displacement = (
                np.diff(
                    joint_points,
                    axis=0,
                )
            )

            # ------------------------------------------------
            # velocity:
            #   shape = (n_frames - 1, 2)
            #   unit   = pixels / sec
            # ------------------------------------------------

            velocity = (
                displacement
                / dt
            )

            # ------------------------------------------------
            # speed:
            #   shape = (n_frames - 1,)
            #   unit   = pixels / sec
            #   |v|
            # ------------------------------------------------

            speed = np.linalg.norm(
                velocity,
                axis=1,
            )

            # ------------------------------------------------
            # acceleration:
            #   shape = (n_frames - 2,)
            #   unit   = pixels / sec²
            #
            #   np.diff(speed) は接線方向 |v| の時間変化で
            #   曲線運動の求心成分が落ちるため、
            #   速度ベクトルを 2 回差分して magnitude を取る。
            # ------------------------------------------------

            acceleration_vector = (
                np.diff(
                    velocity,
                    axis=0,
                )
                / dt
            )

            acceleration = np.linalg.norm(
                acceleration_vector,
                axis=1,
            )

        add_statistics(
            features,
            (
                f"dog_vitpose__{joint_name}"
                "__speed"
            ),
            speed,
        )

        add_statistics(
            features,
            (
                f"dog_vitpose__{joint_name}"
                "__acceleration"
            ),
            acceleration,
        )

        all_joint_speed.append(
            speed
        )

    # ========================================================
    # 8. Body Center Motion
    # ========================================================

    if n_frames < 2:

        center_displacement = np.array(
            [],
            dtype=np.float64,
        )

        body_center_acceleration = np.array(
            [],
            dtype=np.float64,
        )

    else:

        # ------------------------------------------------
        # body_center velocity / speed
        #   unit = pixels / sec
        # ------------------------------------------------

        center_velocity = (
            np.diff(
                body_center,
                axis=0,
            )
            / dt
        )

        center_displacement = np.linalg.norm(
            center_velocity,
            axis=1,
        )

        # ------------------------------------------------
        # body_center acceleration
        #   unit = pixels / sec²
        #   速度ベクトル差分の magnitude を取る
        # ------------------------------------------------

        center_acceleration_vector = (
            np.diff(
                center_velocity,
                axis=0,
            )
            / dt
        )

        body_center_acceleration = np.linalg.norm(
            center_acceleration_vector,
            axis=1,
        )

    add_statistics(
        features,
        "dog_vitpose__body_center__speed",
        center_displacement,
    )

    add_statistics(
        features,
        "dog_vitpose__body_center__acceleration",
        body_center_acceleration,
    )

    # ========================================================
    # 9. Motion Energy
    #
    # 全関節の速度のフレーム平均
    # ========================================================

    if n_frames < 2:

        motion_energy = np.array(
            [],
            dtype=np.float64,
        )

    else:

        speed_matrix = np.full(
            (
                len(DOG_KEYPOINTS),
                n_frames - 1,
            ),
            np.nan,
            dtype=np.float64,
        )

        for joint_idx, speed in enumerate(
            all_joint_speed
        ):

            speed_matrix[
                joint_idx,
                :
            ] = speed

        motion_energy = framewise_nanmean(
            speed_matrix
        )

    add_statistics(
        features,
        "dog_vitpose__motion_energy",
        motion_energy,
    )

    # ========================================================
    # 10. Body Bounding Box Features
    # ========================================================

    body_width = np.full(
        n_frames,
        np.nan,
        dtype=np.float64,
    )

    body_height = np.full(
        n_frames,
        np.nan,
        dtype=np.float64,
    )

    for frame_idx in range(
        n_frames
    ):

        frame_x = x_valid[
            frame_idx
        ]

        frame_y = y_valid[
            frame_idx
        ]

        valid_x = frame_x[
            np.isfinite(frame_x)
        ]

        valid_y = frame_y[
            np.isfinite(frame_y)
        ]

        if len(valid_x) > 0:

            body_width[
                frame_idx
            ] = (
                np.max(valid_x)
                - np.min(valid_x)
            )

        if len(valid_y) > 0:

            body_height[
                frame_idx
            ] = (
                np.max(valid_y)
                - np.min(valid_y)
            )

    # ========================================================
    # 11. Normalized Position Features
    #
    # 各フレームの犬のバウンディングボックスを基準に、
    # x/y座標を0〜1へ正規化する。
    # ========================================================

    normalized_x = np.full(
        (
            n_frames,
            len(DOG_KEYPOINTS),
        ),
        np.nan,
        dtype=np.float64,
    )

    normalized_y = np.full(
        (
            n_frames,
            len(DOG_KEYPOINTS),
        ),
        np.nan,
        dtype=np.float64,
    )

    for frame_idx in range(
        n_frames
    ):

        frame_x = x_valid[
            frame_idx
        ]

        frame_y = y_valid[
            frame_idx
        ]

        valid_x = np.isfinite(
            frame_x
        )

        valid_y = np.isfinite(
            frame_y
        )

        if np.isfinite(body_width[frame_idx]) and body_width[frame_idx] > 0:

            normalized_x[
                frame_idx,
                valid_x,
            ] = (
                frame_x[valid_x]
                - np.min(frame_x[valid_x])
            ) / body_width[frame_idx]

        if np.isfinite(body_height[frame_idx]) and body_height[frame_idx] > 0:

            normalized_y[
                frame_idx,
                valid_y,
            ] = (
                frame_y[valid_y]
                - np.min(frame_y[valid_y])
            ) / body_height[frame_idx]

    for joint_idx, joint_name in enumerate(
        DOG_KEYPOINTS
    ):

        add_statistics(
            features,
            (
                f"dog_vitpose__{joint_name}"
                "__normalized_x"
            ),
            normalized_x[
                :,
                joint_idx
            ],
        )

        add_statistics(
            features,
            (
                f"dog_vitpose__{joint_name}"
                "__normalized_y"
            ),
            normalized_y[
                :,
                joint_idx
            ],
        )

    add_statistics(
        features,
        "dog_vitpose__body_width",
        body_width,
    )

    add_statistics(
        features,
        "dog_vitpose__body_height",
        body_height,
    )

    aspect_ratio = np.full(
        n_frames,
        np.nan,
        dtype=np.float64,
    )

    valid_aspect = (
        np.isfinite(body_width)
        & np.isfinite(body_height)
        & (body_height > 0)
    )

    aspect_ratio[
        valid_aspect
    ] = (
        body_width[
            valid_aspect
        ]
        /
        body_height[
            valid_aspect
        ]
    )

    add_statistics(
        features,
        "dog_vitpose__body__aspect_ratio",
        aspect_ratio,
    )

    # ========================================================
    # 11. Body Axis / Orientation
    #
    # neck -> root_of_tail
    # ========================================================

    body_vector = (
        root_of_tail
        - neck
    )

    body_orientation = np.full(
        n_frames,
        np.nan,
        dtype=np.float64,
    )

    valid_orientation = np.all(
        np.isfinite(body_vector),
        axis=1,
    )

    body_orientation[
        valid_orientation
    ] = np.arctan2(
        body_vector[
            valid_orientation,
            1
        ],
        body_vector[
            valid_orientation,
            0
        ],
    )

    add_statistics(
        features,
        "dog_vitpose__body__orientation",
        body_orientation,
    )

    # ========================================================
    # 11.5 Body Center Image Position
    #
    # ViTPose の出力は既に 0~1 の正規化座標系。
    # つまり body_center の x, y はそのまま
    # 「画像内の相対位置 (0~1)」を表す。
    #
    # Dog-BBox 正規化と違い、
    #   「犬が画面のどこにいるか」
    # が保持される。
    #
    # 最小スコープ:
    #   mean / std / range
    #   x / y
    #   -> 6 列のみ追加
    #
    # 既存特徴量 (raw / relative / dog-bbox) と
    # 多重共線性を最小化するため、
    # 全関節 x 統計量ではなく body_center のみ。
    # ========================================================

    body_center_x = body_center[
        :,
        0
    ]

    body_center_y = body_center[
        :,
        1
    ]

    add_statistics(
        features,
        (
            "dog_vitpose__body_center"
            "__image_position_x"
        ),
        body_center_x,
    )

    add_statistics(
        features,
        (
            "dog_vitpose__body_center"
            "__image_position_y"
        ),
        body_center_y,
    )

    # ========================================================
    # 12. Left / Right Symmetry Features
    # ========================================================

    symmetry_pairs = [

        (
            "front_leg_length",
            5,
            6,
            8,
            9,
        ),

        (
            "front_lower_leg_length",
            6,
            7,
            9,
            10,
        ),

        (
            "back_leg_length",
            11,
            12,
            14,
            15,
        ),

        (
            "back_lower_leg_length",
            12,
            13,
            15,
            16,
        ),
    ]

    for (
        name,
        left_a,
        left_b,
        right_a,
        right_b,
    ) in symmetry_pairs:

        left_distance = calculate_distance(
            points[
                :,
                left_a,
                :
            ],
            points[
                :,
                left_b,
                :
            ],
        )

        right_distance = calculate_distance(
            points[
                :,
                right_a,
                :
            ],
            points[
                :,
                right_b,
                :
            ],
        )

        difference = (
            left_distance
            - right_distance
        )

        absolute_difference = np.abs(
            difference
        )

        add_statistics(
            features,
            (
                "dog_vitpose__symmetry"
                f"__{name}"
            ),
            difference,
        )

        add_statistics(
            features,
            (
                "dog_vitpose__symmetry_abs"
                f"__{name}"
            ),
            absolute_difference,
        )

    # ========================================================
    # 13. Limb Coordination
    # ========================================================

    speed_dict = {}

    for joint_idx, joint_name in enumerate(
        DOG_KEYPOINTS
    ):

        joint_points = points[
            :,
            joint_idx,
            :
        ]

        if n_frames < 2:

            speed_dict[
                joint_name
            ] = np.array(
                [],
                dtype=np.float64,
            )

        else:

            joint_velocity = (
                np.diff(
                    joint_points,
                    axis=0,
                )
                / dt
            )

            speed_dict[
                joint_name
            ] = np.linalg.norm(
                joint_velocity,
                axis=1,
            )

    coordination_pairs = [

        (
            "front_paw",
            "left_front_paw",
            "right_front_paw",
        ),

        (
            "back_paw",
            "left_back_paw",
            "right_back_paw",
        ),

        (
            "left_front_back",
            "left_front_paw",
            "left_back_paw",
        ),

        (
            "right_front_back",
            "right_front_paw",
            "right_back_paw",
        ),

        (
            "diagonal_left_front_right_back",
            "left_front_paw",
            "right_back_paw",
        ),

        (
            "diagonal_right_front_left_back",
            "right_front_paw",
            "left_back_paw",
        ),
    ]

    for (
        name,
        joint_a,
        joint_b,
    ) in coordination_pairs:

        correlation = safe_correlation(
            speed_dict[
                joint_a
            ],
            speed_dict[
                joint_b
            ],
        )

        features[
            "dog_vitpose__coordination"
            f"__{name}"
            "__speed_correlation"
        ] = correlation

    # ========================================================
    # 14. Pose Spread
    #
    # 身体がどれくらい広がっているか
    # ========================================================

    pose_spread = np.full(
        n_frames,
        np.nan,
        dtype=np.float64,
    )

    for frame_idx in range(
        n_frames
    ):

        frame_points = points[
            frame_idx
        ]

        valid_points = frame_points[
            np.all(
                np.isfinite(
                    frame_points
                ),
                axis=1,
            )
        ]

        if len(valid_points) < 2:
            continue

        center = np.mean(
            valid_points,
            axis=0,
        )

        distances_from_center = np.linalg.norm(
            valid_points
            - center,
            axis=1,
        )

        pose_spread[
            frame_idx
        ] = np.mean(
            distances_from_center
        )

    add_statistics(
        features,
        "dog_vitpose__pose_spread",
        pose_spread,
    )

    return features


# ============================================================
# Dataset Processing
# ============================================================

def process_dog_dataset(
    root_path,
    output_dir,
    session_result_excel,
    default_fps: float = 30.0,
):
    """
    全Session / PHASEについて
    犬ViTPose特徴量を抽出する。

    PREは処理しない。

    カメラごとにCSVを分割する。

    出力:
        dog_vitpose_features.xlsx
        （カメラごとに別シート）

    SESSION.xlsx:
        SESSION_ID -> RESULT

    RESULT:
        TRUE  -> 1
        FALSE -> 0

    Parameters
    ----------
    root_path : str | Path
        CRONOS_SESSION ルート (S001, S002, ... を含むディレクトリ)。
    output_dir : str | Path
        出力ディレクトリ。
    session_result_excel : str | Path
        SESSION.xlsx のパス。
    default_fps : float, default 30.0
        動画ファイルが見つからない / ffprobe が無い等の
        フォールバック fps。
    """

    root = Path(
        root_path
    )

    output_dir = Path(
        output_dir
    )

    session_result_excel = Path(
        session_result_excel
    )

    # ========================================================
    # 1. SESSION RESULTS読み込み
    # ========================================================

    session_result_map = load_session_results(
        session_result_excel
    )

    # ========================================================
    # 2. Pose files探索
    # ========================================================

    files = find_dog_pose_files(
        root
    )

    print()
    print(
        f"[DOG] Found {len(files)} files"
    )

    if len(files) == 0:

        print(
            "[DOG WARNING] "
            "dog_pose_vitpose_huge.npy が見つかりません。"
        )

        return pd.DataFrame()

    # ========================================================
    # 3. Feature extraction
    # ========================================================

    rows = []

    for index, item in enumerate(
        files,
        start=1,
    ):

        path = item["path"]

        print(
            f"[DOG {index}/{len(files)}] "
            f"{item['session']} | "
            f"{item['phase']} | "
            f"{item['camera']}"
        )

        try:

            # ------------------------------------------------
            # Load NPY
            # ------------------------------------------------

            data = np.load(
                path
            )

            # ------------------------------------------------
            # Detect video meta (fps / width / height)
            #
            # 同名動画ファイル -> ffprobe で 1 回で取得
            # 無ければ default_fps + 1920x1080 fallback
            # ------------------------------------------------

            source_video = find_source_video(
                path,
                item["camera"],
            )

            if source_video is not None:

                (
                    fps,
                    image_width,
                    image_height,
                ) = probe_video_meta(
                    source_video,
                    fallback_fps=default_fps,
                )

            else:

                print(
                    "[META WARNING] "
                    f"video not found for {path.name} "
                    "-> fallback fps + 1920x1080"
                )

                fps = default_fps

                image_width = 1920

                image_height = 1080

            # ------------------------------------------------
            # Extract x/y features
            # ------------------------------------------------

            features = extract_dog_features(
                data,
                fps=fps,
                image_width=image_width,
                image_height=image_height,
            )

            # ------------------------------------------------
            # Audit: fps を row に残しておくと
            # 後段の解析で単位換算ミスを防げる
            # ------------------------------------------------

            features[
                "dog_vitpose__source_fps"
            ] = fps

            # ------------------------------------------------
            # Session result
            # ------------------------------------------------

            session = item["session"]

            result = session_result_map.get(
                (
                    session,
                    item["phase"],
                ),
                np.nan,
            )

            if pd.isna(result):

                print(
                    "[DOG WARNING] "
                    f"RESULT not found for "
                    f"SESSION_ID={session}"
                )

            # ------------------------------------------------
            # Create row
            # ------------------------------------------------

            row = {

                "session":
                    session,

                "phase":
                    item["phase"],

                "camera":
                    item["camera"],

                "result":
                    result,

                "source_file":
                    path.name,

                "status":
                    "success",
            }

            row.update(
                features
            )

            rows.append(
                row
            )

        except Exception as error:

            print()
            print(
                f"[DOG ERROR] {path}"
            )

            print(
                error
            )

            session = item["session"]

            result = session_result_map.get(
                (
                    session,
                    item["phase"],
                ),
                np.nan,
            )

            rows.append(
                {

                    "session":
                        session,

                    "phase":
                        item["phase"],

                    "camera":
                        item["camera"],

                    "result":
                        result,

                    "source_file":
                        path.name,

                    "status":
                        f"error: {error}",
                }
            )

    # ========================================================
    # 4. DataFrame
    # ========================================================

    dataframe = pd.DataFrame(
        rows
    )

    if dataframe.empty:

        print(
            "[DOG] No rows generated."
        )

        return dataframe

    # ========================================================
    # 5. Output directory
    # ========================================================

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # 6. Camera-specific sheets
    # ========================================================

    cameras = [
        "web",
        "zed",
        "gopro",
        "camera",
    ]

    output_excel = (
        output_dir
        / "dog_vitpose_features.xlsx"
    )
    dataframe = drop_time_features(dataframe)

    with pd.ExcelWriter(
        output_excel,
        engine="openpyxl",
    ) as writer:

        for camera in cameras:

            camera_dataframe = dataframe[
                dataframe["camera"] == camera
            ].copy()

            # ------------------------------------------------
            # Sort
            # ------------------------------------------------

            if not camera_dataframe.empty:

                camera_dataframe = (
                    camera_dataframe
                    .sort_values(
                        by=[
                            "session",
                            "phase",
                        ]
                    )
                    .reset_index(
                        drop=True
                    )
                )

            camera_dataframe.to_excel(
                writer,
                sheet_name=camera,
                index=False,
            )

            print()
            print(
                f"[DOG] Saved sheet: {camera}"
            )

            print(
                f"[DOG] Rows: {len(camera_dataframe)}"
            )

    print()
    print(
        f"[DOG] Saved workbook: {output_excel}"
    )

    # ========================================================
    # 7. Summary
    # ========================================================

    print()
    print(
        "============================================================"
    )

    print(
        "[DOG] Processing complete"
    )

    print(
        f"[DOG] Total files: {len(files)}"
    )

    print(
        f"[DOG] Total rows: {len(dataframe)}"
    )

    print(
        f"[DOG] Output directory: {output_dir}"
    )

    print(
        "============================================================"
    )

    return dataframe


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    # ------------------------------------------------
    # Cross-PC 自動検出
    #
    # Main PC : C:\cronos_data_edit\CRONOS_SESSION
    # Sub  PC : D:\cronos_data_edit\CRONOS_SESSION
    #
    # 環境変数 CRONOS_SESSION_ROOT / CRONOS_SESSION_EXCEL
    # が定義されていればそちらを優先。
    # ------------------------------------------------

    ROOT_PATH = detect_cronos_root()

    SESSION_RESULT_EXCEL = detect_session_excel()

    # スクリプトの置き場所の data/output を先に見る (worktree から動かしても main に書かない。#681)
    OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "output"

    print()
    print(
        "============================================================"
    )

    print(
        f"[MAIN] ROOT_PATH        = {ROOT_PATH}"
    )

    print(
        f"[MAIN] SESSION.xlsx     = {SESSION_RESULT_EXCEL}"
    )

    print(
        f"[MAIN] OUTPUT_DIR       = {OUTPUT_DIR}"
    )

    print(
        "============================================================"
    )

    print()

    process_dog_dataset(
        root_path=ROOT_PATH,
        output_dir=OUTPUT_DIR,
        session_result_excel=SESSION_RESULT_EXCEL,
        default_fps=30.0,
    )