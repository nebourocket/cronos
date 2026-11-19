from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

PHASES = [
    "PHASE1",
    "PHASE2",
    "PHASE3",
]

HUMAN_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

CONF_THRESHOLD = 0.3


# ============================================================
# Camera detection
# ============================================================

def detect_camera(filename: str) -> str:
    """
    Detect camera type from filename.
    """

    name = filename.lower()

    if "web" in name:
        return "web"

    if "camera" in name:
        return "camera"

    if "gopro" in name:
        return "gopro"

    if "zed" in name:
        return "zed"

    return "unknown"


# ============================================================
# Find human ViTPose JSON files
# ============================================================

def find_human_pose_files(output_dir: Path):
    """
    Find human ViTPose JSON files.

    Human pose files:
        *_pose_vitpose.json

    Dog files such as:
        *_dog_pose_vitpose_huge.npy

    are ignored.
    """

    files = []

    for path in output_dir.glob("*.json"):
        name = path.name.lower()

        if "pose_vitpose" not in name:
            continue

        if "dog" in name:
            continue

        files.append(path)

    return sorted(files)


# ============================================================
# Load human tracks
# ============================================================

def load_human_tracks(json_path: Path):
    """
    Load human ViTPose JSON.

    Returns
    -------
    dict
        {
            track_id: {
                "frames": [...],
                "timestamps": [...],
                "keypoints": [...],
                "ages": [...]
            }
        }

    keypoints shape:
        (num_frames, 17, 3)

    The third value is confidence:
        [x, y, confidence]

    Coordinates are normalized to 0-1 according to
    the ViTPose generation code.
    """

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    tracks = {}

    for frame in data:
        frame_idx = frame.get("frame_idx")
        timestamp_sec = frame.get("timestamp_sec", np.nan)

        for person in frame.get("people", []):
            track_id = person.get("track_id")

            if track_id is None:
                continue

            keypoints = np.asarray(
                person.get("keypoints", []),
                dtype=float,
            )

            if keypoints.shape != (17, 3):
                continue

            age = person.get("age", 0)

            if track_id not in tracks:
                tracks[track_id] = {
                    "frames": [],
                    "timestamps": [],
                    "keypoints": [],
                    "ages": [],
                }

            tracks[track_id]["frames"].append(frame_idx)
            tracks[track_id]["timestamps"].append(timestamp_sec)
            tracks[track_id]["keypoints"].append(keypoints)
            tracks[track_id]["ages"].append(age)

    return tracks


# ============================================================
# Statistics
# ============================================================

def add_statistics(
    features: dict,
    prefix: str,
    values,
):
    """
    Add standard statistics.
    """

    values = np.asarray(values, dtype=float)

    finite_values = values[np.isfinite(values)]

    if finite_values.size == 0:
        features[f"{prefix}__mean"] = np.nan
        features[f"{prefix}__std"] = np.nan
        features[f"{prefix}__var"] = np.nan
        features[f"{prefix}__min"] = np.nan
        features[f"{prefix}__max"] = np.nan
        features[f"{prefix}__median"] = np.nan
        features[f"{prefix}__range"] = np.nan
        return

    features[f"{prefix}__mean"] = np.mean(finite_values)
    features[f"{prefix}__std"] = np.std(finite_values)
    features[f"{prefix}__var"] = np.var(finite_values)
    features[f"{prefix}__min"] = np.min(finite_values)
    features[f"{prefix}__max"] = np.max(finite_values)
    features[f"{prefix}__median"] = np.median(finite_values)
    features[f"{prefix}__range"] = (
        np.max(finite_values) - np.min(finite_values)
    )


# ============================================================
# Distance
# ============================================================

def calculate_distance(p1, p2):
    """
    Euclidean distance between two 2D points.
    """

    if not (
        np.all(np.isfinite(p1))
        and np.all(np.isfinite(p2))
    ):
        return np.nan

    return np.linalg.norm(
        np.asarray(p1) - np.asarray(p2)
    )


# ============================================================
# Angle
# ============================================================

def calculate_angle(p1, p2, p3):
    """
    Calculate angle p1-p2-p3 in degrees.
    """

    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    p3 = np.asarray(p3, dtype=float)

    if not (
        np.all(np.isfinite(p1))
        and np.all(np.isfinite(p2))
        and np.all(np.isfinite(p3))
    ):
        return np.nan

    v1 = p1 - p2
    v2 = p3 - p2

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 == 0 or norm2 == 0:
        return np.nan

    cosine = np.dot(v1, v2) / (norm1 * norm2)

    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


# ============================================================
# Human feature extraction
# ============================================================

def extract_human_features(
    keypoints,
    timestamps,
    ages,
    track_id,
):
    """
    Extract features from one human track.

    Parameters
    ----------
    keypoints : np.ndarray
        Shape: (T, 17, 3)
        [x, y, confidence]

    timestamps : np.ndarray
        Shape: (T,)

    ages : np.ndarray
        Tracker age for each frame.

    track_id : int
        Human tracking ID.

    Returns
    -------
    dict
        Extracted features.
    """

    keypoints = np.asarray(keypoints, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)
    ages = np.asarray(ages, dtype=float)

    features = {}

    features["human_vitpose__track_id"] = track_id

    if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
        return features

    T = keypoints.shape[0]

    # --------------------------------------------------------
    # Basic validity
    # --------------------------------------------------------

    x = keypoints[:, :, 0]
    y = keypoints[:, :, 1]
    confidence = keypoints[:, :, 2]

    finite_mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(confidence)
    )

    confidence_mask = confidence >= CONF_THRESHOLD

    zero_coordinate_mask = (
        (x == 0)
        & (y == 0)
    )

    # age == 0 means that the tracker has an actual
    # detection in the current frame.
    tracking_valid = ages == 0

    valid_mask = (
        finite_mask
        & confidence_mask
        & (~zero_coordinate_mask)
        & tracking_valid[:, None]
    )

    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    valid_timestamps = timestamps[
        np.isfinite(timestamps)
    ]

    if valid_timestamps.size >= 2:
        features["human_vitpose__duration_sec"] = (
            np.max(valid_timestamps)
            - np.min(valid_timestamps)
        )
    else:
        features["human_vitpose__duration_sec"] = np.nan

    # --------------------------------------------------------
    # Tracking features
    # --------------------------------------------------------

    if T > 0:
        features["human_vitpose__tracking_valid_ratio"] = (
            np.mean(tracking_valid)
        )

        features["human_vitpose__tracking_age_mean"] = (
            np.mean(ages)
        )

        features["human_vitpose__tracking_age_max"] = (
            np.max(ages)
        )
    else:
        features["human_vitpose__tracking_valid_ratio"] = np.nan
        features["human_vitpose__tracking_age_mean"] = np.nan
        features["human_vitpose__tracking_age_max"] = np.nan

    # --------------------------------------------------------
    # Keypoint statistics
    # --------------------------------------------------------

    for i, name in enumerate(HUMAN_KEYPOINTS):

        valid = valid_mask[:, i]

        x_values = np.where(valid, x[:, i], np.nan)
        y_values = np.where(valid, y[:, i], np.nan)
        conf_values = np.where(
            valid,
            confidence[:, i],
            np.nan,
        )

        add_statistics(
            features,
            f"human_vitpose__{name}__x",
            x_values,
        )

        add_statistics(
            features,
            f"human_vitpose__{name}__y",
            y_values,
        )

        add_statistics(
            features,
            f"human_vitpose__{name}__confidence",
            conf_values,
        )

        features[
            f"human_vitpose__{name}__valid_ratio"
        ] = np.mean(valid)

    # --------------------------------------------------------
    # Body center
    # --------------------------------------------------------

    left_hip = 11
    right_hip = 12

    hip_valid = (
        valid_mask[:, left_hip]
        & valid_mask[:, right_hip]
    )

    hip_center_x = np.where(
        hip_valid,
        (
            x[:, left_hip]
            + x[:, right_hip]
        ) / 2.0,
        np.nan,
    )

    hip_center_y = np.where(
        hip_valid,
        (
            y[:, left_hip]
            + y[:, right_hip]
        ) / 2.0,
        np.nan,
    )

    add_statistics(
        features,
        "human_vitpose__body_center_x",
        hip_center_x,
    )

    add_statistics(
        features,
        "human_vitpose__body_center_y",
        hip_center_y,
    )

    # --------------------------------------------------------
    # Relative coordinates
    # --------------------------------------------------------

    for i, name in enumerate(HUMAN_KEYPOINTS):

        relative_x = np.where(
            valid_mask[:, i] & hip_valid,
            x[:, i] - hip_center_x,
            np.nan,
        )

        relative_y = np.where(
            valid_mask[:, i] & hip_valid,
            y[:, i] - hip_center_y,
            np.nan,
        )

        add_statistics(
            features,
            f"human_vitpose__{name}__relative_x",
            relative_x,
        )

        add_statistics(
            features,
            f"human_vitpose__{name}__relative_y",
            relative_y,
        )

    # --------------------------------------------------------
    # Body distances
    # --------------------------------------------------------

    body_pairs = {
        "shoulder_width": (5, 6),
        "hip_width": (11, 12),

        "left_upper_arm": (5, 7),
        "left_forearm": (7, 9),

        "right_upper_arm": (6, 8),
        "right_forearm": (8, 10),

        "left_thigh": (11, 13),
        "left_shin": (13, 15),

        "right_thigh": (12, 14),
        "right_shin": (14, 16),

        "left_shoulder_to_hip": (5, 11),
        "right_shoulder_to_hip": (6, 12),
    }

    for name, (a, b) in body_pairs.items():

        distances = np.full(T, np.nan)

        pair_valid = (
            valid_mask[:, a]
            & valid_mask[:, b]
        )

        for t in np.where(pair_valid)[0]:
            distances[t] = calculate_distance(
                keypoints[t, a, :2],
                keypoints[t, b, :2],
            )

        add_statistics(
            features,
            f"human_vitpose__body_distance__{name}",
            distances,
        )

    # --------------------------------------------------------
    # Joint angles
    # --------------------------------------------------------

    joint_angles = {
        "left_elbow": (5, 7, 9),
        "right_elbow": (6, 8, 10),

        "left_knee": (11, 13, 15),
        "right_knee": (12, 14, 16),
    }

    for name, (a, b, c) in joint_angles.items():

        angles = np.full(T, np.nan)

        angle_valid = (
            valid_mask[:, a]
            & valid_mask[:, b]
            & valid_mask[:, c]
        )

        for t in np.where(angle_valid)[0]:
            angles[t] = calculate_angle(
                keypoints[t, a, :2],
                keypoints[t, b, :2],
                keypoints[t, c, :2],
            )

        add_statistics(
            features,
            f"human_vitpose__angle__{name}",
            angles,
        )

    # --------------------------------------------------------
    # Joint velocity / acceleration
    # --------------------------------------------------------

    for i, name in enumerate(HUMAN_KEYPOINTS):

        velocity = np.full(T, np.nan)
        acceleration = np.full(T, np.nan)

        if T >= 2:

            for t in range(1, T):

                if not (
                    valid_mask[t - 1, i]
                    and valid_mask[t, i]
                ):
                    continue

                dt = (
                    timestamps[t]
                    - timestamps[t - 1]
                )

                if not np.isfinite(dt) or dt <= 0:
                    continue

                dx = x[t, i] - x[t - 1, i]
                dy = y[t, i] - y[t - 1, i]

                velocity[t] = (
                    np.sqrt(dx ** 2 + dy ** 2)
                    / dt
                )

        if T >= 3:

            for t in range(2, T):

                if not (
                    np.isfinite(velocity[t - 1])
                    and np.isfinite(velocity[t])
                ):
                    continue

                dt = (
                    timestamps[t]
                    - timestamps[t - 1]
                )

                if not np.isfinite(dt) or dt <= 0:
                    continue

                acceleration[t] = (
                    velocity[t] - velocity[t - 1]
                ) / dt

        add_statistics(
            features,
            f"human_vitpose__{name}__velocity",
            velocity,
        )

        add_statistics(
            features,
            f"human_vitpose__{name}__acceleration",
            acceleration,
        )

    # --------------------------------------------------------
    # Body center velocity
    # --------------------------------------------------------

    body_center_velocity = np.full(T, np.nan)

    if T >= 2:

        for t in range(1, T):

            if not (
                np.isfinite(hip_center_x[t - 1])
                and np.isfinite(hip_center_y[t - 1])
                and np.isfinite(hip_center_x[t])
                and np.isfinite(hip_center_y[t])
            ):
                continue

            dt = (
                timestamps[t]
                - timestamps[t - 1]
            )

            if not np.isfinite(dt) or dt <= 0:
                continue

            dx = (
                hip_center_x[t]
                - hip_center_x[t - 1]
            )

            dy = (
                hip_center_y[t]
                - hip_center_y[t - 1]
            )

            body_center_velocity[t] = (
                np.sqrt(dx ** 2 + dy ** 2)
                / dt
            )

    add_statistics(
        features,
        "human_vitpose__body_center_velocity",
        body_center_velocity,
    )

    # --------------------------------------------------------
    # Body bounding box
    # --------------------------------------------------------

    bbox_width = np.full(T, np.nan)
    bbox_height = np.full(T, np.nan)
    bbox_aspect_ratio = np.full(T, np.nan)

    for t in range(T):

        frame_valid = valid_mask[t]

        if not np.any(frame_valid):
            continue

        valid_x = x[t, frame_valid]
        valid_y = y[t, frame_valid]

        if valid_x.size == 0 or valid_y.size == 0:
            continue

        min_x = np.min(valid_x)
        max_x = np.max(valid_x)

        min_y = np.min(valid_y)
        max_y = np.max(valid_y)

        width = max_x - min_x
        height = max_y - min_y

        bbox_width[t] = width
        bbox_height[t] = height

        if height > 0:
            bbox_aspect_ratio[t] = width / height

    add_statistics(
        features,
        "human_vitpose__bbox_width",
        bbox_width,
    )

    add_statistics(
        features,
        "human_vitpose__bbox_height",
        bbox_height,
    )

    add_statistics(
        features,
        "human_vitpose__bbox_aspect_ratio",
        bbox_aspect_ratio,
    )

    return features


# ============================================================
# Process one phase
# ============================================================

def process_phase(
    phase_dir: Path,
    session_name: str,
    phase_name: str,
):
    """
    Process all human pose files in one phase.
    """

    output_dir = phase_dir / "output"

    if not output_dir.exists():
        return []

    pose_files = find_human_pose_files(output_dir)

    results = []

    for json_path in pose_files:

        camera = detect_camera(json_path.name)

        tracks = load_human_tracks(json_path)

        for track_id, track_data in tracks.items():

            keypoints = np.asarray(
                track_data["keypoints"],
                dtype=float,
            )

            timestamps = np.asarray(
                track_data["timestamps"],
                dtype=float,
            )

            ages = np.asarray(
                track_data["ages"],
                dtype=float,
            )

            features = extract_human_features(
                keypoints=keypoints,
                timestamps=timestamps,
                ages=ages,
                track_id=track_id,
            )

            features["session"] = session_name
            features["phase"] = phase_name
            features["camera"] = camera
            features["source_file"] = json_path.name

            results.append(features)

    return results


# ============================================================
# Process complete dataset
# ============================================================

def process_human_dataset(
    root_path,
    output_csv,
):
    """
    Process the entire CRONOS_SESSION dataset.

    PRE is intentionally excluded.
    """

    root_path = Path(root_path)

    all_results = []

    session_dirs = sorted(
        [
            p
            for p in root_path.iterdir()
            if p.is_dir()
            and p.name.startswith("S")
        ]
    )

    for session_dir in session_dirs:

        session_name = session_dir.name

        for phase_name in PHASES:

            phase_dir = (
                session_dir
                / phase_name
            )

            if not phase_dir.exists():
                continue

            print(
                f"Processing: "
                f"{session_name} / {phase_name}"
            )

            results = process_phase(
                phase_dir=phase_dir,
                session_name=session_name,
                phase_name=phase_name,
            )

            all_results.extend(results)

    if not all_results:
        print("No human pose data found.")

        return pd.DataFrame()

    df = pd.DataFrame(all_results)

    # Put metadata columns first.
    metadata_columns = [
        "session",
        "phase",
        "camera",
        "track_id",
        "source_file",
    ]

    existing_metadata = [
        c
        for c in metadata_columns
        if c in df.columns
    ]

    feature_columns = [
        c
        for c in df.columns
        if c not in existing_metadata
    ]

    df = df[
        existing_metadata
        + feature_columns
    ]

    output_csv = Path(output_csv)

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print("Human feature extraction completed.")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Output: {output_csv}")

    return df