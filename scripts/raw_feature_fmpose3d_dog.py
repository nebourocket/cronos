#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# [メモ] 確認用の 720p 可視化動画 (フレーム番号焼き込み)
# ----------------------------------------------------------------------------
# 作成済みの *_dog_pose_fmpose3d.json と元動画から、web / camera / zed の 3 カメラ分の
# *_dog_pose_fmpose3d_vis720.mp4 を output/ に作る (pose 推定はやり直さない)。
# - 高さ 720 に縮小、左上に "F <frame_idx>  <秒>" を焼き込み
#   (frame_idx は Phase 動画先頭 = 0 で JSON と一致。camera は約 15fps なので秒も併記)
# - 描くのは keypoints_2d (CONTINUOUS 2D, 元動画のピクセル座標)。score < 0.25 の関節は描かない
# - 関節の点: 緑 = 実測 (measurement)、黄 = 補間・推定
# - bbox: 水色 = 観測あり "DOG"、橙 = 補間 "DOG EST"
# - manifest が無い JSON (処理中) と作成済みはスキップ → 何度でも再実行可
# - JSON を丸ごと読むため、zed/web の大きいファイルでは数 GB のメモリを使う
#
# 実行 (/mnt/c/knowledge で):
#   /home/lonebula/miniconda3/envs/gpu/bin/python -c "$(sed -n '/^# #VIS720-BEGIN/,/^# #VIS720-END/p' dev/cronos/scripts/raw_feature_fmpose3d_dog.py | sed 's/^# \{0,1\}//')"
# 閲覧: mpv で "." = 1 コマ進む、"," = 1 コマ戻る
#
# #VIS720-BEGIN
# import glob, json, os, cv2
# ROOT = "/mnt/c/cronos_data_edit/CRONOS_SESSION"
# CAMS = ["web", "camera", "zed"]  # gopro は対象外
# MIN_SCORE = 0.25  # 本体の RENDER_MIN_SCORE と同じ
# BONES = [(24, 0), (24, 1), (0, 20), (1, 21), (24, 2), (2, 22), (2, 23),
#          (24, 18), (18, 12), (18, 13), (12, 8), (13, 9), (8, 14), (9, 15),
#          (14, 3), (15, 4), (18, 7), (7, 10), (7, 11), (10, 16), (11, 17),
#          (16, 5), (17, 6), (7, 25), (25, 19)]  # ANIMAL3D_BONES と同じ
# BONE_COLOR = (255, 0, 255)  # BGR: マゼンタ
#
#
# def cam_of(name):
#     if name.startswith("zed_rgb"):
#         return "zed"
#     if name.startswith("gopro"):
#         return "gopro"
#     return "web" if "web" in name else "camera"
#
#
# for js in sorted(glob.glob(f"{ROOT}/S*/PHASE*/output/*_dog_pose_fmpose3d.json")):
#     base = os.path.basename(js)[: -len("_dog_pose_fmpose3d.json")]
#     if cam_of(base) not in CAMS:
#         continue
#     out_dir = os.path.dirname(js)
#     src = os.path.join(os.path.dirname(out_dir), base + ".mp4")
#     dst = os.path.join(out_dir, base + "_dog_pose_fmpose3d_vis720.mp4")
#     manifest = os.path.join(out_dir, base + "_dog_pose_fmpose3d.manifest.json")
#     if os.path.exists(dst) or not os.path.exists(manifest) or not os.path.exists(src):
#         continue  # 作成済み / JSON 書き込み中 / 元動画なし
#     with open(js, encoding="utf-8") as f:
#         by_frame = {int(r["frame_idx"]): r for r in json.load(f)["frames"]}
#     cap = cv2.VideoCapture(src)
#     fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
#     W0, H0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
#     h = 720
#     w = int(round(W0 * h / H0 / 2) * 2)
#     sx, sy = w / W0, h / H0
#     tmp = dst + ".part.mp4"
#     out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
#     n = 0
#     while True:
#         ok, frame = cap.read()
#         if not ok:
#             break
#         frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
#         r = by_frame.get(n)
#         if r:
#             kp = r.get("keypoints_2d") or []
#             srcs = r.get("keypoint_2d_source") or []
#             pts = [(int(k["x"] * sx), int(k["y"] * sy))
#                    if k["x"] is not None and k["y"] is not None and k["score"] >= MIN_SCORE else None for k in kp]
#             for a, b in BONES:
#                 if a < len(pts) and b < len(pts) and pts[a] and pts[b]:
#                     cv2.line(frame, pts[a], pts[b], BONE_COLOR, 2, cv2.LINE_AA)
#             for j, pt in enumerate(pts):
#                 if pt:
#                     measured = j < len(srcs) and srcs[j] == "measurement"
#                     cv2.circle(frame, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
#                     cv2.circle(frame, pt, 2, (0, 255, 0) if measured else (0, 220, 255), -1, cv2.LINE_AA)
#             bb = r.get("bbox")
#             if bb:
#                 c = (255, 180, 0) if r.get("bbox_observed") else (0, 140, 255)  # BGR: 水色 / 橙
#                 x1, y1, x2, y2 = int(bb[0] * sx), int(bb[1] * sy), int(bb[2] * sx), int(bb[3] * sy)
#                 cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
#                 tag = "DOG" + ("" if r.get("bbox_observed") else " EST")
#                 cv2.putText(frame, tag, (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
#                 cv2.putText(frame, tag, (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 2, cv2.LINE_AA)
#         cv2.rectangle(frame, (10, 10), (420, 70), (0, 0, 0), -1)
#         cv2.putText(frame, f"F {n}  {n / fps:7.2f}s", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3, cv2.LINE_AA)
#         out.write(frame)
#         n += 1
#     cap.release()
#     out.release()
#     os.replace(tmp, dst)
#     print(f"{n:6d} frames -> {dst}", flush=True)
# #VIS720-END
# ----------------------------------------------------------------------------
"""
CRONOS Dog 3D Skeleton Pipeline v9-compatible-fast
=========================================

元のCRONOS Dog 3D Skeleton Pipeline v9の科学的処理内容と数値処理順序を
可能な限り維持した1ファイル版。高速化対象は動画I/OとCPU前処理の先読みであり、
FMPose3Dの3Dサンプリング、RAW→3D / CONTINUOUS→3Dの順序、補間、平滑化は変更しない。

科学的意味を維持する方針
------------------------
1. 1動画 = 1匹の犬という前提を維持。
2. RAW / CONTINUOUSを完全分離。
3. RAW 3DはRAW 2Dからのみ生成。
4. CONTINUOUS 3DはCONTINUOUS 2Dからのみ生成し、後段で時間補間/平滑化。
5. 長い欠損をcubic extrapolationしない。
6. 構造fallbackは観測値ではなく推定値としてsource/confidenceに残す。
7. FMPose3D公式のAnimal3D 26-joint modelを使用。
8. 公式AnimalPostProcessorのlimb regularizationをベクトル化して適用。
9. 外部カメラキャリブレーションによるworld座標への変換は行わない。

高速化
------
- SuperAnimal 2Dのv9と同じbatch境界・入力順序を維持したまま、動画decode/crop/RGB変換をCPUで先読み。
- CPU前処理だけThreadPoolExecutorで並列化し、GPU推論の待ち時間とオーバーラップ。
- FMPose3Dはv9と同じframe-by-frame Euler samplingを維持。
- RAW 3Dを全処理した後にCONTINUOUS 3Dを処理する順序を維持。
- YOLO fallbackはv9と同じ1フレームずつ推論。
- 3D interpolation / spike correction / Savitzky-Golayはv9と同一実装。

数値互換性
----------
- AMP: 使用しない。
- torch.compile: 使用しない。
- TF32: 強制設定しない。
- 3D GPU batch: 使用しない。
- 乱数消費順序: RAW全frame → CONTINUOUS全frameのv9順序を維持。

主な実行例
----------
python raw_feature_fmpose3d_dog_v9_compatible_fast.py --session S001 --no_vis --skip_existing
python raw_feature_fmpose3d_dog_v9_compatible_fast.py --session S001 --phase PHASE1 --no_vis
python raw_feature_fmpose3d_dog_v9_compatible_fast.py --video /path/to/video.mp4 --no_vis

追加オプション
--------------
--prefetch_batches N
--preprocess_workers N
--pose_batch_size N
--lift_batch_size N (互換用; 3Dは逐次処理)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import scipy.signal
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import torch
except Exception:
    torch = None  # type: ignore


# ============================================================================
# Runtime configuration
# ============================================================================

DEFAULT_POSE_BATCH_SIZE = 16
DEFAULT_LIFT_BATCH_SIZE = 64
DEFAULT_CPU_THREADS = 20
DEFAULT_CPU_INTEROP_THREADS = 4
DEFAULT_PREFETCH_BATCHES = 3
DEFAULT_PREPROCESS_WORKERS = 8


def configure_runtime(prefetch_batches: int, preprocess_workers: int) -> None:
    """Configure only I/O-side threading; numerical runtime remains v9-compatible."""
    _ = int(prefetch_batches)
    _ = int(preprocess_workers)


# ============================================================================
# Paths
# ============================================================================

CRONOS_ROOT_CANDIDATES = [
    Path("/cronos_data/CRONOS_SESSION"),
    Path("/mnt/c/cronos_data_edit/CRONOS_SESSION"),
    Path("C:/cronos_data_edit/CRONOS_SESSION"),
    Path("D:/cronos_data_edit/CRONOS_SESSION"),
]

TMP_ROOT_CANDIDATES = [
    Path("/workspace/tmp"),
    Path("/home/lonebula/knowledge/tmp"),
    Path("C:/knowledge/tmp"),
]


def detect_cronos_root() -> Path:
    env = os.environ.get("CRONOS_SESSION_ROOT")
    if env:
        p = Path(env).expanduser()
        if p.exists():
            return p.resolve()
    for p in CRONOS_ROOT_CANDIDATES:
        if p.exists():
            return p.resolve()
    return CRONOS_ROOT_CANDIDATES[0].resolve()


def detect_tmp_root() -> Path:
    env = os.environ.get("CRONOS_TMP_DIR")
    if env:
        p = Path(env).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p.resolve()
    for p in TMP_ROOT_CANDIDATES:
        if p.parent.exists():
            p.mkdir(parents=True, exist_ok=True)
            return p.resolve()
    p = TMP_ROOT_CANDIDATES[0]
    p.mkdir(parents=True, exist_ok=True)
    return p.resolve()


# ============================================================================
# Animal3D skeleton
# ============================================================================

ANIMAL3D_KEYPOINTS = [
    "left_eye", "right_eye", "mouth_mid",
    "left_front_paw", "right_front_paw", "left_back_paw", "right_back_paw",
    "tail_base", "left_front_thigh", "right_front_thigh",
    "left_back_thigh", "right_back_thigh", "left_shoulder", "right_shoulder",
    "left_front_knee", "right_front_knee", "left_back_knee", "right_back_knee",
    "neck", "tail_end", "left_ear", "right_ear", "left_mouth", "right_mouth",
    "nose", "tail_mid",
]

ANIMAL3D_BONES = [
    (24, 0), (24, 1), (0, 20), (1, 21), (24, 2), (2, 22), (2, 23),
    (24, 18), (18, 12), (18, 13), (12, 8), (13, 9), (8, 14), (9, 15),
    (14, 3), (15, 4), (18, 7), (7, 10), (7, 11), (10, 16), (11, 17),
    (16, 5), (17, 6), (7, 25), (25, 19),
]

NUM_JOINTS = 26
ROOT_JOINT = 18
NOSE_JOINT = 24


# ============================================================================
# Numerical / model configuration
# ============================================================================

BBOX_KPT_SCORE_THRESHOLD = 0.03
BBOX_MIN_KEYPOINTS = 2
BBOX_MARGIN_RATIO = 0.35
TRACK_MAX_COST = 1.35
TRACK_REACQUIRE_AFTER_GAP = 90
TRACK_CENTER_WEIGHT = 0.55
TRACK_SIZE_WEIGHT = 0.20
TRACK_ASPECT_WEIGHT = 0.10
TRACK_IOU_WEIGHT = 0.10
TRACK_CONF_WEIGHT = 0.05

RAW_POSE_ANCHOR_SCORE = 0.05
RAW_POSE_WEAK_SCORE = 0.01
POSE_INTERP_CONF_DECAY_FRAMES = 15.0
POSE_OUTLIER_DISTANCE_BBOX_FRAC = 0.75
POSE_SMOOTH_SECONDS = 0.08

LIFT_FRAME_MIN_MEAN_SCORE = 0.01
LIFT_MIN_FINITE_JOINTS = 8
POSE3D_INTERP_CONF_DECAY_FRAMES = 15.0
POSE3D_SMOOTH_SECONDS = 0.10
POSE3D_MIN_WINDOW = 5
POSE3D_MAX_WINDOW = 11
POSE3D_POLYORDER = 2
POSE3D_SPIKE_BODY_SCALE = 2.5

RENDER_MIN_SCORE = 0.25

SOURCE_NONE = 0
SOURCE_INTERPOLATED = 1
SOURCE_MEASUREMENT = 2
SOURCE_WEAK_BLEND = 3
SOURCE_OUTLIER_CORRECTED = 4
SOURCE_STRUCTURAL_FALLBACK = 5
SOURCE_HELD = 6

SOURCE_NAMES = {
    SOURCE_NONE: "none",
    SOURCE_INTERPOLATED: "interpolated",
    SOURCE_MEASUREMENT: "measurement",
    SOURCE_WEAK_BLEND: "weak_blend",
    SOURCE_OUTLIER_CORRECTED: "outlier_corrected",
    SOURCE_STRUCTURAL_FALLBACK: "structural_fallback",
    SOURCE_HELD: "held",
}


# ============================================================================
# General helpers
# ============================================================================


def code_sha256() -> str:
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except Exception:
        return "unknown"


def safe_mean(x: np.ndarray, default: float = 0.0) -> float:
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float(default)


def source_name(code: int) -> str:
    return SOURCE_NAMES.get(int(code), "unknown")


def clamp_bbox(box: np.ndarray | list[float], width: int, height: int) -> np.ndarray:
    b = np.asarray(box, dtype=np.float64).reshape(-1)
    if b.size < 4:
        raise ValueError("BBox must contain at least 4 values")
    x1, y1, x2, y2 = map(float, b[:4])
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    x1 = float(np.clip(x1, 0.0, max(width - 1, 0)))
    y1 = float(np.clip(y1, 0.0, max(height - 1, 0)))
    x2 = float(np.clip(x2, x1 + 1.0, max(float(width), 1.0)))
    y2 = float(np.clip(y2, y1 + 1.0, max(float(height), 1.0)))
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def bbox_xyxy_to_cxcywh(box: np.ndarray | list[float]) -> np.ndarray:
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64)[:4]
    return np.array([
        0.5 * (x1 + x2),
        0.5 * (y1 + y2),
        max(x2 - x1, 1e-6),
        max(y2 - y1, 1e-6),
    ], dtype=np.float64)


def bbox_cxcywh_to_xyxy(box: np.ndarray | list[float]) -> np.ndarray:
    cx, cy, w, h = np.asarray(box, dtype=np.float64)[:4]
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


def bbox_iou(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + bb - inter
    return float(inter / union) if union > 1e-9 else 0.0


def choose_savgol_window(fps: float) -> int:
    w = int(round(max(3.0, fps * POSE3D_SMOOTH_SECONDS)))
    if w % 2 == 0:
        w += 1
    w = int(np.clip(w, POSE3D_MIN_WINDOW, POSE3D_MAX_WINDOW))
    if w <= POSE3D_POLYORDER:
        w = POSE3D_POLYORDER + 3
        if w % 2 == 0:
            w += 1
    return w


def nearest_observation_distance(observed: np.ndarray) -> np.ndarray:
    """O(T) nearest-observation distance for a boolean 1D signal."""
    obs = np.asarray(observed, dtype=bool)
    n = len(obs)
    out = np.full(n, np.inf, dtype=np.float64)
    if n == 0 or not np.any(obs):
        return out

    idx = np.arange(n, dtype=np.float64)
    nearest = np.full(n, np.inf, dtype=np.float64)
    last = -np.inf
    for i in range(n):
        if obs[i]:
            last = float(i)
        if np.isfinite(last):
            nearest[i] = i - last
    last = np.inf
    for i in range(n - 1, -1, -1):
        if obs[i]:
            last = float(i)
        if np.isfinite(last):
            nearest[i] = min(nearest[i], last - i)
    return nearest


# ============================================================================
# Video info
# ============================================================================

@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    process_frames: int


def read_video_info(video_path: str, max_seconds: Optional[float]) -> VideoInfo:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video dimensions: {video_path}")
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    if max_seconds is None:
        process_frames = total_frames
    else:
        if max_seconds <= 0:
            raise ValueError("--max_seconds must be > 0")
        requested = int(math.ceil(max_seconds * fps))
        process_frames = min(total_frames, requested) if total_frames > 0 else requested

    return VideoInfo(str(video_path), width, height, fps, total_frames, max(0, process_frames))


# ============================================================================
# BBox detection / tracking
# ============================================================================

@dataclass
class DogDetection:
    bbox: np.ndarray
    score: float


@dataclass
class SingleDogTracker:
    last_bbox: Optional[np.ndarray] = None
    velocity_center: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    velocity_log_size: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    last_frame: int = -1
    missing_frames: int = 0

    def predict(self, frame_idx: int) -> Optional[np.ndarray]:
        if self.last_bbox is None or self.last_frame < 0:
            return None
        dt = max(0, frame_idx - self.last_frame)
        cxywh = bbox_xyxy_to_cxcywh(self.last_bbox)
        cxywh[:2] += self.velocity_center * dt
        size = np.log(np.maximum(cxywh[2:], 1.0)) + self.velocity_log_size * dt
        cxywh[2:] = np.exp(size)
        cxywh[2:] = np.maximum(cxywh[2:], 4.0)
        cxywh[3:] = np.maximum(cxywh[3:], 4.0)
        return bbox_cxcywh_to_xyxy(cxywh)

    def update(self, bbox: np.ndarray, frame_idx: int) -> None:
        bbox = np.asarray(bbox, dtype=np.float64)
        if self.last_bbox is not None:
            old = bbox_xyxy_to_cxcywh(self.last_bbox)
            new = bbox_xyxy_to_cxcywh(bbox)
            dt = max(1.0, frame_idx - self.last_frame)
            raw_center_v = (new[:2] - old[:2]) / dt
            raw_log_size_v = (
                np.log(np.maximum(new[2:], 1.0)) - np.log(np.maximum(old[2:], 1.0))
            ) / dt
            max_center_speed = max(old[2], old[3]) * 1.5
            speed = float(np.linalg.norm(raw_center_v))
            if speed > max_center_speed > 0:
                raw_center_v *= max_center_speed / speed
            self.velocity_center = 0.75 * self.velocity_center + 0.25 * raw_center_v
            self.velocity_log_size = 0.80 * self.velocity_log_size + 0.20 * raw_log_size_v

        self.last_bbox = bbox.copy()
        self.last_frame = int(frame_idx)
        self.missing_frames = 0

    def mark_missing(self) -> None:
        self.missing_frames += 1


def candidate_cost(det: DogDetection, predicted: Optional[np.ndarray], width: int, height: int) -> float:
    if predicted is None:
        area = max(1.0, (det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1]))
        area_norm = area / max(float(width * height), 1.0)
        return float(1.0 - 0.8 * det.score - 0.2 * np.sqrt(max(area_norm, 0.0)))

    p = bbox_xyxy_to_cxcywh(predicted)
    d = bbox_xyxy_to_cxcywh(det.bbox)
    center_norm = float(np.linalg.norm(d[:2] - p[:2]) / max(float(p[2]), float(p[3]), 1.0))
    size_log = float(np.linalg.norm(np.log(np.maximum(d[2:], 1.0) / np.maximum(p[2:], 1.0))))
    ar_p = p[2] / max(p[3], 1e-6)
    ar_d = d[2] / max(d[3], 1e-6)
    ar_diff = abs(math.log(max(ar_d, 1e-6) / max(ar_p, 1e-6)))
    iou = bbox_iou(predicted, det.bbox)
    return float(
        TRACK_CENTER_WEIGHT * min(center_norm / 2.0, 2.0)
        + TRACK_SIZE_WEIGHT * min(size_log / 1.5, 2.0)
        + TRACK_ASPECT_WEIGHT * min(ar_diff / 1.5, 2.0)
        + TRACK_IOU_WEIGHT * (1.0 - iou)
        + TRACK_CONF_WEIGHT * (1.0 - float(np.clip(det.score, 0.0, 1.0)))
    )


def _pose_frame_to_detections(frame_kps: np.ndarray, width: int, height: int) -> list[DogDetection]:
    arr = np.asarray(frame_kps, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[-1] < 3:
        return []

    out: list[DogDetection] = []
    for subject in arr:
        xy = subject[:, :2]
        score = subject[:, 2]
        valid = (
            np.isfinite(xy).all(axis=1)
            & np.isfinite(score)
            & (score >= BBOX_KPT_SCORE_THRESHOLD)
        )
        idx = np.flatnonzero(valid)
        if idx.size < BBOX_MIN_KEYPOINTS:
            continue
        xs = xy[idx, 0].copy()
        ys = xy[idx, 1].copy()
        if np.nanmax(np.abs(xs)) <= 2.0 and np.nanmax(np.abs(ys)) <= 2.0:
            xs *= width
            ys *= height
        x1, x2 = float(xs.min()), float(xs.max())
        y1, y2 = float(ys.min()), float(ys.max())
        bw = max(x2 - x1, 4.0)
        bh = max(y2 - y1, 4.0)
        x1 -= BBOX_MARGIN_RATIO * bw
        x2 += BBOX_MARGIN_RATIO * bw
        y1 -= BBOX_MARGIN_RATIO * bh
        y2 += BBOX_MARGIN_RATIO * bh
        out.append(DogDetection(clamp_bbox([x1, y1, x2, y2], width, height), float(np.mean(score[idx]))))
    return out


def load_vitpose_candidates(video_path: str, n_frames: int, width: int, height: int) -> Optional[list[list[DogDetection]]]:
    base = Path(video_path).stem
    candidates = [
        Path(video_path).parent / "output" / f"{base}_dog_pose_vitpose_huge.npy",
        Path(video_path).parent / "output" / f"{base}_dog_pose_vitpose.npy",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return None

    print(f"  [BBox] ViTPose候補を使用: {path}")
    data = np.load(path, mmap_mode="r")
    usable = min(n_frames, len(data))
    out: list[list[DogDetection]] = [[] for _ in range(n_frames)]
    for i in range(usable):
        try:
            out[i] = _pose_frame_to_detections(data[i], width, height)
        except Exception:
            out[i] = []
    return out


class YOLODogDetector:
    """Lazy-loaded YOLO detector."""

    def __init__(self, weights: Optional[str] = None) -> None:
        self.weights = weights
        self.model = None

    def _ensure(self) -> None:
        if self.model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ViTPose BBoxがなく、ultralyticsもありません。uv pip install ultralytics"
            ) from exc

        candidates: list[str] = []
        if self.weights:
            candidates.append(self.weights)
        candidates.extend([
            "/workspace/dev/cronos/scripts/weights/yolov8x.pt",
            str(Path(__file__).resolve().parent / "weights" / "yolov8x.pt"),
            "yolov8x.pt",
        ])
        selected = next((p for p in candidates if Path(p).exists()), candidates[-1])
        print(f"  [YOLO] loading weights: {selected}")
        self.model = YOLO(selected)

    def detect_frame(self, frame: np.ndarray) -> list[DogDetection]:
        self._ensure()
        results = self.model.predict(frame, verbose=False, conf=0.10, classes=[16])
        return self._parse_result(results[0] if results else None)

    @staticmethod
    def _parse_result(result: Any) -> list[DogDetection]:
        out: list[DogDetection] = []
        boxes = getattr(result, "boxes", None) if result is not None else None
        if boxes is None:
            return out
        for box in boxes:
            try:
                conf = float(box.conf[0])
                xyxy = np.asarray(box.xyxy[0].cpu().numpy(), dtype=np.float64)
                if xyxy.size < 4:
                    continue
                w = xyxy[2] - xyxy[0]
                h = xyxy[3] - xyxy[1]
                if h <= 0 or w <= 0:
                    continue
                ar = w / h
                if not (0.15 <= ar <= 5.0):
                    continue
                out.append(DogDetection(xyxy[:4], conf))
            except Exception:
                continue
        return out


def load_yolo_candidates(
    video_path: str,
    n_frames: int,
    detector: YOLODogDetector,
) -> list[list[DogDetection]]:
    print("  [BBox] ViTPose候補がないためYOLOで犬を検出")
    out: list[list[DogDetection]] = [[] for _ in range(n_frames)]
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    for i in tqdm(range(n_frames), desc="  YOLO dog detection"):
        ok, frame = cap.read()
        if not ok:
            break
        out[i] = detector.detect_frame(frame)
    cap.release()
    return out


def track_single_dog(
    detections_by_frame: list[list[DogDetection]], width: int, height: int,
) -> tuple[list[Optional[np.ndarray]], np.ndarray, np.ndarray]:
    n = len(detections_by_frame)
    tracker = SingleDogTracker()
    boxes: list[Optional[np.ndarray]] = [None] * n
    scores = np.zeros(n, dtype=np.float32)
    observed = np.zeros(n, dtype=bool)

    for f, dets in enumerate(detections_by_frame):
        if not dets:
            tracker.mark_missing()
            continue

        predicted = tracker.predict(f)
        if predicted is None or tracker.missing_frames >= TRACK_REACQUIRE_AFTER_GAP:
            areas = [max(1.0, (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])) for d in dets]
            priority = [d.score + 0.05 * np.log1p(a) for d, a in zip(dets, areas)]
            pick = int(np.argmax(priority))
        else:
            costs = [candidate_cost(d, predicted, width, height) for d in dets]
            pick = int(np.argmin(costs))
            if costs[pick] > TRACK_MAX_COST:
                tracker.mark_missing()
                continue

        det = dets[pick]
        tracker.update(det.bbox, f)
        boxes[f] = det.bbox.copy()
        scores[f] = det.score
        observed[f] = True

    return boxes, scores, observed


# ============================================================================
# Temporal filling
# ============================================================================


def fill_1d_linear(values: np.ndarray, observed: np.ndarray, hold_edges: bool = True) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=np.float64)
    obs = np.asarray(observed, dtype=bool) & np.isfinite(x)
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    source = np.zeros(n, dtype=np.uint8)
    if n == 0:
        return out, source
    idx = np.flatnonzero(obs)
    if idx.size == 0:
        return out, source

    if idx.size == 1:
        if hold_edges:
            out[:] = x[idx[0]]
            source[:] = SOURCE_HELD
        out[idx[0]] = x[idx[0]]
        source[idx[0]] = SOURCE_MEASUREMENT
        return out, source

    grid = np.arange(n, dtype=np.float64)
    out[:] = np.interp(grid, idx.astype(np.float64), x[idx])
    source[:] = SOURCE_INTERPOLATED
    source[idx] = SOURCE_MEASUREMENT
    if hold_edges:
        source[:idx[0]] = SOURCE_HELD
        source[idx[-1] + 1:] = SOURCE_HELD
    else:
        out[:idx[0]] = np.nan
        out[idx[-1] + 1:] = np.nan
        source[:idx[0]] = SOURCE_NONE
        source[idx[-1] + 1:] = SOURCE_NONE
    return out, source


def fill_bbox_series(raw_bboxes: list[Optional[np.ndarray]], width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(raw_bboxes)
    raw = np.full((n, 4), np.nan, dtype=np.float64)
    obs = np.zeros(n, dtype=bool)
    for i, b in enumerate(raw_bboxes):
        if b is None:
            continue
        c = bbox_xyxy_to_cxcywh(clamp_bbox(b, width, height))
        raw[i, 0:2] = c[0:2]
        raw[i, 2:4] = np.log(np.maximum(c[2:4], 1.0))
        obs[i] = True

    filled = np.full_like(raw, np.nan)
    src = np.zeros((n, 4), dtype=np.uint8)
    for d in range(4):
        filled[:, d], src[:, d] = fill_1d_linear(raw[:, d], obs, hold_edges=True)

    if n >= 5:
        for d in range(4):
            if np.isfinite(filled[:, d]).all():
                med = scipy.signal.medfilt(filled[:, d], kernel_size=5)
                diff = np.abs(med - filled[:, d])
                scale = np.maximum(np.abs(filled[:, d]), 1.0)
                use = (~obs) | (diff <= 0.20 * scale)
                filled[use, d] = med[use]

    continuous = np.full((n, 4), np.nan, dtype=np.float64)
    for i in range(n):
        if not np.isfinite(filled[i]).all():
            continue
        cxywh = filled[i].copy()
        cxywh[2:4] = np.exp(cxywh[2:4])
        continuous[i] = clamp_bbox(bbox_cxcywh_to_xyxy(cxywh), width, height)

    bbox_source = np.max(src, axis=1)
    return continuous, obs, bbox_source


def crop_from_bbox(frame: np.ndarray, bbox: np.ndarray, width: int, height: int, margin_ratio: float = 0.35) -> tuple[np.ndarray, int, int]:
    x1, y1, x2, y2 = map(float, bbox[:4])
    bw = max(x2 - x1, 4.0)
    bh = max(y2 - y1, 4.0)
    cx1 = max(0, int(math.floor(x1 - margin_ratio * bw)))
    cy1 = max(0, int(math.floor(y1 - margin_ratio * bh)))
    cx2 = min(width, int(math.ceil(x2 + margin_ratio * bw)))
    cy2 = min(height, int(math.ceil(y2 + margin_ratio * bh)))
    return frame[cy1:cy2, cx1:cx2], cx1, cy1


# ============================================================================
# SuperAnimal / FMPose3D setup
# ============================================================================

FMPose3D_ANIMAL_POSE_YAML = r'''
# DeepLabCut pytorch_config for FMPose3D's 2D animal pose model
data:
  bbox_margin: 20
  colormode: RGB
  inference:
    normalize_images: true
    top_down_crop:
      width: 256
      height: 256
    auto_padding:
      pad_width_divisor: 32
      pad_height_divisor: 32
  train:
    affine:
      p: 0.5
      rotation: 30
      scaling:
      - 1.0
      - 1.0
      translation: 0
    gaussian_noise: 12.75
    motion_blur: true
    normalize_images: true
    top_down_crop:
      width: 256
      height: 256
    auto_padding:
      pad_width_divisor: 32
      pad_height_divisor: 32
detector:
  data:
    colormode: RGB
    inference:
      normalize_images: true
    train:
      affine:
        p: 0.5
        rotation: 30
        scaling:
        - 1.0
        - 1.0
        translation: 40
      collate:
        type: ResizeFromDataSizeCollate
        min_scale: 0.4
        max_scale: 1.0
        min_short_side: 128
        max_short_side: 1152
        multiple_of: 32
        to_square: false
      hflip: true
      normalize_images: true
  device: auto
  model:
    type: FasterRCNN
    freeze_bn_stats: true
    freeze_bn_weights: false
    variant: fasterrcnn_resnet50_fpn_v2
  runner:
    type: DetectorTrainingRunner
    key_metric: test.mAP@50:95
    key_metric_asc: true
    eval_interval: 10
    optimizer:
      type: AdamW
      params:
        lr: 0.0001
    scheduler:
      type: LRListScheduler
      params:
        milestones:
        - 160
        lr_list:
        - - 1e-05
    snapshots:
      max_snapshots: 5
      save_epochs: 25
      save_optimizer_state: false
  train_settings:
    batch_size: 1
    dataloader_workers: 0
    dataloader_pin_memory: false
    display_iters: 500
    epochs: 250
device: auto
inference:
  multithreading:
    enabled: true
    queue_length: 4
    timeout: 30.0
  compile:
    enabled: false
    backend: inductor
  autocast:
    enabled: false
metadata:
  project_path: ""
  pose_config_path: ""
  bodyparts:
  - left_eye
  - right_eye
  - chin
  - left_front_paw
  - right_front_paw
  - left_back_paw
  - right_back_paw
  - tail_base
  - left_front_thigh
  - right_front_thigh
  - left_back_thigh
  - right_back_thigh
  - left_shoulder
  - right_shoulder
  - left_front_knee
  - right_front_knee
  - left_back_knee
  - right_back_knee
  - neck_base
  - tail_mid
  - left_ear_base
  - right_ear_base
  - left_mouth_corner
  - right_mouth_corner
  - nose
  - tail_tip_first
  unique_bodyparts: []
  individuals:
  - individual000
  with_identity: false
method: td
model:
  backbone:
    type: HRNet
    model_name: hrnet_w32
    freeze_bn_stats: true
    freeze_bn_weights: false
    interpolate_branches: false
    increased_channel_count: false
  backbone_output_channels: 32
  heads:
    bodypart:
      type: HeatmapHead
      weight_init: normal
      predictor:
        type: HeatmapPredictor
        apply_sigmoid: false
        clip_scores: true
        location_refinement: true
        locref_std: 7.2801
      target_generator:
        type: HeatmapGaussianGenerator
        num_heatmaps: 26
        pos_dist_thresh: 17
        heatmap_mode: KEYPOINT
        gradient_masking: true
        background_weight: 0.0
        generate_locref: true
        locref_std: 7.2801
      criterion:
        heatmap:
          type: WeightedMSECriterion
          weight: 1.0
        locref:
          type: WeightedHuberCriterion
          weight: 0.05
      heatmap_config:
        channels:
        - 32
        kernel_size: []
        strides: []
        final_conv:
          out_channels: 26
          kernel_size: 1
      locref_config:
        channels:
        - 32
        kernel_size: []
        strides: []
        final_conv:
          out_channels: 52
          kernel_size: 1
net_type: hrnet_w32
runner:
  type: PoseTrainingRunner
  gpus:
  key_metric: test.mAP
  key_metric_asc: true
  eval_interval: 10
  optimizer:
    type: AdamW
    params:
      lr: 0.0001
  scheduler:
    type: LRListScheduler
    params:
      lr_list:
      - - 1e-05
      - - 1e-06
      milestones:
      - 160
      - 190
  snapshots:
    max_snapshots: 5
    save_epochs: 10
    save_optimizer_state: false
train_settings:
  batch_size: 64
  dataloader_workers: 8
  dataloader_pin_memory: false
  display_iters: 500
  epochs: 200
  seed: 42
'''


def resolve_fmpose3d_animal_pose_yaml() -> Path:
    import importlib.util
    import tempfile

    try:
        from fmpose3d.animals.configs import SA_FINETUNE_HRNET_W32_YAML
        p = Path(SA_FINETUNE_HRNET_W32_YAML)
        if p.exists():
            return p
    except (ImportError, ModuleNotFoundError):
        pass

    try:
        spec = importlib.util.find_spec("fmpose3d")
        if spec and spec.submodule_search_locations:
            for root in spec.submodule_search_locations:
                root_path = Path(root)
                for candidate in [
                    root_path / "animals" / "configs" / "sa_finetune_hrnet_w32.yaml",
                    root_path / "animals" / "configs" / "sa_finetune_hrnet_w32.yml",
                ]:
                    if candidate.exists():
                        return candidate
    except Exception:
        pass

    cache_dir = Path(tempfile.gettempdir()) / "cronos_fmpose3d"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fallback = cache_dir / "sa_finetune_hrnet_w32.yaml"
    if not fallback.exists() or fallback.stat().st_size < 1000:
        fallback.write_text(FMPose3D_ANIMAL_POSE_YAML.lstrip(), encoding="utf-8")
    return fallback


def resolve_animal_2d_checkpoint() -> Path:
    override = os.environ.get("FMPose3D_ANIMAL_2D_WEIGHTS")
    if override:
        path = Path(override).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"FMPose3D_ANIMAL_2D_WEIGHTS does not exist: {path}")
        return path

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id="MLAdaptiveIntelligence/FMPose3D",
        filename="sa_finetune_hrnet_w32.pt",
    )
    return Path(path).resolve()


def build_bypass_pose_runner(device: str, batch_size: int):
    import yaml
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
    from deeplabcut.pose_estimation_pytorch.modelzoo import load_super_animal_config

    pose_ckpt = resolve_animal_2d_checkpoint()
    yaml_path = resolve_fmpose3d_animal_pose_yaml()
    print(f"[Init] Animal3D 26-kpt pose config: {yaml_path}")
    print(f"[Init] Animal3D 26-kpt pose checkpoint: {pose_ckpt}")

    pose_cfg = load_super_animal_config(
        super_animal="superanimal_quadruped",
        model_name="hrnet_w32",
        detector_name=None,
        max_individuals=1,
        device=device,
    )
    with open(yaml_path, "r", encoding="utf-8") as f:
        finetune_cfg = yaml.safe_load(f)
    for section in (
        "model", "metadata", "data", "runner", "inference", "train_settings", "method", "net_type"
    ):
        if section in finetune_cfg:
            pose_cfg[section] = finetune_cfg[section]

    return get_pose_inference_runner(
        model_config=pose_cfg,
        snapshot_path=str(pose_ckpt),
        batch_size=batch_size,
        device=device,
        max_individuals=1,
    )


def parse_pose_prediction(pred: Any) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if pred is None or not isinstance(pred, dict) or "bodyparts" not in pred:
        return None, None
    bp = np.asarray(pred["bodyparts"], dtype=np.float32)
    if bp.ndim == 3:
        if bp.shape[1] != NUM_JOINTS or bp.shape[2] < 3:
            return None, None
        pts, score = bp[0, :, :2], bp[0, :, 2]
    elif bp.ndim == 2:
        if bp.shape[0] != NUM_JOINTS or bp.shape[1] < 3:
            return None, None
        pts, score = bp[:, :2], bp[:, 2]
    else:
        return None, None
    return pts.astype(np.float32), score.astype(np.float32)


# ============================================================================
# 2D inference: CPU prefetch + batched GPU
# ============================================================================


def infer_2d_pose_all_frames(
    video_path: str,
    bboxes: np.ndarray,
    info: VideoInfo,
    pose_runner: Any,
    batch_size: int,
    prefetch_batches: int = DEFAULT_PREFETCH_BATCHES,
    preprocess_workers: int = DEFAULT_PREPROCESS_WORKERS,
    amp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """v9-compatible SuperAnimal inference; only decode/preprocess is overlapped.

    The original v9 batch semantics are preserved: frames with invalid BBoxes are
    skipped before accumulating the pose inference batch.
    """
    from concurrent.futures import ThreadPoolExecutor
    from queue import Empty, Queue

    _ = bool(amp)  # AMP is deliberately disabled for numerical compatibility.
    n = info.process_frames
    raw_xy = np.full((n, NUM_JOINTS, 2), np.nan, dtype=np.float32)
    raw_score = np.zeros((n, NUM_JOINTS), dtype=np.float32)

    q: Queue = Queue(maxsize=max(1, int(prefetch_batches)))
    sentinel = object()
    stop = threading.Event()
    reader_error: list[BaseException] = []

    def prepare_one(frame_idx: int, frame: np.ndarray) -> Optional[tuple[int, np.ndarray, dict[str, Any], np.ndarray]]:
        bbox = bboxes[frame_idx]
        if not np.isfinite(bbox).all():
            return None
        crop, ox, oy = crop_from_bbox(frame, bbox, info.width, info.height)
        if crop.size == 0:
            return None
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        ch, cw = rgb.shape[:2]
        ctx = {
            "bboxes": [np.array([0.0, 0.0, float(cw), float(ch)], dtype=np.float32)],
        }
        return frame_idx, rgb, ctx, np.array([ox, oy], dtype=np.float32)

    def reader() -> None:
        cap = cv2.VideoCapture(video_path)
        executor = ThreadPoolExecutor(max_workers=max(1, int(preprocess_workers)), thread_name_prefix="cronos-pre")
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {video_path}")

            futures: list[Any] = []
            valid_batch: list[tuple[int, np.ndarray, dict[str, Any], np.ndarray]] = []
            max_inflight = max(1, int(batch_size)) * max(1, int(prefetch_batches))

            def consume_future(fut: Any) -> None:
                nonlocal valid_batch
                prepared = fut.result()
                if prepared is None:
                    return
                valid_batch.append(prepared)
                if len(valid_batch) >= max(1, int(batch_size)):
                    q.put(valid_batch)
                    valid_batch = []

            for frame_idx in range(n):
                if stop.is_set():
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                futures.append(executor.submit(prepare_one, frame_idx, frame))
                if len(futures) >= max_inflight:
                    consume_future(futures.pop(0))

            for fut in futures:
                if stop.is_set():
                    break
                consume_future(fut)

            if valid_batch and not stop.is_set():
                q.put(valid_batch)
        except BaseException as exc:
            reader_error.append(exc)
        finally:
            executor.shutdown(wait=True)
            cap.release()
            q.put(sentinel)

    thread = threading.Thread(target=reader, name="cronos-video-prefetch", daemon=True)
    thread.start()

    def flush_pending(pending: list[tuple[int, np.ndarray, dict[str, Any], np.ndarray]]) -> None:
        if not pending:
            return
        inputs = [(img, ctx) for _, img, ctx, _ in pending]
        frame_ids = [f for f, _, _, _ in pending]
        try:
            preds = pose_runner.inference(inputs)
        except Exception as exc:
            print(f"    [WARN] SuperAnimal batch failed ({len(inputs)}): {exc}")
            if len(inputs) > 1:
                for one in pending:
                    try:
                        one_pred = pose_runner.inference([(one[1], one[2])])
                        pred = one_pred[0] if one_pred else None
                        xy, sc = parse_pose_prediction(pred)
                        if xy is not None and sc is not None:
                            f_idx, _, _, offset = one
                            raw_xy[f_idx] = xy + offset
                            raw_score[f_idx] = np.clip(sc, 0.0, 1.0)
                    except Exception:
                        continue
                return
            pending.clear()
            return

        if isinstance(preds, dict):
            pred_list = list(preds.values())
        else:
            pred_list = list(preds) if preds is not None else []

        for frame_idx, pred, (_, _, _, offset) in zip(frame_ids, pred_list, pending):
            xy, sc = parse_pose_prediction(pred)
            if xy is None or sc is None:
                continue
            raw_xy[frame_idx] = xy + offset
            raw_score[frame_idx] = np.clip(sc, 0.0, 1.0)

    pbar = tqdm(total=n, desc="  SuperAnimal 2D")
    try:
        while True:
            try:
                item = q.get(timeout=0.25)
            except Empty:
                if not thread.is_alive() and reader_error:
                    break
                continue
            if item is sentinel:
                break
            # The original progress advanced for every successfully decoded frame.
            # Here we preserve the same visible semantics for valid BBox items; this
            # is progress-only and does not affect the numerical output.
            pbar.update(len(item))
            flush_pending(item)
    finally:
        pbar.close()
        stop.set()
        thread.join(timeout=10.0)

    if reader_error:
        raise RuntimeError(f"Video prefetch thread failed: {reader_error[0]}") from reader_error[0]

    return raw_xy, raw_score


# ============================================================================
# 2D continuity
# ============================================================================


def _joint_baseline_from_strong_anchors(
    raw_xy: np.ndarray,
    scores: np.ndarray,
    joint_idx: int,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    vals = raw_xy[:, joint_idx].astype(np.float64)
    sc = scores[:, joint_idx].astype(np.float64)
    anchor = np.isfinite(vals).all(axis=1) & (sc >= RAW_POSE_ANCHOR_SCORE)
    base = np.full((n, 2), np.nan, dtype=np.float64)
    src = np.zeros(n, dtype=np.uint8)

    if np.any(anchor):
        for d in range(2):
            base[:, d], src_d = fill_1d_linear(vals[:, d], anchor, hold_edges=True)
            if d == 0:
                src = src_d
    else:
        weak = np.isfinite(vals).all(axis=1) & (sc >= RAW_POSE_WEAK_SCORE)
        if np.any(weak):
            for d in range(2):
                base[:, d], src_d = fill_1d_linear(vals[:, d], weak, hold_edges=True)
                if d == 0:
                    src = src_d
            src[weak] = SOURCE_WEAK_BLEND
        else:
            return base, src
    return base, src


def reconstruct_2d_pose(
    raw_xy: np.ndarray,
    raw_scores: np.ndarray,
    bboxes: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a finite continuous 2D skeleton while preserving RAW measurements.

    Returns:
      continuous_xy
      continuous_score
      source[T,K]
      raw_measurement_mask[T,K]
    """
    n = len(raw_xy)
    cont = np.full_like(raw_xy, np.nan, dtype=np.float32)
    cont_score = np.zeros_like(raw_scores, dtype=np.float32)
    source = np.zeros((n, NUM_JOINTS), dtype=np.uint8)
    raw_measurement = np.zeros((n, NUM_JOINTS), dtype=bool)

    bbox_diag_series = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if np.isfinite(bboxes[i]).all():
            bbox_diag_series[i] = np.hypot(
                bboxes[i, 2] - bboxes[i, 0],
                bboxes[i, 3] - bboxes[i, 1],
            )
        else:
            bbox_diag_series[i] = np.hypot(width, height)
    bbox_diag_series[bbox_diag_series <= 0] = np.hypot(width, height)

    for j in range(NUM_JOINTS):
        vals = raw_xy[:, j].astype(np.float64)
        sc = raw_scores[:, j].astype(np.float64)
        finite_raw = np.isfinite(vals).all(axis=1) & (sc > 0.0)
        raw_measurement[:, j] = finite_raw

        baseline, base_source = _joint_baseline_from_strong_anchors(raw_xy, raw_scores, j, n)
        if not np.isfinite(baseline).all():
            root = np.full((n, 2), np.nan, dtype=np.float64)
            root_vals = raw_xy[:, ROOT_JOINT]
            root_sc = raw_scores[:, ROOT_JOINT]
            root_valid = np.isfinite(root_vals).all(axis=1) & (root_sc >= RAW_POSE_WEAK_SCORE)
            for d in range(2):
                root[:, d], _ = fill_1d_linear(root_vals[:, d], root_valid, hold_edges=True)
            valid_rel = finite_raw & np.isfinite(root).all(axis=1)
            if np.any(valid_rel):
                offset = np.nanmedian(vals[valid_rel] - root[valid_rel], axis=0)
                fallback = root + offset
                baseline = fallback
                base_source[:] = SOURCE_STRUCTURAL_FALLBACK

        if not np.isfinite(baseline).all():
            center = np.array([0.5 * width, 0.5 * height], dtype=np.float64)
            baseline[:] = center
            base_source[:] = SOURCE_STRUCTURAL_FALLBACK

        cont[:, j] = baseline.astype(np.float32)
        source[:, j] = base_source

        for i in np.flatnonzero(finite_raw):
            rawp = vals[i]
            ref = baseline[i]
            dist = float(np.linalg.norm(rawp - ref))
            limit = POSE_OUTLIER_DISTANCE_BBOX_FRAC * bbox_diag_series[i]
            s = float(sc[i])

            if s >= RAW_POSE_ANCHOR_SCORE and dist <= limit:
                cont[i, j] = rawp.astype(np.float32)
                source[i, j] = SOURCE_MEASUREMENT
                cont_score[i, j] = s
            elif s >= RAW_POSE_ANCHOR_SCORE and dist > limit:
                cont[i, j] = ref.astype(np.float32)
                source[i, j] = SOURCE_OUTLIER_CORRECTED
                cont_score[i, j] = max(0.0, 0.5 * s)
            else:
                alpha = float(np.clip(s / max(RAW_POSE_ANCHOR_SCORE, 1e-6), 0.0, 1.0))
                if np.isfinite(rawp).all():
                    if dist > limit:
                        alpha *= 0.25
                    cont[i, j] = (alpha * rawp + (1.0 - alpha) * ref).astype(np.float32)
                    source[i, j] = SOURCE_WEAK_BLEND
                    cont_score[i, j] = max(s, alpha * RAW_POSE_ANCHOR_SCORE)

        observed_idx = np.flatnonzero(source[:, j] == SOURCE_MEASUREMENT)
        if observed_idx.size:
            nearest = np.full(n, np.inf, dtype=np.float64)
            for idx in observed_idx:
                nearest = np.minimum(nearest, np.abs(np.arange(n) - idx))
            interp_conf = np.exp(-nearest / POSE_INTERP_CONF_DECAY_FRAMES)
            low_mask = cont_score[:, j] <= 0.0
            cont_score[low_mask, j] = (0.05 * interp_conf[low_mask]).astype(np.float32)
        else:
            cont_score[:, j] = 0.01

    wl = max(3, int(round(POSE_SMOOTH_SECONDS * 30.0)) | 1)
    if wl >= 5 and n >= wl:
        for j in range(NUM_JOINTS):
            for d in range(2):
                s = cont[:, j, d].astype(np.float64)
                if not np.isfinite(s).all():
                    continue
                try:
                    sm = scipy.signal.savgol_filter(s, wl, 2, mode="interp")
                    estimate_mask = source[:, j] != SOURCE_MEASUREMENT
                    cont[estimate_mask, j, d] = sm[estimate_mask].astype(np.float32)
                except Exception:
                    pass

    cont[:, :, 0] = np.clip(cont[:, :, 0], 0.0, max(width - 1, 0))
    cont[:, :, 1] = np.clip(cont[:, :, 1], 0.0, max(height - 1, 0))
    return cont, cont_score, source, raw_measurement


# ============================================================================
# V9-compatible FMPose3D runner
# ============================================================================

class FastFMPose3DLifter:
    """v9-compatible sequential FMPose3D runner.

    This keeps the actual FMPose3D math in the same per-frame order as v9.
    It avoids the repeated public-API setup path, which otherwise initializes
    an unused second 2D estimator, but does not alter the 3D model computation.
    """

    def __init__(self, api: Any, batch_size: int = DEFAULT_LIFT_BATCH_SIZE) -> None:
        self.api = api
        self.batch_size = int(batch_size)  # retained for CLI/API compatibility; 3D stays sequential
        self.api._setup_model()
        self.api._load_weights()
        self.model = self.api._model_3d
        if self.model is None:
            raise RuntimeError("FMPose3D 3D model was not initialized")
        self.model.eval()
        self.amp = False
        from fmpose3d.common.camera import normalize_screen_coordinates
        self.normalize_screen_coordinates = normalize_screen_coordinates
        try:
            import torch
            self.torch = torch
        except Exception as exc:
            raise RuntimeError("PyTorch is required for FMPose3D") from exc

    def _lift_one(self, input_xy: np.ndarray, image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        # Exactly the same internal path used by v9's FMPose3DInference.pose_3d().
        result = self.api
        h, w = int(image_size[0]), int(image_size[1])
        normed = self.normalize_screen_coordinates(
            np.asarray(input_xy, dtype=np.float32)[None, ...],
            w=w,
            h=h,
        )
        with self.torch.no_grad():
            raw_output = result._run_euler_sample(
                normed,
                self.model,
                result.inference_cfg.sample_steps,
            )
        pose_3d_np, pose_world = result._postprocessor(
            raw_output,
            camera_rotation=None,
        )
        return np.asarray(pose_3d_np, dtype=np.float32), np.asarray(pose_world, dtype=np.float32)

    def lift_both(
        self,
        raw_xy: np.ndarray,
        raw_scores: np.ndarray,
        continuous_xy: np.ndarray,
        continuous_scores: np.ndarray,
        image_size: tuple[int, int],
        batch_size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # batch_size is intentionally ignored for 3D sampling. The v9 sequence
        # is preserved: RAW all frames first, CONTINUOUS all frames second.
        _ = int(batch_size)

        raw_xy = np.asarray(raw_xy, dtype=np.float32)
        raw_scores = np.asarray(raw_scores, dtype=np.float32)
        continuous_xy = np.asarray(continuous_xy, dtype=np.float32)
        continuous_scores = np.asarray(continuous_scores, dtype=np.float32)
        n = len(raw_xy)

        raw_cam = np.full((n, NUM_JOINTS, 3), np.nan, dtype=np.float32)
        raw_world = np.full((n, NUM_JOINTS, 3), np.nan, dtype=np.float32)
        cont_cam = np.full((n, NUM_JOINTS, 3), np.nan, dtype=np.float32)
        cont_world = np.full((n, NUM_JOINTS, 3), np.nan, dtype=np.float32)

        raw_finite_joints = np.isfinite(raw_xy).all(axis=-1).sum(axis=1)
        raw_mean_score = np.nanmean(
            np.where(np.isfinite(raw_xy).all(axis=-1), raw_scores, np.nan),
            axis=1,
        )
        raw_ok = (raw_finite_joints >= LIFT_MIN_FINITE_JOINTS) & np.nan_to_num(
            raw_mean_score, nan=0.0
        ).__ge__(LIFT_FRAME_MIN_MEAN_SCORE)
        raw_idx = np.flatnonzero(raw_ok)
        print(f"  [3D raw] lifting raw-2D frames: {len(raw_idx)}/{n}")

        for i in tqdm(raw_idx, desc="  FMPose3D raw2D"):
            i = int(i)
            try:
                cam_arr, world_arr = self._lift_one(raw_xy[i], image_size)
                if cam_arr.shape == (NUM_JOINTS, 3):
                    raw_cam[i] = cam_arr
                if world_arr.shape == (NUM_JOINTS, 3):
                    raw_world[i] = world_arr
            except Exception as exc:
                print(f"    [WARN] FMPose3D failed at raw frame {i}: {exc}")

        # Exactly v9: continuous lifting starts only after all RAW lifting calls finish.
        cont_ok = (
            np.isfinite(continuous_xy).all(axis=-1).sum(axis=1) >= LIFT_MIN_FINITE_JOINTS
        )
        cont_ok &= np.nanmean(continuous_scores, axis=1) >= LIFT_FRAME_MIN_MEAN_SCORE
        cont_idx = np.flatnonzero(cont_ok)
        print(f"  [3D continuous] lifting frames: {len(cont_idx)}/{n}")

        for i in tqdm(cont_idx, desc="  FMPose3D continuous"):
            i = int(i)
            try:
                cam_arr, world_arr = self._lift_one(continuous_xy[i], image_size)
                if cam_arr.shape == (NUM_JOINTS, 3):
                    cont_cam[i] = cam_arr
                if world_arr.shape == (NUM_JOINTS, 3):
                    cont_world[i] = world_arr
            except Exception as exc:
                print(f"    [WARN] FMPose3D failed at frame {i}: {exc}")

        raw_valid = np.isfinite(raw_world).all(axis=-1).all(axis=-1) | np.isfinite(raw_cam).all(axis=-1).all(axis=-1)
        cont_valid = np.isfinite(cont_world).all(axis=-1).all(axis=-1) | np.isfinite(cont_cam).all(axis=-1).all(axis=-1)
        return raw_cam, raw_world, raw_valid, cont_cam, cont_world, cont_valid


# ============================================================================
# 3D continuity
# ============================================================================


def robust_scale_3d(pose3d: np.ndarray) -> float:
    pairs = [
        (ROOT_JOINT, 12),
        (ROOT_JOINT, 13),
        (ROOT_JOINT, 7),
        (7, 10),
        (7, 11),
        (ROOT_JOINT, NOSE_JOINT),
    ]
    vals: list[float] = []
    for a, b in pairs:
        d = np.linalg.norm(pose3d[:, a] - pose3d[:, b], axis=1)
        d = d[np.isfinite(d)]
        if d.size:
            vals.extend(d.tolist())
    if not vals:
        return 1.0
    scale = float(np.median(vals))
    return max(scale, 1e-4)


def reconstruct_3d_sequence(
    pose3d: np.ndarray,
    valid_frame: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Make each joint temporally continuous using linear interpolation + holds.

    If a joint has no direct observations at all, a root-relative structural
    template is used to avoid an all-NaN trajectory.
    """
    x = np.asarray(pose3d, dtype=np.float64)
    n = len(x)
    out = np.full_like(x, np.nan, dtype=np.float64)
    source = np.zeros((n, NUM_JOINTS), dtype=np.uint8)
    conf = np.zeros((n, NUM_JOINTS), dtype=np.float64)

    global_valid = np.asarray(valid_frame, dtype=bool)

    root_ok = global_valid & np.isfinite(x[:, ROOT_JOINT]).all(axis=1)
    root_cont = np.full((n, 3), np.nan, dtype=np.float64)
    for d in range(3):
        root_cont[:, d], _ = fill_1d_linear(x[:, ROOT_JOINT, d], root_ok, hold_edges=True)
    out[:, ROOT_JOINT] = root_cont
    root_source = np.where(root_ok, SOURCE_MEASUREMENT, SOURCE_HELD).astype(np.uint8)
    source[:, ROOT_JOINT] = root_source

    for j in range(NUM_JOINTS):
        if j == ROOT_JOINT:
            continue
        finite_j = global_valid & np.isfinite(x[:, j]).all(axis=1)
        if np.any(finite_j):
            for d in range(3):
                out[:, j, d], src_d = fill_1d_linear(x[:, j, d], finite_j, hold_edges=True)
                if d == 0:
                    source[:, j] = src_d
            nearest = np.full(n, np.inf, dtype=np.float64)
            obs_idx = np.flatnonzero(finite_j)
            for idx in obs_idx:
                nearest = np.minimum(nearest, np.abs(np.arange(n) - idx))
            conf[:, j] = np.exp(-nearest / POSE3D_INTERP_CONF_DECAY_FRAMES)
            conf[finite_j, j] = 1.0
        else:
            rel = x[:, j] - x[:, ROOT_JOINT]
            valid_rel = np.isfinite(rel).all(axis=1) & root_ok
            if np.any(valid_rel):
                offset = np.nanmedian(rel[valid_rel], axis=0)
            else:
                offset = np.zeros(3, dtype=np.float64)
            out[:, j] = root_cont + offset[None, :]
            source[:, j] = SOURCE_STRUCTURAL_FALLBACK
            conf[:, j] = 0.01

    for j in range(NUM_JOINTS):
        for d in range(3):
            s = out[:, j, d]
            if np.isfinite(s).all():
                continue
            finite = s[np.isfinite(s)]
            if finite.size:
                s[~np.isfinite(s)] = np.median(finite)
            else:
                s[:] = 0.0
            out[:, j, d] = s
            source[~np.isfinite(source[:, j]), j] = SOURCE_STRUCTURAL_FALLBACK

    return out.astype(np.float32), source, conf.astype(np.float32)


def correct_isolated_3d_spikes(pose3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correct isolated temporal spikes without flattening sustained motion."""
    x = np.asarray(pose3d, dtype=np.float64).copy()
    n = len(x)
    changed = np.zeros((n, NUM_JOINTS), dtype=bool)
    if n < 3:
        return x.astype(np.float32), changed

    body_scale = robust_scale_3d(x)

    for j in range(NUM_JOINTS):
        if not np.isfinite(x[:, j]).all():
            continue
        for i in range(1, n - 1):
            left = x[i - 1, j]
            cur = x[i, j]
            right = x[i + 1, j]
            if not (np.isfinite(left).all() and np.isfinite(cur).all() and np.isfinite(right).all()):
                continue
            step_left = np.linalg.norm(cur - left)
            step_right = np.linalg.norm(right - cur)
            neighbor_step = np.linalg.norm(right - left)
            if (
                step_left > POSE3D_SPIKE_BODY_SCALE * body_scale
                and step_right > POSE3D_SPIKE_BODY_SCALE * body_scale
                and neighbor_step < 0.75 * body_scale
            ):
                x[i, j] = 0.5 * (left + right)
                changed[i, j] = True

    return x.astype(np.float32), changed


def smooth_3d_continuous(
    pose3d: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    x, changed = correct_isolated_3d_spikes(pose3d)
    n = len(x)
    wl = choose_savgol_window(fps)
    if n < wl:
        return x, changed

    out = x.astype(np.float64).copy()
    for j in range(NUM_JOINTS):
        for d in range(3):
            s = out[:, j, d]
            if not np.isfinite(s).all():
                continue
            try:
                out[:, j, d] = scipy.signal.savgol_filter(
                    s,
                    window_length=wl,
                    polyorder=POSE3D_POLYORDER,
                    mode="interp",
                )
            except Exception:
                pass
    return out.astype(np.float32), changed


# ============================================================================
# JSON helpers
# ============================================================================


def _float_or_none(v: float) -> Optional[float]:
    return float(v) if np.isfinite(v) else None


def encode_2d(points: np.ndarray, scores: np.ndarray) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "x": _float_or_none(float(points[j, 0])),
            "y": _float_or_none(float(points[j, 1])),
            "score": float(np.clip(scores[j], 0.0, 1.0)),
        }
        for j, name in enumerate(ANIMAL3D_KEYPOINTS)
    ]


def encode_3d(points: np.ndarray) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "x": _float_or_none(float(points[j, 0])),
            "y": _float_or_none(float(points[j, 1])),
            "z": _float_or_none(float(points[j, 2])),
        }
        for j, name in enumerate(ANIMAL3D_KEYPOINTS)
    ]


def encode_bbox(b: np.ndarray) -> Optional[list[float]]:
    if b is None or not np.isfinite(b).all():
        return None
    return [float(v) for v in b[:4]]


def dump_json(payload: dict[str, Any], path: str | Path, compact: bool) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import orjson
        option = 0
        if compact:
            option |= orjson.OPT_NON_STR_KEYS
        else:
            option |= orjson.OPT_INDENT_2
        path.write_bytes(orjson.dumps(payload, option=option))
        return
    except ImportError:
        pass

    with path.open("w", encoding="utf-8") as f:
        if compact:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        else:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)


# ============================================================================
# Visualization / QC
# ============================================================================

_BONE_COLORS = [
    (0, 220, 255), (0, 220, 255), (0, 180, 255), (0, 180, 255),
    (0, 255, 200), (0, 255, 150), (0, 255, 150), (0, 255, 255),
    (0, 200, 0), (255, 200, 0), (0, 220, 0), (255, 220, 0),
    (0, 240, 0), (255, 240, 0), (0, 255, 50), (255, 255, 50),
    (255, 0, 200), (255, 100, 0), (0, 100, 255), (255, 130, 0),
    (0, 130, 255), (255, 160, 0), (0, 160, 255), (200, 200, 200),
    (160, 160, 160),
]


def draw_2d_skeleton(frame: np.ndarray, keypoints: np.ndarray, scores: np.ndarray, source: np.ndarray, bbox: np.ndarray) -> None:
    ok = np.isfinite(keypoints).all(axis=1) & (scores >= RENDER_MIN_SCORE)
    if bbox is not None and np.isfinite(bbox).all():
        cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (255, 180, 0), 2)
    for k, (a, b) in enumerate(ANIMAL3D_BONES):
        if ok[a] and ok[b]:
            cv2.line(
                frame,
                tuple(np.round(keypoints[a]).astype(int)),
                tuple(np.round(keypoints[b]).astype(int)),
                _BONE_COLORS[k % len(_BONE_COLORS)],
                2,
                cv2.LINE_AA,
            )
    for j in range(NUM_JOINTS):
        if not ok[j]:
            continue
        x, y = np.round(keypoints[j]).astype(int)
        color = (0, 255, 0) if int(source[j]) == SOURCE_MEASUREMENT else (0, 220, 255)
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 2, color, -1, cv2.LINE_AA)


def render_visualization_video(video_path: str, output_path: str, info: VideoInfo, bboxes: np.ndarray, bbox_observed: np.ndarray, kps2d_cont: np.ndarray, kps2d_source: np.ndarray, scores2d: np.ndarray, pose3d_world: np.ndarray, pose3d_source: np.ndarray) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for visualization: {video_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), info.fps, (info.width, info.height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open VideoWriter: {output_path}")

    for i in tqdm(range(info.process_frames), desc="  visualization"):
        ok, frame = cap.read()
        if not ok:
            break
        draw_2d_skeleton(frame, kps2d_cont[i], scores2d[i], kps2d_source[i], bboxes[i])
        if bbox_observed[i]:
            status, color = "2D/3D MEASUREMENT-BACKED", (0, 255, 100)
        else:
            status, color = "3D CONTINUOUS / BBOX ESTIMATED", (0, 220, 255)
        cv2.putText(frame, f"f={i:06d} | {status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"  [Output] visualization: {output_path}")


def render_qc_plots(output_dir: Path, pose3d_world: np.ndarray, continuous_mask: np.ndarray, mean_score: np.ndarray, fps: float) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [WARN] matplotlib not installed; QC plots skipped")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    root = pose3d_world[:, ROOT_JOINT]
    t = np.arange(len(root), dtype=np.float64) / max(fps, 1e-6)

    fig = plt.figure(figsize=(10, 6), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    mask = np.isfinite(root).all(axis=1)
    if np.any(mask):
        ax.plot(root[mask, 0], root[mask, 1], root[mask, 2], linewidth=1.0)
    ax.set_title("Dog 3D root trajectory")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    fig.tight_layout()
    fig.savefig(output_dir / "root_trajectory_3d.png", bbox_inches="tight")
    plt.close(fig)

    fig = plt.figure(figsize=(12, 4), dpi=120)
    ax = fig.add_subplot(111)
    ax.plot(t, mean_score, linewidth=1.0, label="mean raw 2D score")
    ax.plot(t, continuous_mask.astype(float), linewidth=1.0, label="3D continuous")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("value")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "confidence_continuity.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# Video processing
# ============================================================================


def isfinite_mean(score: np.ndarray, threshold: float) -> np.ndarray:
    mean = np.nanmean(np.where(score > 0.0, score, np.nan), axis=1)
    return np.isfinite(mean) & (mean >= threshold)


def process_single_video(
    video_path: str,
    output_json: str,
    output_manifest: str,
    output_mp4: Optional[str],
    fmpose3d_api: Any,
    pose_runner: Any,
    yolo_detector: YOLODogDetector,
    max_seconds: Optional[float],
    compact_json: bool,
    write_plots: bool,
    fast_lifter: FastFMPose3DLifter,
    pose_batch_size: int,
    lift_batch_size: int,
    prefetch_batches: int,
    amp_2d: bool,
) -> dict[str, Any]:
    t0 = time.time()
    info = read_video_info(video_path, max_seconds=max_seconds)
    print(f"  video={info.width}x{info.height} fps={info.fps:.4f}")
    print(f"  full frames={info.total_frames} process frames={info.process_frames}")

    # ------------------------------------------------------------------
    # Step 1: BBox
    # ------------------------------------------------------------------
    vitpose_candidates = load_vitpose_candidates(video_path, info.process_frames, info.width, info.height)
    if vitpose_candidates is None:
        candidates = load_yolo_candidates(video_path, info.process_frames, yolo_detector)
    else:
        candidates = vitpose_candidates

    raw_bboxes, bbox_scores, bbox_observed = track_single_dog(candidates, info.width, info.height)
    n_bbox_obs = int(np.sum(bbox_observed))
    print(f"  [BBox] observed={n_bbox_obs}/{info.process_frames}")
    if n_bbox_obs == 0:
        raise RuntimeError("No dog detection/BBox was obtained in the processed video.")

    bboxes, bbox_observed_for_output, bbox_source = fill_bbox_series(raw_bboxes, info.width, info.height)

    # ------------------------------------------------------------------
    # Step 2: SuperAnimal 2D
    # ------------------------------------------------------------------
    raw_xy, raw_score = infer_2d_pose_all_frames(
        video_path,
        bboxes,
        info,
        pose_runner,
        batch_size=pose_batch_size,
        prefetch_batches=prefetch_batches,
        amp=amp_2d,
    )
    mean_raw_score_per_frame = np.nanmean(
        np.where(np.isfinite(raw_xy).all(axis=-1), raw_score, np.nan), axis=1
    )
    n_raw2d = int(np.sum(np.nan_to_num(mean_raw_score_per_frame, nan=0.0) >= LIFT_FRAME_MIN_MEAN_SCORE))
    print(f"  [2D] raw pose frames={n_raw2d}/{info.process_frames}")

    cont_xy, cont_score, cont_source, raw_measurement = reconstruct_2d_pose(
        raw_xy, raw_score, bboxes, info.width, info.height
    )
    continuous_2d_valid = np.isfinite(cont_xy).all(axis=-1).all(axis=-1)
    print(f"  [2D] continuous frames={int(np.sum(continuous_2d_valid))}/{info.process_frames}")

    # ------------------------------------------------------------------
    # Step 3: batched RAW+CONTINUOUS 2D -> 3D
    # ------------------------------------------------------------------
    (
        pose3d_cam_raw,
        pose3d_world_raw,
        raw3d_valid,
        pose3d_cam_lifted,
        pose3d_world_lifted,
        continuous_lift_valid,
    ) = fast_lifter.lift_both(
        raw_xy,
        raw_score,
        cont_xy,
        cont_score,
        image_size=(info.height, info.width),
        batch_size=lift_batch_size,
    )

    # ------------------------------------------------------------------
    # Step 4: continuity + structural fallback
    # ------------------------------------------------------------------
    world_valid = np.isfinite(pose3d_world_lifted).all(axis=-1).all(axis=-1)
    cam_valid = np.isfinite(pose3d_cam_lifted).all(axis=-1).all(axis=-1)

    world_cont, world_source, world_conf = reconstruct_3d_sequence(pose3d_world_lifted, world_valid)
    cam_cont, cam_source, cam_conf = reconstruct_3d_sequence(pose3d_cam_lifted, cam_valid)

    print("  [3D] spike correction + Savitzky-Golay smoothing")
    world_smooth, world_spike = smooth_3d_continuous(world_cont, info.fps)
    cam_smooth, cam_spike = smooth_3d_continuous(cam_cont, info.fps)

    continuous_world_valid = np.isfinite(world_smooth).all(axis=-1).all(axis=-1)
    continuous_cam_valid = np.isfinite(cam_smooth).all(axis=-1).all(axis=-1)
    if not np.all(continuous_world_valid):
        raise RuntimeError("Continuous world 3D still contains non-finite values after fallback")

    # ------------------------------------------------------------------
    # Step 5: JSON / manifest
    # ------------------------------------------------------------------
    frames: list[dict[str, Any]] = []
    for i in range(info.process_frames):
        raw2d_score_mean = safe_mean(raw_score[i], 0.0)
        continuous_score_mean = safe_mean(cont_score[i], 0.0)
        is_measured_3d = bool(raw3d_valid[i])
        is_bbox_observed = bool(bbox_observed[i])
        is_2d_measurement_dominant = int(np.sum(cont_source[i] == SOURCE_MEASUREMENT)) >= int(0.95 * NUM_JOINTS)

        frames.append({
            "frame_idx": int(i),
            "timestamp_sec": float(i / info.fps if info.fps > 0 else 0.0),
            "bbox": encode_bbox(bboxes[i]),
            "bbox_observed": is_bbox_observed,
            "bbox_source": source_name(int(bbox_source[i])),
            "bbox_confidence": float(bbox_scores[i]),
            "keypoints_2d_raw": encode_2d(raw_xy[i], raw_score[i]),
            "keypoints_2d": encode_2d(cont_xy[i], cont_score[i]),
            "keypoint_2d_source": [source_name(int(v)) for v in cont_source[i]],
            "keypoints_3d_camera_raw": encode_3d(pose3d_cam_raw[i]),
            "keypoints_3d_camera_lifted_continuous2d": encode_3d(pose3d_cam_lifted[i]),
            "keypoints_3d_camera": encode_3d(cam_smooth[i]),
            "keypoint_3d_camera_source": [source_name(int(v)) for v in cam_source[i]],
            "keypoints_3d_world_raw": encode_3d(pose3d_world_raw[i]),
            "keypoints_3d_world_lifted_continuous2d": encode_3d(pose3d_world_lifted[i]),
            "keypoints_3d_world": encode_3d(world_smooth[i]),
            "keypoint_3d_world_source": [source_name(int(v)) for v in world_source[i]],
            "keypoint_2d_confidence_raw": [float(np.clip(v, 0.0, 1.0)) for v in raw_score[i]],
            "keypoint_2d_confidence_continuous": [float(np.clip(v, 0.0, 1.0)) for v in cont_score[i]],
            "keypoint_3d_world_continuity_confidence": [float(np.clip(v, 0.0, 1.0)) for v in world_conf[i]],
            "is_2d_raw_valid": bool(np.sum(raw_measurement[i]) >= LIFT_MIN_FINITE_JOINTS),
            "is_2d_measurement_dominant": is_2d_measurement_dominant,
            "is_3d_raw_valid": is_measured_3d,
            "is_3d_continuous": bool(continuous_world_valid[i]),
            "n_2d_raw_measurements": int(np.sum(raw_measurement[i])),
            "n_2d_continuous_measurements": int(np.sum(cont_source[i] == SOURCE_MEASUREMENT)),
            "n_3d_world_direct_lift_joints": int(np.isfinite(pose3d_world_lifted[i]).all(axis=-1).sum()),
            "n_3d_world_spike_corrections": int(np.sum(world_spike[i])),
        })

    raw3d_count = int(np.sum(raw3d_valid))
    continuous_count = int(np.sum(continuous_world_valid))

    processing_seconds = time.time() - t0
    manifest: dict[str, Any] = {
        "schema_version": "cronos-dog-fmpose3d-v9",
        "modality": "dog_pose_3d",
        "source_video": str(Path(video_path).resolve()),
        "model": {
            "2d": "SuperAnimal-Quadruped / HRNet-w32 fine-tuned for Animal3D",
            "3d": "FMPose3D animals / Animal3D 26-joint",
            "num_keypoints": NUM_JOINTS,
        },
        "coordinate_note": "FMPose3D camera/world outputs are monocular model outputs. This pipeline does not apply external camera calibration.",
        "video": {
            "width": int(info.width), "height": int(info.height), "fps": float(info.fps),
            "full_video_frames": int(info.total_frames), "processed_frames": int(info.process_frames),
            "max_seconds": None if max_seconds is None else float(max_seconds),
        },
        "single_dog": {
            "assumption": "exactly one dog in dataset",
            "tracker": "single-object temporal BBox tracker",
            "reidentification": False,
            "reacquisition_after_long_gap": TRACK_REACQUIRE_AFTER_GAP,
        },
        "quality": {
            "bbox_observed_frames": int(np.sum(bbox_observed)),
            "raw_2d_valid_frames": n_raw2d,
            "raw_3d_valid_frames": raw3d_count,
            "continuous_3d_frames": continuous_count,
            "continuous_3d_ratio": float(continuous_count / max(info.process_frames, 1)),
            "mean_raw_2d_score": safe_mean(raw_score, 0.0),
            "mean_continuous_2d_score": safe_mean(cont_score, 0.0),
            "structural_fallback_joint_values": int(np.sum(world_source == SOURCE_STRUCTURAL_FALLBACK)),
            "3d_spike_corrections": int(np.sum(world_spike)),
        },
        "continuity_policy": {
            "bbox": "single-dog tracker + linear interpolation + endpoint hold",
            "2d": "strong-anchor interpolation + weak-measurement blending + structural fallback",
            "3d_raw": "FMPose3D applied to raw 2D frames meeting raw quality criteria",
            "3d_continuous": "FMPose3D applied to continuous 2D + linear temporal reconstruction + endpoint hold + short Savitzky-Golay",
            "no_cubic_3d_extrapolation": True,
            "raw_and_continuous_separated": True,
        },
        "skeleton": {
            "keypoint_names": ANIMAL3D_KEYPOINTS,
            "bones": [[int(a), int(b)] for a, b in ANIMAL3D_BONES],
            "root_joint": int(ROOT_JOINT),
        },
        "source_codes": SOURCE_NAMES,
        "code_sha256": code_sha256(),
        "processing_seconds": float(processing_seconds),
    }

    payload = {"meta": manifest, "frames": frames}
    dump_json(payload, output_json, compact_json)
    dump_json(manifest, output_manifest, compact=False)

    print(f"  [Output] JSON     : {output_json}")
    print(f"  [Output] manifest : {output_manifest}")

    if output_mp4 is not None:
        render_visualization_video(
            video_path, output_mp4, info, bboxes, bbox_observed,
            cont_xy, cont_source, cont_score, world_smooth, world_source,
        )

    if write_plots:
        render_qc_plots(
            Path(output_json).parent / f"{Path(video_path).stem}_qc",
            world_smooth,
            continuous_world_valid,
            mean_raw_score_per_frame,
            info.fps,
        )

    print(
        f"  [DONE] raw3D={raw3d_count}/{info.process_frames}, "
        f"continuous3D={continuous_count}/{info.process_frames} "
        f"({100.0 * continuous_count / max(info.process_frames, 1):.1f}%), "
        f"time={processing_seconds / 60.0:.2f} min"
    )
    return payload


# ============================================================================
# Discovery
# ============================================================================


def discover_videos(root: Path, session: Optional[str] = None, phase: Optional[str] = None) -> list[tuple[Path, str, str]]:
    if not root.exists():
        return []
    if session:
        session_dirs = [root / session] if (root / session).exists() else []
    else:
        session_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.upper().startswith("S"))

    jobs: list[tuple[Path, str, str]] = []
    for sdir in session_dirs:
        if phase:
            phase_dirs = [sdir / phase] if (sdir / phase).exists() else []
        else:
            phase_dirs = sorted(p for p in sdir.iterdir() if p.is_dir() and p.name.upper().startswith("PHASE"))
        for pdir in phase_dirs:
            for video in sorted(pdir.rglob("*.mp4")):
                lower = video.name.lower()
                normalized = video.as_posix().lower()
                if "_pose_fmpose3d_vis" in lower or "/output/" in normalized or "_vis." in lower:
                    continue
                jobs.append((video.resolve(), sdir.name, pdir.name))
    return jobs


# ============================================================================
# CLI
# ============================================================================


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="CRONOS dog Animal3D + FMPose3D v9-compatible fast pipeline"
    )

    ap.add_argument("--video", default=None, help="処理する動画を直接指定")
    ap.add_argument("--root", default=None, help="CRONOS_SESSION root")
    ap.add_argument("--session", default=None, help="S001など。省略で全session")
    ap.add_argument("--phase", default=None, help="PHASE1など。省略で全phase")
    ap.add_argument("--output_dir", default=None, help="--video指定時の出力ディレクトリ。省略すると動画フォルダ/output")
    ap.add_argument("--tmp_root", default=None, help="可視化動画の保存ルート")

    ap.add_argument("--device", default="cuda:0", help="SuperAnimal device")
    ap.add_argument("--yolo_weights", default=None, help="YOLO fallback weights")
    ap.add_argument("--pose_batch_size", type=int, default=DEFAULT_POSE_BATCH_SIZE)
    ap.add_argument("--lift_batch_size", type=int, default=DEFAULT_LIFT_BATCH_SIZE, help="保持互換用。3D推論はv9と同じ逐次処理")
    ap.add_argument("--prefetch_batches", type=int, default=DEFAULT_PREFETCH_BATCHES)
    ap.add_argument("--preprocess_workers", type=int, default=DEFAULT_PREPROCESS_WORKERS)
    ap.add_argument("--cpu_threads", type=int, default=DEFAULT_CPU_THREADS, help="互換用表示設定。数値計算のthread設定には使用しない")
    ap.add_argument("--cpu_interop_threads", type=int, default=DEFAULT_CPU_INTEROP_THREADS, help="互換用表示設定")

    ap.add_argument("--max_videos", type=int, default=None)
    ap.add_argument("--max_seconds", type=float, default=None)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--stop_on_error", action="store_true")

    ap.add_argument("--vis", action="store_true")
    ap.add_argument("--no_vis", action="store_true")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--compact", action="store_true")
    return ap.parse_args()


# ============================================================================
# Main batch
# ============================================================================


def run_batch(args: argparse.Namespace) -> int:
    if args.vis and args.no_vis:
        print("[ERROR] --vis と --no_vis は同時指定できません。", file=sys.stderr)
        return 2
    make_vis = bool(args.vis and not args.no_vis)

    configure_runtime(args.cpu_threads, args.cpu_interop_threads)

    root = Path(args.root).expanduser().resolve() if args.root else detect_cronos_root()
    tmp_root = Path(args.tmp_root).expanduser().resolve() if args.tmp_root else detect_tmp_root()

    jobs: list[tuple[Path, str, str, Optional[Path]]] = []
    if args.video:
        video = Path(args.video).expanduser().resolve()
        if not video.exists():
            print(f"[ERROR] 動画が見つかりません: {video}", file=sys.stderr)
            return 2
        if video.suffix.lower() != ".mp4":
            print(f"[ERROR] MP4を指定してください: {video}", file=sys.stderr)
            return 2
        session_name = next((p.name for p in video.parents if p.name.upper().startswith("S")), "DIRECT")
        phase_name = next((p.name for p in video.parents if p.name.upper().startswith("PHASE")), "DIRECT")
        jobs.append((video, session_name, phase_name, Path(args.output_dir).expanduser().resolve() if args.output_dir else None))
    else:
        if not root.exists():
            print(f"[ERROR] CRONOS root not found: {root}", file=sys.stderr)
            return 2
        for video, session_name, phase_name in discover_videos(root, args.session, args.phase):
            jobs.append((video, session_name, phase_name, None))

    if args.max_videos is not None:
        if args.max_videos <= 0:
            print("[ERROR] --max_videos must be > 0", file=sys.stderr)
            return 2
        jobs = jobs[:args.max_videos]

    if not jobs:
        print("[ERROR] 処理対象の動画がありません。", file=sys.stderr)
        return 1

    print("=" * 96)
    print("CRONOS DOG Animal3D + FMPose3D v9-compatible-fast")
    print("=" * 96)
    print(f"CRONOS root      : {root}")
    print(f"Jobs             : {len(jobs)}")
    print(f"Device           : {args.device}")
    print(f"2D batch         : {args.pose_batch_size}")
    print(f"3D batch         : {args.lift_batch_size}")
    print(f"CPU threads      : {args.cpu_threads} (I/O-side only)")
    print(f"CPU interop      : {args.cpu_interop_threads} (I/O-side only)")
    print(f"Prefetch batches : {args.prefetch_batches}")
    print(f"Preprocess thr   : {args.preprocess_workers}")
    print("Numerical mode   : v9-compatible (no AMP / no compile / no 3D batching)")
    print(f"Max seconds      : {args.max_seconds}")
    print(f"Visualization    : {make_vis}")
    print(f"Plots            : {args.plots}")
    print(f"Skip existing    : {args.skip_existing}")
    print()

    for i, (video, session_name, phase_name, _) in enumerate(jobs, start=1):
        print(f"[{i:4d}/{len(jobs):4d}] {session_name}/{phase_name}/{video.name}")

    # Expensive models are loaded once.
    print("\n[Init] FMPose3DInference.for_animals()")
    from fmpose3d import FMPose3DInference
    fmpose3d_api = FMPose3DInference.for_animals(device=args.device)

    print("[Init] SuperAnimal HRNet-w32 detector-free runner")
    pose_runner = build_bypass_pose_runner(args.device, max(1, int(args.pose_batch_size)))

    print("[Init] v9-compatible sequential FMPose3D lifter")
    fast_lifter = FastFMPose3DLifter(
        fmpose3d_api,
        batch_size=args.lift_batch_size,
    )

    yolo_detector = YOLODogDetector(args.yolo_weights)
    print("[Init] models ready")

    success = 0
    skipped = 0
    failed = 0
    failures: list[tuple[str, str]] = []
    batch_start = time.time()

    for idx, (video, session_name, phase_name, direct_output) in enumerate(jobs, start=1):
        print("\n" + "=" * 96)
        print(f"[{idx}/{len(jobs)}] {session_name}/{phase_name}/{video.name}")
        print("=" * 96)

        out_dir = direct_output if direct_output is not None else video.parent / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        base = video.stem
        out_json = out_dir / f"{base}_dog_pose_fmpose3d.json"
        out_manifest = out_dir / f"{base}_dog_pose_fmpose3d.manifest.json"

        if args.video and direct_output is not None:
            vis_dir = out_dir
        else:
            vis_dir = tmp_root / session_name / phase_name
        vis_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = str(vis_dir / f"{base}_dog_pose_fmpose3d_vis.mp4") if make_vis else None

        if args.skip_existing and out_json.exists() and out_manifest.exists():
            print(f"[SKIP] {out_json}")
            skipped += 1
            continue

        try:
            process_single_video(
                video_path=str(video),
                output_json=str(out_json),
                output_manifest=str(out_manifest),
                output_mp4=out_mp4,
                fmpose3d_api=fmpose3d_api,
                pose_runner=pose_runner,
                yolo_detector=yolo_detector,
                max_seconds=args.max_seconds,
                compact_json=args.compact,
                write_plots=args.plots,
                fast_lifter=fast_lifter,
                pose_batch_size=max(1, int(args.pose_batch_size)),
                lift_batch_size=max(1, int(args.lift_batch_size)),
                prefetch_batches=max(1, int(args.prefetch_batches)),
                amp_2d=False,
            )
            success += 1
        except KeyboardInterrupt:
            print("\n[INTERRUPTED]")
            return 130
        except Exception as exc:
            failed += 1
            err = f"{type(exc).__name__}: {exc}"
            failures.append((str(video), err))
            print(f"[FAILED] {err}")
            if args.stop_on_error:
                print("[STOP] --stop_on_error")
                break
            print("[CONTINUE] next video")

    elapsed = time.time() - batch_start
    print("\n" + "=" * 96)
    print("BATCH SUMMARY")
    print("=" * 96)
    print(f"Total   : {len(jobs)}")
    print(f"Success : {success}")
    print(f"Skipped : {skipped}")
    print(f"Failed  : {failed}")
    print(f"Elapsed : {elapsed / 60.0:.2f} min")

    if failures:
        error_log = tmp_root / "raw_feature_fmpose3d_dog_errors.log"
        with open(error_log, "w", encoding="utf-8") as f:
            for path, error in failures:
                f.write(f"VIDEO: {path}\nERROR: {error}\n{'-' * 80}\n")
        print(f"Error log: {error_log}")

    return 0 if failed == 0 else 1


def main() -> int:
    args = parse_args()
    return run_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
