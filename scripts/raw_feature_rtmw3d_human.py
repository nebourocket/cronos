#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# [メモ] ID 確認用の 720p 可視化動画 (フレーム番号焼き込み)
# ----------------------------------------------------------------------------
# 作成済みの *_pose_rtmw3d.json と元動画から、web / camera / zed の 3 カメラ分の
# *_pose_rtmw3d_vis720.mp4 を output/ に作る (pose 推定はやり直さない)。
# - 高さ 720 に縮小、左上に "F <frame_idx>  <秒>" を焼き込み
#   (frame_idx は Phase 動画先頭 = 0 で JSON と一致。camera は約 15fps なので秒も併記)
# - ID1 = 緑、ID2 = 青。bbox 上に "ID1" / "ID2"、推定 (未検出) 区間は " EST" 付き
# - manifest が無い JSON (処理中) と作成済みはスキップ → 何度でも再実行可
# - SESSION.xlsx の PARTICIPANT_ID シート (FRAME_START / FRAME_END / PARTICIPANT_ID)
#   は焼き込みのフレーム番号で記入する
# - JSON を丸ごと読むため、zed/web の大きいファイルでは数 GB のメモリを使う
#
# 実行 (/mnt/c/knowledge で):
#   /home/lonebula/miniconda3/envs/gpu/bin/python -c "$(sed -n '/^# #VIS720-BEGIN/,/^# #VIS720-END/p' dev/cronos/scripts/raw_feature_rtmw3d_human.py | sed 's/^# \{0,1\}//')"
# 閲覧: mpv で "." = 1 コマ進む、"," = 1 コマ戻る
#
# #VIS720-BEGIN
# import glob, json, os, cv2
# ROOT = "/mnt/c/cronos_data_edit/CRONOS_SESSION"
# CAMS = ["web", "camera", "zed"]  # gopro は対象外
# EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
#          (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
# COLORS = {1: (0, 255, 0), 2: (255, 80, 0)}  # BGR: ID1 = 緑, ID2 = 青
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
# for js in sorted(glob.glob(f"{ROOT}/S*/PHASE*/output/*_pose_rtmw3d.json")):
#     base = os.path.basename(js)[: -len("_pose_rtmw3d.json")]
#     if cam_of(base) not in CAMS:
#         continue
#     out_dir = os.path.dirname(js)
#     src = os.path.join(os.path.dirname(out_dir), base + ".mp4")
#     dst = os.path.join(out_dir, base + "_pose_rtmw3d_vis720.mp4")
#     manifest = os.path.join(out_dir, base + "_pose_rtmw3d.manifest.json")
#     if os.path.exists(dst) or not os.path.exists(manifest) or not os.path.exists(src):
#         continue  # 作成済み / JSON 書き込み中 / 元動画なし
#     with open(js, encoding="utf-8") as f:
#         by_frame = {int(r["frame_idx"]): r["people"] for r in json.load(f)}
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
#         for p in by_frame.get(n, []):
#             tid = int(p["track_id"])
#             c = COLORS.get(tid, (0, 0, 255))
#             kp = p.get("keypoints") or []
#             pts = [(int(k[0] * w), int(k[1] * h)) if k and k[0] is not None and k[1] is not None else None for k in kp]
#             for a, b in EDGES:
#                 if a < len(pts) and b < len(pts) and pts[a] and pts[b]:
#                     cv2.line(frame, pts[a], pts[b], c, 2, cv2.LINE_AA)
#             for pt in pts:
#                 if pt:
#                     cv2.circle(frame, pt, 3, c, -1)
#             bb = p.get("bbox_2d")
#             if bb:
#                 x1, y1, x2, y2 = int(bb[0] * sx), int(bb[1] * sy), int(bb[2] * sx), int(bb[3] * sy)
#                 cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
#                 tag = f"ID{tid}" + ("" if p.get("detected") else " EST")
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
CRONOS: RTMW3D-X 2-person persistent 3D pose extractor + occlusion-aware identity stabilizer (strict-fast)
=================================================================================

Design goals
------------
1. Exactly two persistent person IDs: 1 and 2.
2. IDs are initialized once and are never re-created/swapped by detector order.
3. Every processed video frame is represented in the output.
4. Low-confidence / missing observations remain continuous through offline
   temporal interpolation.
5. Raw model observations and continuous estimated poses are kept separate.
6. 133-point 3D whole-body skeleton is retained.
7. No scipy/sklearn/re-identification package is required.
8. Identity switches are corrected offline with event-level tracklet
   association rather than frame-by-frame flipping.
9. Occlusion events are explicitly detected and solved with pre/post
   tracklets, future trajectory prediction, velocity/acceleration,
   body-motion state, appearance, and body-shape evidence.
10. After an occlusion is solved, identity is locked until the next genuine
   occlusion event; this prevents a seated person and a moving person from
   swapping repeatedly after they separate.
11. Raw model observations and identity-corrected observations remain traceable.
12. Performance optimization is scheduling-only by default: model calls remain serial,
    frame order is preserved, and CPU post-processing is overlapped with later GPU
    inference without changing scientific formulas or thresholds.

Important scientific note
-------------------------
RTMW3D-X produces a root-relative 3D pose representation.  The code keeps this
representation as `keypoints_3d_raw` / `keypoints_3d` and does NOT claim it is
an absolute world-coordinate trajectory. Tracking uses image-space pelvis/
bounding-box motion plus identity appearance/body-shape cues.

The continuous output is an estimate. It must not be treated as raw measured
pose. Each person record therefore contains:
    detected              : detector/pose observation exists
    tracking_valid        : same compatibility rule as age == 0
    pose_source           : "measurement", "interpolated", "held"
    keypoints_3d_raw      : raw RTMW3D root-relative 3D, when observed
    keypoints_3d          : continuous 3D pose for downstream analysis
    keypoint_confidence   : raw model confidence

Installation
------------
uv pip install rtmlib onnxruntime-gpu opencv-python numpy

The current rtmlib API exposes Wholebody3d/RTMPose3d with ONNX Runtime and
supports the RTMW3D-x 384x288 model family.

Example
-------
python raw_feature_rtmw3d_human.py \
    --input S001/PHASE1/web_camera_xxx.mp4 \
    --output_dir output \
    --vis

# 30-second test
python raw_feature_rtmw3d_human.py \
    --input /mnt/c/cronos_data_edit/CRONOS_SESSION/S001/PHASE1/0411camera_am_synced_V2-0001.mp4 \
    --max_seconds 30 \
    --vis

# synthetic ID-switch test
python raw_feature_rtmw3d_human.py --mode self-test

# all without video
python raw_feature_rtmw3d_human.py --no_vis --skip_existing

"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import queue
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# ============================================================================
# Model / skeleton constants
# ============================================================================

DEFAULT_DET_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
)
DEFAULT_DET_INPUT = (640, 640)

DEFAULT_POSE_URL = (
    "https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/"
    "rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx"
)
DEFAULT_POSE_INPUT = (288, 384)  # (width, height)

Z_RANGE = 2.1744869
NUM_KPTS = 133
BODY17 = list(range(17))
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
NOSE = 0

# ============================================================================
# Occlusion-aware identity stabilization constants
# ============================================================================

# Event detection.  The event is intentionally based on multiple signals so
# detector jitter alone does not create identity-reset events.
OCCLUSION_IOU_START = 0.30
OCCLUSION_PELVIS_DIST_START = 0.11
OCCLUSION_LEVEL_START = 0.40
OCCLUSION_MIN_FRAMES = 2
OCCLUSION_MERGE_GAP_FRAMES = 3

# Tracklet context around an occlusion event.  At 30 fps these are roughly
# 1.7 s before and 2.7 s after the event.  The future window is deliberate:
# identity is decided using information that was not available at the overlap
# instant, which is exactly what an offline CRONOS pipeline can exploit.
IDENTITY_PRE_CONTEXT_SEC = 1.75
IDENTITY_POST_CONTEXT_SEC = 2.75
IDENTITY_LOCK_CONTEXT_SEC = 2.75
IDENTITY_FIT_SEC = 1.50

# Future trajectory / motion-state weights.  Future trajectory gets the largest
# weight because it is the most useful cue for the user's seated-vs-moving case.
W_FUTURE_POSITION = 0.42
W_REVERSE_POSITION = 0.15
W_MOTION_STATE = 0.18
W_APPEARANCE_EVENT = 0.10
W_SHAPE_EVENT = 0.08
W_POSE_EVENT = 0.07

# Identity switch penalty.  It is paid once per occlusion event, not once per
# frame.  This avoids the old Viterbi behavior where an ID could flip too
# easily while people were already separated.
EVENT_SWAP_PENALTY = 0.04

# Future prediction safety.  Acceleration is fitted from the last stable
# pre-occlusion trajectory, but is clipped to prevent polynomial explosions.
FUTURE_MAX_ACCEL_PX_S2 = 5000.0
FUTURE_MAX_PREDICT_DISTANCE_DIAG = 2.5

# Motion-state thresholds, normalized by image diagonal / second.
STATIONARY_SPEED_DIAG_PER_SEC = 0.012
MOVING_SPEED_DIAG_PER_SEC = 0.035

# Optional lightweight appearance improvement: central HSV histogram remains the
# default because it is deterministic and has no external model dependency.
# The event-level matcher uses it over a wider pre/post window instead of a
# single frame, making it more robust than the original frame-only comparison.

# Body-only connectivity for optional visualization.
BODY17_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

VIDEO_PATTERNS = [
    "*_web_camera_*.mp4",
    "*camera_*.mp4",
    "zed_rgb_*.mp4",
    "gopro_*.mp4",
]

# Feature definition: body proportions.  They are identity cues, not pose labels.
BONE_PAIRS = [
    (5, 6), (11, 12),
    (5, 11), (6, 12),
    (5, 7), (6, 8),
    (7, 9), (8, 10),
    (11, 13), (12, 14),
    (13, 15), (14, 16),
]

ANGLE_TRIPLETS = [
    (5, 7, 9), (6, 8, 10),
    (11, 13, 15), (12, 14, 16),
    (11, 5, 7), (12, 6, 8),
    (5, 11, 13), (6, 12, 14),
]


# ============================================================================
# Small numerical helpers
# ============================================================================

def finite_array(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def safe_mean(values: np.ndarray, default: float = 0.0) -> float:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float(default)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if not np.any(m):
        return 0.0
    a = a[m]
    b = b[m]
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def iou_xyxy(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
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
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    return float(inter / union) if union > 0 else 0.0


def bbox_center(bbox: np.ndarray) -> np.ndarray:
    bbox = np.asarray(bbox, dtype=np.float64)
    return np.array([(bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5], dtype=np.float64)


def bbox_area(bbox: np.ndarray) -> float:
    bbox = np.asarray(bbox, dtype=np.float64)
    return float(max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1]))


def bbox_diag(bbox: np.ndarray) -> float:
    bbox = np.asarray(bbox, dtype=np.float64)
    return float(max(1.0, np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])))


def joint_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a).all(axis=-1) & np.isfinite(b).all(axis=-1)
    if not np.any(m):
        return float("inf")
    return float(np.mean(np.linalg.norm(a[m] - b[m], axis=-1)))


def finite_median_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """Median |a/b - 1| over jointly finite positive elements."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b) & (b > 1e-6)
    if not np.any(m):
        return float("inf")
    r = np.abs(a[m] / b[m] - 1.0)
    return float(np.median(r))


def angle_diff_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if not np.any(m):
        return 180.0
    return float(np.mean(np.abs(a[m] - b[m])))


def normalize_body_pose(kps3: np.ndarray, scores: np.ndarray, score_thr: float = 0.05) -> np.ndarray:
    """17-point body pose, root-centered and scale-normalized for matching."""
    k = np.asarray(kps3, dtype=np.float64).reshape(-1, 3)[:17]
    s = np.asarray(scores, dtype=np.float64).reshape(-1)[:17]
    if k.shape != (17, 3):
        return np.full((17, 3), np.nan, dtype=np.float64)

    hip_mask = np.array([s[LEFT_HIP] >= score_thr, s[RIGHT_HIP] >= score_thr])
    if hip_mask.all():
        root = 0.5 * (k[LEFT_HIP] + k[RIGHT_HIP])
    elif hip_mask[0]:
        root = k[LEFT_HIP]
    elif hip_mask[1]:
        root = k[RIGHT_HIP]
    else:
        return np.full((17, 3), np.nan, dtype=np.float64)

    p = k - root

    scales = []
    if s[LEFT_SHOULDER] >= score_thr and s[RIGHT_SHOULDER] >= score_thr:
        scales.append(np.linalg.norm(k[LEFT_SHOULDER] - k[RIGHT_SHOULDER]))
    if s[LEFT_HIP] >= score_thr and s[RIGHT_HIP] >= score_thr:
        scales.append(np.linalg.norm(k[LEFT_HIP] - k[RIGHT_HIP]))
    scale = float(np.nanmedian(scales)) if scales else np.nan
    if not np.isfinite(scale) or scale < 1e-6:
        valid = np.isfinite(p).all(axis=1) & (s >= score_thr)
        if np.any(valid):
            scale = float(np.nanmedian(np.linalg.norm(p[valid], axis=1)))
    if not np.isfinite(scale) or scale < 1e-6:
        return np.full((17, 3), np.nan, dtype=np.float64)
    return p / scale


def bone_lengths(kps3: np.ndarray, scores: np.ndarray, score_thr: float = 0.05) -> np.ndarray:
    k = np.asarray(kps3, dtype=np.float64).reshape(-1, 3)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    out = []
    for i, j in BONE_PAIRS:
        if i < len(k) and j < len(k) and s[i] >= score_thr and s[j] >= score_thr:
            d = float(np.linalg.norm(k[i] - k[j]))
            out.append(d if d > 1e-9 else np.nan)
        else:
            out.append(np.nan)
    out = np.asarray(out, dtype=np.float64)
    valid = np.isfinite(out)
    scale = np.nanmedian(out[valid]) if np.any(valid) else np.nan
    if not np.isfinite(scale) or scale < 1e-9:
        return out
    return out / scale


def joint_angles(kps3: np.ndarray, scores: np.ndarray, score_thr: float = 0.05) -> np.ndarray:
    k = np.asarray(kps3, dtype=np.float64).reshape(-1, 3)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    out = []
    for a, b, c in ANGLE_TRIPLETS:
        if max(a, b, c) >= len(k) or min(s[a], s[b], s[c]) < score_thr:
            out.append(np.nan)
            continue
        v1 = k[a] - k[b]
        v2 = k[c] - k[b]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            out.append(np.nan)
            continue
        cs = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        out.append(float(np.degrees(np.arccos(cs))))
    return np.asarray(out, dtype=np.float64)


def _hsv_histogram_from_hsv(hsv_frame: np.ndarray,
                           bbox: np.ndarray,
                           frame_height: int,
                           frame_width: int,
                           h_bins: int = 8,
                           s_bins: int = 8) -> np.ndarray:
    """Same histogram as hsv_histogram(), but reuses one HSV conversion per frame."""
    x1 = max(0, int(round(float(bbox[0]))))
    y1 = max(0, int(round(float(bbox[1]))))
    x2 = min(frame_width, int(round(float(bbox[2]))))
    y2 = min(frame_height, int(round(float(bbox[3]))))
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return np.zeros(h_bins * s_bins, dtype=np.float64)

    bw = x2 - x1
    bh = y2 - y1
    mx = int(round(0.10 * bw))
    my = int(round(0.10 * bh))
    xa, ya = x1 + mx, y1 + my
    xb, yb = x2 - mx, y2 - my
    if xb <= xa + 2 or yb <= ya + 2:
        xa, ya, xb, yb = x1, y1, x2, y2

    import cv2
    hist = cv2.calcHist([hsv_frame[ya:yb, xa:xb]], [0, 1], None,
                        [h_bins, s_bins], [0, 180, 0, 256])
    v = hist.reshape(-1).astype(np.float64)
    total = float(v.sum())
    return v / total if total > 0 else v


def hsv_histogram(frame_bgr: np.ndarray, bbox: np.ndarray, h_bins: int = 8, s_bins: int = 8) -> np.ndarray:
    """Compact appearance descriptor from the central part of the bbox."""
    import cv2
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    return _hsv_histogram_from_hsv(hsv, bbox, h, w, h_bins, s_bins)

def pelvis_3d(kps3: np.ndarray, scores: np.ndarray, thr: float = 0.05) -> np.ndarray:
    k = np.asarray(kps3, dtype=np.float64).reshape(-1, 3)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    l_ok = len(s) > LEFT_HIP and s[LEFT_HIP] >= thr
    r_ok = len(s) > RIGHT_HIP and s[RIGHT_HIP] >= thr
    if l_ok and r_ok:
        return 0.5 * (k[LEFT_HIP] + k[RIGHT_HIP])
    if l_ok:
        return k[LEFT_HIP].copy()
    if r_ok:
        return k[RIGHT_HIP].copy()
    return np.full(3, np.nan, dtype=np.float64)


def pelvis_2d(kps2: np.ndarray, scores: np.ndarray, bbox: np.ndarray, thr: float = 0.05) -> np.ndarray:
    k = np.asarray(kps2, dtype=np.float64).reshape(-1, 2)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    vals = []
    if len(k) > LEFT_HIP and s[LEFT_HIP] >= thr:
        vals.append(k[LEFT_HIP])
    if len(k) > RIGHT_HIP and s[RIGHT_HIP] >= thr:
        vals.append(k[RIGHT_HIP])
    if vals:
        return np.mean(vals, axis=0)
    return bbox_center(bbox)


def convert_rtmw3d_to_root_relative(kps3_raw: np.ndarray,
                                     scores: np.ndarray,
                                     model_h: float = 384.0,
                                     z_range: float = Z_RANGE,
                                     score_thr: float = 0.05) -> np.ndarray:
    """
    Convert RTMW3D raw output into root-relative coordinates.

    x/y: model input pixel coordinates -> common scale based on z_range.
    z  : root-relative model depth value.

    This is a root-relative pose, NOT a calibrated camera-world coordinate.
    """
    k = np.asarray(kps3_raw, dtype=np.float64).reshape(-1, 3)
    root = pelvis_3d(k, scores, thr=score_thr)
    scale = float(z_range / (model_h / 2.0))
    out = np.full_like(k, np.nan, dtype=np.float64)
    if not np.all(np.isfinite(root)):
        return out
    out[:, 0] = (k[:, 0] - root[0]) * scale
    out[:, 1] = (k[:, 1] - root[1]) * scale
    out[:, 2] = k[:, 2] - root[2]
    return out


def parse_detection_box(raw_box: np.ndarray) -> tuple[np.ndarray, float]:
    b = np.asarray(raw_box, dtype=np.float64).reshape(-1)
    if b.size < 4:
        raise ValueError(f"Invalid detector box: shape={b.shape}")
    xyxy = b[:4].copy()
    score = float(b[4]) if b.size >= 5 else 1.0
    if not np.isfinite(score):
        score = 0.0
    return xyxy, score


# ============================================================================
# Data structures
# ============================================================================

@dataclass
class Detection:
    bbox: np.ndarray
    det_score: float
    kps2d: np.ndarray
    scores: np.ndarray
    kps3d_raw_model: np.ndarray
    kps3d_root: np.ndarray
    pelvis2d: np.ndarray
    pelvis3d_root: np.ndarray
    appearance: np.ndarray
    bones: np.ndarray
    angles: np.ndarray
    pose_shape: np.ndarray
    frame_idx: int
    timestamp: float

    @property
    def mean_pose_conf(self) -> float:
        return safe_mean(self.scores, 0.0)

    @property
    def body_conf(self) -> float:
        s = self.scores[:17]
        if s.size == 0:
            return 0.0
        return safe_mean(s, 0.0)


@dataclass
class Track:
    track_id: int
    initialized: bool = False
    last_detection_frame: int = -1
    last_detection_time: float = -1.0
    last_detection: Optional[Detection] = None
    previous_detection: Optional[Detection] = None
    appearance_proto: Optional[np.ndarray] = None
    bones_proto: Optional[np.ndarray] = None
    pose_proto: Optional[np.ndarray] = None
    angle_proto: Optional[np.ndarray] = None
    velocity_px_s: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    missing_frames: int = 0
    total_observations: int = 0
    ambiguous_frames: int = 0
    last_cost: float = float("nan")

    def predict_pelvis(self, timestamp: float) -> Optional[np.ndarray]:
        if self.last_detection is None:
            return None
        dt = max(0.0, float(timestamp - self.last_detection.timestamp))
        if dt > 2.0:
            dt = 2.0
        return self.last_detection.pelvis2d + self.velocity_px_s * dt

    def update(self, det: Detection, timestamp: float, ema: float = 0.10) -> None:
        if self.last_detection is not None:
            dt = max(1e-6, timestamp - self.last_detection.timestamp)
            raw_v = (det.pelvis2d - self.last_detection.pelvis2d) / dt
            # Robust clipped velocity. Avoid one bad pose producing huge future jumps.
            speed = float(np.linalg.norm(raw_v))
            if np.isfinite(speed) and speed > 1e-6:
                max_speed = 4000.0
                if speed > max_speed:
                    raw_v *= max_speed / speed
                self.velocity_px_s = 0.70 * self.velocity_px_s + 0.30 * raw_v

        self.previous_detection = self.last_detection
        self.last_detection = det
        self.last_detection_frame = det.frame_idx
        self.last_detection_time = timestamp
        self.missing_frames = 0
        self.total_observations += 1
        self.last_cost = np.nan

        if self.appearance_proto is None:
            self.appearance_proto = det.appearance.copy()
            self.bones_proto = det.bones.copy()
            self.pose_proto = det.pose_shape.copy()
            self.angle_proto = det.angles.copy()
            return

        a = float(ema)
        self.appearance_proto = (1.0 - a) * self.appearance_proto + a * det.appearance
        self.bones_proto = ema_update(self.bones_proto, det.bones, a)
        self.pose_proto = ema_update(self.pose_proto, det.pose_shape, a)
        self.angle_proto = ema_update(self.angle_proto, det.angles, a)


def ema_update(old: np.ndarray, new: np.ndarray, alpha: float) -> np.ndarray:
    old = np.asarray(old, dtype=np.float64).copy()
    new = np.asarray(new, dtype=np.float64)
    m = np.isfinite(old) & np.isfinite(new)
    old[m] = (1.0 - alpha) * old[m] + alpha * new[m]
    m2 = ~np.isfinite(old) & np.isfinite(new)
    old[m2] = new[m2]
    return old


# ============================================================================
# Identity / assignment cost
# ============================================================================

@dataclass
class MatchConfig:
    # Larger = more conservative about changing a person's identity trajectory.
    w_motion: float = 0.43
    w_appearance: float = 0.22
    w_shape: float = 0.20
    w_iou: float = 0.10
    w_pose: float = 0.05

    # Ambiguity handling.
    ambiguity_margin: float = 0.08
    very_bad_cost: float = 3.0

    # Detection gating.  Do NOT make these strict enough to drop low-confidence poses.
    max_motion_norm: float = 0.60
    max_cost: float = 2.5

    # Very long gaps should not pretend that image-space constant-velocity is exact.
    max_prediction_seconds: float = 2.0


def motion_cost(track: Track, det: Detection, frame_diag: float, timestamp: float, cfg: MatchConfig) -> float:
    pred = track.predict_pelvis(timestamp)
    if pred is None:
        return 0.5
    d = float(np.linalg.norm(det.pelvis2d - pred)) / max(frame_diag, 1.0)
    # Smooth saturation: close motion is cheap; large jumps remain possible for recovery.
    return float(min(d / 0.12, 2.5))


def appearance_cost(track: Track, det: Detection) -> float:
    if track.appearance_proto is None:
        return 0.5
    return float(np.clip(1.0 - cosine_similarity(track.appearance_proto, det.appearance), 0.0, 2.0))


def shape_cost(track: Track, det: Detection) -> float:
    if track.bones_proto is None or track.pose_proto is None:
        return 0.5
    c_bone = finite_median_ratio(det.bones, track.bones_proto)
    if not np.isfinite(c_bone):
        c_bone = 0.5
    pose_d = joint_distance(det.pose_shape, track.pose_proto)
    if not np.isfinite(pose_d):
        pose_d = 0.5
    # Body shape is more identity-stable than instantaneous pose.
    return float(min(c_bone / 0.15, 2.0)) * 0.7 + float(min(pose_d / 0.35, 2.0)) * 0.3


def pose_cost(track: Track, det: Detection) -> float:
    if track.angle_proto is None:
        return 0.5
    d = angle_diff_deg(det.angles, track.angle_proto)
    return float(min(d / 45.0, 2.0))


def total_cost(track: Track,
               det: Detection,
               frame_shape: tuple[int, int],
               timestamp: float,
               cfg: MatchConfig) -> float:
    h, w = frame_shape
    frame_diag = float(np.hypot(w, h))
    c_motion = motion_cost(track, det, frame_diag, timestamp, cfg)
    c_app = appearance_cost(track, det)
    c_shape = shape_cost(track, det)
    c_iou = 1.0 - iou_xyxy(
        track.last_detection.bbox if track.last_detection else None,
        det.bbox,
    )
    c_pose = pose_cost(track, det)
    total = (
        cfg.w_motion * c_motion
        + cfg.w_appearance * c_app
        + cfg.w_shape * c_shape
        + cfg.w_iou * c_iou
        + cfg.w_pose * c_pose
    )
    return float(total)


def choose_two_detections(dets: list[Detection],
                          tracks: dict[int, Track],
                          frame_shape: tuple[int, int],
                          timestamp: float,
                          cfg: MatchConfig) -> tuple[list[int], dict[int, int], float, bool, dict[int, float]]:
    """Same exhaustive assignment logic, with per-frame cost memoization."""
    initialized = [t for t in (1, 2) if tracks[t].initialized]
    selected_costs: dict[int, float] = {}

    if not initialized:
        if len(dets) >= 2:
            idx = sorted(range(len(dets)), key=lambda i: float(dets[i].pelvis2d[0]))[:2]
            idx = sorted(idx, key=lambda i: float(dets[i].pelvis2d[0]))
            selected_costs[1] = 0.0
            selected_costs[2] = 0.0
            return idx, {idx[0]: 1, idx[1]: 2}, 0.0, False, selected_costs
        if len(dets) == 1:
            selected_costs[1] = 0.0
            return [0], {0: 1}, 0.0, False, selected_costs
        return [], {}, 0.0, False, selected_costs

    if len(dets) == 0:
        return [], {}, 0.0, False, selected_costs

    # Compute each track/detection cost exactly once per frame. The original code
    # repeatedly recalculated these values for every candidate pair.
    cost_cache: dict[int, dict[int, float]] = {1: {}, 2: {}}
    for tid in (1, 2):
        tr = tracks[tid]
        for di, det in enumerate(dets):
            cost_cache[tid][di] = total_cost(tr, det, frame_shape, timestamp, cfg)

    pairs: list[tuple[int, int]] = []
    if len(dets) == 1:
        pairs = [(0, -1)]
    else:
        for i in range(len(dets)):
            for j in range(i + 1, len(dets)):
                pairs.append((i, j))

    candidates: list[tuple[float, tuple[int, int], dict[int, int], bool]] = []
    for a, b in pairs:
        if b < 0:
            c1 = cost_cache[1][a]
            c2 = cost_cache[2][a]
            if c1 <= c2:
                tid, c, second = 1, c1, c2
            else:
                tid, c, second = 2, c2, c1
            ambiguous = abs(second - c) < cfg.ambiguity_margin
            candidates.append((c, (a, -1), {a: tid}, ambiguous))
            continue

        c11 = cost_cache[1][a]
        c12 = cost_cache[1][b]
        c21 = cost_cache[2][a]
        c22 = cost_cache[2][b]
        candidates.append((c11 + c22, (a, b), {a: 1, b: 2}, False))
        candidates.append((c12 + c21, (a, b), {a: 2, b: 1}, False))

    candidates.sort(key=lambda x: x[0])
    best = candidates[0]
    ambiguous = best[3]
    if len(candidates) >= 2:
        margin = candidates[1][0] - candidates[0][0]
        if margin < cfg.ambiguity_margin:
            ambiguous = True
    if best[0] > cfg.very_bad_cost:
        ambiguous = True

    mapping = best[2]
    for di, tid in mapping.items():
        selected_costs[int(tid)] = float(cost_cache[int(tid)][int(di)])
    selected = list(best[1][0:2]) if best[1][1] >= 0 else [best[1][0]]
    return selected, mapping, float(best[0]), ambiguous, selected_costs

@dataclass
class IdentityPrototype:
    appearance: Optional[np.ndarray] = None
    bones: Optional[np.ndarray] = None
    angles: Optional[np.ndarray] = None
    pose_shape: Optional[np.ndarray] = None
    mean_bbox_area: float = float("nan")
    median_speed: float = float("nan")
    median_body_speed: float = float("nan")
    mean_velocity: Optional[np.ndarray] = None


def _robust_median_vector(vectors: list[np.ndarray], dim: int) -> Optional[np.ndarray]:
    """Element-wise median while ignoring non-finite values."""
    if not vectors:
        return None
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != dim:
        return None
    out = np.full(dim, np.nan, dtype=np.float64)
    for j in range(dim):
        col = arr[:, j]
        finite = col[np.isfinite(col)]
        if finite.size:
            out[j] = float(np.median(finite))
    return out


def _normalize_histogram(v: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if v is None:
        return None
    x = np.asarray(v, dtype=np.float64).copy()
    x[~np.isfinite(x)] = 0.0
    s = float(x.sum())
    if s > 0:
        x /= s
    return x


def _detection_body_speed(prev: Detection, curr: Detection, fps: float) -> Optional[float]:
    """Mean body-joint speed normalized by image-independent pose geometry."""
    dt = float(curr.timestamp - prev.timestamp)
    if not np.isfinite(dt) or dt <= 0:
        dt = 1.0 / max(fps, 1e-6)
    a = np.asarray(prev.kps2d[:17], dtype=np.float64)
    b = np.asarray(curr.kps2d[:17], dtype=np.float64)
    s = np.asarray(prev.scores[:17], dtype=np.float64)
    t = np.asarray(curr.scores[:17], dtype=np.float64)
    valid = (
        np.isfinite(a).all(axis=1)
        & np.isfinite(b).all(axis=1)
        & (s >= 0.05)
        & (t >= 0.05)
    )
    if not np.any(valid):
        return None
    disp = np.linalg.norm(b[valid] - a[valid], axis=1)
    scale = max(bbox_diag(curr.bbox), bbox_diag(prev.bbox), 1.0)
    return float(np.median(disp) / scale / dt)


def _motion_features(
    dets: list[Detection],
    start: int,
    end: int,
    fps: float,
    frame_diag: float,
) -> dict[str, Any]:
    """Summarize position, velocity, acceleration, and body motion over a window."""
    seq = [d for d in dets[max(0, start): min(len(dets), end + 1)] if d is not None]
    if len(seq) < 2:
        return {
            "median_speed": 0.0,
            "mean_speed": 0.0,
            "median_body_speed": 0.0,
            "median_acceleration": 0.0,
            "velocity": np.zeros(2, dtype=np.float64),
            "direction_confidence": 0.0,
            "stationary": True,
            "moving": False,
            "n": len(seq),
        }

    pos = np.asarray([d.pelvis2d for d in seq], dtype=np.float64)
    ts = np.asarray([d.timestamp for d in seq], dtype=np.float64)
    velocities: list[np.ndarray] = []
    speeds: list[float] = []
    body_speeds: list[float] = []

    for i in range(1, len(seq)):
        dt = max(float(ts[i] - ts[i - 1]), 1.0 / max(fps, 1e-6))
        v = (pos[i] - pos[i - 1]) / dt
        if not np.isfinite(v).all():
            continue
        velocities.append(v)
        speeds.append(float(np.linalg.norm(v)) / max(frame_diag, 1.0))
        bs = _detection_body_speed(seq[i - 1], seq[i], fps)
        if bs is not None and np.isfinite(bs):
            body_speeds.append(bs)

    accelerations: list[float] = []
    if len(velocities) >= 2:
        for i in range(1, len(velocities)):
            dt = max(float(ts[i + 1] - ts[i]), 1.0 / max(fps, 1e-6))
            a = (velocities[i] - velocities[i - 1]) / dt
            if np.isfinite(a).all():
                accelerations.append(float(np.linalg.norm(a)) / max(frame_diag, 1.0))

    vmed = np.median(np.asarray(velocities), axis=0) if velocities else np.zeros(2)
    speed_arr = np.asarray(speeds, dtype=np.float64)
    body_arr = np.asarray(body_speeds, dtype=np.float64)
    accel_arr = np.asarray(accelerations, dtype=np.float64)

    median_speed = float(np.median(speed_arr)) if speed_arr.size else 0.0
    mean_speed = float(np.mean(speed_arr)) if speed_arr.size else 0.0
    median_body = float(np.median(body_arr)) if body_arr.size else 0.0
    median_acc = float(np.median(accel_arr)) if accel_arr.size else 0.0

    vnorm = float(np.linalg.norm(vmed))
    direction_conf = float(np.clip(vnorm / max(median_speed, 1e-8), 0.0, 1.0)) if median_speed > 0 else 0.0
    stationary = median_speed < STATIONARY_SPEED_DIAG_PER_SEC
    moving = median_speed >= MOVING_SPEED_DIAG_PER_SEC

    return {
        "median_speed": median_speed,
        "mean_speed": mean_speed,
        "median_body_speed": median_body,
        "median_acceleration": median_acc,
        "velocity": vmed.astype(np.float64),
        "direction_confidence": direction_conf,
        "stationary": bool(stationary),
        "moving": bool(moving),
        "n": len(seq),
    }


def _prototype_from_detections(
    dets: list[Detection],
    fps: float = 30.0,
    frame_diag: float = 1.0,
) -> IdentityPrototype:
    if not dets:
        return IdentityPrototype()
    app = _normalize_histogram(
        _robust_median_vector([d.appearance for d in dets], len(dets[0].appearance))
    )
    bones = _robust_median_vector([d.bones for d in dets], len(dets[0].bones))
    angles = _robust_median_vector([d.angles for d in dets], len(dets[0].angles))
    pose_vectors = [d.pose_shape.reshape(-1) for d in dets]
    pose_shape = _robust_median_vector(pose_vectors, pose_vectors[0].size)
    areas = np.asarray([bbox_area(d.bbox) for d in dets], dtype=np.float64)
    areas = areas[np.isfinite(areas) & (areas > 0)]
    mean_area = float(np.median(areas)) if areas.size else float("nan")

    # Kinematic features are computed over the supplied ordered detections.
    # They are intentionally descriptive rather than identity labels.
    tmp = _motion_features(dets, 0, len(dets) - 1, fps, frame_diag)
    return IdentityPrototype(
        appearance=app,
        bones=bones,
        angles=angles,
        pose_shape=pose_shape,
        mean_bbox_area=mean_area,
        median_speed=float(tmp["median_speed"]),
        median_body_speed=float(tmp["median_body_speed"]),
        mean_velocity=np.asarray(tmp["velocity"], dtype=np.float64),
    )


def _find_identity_anchor(
    per_track_dets: dict[int, list[Optional[Detection]]],
    width: int,
    height: int,
    min_sep_norm: float = 0.16,
    max_iou: float = 0.35,
) -> int:
    """First clearly separated frame with both persistent tracks observed."""
    d = float(np.hypot(width, height))
    n = min(len(per_track_dets[1]), len(per_track_dets[2]))
    for f in range(n):
        a = per_track_dets[1][f]
        b = per_track_dets[2][f]
        if a is None or b is None:
            continue
        sep = float(np.linalg.norm(a.pelvis2d - b.pelvis2d)) / max(d, 1.0)
        if sep >= min_sep_norm and iou_xyxy(a.bbox, b.bbox) <= max_iou:
            return f
    for f in range(n):
        if per_track_dets[1][f] is not None and per_track_dets[2][f] is not None:
            return f
    return 0


def _build_initial_identity_prototypes(
    per_track_dets: dict[int, list[Optional[Detection]]],
    per_track_ambiguous: dict[int, list[bool]],
    width: int,
    height: int,
    fps: float,
    seed_frames: int = 60,
) -> tuple[dict[int, IdentityPrototype], int]:
    """Build conservative initial identity profiles from clearly separated frames."""
    anchor = _find_identity_anchor(per_track_dets, width, height)
    n = min(len(per_track_dets[1]), len(per_track_dets[2]))
    d = float(np.hypot(width, height))
    samples: dict[int, list[Detection]] = {1: [], 2: []}

    for f in range(anchor, min(n, anchor + seed_frames)):
        a = per_track_dets[1][f]
        b = per_track_dets[2][f]
        if a is None or b is None:
            continue
        sep = float(np.linalg.norm(a.pelvis2d - b.pelvis2d)) / max(d, 1.0)
        overlap = iou_xyxy(a.bbox, b.bbox)
        amb = bool(per_track_ambiguous[1][f] or per_track_ambiguous[2][f])
        if amb or sep < 0.12 or overlap > 0.45:
            continue
        samples[1].append(a)
        samples[2].append(b)
        if min(len(samples[1]), len(samples[2])) >= 25:
            break

    if not samples[1]:
        for tid in (1, 2):
            det = per_track_dets[tid][anchor]
            if det is not None:
                samples[tid].append(det)

    return {
        tid: _prototype_from_detections(samples[tid], fps, d) for tid in (1, 2)
    }, anchor


def _identity_profile_cost(det: Optional[Detection], proto: IdentityPrototype) -> float:
    """Identity compatibility using appearance/body morphology/pose/motion mode."""
    if det is None:
        return 0.30
    terms: list[float] = []
    weights: list[float] = []

    if proto.appearance is not None:
        terms.append(float(np.clip(1.0 - cosine_similarity(proto.appearance, det.appearance), 0.0, 2.0)))
        weights.append(0.34)
    if proto.bones is not None:
        cb = finite_median_ratio(det.bones, proto.bones)
        if np.isfinite(cb):
            terms.append(float(min(cb / 0.20, 2.5)))
            weights.append(0.22)
    if proto.pose_shape is not None:
        d = joint_distance(det.pose_shape.reshape(-1, 1), proto.pose_shape.reshape(-1, 1))
        if np.isfinite(d):
            terms.append(float(min(d / 0.40, 2.5)))
            weights.append(0.18)
    if np.isfinite(proto.mean_bbox_area) and proto.mean_bbox_area > 0:
        area = bbox_area(det.bbox)
        if area > 0:
            terms.append(float(min(abs(math.log(max(area, 1.0) / proto.mean_bbox_area)) / 1.25, 2.0)))
            weights.append(0.10)

    if not terms:
        return 0.5
    w = np.asarray(weights, dtype=np.float64)
    t = np.asarray(terms, dtype=np.float64)
    return float(np.sum(w * t) / max(float(np.sum(w)), 1e-9))


def _appearance_window_cost(seq: list[Optional[Detection]], proto: IdentityPrototype, start: int, end: int) -> float:
    vals = []
    for f in range(max(0, start), min(len(seq), end + 1)):
        d = seq[f]
        if d is not None:
            vals.append(float(np.clip(1.0 - cosine_similarity(proto.appearance, d.appearance), 0.0, 2.0)))
    return float(np.median(vals)) if vals else 0.5


def _shape_window_cost(seq: list[Optional[Detection]], proto: IdentityPrototype, start: int, end: int) -> float:
    vals = []
    for f in range(max(0, start), min(len(seq), end + 1)):
        d = seq[f]
        if d is None:
            continue
        if proto.bones is not None:
            c = finite_median_ratio(d.bones, proto.bones)
            if np.isfinite(c):
                vals.append(min(c / 0.20, 2.5))
    return float(np.median(vals)) if vals else 0.5


def _pose_window_cost(seq: list[Optional[Detection]], proto: IdentityPrototype, start: int, end: int) -> float:
    vals = []
    for f in range(max(0, start), min(len(seq), end + 1)):
        d = seq[f]
        if d is None or proto.pose_shape is None:
            continue
        c = joint_distance(d.pose_shape.reshape(-1, 1), proto.pose_shape.reshape(-1, 1))
        if np.isfinite(c):
            vals.append(min(c / 0.40, 2.5))
    return float(np.median(vals)) if vals else 0.5


def _fit_future_model(
    dets: list[Optional[Detection]],
    start: int,
    end: int,
    frame_diag: float,
    max_fit_frames: int,
) -> Optional[dict[str, Any]]:
    """Fit a bounded constant-acceleration trajectory from a stable pre-event window."""
    items = [d for d in dets[max(0, start): min(len(dets), end + 1)] if d is not None]
    if len(items) < 3:
        return None
    items = items[-max_fit_frames:]
    t0 = float(items[-1].timestamp)
    times = np.asarray([float(d.timestamp - t0) for d in items], dtype=np.float64)
    xy = np.asarray([d.pelvis2d for d in items], dtype=np.float64)
    finite = np.isfinite(times) & np.isfinite(xy).all(axis=1)
    times = times[finite]
    xy = xy[finite]
    if len(times) < 3:
        return None

    degree = 2 if len(times) >= 6 else 1
    coeffs = []
    for dim in range(2):
        try:
            c = np.polyfit(times, xy[:, dim], degree)
            coeffs.append(c)
        except Exception:
            return None
    coeffs = np.asarray(coeffs, dtype=np.float64)

    # Bounded acceleration for stability.
    if degree == 2:
        accel = 2.0 * coeffs[:, 0]
        anorm = float(np.linalg.norm(accel))
        if np.isfinite(anorm) and anorm > FUTURE_MAX_ACCEL_PX_S2:
            accel *= FUTURE_MAX_ACCEL_PX_S2 / anorm
            # Re-anchor the quadratic to preserve position and approximate final velocity.
            v_end = 2.0 * coeffs[:, 0] * times[-1] + coeffs[:, 1]
            a_new = accel
            coeffs[:, 0] = 0.5 * a_new
            coeffs[:, 1] = v_end - a_new * times[-1]
            coeffs[:, 2] = xy[-1] - coeffs[:, 0] * times[-1] ** 2 - coeffs[:, 1] * times[-1]

    return {
        "t0": t0,
        "coeffs": coeffs,
        "last_position": xy[-1].copy(),
        "last_velocity": (coeffs[:, 1] if degree == 1 else (2.0 * coeffs[:, 0] * times[-1] + coeffs[:, 1])).copy(),
        "degree": degree,
        "frame_diag": frame_diag,
    }


def _predict_future(model: Optional[dict[str, Any]], timestamp: float) -> Optional[np.ndarray]:
    if model is None:
        return None
    dt = float(timestamp - model["t0"])
    c = np.asarray(model["coeffs"], dtype=np.float64)
    if c.shape[1] == 2:
        p = c[:, 0] * dt + c[:, 1]
    else:
        p = c[:, 0] * dt * dt + c[:, 1] * dt + c[:, 2]
    return p


def _future_position_cost(
    model: Optional[dict[str, Any]],
    seq: list[Optional[Detection]],
    start: int,
    end: int,
    frame_diag: float,
) -> float:
    if model is None:
        return 1.0
    vals: list[float] = []
    for f in range(max(0, start), min(len(seq), end + 1)):
        d = seq[f]
        if d is None:
            continue
        pred = _predict_future(model, d.timestamp)
        if pred is None:
            continue
        dist = float(np.linalg.norm(d.pelvis2d - pred)) / max(frame_diag, 1.0)
        # Limit influence of wild long-horizon extrapolation.
        vals.append(min(dist / 0.18, 3.0))
    return float(np.median(vals)) if vals else 1.0


def _reverse_position_cost(
    candidate_seq: list[Optional[Detection]],
    start: int,
    end: int,
    target_seq: list[Optional[Detection]],
    target_start: int,
    target_end: int,
    frame_diag: float,
    max_fit_frames: int,
) -> float:
    """Fit the post-event candidate and predict backwards into the pre-event tail."""
    model = _fit_future_model(
        candidate_seq,
        start,
        end,
        frame_diag,
        max_fit_frames=max_fit_frames,
    )
    if model is None:
        return 1.0
    # `_fit_future_model` is anchored at first/last candidate in the provided
    # window.  Reverse validation is done against the candidate model by using
    # negative time relative to its t0. This is a causal reverse consistency check,
    # not an assumption that people literally move backwards.
    vals = []
    seq = target_seq[max(0, target_start): min(len(target_seq), target_end + 1)]
    for d in seq[-max_fit_frames:]:
        if d is None:
            continue
        pred = _predict_future(model, d.timestamp)
        if pred is None:
            continue
        dist = float(np.linalg.norm(d.pelvis2d - pred)) / max(frame_diag, 1.0)
        vals.append(min(dist / 0.18, 3.0))
    return float(np.median(vals)) if vals else 1.0


def _motion_signature_cost(
    pre_dets: list[Optional[Detection]],
    pre_start: int,
    pre_end: int,
    post_dets: list[Optional[Detection]],
    post_start: int,
    post_end: int,
    fps: float,
    frame_diag: float,
) -> float:
    pre = _motion_features(pre_dets, pre_start, pre_end, fps, frame_diag)
    post = _motion_features(post_dets, post_start, post_end, fps, frame_diag)

    eps = 1e-4
    speed_cost = min(abs(math.log((post["median_speed"] + eps) / (pre["median_speed"] + eps))), 3.0) / 3.0
    body_cost = min(abs(math.log((post["median_body_speed"] + eps) / (pre["median_body_speed"] + eps))), 3.0) / 3.0

    pv = np.asarray(pre["velocity"], dtype=np.float64)
    qv = np.asarray(post["velocity"], dtype=np.float64)
    pn = float(np.linalg.norm(pv))
    qn = float(np.linalg.norm(qv))
    if pn > 1e-8 and qn > 1e-8:
        dir_cost = float(np.clip(1.0 - np.dot(pv, qv) / (pn * qn), 0.0, 2.0)) / 2.0
    else:
        dir_cost = 0.0 if (pn < 1e-8 and qn < 1e-8) else 0.5

    # Stationary/moving mode is intentionally explicit. This is especially useful
    # when one person is seated and the other walks through the overlap.
    mode_cost = 0.0
    if pre["stationary"] != post["stationary"]:
        mode_cost += 0.75
    if pre["moving"] != post["moving"]:
        mode_cost += 0.50

    return float(
        0.35 * speed_cost
        + 0.20 * body_cost
        + 0.15 * dir_cost
        + 0.30 * min(mode_cost, 1.0)
    )


def _pair_overlap_level(a: Optional[Detection], b: Optional[Detection], frame_diag: float) -> float:
    """0..1 high when the two current observations overlap strongly."""
    if a is None or b is None:
        return 0.0
    iou = iou_xyxy(a.bbox, b.bbox)
    dist = float(np.linalg.norm(a.pelvis2d - b.pelvis2d)) / max(frame_diag, 1.0)
    dist_score = float(np.clip(1.0 - dist / 0.12, 0.0, 1.0))
    iou_score = float(np.clip(iou / 0.75, 0.0, 1.0))
    return 0.55 * iou_score + 0.45 * dist_score


def _detect_occlusion_events(
    per_track_dets: dict[int, list[Optional[Detection]]],
    per_track_ambiguous: dict[int, list[bool]],
    width: int,
    height: int,
    fps: float,
) -> list[dict[str, int]]:
    """Detect contiguous overlap/ambiguity events and expand them into context windows."""
    n = min(len(per_track_dets[1]), len(per_track_dets[2]))
    if n == 0:
        return []
    diag = float(np.hypot(width, height))
    high = np.zeros(n, dtype=bool)

    for f in range(n):
        a = per_track_dets[1][f]
        b = per_track_dets[2][f]
        if a is not None and b is not None:
            iou = iou_xyxy(a.bbox, b.bbox)
            dist = float(np.linalg.norm(a.pelvis2d - b.pelvis2d)) / max(diag, 1.0)
            level = _pair_overlap_level(a, b, diag)
            high[f] = (
                level >= OCCLUSION_LEVEL_START
                or iou >= OCCLUSION_IOU_START
                or dist <= OCCLUSION_PELVIS_DIST_START
            )
        if per_track_ambiguous[1][f] or per_track_ambiguous[2][f]:
            # Ambiguity alone is enough to enlarge a nearby event, but we do not
            # create isolated events from one arbitrary ambiguous frame.
            high[f] = high[f] or (f > 0 and f + 1 < n and (high[f - 1] or high[f + 1]))

    # Merge small gaps so one physical crossing becomes one event.
    idx = np.flatnonzero(high)
    if idx.size == 0:
        return []

    runs: list[list[int]] = []
    current = [int(idx[0])]
    for value in idx[1:]:
        value = int(value)
        if value - current[-1] <= OCCLUSION_MERGE_GAP_FRAMES + 1:
            current.append(value)
        else:
            runs.append(current)
            current = [value]
    runs.append(current)

    pre_frames = max(1, int(round(IDENTITY_PRE_CONTEXT_SEC * fps)))
    post_frames = max(1, int(round(IDENTITY_POST_CONTEXT_SEC * fps)))

    events: list[dict[str, int]] = []
    for run in runs:
        if len(run) < OCCLUSION_MIN_FRAMES:
            continue
        start = int(run[0])
        end = int(run[-1])
        pre_start = max(0, start - pre_frames)
        pre_end = max(pre_start, start - 1)
        post_start = min(n - 1, end + 1)
        post_end = min(n - 1, end + post_frames)
        events.append({
            "start": start,
            "end": end,
            "pre_start": pre_start,
            "pre_end": pre_end,
            "post_start": post_start,
            "post_end": post_end,
        })
    return events


def _identity_transition_score_at_frame(
    per_track_dets: dict[int, list[Optional[Detection]]],
    prototypes: dict[int, IdentityPrototype],
    frame: int,
) -> float:
    """Positive => swapping the two current tracks better matches identity prototypes."""
    d1 = per_track_dets[1][frame]
    d2 = per_track_dets[2][frame]
    normal = _identity_profile_cost(d1, prototypes[1]) + _identity_profile_cost(d2, prototypes[2])
    swap = _identity_profile_cost(d2, prototypes[1]) + _identity_profile_cost(d1, prototypes[2])
    return float(normal - swap)


def _find_identity_transition_frame(
    per_track_dets: dict[int, list[Optional[Detection]]],
    prototypes: dict[int, IdentityPrototype],
    start: int,
    end: int,
    post_end: int,
    threshold: float = 0.025,
    persistence_frames: int = 5,
) -> Optional[int]:
    """Find the likely frame where the online IDs actually crossed.

    The physical occlusion may begin well before the online tracker switches. We
    therefore do NOT blindly swap from the beginning of the overlap event. A
    persistent positive normal-vs-swap profile delta is used to estimate the
    actual identity transition, with a short persistence requirement to reject
    one-frame appearance noise.
    """
    n = len(per_track_dets[1])
    lo = max(0, int(start))
    hi = min(n - 1, int(post_end))
    if hi < lo:
        return None

    scores = np.full(hi - lo + 1, np.nan, dtype=np.float64)
    for i, f in enumerate(range(lo, hi + 1)):
        if per_track_dets[1][f] is None and per_track_dets[2][f] is None:
            continue
        scores[i] = _identity_transition_score_at_frame(per_track_dets, prototypes, f)

    # Smooth the profile over a short temporal neighborhood.
    if len(scores) >= 5:
        smooth = scores.copy()
        for i in range(len(scores)):
            a = max(0, i - 2)
            b = min(len(scores), i + 3)
            finite = scores[a:b][np.isfinite(scores[a:b])]
            smooth[i] = float(np.mean(finite)) if finite.size else np.nan
    else:
        smooth = scores

    # We prefer the first persistent positive region, not a transient peak.
    run = 0
    for i, value in enumerate(smooth):
        if np.isfinite(value) and value > threshold:
            run += 1
            if run >= persistence_frames:
                candidate = lo + i - persistence_frames + 1
                # Do not move the identity boundary before the physical overlap event.
                return max(candidate, int(start))
        else:
            run = 0
    return None


def _event_assignment_cost(
    identity_proto: IdentityPrototype,
    pre_seq: list[Optional[Detection]],
    pre_start: int,
    pre_end: int,
    candidate_seq: list[Optional[Detection]],
    post_start: int,
    post_end: int,
    reverse_target_seq: list[Optional[Detection]],
    reverse_target_start: int,
    reverse_target_end: int,
    fps: float,
    frame_diag: float,
) -> dict[str, float]:
    """Score one identity -> post-event tracklet assignment."""
    max_fit = max(6, int(round(IDENTITY_FIT_SEC * fps)))
    pre_model = _fit_future_model(pre_seq, pre_start, pre_end, frame_diag, max_fit)

    future = _future_position_cost(pre_model, candidate_seq, post_start, post_end, frame_diag)
    reverse = _reverse_position_cost(
        candidate_seq,
        post_start,
        min(post_end, post_start + max_fit - 1),
        reverse_target_seq,
        max(reverse_target_end - max_fit + 1, reverse_target_start),
        reverse_target_end,
        frame_diag,
        max_fit,
    )
    motion_state = _motion_signature_cost(
        pre_seq,
        pre_start,
        pre_end,
        candidate_seq,
        post_start,
        post_end,
        fps,
        frame_diag,
    )

    # Appearance/body/pose are evaluated over the whole post context, not a
    # single frame. Median aggregation suppresses momentary occlusion artifacts.
    proto_cost = _identity_profile_cost(
        next((candidate_seq[f] for f in range(post_start, min(post_end + 1, len(candidate_seq))) if candidate_seq[f] is not None), None),
        identity_proto,
    )
    app = _appearance_window_cost(candidate_seq, identity_proto, post_start, post_end)
    shape = _shape_window_cost(candidate_seq, identity_proto, post_start, post_end)
    pose = _pose_window_cost(candidate_seq, identity_proto, post_start, post_end)
    appearance = 0.75 * app + 0.25 * proto_cost

    total = (
        W_FUTURE_POSITION * future
        + W_REVERSE_POSITION * reverse
        + W_MOTION_STATE * motion_state
        + W_APPEARANCE_EVENT * appearance
        + W_SHAPE_EVENT * shape
        + W_POSE_EVENT * pose
    )
    return {
        "total": float(total),
        "future_position": float(future),
        "reverse_position": float(reverse),
        "motion_state": float(motion_state),
        "appearance": float(appearance),
        "shape": float(shape),
        "pose": float(pose),
    }


def _swap_from(start: int,
               per_track_dets: dict[int, list[Optional[Detection]]],
               per_track_cost: dict[int, list[float]],
               per_track_ambiguous: dict[int, list[bool]],
               n: int) -> None:
    """Persist an identity toggle from an event boundary onward."""
    for f in range(max(0, start), n):
        per_track_dets[1][f], per_track_dets[2][f] = per_track_dets[2][f], per_track_dets[1][f]
        per_track_cost[1][f], per_track_cost[2][f] = per_track_cost[2][f], per_track_cost[1][f]
        per_track_ambiguous[1][f], per_track_ambiguous[2][f] = per_track_ambiguous[2][f], per_track_ambiguous[1][f]


def _window_detections(seq: list[Optional[Detection]], start: int, end: int) -> list[Detection]:
    return [d for d in seq[max(0, start): min(len(seq), end + 1)] if d is not None]


def stabilize_identity_offline(
    per_track_dets: dict[int, list[Optional[Detection]]],
    per_track_cost: dict[int, list[float]],
    per_track_ambiguous: dict[int, list[bool]],
    width: int,
    height: int,
    fps: float,
    max_iterations: int = 3,
) -> dict[str, object]:
    """Occlusion-aware event-level identity association.

    Unlike the previous frame-level Viterbi smoother, this version treats a
    crossing/occlusion as one identity-assignment event.  Each event is solved
    using:
      * pre-occlusion trajectory fit,
      * forward prediction into the future post-occlusion window,
      * reverse consistency from post-occlusion back to the pre-window,
      * velocity/acceleration/activity state,
      * appearance over a window,
      * body geometry and pose shape,
      * a one-time event-level swap penalty.

    Once an event is solved, the chosen identity mapping is locked for all later
    frames until another genuine occlusion event.  This is especially useful for
    a seated person crossing paths with a moving person: their future motion
    signatures remain very different even when the silhouettes overlap.
    """
    n = min(len(per_track_dets[1]), len(per_track_dets[2]))
    parity = np.zeros(n, dtype=np.uint8)
    margins = np.full(n, np.nan, dtype=np.float64)
    event_records: list[dict[str, Any]] = []
    if n == 0:
        return {
            "anchor_frame": 0,
            "iterations": 0,
            "correction_parity": parity,
            "state_margins": margins,
            "swap_frames": [],
            "swap_events": [],
            "events": [],
        }

    prototypes, anchor = _build_initial_identity_prototypes(
        per_track_dets, per_track_ambiguous, width, height, fps
    )

    # Event detection is recomputed after each pass because earlier identity
    # corrections alter the local tracklets used by later events.
    iterations_used = 0
    all_swap_events: list[int] = []

    for iteration in range(max(1, max_iterations)):
        iterations_used = iteration + 1
        events = _detect_occlusion_events(
            per_track_dets,
            per_track_ambiguous,
            width,
            height,
            fps,
        )
        if not events:
            break

        changed_this_pass = False
        last_processed_end = -1

        for event_id, event in enumerate(events):
            start = int(event["start"])
            end = int(event["end"])
            pre_start = int(event["pre_start"])
            pre_end = int(event["pre_end"])
            post_start = int(event["post_start"])
            post_end = int(event["post_end"])
            if start <= last_processed_end:
                continue
            last_processed_end = end

            # Use the current (already corrected) identity tracks immediately
            # before the event as the local identity prototypes.
            pre_samples = {
                1: _window_detections(per_track_dets[1], pre_start, pre_end),
                2: _window_detections(per_track_dets[2], pre_start, pre_end),
            }
            local_proto = {
                tid: _prototype_from_detections(
                    pre_samples[tid],
                    fps=fps,
                    frame_diag=float(np.hypot(width, height)),
                ) if pre_samples[tid] else prototypes[tid]
                for tid in (1, 2)
            }

            base1 = per_track_dets[1]
            base2 = per_track_dets[2]

            # Candidate NORMAL: current track1 -> ID1, current track2 -> ID2.
            c11 = _event_assignment_cost(
                local_proto[1], base1, pre_start, pre_end,
                base1, post_start, post_end,
                base1, pre_start, pre_end,
                fps, float(np.hypot(width, height)),
            )
            c22 = _event_assignment_cost(
                local_proto[2], base2, pre_start, pre_end,
                base2, post_start, post_end,
                base2, pre_start, pre_end,
                fps, float(np.hypot(width, height)),
            )
            normal_total = c11["total"] + c22["total"]

            # Candidate SWAP: current track2 -> ID1, current track1 -> ID2.
            # IMPORTANT: the prediction model must come from the identity's
            # pre-occlusion trajectory, while the candidate post-event track may
            # be the opposite base track. This is the core of future-prediction
            # based re-identification.
            s11 = _event_assignment_cost(
                local_proto[1], base1, pre_start, pre_end,
                base2, post_start, post_end,
                base1, pre_start, pre_end,
                fps, float(np.hypot(width, height)),
            )
            s22 = _event_assignment_cost(
                local_proto[2], base2, pre_start, pre_end,
                base1, post_start, post_end,
                base2, pre_start, pre_end,
                fps, float(np.hypot(width, height)),
            )
            swap_total = s11["total"] + s22["total"] + EVENT_SWAP_PENALTY

            # Do not allow an isolated weak event to flip an already-stable ID.
            raw_swap_total = swap_total - EVENT_SWAP_PENALTY
            margin = abs(normal_total - swap_total)
            evidence_margin = normal_total - raw_swap_total
            future_gain = (c11["future_position"] + c22["future_position"]) - (s11["future_position"] + s22["future_position"])
            motion_gain = (c11["motion_state"] + c22["motion_state"]) - (s11["motion_state"] + s22["motion_state"])
            min_evidence = len(_window_detections(base1, post_start, post_end)) >= 3 and len(_window_detections(base2, post_start, post_end)) >= 3

            # Two ways to accept a swap:
            # 1) the full event score is better, or
            # 2) the future trajectory + motion-state evidence is decisively
            #    better.  The second rule is deliberate for the seated-vs-moving
            #    failure mode: a small one-time swap penalty must not suppress a
            #    strong directional/velocity prediction.
            strong_future = future_gain > 0.05 and motion_gain > 0.02
            choose_swap = bool(
                min_evidence
                and (swap_total + 0.02 < normal_total or (strong_future and evidence_margin > 0.02))
            )

            # If evidence is weak and neither future nor motion provides a
            # meaningful advantage, keep the existing identity mapping.
            if margin < 0.025 and not strong_future:
                choose_swap = False

            toggle_frame = None
            if choose_swap:
                toggle_frame = _find_identity_transition_frame(
                    per_track_dets,
                    local_proto,
                    start,
                    end,
                    post_end,
                )
                if toggle_frame is None:
                    # When the evidence is strong but a sharp transition cannot
                    # be localized, use the physical occlusion start as a safe
                    # conservative boundary.
                    toggle_frame = start
                _swap_from(toggle_frame, per_track_dets, per_track_cost, per_track_ambiguous, n)
                parity[toggle_frame:] ^= 1
                all_swap_events.append(int(toggle_frame))
                changed_this_pass = True

            margin_start = int(toggle_frame) if toggle_frame is not None else start
            margins[margin_start:] = np.maximum(
                np.nan_to_num(margins[margin_start:], nan=0.0),
                float(margin),
            )

            # Current post-event trajectories are the best evidence for the next
            # event, so refresh global prototypes from a bounded, non-ambiguous
            # sample after this decision.
            for tid in (1, 2):
                post_samples = []
                for f in range(post_start, min(n, post_end + 1)):
                    if per_track_ambiguous[tid][f]:
                        continue
                    d = per_track_dets[tid][f]
                    if d is not None:
                        post_samples.append(d)
                    if len(post_samples) >= 60:
                        break
                if post_samples:
                    prototypes[tid] = _prototype_from_detections(
                        post_samples,
                        fps=fps,
                        frame_diag=float(np.hypot(width, height)),
                    )

            # Record event-level diagnostics for reproducibility/QC.
            pre_m1 = _motion_features(base1, pre_start, pre_end, fps, float(np.hypot(width, height)))
            pre_m2 = _motion_features(base2, pre_start, pre_end, fps, float(np.hypot(width, height)))
            post_m1 = _motion_features(base1, post_start, post_end, fps, float(np.hypot(width, height)))
            post_m2 = _motion_features(base2, post_start, post_end, fps, float(np.hypot(width, height)))
            event_records.append({
                "event_id": event_id,
                "start_frame": start,
                "end_frame": end,
                "start_time_sec": round(start / max(fps, 1e-6), 6),
                "end_time_sec": round(end / max(fps, 1e-6), 6),
                "pre_window": [pre_start, pre_end],
                "post_window": [post_start, post_end],
                "normal_cost": float(normal_total),
                "swap_cost": float(swap_total),
                "decision_margin": float(margin),
                "decision": "swap" if choose_swap else "keep",
                "toggle_frame": int(toggle_frame) if toggle_frame is not None else None,
                "toggle_time_sec": (round(float(toggle_frame) / max(fps, 1e-6), 6) if toggle_frame is not None else None),
                "swap_penalty": float(EVENT_SWAP_PENALTY),
                "future_weight": float(W_FUTURE_POSITION),
                "future_prediction": {
                    "normal_id1_to_track1": float(c11["future_position"]),
                    "normal_id2_to_track2": float(c22["future_position"]),
                    "swap_id1_to_track2": float(s11["future_position"]),
                    "swap_id2_to_track1": float(s22["future_position"]),
                },
                "reverse_prediction": {
                    "normal": float(c11["reverse_position"] + c22["reverse_position"]),
                    "swap": float(s11["reverse_position"] + s22["reverse_position"]),
                },
                "motion_state": {
                    "track1_pre_speed": float(pre_m1["median_speed"]),
                    "track2_pre_speed": float(pre_m2["median_speed"]),
                    "track1_post_speed": float(post_m1["median_speed"]),
                    "track2_post_speed": float(post_m2["median_speed"]),
                    "track1_pre_stationary": bool(pre_m1["stationary"]),
                    "track2_pre_stationary": bool(pre_m2["stationary"]),
                    "track1_post_stationary": bool(post_m1["stationary"]),
                    "track2_post_stationary": bool(post_m2["stationary"]),
                },
            })

        if not changed_this_pass:
            break
        # All events in this pass were solved sequentially using the already
        # corrected identities from earlier events. Re-running the same physical
        # overlap events would only rediscover them and can create duplicate QC
        # records, so the corrected sequence is now considered locked.
        break

    # De-duplicate event records by physical overlap start.
    dedup: dict[tuple[int, int], dict[str, Any]] = {}
    for record in event_records:
        key = (int(record["start_frame"]), int(record["end_frame"]))
        dedup[key] = record
    event_records = list(dedup.values())

    swap_frames = np.flatnonzero(parity == 1).astype(int).tolist()
    return {
        "anchor_frame": int(anchor),
        "iterations": int(iterations_used),
        "correction_parity": parity,
        "state_margins": margins,
        "swap_frames": swap_frames,
        "swap_events": sorted(set(all_swap_events)),
        "events": event_records,
    }

# ============================================================================
# Pose sequence interpolation
# ============================================================================

def _linear_fill_1d(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Offline linear interpolation; endpoint values are held."""
    x = np.asarray(values, dtype=np.float64).copy()
    ok = np.asarray(valid, dtype=bool)
    n = len(x)
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return x
    if idx.size == 1:
        x[:] = x[idx[0]]
        return x
    first = int(idx[0])
    last = int(idx[-1])
    x[:first] = x[first]
    x[last + 1:] = x[last]
    missing = ~ok
    mid = missing.copy()
    mid[:first] = False
    mid[last + 1:] = False
    x[mid] = np.interp(np.flatnonzero(mid), idx, x[idx])
    return x


def fill_pose_sequence(raw_pose: np.ndarray,
                       raw_scores: np.ndarray,
                       valid_observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same per-joint offline linear interpolation; fast-paths fully observed joints."""
    raw_pose = np.asarray(raw_pose, dtype=np.float64)
    valid_observation = np.asarray(valid_observation, dtype=bool)
    t, k, c = raw_pose.shape
    out = np.full_like(raw_pose, np.nan)
    source = np.zeros((t, k), dtype=np.uint8)

    for j in range(k):
        valid = valid_observation[:, j] & np.isfinite(raw_pose[:, j]).all(axis=1)
        source[valid, j] = 1
        if np.all(valid):
            out[:, j, :] = raw_pose[:, j, :]
            continue
        for dim in range(c):
            out[:, j, dim] = _linear_fill_1d(raw_pose[:, j, dim], valid)
    return out, source

def fill_bbox_sequence(raw_bbox: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full_like(raw_bbox, np.nan, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if not np.any(valid):
        return out
    if np.all(valid):
        return np.asarray(raw_bbox, dtype=np.float64).copy()
    for dim in range(4):
        out[:, dim] = _linear_fill_1d(raw_bbox[:, dim], valid)
    return out

def fill_pelvis_sequence(raw: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full_like(raw, np.nan, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if not np.any(valid):
        return out
    if np.all(valid):
        return np.asarray(raw, dtype=np.float64).copy()
    for dim in range(raw.shape[1]):
        out[:, dim] = _linear_fill_1d(raw[:, dim], valid)
    return out

def fill_keypoints_2d(raw: np.ndarray, valid_joint: np.ndarray) -> np.ndarray:
    t, k, _ = raw.shape
    out = np.full_like(raw, np.nan, dtype=np.float64)
    valid_joint = np.asarray(valid_joint, dtype=bool)
    if not np.any(valid_joint):
        return out
    for j in range(k):
        valid = valid_joint[:, j]
        if np.all(valid):
            out[:, j, :] = raw[:, j, :]
            continue
        for dim in range(2):
            out[:, j, dim] = _linear_fill_1d(raw[:, j, dim], valid)
    return out

def encode_pose_with_score(points: np.ndarray, scores: np.ndarray, digits: int) -> list[list[float]]:
    p = np.asarray(points, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    rows = []
    for i in range(len(p)):
        xyz = [float(v) if np.isfinite(v) else float("nan") for v in p[i]]
        sc = float(s[i]) if i < len(s) and np.isfinite(s[i]) else 0.0
        rows.append([round(v, digits) if np.isfinite(v) else None for v in xyz] + [round(sc, digits)])
    return rows


def encode_pose_2d(points: np.ndarray, scores: np.ndarray,
                   width: int, height: int, digits: int) -> list[list[float]]:
    p = np.asarray(points, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    rows = []
    for i in range(len(p)):
        x = p[i, 0] / max(width, 1)
        y = p[i, 1] / max(height, 1)
        sc = float(s[i]) if i < len(s) and np.isfinite(s[i]) else 0.0
        rows.append([round(float(x), digits), round(float(y), digits), round(sc, digits)])
    return rows


def encode_raw_or_none(points: Optional[np.ndarray], scores: Optional[np.ndarray], digits: int):
    if points is None:
        return None
    p = np.asarray(points, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64) if scores is not None else np.ones(len(p))
    return encode_pose_with_score(p, s, digits)


# ============================================================================
# RTMLib estimator
# ============================================================================

@dataclass
class InferencePacket:
    """One frame's raw model output.

    This container is deliberately immutable-by-convention: GPU inference is
    performed exactly once, then the arrays are consumed by CPU feature workers
    in the original frame order.  No numerical operation is moved across the
    model boundary; only scheduling is changed.
    """

    frame_idx: int
    timestamp: float
    frame: np.ndarray
    bboxes: object
    kps3d_raw: np.ndarray
    scores: np.ndarray
    kps2d: np.ndarray


class RTMW3DEstimator:
    def __init__(self,
                 det_url: str = DEFAULT_DET_URL,
                 det_input_size: tuple[int, int] = DEFAULT_DET_INPUT,
                 pose_url: str = DEFAULT_POSE_URL,
                 pose_input_size: tuple[int, int] = DEFAULT_POSE_INPUT,
                 device: str = "cuda",
                 backend: str = "onnxruntime"):
        try:
            import rtmlib as rt
        except ImportError as exc:
            raise ImportError(
                "rtmlib is required. Run: uv pip install rtmlib onnxruntime-gpu opencv-python numpy"
            ) from exc

        self.detector = rt.YOLOX(
            onnx_model=det_url,
            model_input_size=det_input_size,
            det_mode="human",
            backend=backend,
            device=device,
        )
        self.pose = rt.RTMPose3d(
            onnx_model=pose_url,
            model_input_size=pose_input_size,
            to_openpose=False,
            backend=backend,
            device=device,
        )
        self.pose_input_h = float(pose_input_size[1])

    def __call__(self, frame: np.ndarray):
        bboxes = self.detector(frame)
        if bboxes is None or len(bboxes) == 0:
            empty3 = np.empty((0, NUM_KPTS, 3), dtype=np.float64)
            empty2 = np.empty((0, NUM_KPTS), dtype=np.float64)
            return bboxes, empty3, empty2, empty3.copy(), empty3.copy()
        keypoints3d, scores, simcc, keypoints2d = self.pose(frame, bboxes=bboxes)
        return bboxes, keypoints3d, scores, simcc, keypoints2d


# ============================================================================
# Video processing
# ============================================================================

def _build_detection_from_raw(frame: np.ndarray,
                              hsv_frame: Optional[np.ndarray],
                              frame_idx: int,
                              timestamp: float,
                              pose_input_h: float,
                              pose_score_floor: float,
                              kps3d_raw_all: np.ndarray,
                              scores_all: np.ndarray,
                              kps2d_all: np.ndarray,
                              raw_item: tuple[int, np.ndarray, float, float]) -> Detection:
    i, bbox, det_score, _area = raw_item
    k2 = np.asarray(kps2d_all[i], dtype=np.float64).reshape(133, 2)
    sc = np.asarray(scores_all[i], dtype=np.float64).reshape(133)
    raw3 = np.asarray(kps3d_raw_all[i], dtype=np.float64).reshape(133, 3)
    k3m = convert_rtmw3d_to_root_relative(
        raw3,
        sc,
        model_h=pose_input_h,
        score_thr=pose_score_floor,
    )
    p2 = pelvis_2d(k2, sc, bbox, thr=pose_score_floor)
    p3 = pelvis_3d(k3m, sc, thr=pose_score_floor)
    if hsv_frame is None:
        appearance = hsv_histogram(frame, bbox)
    else:
        appearance = _hsv_histogram_from_hsv(
            hsv_frame, bbox, frame.shape[0], frame.shape[1]
        )
    return Detection(
        bbox=bbox,
        det_score=float(det_score),
        kps2d=k2,
        scores=sc,
        kps3d_raw_model=raw3,
        kps3d_root=k3m,
        pelvis2d=p2,
        pelvis3d_root=p3,
        appearance=appearance,
        bones=bone_lengths(k3m, sc, pose_score_floor),
        angles=joint_angles(k3m, sc, pose_score_floor),
        pose_shape=normalize_body_pose(k3m, sc, pose_score_floor),
        frame_idx=frame_idx,
        timestamp=timestamp,
    )


def _prepare_raw_detection_items(
    bboxes: object,
    min_det_score: float,
    min_det_area: float,
    max_candidates: int = 8,
) -> list[tuple[int, np.ndarray, float, float]]:
    """Filter/sort detector outputs exactly as the original implementation."""
    if bboxes is None:
        return []

    n = len(bboxes)
    raw_items: list[tuple[int, np.ndarray, float, float]] = []
    for i in range(n):
        try:
            bbox, det_score = parse_detection_box(bboxes[i])
            area = bbox_area(bbox)
            if area < min_det_area or det_score < min_det_score:
                continue
            raw_items.append((i, bbox, det_score, area))
        except Exception:
            continue

    raw_items.sort(key=lambda x: (x[2], math.sqrt(max(x[3], 1.0))), reverse=True)
    return raw_items[:max_candidates]


def _build_detections_from_packet(
    packet: InferencePacket,
    pose_input_h: float,
    pose_score_floor: float,
    min_det_score: float,
    min_det_area: float,
    max_candidates: int = 8,
) -> list[Detection]:
    """CPU-side post-processing for one frame, preserving original ordering.

    The original code converted BGR->HSV exactly once per frame and reused that
    result for all candidates.  This function performs the same operation, but
    in the CPU worker so it can overlap with the next frame's GPU inference.
    """
    raw_items = _prepare_raw_detection_items(
        packet.bboxes,
        min_det_score,
        min_det_area,
        max_candidates=max_candidates,
    )
    if not raw_items:
        return []

    import cv2
    hsv_frame = cv2.cvtColor(packet.frame, cv2.COLOR_BGR2HSV)

    # Preserve detector-order-derived output ordering exactly.  We intentionally
    # build candidates sequentially within the frame: cross-frame parallelism is
    # sufficient to overlap CPU work with GPU inference while avoiding any change
    # in per-frame reduction/iteration order.
    return [
        _build_detection_from_raw(
            packet.frame,
            hsv_frame,
            packet.frame_idx,
            packet.timestamp,
            pose_input_h,
            pose_score_floor,
            packet.kps3d_raw,
            packet.scores,
            packet.kps2d,
            item,
        )
        for item in raw_items
    ]


def extract_detections(
    frame: np.ndarray,
    frame_idx: int,
    timestamp: float,
    estimator: RTMW3DEstimator,
    min_det_score: float,
    min_det_area: float,
    max_candidates: int = 8,
    pose_score_floor: float = 0.05,
    feature_executor: Optional[ThreadPoolExecutor] = None,
) -> list[Detection]:
    """Compatibility wrapper using the same inference + feature operations.

    The high-throughput path uses :func:`_build_detections_from_packet` directly
    so CPU work can overlap with later GPU inference.
    """
    bboxes, kps3d_raw, scores, _simcc, kps2d = estimator(frame)
    packet = InferencePacket(
        frame_idx=frame_idx,
        timestamp=timestamp,
        frame=frame,
        bboxes=bboxes,
        kps3d_raw=kps3d_raw,
        scores=scores,
        kps2d=kps2d,
    )
    return _build_detections_from_packet(
        packet,
        estimator.pose_input_h,
        pose_score_floor,
        min_det_score,
        min_det_area,
        max_candidates=max_candidates,
    )

def collect_tracks(video_path: str,
                   estimator: RTMW3DEstimator,
                   fps: float,
                   width: int,
                   height: int,
                   min_det_score: float,
                   min_det_area: float,
                   pose_score_floor: float,
                   cfg: MatchConfig,
                   verbose: bool = True,
                   max_seconds: Optional[float] = None,
                   max_frames: Optional[int] = None,
                   feature_workers: int = 4,
                   prefetch_frames: int = 8,
                   pipeline_depth: Optional[int] = None):
    """
    GPU inference + CPU feature extraction pipeline with strict frame ordering.

    Scientific computation is unchanged: detector/pose inference, filtering,
    feature formulas, assignment, and tracking are the same operations and are
    evaluated for the same frames.  The performance change is purely scheduling:

        decode -> GPU inference -> CPU feature extraction -> sequential tracking

    While frame N's CPU features are being computed, frame N+1 can already be in
    GPU inference.  Completed CPU results are always consumed in submission/frame
    order, so tracking sees exactly the same sequence as the original code.
    """
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    tracks = {1: Track(1), 2: Track(2)}
    per_track_dets: dict[int, list[Optional[Detection]]] = {1: [], 2: []}
    per_track_cost: dict[int, list[float]] = {1: [], 2: []}
    per_track_ambiguous: dict[int, list[bool]] = {1: [], 2: []}
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    processed = 0
    t0 = time.time()

    # Dedicated decode prefetch. Frame order is unchanged.
    q: queue.Queue = queue.Queue(maxsize=max(1, int(prefetch_frames)))
    stop_event = threading.Event()
    sentinel = object()
    frame_idx_holder = [0]

    def _reader() -> None:
        try:
            while not stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                item = (frame_idx_holder[0], frame)
                while not stop_event.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        pass
                frame_idx_holder[0] += 1
        finally:
            while not stop_event.is_set():
                try:
                    q.put(sentinel, timeout=0.1)
                    break
                except queue.Full:
                    continue

    reader = threading.Thread(target=_reader, name="cronos-video-reader", daemon=True)
    reader.start()

    workers = max(0, int(feature_workers))
    executor = (
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cronos-feat")
        if workers > 0
        else None
    )
    if pipeline_depth is None or int(pipeline_depth) <= 0:
        depth = max(2, workers + 1) if workers > 0 else 1
    else:
        depth = max(1, int(pipeline_depth))
    if executor is not None:
        depth = max(2, depth)

    # Futures are stored in submission order and always drained from the left.
    # This preserves the exact temporal order required by the stateful tracker.
    pending: deque[tuple[int, np.ndarray, object]] = deque()

    def _consume_tracking(current_idx: int, dets: list[Detection]) -> None:
        nonlocal processed

        timestamp = current_idx / fps if fps > 0 else float(current_idx)
        selected, assignment, total, ambiguous, cached_costs = choose_two_detections(
            dets,
            tracks,
            (height, width),
            timestamp,
            cfg,
        )

        # `selected` and `total` are retained for behavioral compatibility and
        # debugging; assignment/cached_costs drive the actual fixed-ID update.
        _ = selected, total

        assigned_by_track: dict[int, Detection] = {}
        for det_idx, tid in assignment.items():
            if 0 <= det_idx < len(dets):
                assigned_by_track[int(tid)] = dets[det_idx]

        for tid in (1, 2):
            det = assigned_by_track.get(tid)
            if det is None:
                tracks[tid].missing_frames += 1
                per_track_dets[tid].append(None)
                per_track_cost[tid].append(float("nan"))
                per_track_ambiguous[tid].append(bool(ambiguous))
                if ambiguous:
                    tracks[tid].ambiguous_frames += 1
                continue

            # Exact same selected cost returned from choose_two_detections; no
            # recomputation is introduced by the pipeline.
            c = float(cached_costs.get(tid, 0.0))
            tracks[tid].last_cost = c
            tracks[tid].update(det, timestamp)
            tracks[tid].initialized = True
            per_track_dets[tid].append(det)
            per_track_cost[tid].append(c)
            per_track_ambiguous[tid].append(bool(ambiguous))
            if ambiguous:
                tracks[tid].ambiguous_frames += 1

        processed += 1
        if verbose and processed % 200 == 0:
            elapsed = time.time() - t0
            speed = processed / max(elapsed, 1e-6)
            print(f"  frame {processed}/{n_frames} | inference+tracking {speed:.2f} fps")

    try:
        while True:
            item = q.get()
            if item is sentinel:
                break

            current_idx, frame = item
            timestamp = current_idx / fps if fps > 0 else float(current_idx)
            if max_seconds is not None and timestamp >= float(max_seconds):
                del frame
                break
            if max_frames is not None and processed + len(pending) >= int(max_frames):
                del frame
                break

            # GPU inference is intentionally performed synchronously on the main
            # inference thread. We do not introduce concurrent model calls, which
            # could change runtime scheduling/numerics inside ONNX Runtime.
            try:
                bboxes, kps3d_raw, scores, _simcc, kps2d = estimator(frame)
            except Exception as exc:
                if verbose:
                    print(f"[WARN] inference failed at frame={current_idx}: {exc}")
                _consume_tracking(current_idx, [])
                del frame
                continue

            packet = InferencePacket(
                frame_idx=current_idx,
                timestamp=timestamp,
                frame=frame,
                bboxes=bboxes,
                kps3d_raw=kps3d_raw,
                scores=scores,
                kps2d=kps2d,
            )

            if executor is None:
                # Exact sequential fallback.
                dets = _build_detections_from_packet(
                    packet,
                    estimator.pose_input_h,
                    pose_score_floor,
                    min_det_score,
                    min_det_area,
                )
                _consume_tracking(current_idx, dets)
                del frame
                continue

            future = executor.submit(
                _build_detections_from_packet,
                packet,
                estimator.pose_input_h,
                pose_score_floor,
                min_det_score,
                min_det_area,
            )
            pending.append((current_idx, frame, future))

            # Back-pressure: allow a bounded number of CPU tasks to overlap the
            # GPU, but keep memory use finite. The oldest frame is always consumed
            # first, preserving exact tracker order.
            while len(pending) >= depth:
                old_idx, old_frame, old_future = pending.popleft()
                try:
                    old_dets = old_future.result()
                except Exception as exc:
                    if verbose:
                        print(f"[WARN] feature extraction failed at frame={old_idx}: {exc}")
                    old_dets = []
                _consume_tracking(old_idx, old_dets)
                del old_frame

        # Drain every submitted CPU task in temporal order.
        while pending:
            old_idx, old_frame, old_future = pending.popleft()
            try:
                old_dets = old_future.result()
            except Exception as exc:
                if verbose:
                    print(f"[WARN] feature extraction failed at frame={old_idx}: {exc}")
                old_dets = []
            _consume_tracking(old_idx, old_dets)
            del old_frame
    finally:
        stop_event.set()
        try:
            reader.join(timeout=2.0)
        except Exception:
            pass
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
        cap.release()

    return tracks, per_track_dets, per_track_cost, per_track_ambiguous, processed

def build_continuous_track_arrays(track_dets: list[Optional[Detection]],
                                   num_frames: int,
                                   pose_conf_threshold: float) -> dict[str, np.ndarray]:
    raw3d = np.full((num_frames, NUM_KPTS, 3), np.nan, dtype=np.float64)
    raw2d = np.full((num_frames, NUM_KPTS, 2), np.nan, dtype=np.float64)
    raw_scores = np.zeros((num_frames, NUM_KPTS), dtype=np.float64)
    raw_bbox = np.full((num_frames, 4), np.nan, dtype=np.float64)
    raw_pelvis2d = np.full((num_frames, 2), np.nan, dtype=np.float64)
    raw_pelvis3d = np.full((num_frames, 3), np.nan, dtype=np.float64)
    observed_person = np.zeros(num_frames, dtype=bool)

    for f, det in enumerate(track_dets):
        if det is None:
            continue
        raw3d[f] = det.kps3d_root
        raw2d[f] = det.kps2d
        raw_scores[f] = det.scores
        raw_bbox[f] = det.bbox
        raw_pelvis2d[f] = det.pelvis2d
        raw_pelvis3d[f] = det.pelvis3d_root
        observed_person[f] = True

    # For continuity we allow low-confidence observations to remain usable,
    # but extremely weak joints are treated as missing for interpolation.
    valid_joint = (
        np.isfinite(raw3d).all(axis=-1)
        & (raw_scores >= pose_conf_threshold)
    )

    continuous3d, source3d = fill_pose_sequence(raw3d, raw_scores, valid_joint)

    valid_2d = np.isfinite(raw2d).all(axis=-1) & (raw_scores >= pose_conf_threshold)
    continuous2d = fill_keypoints_2d(raw2d, valid_2d)

    valid_bbox = observed_person & np.isfinite(raw_bbox).all(axis=1)
    continuous_bbox = fill_bbox_sequence(raw_bbox, valid_bbox)

    valid_p2 = observed_person & np.isfinite(raw_pelvis2d).all(axis=1)
    continuous_p2 = fill_pelvis_sequence(raw_pelvis2d, valid_p2)

    valid_p3 = observed_person & np.isfinite(raw_pelvis3d).all(axis=1)
    continuous_p3 = fill_pelvis_sequence(raw_pelvis3d, valid_p3)

    return {
        "raw3d": raw3d,
        "raw2d": raw2d,
        "raw_scores": raw_scores,
        "raw_bbox": raw_bbox,
        "raw_pelvis2d": raw_pelvis2d,
        "raw_pelvis3d": raw_pelvis3d,
        "observed_person": observed_person,
        "continuous3d": continuous3d,
        "source3d": source3d,
        "continuous2d": continuous2d,
        "continuous_bbox": continuous_bbox,
        "continuous_pelvis2d": continuous_p2,
        "continuous_pelvis3d": continuous_p3,
    }


def nearest_age(observed: np.ndarray) -> np.ndarray:
    age = np.zeros(len(observed), dtype=np.int32)
    last = -1
    for i, ok in enumerate(observed):
        if ok:
            last = i
            age[i] = 0
        elif last >= 0:
            age[i] = i - last
        else:
            age[i] = i + 1
    return age


def pose_source_from_observed_and_source(observed_person: np.ndarray,
                                         source3d: np.ndarray) -> list[str]:
    # A frame can have an observed person but individual joints may still be
    # interpolated. At record level, expose the dominant provenance.
    out: list[str] = []
    for f in range(len(observed_person)):
        if not observed_person[f]:
            out.append("interpolated" if np.any(source3d[f] == 1) else "held")
        else:
            frac = float(np.mean(source3d[f] == 1))
            out.append("measurement" if frac >= 0.95 else "measurement_mixed")
    return out


# ============================================================================
# JSON / QC / visualization
# ============================================================================

def code_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def detect_camera_name(filename: str) -> str:
    n = filename.lower()
    if "web" in n:
        return "web"
    if "gopro" in n:
        return "gopro"
    if "zed" in n:
        return "zed"
    if "camera" in n:
        return "camera"
    return "unknown"


def build_results(video_path: str,
                  width: int,
                  height: int,
                  fps: float,
                  total_frames: int,
                  tracks: dict[int, Track],
                  per_track_dets: dict[int, list[Optional[Detection]]],
                  per_track_cost: dict[int, list[float]],
                  per_track_ambiguous: dict[int, list[bool]],
                  pose_conf_threshold: float,
                  float_digits: int,
                  num_processed: int,
                  identity_meta: Optional[dict[str, object]] = None) -> tuple[list[dict], dict]:
    arrays = {
        tid: build_continuous_track_arrays(per_track_dets[tid], num_processed, pose_conf_threshold)
        for tid in (1, 2)
    }
    identity_parity = (
        np.asarray(identity_meta.get("correction_parity", np.zeros(num_processed)), dtype=np.uint8)
        if identity_meta is not None else np.zeros(num_processed, dtype=np.uint8)
    )
    identity_margins = (
        np.asarray(identity_meta.get("state_margins", np.full(num_processed, np.nan)), dtype=np.float64)
        if identity_meta is not None else np.full(num_processed, np.nan, dtype=np.float64)
    )
    ages = {tid: nearest_age(arrays[tid]["observed_person"]) for tid in (1, 2)}
    sources = {
        tid: pose_source_from_observed_and_source(
            arrays[tid]["observed_person"], arrays[tid]["source3d"]
        )
        for tid in (1, 2)
    }

    results = []
    for f in range(num_processed):
        ts = f / fps if fps > 0 else float(f)
        people = []
        for tid in (1, 2):
            arr = arrays[tid]
            bbox = arr["continuous_bbox"][f]
            k3 = arr["continuous3d"][f]
            k2 = arr["continuous2d"][f]
            score = arr["raw_scores"][f]
            raw_det = per_track_dets[tid][f]
            age = int(ages[tid][f])
            observed = bool(arr["observed_person"][f])
            source = sources[tid][f]

            if not np.isfinite(bbox).all():
                # No usable initialization / never observed.
                bbox_json = None
            else:
                bbox_json = [
                    round(float(v), float_digits) if np.isfinite(v) else None
                    for v in bbox
                ]

            raw3d_json = encode_raw_or_none(
                raw_det.kps3d_root if raw_det else None,
                raw_det.scores if raw_det else None,
                float_digits,
            )
            raw2d_json = encode_raw_or_none(
                raw_det.kps2d if raw_det else None,
                raw_det.scores if raw_det else None,
                float_digits,
            )

            k3_json = encode_pose_with_score(k3, score, float_digits)
            # Legacy-compatible 17-point field.
            k2_json = encode_pose_2d(k2[:17], score[:17], width, height, float_digits)
            k2_full_json = encode_pose_2d(k2, score, width, height, float_digits)

            pel3 = arr["continuous_pelvis3d"][f]
            pel3_json = [
                round(float(v), float_digits) if np.isfinite(v) else None
                for v in pel3
            ]

            cost = per_track_cost[tid][f]
            ambiguous = bool(per_track_ambiguous[tid][f])
            correction_state = int(identity_parity[f]) if f < len(identity_parity) else 0
            correction_margin = (
                round(float(identity_margins[f]), float_digits)
                if f < len(identity_margins) and np.isfinite(identity_margins[f]) else None
            )

            people.append({
                "track_id": tid,
                "age": age,
                "detected": observed,
                "tracking_valid": age == 0,
                "track_confidence": round(float(math.exp(-0.15 * age)), float_digits),
                "assignment_cost": round(float(cost), float_digits) if np.isfinite(cost) else None,
                "assignment_ambiguous": ambiguous,
                "identity_correction": correction_state,
                "identity_correction_margin": correction_margin,
                "track_status": "observed" if observed else "predicted",
                "pose_source": source,
                "bbox_2d": bbox_json,
                "keypoints": k2_json,              # compatibility: body17 2D
                "keypoints_2d": k2_full_json,      # full 133-point continuous 2D
                "keypoints_3d": k3_json,           # full 133-point continuous 3D
                "keypoints_3d_raw": raw3d_json,    # only when actually observed
                "keypoints_2d_raw": raw2d_json,
                "keypoint_confidence": [
                    round(float(v), float_digits) if np.isfinite(v) else 0.0
                    for v in score
                ],
                "keypoint_source": arr["source3d"][f].astype(int).tolist(),
                "pelvis_3d": pel3_json,
            })
        results.append({
            "frame_idx": int(f),
            "timestamp_sec": round(float(ts), float_digits),
            "people": people,
        })

    # QC is deliberately about the fixed IDs, not the number of fragments.
    qc = {
        "n_tracks": 2,
        "track_ids": [1, 2],
        "observed_frames": {
            str(tid): int(np.sum(arrays[tid]["observed_person"])) for tid in (1, 2)
        },
        "missing_frames": {
            str(tid): int(num_processed - np.sum(arrays[tid]["observed_person"])) for tid in (1, 2)
        },
        "ambiguous_assignment_frames": {
            str(tid): int(tracks[tid].ambiguous_frames) for tid in (1, 2)
        },
        "mean_assignment_cost": {
            str(tid): (
                float(np.nanmean(np.asarray(per_track_cost[tid], dtype=np.float64)))
                if np.isfinite(np.asarray(per_track_cost[tid], dtype=np.float64)).any()
                else None
            )
            for tid in (1, 2)
        },
        "max_missing_run": {
            str(tid): max_missing_run(arrays[tid]["observed_person"]) for tid in (1, 2)
        },
    }

    manifest = {
        "schema_version": "cronos-rtmw3d-two-person-v4",
        "modality": "human_pose_rtmw3d_3d",
        "source_video": video_path,
        "camera": detect_camera_name(Path(video_path).stem),
        "model": {
            "detector": DEFAULT_DET_URL,
            "det_input_size": list(DEFAULT_DET_INPUT),
            "pose": DEFAULT_POSE_URL,
            "pose_input_size": list(DEFAULT_POSE_INPUT),
            "z_range": Z_RANGE,
            "num_keypoints": NUM_KPTS,
            "coordinate_note": "root-relative 3D; not calibrated world coordinates",
        },
        "video": {
            "width": width,
            "height": height,
            "fps": float(fps),
            "total_frames": int(total_frames),
            "processed_frames": int(num_processed),
        },
        "identity": {
            "fixed_ids": [1, 2],
            "initialization": "first clearly separated two-person frame: left-to-right",
            "reinitialization": False,
            "detector_order_used_as_identity": False,
            "one_to_one_assignment": True,
            "offline_stabilization": {
                "enabled": identity_meta is not None,
                "method": "occlusion-event tracklet association with future trajectory prediction, reverse consistency, motion-state matching, appearance/body-shape evidence, and post-event identity lock",
                "anchor_frame": int(identity_meta.get("anchor_frame", 0)) if identity_meta else None,
                "iterations": int(identity_meta.get("iterations", 0)) if identity_meta else 0,
                "corrected_frames": len(identity_meta.get("swap_frames", [])) if identity_meta else 0,
                "swap_events": identity_meta.get("swap_events", []) if identity_meta else [],
                "events": identity_meta.get("events", []) if identity_meta else [],
                "future_prediction_weight": float(W_FUTURE_POSITION),
                "pre_context_sec": float(IDENTITY_PRE_CONTEXT_SEC),
                "post_context_sec": float(IDENTITY_POST_CONTEXT_SEC),
                "identity_lock": True,
                "note": "Perfect visual overlap is not intrinsically identifiable. The event solver uses future observations, forward/reverse trajectory consistency, motion state, appearance, morphology, and locks the chosen identity mapping until a subsequent genuine occlusion event.",
            },
        },
        "continuity": {
            "method": "offline per-joint temporal interpolation; endpoint hold",
            "raw_and_continuous_separated": True,
            "pose_conf_threshold": pose_conf_threshold,
        },
        "qc": qc,
        "extractor_code_sha256": code_sha256(),
    }
    return results, manifest

def max_missing_run(observed: np.ndarray) -> int:
    best = 0
    cur = 0
    for ok in observed:
        if ok:
            cur = 0
        else:
            cur += 1
            best = max(best, cur)
    return int(best)


def save_json(path: str, payload: object, compact: bool = False) -> None:
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        else:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)


def render_video(video_path: str,
                 results: list[dict],
                 output_path: str,
                 verbose: bool = True) -> None:
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video for visualization: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open VideoWriter: {output_path}")

    colors = {1: (0, 255, 0), 2: (255, 80, 0)}
    by_frame = {int(r["frame_idx"]): r for r in results}
    idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rec = by_frame.get(idx)
        if rec:
            for p in rec["people"]:
                tid = int(p["track_id"])
                color = colors[tid]
                bbox = p.get("bbox_2d")
                if bbox is not None:
                    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    status = "OBS" if p["detected"] else "EST"
                    cv2.putText(
                        frame,
                        f"ID={tid} {status} age={p['age']}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

                kps = np.asarray(
                    [[row[0], row[1]] if row[0] is not None and row[1] is not None else [np.nan, np.nan]
                     for row in p["keypoints"]],
                    dtype=np.float64,
                )
                kps[:, 0] *= width
                kps[:, 1] *= height
                source = p["keypoint_source"][:17]
                for a, b in BODY17_EDGES:
                    xa, ya = kps[a]
                    xb, yb = kps[b]
                    if np.all(np.isfinite([xa, ya, xb, yb])):
                        cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)), color, 2)
                for j, (x, y) in enumerate(kps):
                    if np.isfinite(x) and np.isfinite(y):
                        radius = 4 if source[j] == 1 else 2
                        cv2.circle(frame, (int(x), int(y)), radius, color, -1)

        writer.write(frame)
        idx += 1

    cap.release()
    writer.release()
    if verbose:
        print(f"visualization saved: {output_path}")


# ============================================================================
# Top-level process
# ============================================================================

def process_video(video_path: str,
                  output_dir: Optional[str] = None,
                  estimator: Optional[RTMW3DEstimator] = None,
                  det_score_thr: float = 0.20,
                  min_det_area: float = 1500.0,
                  pose_score_floor: float = 0.05,
                  float_digits: int = 5,
                  compact: bool = False,
                  device: str = "cuda",
                  backend: str = "onnxruntime",
                  vis: bool = False,
                  verbose: bool = True,
                  max_seconds: Optional[float] = None,
                  max_frames: Optional[int] = None,
                  skip_existing: bool = False,
                  feature_workers: int = 4,
                  prefetch_frames: int = 8,
                  pipeline_depth: Optional[int] = None) -> tuple[str, str, Optional[str]]:
    import cv2

    video_path = str(video_path)
    if estimator is None:
        estimator = RTMW3DEstimator(device=device, backend=backend)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if output_dir is None:
        output_dir = str(Path(video_path).parent / "output")
    os.makedirs(output_dir, exist_ok=True)
    base = Path(video_path).stem
    out_json = os.path.join(output_dir, f"{base}_pose_rtmw3d.json")
    out_manifest = os.path.join(output_dir, f"{base}_pose_rtmw3d.manifest.json")
    vis_path = os.path.join(output_dir, f"{base}_pose_rtmw3d_vis.mp4") if vis else None

    if skip_existing and os.path.exists(out_json) and os.path.exists(out_manifest):
        if verbose:
            print(f"[SKIP] {video_path}")
        return out_json, out_manifest, vis_path

    if verbose:
        print(f"[{video_path}]")
        print(f"  video={width}x{height} fps={fps:.3f} frames={total_frames}")
        print("  tracking: fixed ID=1/2, 1-to-1 assignment, no fragment IDs")
        print("  identity: offline 2-state global stabilization enabled")
        print("  continuity: offline temporal interpolation")

    cfg = MatchConfig()
    t0 = time.time()
    tracks, per_track_dets, per_track_cost, per_track_ambiguous, processed = collect_tracks(
        video_path,
        estimator,
        fps,
        width,
        height,
        det_score_thr,
        min_det_area,
        pose_score_floor,
        cfg,
        verbose=verbose,
        max_seconds=max_seconds,
        max_frames=max_frames,
        feature_workers=feature_workers,
        prefetch_frames=prefetch_frames,
        pipeline_depth=pipeline_depth,
    )
    elapsed = time.time() - t0

    identity_meta = stabilize_identity_offline(
        per_track_dets,
        per_track_cost,
        per_track_ambiguous,
        width,
        height,
        fps,
        max_iterations=3,
    )

    results, manifest = build_results(
        video_path,
        width,
        height,
        fps,
        total_frames,
        tracks,
        per_track_dets,
        per_track_cost,
        per_track_ambiguous,
        pose_score_floor,
        float_digits,
        processed,
        identity_meta=identity_meta,
    )

    save_json(out_json, results, compact=compact)
    save_json(out_manifest, manifest, compact=False)

    if vis and vis_path is not None:
        render_video(video_path, results, vis_path, verbose=verbose)

    if verbose:
        print(f"  processed={processed} | {processed / max(elapsed, 1e-6):.2f} fps")
        print(f"  JSON      : {out_json} ({os.path.getsize(out_json) / 1e6:.1f} MB)")
        print(f"  manifest  : {out_manifest}")
        print(f"  observed  : ID1={manifest['qc']['observed_frames']['1']} "
              f"ID2={manifest['qc']['observed_frames']['2']}")
        print(f"  missing   : ID1={manifest['qc']['missing_frames']['1']} "
              f"ID2={manifest['qc']['missing_frames']['2']}")
        print(f"  ambiguous : ID1={manifest['qc']['ambiguous_assignment_frames']['1']} "
              f"ID2={manifest['qc']['ambiguous_assignment_frames']['2']}")
        print(f"  id-fix    : corrected_frames={len(identity_meta.get('swap_frames', []))} "
              f"events={identity_meta.get('swap_events', [])}")

    return out_json, out_manifest, vis_path


# ============================================================================
# CRONOS folder/session helpers
# ============================================================================

def discover_videos(phase_dir: Path) -> list[Path]:
    found: set[Path] = set()
    for pat in VIDEO_PATTERNS:
        found.update(phase_dir.glob(pat))
    out = []
    for p in sorted(found):
        if "_vis" in p.name or "output" in str(p.parent).lower():
            continue
        out.append(p)
    return out


def detect_cronos_root() -> Path:
    env = os.environ.get("CRONOS_SESSION_ROOT")
    if env and Path(env).exists():
        return Path(env)
    candidates = [
        Path("/cronos_data/CRONOS_SESSION"),
        Path("/mnt/c/cronos_data_edit/CRONOS_SESSION"),
        Path(r"C:/cronos_data_edit/CRONOS_SESSION"),
        Path(r"D:/cronos_data_edit/CRONOS_SESSION"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


# ============================================================================
# Synthetic self-test
# ============================================================================

def _synthetic_detection(x: float, y: float, color_id: int, frame_idx: int, fps: float) -> Detection:
    """A simple 133-point synthetic detection for assignment self-test."""
    k3 = np.zeros((133, 3), dtype=np.float64)
    # root-relative body-like configuration
    k3[11] = [-0.09, 0.0, 0.0]
    k3[12] = [0.09, 0.0, 0.0]
    k3[5] = [-0.12, 0.40, 0.0]
    k3[6] = [0.12, 0.40, 0.0]
    k3[7] = [-0.16, 0.20, 0.0]
    k3[8] = [0.16, 0.20, 0.0]
    k3[9] = [-0.20, 0.0, 0.0]
    k3[10] = [0.20, 0.0, 0.0]
    k3[13] = [-0.10, -0.35, 0.0]
    k3[14] = [0.10, -0.35, 0.0]
    k3[15] = [-0.10, -0.75, 0.0]
    k3[16] = [0.10, -0.75, 0.0]
    k3[0] = [0.0, 0.75, 0.0]
    k2 = k3[:, :2].copy()
    scores = np.ones(133, dtype=np.float64)
    # Distinguishing appearance prototypes.
    app = np.zeros(64, dtype=np.float64)
    app[5 + color_id * 20] = 1.0
    bbox = np.array([x - 50, y - 160, x + 50, y + 160], dtype=np.float64)
    return Detection(
        bbox=bbox,
        det_score=0.99,
        kps2d=k2 * 500 + np.array([x, y]),
        scores=scores,
        kps3d_raw_model=k3.copy(),
        kps3d_root=k3.copy(),
        pelvis2d=np.array([x, y], dtype=np.float64),
        pelvis3d_root=np.zeros(3, dtype=np.float64),
        appearance=app,
        bones=bone_lengths(k3, scores),
        angles=joint_angles(k3, scores),
        pose_shape=normalize_body_pose(k3, scores),
        frame_idx=frame_idx,
        timestamp=frame_idx / fps,
    )


def self_test() -> bool:
    """Synthetic future-prediction test: stationary vs moving identity crossing."""
    fps = 30.0
    h, w = 720, 1280
    n = 240

    per = {1: [], 2: []}
    costs = {1: [], 2: []}
    amb = {1: [], 2: []}

    for f in range(n):
        # Identity A: seated/stationary.
        # Identity B: walking across A and continuing after the overlap.
        xa = 500.0
        xb = 950.0 - 4.6 * f

        da = _synthetic_detection(xa, 360.0, 0, f, fps)
        db = _synthetic_detection(xb, 360.0, 1, f, fps)

        if 88 <= f:
            # Simulate the real failure: online IDs flip and remain flipped.
            per[1].append(db)
            per[2].append(da)
        else:
            per[1].append(da)
            per[2].append(db)
        costs[1].append(0.1)
        costs[2].append(0.1)
        amb[1].append(False)
        amb[2].append(False)

    meta = stabilize_identity_offline(per, costs, amb, w, h, fps, max_iterations=3)

    correct = 0
    total = 0
    for f in range(n):
        a = per[1][f]
        b = per[2][f]
        if a is None or b is None:
            continue
        a_id = int(np.argmax(a.appearance))
        b_id = int(np.argmax(b.appearance))
        if a_id < b_id:
            correct += 1
        total += 1

    swap_count = len(meta.get("swap_frames", []))
    print(f"self-test corrected frames: {swap_count}")
    print(f"self-test identity accuracy: {correct}/{total}")
    for e in meta.get("events", []):
        print(
            f"event {e['event_id']}: overlap={e['start_frame']}-{e['end_frame']} "
            f"decision={e['decision']} toggle={e.get('toggle_frame')} "
            f"normal={e['normal_cost']:.4f} swap={e['swap_cost']:.4f}"
        )
        print("  future:", e["future_prediction"])
    ok = total == n and correct == n and swap_count > 0
    print("self-test:", "PASS" if ok else "FAIL")
    return ok


# ============================================================================
# CLI
# ============================================================================
# ============================================================================
# Batch discovery / CLI
# ============================================================================

def discover_cronos_videos(
    root: Path,
    session: Optional[str] = None,
    phase: Optional[str] = None,
) -> list[tuple[Path, str, str]]:
    """Discover all supported human-pose videos under CRONOS_SESSION.

    Default behavior matches the requested CRONOS batch style:
      * --session omitted -> all Sxxx sessions
      * --phase omitted   -> PHASE1/2/3 under every selected session
      * output/_vis files are excluded

    The actual per-video processing function remains unchanged.
    """
    root = Path(root)
    if not root.exists():
        return []

    if session:
        session_dirs = [root / session] if (root / session).exists() else []
    else:
        session_dirs = sorted(
            p for p in root.iterdir()
            if p.is_dir() and p.name.upper().startswith("S")
        )

    jobs: list[tuple[Path, str, str]] = []
    for sdir in session_dirs:
        if phase:
            phase_dirs = [sdir / phase] if (sdir / phase).exists() else []
        else:
            phase_dirs = sorted(
                p for p in sdir.iterdir()
                if p.is_dir() and p.name.upper().startswith("PHASE")
            )

        for pdir in phase_dirs:
            # Keep the original human-pose video selection rules.
            for video in discover_videos(pdir):
                jobs.append((video.resolve(), sdir.name, pdir.name))

    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(
        description="CRONOS RTMW3D-X fixed two-person tracker (fast batch version)"
    )

    # Batch-style interface, matching the CRONOS dog pipeline.
    ap.add_argument("--video", "--input", dest="video", default=None,
                    help="処理する動画を直接指定。省略するとCRONOS全体を処理")
    ap.add_argument("--root", default=None,
                    help="CRONOS_SESSION root。省略時は自動検出")
    ap.add_argument("--session", default=None,
                    help="S001など。省略で全session")
    ap.add_argument("--phase", default=None,
                    help="PHASE1など。省略で全phase")
    ap.add_argument("--output_dir", default=None,
                    help="--video指定時の出力先。省略すると動画フォルダ/output")

    ap.add_argument("--det_url", default=DEFAULT_DET_URL)
    ap.add_argument("--det_input_size", nargs=2, type=int, default=list(DEFAULT_DET_INPUT))
    ap.add_argument("--pose_url", default=DEFAULT_POSE_URL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", default="onnxruntime")

    ap.add_argument("--det_score_thr", type=float, default=0.20,
                    help="human detector threshold; kept low to favor continuity")
    ap.add_argument("--min_det_area", type=float, default=1500.0)
    ap.add_argument("--pose_score_floor", type=float, default=0.05,
                    help="joints below this are temporally interpolated in continuous data")

    ap.add_argument("--float_digits", type=int, default=5)
    ap.add_argument("--compact", action="store_true")

    # Same user-facing visualization semantics as the CRONOS dog pipeline.
    ap.add_argument("--vis", action="store_true",
                    help="可視化MP4を生成")
    ap.add_argument("--no_vis", action="store_true",
                    help="可視化MP4を生成しない（デフォルトも生成しない）")

    ap.add_argument("--max_seconds", type=float, default=None,
                    help="各動画の先頭N秒だけ処理")
    ap.add_argument("--max_frames", type=int, default=None,
                    help="各動画の先頭Nフレームだけ処理")
    ap.add_argument("--skip_existing", action="store_true",
                    help="JSONとmanifestが両方ある動画をスキップ")
    ap.add_argument("--stop_on_error", action="store_true",
                    help="1動画の失敗時に全体を停止")
    ap.add_argument("--max_videos", type=int, default=None,
                    help="最大処理動画数")

    ap.add_argument("--feature_workers", type=int, default=4,
                    help="CPU workers for deterministic per-frame feature extraction; 0 disables CPU/GPU pipeline overlap")
    ap.add_argument("--prefetch_frames", type=int, default=8,
                    help="decoded frames kept ahead of inference")
    ap.add_argument("--pipeline_depth", type=int, default=0,
                    help="max in-flight CPU feature tasks; 0 = auto (feature_workers + 1)")

    ap.add_argument("--self_test", action="store_true",
                    help="合成ID-switch self-testを実行")

    args = ap.parse_args()

    if args.self_test:
        return 0 if self_test() else 1

    if args.vis and args.no_vis:
        print("[ERROR] --vis と --no_vis は同時指定できません。", file=sys.stderr)
        return 2
    make_vis = bool(args.vis and not args.no_vis)

    try:
        import cv2  # noqa: F401
    except ImportError:
        print("opencv-python is required", file=sys.stderr)
        return 2

    # ----------------------------------------------------------------------
    # Build job list first. This makes `python ... --no_vis --skip_existing`
    # sufficient to process the entire CRONOS tree.
    # ----------------------------------------------------------------------
    root = Path(args.root).expanduser().resolve() if args.root else detect_cronos_root()

    jobs: list[tuple[Path, str, str]] = []
    direct_output: Optional[Path] = None

    if args.video:
        video = Path(args.video).expanduser().resolve()
        if not video.exists():
            print(f"[ERROR] video not found: {video}", file=sys.stderr)
            return 2
        if video.suffix.lower() != ".mp4":
            print(f"[ERROR] MP4 required: {video}", file=sys.stderr)
            return 2

        session_name = next(
            (p.name for p in video.parents if p.name.upper().startswith("S")),
            "DIRECT",
        )
        phase_name = next(
            (p.name for p in video.parents if p.name.upper().startswith("PHASE")),
            "DIRECT",
        )
        jobs.append((video, session_name, phase_name))
        if args.output_dir:
            direct_output = Path(args.output_dir).expanduser().resolve()
    else:
        if not root.exists():
            print(f"[ERROR] CRONOS root not found: {root}", file=sys.stderr)
            return 2
        jobs = discover_cronos_videos(root, args.session, args.phase)

    if args.max_videos is not None:
        if args.max_videos <= 0:
            print("[ERROR] --max_videos must be > 0", file=sys.stderr)
            return 2
        jobs = jobs[:args.max_videos]

    if not jobs:
        print("[ERROR] No videos found.", file=sys.stderr)
        return 1

    print("=" * 96)
    print("CRONOS RTMW3D-X 2-person persistent 3D pose extractor + identity stabilizer")
    print("=" * 96)
    print(f"CRONOS root      : {root}")
    print(f"Jobs             : {len(jobs)}")
    print(f"Device           : {args.device}")
    print(f"Backend          : {args.backend}")
    print(f"Session filter   : {args.session}")
    print(f"Phase filter     : {args.phase}")
    print(f"Visualization    : {make_vis}")
    print(f"Skip existing    : {args.skip_existing}")
    print(f"Feature workers  : {args.feature_workers}")
    print(f"Prefetch frames  : {args.prefetch_frames}")
    print(f"Pipeline depth   : {args.pipeline_depth if args.pipeline_depth > 0 else 'auto'}")
    print(f"Max seconds      : {args.max_seconds}")
    print(f"Max frames       : {args.max_frames}")
    print()

    for i, (video, session_name, phase_name) in enumerate(jobs, start=1):
        print(f"[{i:4d}/{len(jobs):4d}] {session_name}/{phase_name}/{video.name}")

    # ----------------------------------------------------------------------
    # Expensive RTMW3D models are loaded exactly once for the whole batch.
    # ----------------------------------------------------------------------
    print("\n[Init] RTMW3D detector + pose models")
    estimator = RTMW3DEstimator(
        det_url=args.det_url,
        det_input_size=tuple(args.det_input_size),
        pose_url=args.pose_url,
        device=args.device,
        backend=args.backend,
    )
    print("[Init] models ready")

    success = 0
    skipped = 0
    failed = 0
    failures: list[tuple[str, str]] = []
    batch_start = time.time()

    for idx, (video, session_name, phase_name) in enumerate(jobs, start=1):
        print("\n" + "=" * 96)
        print(f"[{idx}/{len(jobs)}] {session_name}/{phase_name}/{video.name}")
        print("=" * 96)

        out_dir = direct_output if direct_output is not None else video.parent / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        base = video.stem
        out_json = out_dir / f"{base}_pose_rtmw3d.json"
        out_manifest = out_dir / f"{base}_pose_rtmw3d.manifest.json"

        if args.skip_existing and out_json.exists() and out_manifest.exists():
            print(f"[SKIP] {out_json}")
            skipped += 1
            continue

        try:
            process_video(
                str(video),
                output_dir=str(out_dir),
                estimator=estimator,
                det_score_thr=args.det_score_thr,
                min_det_area=args.min_det_area,
                pose_score_floor=args.pose_score_floor,
                float_digits=args.float_digits,
                compact=args.compact,
                device=args.device,
                backend=args.backend,
                vis=make_vis,
                max_seconds=args.max_seconds,
                max_frames=args.max_frames,
                skip_existing=False,
                feature_workers=max(0, int(args.feature_workers)),
                prefetch_frames=max(1, int(args.prefetch_frames)),
                pipeline_depth=(int(args.pipeline_depth) if int(args.pipeline_depth) > 0 else None),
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
    print(f"Elapsed : {elapsed:.1f} s")
    if success + skipped:
        print(f"Average : {elapsed / max(success + skipped, 1):.2f} s/video")
    if failures:
        print("\nFailures:")
        for video, err in failures:
            print(f"  - {video}: {err}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
