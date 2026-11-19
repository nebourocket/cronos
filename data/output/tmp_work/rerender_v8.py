"""
v8 可視化動画再レンダリング (解剖学的骨長制約版)
================================================
v7 でも消えなかった「持続的誤マッチ」(柵脚を後ろ足と誤認し続ける等)
を骨長の解剖学的制約で除外する。

決定的フィルタ:
  各骨の2D長 <= BONE_LEN_RATIO × 体軸長 (neck - tail_base)
  → 体から遠くに伸びる長い線はすべて描画されなくなる。

描画マスク (AND):
  1) スコア閾値            score > 0.30
  2) BBox ゲート           BBox + 0.5×短辺 以内
  3) 時間スパイク (2D)     メディアンから 0.35×BBox対角 以内
  4) 時間スパイク (3D)     メディアンから 0.5 以内
  5) 骨長制約 (v8)         両端が通った骨の 2D長 <= 1.2×体軸
描画位置は時間メディアン済み座標。
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter
from tqdm import tqdm

sys.path.insert(0, "/workspace/dev/cronos")
from raw_feature_fmpose3d_dog import (
    ANIMAL3D_BONES,
    NUM_JOINTS,
    draw_3d_skeleton_overlay,
    _BONE_COLORS,
    detect_cronos_root,
    detect_tmp_root,
)

# ---- v8 パラメータ ----
SCORE_MIN = 0.30
BBOX_MARGIN_RATIO = 0.5
SPIKE2D_RATIO = 0.35
SPIKE3D_LIMIT = 0.5
TEMPORAL_WINDOW = 9
BONE_LEN_RATIO = 1.2       # 骨の2D長は体軸の1.2倍まで (決定的フィルタ)
JOINT_NECK = 18            # neck (root)
JOINT_TAIL_BASE = 7        # tail_base


def rerender(json_path: str, video_path: str, output_mp4: str) -> None:
    print(f"\n[Re-render v8] {Path(json_path).name}")
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    meta = payload["meta"]
    frames = payload["frames"]
    n_frames = meta["total_frames"]
    width, height = int(meta["width"]), int(meta["height"])
    fps = float(meta.get("fps", 30.0))

    keypoints_2d = np.zeros((n_frames, NUM_JOINTS, 2), dtype=np.float32)
    scores_2d = np.zeros((n_frames, NUM_JOINTS), dtype=np.float32)
    poses_3d_world = np.zeros((n_frames, NUM_JOINTS, 3), dtype=np.float32)
    valid_mask = np.zeros(n_frames, dtype=bool)
    bboxes = [None] * n_frames

    for fr in frames:
        i = fr["frame_idx"]
        valid_mask[i] = bool(fr.get("is_valid", False))
        if fr.get("bbox") is not None:
            bboxes[i] = [float(v) for v in fr["bbox"]]
        for j, kp in enumerate(fr["keypoints_2d"]):
            keypoints_2d[i, j, 0] = kp["x"]
            keypoints_2d[i, j, 1] = kp["y"]
            scores_2d[i, j] = kp.get("score", 0.0)
        for j, kp in enumerate(fr["keypoints_3d_world"]):
            poses_3d_world[i, j, 0] = kp["x"]
            poses_3d_world[i, j, 1] = kp["y"]
            poses_3d_world[i, j, 2] = kp["z"]

    # 時間メディアン
    med2d = median_filter(keypoints_2d, size=(TEMPORAL_WINDOW, 1, 1))
    med3d = median_filter(poses_3d_world, size=(TEMPORAL_WINDOW, 1, 1))

    # BBox サイズ
    diag = np.full(n_frames, np.nan)
    short = np.full(n_frames, np.nan)
    for i, bb in enumerate(bboxes):
        if bb is not None:
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            diag[i] = (bw**2 + bh**2) ** 0.5
            short[i] = min(bw, bh)
    diag[:] = np.where(np.isnan(diag), np.nanmedian(diag), diag)
    short[:] = np.where(np.isnan(short), np.nanmedian(short), short)

    dist2d = np.linalg.norm(keypoints_2d - med2d, axis=2)
    dist3d = np.linalg.norm(poses_3d_world - med3d, axis=2)

    # Step 1: 関節レベルのマスク
    joint_ok = np.zeros((n_frames, NUM_JOINTS), dtype=bool)
    for i in range(n_frames):
        if not valid_mask[i]:
            continue
        scores = scores_2d[i]
        kps = keypoints_2d[i]
        bb = bboxes[i]
        ok = scores > SCORE_MIN
        if bb is not None:
            bx1, by1, bx2, by2 = bb
            limit = short[i] * BBOX_MARGIN_RATIO
            dx = np.maximum(np.maximum(bx1 - kps[:, 0], kps[:, 0] - bx2), 0.0)
            dy = np.maximum(np.maximum(by1 - kps[:, 1], kps[:, 1] - by2), 0.0)
            ok &= (dx**2 + dy**2) ** 0.5 <= limit
        ok &= dist2d[i] <= SPIKE2D_RATIO * diag[i]
        ok &= dist3d[i] <= SPIKE3D_LIMIT
        joint_ok[i] = ok

    # Step 2: 骨レベルのマスク (v8 の決定的フィルタ)
    bone_ok = np.zeros((n_frames, len(ANIMAL3D_BONES)), dtype=bool)
    body_axis = np.linalg.norm(
        med2d[:, JOINT_NECK, :] - med2d[:, JOINT_TAIL_BASE, :], axis=1
    )  # (N,)
    for bi, (j1, j2) in enumerate(ANIMAL3D_BONES):
        if not (joint_ok[:, j1] & joint_ok[:, j2]).any():
            continue
        blen = np.linalg.norm(med2d[:, j1, :] - med2d[:, j2, :], axis=1)
        # 体軸が極端に小さいフレームは骨長チェックをスキップ
        plausible = (blen <= BONE_LEN_RATIO * body_axis) | (body_axis < 15.0)
        bone_ok[:, bi] = joint_ok[:, j1] & joint_ok[:, j2] & plausible

    # 骨マスクを関節マスクへ還元 (どちらかの骨が生きていれば点は描く)
    joint_draw = np.zeros((n_frames, NUM_JOINTS), dtype=bool)
    for bi, (j1, j2) in enumerate(ANIMAL3D_BONES):
        joint_draw[:, j1] |= bone_ok[:, bi]
        joint_draw[:, j2] |= bone_ok[:, bi]

    total_bones = int(valid_mask.sum()) * len(ANIMAL3D_BONES)
    drawn_bones = int(bone_ok[valid_mask].sum())
    print(
        f"  描画ボーン: {drawn_bones}/{total_bones} ({100*drawn_bones/max(1,total_bones):.1f}%)"
        f" | score>{SCORE_MIN}, BBox+{BBOX_MARGIN_RATIO}x短辺, 骨長<={BONE_LEN_RATIO}x体軸"
    )

    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_mp4, fourcc, fps if fps > 0 else 30.0, (width, height))

    for i in tqdm(range(n_frames), desc="  v8 再レンダリング"):
        ret, frame = cap.read()
        if not ret:
            break

        is_valid = valid_mask[i]
        bbox = bboxes[i]

        if not is_valid:
            cv2.putText(
                frame,
                f"f={i:05d} | NO DOG DETECTED",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 220),
                2,
            )
            frame = draw_3d_skeleton_overlay(
                frame=frame,
                pose_3d_world=np.zeros((NUM_JOINTS, 3), dtype=np.float32),
                scores=np.zeros((NUM_JOINTS,), dtype=np.float32),
                origin_xy=(30, int(height * 0.42)),
                scale=float(height) * 0.22,
            )
            cv2.putText(
                frame,
                "3D: NO DATA",
                (30, int(height * 0.42) - int(height * 0.20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 220),
                1,
                cv2.LINE_AA,
            )
            out.write(frame)
            continue

        kps = med2d[i]
        pts_2d = []
        for j in range(NUM_JOINTS):
            px = int(np.clip(kps[j, 0], 0, width - 1))
            py = int(np.clip(kps[j, 1], 0, height - 1))
            pts_2d.append((px, py))

        if bbox is not None:
            cv2.rectangle(
                frame,
                (int(bbox[0]), int(bbox[1])),
                (int(bbox[2]), int(bbox[3])),
                (255, 180, 0),
                2,
            )

        for b_idx, (j1, j2) in enumerate(ANIMAL3D_BONES):
            if bone_ok[i, b_idx]:
                color = _BONE_COLORS[b_idx % len(_BONE_COLORS)]
                cv2.line(frame, pts_2d[j1], pts_2d[j2], color, 3)

        for j in range(NUM_JOINTS):
            if joint_draw[i, j]:
                cv2.circle(frame, pts_2d[j], 5, (255, 255, 255), -1)
                cv2.circle(frame, pts_2d[j], 3, (0, 0, 255), -1)

        cv2.putText(
            frame,
            f"f={i:05d} | FMPose3D Dog (26kp) | 2D + 3D Lifted",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 100),
            2,
        )

        frame = draw_3d_skeleton_overlay(
            frame=frame,
            pose_3d_world=poses_3d_world[i],
            scores=np.where(joint_draw[i], scores_2d[i], 0.0),
            origin_xy=(30, int(height * 0.42)),
            scale=float(height) * 0.22,
        )

        out.write(frame)

    cap.release()
    out.release()
    print(f"  [Output] v8 動画を保存しました: {output_mp4}")


def main():
    cronos_root = detect_cronos_root()
    tmp_root = detect_tmp_root()
    output_dir = cronos_root / "S001" / "PHASE1" / "output"

    targets = [
        ("0411camera_am_synced_V2-0001", "0411camera_am_synced_V2-0001.mp4"),
        ("0411_web_camera_am_synced_V1-0001", "0411_web_camera_am_synced_V1-0001.mp4"),
        ("zed_rgb_V3-0001", "zed_rgb_V3-0001.mp4"),
    ]

    for base, video_name in targets:
        json_path = output_dir / f"{base}_dog_pose_fmpose3d.json"
        video_path = cronos_root / "S001" / "PHASE1" / video_name
        out_mp4 = tmp_root / f"{base}_dog_pose_fmpose3d_vis_v8.mp4"
        if not json_path.exists():
            print(f"[skip] JSON not found: {json_path}")
            continue
        rerender(str(json_path), str(video_path), str(out_mp4))


if __name__ == "__main__":
    main()
