"""
v6 可視化動画再レンダリング スクリプト
======================================
既存の fmpose3d JSON (2D座標+スコア+3Dワールド座標) を読み込み、
v6 の堅牢描画設定 (RENDER_MIN_SCORE=0.30 + BBox外れマスク) で
可視化動画だけを再生成する。

GPU 推論は不要。数分で完了する。
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# パイプライン本体から描画関数と定数を再利用
sys.path.insert(0, "/workspace/dev/cronos")
import raw_feature_fmpose3d_dog as rfp
from raw_feature_fmpose3d_dog import (
    ANIMAL3D_BONES,
    ANIMAL3D_KEYPOINTS,
    NUM_JOINTS,
    RENDER_MIN_SCORE,
    BBOX_OUTLIER_MARGIN,
    draw_3d_skeleton_overlay,
    _BONE_COLORS,
    detect_cronos_root,
    detect_tmp_root,
)

# 描画マスク: スコア閾値 + BBox 外れ検出
def build_draw_mask(kps, scores, bbox, width, height):
    """フレーム1枚分の描画可否マスクを返す"""
    draw_ok = scores > RENDER_MIN_SCORE
    if bbox is not None:
        bx1, by1, bx2, by2 = bbox
        bw, bh = bx2 - bx1, by2 - by1
        for j in range(NUM_JOINTS):
            dx = max(bx1 - kps[j, 0], 0, kps[j, 0] - bx2)
            dy = max(by1 - kps[j, 1], 0, kps[j, 1] - by2)
            if (dx**2 + dy**2) ** 0.5 > min(bw, bh) * BBOX_OUTLIER_MARGIN:
                draw_ok[j] = False
    return draw_ok


def rerender(json_path: str, video_path: str, output_mp4: str) -> None:
    print(f"\n[Re-render] {Path(json_path).name}")
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    meta = payload["meta"]
    frames = payload["frames"]
    n_frames = meta["total_frames"]
    width, height = int(meta["width"]), int(meta["height"])
    fps = float(meta.get("fps", 30.0))

    # 配列へ復元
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

    # マスク統計 (どれだけ描画が減るか)
    total_kp = 0
    drawn_kp = 0
    for i in range(n_frames):
        if not valid_mask[i]:
            continue
        draw_ok = build_draw_mask(
            keypoints_2d[i], scores_2d[i], bboxes[i], width, height
        )
        total_kp += NUM_JOINTS
        drawn_kp += int(draw_ok.sum())
    print(
        f"  描画キーポイント: {drawn_kp}/{total_kp} "
        f"({100*drawn_kp/max(1,total_kp):.1f}%) | 閾値 score>{RENDER_MIN_SCORE}, BBox margin x{BBOX_OUTLIER_MARGIN}"
    )

    # レンダリング
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_mp4, fourcc, fps if fps > 0 else 30.0, (width, height))

    for i in tqdm(range(n_frames), desc="  v6 再レンダリング"):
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

        kps = keypoints_2d[i]
        scores = scores_2d[i]
        pts_2d = []
        for j in range(NUM_JOINTS):
            px = int(np.clip(kps[j, 0], 0, width - 1))
            py = int(np.clip(kps[j, 1], 0, height - 1))
            pts_2d.append((px, py))

        draw_ok = build_draw_mask(kps, scores, bbox, width, height)

        if bbox is not None:
            cv2.rectangle(
                frame,
                (int(bbox[0]), int(bbox[1])),
                (int(bbox[2]), int(bbox[3])),
                (255, 180, 0),
                2,
            )

        for b_idx, (j1, j2) in enumerate(ANIMAL3D_BONES):
            if draw_ok[j1] and draw_ok[j2]:
                color = _BONE_COLORS[b_idx % len(_BONE_COLORS)]
                cv2.line(frame, pts_2d[j1], pts_2d[j2], color, 3)

        for j in range(NUM_JOINTS):
            if draw_ok[j]:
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
            scores=np.where(draw_ok, scores, 0.0),
            origin_xy=(30, int(height * 0.42)),
            scale=float(height) * 0.22,
        )

        out.write(frame)

    cap.release()
    out.release()
    print(f"  [Output] v6 動画を保存しました: {output_mp4}")


def main():
    cronos_root = detect_cronos_root()
    tmp_root = detect_tmp_root()
    output_dir = cronos_root / "S001" / "PHASE1" / "output"

    targets = [
        (
            "0411_web_camera_am_synced_V1-0001",
            "0411_web_camera_am_synced_V1-0001.mp4",
        ),
        (
            "0411camera_am_synced_V2-0001",
            "0411camera_am_synced_V2-0001.mp4",
        ),
        (
            "zed_rgb_V3-0001",
            "zed_rgb_V3-0001.mp4",
        ),
    ]

    for base, video_name in targets:
        json_path = output_dir / f"{base}_dog_pose_fmpose3d.json"
        video_path = cronos_root / "S001" / "PHASE1" / video_name
        out_mp4 = tmp_root / f"{base}_dog_pose_fmpose3d_vis_v6.mp4"
        if not json_path.exists():
            print(f"[skip] JSON not found: {json_path}")
            continue
        rerender(str(json_path), str(video_path), str(out_mp4))


if __name__ == "__main__":
    main()
