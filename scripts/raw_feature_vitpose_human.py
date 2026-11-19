import cv2
import numpy as np
import os
import json
import torch


class SimplePoseTracker:
    """トラッカー: IoU + 重心距離の2段階マッチング。画像サイズに応じた動的距離閾値。"""
    def __init__(self, max_age=10, iou_threshold=0.2, max_distance_ratio=0.15):
        self.max_age = max_age
        self.iou_threshold = iou_threshold
        self.max_distance_ratio = max_distance_ratio  # 画像対角線に対する比率
        self.tracks = {}
        self.next_id = 1
        self.image_width = None
        self.image_height = None

    @staticmethod
    def _get_bbox(keypoints, scores, img_w, img_h):
        """キーポイント(ピクセル座標)からバウンディングボックスを計算。"""
        valid_x, valid_y = [], []
        for kp, sc in zip(keypoints, scores):
            if sc > 0.1 and 0 <= kp[0] < img_w and 0 <= kp[1] < img_h:
                valid_x.append(kp[0])
                valid_y.append(kp[1])
        if len(valid_x) < 2:
            return None
        margin_x = (max(valid_x) - min(valid_x)) * 0.15
        margin_y = (max(valid_y) - min(valid_y)) * 0.15
        return (
            max(0, min(valid_x) - margin_x),
            max(0, min(valid_y) - margin_y),
            min(img_w, max(valid_x) + margin_x),
            min(img_h, max(valid_y) + margin_y),
        )

    @staticmethod
    def _compute_iou(bbox_a, bbox_b):
        if bbox_a is None or bbox_b is None:
            return 0.0
        ax1, ay1, ax2, ay2 = bbox_a
        bx1, by1, bx2, by2 = bbox_b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def set_image_size(self, width, height):
        self.image_width = width
        self.image_height = height

    def update(self, keypoints, scores):
        if self.image_width is None or self.image_height is None:
            return []

        img_w, img_h = self.image_width, self.image_height
        diag = np.sqrt(img_w**2 + img_h**2)
        max_dist = diag * self.max_distance_ratio

        # 現在フレームの bbox と重心を計算
        current_bboxes = []
        current_centroids = []
        for kp, sc in zip(keypoints, scores):
            bbox = self._get_bbox(kp, sc, img_w, img_h)
            current_bboxes.append(bbox)
            valid_kp = kp[sc > 0.1]
            if len(valid_kp) > 0:
                centroid = np.mean(valid_kp, axis=0)
            else:
                centroid = np.mean(kp, axis=0)
            current_centroids.append(centroid)

        if len(current_centroids) == 0:
            for tid in list(self.tracks.keys()):
                self.tracks[tid]['age'] += 1
                if self.tracks[tid]['age'] > self.max_age:
                    del self.tracks[tid]
            return self.get_active_tracks()

        active_ids = list(self.tracks.keys())

        # トラックが無い場合 → すべて新規ID
        if len(active_ids) == 0:
            for i in range(len(keypoints)):
                self.tracks[self.next_id] = {
                    'centroid': current_centroids[i],
                    'bbox': current_bboxes[i],
                    'age': 0,
                    'keypoints': keypoints[i],
                    'scores': scores[i],
                }
                self.next_id += 1
            return self.get_active_tracks()

        assigned_det = set()
        assigned_tracks = set()

        # Stage 1: IoU マッチング
        iou_candidates = []
        for r, tid in enumerate(active_ids):
            tr_bbox = self.tracks[tid].get('bbox')
            if tr_bbox is None:
                continue
            for c in range(len(keypoints)):
                if current_bboxes[c] is None:
                    continue
                iou = self._compute_iou(tr_bbox, current_bboxes[c])
                if iou >= self.iou_threshold:
                    iou_candidates.append((iou, r, c))
        iou_candidates.sort(key=lambda x: -x[0])

        for iou, r, c in iou_candidates:
            tid = active_ids[r]
            if tid not in assigned_tracks and c not in assigned_det:
                self._update_track(tid, c, current_centroids, current_bboxes,
                                   keypoints, scores)
                assigned_det.add(c)
                assigned_tracks.add(tid)

        # Stage 2: 重心距離マッチング（IoU未マッチの残り）
        dist_candidates = []
        for r, tid in enumerate(active_ids):
            if tid in assigned_tracks:
                continue
            tr_cent = self.tracks[tid]['centroid']
            for c in range(len(keypoints)):
                if c in assigned_det:
                    continue
                dist = np.linalg.norm(tr_cent - current_centroids[c])
                if dist <= max_dist:
                    dist_candidates.append((dist, r, c))
        dist_candidates.sort(key=lambda x: x[0])

        for dist, r, c in dist_candidates:
            tid = active_ids[r]
            if tid not in assigned_tracks and c not in assigned_det:
                self._update_track(tid, c, current_centroids, current_bboxes,
                                   keypoints, scores)
                assigned_det.add(c)
                assigned_tracks.add(tid)

        # 未マッチの検出 → 新規ID
        for i in range(len(keypoints)):
            if i not in assigned_det:
                self.tracks[self.next_id] = {
                    'centroid': current_centroids[i],
                    'bbox': current_bboxes[i],
                    'age': 0,
                    'keypoints': keypoints[i],
                    'scores': scores[i],
                }
                self.next_id += 1

        # 未マッチのトラック → age 増加
        for tid in active_ids:
            if tid not in assigned_tracks:
                self.tracks[tid]['age'] += 1
                if self.tracks[tid]['age'] > self.max_age:
                    del self.tracks[tid]

        return self.get_active_tracks()

    def _update_track(self, tid, det_idx, centroids, bboxes, keypoints, scores):
        self.tracks[tid]['centroid'] = centroids[det_idx]
        self.tracks[tid]['bbox'] = bboxes[det_idx]
        self.tracks[tid]['keypoints'] = keypoints[det_idx]
        self.tracks[tid]['scores'] = scores[det_idx]
        self.tracks[tid]['age'] = 0

    def get_active_tracks(self):
        return [{
            'track_id': tid,
            'keypoints': self.tracks[tid]['keypoints'],
            'scores': self.tracks[tid]['scores'],
            'age': self.tracks[tid]['age'],
        } for tid in sorted(self.tracks.keys())]


def extract_pose_vitpose(video_path, output_dir=None, target_fps=None,
                         max_people=2, score_threshold=0.5, pose_estimator=None):
    """
    rtmlib (Custom) を用いて、マルチパーソンの骨格データ (最高精度 ViTPose-L) を抽出します。

    Parameters
    ----------
    video_path : str
        入力動画パス
    output_dir : str or None
        出力ディレクトリ (None=動画と同じフォルダの output/)
    target_fps : float or None
        処理フレームレート (None=元のfps)
    max_people : int
        最大検出人数
    score_threshold : float
        キーポイント信頼度閾値 (描画/保存フィルタ用。低いほど多くのキーポイントを保持, 0.3〜0.5推奨)
    """
    try:
        from rtmlib import Custom
    except ImportError:
        raise ImportError(
            "rtmlib がインストールされていません。"
            "'pip install rtmlib onnxruntime-gpu' を実行してください。"
        )

    print(f"[{video_path}] ViTPose-L マルチパーソン骨格抽出を開始します...")
    print(f"  score_threshold={score_threshold}, max_people={max_people}")

    device = 'cuda'

    # --- 推論エンジン ---
    if pose_estimator is None:
        # det_class='YOLOX' を明示指定して検出器を有効化 (デフォルトNoneだと起動しない)
        pose_estimator = Custom(
            det_class='YOLOX',
            det='https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip',
            det_input_size=(640, 640),
            pose='https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/onnx/coco/vitpose-l-coco.onnx',
            pose_class='ViTPose',
            pose_input_size=(192, 256),
            to_openpose=False,
            backend='onnxruntime',
            device=device,
        )

    # --- 動画オープン ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"動画を開けませんでした: {video_path}")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  解像度={width}x{height}, FPS={original_fps:.2f}, 総フレーム数={total_frames}")

    if target_fps is None or target_fps <= 0:
        target_fps = original_fps
    frame_interval = int(round(original_fps / target_fps)) if original_fps > 0 else 1
    frame_interval = max(1, frame_interval)

    # --- トラッカー (画像サイズに応じて動的調整) ---
    tracker = SimplePoseTracker(
        max_age=10,
        iou_threshold=0.2,
        max_distance_ratio=0.15,  # 画像対角線の15%
    )
    tracker.set_image_size(width, height)

    # --- メインループ ---
    results_list = []
    frame_idx = 0
    processed_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / original_fps if original_fps > 0 else 0.0

            # 推論
            keypoints, scores = pose_estimator(frame)

            if keypoints is None or len(keypoints) == 0:
                keypoints = np.empty((0, 17, 2), dtype=np.float32)
                scores = np.empty((0, 17), dtype=np.float32)

            tracked_persons = tracker.update(keypoints, scores)

            people = []
            for t_person in tracked_persons:
                kp_person = t_person['keypoints']
                sc_person = t_person['scores']

                person_kps = []
                for j in range(len(kp_person)):
                    x, y = float(kp_person[j][0]), float(kp_person[j][1])
                    s = float(sc_person[j])
                    norm_x = x / width if width > 0 else 0
                    norm_y = y / height if height > 0 else 0
                    person_kps.append([norm_x, norm_y, s])

                people.append({
                    "track_id": t_person['track_id'],
                    "age": t_person['age'],
                    "keypoints": person_kps,
                })

            if len(people) > max_people:
                people = people[:max_people]

            results_list.append({
                "frame_idx": frame_idx,
                "timestamp_sec": timestamp,
                "people": people,
            })

            processed_frames += 1
            if processed_frames % 100 == 0:
                print(f"  進捗: {processed_frames}フレーム処理 "
                      f"(frame {frame_idx}/{total_frames}) "
                      f"検出人数={len(people)}")

        frame_idx += 1

    cap.release()

    # --- 保存 ---
    if output_dir is None:
        video_dir = os.path.dirname(video_path)
        output_dir = os.path.join(video_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join(output_dir, f"{base}_pose_vitpose.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_list, f, indent=2, ensure_ascii=False)

    print(f"保存完了 (ViTPose-L, {processed_frames}フレーム): {output_path}")
    return results_list


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ViTPose-L マルチパーソン骨格抽出")
    parser.add_argument("video_path", help="入力動画パス")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--target_fps", type=float, default=None)
    parser.add_argument("--max_people", type=int, default=2)
    args = parser.parse_args()

    extract_pose_vitpose(
        args.video_path,
        output_dir=args.output_dir,
        target_fps=args.target_fps,
        max_people=args.max_people,
    )
