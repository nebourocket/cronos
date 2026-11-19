"""
犬ポーズ推定 最高精度パイプライン v2
====================================
ViTPose-Huge (APT-36K, 288x384) + YOLOX-X (640x640) による
単一犬の17キーポイント骨格抽出。

v2 改善点:
- 毎フレームYOLO犬検出で犬の存在を確認（人への誤反応を防止）
- BBoxアスペクト比フィルタ（犬=横長、人=縦長を識別）
- トラッカーとYOLO検出のIoU検証強化
- キーポイントスコアベース検証（低品質フレームをゼロ出力）
- 犬が検出されないフレームは確実にゼロ出力

アーキテクチャ:
- 検出器: YOLOX-X (640x640, COCO 80クラス) → class=16 (dog) フィルタ
- ポーズ推定: ViTPose-Huge (APT-36K, 288x384) — 動物ポーズ推定の最高精度モデル
- トラッキング: CSRT + YOLOX-X ハイブリッド（毎フレームYOLO検証付き）
- 後処理: 線形補間 + Savitzky-Golay 平滑化
- 出力: (N_frames, 17, 3) → [norm_x, norm_y, score] の正規化座標
"""
import os
import sys

if os.name == 'nt':
    base_site = os.path.join(sys.exec_prefix, "Lib", "site-packages")
    search_paths = [
        os.path.join(base_site, "nvidia", "cudnn", "bin"),
        os.path.join(base_site, "nvidia", "cublas", "bin"),
        os.path.join(base_site, "nvidia", "cuda_runtime", "bin"),
        os.path.join(base_site, "torch", "lib")
    ]
    for p in search_paths:
        if os.path.exists(p):
            try:
                os.add_dll_directory(p)
            except Exception:
                pass
            os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import scipy.signal
import scipy.interpolate


def compute_iou(box1, box2):
    """2つのBBox [x1, y1, x2, y2] のIoUを計算する。"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


def is_dog_like_aspect_ratio(bbox, min_ratio=0.4, max_ratio=3.5):
    """
    BBoxのアスペクト比が犬らしいか判定する。
    犬は横長（幅 > 高さ）or 正方形に近い。
    人は縦長（高さ >> 幅）。

    Args:
        bbox: [x1, y1, x2, y2]
        min_ratio: 幅/高さ の最小比率（これ以下は人の可能性が高い）
        max_ratio: 幅/高さ の最大比率（異常値排除）

    Returns:
        True: 犬らしいアスペクト比
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    if h <= 0 or w <= 0:
        return False
    ratio = w / h
    return min_ratio <= ratio <= max_ratio


def smooth_keypoints(poses, scores, score_thr=0.35, window_length=15, polyorder=3):
    """
    poses: (num_frames, 17, 2)
    scores: (num_frames, 17)
    低信頼度の点を補間し、Savitzky-Golayフィルタで時間軸に沿って平滑化する。
    window_length はフレーム数に応じて自動調整される。
    """
    num_frames, num_kps, _ = poses.shape
    smoothed_poses = poses.copy()

    # window_length をフレーム数に応じて動的調整（奇数に強制）
    effective_wl = min(window_length, num_frames)
    if effective_wl % 2 == 0:
        effective_wl -= 1
    effective_wl = max(effective_wl, polyorder + 2)
    if effective_wl % 2 == 0:
        effective_wl += 1

    for k in range(num_kps):
        # 信頼度が高いフレームを抽出
        valid_idx = np.where(scores[:, k] >= score_thr)[0]
        if len(valid_idx) < 2:
            continue

        # x, y それぞれについて線形補間
        x_vals = poses[valid_idx, k, 0]
        y_vals = poses[valid_idx, k, 1]

        # 補間関数作成 (外挿も許可)
        interp_x = scipy.interpolate.interp1d(valid_idx, x_vals, kind='linear', fill_value="extrapolate")
        interp_y = scipy.interpolate.interp1d(valid_idx, y_vals, kind='linear', fill_value="extrapolate")

        all_idx = np.arange(num_frames)
        interpolated_x = interp_x(all_idx)
        interpolated_y = interp_y(all_idx)

        # Savitzky-Golayフィルタで滑らかに
        if num_frames >= effective_wl:
            smoothed_x = scipy.signal.savgol_filter(interpolated_x, effective_wl, polyorder)
            smoothed_y = scipy.signal.savgol_filter(interpolated_y, effective_wl, polyorder)
        else:
            smoothed_x = interpolated_x
            smoothed_y = interpolated_y

        smoothed_poses[:, k, 0] = smoothed_x
        smoothed_poses[:, k, 1] = smoothed_y

    return smoothed_poses


class ViTPoseHugeAnimalEstimator:
    """
    ViTPose-Huge (APT-36K) を用いた最高精度の動物ポーズ推定器。

    rtmlib の Animal クラスを mode='performance' で初期化し、
    ViTPose-Huge (288x384) + YOLOX-X (640x640) を使用する。

    出力: 17キーポイント (AP-10K / APT-36K スキーマ)
    """

    NUM_JOINTS = 17

    # AP-10K 17 キーポイント定義
    KEYPOINTS = [
        "left_eye",       # 0
        "right_eye",      # 1
        "nose",           # 2
        "neck",           # 3
        "root_of_tail",   # 4
        "left_shoulder",  # 5
        "left_elbow",     # 6
        "left_front_paw", # 7
        "right_shoulder", # 8
        "right_elbow",    # 9
        "right_front_paw",# 10
        "left_hip",       # 11
        "left_knee",      # 12
        "left_back_paw",  # 13
        "right_hip",      # 14
        "right_knee",     # 15
        "right_back_paw", # 16
    ]

    # AP-10K 骨格接続
    BONES = [
        (0, 2), (1, 2),          # 目 → 鼻
        (2, 3),                  # 鼻 → 首
        (3, 5), (3, 8),          # 首 → 左右肩
        (5, 6), (6, 7),          # 左前脚
        (8, 9), (9, 10),         # 右前脚
        (3, 4),                  # 首 → 尾根（背骨）
        (4, 11), (4, 14),        # 尾根 → 左右股
        (11, 12), (12, 13),      # 左後脚
        (14, 15), (15, 16),      # 右後脚
    ]

    def __init__(self, device="cuda", backend="onnxruntime"):
        try:
            from rtmlib import Animal
        except ImportError:
            raise ImportError(
                "rtmlib がインストールされていません。\n"
                "  pip install rtmlib onnxruntime-gpu\n"
                "を実行してください。"
            )

        _dev = device if self._has_cuda() else "cpu"
        print(f"[ViTPoseHugeAnimalEstimator] mode='performance' で初期化中...")
        print(f"  ポーズ: ViTPose-Huge (APT-36K, 288x384)")
        print(f"  検出器: YOLOX-X (640x640)")
        print(f"  デバイス: {_dev}")

        # mode='performance' → ViTPose-Huge + YOLOX-X
        # det_categories=[16] → 犬のみ検出
        self.model = Animal(
            mode='performance',
            backend=backend,
            device=_dev,
            det_categories=[16],
            pose_input_size=(288, 384),
        )
        self.device_str = _dev
        print("  → 初期化完了。")

    @staticmethod
    def _has_cuda():
        try:
            import onnxruntime as ort
            return "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            return False

    def predict_frame(self, bgr_frame: np.ndarray, bboxes=None):
        """
        BGR フレーム1枚に対してポーズ推定を実行する。

        Returns:
            keypoints: (num_persons, 17, 2) のピクセル座標
            scores:    (num_persons, 17) の信頼度
        """
        if bboxes is not None:
            bboxes_arr = np.array(bboxes) if not isinstance(bboxes, np.ndarray) else bboxes
            keypoints, scores = self.model.pose_model(bgr_frame, bboxes=bboxes_arr)
        else:
            keypoints, scores = self.model(bgr_frame)
        return keypoints, scores

    def predict_frame_with_scores(self, bgr_frame: np.ndarray, bboxes=None,
                                   min_mean_score=0.10):
        """
        BGR フレーム1枚のポーズを [0,1] 正規化座標 + スコアで返す（犬1匹）。

        v2改善: min_mean_score でキーポイント平均スコアが低すぎる結果を棄却。
        これにより、人の体に無理やり動物キーポイントを推定した場合の
        低品質な結果を除外できる。

        Returns:
            pose_norm: (17, 2) — 正規化座標 [0,1]
            score_arr: (17,) — 各キーポイントの信頼度スコア
        """
        h, w = bgr_frame.shape[:2]
        kps, scores = self.predict_frame(bgr_frame, bboxes=bboxes)

        if kps is None or len(kps) == 0:
            return (np.zeros((self.NUM_JOINTS, 2), dtype=np.float32),
                    np.zeros((self.NUM_JOINTS,), dtype=np.float32))

        # 最大平均スコアの個体を選択
        mean_scores = scores.mean(axis=1)
        best = int(np.argmax(mean_scores))

        # v2: 平均スコアが低すぎる場合はゼロ出力（人への誤反応防止）
        if mean_scores[best] < min_mean_score:
            return (np.zeros((self.NUM_JOINTS, 2), dtype=np.float32),
                    np.zeros((self.NUM_JOINTS,), dtype=np.float32))

        pose = kps[best].astype(np.float32)
        score_arr = scores[best].astype(np.float32)

        # 正規化座標 [0, 1]
        pose[:, 0] /= w
        pose[:, 1] /= h
        pose = np.clip(pose, 0.0, 1.0)

        return pose, score_arr


def run_dog_pose_ultimate(video_path, output_npy, output_mp4=None, skip_vis=False,
                          estimator=None, yolo=None):
    """
    犬ポーズ推定の最高精度パイプライン v2。

    v2 改善点:
    - 毎フレームYOLO犬検出で犬の存在を確認
    - 犬が検出されないフレームはゼロ出力（人への追随を完全防止）
    - BBoxアスペクト比フィルタで人の縦長BBoxを排除
    - CSRTトラッカーとYOLO検出のIoU検証強化
    - キーポイントの平均スコア検証

    Step 1: YOLOv8x 毎フレーム犬検出 + CSRT ハイブリッドトラッキング
    Step 2: ViTPose-Huge (APT-36K) でポーズ推定（犬確認済みフレームのみ）
    Step 3: 時間軸平滑化 (補間 + Savitzky-Golay)
    Step 4: (任意) 可視化動画出力
    """
    from ultralytics import YOLO

    print("=" * 70)
    print("犬ポーズ推定 最高精度パイプライン v2")
    print("  (人への誤反応防止機能付き)")
    print("=" * 70)
    print(f"  モデル:     ViTPose-Huge (APT-36K, 288x384)")
    print(f"  検出器:     YOLOX-X (640x640)")
    print(f"  入力動画:   {video_path}")
    print("=" * 70)

    # --- モデル初期化 ---
    if estimator is None:
        estimator = ViTPoseHugeAnimalEstimator(device="cuda")

    # YOLOv8x で犬検出
    if yolo is None:
        from ultralytics import YOLO
        weight_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "..", "weights", "yolov8x.pt")
        if not os.path.exists(weight_path):
            weight_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "weights", "yolov8x.pt")
        yolo = YOLO(weight_path)

    # --- Step 1: 毎フレームYOLO犬検出 + CSRT ハイブリッドトラッキング ---
    print("\n--- Step 1: YOLOv8x 毎フレーム犬検出 + CSRT ハイブリッドトラッキング ---")
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  解像度={width}x{height}, FPS={fps:.2f}, 総フレーム数={num_frames}")

    tracker = None
    tracked_bboxes = []
    dog_detected_flags = []  # v2: 各フレームでYOLOが犬を検出したかどうか

    # v3: YOLO検出の間引き間隔（精度と速度のバランス）
    # 毎フレームだと遅すぎるので、5フレームに1回YOLO + CSRTで補間
    # v3: 「連続取得」優先のため間隔を 5 → 2 に短縮
    YOLO_INTERVAL = 2
    # v3: YOLO検出の信頼度閾値 (さらに緩和: 0.15 → 0.05)
    YOLO_CONF_THRESHOLD = 0.05
    # v3: YOLO検出の高信頼度閾値（トラッカーを更新するかの判定）
    #   (緩和: 0.30 → 0.10。低信頼でもトラッカー更新を許す)
    YOLO_HIGH_CONF = 0.10
    # v3: 犬が連続して検出されない場合にゼロ出力に切り替えるフレーム数
    #   (緩和: 15 → 90。5秒以上見失わない限り追従を続ける)
    MAX_NO_DOG_FRAMES = 90

    last_yolo_dog_frame = -1  # 最後にYOLOで犬を検出したフレーム
    consecutive_no_dog = 0     # 犬未検出の連続フレーム数

    for frame_idx in tqdm(range(num_frames), desc="Tracking"):
        ret, frame = cap.read()
        if not ret:
            break

        yolo_bbox = None
        best_conf = 0.0
        dog_found_this_frame = False

        # v2: YOLO_INTERVALごとに犬検出（毎フレームではなく間引き）
        run_yolo = (frame_idx % YOLO_INTERVAL == 0) or (tracker is None) or \
                   (consecutive_no_dog > MAX_NO_DOG_FRAMES // 2)

        if run_yolo:
            yolo_res = yolo.predict(frame, verbose=False,
                                     conf=YOLO_CONF_THRESHOLD, classes=[16])
            for box in yolo_res[0].boxes:
                conf = float(box.conf[0])
                bbox_candidate = box.xyxy[0].tolist()

                # v2.2: アスペクト比チェック — 人の縦長BBoxを排除（さらに緩める）
                if not is_dog_like_aspect_ratio(bbox_candidate, min_ratio=0.20, max_ratio=4.0):
                    continue

                if conf > best_conf:
                    best_conf = conf
                    yolo_bbox = bbox_candidate

            if yolo_bbox is not None:
                dog_found_this_frame = True
                last_yolo_dog_frame = frame_idx
                consecutive_no_dog = 0
            else:
                consecutive_no_dog += 1

        # v2: 犬が長期間検出されていない場合、トラッカーをリセット
        if consecutive_no_dog > MAX_NO_DOG_FRAMES:
            tracker = None

        # トラッカーの更新
        if tracker is not None:
            success, trk_box = tracker.update(frame)
            if success:
                tx, ty, tw, th = trk_box
                current_bbox = [tx, ty, tx + tw, ty + th]

                # v2.2: トラッカーBBoxのアスペクト比チェック（さらに緩める）
                if not is_dog_like_aspect_ratio(current_bbox, min_ratio=0.20, max_ratio=4.5):
                    # 人っぽいBBoxに追随してしまった → リセット
                    tracker = None
                    if yolo_bbox is not None:
                        tracker = cv2.TrackerCSRT_create()
                        tracker.init(frame, (
                            int(yolo_bbox[0]), int(yolo_bbox[1]),
                            int(yolo_bbox[2] - yolo_bbox[0]),
                            int(yolo_bbox[3] - yolo_bbox[1])
                        ))
                        current_bbox = yolo_bbox
                    else:
                        current_bbox = None
                elif yolo_bbox is not None and best_conf > YOLO_HIGH_CONF:
        # v3: 検証 — トラッカーとYOLO検出が一致するか確認
                    iou = compute_iou(current_bbox, yolo_bbox)
                    if iou > 0.05:
                        # 一致 → YOLO検出でトラッカーを更新
                        tracker = cv2.TrackerCSRT_create()
                        tracker.init(frame, (
                            int(yolo_bbox[0]), int(yolo_bbox[1]),
                            int(yolo_bbox[2] - yolo_bbox[0]),
                            int(yolo_bbox[3] - yolo_bbox[1])
                        ))
                        current_bbox = yolo_bbox
                    elif iou < 0.05:
                        # v2: IoUがほぼゼロ → トラッカーが犬以外に追随している可能性
                        # YOLO検出を優先
                        tracker = cv2.TrackerCSRT_create()
                        tracker.init(frame, (
                            int(yolo_bbox[0]), int(yolo_bbox[1]),
                            int(yolo_bbox[2] - yolo_bbox[0]),
                            int(yolo_bbox[3] - yolo_bbox[1])
                        ))
                        current_bbox = yolo_bbox
            else:
                # トラッカー追尾失敗
                if yolo_bbox is None and run_yolo:
                    # YOLOでも犬未検出 → 再検出を試みる
                    yolo_res = yolo.predict(frame, verbose=False,
                                             conf=YOLO_CONF_THRESHOLD, classes=[16])
                    for box in yolo_res[0].boxes:
                        conf = float(box.conf[0])
                        bbox_candidate = box.xyxy[0].tolist()
                        if is_dog_like_aspect_ratio(bbox_candidate) and conf > best_conf:
                            best_conf = conf
                            yolo_bbox = bbox_candidate

                if yolo_bbox is not None:
                    tracker = cv2.TrackerCSRT_create()
                    tracker.init(frame, (
                        int(yolo_bbox[0]), int(yolo_bbox[1]),
                        int(yolo_bbox[2] - yolo_bbox[0]),
                        int(yolo_bbox[3] - yolo_bbox[1])
                    ))
                    current_bbox = yolo_bbox
                    dog_found_this_frame = True
                else:
                    tracker = None
                    current_bbox = None
        else:
            # トラッカーなし → YOLO検出から初期化
            if yolo_bbox is not None:
                tracker = cv2.TrackerCSRT_create()
                tracker.init(frame, (
                    int(yolo_bbox[0]), int(yolo_bbox[1]),
                    int(yolo_bbox[2] - yolo_bbox[0]),
                    int(yolo_bbox[3] - yolo_bbox[1])
                ))
                current_bbox = yolo_bbox
                dog_found_this_frame = True
            else:
                current_bbox = None

        # v2: 犬が検出されないフレームは None を記録
        tracked_bboxes.append(current_bbox)
        dog_detected_flags.append(dog_found_this_frame or
                                   (current_bbox is not None and
                                    consecutive_no_dog <= MAX_NO_DOG_FRAMES))

    cap.release()

    valid_count = sum(1 for b in tracked_bboxes if b is not None)
    print(f"  トラッキング完了: {len(tracked_bboxes)} フレーム")
    print(f"  犬検出フレーム: {valid_count}/{len(tracked_bboxes)} "
          f"({100*valid_count/max(1,len(tracked_bboxes)):.1f}%)")

    # --- Step 2: ViTPose-Huge でポーズ推定（犬検出済みフレームのみ） ---
    print("\n--- Step 2: ViTPose-Huge (APT-36K, 288x384) でポーズ推定 ---")
    print("  (犬が検出されたフレームのみ推定、それ以外はゼロ出力)")
    cap = cv2.VideoCapture(video_path)
    raw_poses = []
    raw_scores = []
    zero_frames = 0

    for i in tqdm(range(len(tracked_bboxes)), desc="Pose Estimation"):
        ret, frame = cap.read()
        if not ret:
            break

        bbox = tracked_bboxes[i]

        # v2: BBoxがNone（犬未検出）の場合はゼロ出力
        if bbox is None:
            raw_poses.append(np.zeros((estimator.NUM_JOINTS, 2), dtype=np.float32))
            raw_scores.append(np.zeros((estimator.NUM_JOINTS,), dtype=np.float32))
            zero_frames += 1
            continue

        # マージン30%追加（柵の向こうでも全体が見えるように）
        margin = 0.30
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        bx1 = max(0, x1 - bw * margin)
        by1 = max(0, y1 - bh * margin)
        bx2 = min(width, x2 + bw * margin)
        by2 = min(height, y2 + bh * margin)

        pose_norm, score_arr = estimator.predict_frame_with_scores(
            frame, bboxes=[[bx1, by1, bx2, by2]],
            min_mean_score=0.02  # v3: 閾値を大幅緩和 (0.10 → 0.02)
        )

        raw_poses.append(pose_norm)
        raw_scores.append(score_arr)

    cap.release()
    raw_poses = np.array(raw_poses)   # (N, 17, 2)
    raw_scores = np.array(raw_scores) # (N, 17)
    print(f"  ポーズ推定完了: {raw_poses.shape}")
    print(f"  ゼロ出力フレーム数: {zero_frames} "
          f"({100*zero_frames/max(1,len(tracked_bboxes)):.1f}%)")

    # --- Step 3: 時間軸平滑化 ---
    print("\n--- Step 3: 時間軸平滑化 (補間 + Savitzky-Golay) ---")
    smoothed_poses = smooth_keypoints(
        raw_poses, raw_scores,
        score_thr=0.10,      # v3: 低スコア点も補間に活用 (0.3 → 0.10)
        window_length=21,
        polyorder=3,
    )

    # v2: ゼロ出力フレーム（犬未検出）は平滑化後もゼロに戻す
    for i in range(len(tracked_bboxes)):
        if tracked_bboxes[i] is None or raw_scores[i].max() == 0:
            smoothed_poses[i] = 0.0

    # 保存: (N, 17, 3) = [norm_x, norm_y, score]
    save_data = np.concatenate([smoothed_poses, raw_scores[:, :, np.newaxis]], axis=2)
    np.save(output_npy, save_data)
    print(f"  保存完了: {output_npy} (shape={save_data.shape})")

    # --- Step 4: 可視化 ---
    if skip_vis or output_mp4 is None:
        print(f"\nDONE! Saved to {output_npy}")
        return save_data

    print(f"\n--- Step 4: 可視化動画出力 ---")
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_mp4, fourcc, fps if fps > 0 else 30, (width, height))

    for i in tqdm(range(len(smoothed_poses)), desc="Rendering"):
        ret, frame = cap.read()
        if not ret:
            break

        pose = smoothed_poses[i]
        scores = raw_scores[i]

        # v2: スケルトンが全ゼロ（犬未検出フレーム）の場合、
        # "NO DOG" 表示を追加
        if scores.max() == 0:
            cv2.putText(frame, "NO DOG DETECTED", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
            out.write(frame)
            continue

        pixel_points = []
        for pt in pose:
            px = int(np.clip(pt[0] * width, 0, width - 1))
            py = int(np.clip(pt[1] * height, 0, height - 1))
            pixel_points.append((px, py))

        # 骨格描画
        for bone in ViTPoseHugeAnimalEstimator.BONES:
            pt1 = pixel_points[bone[0]]
            pt2 = pixel_points[bone[1]]
            s1 = scores[bone[0]]
            s2 = scores[bone[1]]
            if s1 > 0.3 and s2 > 0.3:
                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

        # キーポイント描画（スコアに応じた色）
        for idx, (pt, sc) in enumerate(zip(pixel_points, scores)):
            if sc > 0.3:
                # スコアが高いほど緑→黄色、低いと赤
                g = int(min(255, sc * 255))
                r = int(min(255, (1 - sc) * 255))
                color = (0, g, r) if idx != 2 else (0, 255, 255)  # 鼻は黄色
                cv2.circle(frame, pt, 5, color, -1)

        # v2: BBox描画（デバッグ用）
        bbox = tracked_bboxes[i]
        if bbox is not None:
            cv2.rectangle(frame,
                         (int(bbox[0]), int(bbox[1])),
                         (int(bbox[2]), int(bbox[3])),
                         (255, 200, 0), 1)

        out.write(frame)

    cap.release()
    out.release()
    print(f"DONE! Saved to {output_mp4}")
    return save_data


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="犬ポーズ推定 最高精度パイプライン v2")
    parser.add_argument("video_path", help="入力動画パス")
    parser.add_argument("--output_npy", default=None)
    parser.add_argument("--output_mp4", default=None)
    parser.add_argument("--skip_vis", action="store_true")
    args = parser.parse_args()

    if args.output_npy is None:
        base = os.path.splitext(os.path.basename(args.video_path))[0]
        out_dir = os.path.join(os.path.dirname(args.video_path), "output")
        os.makedirs(out_dir, exist_ok=True)
        args.output_npy = os.path.join(out_dir, f"{base}_dog_pose_vitpose_huge.npy")

    run_dog_pose_ultimate(
        args.video_path,
        args.output_npy,
        output_mp4=args.output_mp4,
        skip_vis=args.skip_vis,
    )
