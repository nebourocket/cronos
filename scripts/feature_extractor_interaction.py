"""
CRONOS 犬-ヒト インタラクション特徴量抽出器 (interaction)
==========================================================

犬とヒトが「いつ・どちらから・どう関わったか」を、人が読んで意味の分かる
特徴量として取り出し、Excel にまとめます。機械学習はここでは行いません。

処理の流れ
----------
::

    [1] 読み込み       webcamera の動画 1 本に対応する 3 ファイルを組にする
                       (犬 FMPose3D JSON / ヒト RTMW3D JSON / 同じカメラの WAV)
          ↓
    [2] 10 Hz 時系列   全モダリティを 0.1 秒刻みの共通時間軸にそろえる
          ↓
    [3] 参加者の選別   RTMW3D の track_id のうち、どれが参加者かをフレームごとに決める
                       (track_id は時々入れ替わるため)
          ↓
    [4] 相互作用の時系列 距離・注視・接近・発話・吠え など (1 列 = 1 つの意味)
          ↓
    [5] イベント       「近接」「接触」「発話」などの区間 (開始・終了)
          ↓
    [6] 特徴量         フェーズごとの割合・回数・反応時間
          ↓
    [7] 時系列解析     同じ 10 Hz 時系列から、時間の流れを読む特徴量を足す → Excel
                       (横方向の迷い / 序盤と変化 / 状態遷移 /
                        同期 / 先導・追従 / 人の動き出し)
          ↓  (ここから下は全フェーズがそろってから)
    [9] 座った後の発話 参加者が座った後に喋っているか (GoPro か壁カメラの声) と、
                       何を言ったか (OpenAI Whisper の文字起こし → 気を引く言葉)
          ↓
    [8] K-Means の状態 モダリティごとに動画の 1 フレームずつ K-Means で状態に分け、
                       状態の番号の並びを時系列として読む (全フェーズに 1 回だけ当てはめる)

何を測ろうとしているか
----------------------
問いは「迂回課題で成功する犬と失敗する犬では、人との関わり方がどう違うか」です。
試行全体の要約 (他の抽出器) では人の影響が平均化されて見えなかったので、ここでは
**犬が人をどう使うか / 人の働きかけに犬がどう応じるか** を、1 フェーズ 1 行の
読める量にします。人は参加者 (実験の対象者, 列名の ``par``) だけを扱います。

    知りたいこと                特徴量 (列名)
    犬はどれだけ動いたか        dog_moving_ratio, dog_loco_speed_median, dog_limb_speed_median
    参加者はどうしていたか      par_seated_ratio, par_moving_ratio, par_limb_speed_median
    犬は参加者のそばにいたか    dist_dog_par_median / _min, near_par_ratio, first_near_par_sec
    犬は参加者の手に触れたか    contact_par_ratio, contact_par_per_min, first_contact_par_sec
    犬は参加者を見ていたか      dog_gaze_par_ratio (頭の向きと参加者への方向の差 < 30°)
    どちらから近づいたか        dog_approach_par_per_min (犬から), par_approach_dog_per_min (参加者から)
    どちらが先に動くか          lead_lag_par_to_dog_sec / _corr (移動速度の相互相関のずれ。最初の 40 秒・±30 秒)
    声のやり取り                speech_ratio / _per_min, dog_vocal_ratio / _per_min
    話しかけに犬は応じたか      speech_to_dog_gaze_* / speech_to_dog_move_* (反応時間と 2 秒以内の割合),
                                speech_locked_dog_speed_change (発話の前後の犬の速度の差)
    吠えに人は応じたか          dog_vocal_to_speech_latency_median
    話しかけで犬の体が動くか    speech_locked_dog_acc_change, dog_acc_speech_logratio, speech_to_dog_acc_burst_*,
                                speech_to_dog_acc_lag_sec / _corr (犬の背中の Movella DOT の加速度)
    話しかけで犬の心拍が変わるか speech_locked_dog_hr_change, dog_hr_speech_logratio, speech_to_dog_hr_lag_sec / _corr
                                (犬の心電図 Faros 180 の心拍数)
    犬が動くと参加者が緊張するか dog_acc_burst_locked_par_eda_change, par_eda_dog_acc_burst_logratio,
                                dog_acc_to_par_eda_lag_sec / _corr (参加者の手首の Empatica の皮膚電位 EDA)
    H1 行き詰まると人を頼るか   stop_to_par_gaze_quick_rate / _latency_median, dog_hr_look_still_logratio
    H2 人の緊張が犬にうつるか   par_eda_to_dog_hr_lag_sec / _corr, ts_granger_par_eda_*_dog_hr_*,
                                par_eda_rise_locked_dog_hr_change, par_hr_to_dog_hr_lag_sec / _corr
    H3 見られたら人が応えるか   dog_gaze_to_speech_quick_rate / _latency_median, speech_rate_after_dog_gaze_ratio
    参加者の話しかけ方          par_voice_ratio, par_f0_median_st / _iqr_st, par_voice_level_db,
                                par_voice_locked_dog_speed_change, par_high_pitch_dog_speed_diff,
                                par_voice_to_dog_speed_lag_sec / _corr (GoPro，無ければ壁カメラ)
    デモ中に犬は参加者を見たか  dog_gaze_par_demo_ratio (参加者が動き出してから座るまで)
    犬の姿勢 (3D)               dog_nose_height_median / _iqr, dog_nose_low_ratio / _per_min,
                                dog_hip_paw_median / _iqr, ts_dog_nose_height_trend_per_min,
                                ts_dog_hip_paw_trend_per_min (鼻の床からの高さ・腰〜後ろ足先の長さ)
    姿勢と参加者                dog_nose_height_near_far_diff, dog_hip_paw_near_far_diff,
                                par_voice_locked_dog_nose_height_change / _hip_paw_change,
                                dog_nose_low_demo_ratio
    参加者は犬を見ていたか      par_watch_dog_ratio / _seated_ratio / _moving_ratio / _while_dog_moving_ratio,
                                mutual_gaze_par_dog_ratio (参加者の GoPro に犬が写っている = 見ている)
    時間の流れ ([7], ts_*)      下の「時系列解析で足す特徴量」A〜F
    状態の並び ([8], km_*)      km_<モダリティ>_c<j>_ratio / _switch_per_min / _dwell_median_sec /
                                _level_mean / _level_early / _level_voice_diff
                                (モダリティ: dog_imu, dog_pose, par_pose, dyad (人と犬の組), dyad_pose (人と犬 2 者の 3D 姿勢), dog_hr, par_physio,
                                room_audio, par_voice。仮説 H4・H5 は [8] の節の説明)
    座った後に喋ったか ([9])    par_voice_seated_ratio / _bouts_per_min / _bout_median_sec
                                (デモ中の同じ量は par_voice_demo_*)
    何を言ったか ([9], wh_*)    wh_<demo|seated>_words_per_min / _name_per_min / _call_per_min / _praise_per_min /
                                _guide_per_min / _command_per_min / _attention_ratio / _question_ratio,
                                wh_attention_locked_dog_gaze_change / _speed_change, wh_attention_to_dog_gaze_quick_rate
                                (Whisper large-v3。仮説 H6・H7 と取り出す特徴量の一覧は [9] の節の説明)

迂回の成否と結び付けたいのは主に次の 3 つです。

- **迷い**: 横方向の向き替え (ts_dog_lateral_reversals_per_min)、止まって参加者を見る時間
  (ts_state_*)。行き詰まった犬は人に助けを求める、という先行研究 (Savalli ら 2014) の見方です。
- **人の情報の利用**: 犬が参加者へ近づく・参加者の動きについて動く
  (near_par_ratio, lead_lag_par_to_dog_*, ts_granger_par_*)。
- **話しかけの効果**: 発話の直後に犬がこちらを向く・動き出すか (speech_to_dog_*)。

なぜ webcamera を使うか
-----------------------
S001〜S03x の manifest で検出率を比べた結果 (中央値) です。

    視点       犬の検出率  ヒトの検出率  同じ機器の音声
    webcamera  0.76       0.99         あり (A1.wav, 動画と同じ長さ)
    camera     0.74       0.94         なし
    gopro      0.75       0.29         あり
    zed_rgb    0.25       0.97         なし

音声と映像が同じ機器なので、時刻合わせの誤差が入りません。
他の視点を使う場合は ``--view`` で切り替えられます。

座標と単位
----------
- 距離は画像上 (2D, 3840×2160 のピクセル) で測り、√(Δx² + Δy²) [px] をそのまま使います (2026-11-02 ユーザー指定 #872)。
  速さは位置の変化の √(vx² + vy²) [px/秒] です。体の大きさでは割らないので、カメラからの遠さの違いはそのまま残ります。
- 単眼カメラの 2D なので奥行きは分かりません。犬がヒトの奥にいても近く見えます。
- ヒトの膝角度・手足の動きは RTMW3D の 3D (骨盤基準) から計算します。
  RTMW3D の軸は x = 右, **y = 下**, z = 奥行き です (z は高さではありません)。
- 犬の 2D は ``bbox_observed`` (検出器が犬を見つけたフレーム) だけを使います。
  JSON の連続版は見失ったフレームも補間で埋めているためです。

参加者の見分け方
----------------
SESSION.xlsx の PERSON_ID_SWITCH シートにその動画の記録があれば、シートの
「参加者の track_id」をそのまま使います (``person_id_switch.py``)。
参加者が映っていない (0)・追跡ミス (-1)・記録なし、および 0.1 秒の箱の中で ID が
切り替わる箱は欠損にします。QC の ``role_method`` は ``person_id_switch`` です。

記録が無い動画では、参加者は座っていることを手がかりに推定します。

1. 「座っている (3D 膝角度 < 140°) かつ 止まっている」点が最も集まる場所を
   参加者の席とします。
2. 「席の近くに座っている」フレームだけを証拠にします。参加者と仮定した人と
   違う人が席に座っていたら罰点です。誰も席にいない間は罰点 0 で、
   トラッカーの ID をそのまま引き継ぎます。
3. 2 状態 (ID1 が参加者 / ID2 が参加者) の Viterbi で、入れ替わりにも罰点を付けて
   合計が最小の割り当てを選びます。逆の証拠が約 3 秒続かないと入れ替わりません。

もう一方の track は使いません。

記録があるセッションでは、視点も ``--view`` ではなく、web と camera のうち骨格がよく
取れている方をセッションごとに選びます (``person_id_switch.select_camera``。ZED は使わない)。
camera の動画には同じ機器の音声が無いので、同じフェーズの webcamera の WAV を使います
(``audio_status`` が ``ok_web_wav``)。camera の動画は WAV より約 0.4 秒長く、
最大でその分ずれることがあります (始まりと終わりのどちらで違うかは未確認)。
``--fixed-view`` で選択をやめ、``--view`` の視点だけを使います。

処理を足すには
--------------
- 新しい時系列: ``build_interaction_series`` に列を足します。
- 新しいイベント: ``detect_events`` の ``EVENT_RULES`` に 1 行足します。
- 新しい特徴量: ``compute_features`` の中で ``rec.add(名前, 値, 説明, 単位)``
  を呼びます。説明と単位は Excel の ``dictionary`` シートに自動で載ります。
- 時間の流れを読む特徴量は ``compute_timeseries_features`` に足します。
  どれも「人が読んで意味が分かる」ことを条件にしています (割合・回/分・秒・相関・px)。

時系列解析 ([7]) で足す特徴量
------------------------------
A. 横方向の動き   横位置の範囲, 横方向の向き替え (迷い) の回数, 開始位置から横へ
                  304 px 離れるまでの時間 (回り込みの始まり)
B. 序盤と変化     最初の 10 秒の中央値と, フェーズを通した傾き (Theil-Sen, 1 Hz)
C. 状態遷移       犬の 3 状態 (止まって参加者を見る / 止まって見ない / 移動) の割合,
                  1 分あたりの切り替え回数, 遷移のエントロピー (予測しにくさ)
D. 同期           犬と参加者の移動速度の 5 秒窓の相関の中央値と, 強く同期した窓の割合
E. 先導・追従     移動速度のグレンジャー因果 (人→犬 と 犬→人 の F 値と方向の指標)
F. 人の動き出し   参加者が動き出した直後に、犬が参加者へ向かう速さがどう変わるか
                  (追従率は 2026-10-16 に削除。PHASE2・3 では人のデモ中は犬が押さえられているため)

``result`` 列 (0 = 失敗, 1 = 成功) は SESSION.xlsx の RESULT を 0/1 に直したものです
(``test_interaction.py`` の群分けに使います。元の表記は ``result_raw`` に残します)。

出力
----
- ``data/output/interaction.xlsx``
    features   : 1 行 = セッション × フェーズ
    events     : 1 行 = 1 イベント
    dictionary : 特徴量の説明と単位
    QC         : 使ったファイル・検出率・役割の入れ替わり回数・Whisper の状態・座った時刻
    kmeans     : [8] のモダリティごとの k・シルエット係数・各状態の中心 (元の単位の中央値)
- ``data/output/interaction_timeseries/<S>_<PHASE>.parquet`` : 10 Hz 時系列 (git 管理外)
- ``data/others/interaction_plots/<S>_<PHASE>.png`` : タイムライン図 (``--plot`` 時, git 管理外)
- ``data/others/whisper_voice/<S>_<PHASE>.json`` : Whisper の結果 (次からは読み直すだけ, git 管理外)
- ``data/others/whisper_voice/utterances.csv`` : 参加者の発話の一覧 (本文・区間・カテゴリ, git 管理外)

実行例
------
Empatica (avro) を読むので、avro が入っているホストの conda ``gpu`` で回します
(ds コンテナには avro が無いので、Empatica のあるフェーズはエラーで止まります)。
::

    # 1 フェーズだけ試す (図付き)
    CRONOS_SESSION_ROOT=/mnt/c/cronos_data_edit/CRONOS_SESSION \\
        ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/feature_extractor_interaction.py \\
        --session S033 --phase PHASE2 --plot

    # 全セッション (Whisper large-v3 を GPU で使う。全体で約 1〜2 時間)
    CRONOS_SESSION_ROOT=/mnt/c/cronos_data_edit/CRONOS_SESSION \\
        ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/feature_extractor_interaction.py

    # 抽出をやり直さず、[8] K-Means と [9] 発話だけを作り直す (しきい値や k を変えたとき。数分)
    CRONOS_SESSION_ROOT=/mnt/c/cronos_data_edit/CRONOS_SESSION \\
        ~/miniconda3/envs/gpu/bin/python dev/cronos/scripts/feature_extractor_interaction.py --from-timeseries
"""

from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from time_features import (
    drop_time_features,  # 試行時間に関係する列は出力しない（2026-10-10）
)

try:
    import soundfile as sf
except ModuleNotFoundError:
    sf = None

from feature_model import resolve_model
from person_id_switch import (
    PARTICIPANT_TRACK_IDS,
    camera_key,
    coverage_summary,
    frame_indices,
    load_switch_table,
    participant_track_ids,
    select_camera,
    selection_qc,
)

# 欠損 (NaN) だけの区間の平均・中央値は NaN のままでよいので、その警告は出しません
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice encountered")

EPS = 1e-9
PHASES = ("PHASE1", "PHASE2", "PHASE3")
ROLES = ("par",)  # par = 参加者 (座っている人。実験の対象者)
ROLE_LABELS = {"par": "参加者"}
ROLE_LABELS_EN = {"par": "participant"}  # 図用 (ds に日本語フォントが無いため)


# ============================================================================
# 設定
# ============================================================================


@dataclass(frozen=True)
class Config:
    """しきい値などの設定です。値を変えたら Excel の Metadata にも残ります。"""

    # --- 時間軸 ---
    grid_hz: float = 10.0  # 共通時間軸の周波数 [Hz]
    smooth_sec: float = 0.5  # 位置を速度にする前の平滑化の幅 [秒]

    # --- 姿勢の信頼度 ---
    human_conf_threshold: float = 0.30  # RTMW3D の関節信頼度の下限
    dog_conf_threshold: float = 0.10  # FMPose3D (2D) の関節信頼度の下限
    nose_low_bl: float = 0.35  # 鼻の床からの高さがこれ未満なら「鼻を床に近づけている」 [体長]
    nose_low_min_sec: float = 0.5  # 鼻を床に近づけた区間として数える最短の長さ [秒]
    gopro_min_joint_frac: float = 0.5  # GoPro で「犬の骨格がある」とみなす、信頼度を超えた関節の割合
    watch_min_sec: float = 1.0  # 場面ごとの「見ていた割合」を出す最短の場面の長さ [秒] (短いと 0 か 1 に偏る)

    # --- 参加者の選別 (記録が無い動画の席の推定) ---
    seated_knee_deg: float = 140.0  # これより膝が曲がっていれば「座っている」
    # 距離と速さのしきい値は、以前の胴長・体長の値に全 192 試行の中央値 (胴長 242 px, 体長 304 px) を掛けたものです (#872)
    still_speed: float = 121.0  # これより遅ければ「止まっている」 [px/秒] (0.5 胴長/秒)
    seat_cell_px: float = 150.0  # 席を探すときの格子の大きさ [px]
    seat_radius_px: float = 363.0  # 席とみなす半径 [px] (1.5 胴長)
    switch_penalty: float = (
        30.0  # 入れ替わり 1 回の罰点 (逆の証拠が 10 Hz で 3 秒続けば入れ替える)
    )

    # --- 相互作用のしきい値 ---
    near_px: float = 484.0  # 犬の体の中心〜骨盤がこれ未満なら「近接」 [px] (2 胴長)
    contact_px: float = 145.0  # 犬の鼻〜近い方の手首がこれ未満なら「接触」 [px] (0.6 胴長)
    gaze_deg: float = 30.0  # 犬の頭の向きとヒトへの方向の差がこれ未満なら「注視」 [度]
    min_heading_px: float = 46.0  # 犬の首→鼻ベクトルがこれより短ければ向き不明 [px] (0.15 体長)
    moving_speed: float = 73.0  # これより速ければ「移動中」 [px/秒] (0.3 胴長/秒。人と犬で同じ値)
    approach_speed: float = 73.0  # 相手に向かう速度がこれより速ければ「接近」 [px/秒] (0.3 胴長/秒)

    # --- 音声 ---
    audio_window_sec: float = 1.0  # AST に入れる窓の長さ [秒]
    audio_hop_sec: float = 0.5  # 窓をずらす幅 [秒]
    speech_threshold: float = 0.5  # 発話とみなす確率
    dog_vocal_threshold: float = 0.3  # 犬の発声 (吠え・鳴き) とみなす確率

    # --- 犬の加速度 (Movella DOT) ---
    movella_tick_sec: float = 1e-4  # SampleTimeFine の 1 目盛り [秒] (60 Hz で約 167 ずつ増える。試行長と 0.02 秒で一致を確認)
    movella_min_quat_range: float = 0.05  # 姿勢 (クォータニオン) の変化幅がこれ未満なら、センサーが犬の上で動いていないとみなす
    acc_burst_quantile: float = 0.75  # フェーズの中でこの分位点を超えた加速度を「体が大きく動いた」とみなす
    speech_acc_max_lag_sec: float = 5.0  # 発話の確率と加速度の相互相関で調べるずれの範囲 [秒]

    # --- 生体信号 (犬の心電図 Faros 180 / 参加者の Empatica EDA) ---
    physio_max_len_diff_sec: float = 2.0  # 記録の長さがフェーズとこれ以上違えば使わない (S013 PHASE2 は 119 秒 vs 64 秒)
    hr_max_gap_sec: float = 2.5  # 拍の間がこれより空いた区間は補間しない [秒] (RR 間隔の上限と同じ)
    eda_max_gap_sec: float = 1.0  # EDA (4 Hz) の標本の間がこれより空いた区間は補間しない [秒]
    physio_response_sec: float = 5.0  # 心拍・EDA は遅れて変わるので反応区間を長めにとる [秒] (SCR の立ち上がりは 1〜3 秒)
    physio_max_lag_sec: float = 10.0  # 心拍・EDA との相互相関で調べるずれの範囲 [秒]
    physio_granger_lag_sec: float = 5.0  # EDA → 心拍のグレンジャー因果で使う過去の長さ [秒] (生体の反応は数秒遅れる)
    eda_slope_sec: float = 1.0  # EDA の上がり方を見る幅 [秒]
    eda_rise_quantile: float = 0.75  # EDA の傾きがフェーズの中でこの分位点を超えた区間を「EDA の上がり始め」とする

    # --- 参加者の声 (GoPro，無ければ壁カメラ) ---
    voice_fmin: float = 70.0  # 声の高さ (pyin) を探す下限 [Hz]
    voice_fmax: float = 500.0  # 上限 [Hz] (犬に向けた高い声も入るように)
    voice_hop_sec: float = 0.01  # 声の高さを求める間隔 [秒]
    voice_min_db_above_noise: float = 12.0  # 無音 (フェーズの 10% 点) よりこれ以上大きい有声音だけを参加者自身の声とする (GoPro に合わせた値。calibrate_voice_threshold.py) [dB]
    voice_min_prob: float = 0.3  # pyin の有声の確からしさがこれ未満のフレームは声としない
    voice_min_sec: float = 0.3  # 発話 (声の区間) とみなす最短の長さ [秒]

    # --- デモ中 (参加者が動き出してから座るまで) ---
    demo_seated_sec: float = 3.0  # これ以上続けて座ったら「座った」とする [秒]

    # --- イベント ---
    min_event_sec: float = 0.5  # これより短い区間はイベントにしない [秒]
    merge_gap_sec: float = 0.3  # これより短い途切れはつなげる [秒]
    min_approach_sec: float = 1.0  # 接近とみなす最短の持続時間 [秒]

    # --- 反応時間・イベント同期 ---
    response_window_sec: float = 5.0  # きっかけの後、反応を探す時間 [秒]
    quick_response_sec: float = 2.0  # 「すぐ反応した」とみなす時間 [秒]
    erp_baseline_sec: float = 2.0  # イベント同期: 直前の基準区間 [秒]
    erp_response_sec: float = 3.0  # イベント同期: 直後の反応区間 [秒]
    max_lag_sec: float = 30.0  # 先導・追従を調べるラグの範囲 [秒] (デモ開始〜犬の動き出しは中央値 20 秒)
    lag_window_sec: float = 40.0  # ずれはフェーズの最初のこの秒数だけで計算する (試行の長さに左右されないように)

    # --- [7] 時系列解析 ---
    early_sec: float = 10.0  # 「序盤」の長さ [秒]
    trend_hz: float = 1.0  # 傾き (Theil-Sen) を求めるときに間引く周波数 [Hz]
    reversal_min_px: float = 152.0  # 横方向の向き替えとみなす最小の移動 [px] (0.5 体長)
    lateral_exit_px: float = 304.0  # 「横へ離れた」とみなす開始位置からの距離 [px] (1 体長)
    sync_window_sec: float = 5.0  # 同期を測る窓の長さ [秒]
    sync_step_sec: float = 1.0  # 窓をずらす幅 [秒]
    sync_high_r: float = 0.5  # これより相関が高い窓を「強く同期」とする
    granger_lag_sec: float = 1.0  # グレンジャー因果で使う過去の長さ [秒]
    granger_hz: float = 2.0  # グレンジャー因果を計算するときに間引く周波数 [Hz]

    # --- [8] K-Means による状態の記号化 (2026-10-21 教授の案) ---
    km_k: int = 10  # 状態の数 (全モダリティ共通。2026-10-22 ユーザー指定で「10 くらい」に固定)
    km_k_candidates: tuple[int, ...] = (3, 4, 6, 8, 10, 12)  # 参考に Excel に載せるシルエット係数の k (k の選択には使いません)
    km_max_fit_rows: int = 100_000  # K-Means の当てはめに使うフレームの上限 (全フェーズから無作為に選ぶ)
    km_silhouette_rows: int = 10_000  # シルエット係数を求めるフレームの数 (計算量がフレームの数の 2 乗のため)
    km_seed: int = 0  # 乱数の種 (同じデータなら同じクラスタになるように)

    # --- [9] 座った後の発話 と Whisper ---
    whisper_model: str = "large-v3"  # OpenAI Whisper のモデル (~/.cache/whisper にある)
    whisper_language: str = "en"  # 参加者は英語で話している (2026-10-21 に 4 フェーズで確認)
    whisper_no_speech_prob: float = 0.6  # Whisper の「発話なし」の確率がこれより高く…
    whisper_min_logprob: float = -1.0  # …かつ平均対数尤度がこれより低い区間は捨てる (Whisper の標準の判定)
    speech_min_window_sec: float = 10.0  # デモ区間・着席区間がこれより短ければ、割合・1 分あたりの率を出さない (短いと外れ値になる)
    whisper_own_pad_sec: float = 0.15  # 単語の前後にこれだけ広げた区間に参加者の声 (pyin) があれば参加者の言葉とする [秒]


CFG = Config()
# 0.1 秒の箱のうち参加者の声だった割合がこれを超えれば「声を出している」箱とする
VOICE_ON_FRAC = 0.5

# AudioSet のラベルのうち、まとめて 1 つの確率にするもの
SPEECH_LABELS = (
    "Speech",
    "Male speech, man speaking",
    "Female speech, woman speaking",
    "Conversation",
    "Narration, monologue",
    "Child speech, kid speaking",
)
DOG_VOCAL_LABELS = (
    "Dog",
    "Bark",
    "Bow-wow",
    "Yip",
    "Howl",
    "Growling",
    "Whimper (dog)",
)

# 視点ごとのファイル名の目印 (動画の stem に含まれる文字列)
VIEW_PATTERNS = {
    "webcamera": re.compile(r"web_?camera", re.IGNORECASE),
    "camera": re.compile(r"(?<!web)(?<!web_)camera", re.IGNORECASE),
    "gopro": re.compile(r"gopro", re.IGNORECASE),
    "zed": re.compile(r"zed", re.IGNORECASE),
}


# ============================================================================
# 関節番号
# ============================================================================

# ヒト: COCO-WholeBody (133 点) の先頭 17 点が体
H_NOSE = 0
H_LSHOULDER, H_RSHOULDER = 5, 6
H_LWRIST, H_RWRIST = 9, 10
H_LHIP, H_RHIP = 11, 12
H_LKNEE, H_RKNEE = 13, 14
H_LANKLE, H_RANKLE = 15, 16
H_BODY17 = list(range(17))

# 犬: FMPose3D (Animal3D 26 点)
D_NOSE = 24
D_NECK = 18
D_TAIL_BASE = 7
D_NUM_JOINTS = 26
D_PAWS = [3, 4, 5, 6]  # 左前・右前・左後・右後の足先
D_BACK_PAWS = [5, 6]
D_BACK_THIGHS = [10, 11]  # 後ろ足の付け根 (腰)


# ============================================================================
# パス
# ============================================================================

SESSION_ROOT_CANDIDATES = [
    Path("/cronos_data/CRONOS_SESSION"),  # ds コンテナ内
    Path("/mnt/c/cronos_data_edit/CRONOS_SESSION"),
    Path("C:/cronos_data_edit/CRONOS_SESSION"),
]
SESSION_EXCEL_CANDIDATES = [
    Path("/cronos_data/SESSION.xlsx"),
    Path("/mnt/c/cronos_data_edit/SESSION.xlsx"),
    Path("C:/cronos_data_edit/SESSION.xlsx"),
]
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR.parent / "data" / "output"
PLOT_DIR = SCRIPT_DIR.parent / "data" / "others" / "interaction_plots"


def first_existing(env_key: str, candidates: list[Path]) -> Path:
    """環境変数 → 候補の順で、存在するパスを返します。"""
    env = os.getenv(env_key)
    if env and Path(env).exists():
        return Path(env)
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


# ============================================================================
# [1] 読み込み
# ============================================================================


@dataclass
class PhaseFiles:
    """1 フェーズで使うファイルの組です。どれかが無ければ None です。"""

    session: str
    phase: str
    phase_dir: Path
    view: str
    stem: str = ""  # 例: 0414_webcamera_am_synced_V1-0003
    human_json: Optional[Path] = None
    human_manifest: Optional[Path] = None
    dog_json: Optional[Path] = None
    gopro_dog_json: Optional[Path] = None  # 参加者が付けた GoPro の犬 JSON (犬が写る = 参加者が犬を見ている)
    wav: Optional[Path] = None
    wav_from_other_view: bool = False  # 別の視点 (webcamera) の WAV を使ったか
    selection: dict = field(default_factory=dict)  # 選んだカメラと理由 (selection_qc)


def recording_prefix(stem: str) -> str:
    """動画と音声で共通の部分を返します (``..._V1-0003`` / ``..._A1-0003`` → ``...``)。"""
    return re.sub(r"_[VA]\d+-\d+$", "", stem)


def find_phase_files(phase_dir: Path, view: str) -> PhaseFiles:
    """フェーズのフォルダから、指定した視点の 犬 JSON・ヒト JSON・WAV を探します。

    犬とヒトは **同じ動画から作った JSON** を組にします (視点が混ざらないように)。
    """
    pf = PhaseFiles(
        session=phase_dir.parent.name,
        phase=phase_dir.name,
        phase_dir=phase_dir,
        view=view,
    )
    out = phase_dir / "output"
    if not out.exists():
        return pf
    pattern = VIEW_PATTERNS[view]
    pf.gopro_dog_json = next((d for d in sorted(out.glob("*_dog_pose_fmpose3d.json"))
                              if VIEW_PATTERNS["gopro"].search(d.name)), None)
    for human in sorted(out.glob("*_pose_rtmw3d.json")):
        stem = human.name[: -len("_pose_rtmw3d.json")]
        if "dog" in stem.lower() or not pattern.search(stem):
            continue
        pf.stem = stem
        pf.human_json = human
        manifest = out / f"{stem}_pose_rtmw3d.manifest.json"
        pf.human_manifest = manifest if manifest.exists() else None
        dog = out / f"{stem}_dog_pose_fmpose3d.json"
        pf.dog_json = dog if dog.exists() else None
        break
    if pf.dog_json is None:
        # ヒトがまだ無いフェーズでも、犬だけは使えるようにします
        for dog in sorted(out.glob("*_dog_pose_fmpose3d.json")):
            stem = dog.name[: -len("_dog_pose_fmpose3d.json")]
            if pattern.search(stem) and (not pf.stem or stem == pf.stem):
                pf.stem = pf.stem or stem
                pf.dog_json = dog
                break
    if pf.stem:
        prefix = recording_prefix(pf.stem)
        for wav in sorted(phase_dir.glob("*.wav")):
            if recording_prefix(wav.stem) == prefix:
                pf.wav = wav
                break
    if pf.stem and pf.wav is None and view == "camera":
        # camera には音声が無いので、同じフェーズの webcamera の WAV で代用します
        for wav in sorted(phase_dir.glob("*.wav")):
            if VIEW_PATTERNS["webcamera"].search(wav.stem):
                pf.wav = wav
                pf.wav_from_other_view = True
                break
    return pf


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def xyz_from_records(records: Any, n: int) -> np.ndarray:
    """``[{"x","y","z"}, ...]`` または ``[[x, y, z, ...], ...]`` を (n, 3) にします。"""
    out = np.full((n, 3), np.nan)
    if not isinstance(records, list):
        return out
    for j, r in enumerate(records[:n]):
        try:
            if isinstance(r, dict):
                out[j] = [r["x"], r["y"], r.get("z", np.nan)]
            else:
                out[j, : min(3, len(r))] = r[:3]
        except (KeyError, TypeError, ValueError):
            pass
    return out


@dataclass
class HumanTrack:
    """ヒト 1 人 (track_id 1 つ) のフレームごとの値です。見えていないフレームは NaN です。"""

    track_id: int
    pelvis: np.ndarray  # (n, 2) 腰の中点 [px]
    shoulder: np.ndarray  # (n, 2) 肩の中点 [px]
    nose: np.ndarray  # (n, 2) [px]
    lwrist: np.ndarray  # (n, 2) [px]
    rwrist: np.ndarray  # (n, 2) [px]
    knee_deg: np.ndarray  # (n,) 3D 膝角度 (左右の平均) [度]
    limb_speed: np.ndarray  # (n,) 3D 体 17 関節の速度の中央値 [RTMW3D 単位/秒]


@dataclass
class HumanPose:
    t: np.ndarray  # (n,) 時刻 [秒]
    tracks: dict[int, HumanTrack]
    width: int
    height: int
    frame_idx: Optional[np.ndarray] = (
        None  # (n,) JSON の frame_idx (PERSON_ID_SWITCH の照合用)
    )
    keypoints: dict[int, tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )  # track_id → (2D, 3D)


def joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """点 b での角度 a-b-c [度] を返します。どれかが NaN なら NaN です。"""
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    cos = np.sum(v1 * v2, axis=-1) / np.maximum(n1 * n2, EPS)
    ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return np.where((n1 > EPS) & (n2 > EPS), ang, np.nan)


def median_joint_speed(xyz: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(n, J, 3) の関節座標から、フレームごとの関節速度の中央値を返します。"""
    speed = np.full(len(t), np.nan)
    if len(t) < 2:
        return speed
    dt = np.diff(t)[:, None]
    disp = np.linalg.norm(np.diff(xyz, axis=0), axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(dt > EPS, disp / dt, np.nan)
    ok = np.isfinite(v).any(axis=1)
    speed[1:][ok] = np.nanmedian(v[ok], axis=1)
    return speed


def load_human_pose(pf: PhaseFiles, cfg: Config) -> Optional[HumanPose]:
    """RTMW3D の JSON を読み、track_id ごとに 2D (px) と 3D の派生値を作ります。

    - ``track_status == "observed"`` のフレームだけを使います (予測フレームは捨てる)。
    - 2D は 0〜1 に正規化されているので、動画の幅・高さを掛けてピクセルに戻します。
    """
    if pf.human_json is None:
        return None
    width, height = 3840, 2160
    if pf.human_manifest is not None:
        video = load_json(pf.human_manifest).get("video", {})
        width = int(video.get("width", width))
        height = int(video.get("height", height))
    payload = load_json(pf.human_json)
    frames = payload if isinstance(payload, list) else payload.get("frames", [])
    n = len(frames)
    if n < 4:
        return None
    t = np.array([float(f.get("timestamp_sec", np.nan)) for f in frames])

    # track_id ごとに (n, 133, 2) の 2D と (n, 133, 3) の 3D を用意します
    kp2: dict[int, np.ndarray] = {}
    kp3: dict[int, np.ndarray] = {}
    for i, frame in enumerate(frames):
        for person in frame.get("people", []) or []:
            tid = int(person.get("track_id", -1))
            if tid < 0 or person.get("track_status") != "observed":
                continue
            if tid not in kp2:
                kp2[tid] = np.full((n, 133, 2), np.nan)
                kp3[tid] = np.full((n, 133, 3), np.nan)
            conf = np.asarray(person.get("keypoint_confidence", []), dtype=float)
            if conf.size < 133:
                continue
            ok = conf >= cfg.human_conf_threshold
            xy = np.asarray(person.get("keypoints_2d", []), dtype=float)
            if xy.shape[0] >= 133:
                xy = xy[:133, :2] * [width, height]
                kp2[tid][i][ok] = xy[ok]
            xyz = xyz_from_records(person.get("keypoints_3d"), 133)
            kp3[tid][i][ok] = xyz[ok]

    tracks = {tid: make_human_track(tid, kp2[tid], kp3[tid], t) for tid in sorted(kp2)}
    return HumanPose(
        t=t,
        tracks=tracks,
        width=width,
        height=height,
        frame_idx=frame_indices(frames),
        keypoints={tid: (kp2[tid], kp3[tid]) for tid in kp2},
    )


def make_human_track(
    tid: int, k2: np.ndarray, k3: np.ndarray, t: np.ndarray
) -> HumanTrack:
    """(n, 133, 2) の 2D [px] と (n, 133, 3) の 3D から、1 人分の派生値を作ります。"""
    pelvis = 0.5 * (k2[:, H_LHIP] + k2[:, H_RHIP])
    shoulder = 0.5 * (k2[:, H_LSHOULDER] + k2[:, H_RSHOULDER])
    knee_l = joint_angle_deg(k3[:, H_LHIP], k3[:, H_LKNEE], k3[:, H_LANKLE])
    knee_r = joint_angle_deg(k3[:, H_RHIP], k3[:, H_RKNEE], k3[:, H_RANKLE])
    return HumanTrack(
        track_id=tid,
        pelvis=pelvis,
        shoulder=shoulder,
        nose=k2[:, H_NOSE],
        lwrist=k2[:, H_LWRIST],
        rwrist=k2[:, H_RWRIST],
        knee_deg=np.nanmean(np.stack([knee_l, knee_r]), axis=0),
        limb_speed=median_joint_speed(k3[:, H_BODY17], t),
    )


def participant_human_track(human: HumanPose, ids: np.ndarray) -> HumanTrack:
    """PERSON_ID_SWITCH の参加者 track_id に従い、関節座標をフレームごとにつなぎ替えてから派生値を作ります。

    速度は「つなぎ替えた後」に計算します。track ごとに速度を出してから拾うと、トラッカーが
    ID を入れ替えた瞬間に、その track の位置が別の人の場所へ飛んだ分が速度に出るためです。
    """
    n = len(human.t)
    k2 = np.full((n, 133, 2), np.nan)
    k3 = np.full((n, 133, 3), np.nan)
    for tid in PARTICIPANT_TRACK_IDS:
        if tid in human.keypoints:
            use = ids == tid
            k2[use] = human.keypoints[tid][0][use]
            k3[use] = human.keypoints[tid][1][use]
    return make_human_track(0, k2, k3, human.t)


@dataclass
class DogPose:
    """犬のフレームごとの値です。検出器が犬を見つけていないフレームは NaN です。"""

    t: np.ndarray
    center: np.ndarray  # (n, 2) 首と尾の付け根の中点 [px]
    nose: np.ndarray  # (n, 2) [px]
    neck: np.ndarray  # (n, 2) [px]
    limb_speed: np.ndarray  # (n,) 3D 26 関節の速度の中央値 [体長/秒]
    observed: np.ndarray  # (n,) bool 検出器が犬を見つけたか
    nose_height: np.ndarray  # (n,) 鼻の床からの高さ [体長]
    hip_paw: np.ndarray  # (n,) 腰〜後ろ足先の長さ [体長]


def load_dog_pose(pf: PhaseFiles, cfg: Config) -> Optional[DogPose]:
    """FMPose3D の JSON を読みます。

    ``bbox_observed`` が False のフレーム (追跡器が位置を予測しただけ) は使いません。
    """
    if pf.dog_json is None:
        return None
    payload = load_json(pf.dog_json)
    frames = payload.get("frames", []) if isinstance(payload, dict) else payload
    n = len(frames)
    if n < 4:
        return None
    t = np.array([float(f.get("timestamp_sec", np.nan)) for f in frames])
    xy = np.full((n, D_NUM_JOINTS, 2), np.nan)
    xyz = np.full((n, D_NUM_JOINTS, 3), np.nan)
    observed = np.zeros(n, dtype=bool)
    for i, f in enumerate(frames):
        if not f.get("bbox_observed", False):
            continue
        observed[i] = True
        conf = np.asarray(f.get("keypoint_2d_confidence_raw", []), dtype=float)
        if conf.size < D_NUM_JOINTS:
            continue
        ok = conf >= cfg.dog_conf_threshold
        xy[i][ok] = xyz_from_records(f.get("keypoints_2d"), D_NUM_JOINTS)[ok, :2]
        xyz[i][ok] = xyz_from_records(f.get("keypoints_3d_world"), D_NUM_JOINTS)[ok]

    # 3D の体長 (首〜尾の付け根) で割り、「体長/秒」にそろえます
    body3d = np.nanmedian(np.linalg.norm(xyz[:, D_NECK] - xyz[:, D_TAIL_BASE], axis=1))
    limb_speed = median_joint_speed(xyz, t)
    if np.isfinite(body3d) and body3d > EPS:
        limb_speed = limb_speed / body3d
    posture = dog_posture(xyz, body3d)
    neck, tail = xy[:, D_NECK], xy[:, D_TAIL_BASE]
    return DogPose(
        t=t,
        center=0.5 * (neck + tail),
        nose=xy[:, D_NOSE],
        neck=neck,
        limb_speed=limb_speed,
        observed=observed,
        **posture,
    )


def dog_posture(xyz: np.ndarray, body3d: float) -> dict[str, np.ndarray]:
    """3D 骨格から鼻の床からの高さと, 腰〜後ろ足先の長さを出します (どちらも体長で割る)。

    FMPose3D の world 座標は尾の付け根が原点の単眼推定で, 床の位置は持っていません。
    そこで上向きを「体 (首と尾の付け根の中点) − 4 本の足先の平均」の動画内の中央値とし,
    床はフレームごとの足先の最も低い高さとします (足先が 2 本以上見えるフレームだけ)。
    腰〜後ろ足先は座ると縮みますが, 上から見下ろすカメラでは歩いていても縮んで見えるため,
    座り・立ちの二値には分けません (2026-10-18 に動画で確かめ, 「座り」と判定した 8 コマのうち
    本当に座っていたのは 2 コマだった)。鼻の高さは 8 コマ中 5 コマで頭を下げていた。
    """
    n = len(xyz)
    nan = np.full(n, np.nan)
    empty = {"nose_height": nan, "hip_paw": nan.copy()}
    if not (np.isfinite(body3d) and body3d > EPS):
        return empty
    body = 0.5 * (xyz[:, D_NECK] + xyz[:, D_TAIL_BASE])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        up = np.nanmedian(body - np.nanmean(xyz[:, D_PAWS], axis=1), axis=0)
        if not np.isfinite(up).all() or np.linalg.norm(up) < EPS:
            return empty
        up = up / np.linalg.norm(up)
        h = xyz @ up  # (n, 26) 上向きの高さ
        paws_seen = np.isfinite(h[:, D_PAWS]).sum(axis=1) >= 2
        floor = np.where(paws_seen, np.nanmin(h[:, D_PAWS], axis=1), np.nan)
        rel = (h - floor[:, None]) / body3d  # 床からの高さ [体長]
        hip_paw = np.nanmean(
            np.linalg.norm(xyz[:, D_BACK_THIGHS] - xyz[:, D_BACK_PAWS], axis=2), axis=1
        ) / body3d
    return {"nose_height": rel[:, D_NOSE], "hip_paw": hip_paw}


def gopro_watch_series(pf: PhaseFiles, n: int, cfg: Config) -> np.ndarray:
    """参加者の GoPro に犬の骨格が写っていたか (1 / 0) を 10 Hz の時間軸にのせます。

    犬が写っている = 参加者が犬を見ている、とみなします (2026-10-16 ユーザーの判断)。
    GoPro の動画はフェーズの長さに切りそろえてあり、メインのカメラとの長さの差は
    ±0.5 秒以内 (183 本で確認) なので、フェーズの開始を 0 秒としてそのまま重ねます。
    GoPro が無い・動画の外の時刻は NaN です。
    """
    out = np.full(n, np.nan)
    if pf.gopro_dog_json is None:
        return out
    payload = load_json(pf.gopro_dog_json)
    frames = payload.get("frames", []) if isinstance(payload, dict) else payload
    if len(frames) < 4:
        return out
    skeleton = np.zeros(len(frames))
    for i, f in enumerate(frames):
        conf = np.asarray(f.get("keypoint_2d_confidence_raw", []), dtype=float)
        if f.get("bbox_observed", False) and conf.size >= D_NUM_JOINTS:
            skeleton[i] = np.mean(conf[:D_NUM_JOINTS] >= cfg.dog_conf_threshold) >= cfg.gopro_min_joint_frac
    t = np.array([float(f.get("timestamp_sec", np.nan)) for f in frames])
    grid = to_grid(t, skeleton, n, cfg.grid_hz)
    return np.where(np.isfinite(grid), (grid >= 0.5).astype(float), np.nan)


def movella_acc_series(pf: PhaseFiles, n: int, cfg: Config) -> tuple[np.ndarray, np.ndarray, str]:
    """犬の背中の Movella DOT の加速度の大きさ [m/s^2] と角速度の大きさ [rad/s] を 10 Hz の時間軸にのせます。

    FreeAcc は重力を除いた加速度です。movella_dot.csv はフェーズの開始から記録されていて、
    長さは試行長と中央値 0.02 秒で一致する (192 フェーズで確認) ので、最初の標本を 0 秒として重ねます。
    ファイルが無い・記録の外の時刻は NaN です。
    S001〜S004 はセンサーの姿勢がまったく変わらない (犬の上で動いていない) ので、全体を NaN にします。

    CSV にはジャイロの列がありません (センサーフュージョンの出力はクォータニオンと FreeAcc だけ)。
    そこで、となり合う 2 つの標本のクォータニオンの間の回転角 2·arccos(|q1·q2|) を時間で割って
    角速度の大きさとします (体をひねる・頭を振ると大きくなる)。
    返り値は (加速度, 角速度, 状態) です。
    """
    empty = np.full(n, np.nan)
    path = pf.phase_dir / "movella_dot.csv"
    if not path.exists():
        return empty, empty.copy(), "no_csv"
    df = pd.read_csv(path, skiprows=1, encoding="utf-8-sig")  # 1 行目は機器の情報
    quat = df[["Quat_W", "Quat_X", "Quat_Y", "Quat_Z"]].to_numpy(float)
    if np.ptp(quat, axis=0).max() < cfg.movella_min_quat_range:
        return empty, empty.copy(), "static"
    stf = df["SampleTimeFine"].to_numpy(float)
    t = (stf - stf[0]) * cfg.movella_tick_sec
    acc = norm2(df[["FreeAcc_X", "FreeAcc_Y", "FreeAcc_Z"]].to_numpy(float))
    # 角速度: q と -q は同じ姿勢なので内積の絶対値をとります。時刻が進んでいない標本の組は NaN です
    q = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    dot = np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0.0, 1.0)
    dt = np.diff(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        gyro = np.where(dt > 0, 2.0 * np.arccos(dot) / dt, np.nan)
    gyro = np.concatenate([[np.nan], gyro])
    return to_grid(t, acc, n, cfg.grid_hz), to_grid(t, gyro, n, cfg.grid_hz), "ok"


def add_speech_acc_features(
    rec: "FeatureRecorder", ts: pd.DataFrame, events: pd.DataFrame, cfg: Config
) -> None:
    """人の発話をきっかけに、犬の体 (Movella DOT の加速度) がどう動くかを出します。

    発話は部屋の音声から AST で検出したもので、参加者以外の声も含みます。
    どれも差・比・割合・相関なので試行の長さに比例しません。
    """
    hz = cfg.grid_hz
    acc = ts["dog_acc"].to_numpy()
    speech_on = onsets(events, "speech")
    has = np.isfinite(acc).any() and ts["speech_prob"].notna().any()

    change, peak, used = event_locked_change(acc, speech_on, hz, cfg.erp_baseline_sec, cfg.erp_response_sec)
    rec.add("speech_locked_dog_acc_change", change,
            f"発話の直後 {cfg.erp_response_sec:g} 秒の犬の加速度 − 直前 {cfg.erp_baseline_sec:g} 秒 (正 = 発話後に犬の加速度が大きい)",
            "m/s^2")
    rec.add("speech_locked_dog_acc_peak_sec", peak, "発話の後、犬の加速度の変化が最大になる時刻", "秒")
    rec.add("speech_locked_acc_n_events", used, "上の 2 つの計算に使えた発話の数", "回")

    # 話している間と話していない間の、犬の加速度の比 (log。正 = 話している間のほうが動く)
    speaking = ts["speech_prob"] > cfg.speech_threshold
    silent = ts["speech_prob"] <= cfg.speech_threshold
    a_sp, a_si = np.nanmean(acc[speaking]) if speaking.any() else np.nan, np.nanmean(acc[silent]) if silent.any() else np.nan
    rec.add("dog_acc_speech_logratio", float(np.log(a_sp / a_si)) if has and a_sp > 0 and a_si > 0 else np.nan,
            "発話の確率が閾値を超えた間の犬の加速度の平均 ÷ 超えない間 の対数 (正 = 発話中のほうが加速度が大きい)", "log 比")

    # 発話の後、犬の体が大きく動き出すまで (フェーズ内の上位 25% の加速度に入るまで)
    if has:
        burst = acc > np.nanquantile(acc, cfg.acc_burst_quantile)
        burst_on = np.flatnonzero(np.diff(burst.astype(int), prepend=0) == 1) / hz
        lat = response_latencies(speech_on, burst_on, cfg.response_window_sec)
    else:
        lat = np.array([])
    rec.add("speech_to_dog_acc_burst_latency_median", np.nanmedian(lat) if np.isfinite(lat).any() else np.nan,
            f"発話の開始から犬の加速度がフェーズの上位 {1 - cfg.acc_burst_quantile:.0%} に入るまでの時間の中央値 "
            f"({cfg.response_window_sec:g} 秒以内に入った分だけ)", "秒")
    rec.add("speech_to_dog_acc_burst_quick_rate", float(np.mean(lat <= cfg.quick_response_sec)) if len(lat) else np.nan,
            f"発話の開始から {cfg.quick_response_sec:g} 秒以内に犬の加速度が上位 {1 - cfg.acc_burst_quantile:.0%} に入った割合",
            "割合")

    # 発話の確率と加速度の相互相関 (正のずれ = 発話が先、犬の体が後から動く)
    lag, corr = best_lag(ts["speech_prob"].to_numpy(), acc, hz, cfg.speech_acc_max_lag_sec) if has else (np.nan, np.nan)
    rec.add("speech_to_dog_acc_lag_sec", lag,
            f"発話の確率と犬の加速度の相関が最大になるずれ (±{cfg.speech_acc_max_lag_sec:g} 秒。正 = 発話が先)", "秒")
    rec.add("speech_to_dog_acc_corr", corr, "そのずれでの時間差相関", "相関")


def interp_to_grid(
    t: np.ndarray, v: np.ndarray, n: int, hz: float, max_gap_sec: float
) -> np.ndarray:
    """不等間隔の標本 (心拍の拍・EDA) を 1/hz 秒ごとの時刻へ線形補間します。

    記録の外と、標本の間が max_gap_sec より空いた区間は NaN です (外挿しません)。
    t は昇順です。
    """
    ok = np.isfinite(t) & np.isfinite(v)
    t, v = np.asarray(t, float)[ok], np.asarray(v, float)[ok]
    if len(t) < 2:
        return np.full(n, np.nan)
    grid = np.arange(n) / hz
    out = np.interp(grid, t, v, left=np.nan, right=np.nan)
    j = np.searchsorted(t, grid, side="right")  # t[j-1] <= grid < t[j]
    inside = (j > 0) & (j < len(t))
    gap = np.full(n, np.inf)
    gap[inside] = t[j[inside]] - t[j[inside] - 1]
    out[gap > max_gap_sec] = np.nan
    return out


def physio_record_status(record_sec: float, n: int, cfg: Config) -> str:
    """記録の長さがフェーズ (時間軸) の長さと合っているかを見ます。合わなければ先頭をそろえても時刻がずれます。"""
    return "ok" if abs(record_sec - n / cfg.grid_hz) <= cfg.physio_max_len_diff_sec else "length_mismatch"


def dog_hr_series(pf: PhaseFiles, n: int, cfg: Config) -> tuple[np.ndarray, str]:
    """犬の心電図 (Faros 180, dog_heart.edf) の心拍数 [bpm] を 10 Hz の時間軸にのせます。

    R 波の検出は crossmodal と同じもの (load_dog_edf_signals) を使います。
    EDF はフェーズの開始から記録されていて、長さは音声と ±1 秒で一致する (2026-10-17 に抜き取りで確認) ので、
    先頭を 0 秒として重ねます。返り値は (系列, 状態) です。
    """
    if not any(pf.phase_dir.glob("*.[eE][dD][fF]")):
        return np.full(n, np.nan), "no_file"
    from feature_extractor_crossmodal import load_dog_edf_signals  # ds で interaction を軽く読み込めるよう、使うときに読みます

    sig = load_dog_edf_signals(pf.phase_dir)
    if "hr" not in sig:
        return np.full(n, np.nan), "no_hr"
    t, bpm = sig["hr"]
    record_sec = float(sig["acc_mag"][0][-1]) if "acc_mag" in sig else float(t[-1])
    status = physio_record_status(record_sec, n, cfg)
    if status != "ok":
        return np.full(n, np.nan), status
    return interp_to_grid(t, bpm, n, cfg.grid_hz, cfg.hr_max_gap_sec), status


def par_empatica_series(
    pf: PhaseFiles, n: int, cfg: Config
) -> tuple[np.ndarray, np.ndarray, str]:
    """参加者の手首の Empatica EmbracePlus の皮膚電位 (EDA) [µS] と脈拍の心拍数 [bpm] を 10 Hz の時間軸にのせます。

    読み込みは crossmodal と同じもの (load_empatica_signals) です。avro もフェーズの開始から記録されていて、
    長さは音声と ±1 秒で一致します。avro が読めない環境では黙って空にせず止めます。
    返り値は (EDA, 心拍数, 状態) で、状態は EDA のものです。
    """
    empty = np.full(n, np.nan)
    if not any(pf.phase_dir.glob("*.[aA][vV][rR][oO]")):
        return empty, empty.copy(), "no_file"
    import feature_extractor_crossmodal as cm

    if cm.avro_datafile is None:
        raise RuntimeError("avro が入っていないので Empatica を読めません (ホストの conda gpu で回してください)")
    sig = cm.load_empatica_signals(pf.phase_dir)
    if "eda" not in sig:
        return empty, empty.copy(), "no_eda"
    t, eda = sig["eda"]
    record_sec = float(sig["acc_mag"][0][-1]) if "acc_mag" in sig else float(t[-1])
    status = physio_record_status(record_sec, n, cfg)
    if status != "ok":
        return empty, empty.copy(), status
    hr = interp_to_grid(*sig["hr"], n, cfg.grid_hz, cfg.hr_max_gap_sec) if "hr" in sig else empty.copy()
    return interp_to_grid(t, eda, n, cfg.grid_hz, cfg.eda_max_gap_sec), hr, status


def voice_wav(phase_dir: Path) -> Optional[Path]:
    """参加者の声に使う音声です。GoPro (頭)，無ければ壁カメラを同じ処理で使います (#831・#834)。

    Shure も記録しましたが，GoPro の方が時刻を正確に取れていたので解析には使いません。
    """
    for pattern in ("gopro_A*.wav", "*web_camera*_A*.wav", "*camera*_A*.wav"):
        wav = next(iter(sorted(phase_dir.glob(pattern))), None)
        if wav is not None:
            return wav
    return None


@lru_cache(maxsize=1)
def voice_track(wav: Path, hop_sec: float, fmin: float, fmax: float, min_prob: float,
                min_db: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """pyin の (時刻, 参加者自身の声か, 声の高さ [半音], 無音からの大きさ [dB]) です。

    同じフェーズを 10 Hz と動画のフレームの 2 回使うので、直前の 1 本を覚えておきます。
    """
    import librosa

    y, sr = load_mono_16k(wav)
    hop = int(round(hop_sec * sr))
    f0, voiced, vprob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=1024, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=4 * hop, hop_length=hop)[0][: len(f0)]
    db = 20 * np.log10(rms + 1e-9)
    # 無音の基準はデジタルの 0 (録音されていない区間) を除いて決めます (0 が多いと基準が下がりすぎるため)
    live = db > -150
    noise = np.percentile(db[live], 10) if live.any() else np.nan
    m = len(db)
    # pyin は確からしさが低いと探す範囲の下限 (fmin) に張り付くので, 下限付近と確からしさの低いフレームは捨てます
    own = (voiced[:m] & (vprob[:m] >= min_prob) & (f0[:m] > fmin * 1.06) & (db > noise + min_db))
    t = np.arange(len(db)) * hop_sec
    st = np.where(own, 12 * np.log2(np.maximum(f0[: len(db)], 1e-9) / 100.0), np.nan)
    return t, own, st, np.where(own, db - noise, np.nan)


def par_voice_series(pf: PhaseFiles, n: int, cfg: Config) -> tuple[dict[str, np.ndarray], str]:
    """参加者の声の音声から, 10 Hz の (声の有無, 声の高さ [半音], 声の大きさ [dB]) を作ります。

    
    どの WAV もフェーズの開始から録られていて, 長さは壁カメラの音声とほぼ同じ (平均の差 0.23 秒) なので
    先頭をそろえて重ねます。声の高さは librosa の pyin, 半音は 100 Hz を 0 とした値です。
    有声で, かつ無音 (フェーズの 10% 点) より voice_min_db_above_noise 以上大きい音だけを参加者自身の声とします
    (離れた人の声は小さく入る)。
    """
    empty = {k: np.full(n, np.nan) for k in ("par_voice", "par_f0_st", "par_voice_db")}
    wav = voice_wav(pf.phase_dir)
    if wav is None:
        return empty, "no_file"
    y, sr = load_mono_16k(wav)
    status = physio_record_status(len(y) / sr, n, cfg)
    if status != "ok":
        return empty, status
    t, own, st, db_rel = voice_track(wav, cfg.voice_hop_sec, cfg.voice_fmin, cfg.voice_fmax,
                                     cfg.voice_min_prob, cfg.voice_min_db_above_noise)
    out = {
        "par_voice": to_grid(t, own.astype(float), n, cfg.grid_hz),   # 箱のうち声だった割合
        "par_f0_st": to_grid(t, st, n, cfg.grid_hz),
        "par_voice_db": to_grid(t, db_rel, n, cfg.grid_hz),
    }
    return out, status


def demo_window(ts: pd.DataFrame, cfg: Config) -> Optional[tuple[int, int]]:
    """参加者が動き出してから, demo_seated_sec 以上続けて座り始めるまでの区間 [開始, 終了) です (無ければ None)。

    PHASE1 は餌を置きに行く移動, PHASE2・3 はデモの移動にあたります。
    """
    hz = cfg.grid_hz
    moving = (ts["par_loco_speed"] > cfg.moving_speed).fillna(False).to_numpy()
    # 歩いている間も膝が曲がって「座っている」と出ることがあるので, 動いていない間だけを座ったとみなします
    seated = ts["par_seated"].fillna(False).to_numpy().astype(bool) & ~moving
    move = find_bouts(moving, hz, cfg.min_event_sec, cfg.merge_gap_sec)
    if not move:
        return None
    start = move[0][0]
    sit = [s for s, _ in find_bouts(seated, hz, cfg.demo_seated_sec, cfg.merge_gap_sec) if s > start]
    return (start, sit[0]) if sit else None


def add_voice_demo_features(
    rec: "FeatureRecorder", ts: pd.DataFrame, cfg: Config
) -> None:
    """参加者の話しかけ方 (声の高さ・大きさ) と犬の反応, デモ中に犬が参加者を見ていた割合を出します。

    どれも割合・中央値・差・相関なので試行の長さに比例しません。声は GoPro，無ければ壁カメラの音です。
    """
    hz = cfg.grid_hz
    voice = ts["par_voice"].to_numpy() > VOICE_ON_FRAC
    has_voice = ts["par_voice"].notna().any()
    f0, vdb = ts["par_f0_st"].to_numpy(), ts["par_voice_db"].to_numpy()
    speed = ts["dog_loco_speed"].to_numpy()

    rec.add("par_voice_ratio", float(np.mean(voice[ts["par_voice"].notna().to_numpy()])) if has_voice else np.nan,
            "参加者が発声していた時間の割合 (GoPro，無ければ壁カメラ)", "割合")
    ok = np.isfinite(f0) & voice   # 声と数えた 0.1 秒の箱だけ (声の割合・発話と同じ定義にそろえる)
    rec.add("par_f0_median_st", float(np.median(f0[ok])) if ok.sum() >= 5 else np.nan,
            "参加者の声の高さの中央値 (100 Hz を 0 とした半音。12 半音 = 1 オクターブ)", "半音")
    rec.add("par_f0_iqr_st", float(np.subtract(*np.percentile(f0[ok], [75, 25]))) if ok.sum() >= 5 else np.nan,
            "参加者の声の高さの四分位範囲 (声の高さの変動の大きさ)", "半音")
    okd = np.isfinite(vdb) & voice
    rec.add("par_voice_level_db", float(np.median(vdb[okd])) if okd.sum() >= 5 else np.nan,
            "参加者の声の大きさの中央値 (そのフェーズの無音との差)", "dB")

    # 発話ごとの声の高さで「高い声」と「低い声」に分け, 話し始めの後の犬の速さの変化を比べる
    bouts = find_bouts(voice, hz, cfg.voice_min_sec, cfg.merge_gap_sec) if has_voice else []
    on = np.array([s for s, _ in bouts]) / hz
    pitch = np.array([np.nanmedian(f0[s:e]) if np.isfinite(f0[s:e]).any() else np.nan for s, e in bouts])
    base, resp = cfg.erp_baseline_sec, cfg.erp_response_sec
    change, _, _ = event_locked_change(speed, on, hz, base, resp)
    rec.add("par_voice_locked_dog_speed_change", change,
            f"参加者の発声開始の直後 {resp:g} 秒の犬の移動速度 − 直前 {base:g} 秒 (正 = 発声後に犬の移動速度が大きい)", "px/s")
    if np.isfinite(pitch).sum() >= 4:
        hi = pitch >= np.nanmedian(pitch)
        c_hi, _, _ = event_locked_change(speed, on[hi & np.isfinite(pitch)], hz, base, resp)
        c_lo, _, _ = event_locked_change(speed, on[~hi & np.isfinite(pitch)], hz, base, resp)
        diff = c_hi - c_lo if np.isfinite(c_hi) and np.isfinite(c_lo) else np.nan
    else:
        diff = np.nan
    rec.add("par_high_pitch_dog_speed_diff", diff,
            "声の高い発話の後の犬の移動速度の変化 − 声の低い発話の後 (高い・低い = フェーズ内の中央値以上・未満。正 = 高い声の後のほうが移動速度が大きい)",
            "px/s")
    lag, corr = best_lag(np.nan_to_num(vdb, nan=0.0) if has_voice else vdb, speed, hz, cfg.speech_acc_max_lag_sec)
    rec.add("par_voice_to_dog_speed_lag_sec", lag,
            f"参加者の声の大きさと犬の移動速度の時間差相関が最大になるずれ (±{cfg.speech_acc_max_lag_sec:g} 秒。正 = 声が先)", "秒")
    rec.add("par_voice_to_dog_speed_corr", corr, "そのずれでの時間差相関 (声が無い時刻は 0 dB として扱う)", "相関")

    # デモ中 (参加者が動き出してから座るまで) に犬が参加者を見ていた割合
    win = demo_window(ts, cfg)
    gaze = ts["dog_gaze_angle_par"].to_numpy() if "dog_gaze_angle_par" in ts else np.full(len(ts), np.nan)
    ratio = np.nan
    if win is not None:
        g = gaze[win[0]: win[1]]
        known = np.isfinite(g)
        if known.sum() >= 2 * hz:
            ratio = float(np.mean(g[known] < cfg.gaze_deg))
    rec.add("dog_gaze_par_demo_ratio", ratio,
            f"参加者が動き出してから座る ({cfg.demo_seated_sec:g} 秒以上) までの間, 犬が参加者の方向を向いていた割合 "
            f"(頭の向きと参加者方向の差 {cfg.gaze_deg:g} 度未満。向きが分かる時間のうち。PHASE1 は餌を置く移動, PHASE2・3 はデモ)", "割合")


def median_diff(x: np.ndarray, a: np.ndarray, b: np.ndarray, min_n: int) -> float:
    """場面 a での x の中央値 − 場面 b での中央値 です。どちらかが min_n 未満なら NaN です。"""
    xa, xb = x[a & np.isfinite(x)], x[b & np.isfinite(x)]
    if len(xa) < min_n or len(xb) < min_n:
        return np.nan
    return float(np.median(xa) - np.median(xb))


def add_posture_features(
    rec: "FeatureRecorder", ts: pd.DataFrame, cfg: Config
) -> None:
    """犬の 3D 姿勢 (鼻の床からの高さ, 腰〜後ろ足先の長さ) の時間の特徴量と, 参加者とのやり取りを出します。

    どれも割合・中央値・差・傾き・1 分あたりなので試行の長さに比例しません。
    """
    hz = cfg.grid_hz
    nose = ts["dog_nose_height_bl"].to_numpy()
    hip = ts["dog_hip_paw_bl"].to_numpy()
    nose_ok = np.isfinite(nose)
    low = nose_ok & (nose < cfg.nose_low_bl)
    min_n = int(2 * hz)

    def med(x):
        return float(np.nanmedian(x)) if np.isfinite(x).sum() >= min_n else np.nan

    def iqr(x):
        return float(np.subtract(*np.nanpercentile(x, [75, 25]))) if np.isfinite(x).sum() >= min_n else np.nan

    rec.add("dog_nose_height_median", med(nose), "犬の鼻の床からの高さの中央値 (3D 骨格。床 = 足先の最も低い高さ。首–尾長で正規化した無次元量)", "首–尾長")
    rec.add("dog_nose_height_iqr", iqr(nose), "犬の鼻の高さの四分位範囲 (鼻の高さの変動幅。首–尾長で正規化した無次元量)", "首–尾長")
    rec.add("dog_nose_low_ratio", float(np.mean(low[nose_ok])) if nose_ok.sum() >= min_n else np.nan,
            f"犬の鼻の高さが {cfg.nose_low_bl:g} 首–尾長 未満だった時間の割合 (高さが分かる時間のうち)",
            "割合")
    bouts = find_bouts(low, hz, cfg.nose_low_min_sec, cfg.merge_gap_sec)
    known_min = nose_ok.sum() / hz / 60.0
    rec.add("dog_nose_low_per_min", len(bouts) / known_min if nose_ok.sum() >= min_n else np.nan,
            f"犬の鼻の高さが {cfg.nose_low_bl:g} 首–尾長 未満の状態が {cfg.nose_low_min_sec:g} 秒以上続いた回数 / 分 (高さが分かる時間あたり)", "回/分")
    _, slope = early_and_trend(nose, hz, cfg)
    rec.add("ts_dog_nose_height_trend_per_min", slope, "犬の鼻の高さの傾き (正 = フェーズの後半ほど鼻の高さが大きい)", "首–尾長/分")
    rec.add("dog_hip_paw_median", med(hip), "犬の腰 (後ろ足の付け根) 〜後ろ足先の長さの中央値 (首–尾長で正規化した無次元量。座位で小さくなる。上から見ると歩行でも小さく見える)", "首–尾長")
    rec.add("dog_hip_paw_iqr", iqr(hip), "犬の腰〜後ろ足先の長さの四分位範囲 (首–尾長で正規化した無次元量)", "首–尾長")
    _, slope = early_and_trend(hip, hz, cfg)
    rec.add("ts_dog_hip_paw_trend_per_min", slope, "犬の腰〜後ろ足先の長さの傾き (負 = 後半ほど腰〜後ろ足先の長さが小さい)", "首–尾長/分")

    # 参加者とのやり取り: 近くにいるとき / 遠いとき, 声のあと, デモ中
    dist = ts["dist_dog_par"].to_numpy() if "dist_dog_par" in ts else np.full(len(ts), np.nan)
    near, far = dist < cfg.near_px, dist >= cfg.near_px
    rec.add("dog_nose_height_near_far_diff", median_diff(nose, near, far, min_n),
            f"距離 {cfg.near_px:g} px 未満のときの犬の鼻の高さ − {cfg.near_px:g} px 以上のとき (正 = 距離が小さいときのほうが鼻の高さが大きい)", "首–尾長")
    rec.add("dog_hip_paw_near_far_diff", median_diff(hip, near, far, min_n),
            f"距離 {cfg.near_px:g} px 未満のときの犬の腰〜後ろ足先の長さ − 以上のとき (負 = 距離が小さいときのほうが長さが小さい)", "首–尾長")
    voice = ts["par_voice"].to_numpy() > VOICE_ON_FRAC
    v_bouts = find_bouts(voice, hz, cfg.voice_min_sec, cfg.merge_gap_sec) if ts["par_voice"].notna().any() else []
    on = np.array([s for s, _ in v_bouts]) / hz
    base, resp = cfg.erp_baseline_sec, cfg.erp_response_sec
    change, _, _ = event_locked_change(nose, on, hz, base, resp)
    rec.add("par_voice_locked_dog_nose_height_change", change,
            f"参加者の発声開始の直後 {resp:g} 秒の犬の鼻の高さ − 直前 {base:g} 秒 (正 = 発声後に鼻の高さが大きい)", "首–尾長")
    change, _, _ = event_locked_change(hip, on, hz, base, resp)
    rec.add("par_voice_locked_dog_hip_paw_change", change,
            f"参加者の発声開始の直後 {resp:g} 秒の犬の腰〜後ろ足先の長さ − 直前 {base:g} 秒 (負 = 発声後に長さが小さい)", "首–尾長")
    win = demo_window(ts, cfg)
    ratio = np.nan
    if win is not None:
        k = nose_ok[win[0]: win[1]]
        if k.sum() >= min_n:
            ratio = float(np.mean(low[win[0]: win[1]][k]))
    rec.add("dog_nose_low_demo_ratio", ratio,
            f"参加者のデモ中に犬の鼻の高さが {cfg.nose_low_bl:g} 首–尾長未満だった時間の割合 (デモ = 参加者が動き出してから座るまで。高さが分かる時間のうち)", "割合")


def log_mean_ratio(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """場面 a での x の平均 ÷ 場面 b での平均 の対数です (正 = a のほうが大きい)。"""
    xa, xb = x[a & np.isfinite(x)], x[b & np.isfinite(x)]
    if not len(xa) or not len(xb):
        return np.nan
    ma, mb = float(np.mean(xa)), float(np.mean(xb))
    return float(np.log(ma / mb)) if ma > 0 and mb > 0 else np.nan


def add_physio_features(
    rec: "FeatureRecorder", ts: pd.DataFrame, events: pd.DataFrame, cfg: Config
) -> None:
    """人の発話に犬の心拍がどう応じるか、犬の体の動きに参加者の皮膚電位 (EDA) がどう応じるかを出します。

    心拍と EDA は刺激から数秒遅れて変わるので、反応区間は physio_response_sec 秒、
    相互相関は ±physio_max_lag_sec 秒で見ます。どれも差・比・相関なので試行の長さに比例しません。
    """
    hz = cfg.grid_hz
    hr, eda, acc = (ts[c].to_numpy() for c in ("dog_hr", "par_eda", "dog_acc"))
    speech = ts["speech_prob"].to_numpy()
    base, resp, max_lag = cfg.erp_baseline_sec, cfg.physio_response_sec, cfg.physio_max_lag_sec

    # --- 人の発話 → 犬の心拍 ---
    change, peak, used = event_locked_change(hr, onsets(events, "speech"), hz, base, resp)
    rec.add("speech_locked_dog_hr_change", change,
            f"発話の直後 {resp:g} 秒の犬の心拍数 − 直前 {base:g} 秒 (正 = 発話後に犬の心拍数が大きい)", "bpm")
    rec.add("speech_locked_dog_hr_peak_sec", peak, "発話の後、犬の心拍数の変化が最大になる時刻", "秒")
    rec.add("speech_locked_hr_n_events", used, "上の 2 つの計算に使えた発話の数", "回")
    rec.add("dog_hr_speech_logratio",
            log_mean_ratio(hr, speech > cfg.speech_threshold, speech <= cfg.speech_threshold),
            "発話の確率が閾値を超えた間の犬の心拍数の平均 ÷ 超えない間 の対数 (正 = 発話中のほうが心拍数が大きい)", "log 比")
    lag, corr = best_lag(speech, hr, hz, max_lag)
    rec.add("speech_to_dog_hr_lag_sec", lag,
            f"発話の確率と犬の心拍数の相関が最大になるずれ (±{max_lag:g} 秒。正 = 発話が先)", "秒")
    rec.add("speech_to_dog_hr_corr", corr, "そのずれでの時間差相関", "相関")

    # --- 犬の体の動き → 参加者の EDA ---
    if np.isfinite(acc).any():
        q = np.nanquantile(acc, cfg.acc_burst_quantile)
        burst, calm = acc > q, acc <= q
        # 分位点の付近で上下する 1 標本だけの山を拾わないよう、イベントと同じ規則で区間にしてから動き出しを取ります
        burst_on = np.array([s for s, _ in find_bouts(burst, hz, cfg.min_event_sec, cfg.merge_gap_sec)]) / hz
    else:
        burst = calm = np.zeros(len(acc), bool)
        burst_on = np.array([])
    change, peak, used = event_locked_change(eda, burst_on, hz, base, resp)
    rec.add("dog_acc_burst_locked_par_eda_change", change,
            f"犬の加速度が大きくなり始めた (加速度がフェーズの上位 {1 - cfg.acc_burst_quantile:.0%} に入った) 直後 {resp:g} 秒の"
            f"参加者の EDA − 直前 {base:g} 秒 (正 = 犬の加速度が上位に入った後に参加者の EDA が大きい)", "µS")
    rec.add("dog_acc_burst_locked_par_eda_peak_sec", peak, "犬の加速度が上位に入った後、参加者の EDA の変化が最大になる時刻", "秒")
    rec.add("dog_acc_burst_locked_eda_n_events", used, "上の 2 つの計算に使えた、加速度が上位に入り始めた回数", "回")
    rec.add("par_eda_dog_acc_burst_logratio", log_mean_ratio(eda, burst, calm),
            "犬の加速度が上位の区間の参加者 EDA の平均 ÷ それ以外 の対数 (上位 = フェーズ内の上位。正 = 上位の区間のほうが EDA が大きい)", "log 比")
    lag, corr = best_lag(acc, eda, hz, max_lag)
    rec.add("dog_acc_to_par_eda_lag_sec", lag,
            f"犬の加速度と参加者の EDA の相関が最大になるずれ (±{max_lag:g} 秒。正 = 犬の動きが先)", "秒")
    rec.add("dog_acc_to_par_eda_corr", corr, "そのずれでの時間差相関", "相関")


def add_hypothesis_features(
    rec: "FeatureRecorder", ts: pd.DataFrame, events: pd.DataFrame, cfg: Config
) -> None:
    """3 つの仮説 (H1〜H3) を確かめる特徴量を出します。どれも割合・時間・比・相関なので試行の長さに比例しません。

    H1 行き詰まると人を頼る: 犬が止まった後、すぐに参加者を見るか。止まって人を見ている間に犬の心拍が上がるか。
    H2 人の緊張が犬にうつる: 参加者の EDA (と心拍) の変化に、犬の心拍が後からついてくるか。
    H3 犬に見られたら人が応える: 犬が参加者を見た直後に、人が話しかけるか。
    """
    hz = cfg.grid_hz
    win, quick = cfg.response_window_sec, cfg.quick_response_sec
    dog_hr, eda, par_hr = (ts[c].to_numpy() for c in ("dog_hr", "par_eda", "par_hr"))
    gaze_angle = ts["dog_gaze_angle_par"].to_numpy() if "dog_gaze_angle_par" in ts else np.full(len(ts), np.nan)
    looking = gaze_angle < cfg.gaze_deg

    # --- H1: 犬が止まった (移動 → 止まる が min_event_sec 以上続く) 後、参加者を見るまで ---
    state = dog_states(ts, cfg)
    stops = [(s, e) for s, e in find_bouts((state == 0) | (state == 1), hz, cfg.min_event_sec, cfg.merge_gap_sec)
             if s > 0 and state[s - 1] == 2]
    lat = []
    for s, e in stops:
        # 止まった瞬間にもう参加者を向いていた (向かって歩いてきて止まった) ものは「頼る」と区別できないので除き、
        # 見る範囲は止まっている間 (最長 win 秒) に限ります
        if not np.isfinite(gaze_angle[s]) or looking[s]:
            continue
        seg = slice(s, min(e, s + int(win * hz)))
        hit = np.flatnonzero(looking[seg])
        lat.append(hit[0] / hz if len(hit) else np.nan)
    lat_arr = np.array(lat)
    rec.add("stop_to_par_gaze_quick_rate", float(np.mean(lat_arr <= quick)) if len(lat_arr) else np.nan,
            f"犬が停止してから {quick:g} 秒以内に停止したまま参加者の方向を向いた割合 (停止 = 移動速度 {cfg.moving_speed:g} px/s 以下) "
            "(停止した時点で参加者の方向を向いていなかった停止だけ。H1)", "割合")
    rec.add("stop_to_par_gaze_latency_median", np.nanmedian(lat_arr) if np.isfinite(lat_arr).any() else np.nan,
            f"犬が停止してから参加者の方向を向くまでの時間の中央値 (停止 = 移動速度 {cfg.moving_speed:g} px/s 以下。停止中・{win:g} 秒以内に向いた分だけ)", "秒")
    rec.add("stop_n_events", len(lat_arr), "上の 2 つの計算に使えた停止の数", "回")
    rec.add("dog_hr_look_still_logratio", log_mean_ratio(dog_hr, state == 0, state == 2),
            f"停止して参加者の方向を向いている間 (移動速度 {cfg.moving_speed:g} px/s 以下) の犬の心拍数の平均 ÷ 移動中 の対数 (正 = 停止して参加者の方向を向いている間のほうが心拍数が大きい)",
            "log 比")

    # --- H2: 参加者の EDA → 犬の心拍 ---
    max_lag = cfg.physio_max_lag_sec
    gz = cfg.granger_hz
    # 生体信号はゆっくりした傾向を持ち、そのままでは全部のずれで相関が高くなるので、2 Hz の変化量 (差分) にして見ます
    eda_d, hr_d, par_hr_d = (np.diff(downsample(x, hz, gz)) for x in (eda, dog_hr, par_hr))
    lag, corr = best_lag(eda_d, hr_d, gz, max_lag)
    rec.add("par_eda_to_dog_hr_lag_sec", lag,
            f"参加者の EDA の変化と犬の心拍数の変化の相関が最大になるずれ (±{max_lag:g} 秒。正 = 参加者の EDA が先)", "秒")
    rec.add("par_eda_to_dog_hr_corr", corr, "そのずれでの時間差相関 (2 Hz の変化量どうし)", "相関")
    p = max(1, int(round(cfg.physio_granger_lag_sec * gz)))
    f_eh, _ = granger_f(eda_d, hr_d, p)
    f_he, _ = granger_f(hr_d, eda_d, p)
    rec.add("ts_granger_par_eda_to_dog_hr_F", f_eh,
            f"参加者の EDA の変化の過去 {cfg.physio_granger_lag_sec:g} 秒が犬の心拍数の変化の予測を良くする度合い (グレンジャー因果の F 値)",
            "F 値")
    rec.add("ts_granger_dog_hr_to_par_eda_F", f_he, "逆向き (犬の心拍数の変化 → 参加者の EDA の変化) の F 値", "F 値")
    rec.add("ts_granger_par_eda_dog_hr_direction",
            float(np.log(f_eh / f_he)) if np.isfinite(f_eh) and np.isfinite(f_he) and f_eh > 0 and f_he > 0 else np.nan,
            "log(F[参加者の EDA→犬の心拍] / F[犬の心拍→参加者の EDA])。正 = 参加者の EDA の変化が先行", "対数比")
    # EDA の上がり始め (EDA の 1 秒の傾きがフェーズの上位 25% に入った区間の始まり) の後の犬の心拍
    k = int(cfg.eda_slope_sec * hz)
    slope = np.full(len(eda), np.nan)
    if len(eda) > k:
        slope[k:] = (eda[k:] - eda[:-k]) / cfg.eda_slope_sec
    if np.isfinite(slope).any():
        q = np.nanquantile(slope, cfg.eda_rise_quantile)
        rising = (slope > q) & (slope > 0)
        # 傾きは直前 eda_slope_sec 秒の差なので、上がり始めはその分さかのぼります
        rise_on = np.array([max(0, s - k) for s, _ in find_bouts(rising, hz, cfg.min_event_sec, cfg.merge_gap_sec)]) / hz
    else:
        rise_on = np.array([])
    change, _, used = event_locked_change(dog_hr, rise_on, hz, cfg.erp_baseline_sec, cfg.physio_response_sec)
    rec.add("par_eda_rise_locked_dog_hr_change", change,
            f"参加者の EDA が上がり始めた直後 {cfg.physio_response_sec:g} 秒の犬の心拍数 − 直前 {cfg.erp_baseline_sec:g} 秒 "
            "(正 = EDA の上がり始めの後に犬の心拍数が大きい)", "bpm")
    rec.add("par_eda_rise_n_events", used, "上の計算に使えた EDA の上がり始めの回数", "回")
    lag, corr = best_lag(par_hr_d, hr_d, gz, max_lag)
    rec.add("par_hr_to_dog_hr_lag_sec", lag,
            f"参加者の心拍数 (Empatica の脈拍) の変化と犬の心拍数の変化の相関が最大になるずれ (±{max_lag:g} 秒。正 = 参加者が先)", "秒")
    rec.add("par_hr_to_dog_hr_corr", corr, "そのずれでの時間差相関 (2 Hz の変化量どうし)", "相関")

    # --- H3: 犬が参加者を見た → 人が話す ---
    gaze_on, speech_on = onsets(events, "dog_gaze", "par"), onsets(events, "speech")
    has_speech = ts["speech_prob"].notna().any()
    lat = response_latencies(gaze_on, speech_on, win) if has_speech else np.array([])
    rec.add("dog_gaze_to_speech_quick_rate", float(np.mean(lat <= quick)) if len(lat) else np.nan,
            f"犬が参加者の方向を向いてから {quick:g} 秒以内に参加者が発話を始めた割合 (H3)", "割合")
    rec.add("dog_gaze_to_speech_latency_median", np.nanmedian(lat) if np.isfinite(lat).any() else np.nan,
            f"犬が参加者の方向を向いてから参加者が発話を始めるまでの時間の中央値 ({win:g} 秒以内に話した分だけ)", "秒")
    rec.add("dog_gaze_n_events", len(lat), "上の 2 つの計算に使えた、犬が参加者の方向を向いた回数", "回")
    duration = len(ts) / hz
    after = sum(int(((speech_on > g) & (speech_on <= g + quick)).sum()) for g in gaze_on)
    after_sec = sum(min(quick, duration - g) for g in gaze_on)  # フェーズの終わりを超える窓は短く数えます
    base_rate = len(speech_on) / duration if duration > 0 else np.nan
    rec.add("speech_rate_after_dog_gaze_ratio",
            (after / after_sec) / base_rate if has_speech and after_sec > 0 and base_rate > 0 else np.nan,
            f"犬が参加者の方向を向いた直後 {quick:g} 秒の発話の開始頻度 ÷ フェーズ全体の頻度 (1 より大きい = 向いた直後に発話が多い)",
            "比")


def add_par_watch_features(rec: "FeatureRecorder", ts: pd.DataFrame, cfg: Config) -> None:
    """参加者が犬を見ていた割合を、場面ごとに出します (GoPro に犬が写っている = 見ている)。

    PHASE2・3 では、参加者が動く (デモ) 間は犬は押さえられ、犬が動く間は参加者は座っている。
    そこで「座っている間」「動いている間」「犬が動いている間」「犬がこちらを見ている間」に分けます。
    どれも割合なので試行の長さに比例しません。
    """
    watch = ts["par_watch_dog"]
    known = watch.notna()

    def watch_ratio(mask: pd.Series) -> float:
        sel = known & mask.fillna(False).astype(bool)
        return float(watch[sel].mean()) if sel.sum() >= cfg.watch_min_sec * cfg.grid_hz else np.nan

    rec.add("par_watch_dog_ratio", watch_ratio(pd.Series(True, index=ts.index)),
            "参加者の GoPro に犬の骨格が写っていた時間の割合", "割合")
    rec.add("par_watch_dog_seated_ratio", watch_ratio(ts["par_seated"] == 1),
            "参加者が座っている間に、参加者の GoPro に犬が写っていた割合 (PHASE2・3 では犬を放した後の場面)", "割合")
    rec.add("par_watch_dog_moving_ratio", watch_ratio(ts["par_loco_speed"] > cfg.moving_speed),
            "参加者が移動している間に、参加者の GoPro に犬が写っていた割合 (PHASE2・3 ではデモの場面)", "割合")
    rec.add("par_watch_dog_while_dog_moving_ratio", watch_ratio(ts["dog_loco_speed"] > cfg.moving_speed),
            "犬が移動している間に、参加者の GoPro に犬が写っていた割合", "割合")
    rec.add("mutual_gaze_par_dog_ratio", watch_ratio(ts["dog_gaze_angle_par"] < cfg.gaze_deg),
            f"犬が参加者の方向を向いていた (頭の向きと参加者方向の差 {cfg.gaze_deg:.0f} 度未満) 間に、参加者の GoPro に犬が写っていた割合", "割合")


# ============================================================================
# [2] 10 Hz の共通時間軸
# ============================================================================


def to_grid(t: np.ndarray, values: np.ndarray, n_bins: int, hz: float) -> np.ndarray:
    """フレームの値を 1/hz 秒ごとの箱に入れて平均します。

    箱にフレームが 1 つも無ければ NaN です (補間はしません)。
    values は (n,) でも (n, k) でも構いません。
    """
    v = np.asarray(values, dtype=float)
    flat = v.reshape(len(v), -1)
    t = np.asarray(t, dtype=float)
    idx = np.floor(np.nan_to_num(t, nan=-1.0) * hz).astype(
        np.int64
    )  # NaN の時刻は箱の外 (-1) へ
    sums = np.zeros((n_bins, flat.shape[1]))
    counts = np.zeros((n_bins, flat.shape[1]))
    ok_t = np.isfinite(t) & (idx >= 0) & (idx < n_bins)
    for col in range(flat.shape[1]):
        ok = ok_t & np.isfinite(flat[:, col])
        np.add.at(sums[:, col], idx[ok], flat[ok, col])
        np.add.at(counts[:, col], idx[ok], 1.0)
    with np.errstate(invalid="ignore"):
        out = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return out.reshape((n_bins,) + v.shape[1:])


def smooth(x: np.ndarray, hz: float, sec: float) -> np.ndarray:
    """移動平均で平滑化します (NaN は無視、全部 NaN の窓は NaN)。"""
    win = max(1, int(round(sec * hz)))
    if x.ndim == 1:
        return pd.Series(x).rolling(win, center=True, min_periods=1).mean().to_numpy()
    return pd.DataFrame(x).rolling(win, center=True, min_periods=1).mean().to_numpy()


def velocity(xy: np.ndarray, hz: float, smooth_sec: float) -> np.ndarray:
    """(n, 2) の位置から (n, 2) の速度 [px/秒] を求めます。"""
    p = smooth(xy, hz, smooth_sec)
    v = np.full_like(p, np.nan)
    v[1:-1] = (p[2:] - p[:-2]) * hz / 2.0
    return v


def norm2(v: np.ndarray) -> np.ndarray:
    return np.linalg.norm(v, axis=-1)


# ============================================================================
# [3] 参加者の選別
# ============================================================================


@dataclass
class GridTrack:
    """10 Hz にそろえたヒト 1 人分の値です。"""

    pelvis: np.ndarray
    shoulder: np.ndarray
    nose: np.ndarray
    lwrist: np.ndarray
    rwrist: np.ndarray
    knee_deg: np.ndarray
    limb_speed: np.ndarray
    loco_speed: np.ndarray  # 骨盤の移動速度 √(vx² + vy²) [px/秒]
    seated: np.ndarray  # bool
    visible: np.ndarray  # bool


def grid_human_track(tr: HumanTrack, t: np.ndarray, n: int, cfg: Config) -> GridTrack:
    hz = cfg.grid_hz
    g = {
        name: to_grid(t, getattr(tr, name), n, hz)
        for name in (
            "pelvis",
            "shoulder",
            "nose",
            "lwrist",
            "rwrist",
            "knee_deg",
            "limb_speed",
        )
    }
    loco = norm2(velocity(g["pelvis"], hz, cfg.smooth_sec))
    return GridTrack(
        pelvis=g["pelvis"],
        shoulder=g["shoulder"],
        nose=g["nose"],
        lwrist=g["lwrist"],
        rwrist=g["rwrist"],
        knee_deg=g["knee_deg"],
        limb_speed=g["limb_speed"],
        loco_speed=loco,
        seated=g["knee_deg"] < cfg.seated_knee_deg,
        visible=np.isfinite(g["pelvis"]).all(axis=1),
    )


def find_participant_seat(
    tracks: dict[int, GridTrack], cfg: Config
) -> Optional[np.ndarray]:
    """「座っていて止まっている」骨盤の位置が最も集まる場所 (席) を返します。"""
    points = []
    for tr in tracks.values():
        ok = tr.visible & tr.seated & (tr.loco_speed < cfg.still_speed)
        points.append(tr.pelvis[ok])
    pts = np.concatenate(points) if points else np.empty((0, 2))
    if len(pts) < int(2 * cfg.grid_hz):  # 合計 2 秒も座っていなければ席は不明
        return None
    cells = np.floor(pts / cfg.seat_cell_px).astype(int)
    uniq, counts = np.unique(cells, axis=0, return_counts=True)
    center = (uniq[np.argmax(counts)] + 0.5) * cfg.seat_cell_px
    near = norm2(pts - center) < cfg.seat_radius_px
    return np.median(pts[near], axis=0) if near.any() else center


def at_seat(tr: GridTrack, seat: np.ndarray, cfg: Config) -> np.ndarray:
    """このフレームで「席の近くに座っている」か (参加者である証拠) を返します。"""
    return tr.visible & tr.seated & (norm2(tr.pelvis - seat) < cfg.seat_radius_px)


def viterbi_two_states(
    cost_a: np.ndarray, cost_b: np.ndarray, switch: float
) -> np.ndarray:
    """2 状態の Viterbi です。状態 0 = A が参加者、状態 1 = B が参加者。

    各フレームのコストの合計 + 入れ替わり回数 × switch が最小になる並びを返します。
    コストが両方 0 のフレーム (証拠なし) では、直前の状態がそのまま続きます。
    """
    n = len(cost_a)
    costs = np.stack([cost_a, cost_b], axis=1)
    total = costs[0].copy()
    back = np.zeros((n, 2), dtype=np.int8)
    for i in range(1, n):
        stay = total
        swap = total[::-1] + switch
        back[i] = np.where(stay <= swap, [0, 1], [1, 0])
        total = np.minimum(stay, swap) + costs[i]
    states = np.zeros(n, dtype=np.int8)
    states[-1] = int(np.argmin(total))
    for i in range(n - 1, 0, -1):
        states[i - 1] = back[i, states[i]]
    return states


@dataclass
class RoleAssignment:
    par_track: np.ndarray  # (n,) 各フレームで参加者だった track_id (不明は -1)
    seat: Optional[np.ndarray]
    method: str
    switch_count: (
        int  # 席の推定で ID の入れ替わりを直した回数 (person_id_switch では 0)
    )
    evidence_ratio: float = (
        np.nan
    )  # 席の推定: 参加者が席に座っていた割合 / person_id_switch: 役割が決まった箱の割合


def assign_roles(tracks: dict[int, GridTrack], n: int, cfg: Config) -> RoleAssignment:
    """PERSON_ID_SWITCH の記録が無い動画で、参加者 (座っている人) の track_id を推定します。"""
    ids = sorted(tracks)
    none = np.full(n, -1)
    if not ids:
        return RoleAssignment(none, None, "no_human", 0)
    seat = find_participant_seat(tracks, cfg)

    if len(ids) == 1:
        # 1 人しか映っていなければ、席に座っていることが多い場合だけ参加者とします
        tid = ids[0]
        is_par = (
            seat is not None and float(np.mean(at_seat(tracks[tid], seat, cfg))) > 0.3
        )
        return RoleAssignment(
            np.full(n, tid if is_par else -1), seat, "single_track", 0, float(is_par)
        )

    a, b = ids[0], ids[1]  # 3 人目以降は使いません
    if seat is None:
        # 誰も座っていない: 後半でより動かない人を参加者とします
        half = slice(n // 2, n)
        still_a = np.nanmedian(tracks[a].loco_speed[half])
        still_b = np.nanmedian(tracks[b].loco_speed[half])
        return RoleAssignment(
            np.full(n, a if still_a <= still_b else b), None, "least_motion", 0
        )

    # 「A が参加者」と仮定したのに B が席に座っていたら 1 点の罰点、逆も同じです。
    # 誰も席に座っていない間 (参加者が歩いている時間など) は罰点 0 なので、
    # トラッカーの ID がそのまま引き継がれます。
    seat_a = at_seat(tracks[a], seat, cfg).astype(float)
    seat_b = at_seat(tracks[b], seat, cfg).astype(float)
    states = viterbi_two_states(seat_b, seat_a, cfg.switch_penalty * cfg.grid_hz / 10.0)   # 罰点は 10 Hz の値。fps が違っても同じ秒数にする (#872)
    par = np.where(states == 0, a, b)
    evidence = float(np.mean(np.where(states == 0, seat_a, seat_b)))
    return RoleAssignment(
        par, seat, "seat_viterbi", int(np.sum(np.diff(states) != 0)), evidence
    )


def roles_from_switch_sheet(
    ids: np.ndarray, t: np.ndarray, n: int, cfg: Config
) -> RoleAssignment:
    """PERSON_ID_SWITCH のフレームごとの参加者 track_id を 10 Hz の役割に直します。

    箱の中のフレームがすべて同じ track_id (1 / 2) のときだけ参加者とし、それ以外の箱は -1 (不明) です。
    """
    tracked = np.isin(ids, PARTICIPANT_TRACK_IDS)
    mean_id = to_grid(t, np.where(tracked, ids, np.nan).astype(float), n, cfg.grid_hz)
    bad = to_grid(
        t, (~tracked).astype(float), n, cfg.grid_hz
    )  # 箱の中の「使えない」フレームの割合
    ok = np.isin(mean_id, [float(x) for x in PARTICIPANT_TRACK_IDS]) & (bad == 0)
    par = np.where(ok, np.nan_to_num(mean_id), -1).astype(int)
    # シートの ID は常に同じ参加者なので、track の入れ替わり (モデル側の都合) は数えません
    return RoleAssignment(par, None, "person_id_switch", 0, float(np.mean(ok)))


def pick_by_role(
    tracks: dict[int, GridTrack], role_ids: np.ndarray, name: str
) -> np.ndarray:
    """フレームごとに、その役割の人の値 (属性 name) を取り出します。"""
    sample = getattr(next(iter(tracks.values())), name)
    out = np.full(sample.shape, np.nan)
    for tid, tr in tracks.items():
        mask = role_ids == tid
        out[mask] = getattr(tr, name)[mask]
    return out


# ============================================================================
# [2'] 音声: AST (AudioSet) で 発話 と 犬の発声 の確率を出す
# ============================================================================

_AST_PIPELINE = None


def get_ast_pipeline():
    """AST の分類パイプラインを 1 回だけ作ります (EVENT_MODEL で差し替え可)。"""
    global _AST_PIPELINE
    if _AST_PIPELINE is None:
        import torch
        from transformers import pipeline

        _AST_PIPELINE = pipeline(
            "audio-classification",
            model=resolve_model("EVENT_MODEL"),
            device=0 if torch.cuda.is_available() else -1,
        )
    return _AST_PIPELINE


def load_mono_16k(path: Path) -> tuple[np.ndarray, int]:
    """WAV を読み、モノラル 16 kHz にします (AST の入力形式)。"""
    from scipy.signal import resample_poly

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        g = np.gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    return mono, 16000


def audio_series(
    pf: PhaseFiles, n: int, cfg: Config
) -> tuple[dict[str, np.ndarray], str]:
    """10 Hz の 音量 [dBFS]・発話確率・犬の発声確率 を返します。"""
    empty = {
        k: np.full(n, np.nan) for k in ("audio_rms_db", "speech_prob", "dog_vocal_prob")
    }
    if pf.wav is None or sf is None:
        return empty, "no_wav"
    mono, sr = load_mono_16k(pf.wav)
    hz = cfg.grid_hz

    # 音量: 箱ごとの RMS。30 fps の箱は 533.3 サンプルで割り切れず、幅を整数に切ると時間軸からずれていくので、
    # 箱の端を時間軸から丸めて決めます
    edges = np.round(np.arange(n + 1) * sr / hz).astype(int)
    edges = edges[edges <= len(mono)]
    rms = [np.sqrt(np.mean(mono[a:b] ** 2)) for a, b in zip(edges[:-1], edges[1:])]
    rms_db = 20 * np.log10(np.asarray(rms, dtype=float) + 1e-10)
    out = dict(empty)
    out["audio_rms_db"][: len(rms_db)] = rms_db

    # AST: 1 秒の窓を 0.5 秒ずつずらし、窓の中心時刻の値とします
    try:
        clf = get_ast_pipeline()
    except Exception as exc:  # transformers が無い等。音量だけは残します
        print(f"[AUDIO] AST を使えません: {exc}")
        return out, "ast_unavailable"
    centers, speech, dog = ast_scores(pf.wav, clf, cfg.audio_window_sec, cfg.audio_hop_sec)
    grid_t = (np.arange(n) + 0.5) / hz
    # 窓の中心どうしの間は線形につなぎます (音声は途切れないので補間してよい)
    out["speech_prob"] = np.clip(
        np.interp(grid_t, centers, speech, left=np.nan, right=np.nan), 0, 1
    )
    out["dog_vocal_prob"] = np.interp(grid_t, centers, dog, left=np.nan, right=np.nan)
    return out, "ok"


@lru_cache(maxsize=1)
def ast_scores(wav: Path, clf: Any, window_sec: float, hop_sec: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """AST の (窓の中心の時刻, 発話の確率, 犬の声の確率) です。1 秒の窓を 0.5 秒ずつずらします。

    同じフェーズを 10 Hz と動画のフレームの 2 回使うので、直前の 1 本を覚えておきます。
    """
    mono, sr = load_mono_16k(wav)
    win, hop = int(window_sec * sr), int(hop_sec * sr)
    starts = list(range(0, max(1, len(mono) - win + 1), hop))
    clips = [{"raw": mono[s : s + win], "sampling_rate": sr} for s in starts]
    results = clf(clips, top_k=None, batch_size=16)
    centers = (np.array(starts) + win / 2) / sr
    speech = np.array(
        [sum(r["score"] for r in res if r["label"] in SPEECH_LABELS) for res in results]
    )
    dog = np.array(
        [
            max(
                (r["score"] for r in res if r["label"] in DOG_VOCAL_LABELS), default=0.0
            )
            for res in results
        ]
    )
    return centers, speech, dog


# ============================================================================
# [4] 相互作用の時系列
# ============================================================================


def angle_between_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """2D ベクトル u と v のなす角 [度] です。"""
    nu, nv = norm2(u), norm2(v)
    cos = np.sum(u * v, axis=-1) / np.maximum(nu * nv, EPS)
    return np.where(
        (nu > EPS) & (nv > EPS), np.degrees(np.arccos(np.clip(cos, -1, 1))), np.nan
    )


def toward_speed(
    mover_v: np.ndarray, mover_p: np.ndarray, target_p: np.ndarray
) -> np.ndarray:
    """mover が target に向かう速度成分 [px/秒] です (正 = 近づく)。"""
    direction = target_p - mover_p
    unit = direction / np.maximum(norm2(direction), EPS)[:, None]
    return np.sum(mover_v * unit, axis=1)


def build_interaction_series(
    dog: Optional[DogPose],
    tracks: dict[int, GridTrack],
    roles: RoleAssignment,
    audio: dict[str, np.ndarray],
    n: int,
    cfg: Config,
) -> pd.DataFrame:
    """10 Hz の相互作用の時系列を 1 つの表にします。1 列 = 1 つの意味です。

    列名の規則: ``<誰>_<何>`` 。人は par (参加者) だけです。
    """
    hz = cfg.grid_hz
    df = pd.DataFrame({"t_sec": np.arange(n) / hz})
    nan2 = np.full((n, 2), np.nan)

    # --- 犬 ---
    if dog is not None:
        d_center = to_grid(dog.t, dog.center, n, hz)
        d_nose = to_grid(dog.t, dog.nose, n, hz)
        d_neck = to_grid(dog.t, dog.neck, n, hz)
        d_vel = velocity(d_center, hz, cfg.smooth_sec)
        df["dog_visible"] = np.isfinite(d_center).all(axis=1)
        df["dog_loco_speed"] = norm2(d_vel)  # √(vx² + vy²) [px/秒]
        df["dog_limb_speed"] = to_grid(dog.t, dog.limb_speed, n, hz)  # 体長/秒 (3D)
        df["dog_nose_height_bl"] = to_grid(dog.t, dog.nose_height, n, hz)  # 鼻の床からの高さ [体長] (3D)
        df["dog_hip_paw_bl"] = to_grid(dog.t, dog.hip_paw, n, hz)  # 腰〜後ろ足先 [体長] (3D)
        df["dog_x_px"] = d_center[:, 0]  # 画像の横位置 [px] (右が正)
        df["dog_vx_px"] = d_vel[:, 0]  # 横方向の速度 [px/秒]
        heading = smooth(
            d_nose - d_neck, hz, cfg.smooth_sec
        )  # 向きは揺れやすいので平滑化
        heading_ok = norm2(heading) >= cfg.min_heading_px
    else:
        d_center = d_nose = d_vel = heading = nan2
        heading_ok = np.zeros(n, dtype=bool)
        df["dog_visible"] = False
        df["dog_loco_speed"] = np.nan
        df["dog_limb_speed"] = np.nan
        df["dog_nose_height_bl"] = np.nan
        df["dog_hip_paw_bl"] = np.nan
        df["dog_x_px"] = np.nan
        df["dog_vx_px"] = np.nan

    # --- ヒト (役割ごと) ---
    for role in ROLES:
        ids = roles.par_track
        df[f"{role}_track_id"] = ids
        if not tracks:
            for col in ("visible", "loco_speed", "limb_speed", "knee_deg", "seated"):
                df[f"{role}_{col}"] = np.nan
            continue
        pelvis = pick_by_role(tracks, ids, "pelvis")
        shoulder = pick_by_role(tracks, ids, "shoulder")
        lwrist = pick_by_role(tracks, ids, "lwrist")
        rwrist = pick_by_role(tracks, ids, "rwrist")
        df[f"{role}_visible"] = np.isfinite(pelvis).all(axis=1)
        df[f"{role}_loco_speed"] = pick_by_role(tracks, ids, "loco_speed")  # px/秒
        df[f"{role}_limb_speed"] = pick_by_role(
            tracks, ids, "limb_speed"
        )  # RTMW3D 単位/秒
        df[f"{role}_knee_deg"] = pick_by_role(tracks, ids, "knee_deg")
        knee = df[f"{role}_knee_deg"].to_numpy()
        df[f"{role}_seated"] = np.where(
            np.isfinite(knee), knee < cfg.seated_knee_deg, np.nan
        )

        # 犬との距離: 画像上の √(Δx² + Δy²) [px]
        df[f"dist_dog_{role}"] = norm2(d_center - pelvis)
        hand = np.fmin(norm2(d_nose - lwrist), norm2(d_nose - rwrist))
        df[f"dist_dognose_hand_{role}"] = hand

        # 犬がこの人の方を向いているか: 犬の首→鼻 と 犬の鼻→この人の肩 のなす角 [度]
        gaze = angle_between_deg(heading, shoulder - d_nose)
        df[f"dog_gaze_angle_{role}"] = np.where(heading_ok, gaze, np.nan)

        # 接近: 距離の縮みを「犬が動いた分」と「人が動いた分」に分けます [px/秒]
        h_vel = velocity(pelvis, hz, cfg.smooth_sec)
        df[f"dog_toward_{role}"] = toward_speed(d_vel, d_center, pelvis)
        df[f"{role}_toward_dog"] = toward_speed(h_vel, pelvis, d_center)

    # --- 音声 ---
    for key, values in audio.items():
        df[key] = values
    return df


# ============================================================================
# [5] イベント
# ============================================================================


def find_bouts(
    mask: np.ndarray, hz: float, min_sec: float, merge_gap_sec: float
) -> list[tuple[int, int]]:
    """True が続く区間 [開始, 終了) を返します。短い途切れはつなぎ、短い区間は捨てます。"""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    edges = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    bouts: list[list[int]] = []
    for s, e in zip(starts, ends, strict=True):
        if bouts and (s - bouts[-1][1]) < merge_gap_sec * hz:
            bouts[-1][1] = e
        else:
            bouts.append([s, e])
    return [(s, e) for s, e in bouts if (e - s) >= min_sec * hz]


def event_rules(cfg: Config) -> list[tuple[str, str, Any, float]]:
    """イベントの定義です。(イベント名, 対象, 条件を返す関数, 最短の秒数)。

    条件の関数は時系列の DataFrame を受け取り、bool の配列を返します。
    新しいイベントはここに 1 行足してください。
    """
    rules: list[tuple[str, str, Any, float]] = []
    for r in ROLES:
        rules += [
            (
                "near",
                r,
                lambda d, r=r: d[f"dist_dog_{r}"] < cfg.near_px,
                cfg.min_event_sec,
            ),
            (
                "contact",
                r,
                lambda d, r=r: d[f"dist_dognose_hand_{r}"] < cfg.contact_px,
                cfg.min_event_sec,
            ),
            (
                "dog_gaze",
                r,
                lambda d, r=r: d[f"dog_gaze_angle_{r}"] < cfg.gaze_deg,
                cfg.min_event_sec,
            ),
            (
                "dog_approach",
                r,
                lambda d, r=r: d[f"dog_toward_{r}"] > cfg.approach_speed,
                cfg.min_approach_sec,
            ),
            (
                "human_approach",
                r,
                lambda d, r=r: d[f"{r}_toward_dog"] > cfg.approach_speed,
                cfg.min_approach_sec,
            ),
            (
                "human_moving",
                r,
                lambda d, r=r: d[f"{r}_loco_speed"] > cfg.moving_speed,
                cfg.min_event_sec,
            ),
        ]
    rules += [
        (
            "dog_moving",
            "dog",
            lambda d: d["dog_loco_speed"] > cfg.moving_speed,
            cfg.min_event_sec,
        ),
        (
            "speech",
            "audio",
            lambda d: d["speech_prob"] > cfg.speech_threshold,
            cfg.min_event_sec,
        ),
        (
            "dog_vocal",
            "audio",
            lambda d: d["dog_vocal_prob"] > cfg.dog_vocal_threshold,
            0.3,
        ),
    ]
    return rules


def detect_events(ts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """時系列からイベント表 (1 行 = 1 イベント) を作ります。"""
    rows = []
    hz = cfg.grid_hz
    for name, target, cond, min_sec in event_rules(cfg):
        try:
            mask = np.nan_to_num(np.asarray(cond(ts), dtype=float), nan=0.0) > 0
        except KeyError:
            continue  # その列が無い (モダリティが欠けている)
        for s, e in find_bouts(mask, hz, min_sec, cfg.merge_gap_sec):
            rows.append(
                {
                    "event": name,
                    "target": target,
                    "start_sec": s / hz,
                    "end_sec": e / hz,
                    "duration_sec": (e - s) / hz,
                }
            )
    return pd.DataFrame(
        rows, columns=["event", "target", "start_sec", "end_sec", "duration_sec"]
    )


# ============================================================================
# [6] 特徴量
# ============================================================================


@dataclass
class FeatureRecorder:
    """特徴量を「値・説明・単位」と一緒に記録します。説明は dictionary シートに載ります。"""

    values: dict[str, Any] = field(default_factory=dict)
    docs: dict[str, tuple[str, str]] = field(default_factory=dict)

    def add(self, name: str, value: Any, description: str, unit: str = "") -> None:
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        self.values[name] = value
        self.docs.setdefault(name, (description, unit))


def ratio_true(x: pd.Series) -> float:
    """有効な (NaN でない) 時間のうち True の割合です。"""
    v = pd.to_numeric(x, errors="coerce").dropna()
    return float(v.mean()) if len(v) else np.nan


def ratio_above(x: pd.Series, threshold: float) -> float:
    """値が分かっている時間のうち、threshold を超えていた割合です。

    ``(x > threshold)`` だけだと NaN が False として数えられ、
    「見えていない時間」が「超えていない時間」に混ざるので、NaN は分母から外します。
    """
    return ratio_true((x > threshold).where(x.notna()))


def ratio_below(x: pd.Series, threshold: float) -> float:
    """値が分かっている時間のうち、threshold 未満だった割合です (NaN は分母から外す)。"""
    return ratio_true((x < threshold).where(x.notna()))


def onsets(events: pd.DataFrame, name: str, target: Optional[str] = None) -> np.ndarray:
    sel = events["event"] == name
    if target is not None:
        sel &= events["target"] == target
    return events.loc[sel, "start_sec"].to_numpy()


def response_latencies(
    cues: np.ndarray, responses: np.ndarray, window: float
) -> np.ndarray:
    """各きっかけの後 window 秒以内で最初の反応までの時間です。反応が無ければ NaN です。"""
    out = np.full(len(cues), np.nan)
    for i, c in enumerate(cues):
        after = responses[(responses > c) & (responses <= c + window)]
        if len(after):
            out[i] = after.min() - c
    return out


def event_locked_change(
    series: np.ndarray,
    onsets_sec: np.ndarray,
    hz: float,
    base_sec: float,
    resp_sec: float,
) -> tuple[float, float, int]:
    """イベント同期平均です。

    各イベントの開始を 0 秒にそろえ、[-base, 0) の平均を基準、[0, resp) の平均を反応として
    (反応 - 基準 の平均, 平均波形がピークになる時刻 [秒], 使えたイベント数) を返します。
    """
    nb, nr = int(base_sec * hz), int(resp_sec * hz)
    diffs, waves = [], []
    for o in onsets_sec:
        i = int(round(o * hz))
        if i - nb < 0 or i + nr > len(series):
            continue
        base = (
            np.nanmean(series[i - nb : i])
            if np.isfinite(series[i - nb : i]).any()
            else np.nan
        )
        resp = series[i : i + nr]
        if np.isfinite(base) and np.isfinite(resp).any():
            diffs.append(np.nanmean(resp) - base)
            waves.append(resp - base)
    if not diffs:
        return np.nan, np.nan, 0
    mean_wave = np.nanmean(np.vstack(waves), axis=0)
    peak = (
        float(np.nanargmax(np.abs(mean_wave)) / hz)
        if np.isfinite(mean_wave).any()
        else np.nan
    )
    return float(np.mean(diffs)), peak, len(diffs)


def best_lag(
    x: np.ndarray, y: np.ndarray, hz: float, max_lag_sec: float
) -> tuple[float, float]:
    """x と y の相関が最大になるずれ [秒] と、そのときの相関です。

    正のずれ = x が先に動き、y が後から同じように動く (x が先導)。
    """
    best = (np.nan, np.nan)
    max_lag = int(max_lag_sec * hz)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = x[: len(x) - lag], y[lag:]
        else:
            a, b = x[-lag:], y[: len(y) + lag]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 5 * hz or np.std(a[ok]) < EPS or np.std(b[ok]) < EPS:
            continue
        r = float(np.corrcoef(a[ok], b[ok])[0, 1])
        if not np.isfinite(best[1]) or r > best[1]:
            best = (lag / hz, r)
    return best


def compute_features(
    ts: pd.DataFrame, events: pd.DataFrame, cfg: Config
) -> FeatureRecorder:
    """フェーズ 1 つ分の特徴量を作ります。"""
    rec = FeatureRecorder()
    hz = cfg.grid_hz
    duration = len(ts) / hz
    per_min = 60.0 / duration if duration > 0 else np.nan

    def count(name: str, target: Optional[str] = None) -> int:
        return int(len(onsets(events, name, target)))

    # --- 犬 ---
    rec.add(
        "dog_visible_ratio",
        ratio_true(ts["dog_visible"]),
        "犬が検出されていた時間の割合",
        "割合",
    )
    rec.add(
        "dog_moving_ratio",
        ratio_above(ts["dog_loco_speed"], cfg.moving_speed),
        "犬が移動していた時間の割合 (犬が見えている時間のうち)",
        "割合",
    )
    rec.add(
        "dog_loco_speed_median",
        ts["dog_loco_speed"].median(),
        "犬の移動速度の中央値",
        "px/s",
    )
    rec.add(
        "dog_limb_speed_median",
        ts["dog_limb_speed"].median(),
        "犬の手足の動きの速さの中央値 (3D。首–尾長で正規化)",
        "首–尾長/秒",
    )

    # --- ヒトと、ヒトごとの犬との関係 ---
    for r in ROLES:
        who = ROLE_LABELS[r]
        both = ts[f"{r}_visible"].astype(bool) & ts["dog_visible"].astype(bool)
        rec.add(
            f"{r}_visible_ratio",
            ratio_true(ts[f"{r}_visible"]),
            f"{who}が検出されていた時間の割合",
            "割合",
        )
        rec.add(
            f"{r}_seated_ratio",
            ratio_true(ts[f"{r}_seated"]),
            f"{who}が座っていた時間の割合 (3D 膝角度)",
            "割合",
        )
        rec.add(
            f"{r}_moving_ratio",
            ratio_above(ts[f"{r}_loco_speed"], cfg.moving_speed),
            f"{who}が移動していた時間の割合",
            "割合",
        )
        rec.add(
            f"{r}_limb_speed_median",
            ts[f"{r}_limb_speed"].median(),
            f"{who}の手足の動きの速さの中央値 (3D。RTMW3D 座標系の任意単位)",
            "RTMW3D単位/秒",
        )

        dist = ts[f"dist_dog_{r}"].where(both)
        rec.add(
            f"dist_dog_{r}_median", dist.median(), f"犬と{who}の距離の中央値", "px"
        )
        rec.add(f"dist_dog_{r}_min", dist.min(), f"犬と{who}の最短距離", "px")
        rec.add(
            f"near_{r}_ratio",
            ratio_below(dist, cfg.near_px),
            f"犬–{who}間の距離が {cfg.near_px:g} px 未満だった時間の割合 (両方検出されている時間のうち)",
            "割合",
        )
        hand = ts[f"dist_dognose_hand_{r}"].where(both)
        rec.add(
            f"contact_{r}_ratio",
            ratio_below(hand, cfg.contact_px),
            f"犬の鼻と{who}の手の距離が {cfg.contact_px:g} px 未満だった時間の割合",
            "割合",
        )
        gaze = ts[f"dog_gaze_angle_{r}"]
        rec.add(
            f"dog_gaze_{r}_ratio",
            ratio_below(gaze, cfg.gaze_deg),
            f"犬が{who}の方向を向いていた時間の割合 (頭の向きと{who}方向の差 {cfg.gaze_deg:g} 度未満。向きが分かる時間のうち)",
            "割合",
        )

        near_on = onsets(events, "near", r)
        contact_on = onsets(events, "contact", r)
        rec.add(
            f"first_near_{r}_sec",
            near_on.min() if len(near_on) else np.nan,
            f"フェーズ開始から、犬–{who}間の距離が初めて {cfg.near_px:g} px 未満になるまでの時間",
            "秒",
        )
        rec.add(
            f"first_contact_{r}_sec",
            contact_on.min() if len(contact_on) else np.nan,
            f"フェーズ開始から、犬の鼻と{who}の手の距離が初めて {cfg.contact_px:g} px 未満になるまでの時間",
            "秒",
        )
        rec.add(
            f"contact_{r}_per_min",
            count("contact", r) * per_min,
            f"犬の鼻と{who}の手の距離が {cfg.contact_px:g} px 未満になった回数",
            "回/分",
        )
        rec.add(
            f"dog_approach_{r}_per_min",
            count("dog_approach", r) * per_min,
            f"犬が{who}に向かって移動した回数 (犬側からの接近)",
            "回/分",
        )
        rec.add(
            f"{r}_approach_dog_per_min",
            count("human_approach", r) * per_min,
            f"{who}が犬に向かって移動した回数 (参加者側からの接近)",
            "回/分",
        )

        # PHASE2・3 は「人がデモ → 座る → 犬を放す」なので、ずれは数十秒になる。窓を広げると
        # 相関が最大になるずれが試行の長さに引きずられる (0〜90 秒で ρ = 0.56) ので、
        # 長さの決まった最初の lag_window_sec 秒だけで計算し、それより短い試行は NaN にする
        nw = int(cfg.lag_window_sec * hz)
        lag, corr = (
            best_lag(
                ts[f"{r}_loco_speed"].to_numpy()[:nw],
                ts["dog_loco_speed"].to_numpy()[:nw],
                hz,
                cfg.max_lag_sec,
            )
            if len(ts) >= nw
            else (np.nan, np.nan)
        )
        rec.add(
            f"lead_lag_{r}_to_dog_sec",
            lag,
            f"試行開始から {cfg.lag_window_sec:g} 秒の区間で、{who}と犬の移動速度の時間差相関が最大になるずれ (±{cfg.max_lag_sec:g} 秒。正 = {who}の移動が先行)",
            "秒",
        )
        rec.add(
            f"lead_lag_{r}_to_dog_corr",
            corr,
            f"そのずれでの{who}と犬の移動速度の時間差相関",
            "相関係数",
        )

    # --- 音声 ---
    rec.add(
        "speech_ratio",
        ratio_above(ts["speech_prob"], cfg.speech_threshold),
        f"発話の確率が {cfg.speech_threshold:g} を超えた時間の割合",
        "割合",
    )
    rec.add(
        "dog_vocal_ratio",
        ratio_above(ts["dog_vocal_prob"], cfg.dog_vocal_threshold),
        f"犬の発声 (吠え・鳴き) の確率が {cfg.dog_vocal_threshold:g} を超えた時間の割合",
        "割合",
    )
    has_audio = (
        ts["speech_prob"].notna().any()
    )  # 音声が無いフェーズは 0 回ではなく NaN にします
    rec.add(
        "speech_per_min",
        count("speech") * per_min if has_audio else np.nan,
        "発話の始まりの回数",
        "回/分",
    )
    rec.add(
        "dog_vocal_per_min",
        count("dog_vocal") * per_min if has_audio else np.nan,
        "犬の発声 (吠え・鳴き) の回数",
        "回/分",
    )

    # --- 反応時間: 人の発話 → 犬 ---
    speech_on = onsets(events, "speech")
    gaze_on = np.concatenate([onsets(events, "dog_gaze", r) for r in ROLES])
    move_on = onsets(events, "dog_moving")
    win = cfg.response_window_sec
    for name, resp, label in (
        ("speech_to_dog_gaze", gaze_on, "犬が参加者の方向を向く"),
        ("speech_to_dog_move", move_on, "犬の移動が始まる"),
    ):
        lat = response_latencies(speech_on, resp, win)
        rec.add(
            f"{name}_latency_median",
            np.nanmedian(lat) if np.isfinite(lat).any() else np.nan,
            f"発話の開始から{label}までの時間の中央値 ({win:g} 秒以内に起きた分だけ)",
            "秒",
        )
        rec.add(
            f"{name}_quick_rate",
            float(np.mean(lat <= cfg.quick_response_sec)) if len(lat) else np.nan,
            f"発話の開始から {cfg.quick_response_sec:g} 秒以内に{label}割合",
            "割合",
        )

    # --- 反応時間: 犬の発声 → 人の発話 ---
    lat = response_latencies(onsets(events, "dog_vocal"), speech_on, win)
    rec.add(
        "dog_vocal_to_speech_latency_median",
        np.nanmedian(lat) if np.isfinite(lat).any() else np.nan,
        f"犬の発声の開始から発話の開始までの時間の中央値 ({win:g} 秒以内)",
        "秒",
    )

    # --- イベント同期: 発話の前後で犬の動きがどう変わるか ---
    change, peak, used = event_locked_change(
        ts["dog_loco_speed"].to_numpy(),
        speech_on,
        hz,
        cfg.erp_baseline_sec,
        cfg.erp_response_sec,
    )
    rec.add(
        "speech_locked_dog_speed_change",
        change,
        f"発話の直後 {cfg.erp_response_sec:g} 秒の犬の移動速度 − 直前 {cfg.erp_baseline_sec:g} 秒 (正 = 発話後に犬の移動速度が大きい)",
        "px/s",
    )
    rec.add(
        "speech_locked_dog_speed_peak_sec",
        peak,
        "発話の後、犬の移動速度の変化が最大になる時刻",
        "秒",
    )
    rec.add("speech_locked_n_events", used, "上の 2 つの計算に使えた発話の数", "回")

    compute_timeseries_features(ts, events, cfg, rec)
    return rec


# ============================================================================
# [7] 時系列解析
# ============================================================================


def theil_sen_slope(t: np.ndarray, y: np.ndarray) -> float:
    """外れ値に強い傾き (全ての 2 点間の傾きの中央値) です。点が 3 つ未満なら NaN です。"""
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) < 3:
        return np.nan
    i, j = np.triu_indices(len(t), k=1)
    dt = t[j] - t[i]
    keep = dt > EPS
    return float(np.median((y[j] - y[i])[keep] / dt[keep])) if keep.any() else np.nan


def downsample(x: np.ndarray, hz: float, target_hz: float) -> np.ndarray:
    """hz の系列を target_hz の区間ごとの平均に間引きます (NaN は無視)。"""
    step = max(1, int(round(hz / target_hz)))
    n = len(x) // step
    if n == 0:
        return np.array([])
    blocks = x[: n * step].reshape(n, step)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(blocks, axis=1)


def early_and_trend(x: np.ndarray, hz: float, cfg: Config) -> tuple[float, float]:
    """(最初の early_sec 秒の中央値, フェーズを通した傾き [単位/分]) です。"""
    early = x[: int(cfg.early_sec * hz)]
    early_med = float(np.nanmedian(early)) if np.isfinite(early).any() else np.nan
    y = downsample(x, hz, cfg.trend_hz)
    slope = theil_sen_slope(np.arange(len(y)) / cfg.trend_hz, y)
    return early_med, slope * 60.0 if np.isfinite(slope) else np.nan


def count_reversals(x: np.ndarray, min_move: float) -> int:
    """横位置 x が min_move 以上動いてから向きを変えた回数です (小さな揺れは数えません)。

    ヒステリシス付きのジグザグ検出です。直近の折り返し点から min_move 以上
    逆向きに動いたときに 1 回と数えます。
    """
    v = x[np.isfinite(x)]
    if len(v) < 3:
        return 0
    direction, count = 0, 0  # direction: 0 = まだ向きが決まらない, 1 = 右へ, -1 = 左へ
    low = high = extreme = v[0]
    for value in v[1:]:
        if direction == 0:
            low, high = min(low, value), max(high, value)
            if value - low >= min_move:
                direction, extreme = 1, value
            elif high - value >= min_move:
                direction, extreme = -1, value
        elif direction == 1:
            if value > extreme:
                extreme = value
            elif extreme - value >= min_move:
                count, direction, extreme = count + 1, -1, value
        else:
            if value < extreme:
                extreme = value
            elif value - extreme >= min_move:
                count, direction, extreme = count + 1, 1, value
    return int(count)


def first_time_beyond(x: np.ndarray, hz: float, threshold: float) -> float:
    """最初に有効だった位置から |x - x0| が threshold を超えるまでの時間 [秒] です。"""
    ok = np.flatnonzero(np.isfinite(x))
    if len(ok) == 0:
        return np.nan
    away = np.flatnonzero(np.abs(x[ok[0] :] - x[ok[0]]) > threshold)
    return float((ok[0] + away[0]) / hz) if len(away) else np.nan


def dog_states(ts: pd.DataFrame, cfg: Config) -> np.ndarray:
    """フレームごとの犬の状態です。0 = 止まって人を見る, 1 = 止まって見ない, 2 = 移動, -1 = 不明。"""
    speed = ts["dog_loco_speed"].to_numpy()
    gaze_cols = [f"dog_gaze_angle_{r}" for r in ROLES if f"dog_gaze_angle_{r}" in ts]
    gaze = ts[gaze_cols].to_numpy() if gaze_cols else np.full((len(ts), 1), np.nan)
    looking = (gaze < cfg.gaze_deg).any(axis=1)
    gaze_known = np.isfinite(gaze).any(axis=1)
    state = np.full(len(ts), -1)
    moving = speed > cfg.moving_speed
    still = speed <= cfg.moving_speed
    state[moving] = 2
    state[still & gaze_known & looking] = 0
    state[still & gaze_known & ~looking] = 1
    return state


STATE_NAMES = ("look_still", "nolook_still", "move")
STATE_LABELS = ("停止して参加者の方向を向く", "停止して参加者の方向を向かない", "移動")


def transition_summary(state: np.ndarray, hz: float) -> dict[str, float]:
    """状態の割合, 1 分あたりの切り替え回数, 遷移確率, 遷移のエントロピー [ビット] です。"""
    out: dict[str, float] = {}
    known = state >= 0
    n_known = int(known.sum())
    for k, name in enumerate(STATE_NAMES):
        out[f"ratio_{name}"] = float(np.mean(state[known] == k)) if n_known else np.nan
    a, b = state[:-1], state[1:]
    pair = (a >= 0) & (b >= 0)
    counts = np.zeros((3, 3))
    np.add.at(counts, (a[pair], b[pair]), 1)
    minutes = n_known / hz / 60.0
    switches = counts.sum() - np.trace(counts)
    out["switches_per_min"] = float(switches / minutes) if minutes > 0 else np.nan
    row = counts.sum(axis=1, keepdims=True)
    prob = np.divide(counts, row, out=np.full_like(counts, np.nan), where=row > 0)
    # 「止まって人を見た」後に次に何をするか (自分自身への遷移は除いて正規化します)
    off = counts[0].copy()
    off[0] = 0
    out["p_look_to_move"] = float(off[2] / off.sum()) if off.sum() > 0 else np.nan
    pi = row[:, 0] / row.sum() if row.sum() > 0 else np.full(3, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        h_rows = -np.nansum(np.where(prob > 0, prob * np.log2(prob), 0.0), axis=1)
    out["entropy_rate_bits"] = (
        float(np.nansum(pi * h_rows)) if row.sum() > 0 else np.nan
    )
    return out


def windowed_sync(
    x: np.ndarray, y: np.ndarray, hz: float, cfg: Config
) -> tuple[float, float, int]:
    """窓ごとの相関の (中央値, 相関が sync_high_r を超えた窓の割合, 使えた窓の数) です。"""
    w, s = int(cfg.sync_window_sec * hz), max(1, int(cfg.sync_step_sec * hz))
    rs = []
    for i in range(0, len(x) - w + 1, s):
        a, b = x[i : i + w], y[i : i + w]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 0.6 * w or np.std(a[ok]) < EPS or np.std(b[ok]) < EPS:
            continue
        rs.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))
    if not rs:
        return np.nan, np.nan, 0
    rs_arr = np.array(rs)
    return float(np.median(rs_arr)), float(np.mean(rs_arr > cfg.sync_high_r)), len(rs)


def granger_f(cause: np.ndarray, effect: np.ndarray, p: int) -> tuple[float, float]:
    """cause の過去 p 点が effect の予測を良くするかの F 値と p 値です (線形・定数項あり)。

    制約モデル: effect_t ~ effect_{t-1..t-p}
    完全モデル: effect_t ~ effect_{t-1..t-p} + cause_{t-1..t-p}
    """
    n = len(effect)
    if n <= 3 * p + 5:
        return np.nan, np.nan
    rows = np.arange(p, n)
    lag_e = np.column_stack([effect[rows - k] for k in range(1, p + 1)])
    lag_c = np.column_stack([cause[rows - k] for k in range(1, p + 1)])
    target = effect[rows]
    ok = (
        np.isfinite(target)
        & np.isfinite(lag_e).all(axis=1)
        & np.isfinite(lag_c).all(axis=1)
    )
    m = int(ok.sum())
    if m <= 2 * p + 5:
        return np.nan, np.nan
    if np.std(target[ok]) < EPS or np.std(lag_c[ok][:, 0]) < EPS:
        return np.nan, np.nan  # どちらかが動いていない (一定値) なら因果は測れません
    ones = np.ones((m, 1))
    xr = np.hstack([ones, lag_e[ok]])
    xf = np.hstack([xr, lag_c[ok]])
    yy = target[ok]
    rss_r = float(np.sum((yy - xr @ np.linalg.lstsq(xr, yy, rcond=None)[0]) ** 2))
    rss_f = float(np.sum((yy - xf @ np.linalg.lstsq(xf, yy, rcond=None)[0]) ** 2))
    dof = m - (2 * p + 1)
    if rss_f <= EPS or dof <= 0:
        return np.nan, np.nan
    f = ((rss_r - rss_f) / p) / (rss_f / dof)
    try:
        from scipy import stats

        pval = float(stats.f.sf(f, p, dof))
    except ModuleNotFoundError:
        pval = np.nan
    return float(f), pval


def compute_timeseries_features(
    ts: pd.DataFrame, events: pd.DataFrame, cfg: Config, rec: FeatureRecorder
) -> None:
    """[7] 時間の流れを読む特徴量を rec に足します。どれも単位が「割合・回/分・秒・相関・体長」です。"""
    hz = cfg.grid_hz

    def col(name: str) -> pd.Series:
        """列が無い (そのモダリティが欠けている) ときは NaN の列を返します。"""
        return ts[name] if name in ts else pd.Series(np.nan, index=ts.index)

    duration = len(ts) / hz
    per_min = 60.0 / duration if duration > 0 else np.nan

    # --- A. 横方向の動き (迷い・回り込みの始まり) ---
    x = col("dog_x_px").to_numpy()
    finite_x = x[np.isfinite(x)]
    rec.add(
        "ts_dog_lateral_range_px",
        float(np.subtract(*np.percentile(finite_x, [95, 5])))
        if len(finite_x) >= 2
        else np.nan,
        "犬の横位置の範囲 (95% 点 − 5% 点)。横方向の範囲",
        "px",
    )
    rec.add(
        "ts_dog_lateral_reversals_per_min",
        count_reversals(x, cfg.reversal_min_px) * per_min
        if len(finite_x) >= 3
        else np.nan,
        f"犬が横方向に {cfg.reversal_min_px:g} px 以上動いてから向きを変えた回数 (横方向の往復)",
        "回/分",
    )
    rec.add(
        "ts_dog_first_lateral_exit_sec",
        first_time_beyond(x, hz, cfg.lateral_exit_px),
        f"開始位置から横へ {cfg.lateral_exit_px:g} px 離れるまでの時間 。離れなければ空欄",
        "秒",
    )
    vx = np.abs(col("dog_vx_px").to_numpy())
    rec.add(
        "ts_dog_lateral_speed_median",
        float(np.nanmedian(vx)) if np.isfinite(vx).any() else np.nan,
        "犬の横方向の移動速度の中央値",
        "px/s",
    )

    # --- B. 序盤の値と, フェーズを通した変化 ---
    targets = [("dog_loco_speed", "犬の移動速度", "px/s")]
    for r in ROLES:
        targets.append((f"dist_dog_{r}", f"犬と{ROLE_LABELS[r]}の距離", "px"))
    for name, label, unit in targets:
        early, slope = early_and_trend(col(name).to_numpy(), hz, cfg)
        rec.add(
            f"ts_{name}_early_median",
            early,
            f"最初の {cfg.early_sec:g} 秒の{label}の中央値",
            unit,
        )
        rec.add(
            f"ts_{name}_trend_per_min",
            slope,
            f"フェーズを通した{label}の傾き (Theil-Sen, 正 = 時間とともに増える)",
            f"{unit}/分",
        )
    for r in ROLES:
        gaze = col(f"dog_gaze_angle_{r}")
        early = gaze.iloc[: int(cfg.early_sec * hz)]
        rec.add(
            f"ts_dog_gaze_{r}_early_ratio",
            ratio_below(early, cfg.gaze_deg),
            f"最初の {cfg.early_sec:g} 秒に犬が{ROLE_LABELS[r]}の方を向いていた時間の割合",
            "割合",
        )

    # --- C. 状態遷移 ---
    summary = transition_summary(dog_states(ts, cfg), hz)
    for name, label in zip(STATE_NAMES, STATE_LABELS, strict=True):
        rec.add(
            f"ts_state_{name}_ratio",
            summary[f"ratio_{name}"],
            f"犬が「{label}」状態だった時間の割合 (移動速度 {cfg.moving_speed:g} px/s 以下を停止、頭の向きと参加者方向の差 {cfg.gaze_deg:g} 度未満を参加者の方向を向く)",
            "割合",
        )
    rec.add(
        "ts_state_switches_per_min",
        summary["switches_per_min"],
        "犬の状態 (停止して参加者の方向を向く / 停止して向かない / 移動) が切り替わった回数",
        "回/分",
    )
    rec.add(
        "ts_state_p_look_to_move",
        summary["p_look_to_move"],
        "「停止して参加者の方向を向く」状態の後、次に「移動」へ移った割合",
        "割合",
    )
    rec.add(
        "ts_state_entropy_rate_bits",
        summary["entropy_rate_bits"],
        "状態遷移のエントロピー (大きいほど次の行動が予測しにくい)",
        "ビット",
    )

    # --- D. 同期 / E. 先導・追従 / F. 人の動き出し ---
    dog_speed = col("dog_loco_speed").to_numpy()
    p = max(1, int(round(cfg.granger_lag_sec * cfg.granger_hz)))
    dog_ds = downsample(dog_speed, hz, cfg.granger_hz)
    for r in ROLES:
        who = ROLE_LABELS[r]
        human_speed = col(f"{r}_loco_speed").to_numpy()
        med, high, used = windowed_sync(human_speed, dog_speed, hz, cfg)
        rec.add(
            f"ts_sync_{r}_dog_speed_median_r",
            med,
            f"{cfg.sync_window_sec:g} 秒窓ごとの{who}と犬の移動速度の Pearson 相関 (速度相関) の中央値",
            "相関係数",
        )
        rec.add(
            f"ts_sync_{r}_dog_speed_high_ratio",
            high,
            f"{who}と犬の移動速度の速度相関が {cfg.sync_high_r:g} を超えた窓の割合",
            "割合",
        )
        rec.add(f"ts_sync_{r}_n_windows", used, "上の 2 つの計算に使えた窓の数", "個")

        human_ds = downsample(human_speed, hz, cfg.granger_hz)
        f_hd, p_hd = granger_f(human_ds, dog_ds, p)
        f_dh, p_dh = granger_f(dog_ds, human_ds, p)
        rec.add(
            f"ts_granger_{r}_to_dog_F",
            f_hd,
            f"{who}の移動の過去が犬の移動の予測を良くする度合い (グレンジャー因果の F 値)",
            "F 値",
        )
        rec.add(f"ts_granger_{r}_to_dog_p", p_hd, f"上の F 検定の p 値", "p 値")
        rec.add(
            f"ts_granger_dog_to_{r}_F",
            f_dh,
            f"犬の移動の過去が{who}の移動の予測を良くする度合い (グレンジャー因果の F 値)",
            "F 値",
        )
        rec.add(f"ts_granger_dog_to_{r}_p", p_dh, f"上の F 検定の p 値", "p 値")
        direction = (
            np.log(f_hd / f_dh)
            if np.isfinite(f_hd) and np.isfinite(f_dh) and f_hd > 0 and f_dh > 0
            else np.nan
        )
        rec.add(
            f"ts_granger_{r}_dog_direction",
            direction,
            f"log(F[{who}→犬] / F[犬→{who}])。正 = {who}の移動が先行, 負 = 犬の移動が先行",
            "対数比",
        )

        human_move_on = onsets(events, "human_moving", r)
        change, _, n_used = event_locked_change(
            col(f"dog_toward_{r}").to_numpy(),
            human_move_on,
            hz,
            cfg.erp_baseline_sec,
            cfg.erp_response_sec,
        )
        rec.add(
            f"ts_{r}_move_locked_dog_toward_change",
            change,
            f"{who}の移動開始の直後 {cfg.erp_response_sec:g} 秒の「犬が{who}へ近づく方向の速度」− 直前 {cfg.erp_baseline_sec:g} 秒",
            "px/s",
        )
        rec.add(
            f"ts_{r}_move_locked_n_events",
            n_used,
            "上の計算に使えた参加者の移動開始の回数",
            "回",
        )


# ============================================================================
# [8] K-Means による状態の記号化と、その並びの時系列解析 (2026-10-21 教授の案)
# ============================================================================
#
# 考え方
# ------
# 1 フレームの加速度だけを見ても、犬が「走っている途中で一瞬遅くなった」のか
# 「止まっている」のかは分かりません。そこで、モダリティごとに 1 フレームの特徴量
# を K-Means で k 個のまとまり (状態) に分け、各フレームを状態の番号に
# 置き換えます。K-Means は動画の 1 フレームずつに、そのフレームの値だけで番号を付けます
# (2026-10-22 ユーザー指定。前後のフレームの平均や揺れは使いません)。k は全モダリティで 10 です (km_k)。
#
# フレームは試行が使うカメラの fps のものです (2026-11-02 ユーザー指定 #872。壁カメラ 30 fps, camera 15 / 10 fps)。
# 10 Hz の時系列 (interaction_timeseries) とは別に、同じ作り方で動画の fps の時系列 (interaction_frames) を作ります。
# 値の無いフレームを補って 30 fps にそろえることはしません。fps の高い試行ほど当てはめに多く使われ、
# 切り替えの回数は fps に左右されるので、試行どうしを比べるときは注意が要ります。
# 番号を時間の順に並べた「状態の列」は、
#
#     0 0 0 0 3 3 7 7 7 7 7 3 0 0 ...   (0 = 静か, 9 = 最も活発)
#
# のような記号の時系列になり、次を読めるようになります。
#   割合       : どの状態に何割いたか
#   切り替え   : となりのフレームと番号が違う所を数え、1 分あたりにしたもの。上の例は 0→3, 3→7, 7→3, 3→0 の 4 回
#   滞在       : 同じ番号が続いた長さの中央値 [秒]。上の例が 10 fps なら 0.4, 0.2, 0.5, 0.1, 0.2 秒の中央値 0.2 秒
#   水準       : 番号を 9 で割って 0〜1 にしたもの (0 = 最も静かな状態, 1 = 最も活発な状態)。
#                level_mean はフェーズ全体の平均、level_early は最初の 10 秒の中央値 (出だしの活発さ)
#
# なぜ全フェーズまとめて当てはめるか
# --------------------------------
# フェーズごとに K-Means をかけると、ある試行の「状態 2」と別の試行の「状態 2」が別の意味に
# なり、試行どうしを比べられません。そこで全フェーズのフレームを集めて 1 回だけ当てはめ、同じ
# 中心 (セントロイド) で全フェーズを番号付けします。番号は「並べ替えの基準の列」の中心が
# 小さい順に 0, 1, 2, ... と付け直すので、番号が大きいほど活発 (速い・心拍が高い など) です。
#
# 尺度のそろえ方
# --------------
# - 動き (加速度・速さ・距離) は全フェーズ共通の z 得点にします。「速い」は犬が違っても速いからです。
#   右に長い分布 (速さ・加速度・距離) は log(1 + x) にしてから z 得点にします (外れ値に中心が
#   引っぱられないように)。
# - 生体 (心拍・EDA) はフェーズの中で z 得点にします。安静時の心拍や EDA の水準は個体ごとに
#   大きく違い、共通の尺度だと「どの犬か」で分かれてしまうためです。状態は「そのフェーズの中で
#   相対的に高い / 低い」の意味になります。
#
# 仮説 (H4・H5)
# -------------
# H4 迷いは状態の切り替えに出る: 成功する犬は、IMU・姿勢の状態列で一度「活発」に入ると
#    そのまま続き (滞在が長い)、切り替えが少ない。失敗する犬は「止まる ⇄ 少し動く」を繰り返し、切り替えが多い。
# H5 人と犬をひとまとまり (2 者の組) として見たとき、成功試行では「参加者が座って止まり、
#    犬が動く」状態の割合が高く、失敗試行では「2 者とも止まっている」状態が長い。

# モダリティごとの設定です。
#   cols     : フレームごとの特徴量の列 (ts の列名。"__slope" で終わる列はとなりのフレームとの差 [単位/秒])
#   log      : log(1 + x) にする列 (右に長い分布)
#   fill0    : 欠損を 0 で埋める列 (声が無い時刻の声の大きさなど、無い = 0 が自然なもの)
#   scale    : "global" = 全フェーズ共通の z 得点, "phase" = フェーズの中の z 得点
#   order_by : 状態の番号を付ける基準の列 (中心が小さい順に 0, 1, ...)
#   label    : 日本語の名前 (dictionary と kmeans シート用)
KM_MODALITIES: dict[str, dict[str, Any]] = {
    "dog_imu": {
        "cols": ["dog_acc", "dog_gyro"],
        "log": ["dog_acc", "dog_gyro"],
        "fill0": [],
        "scale": "global",
        "order_by": "dog_acc",
        "label": "犬の背中の IMU (Movella DOT の加速度・角速度)",
    },
    "dog_pose": {
        "cols": ["dog_loco_speed", "dog_limb_speed", "dog_nose_height_bl", "dog_hip_paw_bl"],
        "log": ["dog_loco_speed", "dog_limb_speed"],
        "fill0": [],
        "scale": "global",
        "order_by": "dog_loco_speed",
        "label": "犬の 3D 姿勢 (移動速度・手足の速さ・鼻の高さ・腰〜後ろ足先の長さ)",
    },
    "par_pose": {
        "cols": ["par_loco_speed", "par_limb_speed", "par_knee_deg"],
        "log": ["par_loco_speed", "par_limb_speed"],
        "fill0": [],
        "scale": "global",
        "order_by": "par_loco_speed",
        "label": "参加者の 3D 姿勢 (移動速度・手足の速さ・膝角度)",
    },
    "dyad": {
        "cols": ["dog_loco_speed", "par_loco_speed", "dist_dog_par"],
        "log": ["dog_loco_speed", "par_loco_speed", "dist_dog_par"],
        "fill0": [],
        "scale": "global",
        "order_by": "dog_loco_speed",
        "label": "犬–参加者ペア (犬の移動速度・参加者の移動速度・犬–参加者間の距離)",
    },
    # 人と犬を 1 つの体として見た 2 者の 3D 姿勢です (2026-10-22 ユーザー依頼)。2 者の関節の座標を
    # そのまま並べると、カメラの位置と部屋の中の場所で分かれてしまうので、3D 骨格から求めた
    # 体の形と動き (犬 5 列・参加者 3 列) と 2 者の関係 (距離・犬の鼻と参加者の手の距離・犬の頭の向き) を
    # 1 フレームに 10 列並べます。2 者とも写っているフレームだけに番号が付きます。
    "dyad_pose": {
        "cols": ["dog_loco_speed", "dog_limb_speed", "dog_nose_height_bl", "dog_hip_paw_bl",
                 "par_loco_speed", "par_limb_speed", "par_knee_deg",
                 "dist_dog_par", "dist_dognose_hand_par", "dog_gaze_angle_par"],
        "log": ["dog_loco_speed", "dog_limb_speed", "par_loco_speed", "par_limb_speed",
                "dist_dog_par", "dist_dognose_hand_par"],
        "fill0": [],
        "scale": "global",
        "order_by": "dog_loco_speed",
        "label": "犬–参加者ペアの 3D 姿勢特徴 (両者の姿勢と動き・距離・犬の頭の向き)",
    },
    "dog_hr": {
        "cols": ["dog_hr", "dog_hr__slope"],
        "log": [],
        "fill0": [],
        "scale": "phase",
        "order_by": "dog_hr",
        "label": "犬の心拍 (Faros 180。心拍数と 1 フレームの変化, フェーズ内の z 得点)",
    },
    "par_physio": {
        "cols": ["par_eda", "par_eda__slope", "par_hr"],
        "log": [],
        "fill0": [],
        "scale": "phase",
        "order_by": "par_eda",
        "label": "参加者の生体 (Empatica の EDA・その傾き・脈拍, フェーズ内の z 得点)",
    },
    "room_audio": {
        "cols": ["audio_rms_db", "speech_prob", "dog_vocal_prob"],
        "log": [],
        "fill0": [],
        "scale": "global",
        "order_by": "audio_rms_db",
        "label": "部屋の音 (カメラの音声の大きさ・AST の発話確率と犬の発声確率)",
    },
    "par_voice": {
        "cols": ["par_voice", "par_voice_db"],
        "log": [],
        "fill0": ["par_voice_db"],
        "scale": "global",
        "order_by": "par_voice_db",
        "label": "参加者の発声 (GoPro，無ければ壁カメラ。発声の割合・声の大きさ)",
    },
}


def series_hz(ts: pd.DataFrame) -> float:
    """時系列の周波数 [Hz] です。``interaction_frames`` なら試行が使うカメラの fps です。"""
    t = ts["t_sec"].to_numpy()
    return round(1.0 / float(t[1] - t[0]), 2)


def km_frame_matrix(ts: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    """1 フェーズの (フレームの数, 列の数) の特徴量の行列を作ります。使えないフレームの行は NaN を含みます。

    値はそのフレームのものだけを使います。``<列>__slope`` は前後のとなりのフレームとの差 [単位/秒] です。
    """
    hz = series_hz(ts)
    out = []
    for name in spec["cols"]:
        base, _, kind = name.partition("__")
        x = ts[base].to_numpy(float) if base in ts else np.full(len(ts), np.nan)
        if kind == "slope":
            x = np.gradient(x) * hz if len(x) >= 2 else np.full(len(ts), np.nan)
        if name in spec["fill0"]:
            x = np.nan_to_num(x, nan=0.0)
        if name in spec["log"]:
            x = np.log1p(np.maximum(x, 0.0))
        out.append(x)
    return np.column_stack(out) if out else np.empty((len(ts), 0))


def km_phase_zscore(x: np.ndarray) -> np.ndarray:
    """列ごとにフェーズの中で z 得点にします。ばらつきの無い列は NaN です。"""
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > EPS, (x - mu) / sd, np.nan)


@dataclass
class KMeansModel:
    """1 モダリティの K-Means の結果です (全フェーズ共通)。"""

    name: str
    k: int
    centers: np.ndarray  # (k, 列) の中心 (z 得点の空間, 番号を付け直した後)
    mean: np.ndarray  # global のときの全フェーズの平均 (z 得点にする前の空間)
    std: np.ndarray
    silhouette: dict[int, float]  # k ごとのシルエット係数 (-1〜1。大きいほどまとまりが分かれている)
    n_fit: int  # 当てはめに使ったフレームの数
    raw_centers: np.ndarray  # 各状態の元の単位での中央値 (人が状態に名前を付けるため)


def fit_kmeans_modality(name: str, mats: list[np.ndarray], cfg: Config) -> Optional[KMeansModel]:
    """全フェーズのフレームを集めて K-Means を 1 回当てはめます。使えるフレームが少なければ None です。"""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    spec = KM_MODALITIES[name]
    raw = np.vstack(mats) if mats else np.empty((0, len(spec["cols"])))
    if spec["scale"] == "phase":
        z = np.vstack([km_phase_zscore(m) for m in mats]) if mats else raw
        mean, std = np.zeros(raw.shape[1]), np.ones(raw.shape[1])
    else:
        mean, std = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0)
        z = (raw - mean) / np.where(std > EPS, std, np.nan)
    ok = np.isfinite(z).all(axis=1)
    if ok.sum() < 50 * max(cfg.km_k, *cfg.km_k_candidates):
        return None
    rng = np.random.default_rng(cfg.km_seed)
    idx = np.flatnonzero(ok)
    fit_idx = rng.choice(idx, size=min(len(idx), cfg.km_max_fit_rows), replace=False)
    zf = z[fit_idx]
    sil_idx = rng.choice(len(zf), size=min(len(zf), cfg.km_silhouette_rows), replace=False)
    models, sil = {}, {}
    for k in sorted({cfg.km_k, *cfg.km_k_candidates}):
        km = KMeans(n_clusters=k, n_init=10, random_state=cfg.km_seed).fit(zf)
        models[k] = km
        sil[k] = float(silhouette_score(zf[sil_idx], km.labels_[sil_idx]))
    # k はシルエット係数では選ばず km_k に固定します。シルエット係数は 3〜6 で最大になりやすく
    # (2026-10-21 は 3〜6 を選んだ)、細かい動きの違いが 1 つの状態にまとまってしまうためです
    k = cfg.km_k
    # 並べ替えの基準の列の中心が小さい順に 0, 1, ... と付け直します (番号が大きいほど活発)
    col = spec["cols"].index(spec["order_by"])
    order = np.argsort(models[k].cluster_centers_[:, col])
    centers = models[k].cluster_centers_[order]
    lab = np.argsort(order)[models[k].labels_]
    raw_fit = raw[fit_idx]
    raw_centers = np.vstack([np.nanmedian(raw_fit[lab == j], axis=0) for j in range(k)])
    # log(1 + x) にした列は元の単位に戻します (中央値は単調な変換で入れ替わらないので、戻すだけでよい)
    logged = [c in spec["log"] for c in spec["cols"]]
    raw_centers[:, logged] = np.expm1(raw_centers[:, logged])
    return KMeansModel(name, k, centers, mean, std, sil, len(fit_idx), raw_centers)


def km_assign(model: KMeansModel, mat: np.ndarray) -> np.ndarray:
    """1 フェーズのフレームに、最も近い中心の状態の番号を付けます。使えないフレームは -1 です。"""
    spec = KM_MODALITIES[model.name]
    if spec["scale"] == "phase":
        z = km_phase_zscore(mat)
    else:
        z = (mat - model.mean) / np.where(model.std > EPS, model.std, np.nan)
    ok = np.isfinite(z).all(axis=1)
    lab = np.full(len(mat), -1, dtype=int)
    if ok.any():
        d = ((z[ok, None, :] - model.centers[None, :, :]) ** 2).sum(axis=2)
        lab[ok] = np.argmin(d, axis=1)
    return lab


def label_sequence_summary(lab: np.ndarray, k: int, hz: float) -> dict[str, float]:
    """状態の列 (-1 = 不明) から、割合・切り替え・滞在を求めます。

    - ratio_c<j>       : 状態 j にいた割合 (不明なフレームを除く)
    - switch_per_min   : となり合う 2 つのフレームが両方分かっていて状態が変わった回数 ÷ 分かっていた時間 [分]
    - dwell_median_sec : 同じ状態が続いた長さ (1 回の滞在) の中央値 [秒]。不明なフレームで途切れます
    - level_mean       : 状態の番号の平均を 0〜1 にしたもの (0 = いつも最も静か, 1 = いつも最も活発)

    遷移のエントロピー (次の状態の読みにくさ) は出しません。数えた遷移の数が少ないほど小さく出て、
    試行の長さで偏るためです (同じでたらめな列で 30 秒 0.68・120 秒 0.94。2026-10-21 のレビュー)。
    """
    out: dict[str, float] = {}
    known = lab >= 0
    n_known = int(known.sum())
    for j in range(k):
        out[f"ratio_c{j}"] = float(np.mean(lab[known] == j)) if n_known else np.nan
    a, b = lab[:-1], lab[1:]
    pair = (a >= 0) & (b >= 0)
    counts = np.zeros((k, k))
    np.add.at(counts, (a[pair], b[pair]), 1)
    minutes = n_known / hz / 60.0
    out["switch_per_min"] = float((counts.sum() - np.trace(counts)) / minutes) if minutes > 0 else np.nan
    # 滞在: 同じ番号が続く区間の長さ (不明なフレームは区間を切ります)
    runs, cur, length = [], None, 0
    for v in lab:
        if v >= 0 and v == cur:
            length += 1
            continue
        if cur is not None and cur >= 0:
            runs.append(length)
        cur, length = v, 1
    if cur is not None and cur >= 0:
        runs.append(length)
    out["dwell_median_sec"] = float(np.median(runs) / hz) if runs else np.nan
    out["level_mean"] = float(np.mean(lab[known]) / (k - 1)) if n_known and k > 1 else np.nan
    return out


def add_kmeans_features(results: list["PhaseResult"], cfg: Config) -> pd.DataFrame:
    """全フェーズの時系列から、モダリティごとの K-Means の状態と、その並びの特徴量を足します。

    各フェーズの ``frames`` (動画の 1 フレームごとの時系列) に ``km_<モダリティ>`` (状態の番号, -1 = 不明) の列を、
    ``features`` に ``km_<モダリティ>_*`` を足します。返り値は Excel の ``kmeans`` シート
    (モダリティごとの k・シルエット係数・各状態の中心) です。
    どれも割合・1 分あたり・中央値・0〜1 の指標なので、試行の長さに比例しません。
    """
    rows = []
    for name, spec in KM_MODALITIES.items():
        mats = [km_frame_matrix(r.frames, spec) for r in results]
        model = fit_kmeans_modality(name, mats, cfg)
        if model is None:
            print(f"[KMEANS] {name}: 使えるフレームが少ないので飛ばします")
            continue
        print(f"[KMEANS] {name}: k = {model.k}  シルエット係数 "
              + ", ".join(f"k{c}={s:.2f}" for c, s in model.silhouette.items()))
        for j in range(model.k):
            rows.append({
                "modality": name, "label": spec["label"], "k": model.k, "state": j,
                "scale": spec["scale"], "n_fit_frames": model.n_fit,
                **{f"silhouette_k{c}": s for c, s in model.silhouette.items()},
                **{f"center_{c}": v for c, v in zip(spec["cols"], model.raw_centers[j])},
            })
        for r, mat in zip(results, mats):
            lab = km_assign(model, mat)
            r.frames[f"km_{name}"] = lab
            hz = series_hz(r.frames)
            fcfg = replace(cfg, grid_hz=hz)
            rec = FeatureRecorder()
            s = label_sequence_summary(lab, model.k, hz)
            p = f"km_{name}"
            what = spec["label"]
            for j in range(model.k):
                rec.add(f"{p}_c{j}_ratio", s[f"ratio_c{j}"],
                        f"{what} を K-Means で {model.k} 状態に分けたとき、状態 {j} にいた割合 "
                        f"(状態番号は基準列の中心の昇順: 0 = 中心が最小、{model.k - 1} = 中心が最大。状態の中心は kmeans シート)", "割合")
            rec.add(f"{p}_switch_per_min", s["switch_per_min"],
                    f"{what} の状態が切り替わった回数 (1 分あたり)", "回/分")
            rec.add(f"{p}_dwell_median_sec", s["dwell_median_sec"],
                    f"{what} の同じ状態が続いた長さの中央値", "秒")
            rec.add(f"{p}_level_mean", s["level_mean"],
                    f"{what} の状態番号の平均を 0〜1 にしたもの (0 = 常に基準列の中心が最小の状態, 1 = 常に最大の状態)", "0〜1")
            # 時系列: 番号の水準の序盤 ([7] B と同じ方法)。フェーズを通した傾きは出しません。
            # 序盤の決まった動き (参加者が歩いて座る) の後に長さの違う尾が続くので、傾きが試行の長さと
            # 連動するためです (参加者 3D 姿勢で ρ = 0.72。2026-10-21 のレビュー)
            level = np.where(lab >= 0, lab / max(model.k - 1, 1), np.nan)
            early, _ = early_and_trend(level, hz, cfg)
            rec.add(f"{p}_level_early", early,
                    f"{what} の最初の {cfg.early_sec:g} 秒の状態番号 (0〜1 にした値の中央値)", "0〜1")
            # 参加者が座った後、参加者が声を出している間と黙っている間の状態の水準の差 (犬の側のモダリティだけ)
            if name.startswith("dog_"):
                win = seated_window(r.frames, fcfg)
                diff = np.nan
                if win is not None and "par_voice" in r.frames:
                    sl = slice(*win)
                    v = r.frames["par_voice"].to_numpy()[sl]
                    lv = level[sl]
                    diff = median_or_mean_diff(lv, v > VOICE_ON_FRAC, v <= VOICE_ON_FRAC, int(cfg.voice_min_sec * hz))
                rec.add(f"{p}_level_voice_diff", diff,
                        f"参加者が座った後、参加者が発声している間の {what} の状態番号 (0〜1 にした値) − 発声していない間 "
                        "(平均, 正 = 発声中のほうが基準列の中心が大きい状態)", "0〜1")
            r.features.update(rec.values)
            for kname, doc in rec.docs.items():
                r.docs.setdefault(kname, doc)
    return pd.DataFrame(rows)


def median_or_mean_diff(x: np.ndarray, a: np.ndarray, b: np.ndarray, min_n: int) -> float:
    """場面 a での x の平均 − 場面 b での平均です (状態の水準は段階的なので中央値でなく平均)。"""
    xa, xb = x[a & np.isfinite(x)], x[b & np.isfinite(x)]
    if len(xa) < min_n or len(xb) < min_n:
        return np.nan
    return float(np.mean(xa) - np.mean(xb))


# ============================================================================
# [9] 座った後の発話 と、Whisper による話しかけの中身
# ============================================================================
#
# 実験の流れ (README「実験の流れ」) では、参加者は餌を置いて戻り、椅子に座ります。
# その後ブリーダーが犬を放すので、**犬が動く間、参加者は座っています**。
# ここでは参加者が「動き出してから 3 秒以上続けて座るまで」をデモ区間、「座ってから
# フェーズの終わりまで」を着席区間とし (``demo_window``)、
#
#   1. 着席区間に参加者が喋っているか・どれだけ喋っているか (GoPro か壁カメラの pyin の声, ``par_voice``)
#   2. デモ区間・着席区間に参加者が何を言ったか (OpenAI Whisper large-v3 の文字起こし)
#   3. 犬の気を引く言葉の後に、犬が参加者を見る・動くか
#
# を出します。人と犬をひとまとまり (2 者の組) として見たとき、人が言葉で犬の注意を
# どれだけ引いているかを測るためです。
#
# Whisper の扱い
# --------------
# - 音声は voice_wav の WAV を 16 kHz にして、そのまま Whisper に渡します (ffmpeg は使いません)。
# - 結果は ``data/others/whisper_voice/<S>_<PHASE>.json`` に保存し、次からは読み直すだけです。
# - Whisper は無音の区間で「Thank you」などを作り出すことがあります (2026-10-21 に 4 フェーズ中
#   3 フェーズで確認)。そこで、単語ごとの時刻 (word_timestamps) の前後 whisper_own_pad_sec 秒に
#   参加者自身の声 (pyin で、無音より voice_min_db_above_noise 以上大きい有声音) がある単語だけを残します。
#   参加者の GoPro のマイクなので、離れた人 (ブリーダーなど) の声も小さく入りますが、この条件で落ちます。
#   それでも「Thank you.」だけの発話が残ったので、全文が定番の作り話の文だけの発話も捨てます
#   (``WHISPER_HALLUCINATIONS``)。
# - 文字起こしの全文は個人の発話なので、git 管理外の ``data/others/whisper_voice/utterances.csv``
#   にだけ書き、interaction.xlsx には数値の特徴量だけを入れます。
#
# Whisper から取り出す特徴量 (区間 w = demo / seated ごと。区間が 10 秒未満なら NaN)
# -------------------------------------------------------
#   wh_<w>_words_per_min    1 分あたりの単語の数 (話す量)
#   wh_<w>_utt_per_min      1 分あたりの発話 (Whisper の区間) の数
#   wh_<w>_name_per_min     犬の名前を呼んだ発話の数 (SESSION.xlsx の DOG_NAME と、綴りの近い単語)
#   wh_<w>_call_per_min     呼びかけ・注意を引く言葉 (hey, come, look, watch, here, buddy, girl など) の発話の数
#   wh_<w>_praise_per_min   ほめ言葉 (good, nice, yes, smart など) の発話の数
#   wh_<w>_guide_per_min    課題の手がかり (around, way, go, food, treat, inside など) の発話の数
#   wh_<w>_command_per_min  指示 (sit, stay, wait, no, leave など) の発話の数
#   wh_<w>_attention_ratio  発話のうち「名前か呼びかけ」を含む割合 (気を引こうとしている割合)
#   wh_<w>_question_ratio   発話のうち疑問文 (? で終わる) の割合
#   wh_attention_locked_dog_gaze_change   気を引く発話の直後 3 秒に犬が参加者を見ていた割合 − 直前 2 秒
#   wh_attention_locked_dog_speed_change  同じく犬の移動の速さの変化
#   wh_attention_to_dog_gaze_quick_rate   気を引く発話の時点で参加者を見ていなかった犬が、2 秒以内に見た割合
#
# 仮説 (H6・H7)
# -------------
# H6 着席後の呼びかけは犬の注意を課題から人へ向ける: 着席区間に名前・呼びかけが多い試行では、
#    犬は参加者を見る・参加者の方へ行くことが増え、回り込みに向かわず失敗しやすい。
# H7 デモ中の言葉は手がかりになる: デモ区間に課題の手がかり (around, this way, food) や
#    「見て」の呼びかけが多い試行では、犬がデモを見ていて (dog_gaze_par_demo_ratio が高い)、成功しやすい。
# どちらも因果ではなく、話しかけ方の違いと成否の関連を見るだけです (参加者は犬の様子を見て話すので、
# 「犬が迷っているから呼ぶ」という逆向きの関係もありえます)。

WH_CATEGORIES: dict[str, tuple[str, ...]] = {
    # 呼びかけ・注意を引く言葉
    "call": ("hey", "hi", "hello", "come", "c'mon", "look", "looking", "watch", "watching", "see", "here",
             "buddy", "bud", "girl", "boy", "baby", "puppy", "pup", "sweetie", "honey", "ready", "psst"),
    # ほめ言葉
    "praise": ("good", "nice", "yes", "yay", "smart", "clever", "great", "atta", "attaboy", "attagirl",
               "bravo", "perfect", "awesome"),
    # 課題の手がかり (どちらへ回るか・餌)
    "guide": ("around", "way", "go", "going", "inside", "food", "treat", "treats", "get", "find", "left", "right",
              "over", "through", "there"),
    # 指示
    "command": ("sit", "stay", "wait", "down", "no", "leave", "off", "stop"),
}

# Whisper が無音の区間で作り出す定番の文です。発話の全文がこれだけなら捨てます。
# 声の条件だけでは落ちきらず、全試行で「Thank you.」だけの発話が 21 回残り、その多くが 30.00 秒・60.00 秒
# ちょうど (Whisper の 30 秒窓の切れ目) から始まっていました (2026-10-21)。参加者が実験者にお礼を言った場合も
# 犬に向けた言葉ではないので、捨てても話しかけの解析には響きません。
WHISPER_HALLUCINATIONS = {"thank you", "thank you so much", "thanks for watching", "thank you for watching", "you"}

_WHISPER_MODEL = None
WHISPER_CACHE_DIR = SCRIPT_DIR.parent / "data" / "others" / "whisper_voice"


def get_whisper_model(cfg: Config):
    """Whisper のモデルを 1 回だけ読み込みます (large-v3 は GPU で約 10 GB)。"""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        import torch
        import whisper

        _WHISPER_MODEL = whisper.load_model(cfg.whisper_model, device="cuda" if torch.cuda.is_available() else "cpu")
    return _WHISPER_MODEL


def whisper_transcript(phase_dir: Path, key: str, cfg: Config) -> tuple[Optional[dict], str]:
    """参加者の声の音声 (voice_wav) を Whisper で文字にします (単語ごとの時刻つき)。保存済みなら読むだけです。

    返り値は (Whisper の結果, 状態) です。WAV が無ければ (None, "no_file") です。
    """
    cache = WHISPER_CACHE_DIR / f"{key}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8")), "ok_cache"
    wav = voice_wav(phase_dir)
    if wav is None:
        return None, "no_file"
    y, _ = load_mono_16k(wav)
    # condition_on_previous_text=False: 前の区間の文に引きずられて同じ文を繰り返す失敗を防ぎます
    result = get_whisper_model(cfg).transcribe(
        y.astype(np.float32), language=cfg.whisper_language, temperature=0.0,
        condition_on_previous_text=False, word_timestamps=True, fp16=True,
    )
    keep = {"language": result.get("language"), "segments": [
        {k: seg[k] for k in ("start", "end", "text", "no_speech_prob", "avg_logprob")}
        | {"words": [{k: w[k] for k in ("start", "end", "word", "probability")} for w in seg.get("words", [])]}
        for seg in result["segments"]
    ]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(keep, ensure_ascii=False), encoding="utf-8")
    return keep, "ok"


def tokenize(text: str) -> list[str]:
    """小文字の単語に分けます (アポストロフィは単語に含めます。例: c'mon)。"""
    return re.findall(r"[a-z']+", text.lower())


# 犬の名前とみなす綴りの近さ (difflib の ratio) の下限。Whisper は名前の綴りを崩しやすいため
DOG_NAME_MIN_RATIO = 0.75


def is_dog_name(token: str, dog_name: str) -> bool:
    """犬の名前か。Whisper は固有名詞の綴りを間違えやすいので、綴りが 75% 以上近い単語も名前とします。"""
    from difflib import SequenceMatcher

    names = tokenize(dog_name or "")
    return any(token == n or (len(n) >= 3 and SequenceMatcher(None, token, n).ratio() >= DOG_NAME_MIN_RATIO) for n in names)


def participant_utterances(transcript: Optional[dict], par_voice: np.ndarray, dog_name: str,
                           cfg: Config) -> list[dict]:
    """Whisper の区間から、参加者自身の声と重なる単語だけを残した発話の一覧を作ります。

    1 発話 = Whisper の 1 区間です。発話ごとに (開始・終了・本文・単語の数・カテゴリ) を返します。
    """
    if not transcript:
        return []
    hz = cfg.grid_hz
    voiced = np.nan_to_num(par_voice, nan=0.0) > 0
    utts = []
    for seg in transcript["segments"]:
        if seg["no_speech_prob"] > cfg.whisper_no_speech_prob and seg["avg_logprob"] < cfg.whisper_min_logprob:
            continue
        words = []
        for w in seg["words"]:
            i0 = max(0, int(np.floor((w["start"] - cfg.whisper_own_pad_sec) * hz)))
            i1 = min(len(voiced), int(np.ceil((w["end"] + cfg.whisper_own_pad_sec) * hz)))
            if i1 > i0 and voiced[i0:i1].any():
                words.append(w)
        if not words:
            continue
        text = "".join(w["word"] for w in words).strip()
        tokens = tokenize(text)
        if not tokens or " ".join(tokens) in WHISPER_HALLUCINATIONS:
            continue
        cats = {c: any(t in vocab for t in tokens) for c, vocab in WH_CATEGORIES.items()}
        cats["name"] = any(is_dog_name(t, dog_name) for t in tokens)
        utts.append({
            "start_sec": float(words[0]["start"]), "end_sec": float(words[-1]["end"]), "text": text,
            "n_words": len(tokens), "question": text.endswith("?"),
            **{f"is_{c}": v for c, v in cats.items()},
        })
    return utts


def seated_window(ts: pd.DataFrame, cfg: Config) -> Optional[tuple[int, int]]:
    """参加者が座ってから (デモ区間の終わり) フェーズの終わりまでの区間 [開始, 終了) です。座らなければ None です。"""
    win = demo_window(ts, cfg)
    return (win[1], len(ts)) if win is not None and win[1] < len(ts) else None


def add_seated_voice_features(rec: FeatureRecorder, ts: pd.DataFrame, cfg: Config) -> None:
    """座った後に参加者が喋っているか・どれだけ喋っているかを 参加者の声 (pyin) から出します。

    デモ区間の値も並べて出します (座る前と後で話す量がどう変わるかを比べるため)。
    どれも割合・1 分あたり・中央値で、試行の長さに比例しません。「1 回でも喋ったか」(0/1) は出しません。
    区間が長いほど 1 になりやすく、試行の長さの代わりになってしまうためです (2026-10-21 のレビュー)。
    区間が speech_min_window_sec より短いときは NaN です。
    """
    hz = cfg.grid_hz
    voice = ts["par_voice"].to_numpy() if "par_voice" in ts else np.full(len(ts), np.nan)
    windows = {"demo": demo_window(ts, cfg), "seated": seated_window(ts, cfg)}
    names = {"demo": "デモ区間 (動き出してから座るまで)", "seated": "着席区間 (座ってからフェーズの終わりまで)"}
    for w, win in windows.items():
        v = voice[slice(*win)] if win is not None else np.array([])
        ok = np.isfinite(v)
        has = win is not None and ok.sum() >= cfg.speech_min_window_sec * hz
        on = v > VOICE_ON_FRAC
        bouts = find_bouts(on, hz, cfg.voice_min_sec, cfg.merge_gap_sec) if has else []
        minutes = ok.sum() / hz / 60.0
        rec.add(f"par_voice_{w}_ratio", float(np.mean(on[ok])) if has else np.nan,
                f"{names[w]} に参加者が発声していた時間の割合 (GoPro，無ければ壁カメラ)", "割合")
        rec.add(f"par_voice_{w}_bouts_per_min", len(bouts) / minutes if has and minutes > 0 else np.nan,
                f"{names[w]} の参加者の発話 (声の区間) の数 (1 分あたり)", "回/分")
        rec.add(f"par_voice_{w}_bout_median_sec",
                float(np.median([(e - s) / hz for s, e in bouts])) if bouts else np.nan,
                f"{names[w]} の参加者の 1 回の発話の長さの中央値", "秒")


def add_whisper_features(rec: FeatureRecorder, ts: pd.DataFrame, utts: list[dict], transcribed: bool,
                         cfg: Config) -> None:
    """Whisper の発話の一覧から、話しかけの中身と、それに対する犬の反応を出します ([9] の一覧を参照)。

    transcribed が False (WAV が無い・Whisper を使わない) のときは全部 NaN です。
    """
    hz = cfg.grid_hz
    windows = {"demo": demo_window(ts, cfg), "seated": seated_window(ts, cfg)}
    names = {"demo": "デモ区間", "seated": "着席区間"}
    cat_names = {"name": "犬の名前を含む", "call": "呼びかけ語 (hey, come, look, watch など) を含む",
                 "praise": "ほめ言葉 (good, nice, yes など) を含む",
                 "guide": "課題の手がかり (around, way, go, food, treat など) を含む",
                 "command": "指示 (sit, stay, wait, no など) を含む"}
    for w, win in windows.items():
        ok = transcribed and win is not None and win[1] - win[0] >= cfg.speech_min_window_sec * hz
        minutes = (win[1] - win[0]) / hz / 60.0 if ok else np.nan
        inside = [u for u in utts if ok and win[0] / hz <= u["start_sec"] < win[1] / hz]
        rec.add(f"wh_{w}_words_per_min", sum(u["n_words"] for u in inside) / minutes if ok else np.nan,
                f"{names[w]} の参加者の単語の数 (Whisper, 1 分あたり)", "語/分")
        rec.add(f"wh_{w}_utt_per_min", len(inside) / minutes if ok else np.nan,
                f"{names[w]} の参加者の発話の数 (Whisper の区間, 1 分あたり)", "回/分")
        for c, desc in cat_names.items():
            rec.add(f"wh_{w}_{c}_per_min", sum(u[f"is_{c}"] for u in inside) / minutes if ok else np.nan,
                    f"{names[w]} に{desc}発話の数 (1 分あたり)", "回/分")
        att = [u["is_name"] or u["is_call"] for u in inside]
        rec.add(f"wh_{w}_attention_ratio", float(np.mean(att)) if att else np.nan,
                f"{names[w]} の発話のうち、犬の名前か呼びかけ語を含む割合", "割合")
        rec.add(f"wh_{w}_question_ratio", float(np.mean([u["question"] for u in inside])) if inside else np.nan,
                f"{names[w]} の発話のうち疑問文 (? で終わる) の割合", "割合")

    # 気を引く発話 (名前か呼びかけ) の後の犬の反応 (フェーズ全体の発話を使います)
    on = np.array([u["start_sec"] for u in utts if u["is_name"] or u["is_call"]]) if transcribed else np.array([])
    angle = ts["dog_gaze_angle_par"].to_numpy() if "dog_gaze_angle_par" in ts else np.full(len(ts), np.nan)
    looking = np.where(np.isfinite(angle), (angle < cfg.gaze_deg).astype(float), np.nan)
    base, resp = cfg.erp_baseline_sec, cfg.erp_response_sec
    g_change, _, _ = event_locked_change(looking, on, hz, base, resp)
    s_change, _, _ = event_locked_change(ts["dog_loco_speed"].to_numpy(), on, hz, base, resp)
    rec.add("wh_attention_locked_dog_gaze_change", g_change,
            f"呼びかけ発話 (犬の名前・呼びかけ語を含む発話) の直後 {resp:g} 秒に犬が参加者の方向を向いていた割合 − 直前 {base:g} 秒 "
            "(正 = 呼びかけ後に参加者の方向を向く割合が大きい)", "割合")
    rec.add("wh_attention_locked_dog_speed_change", s_change,
            f"呼びかけ発話の直後 {resp:g} 秒の犬の移動速度 − 直前 {base:g} 秒 (正 = 呼びかけ後に移動速度が大きい)", "px/s")
    quick = []
    for o in on:
        i = int(round(o * hz))
        if 0 <= i < len(looking) and looking[i] == 0:
            after = looking[i: i + int(cfg.quick_response_sec * hz) + 1]
            quick.append(float(np.nanmax(after) == 1) if np.isfinite(after).any() else np.nan)
    quick = [q for q in quick if np.isfinite(q)]
    rec.add("wh_attention_to_dog_gaze_quick_rate", float(np.mean(quick)) if quick else np.nan,
            f"呼びかけ発話の時点で参加者の方向を向いていなかった犬が、{cfg.quick_response_sec:g} 秒以内に向いた割合", "割合")


def add_speech_content_features(results: list["PhaseResult"], root: Path, cfg: Config,
                                use_whisper: bool) -> pd.DataFrame:
    """[9] を全フェーズに足します。返り値は参加者の発話の一覧 (git 管理外の CSV に書く用) です。"""
    meta = load_session_meta(first_existing("CRONOS_SESSION_EXCEL", SESSION_EXCEL_CANDIDATES))
    names = dict(zip(zip(meta["session"], meta["phase"]), meta["DOG_NAME"].astype(str))) if len(meta) else {}
    rows = []
    for r in results:
        session, phase = r.features["session"], r.features["phase"]
        ts = r.timeseries
        rec = FeatureRecorder()
        add_seated_voice_features(rec, ts, cfg)
        try:
            transcript, status = (whisper_transcript(root / session / phase, f"{session}_{phase}", cfg)
                                  if use_whisper else (None, "skipped"))
        except Exception as exc:  # 1 フェーズの失敗で、1 時間かかった抽出の結果をなくさないように
            print(f"[ERROR] Whisper {session}/{phase}: {type(exc).__name__}: {exc}")
            transcript, status = None, "error"
        voice = ts["par_voice"].to_numpy() if "par_voice" in ts else np.full(len(ts), np.nan)
        utts = participant_utterances(transcript, voice, names.get((session, phase), ""), cfg)
        add_whisper_features(rec, ts, utts, transcript is not None and np.isfinite(voice).any(), cfg)
        demo, seated = demo_window(ts, cfg), seated_window(ts, cfg)
        for u in utts:
            i = int(u["start_sec"] * cfg.grid_hz)
            where = ("demo" if demo and demo[0] <= i < demo[1] else
                     "seated" if seated and seated[0] <= i < seated[1] else "other")
            rows.append({"session": session, "phase": phase, "window": where, **u})
        r.qc["whisper_status"] = status
        r.qc["whisper_utterances"] = len(utts)
        r.qc["seated_start_sec"] = seated[0] / cfg.grid_hz if seated else np.nan
        r.features.update(rec.values)
        for kname, doc in rec.docs.items():
            r.docs.setdefault(kname, doc)
        print(f"[SPEECH] {session}/{phase}  Whisper: {status}  参加者の発話 {len(utts)}")
    return pd.DataFrame(rows)


# ============================================================================
# 1 フェーズの処理
# ============================================================================


@dataclass
class PhaseResult:
    features: dict[str, Any]
    events: pd.DataFrame
    qc: dict[str, Any]
    timeseries: pd.DataFrame  # 10 Hz の時系列 (K-Means 以外の特徴量と図)
    frames: pd.DataFrame  # 動画の 1 フレームごとの時系列 ([8] K-Means)
    docs: dict[str, tuple[str, str]]


def phase_series(
    pf: PhaseFiles,
    human: Optional[HumanPose],
    dog: Optional[DogPose],
    switch_ids: Optional[np.ndarray],
    n: int,
    cfg: Config,
    use_audio: bool,
) -> tuple[pd.DataFrame, dict[int, GridTrack], RoleAssignment, dict[str, str]]:
    """全モダリティを cfg.grid_hz の時間軸 (n 個) にそろえた時系列を作ります。"""
    tracks = (
        {tid: grid_human_track(tr, human.t, n, cfg) for tid, tr in human.tracks.items()}
        if human
        else {}
    )
    if switch_ids is not None:
        roles = roles_from_switch_sheet(switch_ids, human.t, n, cfg)
        # 参加者はつなぎ替えた 1 人分の値を使います。par_track_id (元の track 1 / 2) が
        # どちらでも同じ値を拾えるよう、両方の track_id に同じものを入れます
        par = grid_human_track(
            participant_human_track(human, switch_ids), human.t, n, cfg
        )
        tracks = {tid: par for tid in PARTICIPANT_TRACK_IDS}
    else:
        roles = assign_roles(tracks, n, cfg)
    if use_audio:
        audio, audio_status = audio_series(pf, n, cfg)
        if pf.wav_from_other_view and audio_status == "ok":
            audio_status = "ok_web_wav"
    else:
        audio = {
            k: np.full(n, np.nan)
            for k in ("audio_rms_db", "speech_prob", "dog_vocal_prob")
        }
        audio_status = "skipped"

    ts = build_interaction_series(dog, tracks, roles, audio, n, cfg)
    ts["dog_acc"], ts["dog_gyro"], movella_status = movella_acc_series(pf, n, cfg)
    ts["dog_hr"], ecg_status = dog_hr_series(pf, n, cfg)
    ts["par_eda"], ts["par_hr"], eda_status = par_empatica_series(pf, n, cfg)
    voice, voice_status = par_voice_series(pf, n, cfg) if use_audio else ({k: np.full(n, np.nan) for k in ("par_voice", "par_f0_st", "par_voice_db")}, "skipped")
    for k, v in voice.items():
        ts[k] = v
    status = {"audio_status": audio_status, "movella_status": movella_status, "ecg_status": ecg_status,
              "eda_status": eda_status, "voice_status": voice_status}
    return ts, tracks, roles, status


def frame_series(
    pf: PhaseFiles,
    human: Optional[HumanPose],
    dog: Optional[DogPose],
    switch_ids: Optional[np.ndarray],
    cfg: Config,
    use_audio: bool,
) -> pd.DataFrame:
    """動画の 1 フレームを 1 行にした時系列です ([8] K-Means 用。2026-11-02 ユーザー指定 #872)。

    時刻 (1/30 秒など) をそのまま fps 倍して切り捨てると、丸めの誤差で 1 つ前の行に入り、
    空の行ができます。そこで時刻を行の中心へ動かしてから to_grid に渡します。
    """
    t = (human or dog).t
    fps = round(1.0 / float(np.nanmedian(np.diff(t))), 2)
    if human is not None and dog is not None:
        assert len(human.t) < 2 or len(dog.t) < 2 or abs(1.0 / float(np.nanmedian(np.diff(dog.t))) - fps) < 0.1, \
            f"{pf.session}/{pf.phase}: 人と犬の姿勢の fps が違います"
    snap = lambda x: (np.round(x * fps) + 0.5) / fps
    n = int(max(np.nanmax(np.round(x.t * fps)) for x in (human, dog) if x is not None)) + 1
    ts, *_ = phase_series(
        pf,
        replace(human, t=snap(human.t)) if human else None,
        replace(dog, t=snap(dog.t)) if dog else None,
        switch_ids, n, replace(cfg, grid_hz=fps), use_audio,
    )
    return ts


def process_phase(
    pf: PhaseFiles, cfg: Config, use_audio: bool = True
) -> Optional[PhaseResult]:
    human = load_human_pose(pf, cfg)
    dog = load_dog_pose(pf, cfg)
    if human is None and dog is None:
        return None

    # 時間軸の長さ: 一番長いモダリティに合わせます
    t_end = max(float(np.nanmax(x.t)) for x in (human, dog) if x is not None)
    n = int(np.floor(t_end * cfg.grid_hz)) + 1

    # 手で確かめた参加者の track_id (PERSON_ID_SWITCH) があればそれを使い、無ければ席から推定します
    switch_ids = None
    if human is not None and human.frame_idx is not None and pf.human_json is not None:
        switch_ids = participant_track_ids(
            load_switch_table(
                first_existing("CRONOS_SESSION_EXCEL", SESSION_EXCEL_CANDIDATES)
            ),
            pf.session,
            pf.phase,
            camera_key(pf.human_json.name),
            human.frame_idx,
        )
    ts, tracks, roles, status = phase_series(pf, human, dog, switch_ids, n, cfg, use_audio)
    frames = frame_series(pf, human, dog, switch_ids, cfg, use_audio)
    events = detect_events(ts, cfg)
    ts["par_watch_dog"] = gopro_watch_series(pf, n, cfg)
    rec = compute_features(ts, events, cfg)
    add_par_watch_features(rec, ts, cfg)
    add_speech_acc_features(rec, ts, events, cfg)
    add_physio_features(rec, ts, events, cfg)
    add_hypothesis_features(rec, ts, events, cfg)
    add_voice_demo_features(rec, ts, cfg)
    add_posture_features(rec, ts, cfg)

    key = {"session": pf.session, "phase": pf.phase}
    qc = {
        **key,
        "view": pf.view,
        "human_json": pf.human_json.name if pf.human_json else "",
        "dog_json": pf.dog_json.name if pf.dog_json else "",
        "gopro_dog_json": pf.gopro_dog_json.name if pf.gopro_dog_json else "",
        "wav": pf.wav.name if pf.wav else "",
        "duration_sec": n / cfg.grid_hz,
        "human_track_ids": json.dumps(sorted(tracks)),
        "role_method": roles.method,
        "role_switch_count": roles.switch_count,
        "role_evidence_ratio": roles.evidence_ratio,
        **coverage_summary(switch_ids),
        **(pf.selection or selection_qc(None)),
        "seat_x_px": float(roles.seat[0]) if roles.seat is not None else np.nan,
        "seat_y_px": float(roles.seat[1]) if roles.seat is not None else np.nan,
        "dog_observed_ratio": float(dog.observed.mean()) if dog else np.nan,
        **status,
        "voice_source": (("gopro" if voice_wav(pf.phase_dir).name.startswith("gopro") else "wallcam") if use_audio and voice_wav(pf.phase_dir) else ""),
    }
    events.insert(0, "phase", pf.phase)
    events.insert(0, "session", pf.session)
    return PhaseResult(
        features={**key, "duration_sec": n / cfg.grid_hz, **rec.values},
        events=events,
        qc=qc,
        timeseries=ts,
        frames=frames,
        docs=rec.docs,
    )


# ============================================================================
# タイムライン図 (しきい値の確認用)
# ============================================================================


def plot_timeline(res: PhaseResult, path: Path, cfg: Config) -> None:
    """距離・注視・速度・音声・イベントを 1 枚に並べます (しきい値が妥当かを目で確かめる用)。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts, ev = res.timeseries, res.events
    t = ts["t_sec"]
    fig, ax = plt.subplots(5, 1, figsize=(14, 11), sharex=True)
    colors = {"par": "tab:blue"}

    for r in ROLES:
        ax[0].plot(
            t,
            ts[f"dist_dog_{r}"],
            color=colors[r],
            label=f"dog-{ROLE_LABELS_EN[r]} (pelvis)",
        )
        ax[0].plot(
            t,
            ts[f"dist_dognose_hand_{r}"],
            color=colors[r],
            ls=":",
            label=f"dog nose-{ROLE_LABELS_EN[r]} hand",
        )
        ax[1].plot(
            t,
            ts[f"dog_gaze_angle_{r}"],
            color=colors[r],
            label=f"dog heading vs {ROLE_LABELS_EN[r]}",
        )
        ax[2].plot(
            t,
            ts[f"{r}_loco_speed"],
            color=colors[r],
            label=f"{ROLE_LABELS_EN[r]} locomotion",
        )
    ax[0].axhline(cfg.near_px, color="gray", lw=0.8, ls="--")
    ax[0].axhline(cfg.contact_px, color="gray", lw=0.8, ls=":")
    ax[0].set_ylabel("distance [px]")
    ax[0].set_ylim(0, 2800)
    ax[1].axhline(cfg.gaze_deg, color="gray", lw=0.8, ls="--")
    ax[1].set_ylabel("angle [deg]")
    ax[2].plot(
        t, ts["dog_loco_speed"], color="tab:green", label="dog locomotion [px/s]"
    )
    ax[2].set_ylabel("speed")
    ax[2].set_ylim(0, 800)
    ax[3].plot(t, ts["speech_prob"], color="tab:purple", label="speech")
    ax[3].plot(t, ts["dog_vocal_prob"], color="tab:red", label="dog vocal")
    ax[3].set_ylabel("probability")
    ax[3].set_ylim(0, 1)

    # イベントを横棒で並べます
    labels = []
    for (name, target), grp in ev.groupby(["event", "target"]):
        y = len(labels)
        labels.append(f"{name}:{target}")
        for _, e in grp.iterrows():
            ax[4].broken_barh(
                [(e["start_sec"], e["duration_sec"])], (y - 0.4, 0.8), color="tab:gray"
            )
    ax[4].set_yticks(range(len(labels)), labels, fontsize=7)
    ax[4].set_xlabel("time [s]")
    for a in ax[:4]:
        a.legend(loc="upper right", fontsize=7)
    roles = (
        "roles: PERSON_ID_SWITCH sheet (participant only)"
        if res.qc["role_method"] == "person_id_switch"
        else f"roles: {res.qc['role_method']}, switches corrected: {res.qc['role_switch_count']}"
    )
    fig.suptitle(f"{res.qc['session']} {res.qc['phase']}  ({res.qc['view']}, {roles})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ============================================================================
# Excel 出力
# ============================================================================


def load_session_meta(path: Path) -> pd.DataFrame:
    """SESSION.xlsx から、各フェーズの結果ラベルなどを取り出します (解析には使わず、参照用)。"""
    if not path.exists():
        return pd.DataFrame(columns=["session", "phase"])
    df = pd.read_excel(path)
    df["session"] = df["SESSION_ID"].astype(str)
    df["phase"] = df["FOLDER_PATH"].astype(str).str.extract(r"(PHASE\d)", expand=False)
    keep = [
        "session",
        "phase",
        "RESULT",
        "EAT",
        "DOG_DERECTION",
        "PARTICIPANT_DERECTION",
        "BREED",
        "DOG_NAME",
    ]
    return df.dropna(subset=["phase"])[keep]


def normalize_result_label(value: Any) -> float:
    """RESULT の表記 (1/0, True/False, yes/no, success/failure) を 1/0 に直します。分からなければ NaN です。"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip().lower()
    if text in {"1", "1.0", "true", "yes", "y", "success", "succeeded", "成功"}:
        return 1.0
    if text in {"0", "0.0", "false", "no", "n", "failure", "fail", "failed", "失敗"}:
        return 0.0
    return np.nan


def write_excel(results: list[PhaseResult], path: Path, cfg: Config,
                extra_sheets: Optional[dict[str, pd.DataFrame]] = None) -> None:
    features = pd.DataFrame([r.features for r in results])
    meta = load_session_meta(
        first_existing("CRONOS_SESSION_EXCEL", SESSION_EXCEL_CANDIDATES)
    )
    features = meta.merge(features, on=["session", "phase"], how="right")
    # 検定 (test_interaction.py) で使う 0/1 の result 列。元の表記は result_raw に残します
    features = features.rename(columns={"RESULT": "result_raw"})
    if "result_raw" not in features:
        features["result_raw"] = np.nan
    features.insert(2, "result", features["result_raw"].map(normalize_result_label))
    events = pd.concat([r.events for r in results], ignore_index=True)
    qc = pd.DataFrame([r.qc for r in results])
    docs: dict[str, tuple[str, str]] = {}
    for r in results:
        for k, v in r.docs.items():
            docs.setdefault(k, v)
    dictionary = pd.DataFrame(
        [{"feature": k, "説明": d, "単位": u} for k, (d, u) in docs.items()]
    )
    settings = pd.DataFrame([{"key": k, "value": v} for k, v in asdict(cfg).items()])

    features = drop_time_features(features)
    qc = drop_time_features(qc)
    dictionary = dictionary[
        ~dictionary["feature"].isin(set(dictionary["feature"]) - set(features.columns))
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        features.to_excel(writer, index=False, sheet_name="features")
        events.to_excel(writer, index=False, sheet_name="events")
        dictionary.to_excel(writer, index=False, sheet_name="dictionary")
        qc.to_excel(writer, index=False, sheet_name="QC")
        settings.to_excel(writer, index=False, sheet_name="Metadata")
        for name, table in (extra_sheets or {}).items():
            table.to_excel(writer, index=False, sheet_name=name)
    print(f"[SAVE] {path}  ({len(features)} フェーズ, {len(events)} イベント)")


# ============================================================================
# main
# ============================================================================


# SESSION.xlsx から write_excel で足す列 (読み直すときは外して、もう一度足し直します)
META_COLUMNS = ("result", "result_raw", "EAT", "DOG_DERECTION", "PARTICIPANT_DERECTION", "BREED", "DOG_NAME")
# --from-timeseries で作り直す [8][9] の列の頭
RECOMPUTED_PREFIXES = ("km_", "wh_", "par_voice_demo_", "par_voice_seated_")


def load_results_from_output(path: Path, ts_dir: Path, frames_dir: Path, session: Optional[str],
                             phase: Optional[str]) -> list[PhaseResult]:
    """前に書いた interaction.xlsx と 10 Hz・フレームの時系列 (parquet) から PhaseResult を作り直します。

    姿勢・音声 (AST・pyin) の抽出をやり直さずに、[8] K-Means と [9] 発話の特徴量だけを
    作り直すためのものです (``--from-timeseries``)。
    """
    sheets = pd.read_excel(path, sheet_name=["features", "events", "QC", "dictionary"])
    feats = sheets["features"].drop(columns=[c for c in META_COLUMNS if c in sheets["features"]])
    docs = {str(r["feature"]): (str(r["説明"]), "" if pd.isna(r["単位"]) else str(r["単位"]))
            for _, r in sheets["dictionary"].iterrows()}
    qc = sheets["QC"].set_index(["session", "phase"])
    events = sheets["events"]
    # [8][9] の説明は作り直すので捨てます (k を変えると「N 状態」の文が古いまま残るため)
    fresh_docs = {k: v for k, v in docs.items() if not k.startswith(RECOMPUTED_PREFIXES)}
    mismatch: list[tuple] = []
    results = []
    for row in feats.to_dict("records"):
        key = (row["session"], row["phase"])
        if (session and key[0] != session) or (phase and key[1] != phase):
            continue
        ts_path = ts_dir / f"{key[0]}_{key[1]}.parquet"
        frames_path = frames_dir / ts_path.name
        if not ts_path.exists() or not frames_path.exists():
            print(f"[SKIP] {key[0]}/{key[1]}: 時系列がありません ({ts_path.name})")
            continue
        ev = events[(events["session"] == key[0]) & (events["phase"] == key[1])].reset_index(drop=True)
        ts = pd.read_parquet(ts_path)
        # 説明文は今のコードで作り直します (#882)。値は保存した時系列から計算し直し、前の値と一致することを確かめます
        rec = recompute_phase_features(ts, ev.drop(columns=["session", "phase"]), CFG)
        for k, v in rec.values.items():
            old = row.get(k, np.nan)
            if k not in row or k.startswith(RECOMPUTED_PREFIXES) or not (np.isfinite(v) or np.isfinite(old)):
                continue
            if not np.isclose(v, old, rtol=1e-6, atol=1e-9, equal_nan=True):
                mismatch.append((key, k, old, v))
        fresh_docs.update({k: d for k, d in rec.docs.items() if not k.startswith(RECOMPUTED_PREFIXES)})
        results.append(PhaseResult(
            features={k: v for k, v in row.items() if not str(k).startswith(RECOMPUTED_PREFIXES)},
            events=ev, qc={"session": key[0], "phase": key[1], **qc.loc[key].to_dict()},
            timeseries=ts,
            frames=pd.read_parquet(frames_path).filter(regex="^(?!km_)"), docs=fresh_docs))
    print(f"[CHECK] 時系列から計算し直した値と前の値の不一致: {len(mismatch)} 件")
    for m in mismatch[:10]:
        print("   ", m)
    return results


def recompute_phase_features(ts: pd.DataFrame, events: pd.DataFrame, cfg: Config) -> "FeatureRecorder":
    """保存した 10 Hz の時系列とイベントから、process_phase と同じ順で特徴量を計算します。"""
    rec = compute_features(ts, events, cfg)
    add_par_watch_features(rec, ts, cfg)
    add_speech_acc_features(rec, ts, events, cfg)
    add_physio_features(rec, ts, events, cfg)
    add_hypothesis_features(rec, ts, events, cfg)
    add_voice_demo_features(rec, ts, cfg)
    add_posture_features(rec, ts, cfg)
    return rec


def iter_phase_dirs(root: Path, session: Optional[str], phase: Optional[str]):
    for sdir in sorted(root.glob("S[0-9][0-9][0-9]")):
        if session and sdir.name != session:
            continue
        for ph in PHASES:
            if phase and ph != phase:
                continue
            pdir = sdir / ph
            if pdir.is_dir():
                yield pdir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="犬-ヒト インタラクション特徴量を Excel に出力します"
    )
    parser.add_argument("--session", help="例: S033 (省略で全セッション)")
    parser.add_argument("--phase", choices=PHASES, help="省略で全フェーズ")
    parser.add_argument("--view", default="webcamera", choices=sorted(VIEW_PATTERNS))
    parser.add_argument(
        "--fixed-view",
        action="store_true",
        help="PERSON_ID_SWITCH によるカメラ選択をせず、--view だけを使う",
    )
    parser.add_argument("--no-audio", action="store_true", help="AST を使わない (速い)")
    parser.add_argument(
        "--plot", action="store_true", help="フェーズごとのタイムライン図を保存"
    )
    parser.add_argument("--voice-db", type=float, default=None,
                        help="参加者の声とみなす無音からの大きさ [dB] (voice_min_db_above_noise) を変える。感度分析用 (#890)")
    parser.add_argument("--no-whisper", action="store_true", help="Whisper の文字起こしをしない ([9] の wh_* は欠損)")
    parser.add_argument(
        "--from-timeseries", action="store_true",
        help="抽出をやり直さず、--output の xlsx と interaction_timeseries/・interaction_frames/ から [8] K-Means と [9] 発話だけを作り直す",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "interaction.xlsx")
    args = parser.parse_args()
    if (args.session or args.phase) and args.output.resolve() == (OUTPUT_DIR / "interaction.xlsx").resolve():
        # 一部のフェーズだけで K-Means を当てはめた表で、全フェーズの表を上書きしないようにします
        parser.error("--session / --phase を付けるときは --output で別のファイルを指定してください")

    cfg = CFG if args.voice_db is None else replace(CFG, voice_min_db_above_noise=args.voice_db)
    root = first_existing("CRONOS_SESSION_ROOT", SESSION_ROOT_CANDIDATES)
    ts_dir = args.output.parent / "interaction_timeseries"
    frames_dir = args.output.parent / "interaction_frames"
    results: list[PhaseResult] = []
    table = load_switch_table(
        first_existing("CRONOS_SESSION_EXCEL", SESSION_EXCEL_CANDIDATES)
    )
    phase_dirs = [] if args.from_timeseries else iter_phase_dirs(root, args.session, args.phase)
    if args.from_timeseries:
        results = load_results_from_output(args.output, ts_dir, frames_dir, args.session, args.phase)
    for pdir in phase_dirs:
        sel = None if args.fixed_view else select_camera(table, pdir.parent.name)
        view = (
            {"web": "webcamera", "camera": "camera"}[sel["camera"]]
            if sel
            else args.view
        )
        pf = find_phase_files(pdir, view)
        if sel and pf.human_json is None:
            # 選んだカメラがこのフェーズに無ければ、もう一方の解析用カメラを使います
            other = "camera" if view == "webcamera" else "webcamera"
            pf = find_phase_files(pdir, other)
        pf.selection = selection_qc(sel)
        label = f"{pf.session}/{pf.phase}"
        try:
            res = process_phase(pf, cfg, use_audio=not args.no_audio)
        except Exception as exc:  # 1 フェーズの失敗で全体を止めません
            print(f"[ERROR] {label}: {type(exc).__name__}: {exc}")
            continue
        if res is None:
            print(f"[SKIP] {label}: 姿勢 JSON がありません")
            continue
        if args.plot:
            plot_timeline(res, PLOT_DIR / f"{pf.session}_{pf.phase}.png", cfg)
        results.append(res)
        roles = (
            "シートの参加者 ID"
            if res.qc["role_method"] == "person_id_switch"
            else f"{res.qc['role_method']} (入れ替わり補正 {res.qc['role_switch_count']} 回)"
        )
        print(
            f"[OK] {label}  視点: {res.qc['view']}  役割: {roles}  音声: {res.qc['audio_status']}"
        )
    if results:
        # [9] と [8] は全フェーズがそろってから回します ([8] の K-Means は全フェーズに 1 回だけ当てはめるため。
        # --session を付けるとそのフェーズだけで当てはめるので、本番は全セッションで回します)
        utterances = add_speech_content_features(
            results, root, cfg, use_whisper=not (args.no_audio or args.no_whisper))
        km_table = add_kmeans_features(results, cfg)
        ts_dir.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)
        for res in results:
            name = f"{res.features['session']}_{res.features['phase']}.parquet"
            res.timeseries.to_parquet(ts_dir / name, index=False)
            res.frames.to_parquet(frames_dir / name, index=False)
        if len(utterances):
            # 発話の本文は個人の発話なので git 管理外の data/others にだけ書きます
            WHISPER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            utterances.to_csv(WHISPER_CACHE_DIR / "utterances.csv", index=False, encoding="utf-8-sig")
        write_excel(results, args.output, cfg, extra_sheets={"kmeans": km_table})
    else:
        print("[INFO] 出力するフェーズがありませんでした")


if __name__ == "__main__":
    main()
