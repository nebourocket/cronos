"""
SESSION.xlsx の PERSON_ID_SWITCH シートから、参加者の track_id をフレームごとに引く
==================================================================================

RTMW3D は実験室の 2 人を track_id 1 / 2 で追跡しますが、ID は時々入れ替わります。
PERSON_ID_SWITCH シートには、動画ごとに「どのフレーム区間で、参加者がどの track_id か」を
手で記録しています。このモジュールはそれを読み、フレームごとの参加者 track_id を返します。

シートの列
----------
    SESSION_ID, PHASE, CAMERA (web / camera / zed / gopro), MODEL (rtmw3d。空欄は rtmw3d),
    FRAME_START, FRAME_END (両端を含む。空欄は動画の最後まで), PARTICIPANT_ID

PARTICIPANT_ID の意味
---------------------
     1 / 2 : 参加者はその track_id
     0     : 参加者が画面にいない
    -1     : 追跡ミス (どちらの track_id も参加者として信用できない)

シートに書かれていないフレームは UNANNOTATED (-2) を返します。
0 / -1 / -2 のフレームは、参加者の値を欠損として扱ってください。

フレーム番号は RTMW3D JSON の ``frame_idx`` (フェーズ動画の先頭が 0) です。

カメラの選び方 (``select_camera``)
----------------------------------
ZED は骨格の質が低いので使わず、web と camera のうち骨格がよく取れている方を **セッションごとに**
1 つ選びます (部屋のスタート位置がセッションごとに少し違い、どちらの位置のカメラが良いかは
セッションで決まるため)。そのセッションのフェーズをまとめて比べます。
カメラごとに fps が違う (web 約 30, camera 約 15) ので、フレーム数ではなく割合で比べます。

    1. 参加者を追えていないフレーム (0 / -1 / 記録なし) の割合 (全フェーズの合計で) が小さい方
    2. 同じなら、track_id の入れ替わり回数 (全フェーズの合計) が少ない方 (トラッカーが安定している)
    3. それも同じなら web (fps が高く、同じ機器の音声がある)

1 を先にしているのは、入れ替わりが 1 回多くても欠損が少ない方が使えるデータが多いためです
(例: S006 PHASE1 は camera が入れ替わり 0 回・欠損 57%、web が 1 回・5%)。
どちらかのカメラにしか記録が無いフェーズは比べるときに使いません (同じフェーズどうしで比べる。
共通のフェーズが 1 つも無いときだけ、それぞれの記録済みフェーズで比べます)。
FRAME_END が空欄の動画は長さが分からないので、記入途中として比べません。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SHEET_NAME = "PERSON_ID_SWITCH"
PARTICIPANT_TRACK_IDS = (1, 2)
ABSENT = 0  # 参加者が画面にいない
TRACKING_ERROR = -1  # 追跡ミス
UNANNOTATED = -2  # シートに記録が無いフレーム

ANALYSIS_CAMERAS = ("web", "camera")  # 解析に使うカメラ (同点なら前を選ぶ)。ZED は使わない

_TABLE_CACHE: dict[str, Optional[pd.DataFrame]] = {}


def camera_key(name: str) -> str:
    """ファイル名やシートの表記を web / camera / zed / gopro / unknown にそろえます。

    ``feature_extractor_3dpose_human.detect_camera`` と同じ判定です
    (``web_camera`` は ``camera`` より先に見ます)。
    """
    n = str(name).lower()
    if "web" in n:
        return "web"
    if "zed" in n:
        return "zed"
    if "gopro" in n:
        return "gopro"
    if "camera" in n:
        return "camera"
    return "unknown"


def load_switch_table(excel: Path) -> Optional[pd.DataFrame]:
    """PERSON_ID_SWITCH シートを読みます。ファイルやシートが無ければ None です (結果は覚えておきます)。"""
    key = str(excel)
    if key in _TABLE_CACHE:
        return _TABLE_CACHE[key]
    table: Optional[pd.DataFrame] = None
    try:
        if Path(excel).exists():
            sheets = pd.ExcelFile(excel).sheet_names
            if SHEET_NAME in sheets:
                table = _normalize(pd.read_excel(excel, sheet_name=SHEET_NAME))
            else:
                print(f"[PERSON_ID] {excel} に {SHEET_NAME} シートがありません (参加者の追跡はしません)")
    except Exception as exc:  # 読めなくても抽出全体は止めません
        print(f"[PERSON_ID] {excel} を読めません: {type(exc).__name__}: {exc}")
    _TABLE_CACHE[key] = table
    return table


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    required = {"SESSION_ID", "PHASE", "CAMERA", "FRAME_START", "FRAME_END", "PARTICIPANT_ID"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{SHEET_NAME} に列がありません: {sorted(missing)}")
    df = df.copy()
    if "MODEL" not in df.columns:
        df["MODEL"] = np.nan
    df["SESSION_ID"] = df["SESSION_ID"].astype(str).str.strip()
    df["PHASE"] = df["PHASE"].astype(str).str.strip().str.upper()
    df["CAMERA"] = df["CAMERA"].map(camera_key)
    df["MODEL"] = df["MODEL"].map(lambda v: "rtmw3d" if pd.isna(v) else str(v).strip().lower())
    df["FRAME_START"] = pd.to_numeric(df["FRAME_START"], errors="coerce")
    df["FRAME_END"] = pd.to_numeric(df["FRAME_END"], errors="coerce")
    df["PARTICIPANT_ID"] = pd.to_numeric(df["PARTICIPANT_ID"], errors="coerce")
    # 記入途中の行 (開始フレームか ID が空)・想定外の ID・カメラ名が読めない行は使いません
    ok = (
        df["FRAME_START"].notna()
        & df["PARTICIPANT_ID"].isin([ABSENT, TRACKING_ERROR, *PARTICIPANT_TRACK_IDS])
        & (df["CAMERA"] != "unknown")
    )
    for _, r in df[~ok].iterrows():
        print(f"[PERSON_ID] 使わない行: {r['SESSION_ID']} {r['PHASE']} {r['CAMERA']} "
              f"frame {r['FRAME_START']}-{r['FRAME_END']} id={r['PARTICIPANT_ID']}")
    return df[ok].reset_index(drop=True)


def participant_track_ids(
    table: Optional[pd.DataFrame],
    session: str,
    phase: str,
    camera: str,
    frame_idx: np.ndarray,
    model: str = "rtmw3d",
) -> Optional[np.ndarray]:
    """フレームごとの参加者 track_id (1 / 2 / 0 / -1 / -2) を返します。

    その動画の記録がシートに 1 行も無ければ None です (呼び出し側は従来の処理に戻します)。
    """
    rows = _video_rows(table, session, phase, camera, model)
    if rows is None:
        return None
    out = _fill_ids(rows, np.asarray(frame_idx, dtype=np.int64))
    # track 1 → 2 (2 → 1) へ隣のフレームで直接切り替わる所は、別の track の値をつなぐことになり
    # 速度などが跳ねるので、切り替わった直後の 1 フレームを追跡ミス扱いにします
    tracked = np.isin(out, PARTICIPANT_TRACK_IDS)
    jump = np.zeros(len(out), dtype=bool)
    jump[1:] = tracked[1:] & tracked[:-1] & (out[1:] != out[:-1])
    out[jump] = TRACKING_ERROR
    return out


def _video_rows(table: Optional[pd.DataFrame], session: str, phase: str, camera: str,
                model: str = "rtmw3d") -> Optional[pd.DataFrame]:
    """その動画のシートの行です。1 行も無ければ None です。"""
    if table is None:
        return None
    rows = table[
        (table["SESSION_ID"] == str(session))
        & (table["PHASE"] == str(phase).upper())
        & (table["CAMERA"] == camera_key(camera))
        & (table["MODEL"] == model)
    ]
    return None if rows.empty else rows


def _fill_ids(rows: pd.DataFrame, fidx: np.ndarray) -> np.ndarray:
    out = np.full(len(fidx), UNANNOTATED, dtype=np.int64)
    # 区間が重なっていたら、シートで下にある行を優先します
    for _, r in rows.iterrows():
        start = int(r["FRAME_START"])
        end = np.iinfo(np.int64).max if pd.isna(r["FRAME_END"]) else int(r["FRAME_END"])
        out[(fidx >= start) & (fidx <= end)] = int(r["PARTICIPANT_ID"])
    return out


def camera_quality(table: Optional[pd.DataFrame], session: str, phase: str, camera: str) -> Optional[dict]:
    """シートだけから、その動画で参加者の骨格がどれだけ取れているかを返します。

    動画の長さは、シートに書かれた最後のフレームまでとします (JSON を読まずに比べるため)。
    """
    rows = _video_rows(table, session, phase, camera)
    # FRAME_END が空欄 (動画の最後まで) の行があると長さが分からないので、記入途中として比べない
    if rows is None or rows["FRAME_END"].isna().any():
        return None
    last = np.nanmax(np.r_[rows["FRAME_START"].to_numpy(float), rows["FRAME_END"].to_numpy(float)])
    ids = _fill_ids(rows, np.arange(int(last) + 1))
    tracked = ids[np.isin(ids, PARTICIPANT_TRACK_IDS)]
    return {
        "camera": camera_key(camera),
        "untracked_ratio": float(np.mean(~np.isin(ids, PARTICIPANT_TRACK_IDS))),
        "switch_count": int(np.sum(np.diff(tracked) != 0)) if len(tracked) > 1 else 0,
        "n_frames": len(ids),
    }


def select_camera(table: Optional[pd.DataFrame], session: str,
                  cameras: tuple[str, ...] = ANALYSIS_CAMERAS) -> Optional[dict]:
    """そのセッションで解析に使うカメラを 1 つ選びます (選び方はモジュールの説明)。

    どのカメラにも記録が無ければ None です (呼び出し側は従来どおりの視点を使います)。
    戻り値は選んだカメラの全フェーズ合計の値に、比べた候補の一覧 ``candidates`` を足したものです。
    """
    if table is None:
        return None
    phases = sorted(table.loc[table["SESSION_ID"] == str(session), "PHASE"].unique())
    per = {c: {ph: camera_quality(table, session, ph, c) for ph in phases} for c in cameras}
    per = {c: {ph: q for ph, q in d.items() if q is not None} for c, d in per.items()}
    per = {c: d for c, d in per.items() if d}
    if not per:
        return None
    common = set.intersection(*(set(d) for d in per.values()))
    quality = []
    for c, d in per.items():
        use = [d[ph] for ph in sorted(common or d)]
        frames = sum(q["n_frames"] for q in use)
        quality.append({
            "camera": c,
            "untracked_ratio": sum(q["untracked_ratio"] * q["n_frames"] for q in use) / max(frames, 1),
            "switch_count": sum(q["switch_count"] for q in use),
            "n_frames": frames,
            "phases": ",".join(sorted(common or d)),
        })
    best = min(quality, key=lambda q: (q["untracked_ratio"], q["switch_count"], cameras.index(q["camera"])))
    return {**best, "candidates": quality}


def is_selected_file(f: dict, files: list[dict], sel: dict) -> bool:
    """その動画 (``session`` / ``phase`` / ``camera`` を持つ辞書) が選んだカメラのものかを返します。

    選んだカメラがそのフェーズに無ければ、もう一方の解析用カメラ (ZED 以外) を使います。
    ヒト (3d_human) と犬 (3d_dog) で同じ動画を選ぶため、判定はここ 1 か所にまとめています。
    """
    same = [g["camera"] for g in files if g["session"] == f["session"] and g["phase"] == f["phase"]]
    return f["camera"] == sel["camera"] if sel["camera"] in same else f["camera"] in ANALYSIS_CAMERAS


def selection_qc(sel: Optional[dict]) -> dict:
    """QC 用の列: 選んだカメラと、その理由になった値です。"""
    if sel is None:
        return {"selected_camera": "", "selected_untracked_ratio": np.nan, "selected_switch_count": np.nan,
                "camera_candidates": ""}
    return {
        "selected_camera": sel["camera"],
        "selected_untracked_ratio": sel["untracked_ratio"],
        "selected_switch_count": sel["switch_count"],
        "camera_candidates": "; ".join(
            f"{q['camera']}: 欠損 {q['untracked_ratio']:.3f}, 入れ替わり {q['switch_count']}" for q in sel["candidates"]
        ),
    }


def frame_indices(frames: list) -> np.ndarray:
    """RTMW3D JSON のフレーム列から ``frame_idx`` を取り出します (無ければ並び順)。"""
    out = np.arange(len(frames), dtype=np.int64)
    for i, fr in enumerate(frames):
        if isinstance(fr, dict) and fr.get("frame_idx") is not None:
            try:
                out[i] = int(fr["frame_idx"])
            except (TypeError, ValueError):
                pass
    return out


def coverage_summary(ids: Optional[np.ndarray]) -> dict[str, float]:
    """QC 用: 参加者を追えたフレームの割合などを返します。"""
    if ids is None or len(ids) == 0:
        return {"participant_annotated": 0, "participant_frame_ratio": np.nan,
                "participant_absent_ratio": np.nan, "participant_tracking_error_ratio": np.nan,
                "participant_unannotated_ratio": np.nan}
    tracked = np.isin(ids, PARTICIPANT_TRACK_IDS)
    return {
        "participant_annotated": 1,
        "participant_frame_ratio": float(tracked.mean()),
        "participant_absent_ratio": float(np.mean(ids == ABSENT)),
        "participant_tracking_error_ratio": float(np.mean(ids == TRACKING_ERROR)),
        "participant_unannotated_ratio": float(np.mean(ids == UNANNOTATED)),
    }
