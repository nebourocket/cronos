#!/usr/bin/env python3
"""人間のデモンストレーション区間（Phase 開始から犬を放す時刻まで）の特徴量を抽出する。

入力: SESSION.xlsx の Sheet1 と各 Phase の annotation.csv。対象は Phase 1 が失敗した
セッションの全 Phase。tier とラベルの組を区別し、対象ファイルにある全組を出力する。
区間は --window (annotation_windows.py: 1-1 は [0, 放す時刻)、1-2 は [0, 放す時刻+15)、
1-3 は [t0, t0+15)) で決め、境界をまたぐ区間は切断する。放す時刻は FSI の中点 (cronos#7)。

POINTING_TO_FOOD は解析対象から除く。duration_fraction は同一 tier・ラベルの
区間の和集合時間を窓の長さで割った割合。
seconds_since_last_interval_end_sec は同一 tier・ラベルの最後の区間終了から窓の終わりまでの秒数。

summary.csv はセッション・Phase・tier・ラベルごとに1行、windows.csv はさらに
窓の開始からの1秒窓ごとに1行。最後の窓は窓の終わりで切る。窓数は区間が窓と
正の長さで重なれば1と数え、長い区間は複数窓に現れる。点イベントは時刻を含む
窓で数える。合計時間は区間の和集合なので、同一ラベルの重複で二重計上しない。
行動なしの回数・時間は0、平均・最長・最終終了からの秒数は欠損。記録漏れの有無は
CSV の形式から判定できない。ラベル空欄の区間は推測せず空欄のまま別組として出力し、
label_present で識別する。
起点ラベルも出力する (1-1 は中点で切るため 0 とは限らない)。
release_onset_sec 列は名前を残し、窓の終わりを入れる。summary.csv の window_start_sec /
window_end_sec が窓。windows.csv では 1 秒窓がこの 2 列を使うため、窓は analysis_window_*_sec。

実行例:
 python scripts/extract_pre_release_annotation_features.py --data-root /mnt/c/cronos_data_edit --output-dir data/others/pre_release_annotation_features --window 1-1
"""
import argparse
import csv
import math
from pathlib import Path

import pandas as pd

from annotation_windows import WINDOW_NAMES, clip_to_window, onset_and_release, window_bounds
from gee_trial_duration_by_search_onset import load_trials


def read_annotations(path: Path):
    """ELAN 出力のヘッダー行を除き、区間と tier・ラベルを読む。"""
    events = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if not row or row[0].startswith("#"):
                continue
            if len(row) < 6 or not row[0]:
                raise ValueError(f"Invalid annotation row: {path}: {row}")
            start, end = float(row[2]), float(row[3])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
                raise ValueError(f"Invalid annotation interval: {path}: {row}")
            events.append((row[0], row[5], start, end))
    return events


def union_duration(intervals):
    """重複区間を統合し、同じ時間を二度数えずに秒数を返す。"""
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return sum(end - start for start, end in merged)


def label_features(events, start, end):
    """半開区間 [start, end) 内の基礎特徴量と、窓の開始からの1秒窓ごとの出現回数を返す。"""
    if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
        raise ValueError("Window must satisfy 0 <= start < end and be finite")
    length = end - start
    clipped = [c for c in (clip_to_window(s, e, start, end) for s, e in events) if c]
    durations = [e - s for s, e in clipped]
    covered = union_duration(clipped)
    count = len(clipped)
    windows = []
    for index in range(math.ceil(length)):
        window_start, window_end = start + index, min(start + index + 1.0, end)
        # 点イベントは窓の左端を含み右端を含まない。区間は正の重なりのみ数える。
        window_count = sum(
            (window_start <= s < window_end) if s == e
            else (s < window_end and e > window_start)
            for s, e in clipped
        )
        windows.append({"window_start_sec": window_start, "window_end_sec": window_end,
                        "overlapping_event_count": window_count})
    summary = {
        "event_count": count,
        "total_duration_sec": covered,
        "mean_duration_sec": sum(durations) / count if count else None,
        "max_duration_sec": max(durations) if count else None,
        "duration_fraction": covered / length,
        "event_rate_per_minute": count * 60 / length,
        "seconds_since_last_interval_end_sec": end - max(e for _, e in clipped) if count else None,
        # 1 秒窓のうち，そのラベルの区間と重なる窓の割合（窓の数で割るので試行の長さに比例しない）
        "overlap_window_fraction": sum(w["overlapping_event_count"] > 0 for w in windows) / len(windows),
    }
    return summary, windows


def extract(data_root: Path, window: str = "1-1"):
    trials = load_trials(data_root)
    sheet = pd.read_excel(data_root / "SESSION.xlsx", sheet_name="Sheet1")
    sheet["phase"] = sheet["FOLDER_PATH"].astype(str).str.extract(r"/(PHASE[123])$")
    paths = sheet.loc[sheet["phase"].notna(), ["SESSION_ID", "phase", "FOLDER_PATH"]]
    trials = trials.merge(paths, left_on=["session", "phase"], right_on=["SESSION_ID", "phase"],
                          validate="one_to_one", how="left")
    if trials["FOLDER_PATH"].isna().to_numpy().any():
        raise ValueError("Missing Phase path")
    records = []
    labels = set()
    for trial in trials.to_dict("records"):
        events = read_annotations(data_root / trial["FOLDER_PATH"] / "annotation.csv")
        labels.update((tier, label) for tier, label, _, _ in events
                      if label != "POINTING_TO_FOOD")
        records.append((trial, events))
    summary_rows, window_rows = [], []
    for trial, events in records:
        onset_start, release_mid = onset_and_release(events)
        start, end = window_bounds(onset_start, release_mid, window)
        for tier, label in sorted(labels):
            selected = [(ev_start, ev_end) for ev_tier, ev_label, ev_start, ev_end in events
                        if (ev_tier, ev_label) == (tier, label)]
            summary, windows = label_features(selected, start, end)
            identity = {"session": trial["session"], "phase": trial["phase"], "dog": trial["dog"],
                        "tier": tier, "label": label, "label_present": bool(label),
                        "release_onset_sec": release_mid}
            summary_rows.append({**identity, "window_start_sec": start, "window_end_sec": end, **summary})
            window_rows.extend({**identity, "analysis_window_start_sec": start,
                                "analysis_window_end_sec": end, **w} for w in windows)
    return pd.DataFrame(summary_rows), pd.DataFrame(window_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", choices=WINDOW_NAMES, default="1-1")
    args = parser.parse_args()
    summary, windows = extract(args.data_root, args.window)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    windows.to_csv(args.output_dir / "windows.csv", index=False)
    print(f"Summary rows: {len(summary)}; window rows: {len(windows)}; "
          f"tier-label pairs: {summary[['tier', 'label']].drop_duplicates().shape[0]}")


if __name__ == "__main__":
    main()
