#!/usr/bin/env python3
"""試行全体（Phase の先頭から DURATION_SEC まで）のアノテーションから基礎特徴量を抽出する。

RQ1（音声と映像の目視アノテーションだけから試行の成否を判定できるか）のための入力。
デモンストレーション区間だけを使う extract_pre_release_annotation_features.py と同じ
計算を、区間の終わりを犬を放す時刻ではなく試行の長さ（SESSION.xlsx の DURATION_SEC）に
変えて行う。対象のセッション・Phase、POINTING_TO_FOOD の除外、出力の列は同じである。
犬を放す時刻は区間の終わりを決めるためだけに使い、特徴量には含めない。

出力は summary.csv の1種類で、列は既存の summary.csv と同じである。windows.csv は作らない。

実行例:
 python scripts/extract_annotation_whole_trial_features.py --data-root /mnt/c/cronos_data_edit --output-dir data/others/annotation_whole_trial_features
"""
import argparse
from pathlib import Path

import pandas as pd

from extract_pre_release_annotation_features import label_features, read_annotations
from gee_trial_duration_by_search_onset import load_trials


def extract(data_root: Path) -> pd.DataFrame:
    """試行全体の要約を、区間の終わりを DURATION_SEC にして作る。"""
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
        labels.update((tier, label) for tier, label, _, _ in events if label != "POINTING_TO_FOOD")
        records.append((trial, events))
    rows = []
    for trial, events in records:
        duration = float(trial["duration_sec"])
        for tier, label in sorted(labels):
            selected = [(start, end) for t, l, start, end in events if (t, l) == (tier, label)]
            summary, _ = label_features(selected, 0.0, duration)
            identity = {"session": trial["session"], "phase": trial["phase"], "dog": trial["dog"],
                        "tier": tier, "label": label, "label_present": bool(label),
                        "release_onset_sec": trial["onset_sec"], "trial_end_sec": duration}
            rows.append({**identity, **summary})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = extract(args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    print(f"Summary rows: {len(summary)}; tier-label pairs: {summary[['tier', 'label']].drop_duplicates().shape[0]}")


if __name__ == "__main__":
    main()
