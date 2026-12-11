#!/usr/bin/env python3
"""試行1で失敗したセッションの探索開始時刻と試行長を GEE で比較する。

実行例:
  python scripts/gee_trial_duration_by_search_onset.py --data-root /mnt/c/cronos_data_edit --output data/others/gee_trial_duration_by_search_onset/result.json

開始時刻は各 Phase の動画先頭から FOOD_SEARCH_INITIATION の始点までの秒数。
試行長には開始時刻より前の時間も含まれるため、両者には機械的な関連が生じうる。
結果は解放後の探索時間や因果関係を直接表さない。
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


def load_trials(data_root: Path) -> pd.DataFrame:
    """Phase 1 が失敗したセッションの各 Phase を、対応するラベルと結合する。"""
    sheet = pd.read_excel(data_root / "SESSION.xlsx", sheet_name="Sheet1")
    sheet = sheet.copy()
    sheet["phase"] = sheet["FOLDER_PATH"].astype(str).str.extract(r"/(PHASE[123])$")
    phases: pd.DataFrame = sheet.loc[sheet["phase"].notna()].copy()
    if phases.duplicated(["SESSION_ID", "phase"]).any():
        raise ValueError("Duplicate session and phase in SESSION.xlsx")
    failed = phases.loc[(phases["phase"] == "PHASE1") & (phases["RESULT"] == 0), "SESSION_ID"]
    selected: pd.DataFrame = phases.loc[phases["SESSION_ID"].isin(failed)].copy()
    if selected.empty:
        raise ValueError("No sessions with a failed Phase 1")
    if any(set(group["phase"]) != {"PHASE1", "PHASE2", "PHASE3"} for _, group in selected.groupby("SESSION_ID")):
        raise ValueError("A selected session is missing a phase")

    rows = []
    for _, trial in selected.iterrows():
        path = data_root / trial["FOLDER_PATH"] / "annotation.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing annotation: {path}")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            events = [row for row in csv.reader(handle) if len(row) >= 7 and row[5] == "FOOD_SEARCH_INITIATION"]
        if len(events) != 1:
            raise ValueError(f"Expected exactly one FOOD_SEARCH_INITIATION: {path}")
        rows.append({
            "session": trial["SESSION_ID"],
            "phase": trial["phase"],
            "dog": trial["DOG_NAME"],
            "duration_sec": float(trial["DURATION_SEC"]),
            "onset_sec": float(events[0][2]),
        })
    trials = pd.DataFrame(rows)
    if trials["dog"].isna().to_numpy().any() or trials["dog"].astype(str).str.strip().eq("").to_numpy().any():
        raise ValueError("Missing dog identifier")
    if not np.isfinite(trials[["duration_sec", "onset_sec"]].to_numpy()).all():
        raise ValueError("Missing or non-finite time")
    if ((trials["onset_sec"] < 0) | (trials["onset_sec"] > trials["duration_sec"])).any():
        raise ValueError("Onset outside the trial")
    return trials


def fit_gee(trials: pd.DataFrame):
    """犬をクラスタとする Gaussian・恒等リンクの GEE を推定する。"""
    # 犬が複数セッションに参加するため、セッションではなく犬を単位にする。
    model = sm.GEE(
        trials["duration_sec"], sm.add_constant(trials[["onset_sec"]]),
        groups=trials["dog"], family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    result = model.fit(cov_type="robust")
    if result is None or not result.converged:
        raise RuntimeError("GEE did not converge")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trials = load_trials(args.data_root)
    result = fit_gee(trials)
    ci = result.conf_int().loc["onset_sec"]
    output = {
        "sessions": int(trials["session"].nunique()),
        "dogs": int(trials["dog"].nunique()),
        "trials": len(trials),
        "phases": trials["phase"].value_counts().sort_index().to_dict(),
        "coefficient": float(result.params["onset_sec"]),
        "standard_error": float(result.bse["onset_sec"]),
        "confidence_interval_95": [float(ci.iloc[0]), float(ci.iloc[1])],
        "p_value": float(result.pvalues["onset_sec"]),
        "working_correlation": float(result.cov_struct.dep_params),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
