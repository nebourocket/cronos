#!/usr/bin/env python3
"""Phase 開始から探索開始までの秒数と成否を GEE ロジスティック回帰で比べる。

実行例:
  python scripts/gee_success_by_search_onset.py --data-root /mnt/c/cronos_data_edit --output data/others/gee_success_by_search_onset/result.json

試行1が失敗したセッションの全 Phase を対象とする。Phase 1 の成否は選定条件により
全て失敗なので、結果は選定対象に限定した記述であり、因果関係を示さない。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from gee_trial_duration_by_search_onset import load_trials


def load_outcomes(data_root: Path) -> pd.DataFrame:
    """既存の入力検査を再利用し、同一セッション・Phase の成否を結合する。"""
    trials = load_trials(data_root)
    sheet = pd.read_excel(data_root / "SESSION.xlsx", sheet_name="Sheet1")
    sheet["phase"] = sheet["FOLDER_PATH"].astype(str).str.extract(r"/(PHASE[123])$")
    outcomes = sheet.loc[sheet["phase"].notna(), ["SESSION_ID", "phase", "RESULT"]]
    trials = trials.merge(outcomes, left_on=["session", "phase"], right_on=["SESSION_ID", "phase"],
                          how="left", validate="one_to_one")
    if not trials["RESULT"].isin([0, 1]).to_numpy().all():
        raise ValueError("Missing or invalid RESULT (expected 0 or 1)")
    return trials


def fit_gee(trials: pd.DataFrame):
    """犬単位の交換可能相関とロバスト標準誤差を使って推定する。"""
    if trials["RESULT"].nunique() != 2:
        raise ValueError("Both success and failure outcomes are required")
    model = sm.GEE(trials["RESULT"].astype(float), sm.add_constant(trials[["onset_sec"]]),
                   groups=trials["dog"], family=sm.families.Binomial(),
                   cov_struct=sm.cov_struct.Exchangeable())
    result = model.fit(cov_type="robust")
    if result is None or not result.converged:
        raise RuntimeError("GEE did not converge")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trials = load_outcomes(args.data_root)
    result = fit_gee(trials)
    beta = float(result.params["onset_sec"])
    ci = result.conf_int().loc["onset_sec"].to_numpy(dtype=float)
    summary = {
        "sessions": int(trials["session"].nunique()),
        "dogs": int(trials["dog"].nunique()),
        "trials": len(trials),
        "phase_outcomes": pd.crosstab(trials["phase"], trials["RESULT"]).rename(columns={0: "failure", 1: "success"}).to_dict(orient="index"),
        "coefficient_per_second": beta,
        "standard_error": float(result.bse["onset_sec"]),
        "confidence_interval_95": ci.tolist(),
        "odds_ratio_per_second": float(np.exp(beta)),
        "odds_ratio_ci_95": np.exp(ci).tolist(),
        "p_value": float(result.pvalues["onset_sec"]),
        "working_correlation": float(result.cov_struct.dep_params),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
