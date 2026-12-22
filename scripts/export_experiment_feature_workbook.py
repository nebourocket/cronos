#!/usr/bin/env python3
"""実験 1〜9 の採用特徴量値と Train 内検定結果を9シートの Excel に出力する。

各行は「試行 × 採用特徴量 × 解析窓 × 入力セット」。特徴量値は Train と
Validation のみ、検定統計量は Train のみを収録し、Test 犬の成否・特徴量・IDには
アクセスしない。Experiment 2 は基礎特徴量のみと基礎+同時発生特徴量を別入力セットにする。

実行例:
  python scripts/export_experiment_feature_workbook.py \\
    --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \\
    --data-root /mnt/c/cronos_data_edit \\
    --split-file data/others/pre_release_annotation_logistic_17_5_3/sealed_split.json \\
    --precomputed-root data/others \\
    --output reports/experiment_feature_values.xlsx
"""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.table import Table, TableStyleInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

WINDOWS = ("1-1", "1-2", "1-3")
WINDOW_SUFFIX = {"1-1": "11", "1-2": "12", "1-3": "13"}
STATUS_HEADERS = (
    "window", "status", "trial_count", "selected_features", "tested_features", "note",
)
VALUE_HEADERS = (
    "feature_id", "feature_group", "tier_1_ja", "label_1_ja", "tier_2_ja",
    "label_2_ja", "feature_name", "measure", "measure_ja", "unit", "window",
    "input_set", "session", "phase", "dog", "split", "outcome", "feature_value", "n_success_train",
    "n_failure_train", "median_success_train", "median_failure_train", "U", "p",
    "q_bh",
)
WINDOW_NOTES = {
    "1-1": "Phase開始から犬を放すまで",
    "1-2": "犬を放した直後の解析窓",
    "1-3": "犬を放した後の解析窓",
}


def catalog_feature_key(row):
    """特徴量カタログ行を検定・行列列で共用する識別子にする。"""
    kind = "同時発生" if row["tier_2"] else "基礎"
    label_a = f'{row["tier_1"]}|{row["label_1"]}'
    label_b = f'{row["tier_2"]}|{row["label_2"]}' if row["tier_2"] else ""
    return kind, label_a, label_b, row["measure"]


def matrix_feature_key(column):
    """学習行列の列を特徴量カタログのキーへ変換する。"""
    kind, labels, measure = column
    if kind == "pair":
        (tier_a, label_a), (tier_b, label_b) = labels
        return "同時発生", f"{tier_a}|{label_a}", f"{tier_b}|{label_b}", measure
    tier, label = labels
    return "基礎", f"{tier}|{label}", "", measure


def experiment1_feature_key(column):
    (tier, label), measure = column
    return "基礎", f"{tier}|{label}", "", measure


def result_feature_key(row):
    return row["kind"], row["label_a"], row["label_b"], row["measure"]


def test_result_lookup(results, experiment):
    """検定表から特徴量ごとの一意な結果を作り、不整合や重複を拒否する。"""
    lookup = {}
    subset = results.loc[results["experiment"] == experiment]
    for record in subset.to_dict("records"):
        key = result_feature_key(record)
        if key in lookup:
            raise ValueError(f"Duplicate test result for Experiment {experiment}: {key}")
        for name in ("p", "q_bh"):
            value = record[name]
            if pd.isna(value) or not math.isfinite(float(value)):
                raise ValueError(f"Invalid {name} for Experiment {experiment}: {key}")
        lookup[key] = record
    return lookup


def _safe_excel_value(value):
    """外部由来の文字列がセル数式として解釈されないようにする。"""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def _dog_ids(index):
    """名前付き・無名のいずれの試行MultiIndexからも犬IDを得る。"""
    if "dog" in index.names:
        return index.get_level_values("dog")
    if isinstance(index, pd.MultiIndex) and index.nlevels == 3:
        return index.get_level_values(2)
    raise ValueError("Feature matrix index must identify session, phase, and dog")


def write_workbook(path, status_rows, value_rows):
    """入力データを実験別シートに書き、読み戻し可能なテーブルを作る。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    workbook.remove(workbook.active)

    statuses_by_experiment = {experiment: [] for experiment in range(1, 10)}
    values_by_experiment = {experiment: [] for experiment in range(1, 10)}
    for row in status_rows:
        experiment = row["experiment"]
        if experiment not in statuses_by_experiment:
            raise ValueError(f"Unexpected experiment in status rows: {experiment}")
        statuses_by_experiment[experiment].append(row)
    for row in value_rows:
        experiment = row["experiment"]
        if experiment not in values_by_experiment:
            raise ValueError(f"Unexpected experiment in value rows: {experiment}")
        values_by_experiment[experiment].append(row)

    for experiment in range(1, 10):
        sheet = workbook.create_sheet(f"実験{experiment}")
        sheet["A1"] = f"実験{experiment}：採用特徴量の試行値とTrain内検定結果"
        sheet["A2"] = (
            "特徴量値はTrain+Validation、検定はTrainのみ。Test犬の成否・特徴量は含めない。"
            " q_bhは実験・窓ごとのBenjamini–Hochberg補正値。"
        )
        if experiment == 2:
            sheet["A3"] = "入力セット「基礎のみ」と「基礎+同時発生」を分けて収録。検定結果はE2の全採用列に対する同一の結果。"

        sheet["A4"] = "ウィンドウ別の収録状況"
        for column, header in enumerate(STATUS_HEADERS, start=1):
            sheet.cell(row=5, column=column, value=header)
        for row_number, record in enumerate(statuses_by_experiment[experiment], start=6):
            for column, header in enumerate(STATUS_HEADERS, start=1):
                value = record.get(header, "")
                sheet.cell(row=row_number, column=column, value=_safe_excel_value(value))

        value_header_row = 11
        sheet.cell(row=value_header_row, column=1, value="試行単位の特徴量")
        table_header_row = value_header_row + 1
        for column, header in enumerate(VALUE_HEADERS, start=1):
            sheet.cell(row=table_header_row, column=column, value=header)
        records = values_by_experiment[experiment]
        for row_number, record in enumerate(records, start=table_header_row + 1):
            for column, header in enumerate(VALUE_HEADERS, start=1):
                sheet.cell(
                    row=row_number, column=column,
                    value=_safe_excel_value(record.get(header, "")),
                )
        if records:
            table = Table(
                displayName=f"Experiment{experiment}Values",
                ref=f"A{table_header_row}:Y{table_header_row + len(records)}",
            )
            table.tableStyleInfo = TableStyleInfo(
                name="TableStyleMedium2", showFirstColumn=False,
                showLastColumn=False, showRowStripes=True, showColumnStripes=False,
            )
            sheet.add_table(table)
        sheet.freeze_panes = f"A{table_header_row + 1}"
        widths = {
            "A": 40, "B": 16, "C": 23, "D": 23, "E": 23, "F": 23, "G": 55,
            "H": 32, "I": 24, "J": 22, "K": 12, "L": 25, "M": 18, "N": 12,
            "O": 14, "P": 16, "Q": 12, "R": 18, "S": 18, "T": 18, "U": 22,
            "V": 22, "W": 14, "X": 16, "Y": 16,
        }
        for column, width in widths.items():
            sheet.column_dimensions[column].width = width
        for row in sheet.iter_rows(min_row=table_header_row + 1,
                                   max_row=table_header_row + len(records)):
            for cell in row:
                if cell.column == 24 or cell.column == 25:
                    cell.number_format = "0.000000E+00"
                elif cell.column in (18, 21, 22, 23):
                    cell.number_format = "0.000000"

    workbook.save(path)
    workbook.close()

    # 保存後に再度開き、9シートと値テーブルの読込可能性を確認する。
    check = load_workbook(path, read_only=True, data_only=False)
    try:
        expected_sheets = [f"実験{number}" for number in range(1, 10)]
        if check.sheetnames != expected_sheets:
            raise ValueError(f"Unexpected workbook sheets: {check.sheetnames}")
        for sheet in check.worksheets:
            if sheet["A1"].value is None or sheet["A12"].value != VALUE_HEADERS[0]:
                raise ValueError(f"Workbook sheet is missing its title or value headers: {sheet.title}")
    finally:
        check.close()


def _value_rows(experiment, window, input_set, x_train, y_train,
                x_validation, y_validation, columns, catalog_by_key, tests,
                key_for_column=matrix_feature_key):
    selected_keys = [key_for_column(column) for column in columns]
    for key in selected_keys:
        if key not in catalog_by_key:
            raise ValueError(f"Selected input feature is missing from catalog: {key}")
        if key not in tests:
            raise ValueError(f"Selected input feature has no Train test result: E{experiment} {window} {key}")

    test_classes = y_train.value_counts()
    n_success = int(test_classes.get(1, 0))
    n_failure = int(test_classes.get(0, 0))
    combined_x = pd.concat([x_train.loc[:, columns], x_validation.loc[:, columns]])
    combined_y = pd.concat([y_train, y_validation])
    train_dogs = set(_dog_ids(x_train.index))
    validation_dogs = set(_dog_ids(x_validation.index))
    if train_dogs & validation_dogs:
        raise ValueError("Train and Validation dogs overlap")

    output = []
    for index, values in combined_x.iterrows():
        session, phase, dog = index
        split = "Train" if dog in train_dogs else "Validation"
        if dog not in train_dogs | validation_dogs:
            raise ValueError(f"Unapproved dog in feature matrix: {dog}")
        outcome = int(combined_y.loc[index])
        for column, feature_key in zip(columns, selected_keys):
            catalog = catalog_by_key[feature_key]
            test = tests[feature_key]
            label1 = catalog["label_1_ja"]
            label2 = catalog["label_2_ja"]
            feature_name = (
                f'{catalog["tier_1_ja"]}: {label1} × {catalog["tier_2_ja"]}: {label2}'
                if label2 else f'{catalog["tier_1_ja"]}: {label1}'
            )
            output.append({
                "experiment": experiment,
                "feature_id": catalog["feature_id"],
                "feature_group": catalog["feature_group"],
                "tier_1_ja": catalog["tier_1_ja"],
                "label_1_ja": label1,
                "tier_2_ja": catalog["tier_2_ja"],
                "label_2_ja": label2,
                "feature_name": f"{feature_name}: {catalog['measure_ja']}",
                "measure": catalog["measure"],
                "measure_ja": catalog["measure_ja"],
                "unit": catalog["unit"],
                "window": window,
                "input_set": input_set,
                "session": str(session),
                "phase": str(phase),
                "dog": str(dog),
                "split": split,
                "outcome": outcome,
                "feature_value": float(values[column]),
                "n_success_train": n_success,
                "n_failure_train": n_failure,
                "median_success_train": float(test["median_success"]),
                "median_failure_train": float(test["median_failure"]),
                "U": float(test["U"]),
                "p": float(test["p"]),
                "q_bh": float(test["q_bh"]),
            })
    return output


def _catalog_maps():
    from train_pre_release_annotation_logistic import FEATURE_CATALOG

    catalog_by_key = {}
    for row in FEATURE_CATALOG:
        key = catalog_feature_key(row)
        if key in catalog_by_key:
            raise ValueError(f"Duplicate feature catalog key: {key}")
        catalog_by_key[key] = row
    return catalog_by_key


def _load_e1_matrices(session_file, split, precomputed_root, window):
    import mannwhitney_all_experiments as mw
    import train_pre_release_annotation_logistic as e1

    suffix = WINDOW_SUFFIX[window]
    summary_path = precomputed_root / f"pre_release_annotation_features_{suffix}" / "summary.csv"
    test_path = precomputed_root / f"pre_release_input_mannwhitney_{suffix}" / "mannwhitney_train.csv"
    if not summary_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(f"Missing Experiment 1 inputs for window {window}")
    train_dogs, validation_dogs = set(split["train"]), set(split["validation"])
    permitted = train_dogs | validation_dogs
    outcomes = e1.outcomes_for_unsealed_dogs(session_file, permitted)
    rows = e1.training_and_validation_features(summary_path, permitted)
    x_train, y_train, x_validation, y_validation = e1.make_matrix(rows, outcomes, split)
    tests = mw.experiment1_columns(test_path)
    lookup = test_result_lookup(tests, 1)
    columns = list(x_train.columns)
    values = _value_rows(
        1, window, "実験1", x_train, y_train, x_validation, y_validation,
        columns, _catalog_maps(), lookup, experiment1_feature_key,
    )
    return len(x_train) + len(x_validation), len(columns), len(lookup), values


def _load_e2_e9_matrices(session_file, data_root, split, window):
    import mannwhitney_all_experiments as mw
    import train_annotation_demo_cooccurrence_logistic as e2
    import train_annotation_demo_experiments_3_8 as e38

    train_dogs, validation_dogs = set(split["train"]), set(split["validation"])
    permitted = train_dogs | validation_dogs
    outcomes = e2.outcomes_for_unsealed_dogs(session_file, permitted)
    if {key[2] for key in outcomes} != permitted:
        raise ValueError("Outcome dogs do not match the fixed Train/Validation split")
    paths = e2.annotation_paths(session_file, data_root, permitted, set(outcomes))

    x_train_2, y_train_2, x_validation_2, y_validation_2, _ = e2.feature_matrix(
        paths, outcomes, train_dogs, validation_dogs, window,
    )
    informative_2 = x_train_2.nunique(dropna=False) > 1
    all_columns_2 = list(x_train_2.columns[informative_2])
    base_columns = [column for column in all_columns_2 if column[0] == "base"]
    feature_sets = {
        "基礎のみ": base_columns,
        "基礎+同時発生": all_columns_2,
    }

    matrices_3_9 = e38.feature_matrix(paths, outcomes, train_dogs, validation_dogs, window)
    test_tables = [mw.test_columns(2, x_train_2, y_train_2)]
    for experiment, (x_train, y_train, _, _, _, _) in matrices_3_9.items():
        test_tables.append(mw.test_columns(experiment, x_train, y_train))
    nonempty_test_tables = [table for table in test_tables if not table.empty]
    results = (
        pd.concat(nonempty_test_tables, ignore_index=True)
        if nonempty_test_tables else pd.DataFrame(columns=mw.COLUMNS)
    )
    catalog_by_key = _catalog_maps()
    values_by_experiment = {number: [] for number in range(2, 10)}
    status_by_experiment = {}
    for input_set, columns in feature_sets.items():
        tests = test_result_lookup(results, 2)
        value_rows = _value_rows(
            2, window, input_set, x_train_2, y_train_2, x_validation_2,
            y_validation_2, columns, catalog_by_key, tests,
        )
        values_by_experiment[2].extend(value_rows)
        status_by_experiment.setdefault(2, {
            "trial_count": len(x_train_2) + len(x_validation_2),
            "selected_features": [],
            "tested_features": len(tests),
        })
        status_by_experiment[2]["selected_features"].append(f"{input_set}: {len(columns)}")

    for experiment, (x_train, y_train, x_validation, y_validation, columns, _) in matrices_3_9.items():
        informative = x_train.nunique(dropna=False) > 1
        selected_columns = list(x_train.columns[informative])
        tests = test_result_lookup(results, experiment)
        values_by_experiment[experiment] = _value_rows(
            experiment, window, f"実験{experiment}", x_train, y_train,
            x_validation, y_validation, selected_columns, catalog_by_key, tests,
        )
        status_by_experiment[experiment] = {
            "trial_count": len(x_train) + len(x_validation),
            "selected_features": [f"実験{experiment}: {len(selected_columns)}"],
            "tested_features": len(tests),
        }
    for experiment in range(2, 10):
        status_by_experiment.setdefault(experiment, {
            "trial_count": 0, "selected_features": [f"実験{experiment}: 0"],
            "tested_features": 0,
        })
    return values_by_experiment, status_by_experiment


def build_workbook_data(session_file, data_root, split_file, precomputed_root):
    """3窓の既存行列と検定を使い、ブックの状態行・試行値行を構築する。"""
    import train_annotation_demo_cooccurrence_logistic as e2

    split = e2.load_split(split_file)
    if set(split["train"]) & set(split["validation"]) or set(split["test"]) & (
            set(split["train"]) | set(split["validation"])):
        raise ValueError("Fixed split groups must be disjoint")
    status_rows = []
    value_rows = []
    for window in WINDOWS:
        trial_count_1, selected_1, tested_1, values_1 = _load_e1_matrices(
            session_file, split, precomputed_root, window,
        )
        value_rows.extend(values_1)
        status_rows.append({
            "experiment": 1, "window": window, "status": "evaluated" if selected_1 else "not_evaluable",
            "trial_count": trial_count_1, "selected_features": str(selected_1),
            "tested_features": tested_1, "note": WINDOW_NOTES[window],
        })
        values, statuses = _load_e2_e9_matrices(
            session_file, data_root, split, window,
        )
        for experiment, records in values.items():
            value_rows.extend(records)
            status = statuses[experiment]
            feature_count = sum(int(item.rsplit(": ", 1)[1]) for item in status["selected_features"])
            status_rows.append({
                "experiment": experiment,
                "window": window,
                "status": "evaluated" if feature_count else "not_evaluable",
                "trial_count": status["trial_count"],
                "selected_features": "; ".join(status["selected_features"]),
                "tested_features": status["tested_features"],
                "note": WINDOW_NOTES[window] + (
                    "; Trainで変動する特徴量なし" if not feature_count else ""
                ),
            })
    if any(row["dog"] in set(split["test"]) for row in value_rows):
        raise ValueError("Test dog data were included in workbook values")
    return status_rows, value_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--precomputed-root", type=Path, required=True,
                        help="summary.csv と実験1のMann–Whitney CSVを含む data/others")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "reports" / "experiment_feature_values.xlsx")
    args = parser.parse_args()

    status_rows, value_rows = build_workbook_data(
        args.session_file, args.data_root, args.split_file, args.precomputed_root,
    )
    write_workbook(args.output, status_rows, value_rows)
    print(
        f"Workbook: {args.output} | sheets=9 | status_rows={len(status_rows)} "
        f"| value_rows={len(value_rows)}"
    )


if __name__ == "__main__":
    main()
