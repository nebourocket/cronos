#!/usr/bin/env python3
"""解放前アノテーションで Phase 2・3 の成否を学習・検証する。

Phase 1 失敗を対象とし、犬単位で固定乱数分割する。既定では約 8:1:1 とし、
--previous-split を指定すると既存のテスト犬を固定したまま指定頭数に分け直す。
Phase 2・3 の
テスト犬については成否・特徴量を取り出さず、予測・評価もしない。分割は初回作成後
に再利用し、対象犬が変わった場合は停止する。別データや新しい分割には別の出力先を使う。
summary.csv は全対象から既に生成済みのため、厳密な意味で特徴量抽出前の未開封データ
ではない。学習用の観測ラベルだけから特徴量列を定め、検証のみのラベルは使わない。

特徴量の定義・Experiment 1 での採否は data/feature_catalog.csv を正本とする。特徴量を追加する場合は CSV に登録したうえで、summary.csv の抽出処理も実装する。
7種の基礎特徴量以外（窓の値、Phase、犬、セッション、探索開始時刻）は入力しない。
人のデモ区間は Phase 開始から FOOD_SEARCH_INITIATION の開始まで。duration_fraction は
同一 tier・ラベルの区間の和集合時間 / デモ区間長。seconds_since_last_interval_end_sec は
同じラベルの最後の区間終了から犬の解放までの秒数。
行動が出現しなかった値（出現回数0の列とラベル欠落）はゼロとし、それ以外の欠損は
停止する。訓練の平均・標準偏差で Z 標準化する。学習用で全て同じ値の列は除く。正則化 C=1 と閾値0.5は事前固定し、設定探索はしない。
実行例:
 python scripts/train_pre_release_annotation_logistic.py --session-file /mnt/c/cronos_data_edit/SESSION.xlsx --features data/others/pre_release_annotation_features/summary.csv --output-dir data/others/pre_release_annotation_logistic
 python scripts/train_pre_release_annotation_logistic.py --session-file /mnt/c/cronos_data_edit/SESSION.xlsx --features data/others/pre_release_annotation_features/summary.csv --output-dir data/others/pre_release_annotation_logistic_17_5_3 --train-dogs 17 --validation-dogs 5 --previous-split data/others/pre_release_annotation_logistic/sealed_split.json
"""
import argparse
import csv
import json
import warnings
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import openpyxl
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261211
REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURE_CATALOG_PATH = REPO_ROOT / "data" / "feature_catalog.csv"


def read_feature_catalog(path=FEATURE_CATALOG_PATH):
    """Git管理する特徴量定義を読み、IDの重複と対象外ラベルを検査する。"""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or len({row["feature_id"] for row in rows}) != len(rows):
        raise ValueError("Feature catalog must be nonempty and have unique feature IDs")
    for row in rows:
        if row["label_1"] in {"POINTING_TO_FOOD", "FOOD_SEARCH_INITIATION"} or row["label_2"] in {
                "POINTING_TO_FOOD", "FOOD_SEARCH_INITIATION"}:
            raise ValueError("Boundary and unannotated labels cannot be model inputs")
        for flag in ("exp1_input", "exp2_base_input", "exp2_pair_input", "exp9_input"):
            if row[flag] not in {"0", "1"}:
                raise ValueError(f"Invalid {flag} for {row['feature_id']}")
        if row["feature_group"] not in {"annotation", "cooccurrence"}:
            raise ValueError(f"Invalid feature group for {row['feature_id']}")
        if row["feature_group"] == "cooccurrence" and not (row["tier_2"] and row["label_2"]):
            raise ValueError(f"Pair feature is missing its second label: {row['feature_id']}")
        if row["feature_group"] == "annotation" and row["exp2_pair_input"] == "1":
            raise ValueError(f"Annotation feature cannot be an Experiment 2 pair: {row['feature_id']}")
        if row["feature_group"] == "cooccurrence" and row["exp1_input"] == "1":
            raise ValueError(f"Pair feature cannot be an Experiment 1 input: {row['feature_id']}")
    return rows


FEATURE_CATALOG = read_feature_catalog()
EXPERIMENT_1_FEATURES = [
    ((row["tier_1"], row["label_1"]), row["measure"])
    for row in FEATURE_CATALOG if row["exp1_input"] == "1"
]
EXPERIMENT_2_BASE_FEATURES = [
    (row["tier_1"], row["label_1"], row["measure"])
    for row in FEATURE_CATALOG if row["exp2_base_input"] == "1"
]
EXPERIMENT_2_PAIR_FEATURES = [
    ((row["tier_1"], row["label_1"]), (row["tier_2"], row["label_2"]), row["measure"])
    for row in FEATURE_CATALOG if row["exp2_pair_input"] == "1"
]
FEATURES = list(dict.fromkeys(feature for _, feature in EXPERIMENT_1_FEATURES))


def read_rows(path):
    """ワークシートのセルを返す。成否セルには呼び出し側で必要時のみアクセスする。"""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook["Sheet1"]
    rows = sheet.iter_rows()
    header = {cell.value: index for index, cell in enumerate(next(rows))}
    return workbook, header, rows


def phase1_dog_ids(path):
    """Phase 1 行にいる犬のIDだけを集め、成否列には触れない。"""
    workbook, header, rows = read_rows(path)
    dogs = set()
    try:
        for row in rows:
            folder = str(row[header["FOLDER_PATH"]].value)
            if not folder.endswith("/PHASE1"):
                continue
            dog = row[header["DOG_NAME"]].value
            if not isinstance(dog, str) or not dog.strip():
                raise ValueError("Missing dog identifier")
            dogs.add(dog)
    finally:
        workbook.close()
    return dogs


def eligible_dogs(path, excluded_dogs=()):
    """Phase 1 失敗を条件とする対象犬を返す。除外犬の成否セルは読まない。"""
    workbook, header, rows = read_rows(path)
    dogs = set()
    excluded_dogs = set(excluded_dogs)
    try:
        for row in rows:
            folder = str(row[header["FOLDER_PATH"]].value)
            if not folder.endswith("/PHASE1"):
                continue
            dog = row[header["DOG_NAME"]].value
            if not isinstance(dog, str) or not dog.strip():
                raise ValueError("Missing dog identifier")
            # 既存の Test 犬は Phase 1 成否の読み取りも避けて封印を維持する。
            if dog in excluded_dogs:
                continue
            if row[header["RESULT"]].value == 0:
                dogs.add(dog)
    finally:
        workbook.close()
    return sorted(dogs)


def fixed_split(dogs, path, train_dogs=None, validation_dogs=None, previous_split_path=None):
    """対象犬IDだけから分割し、既存の分割を勝手に上書きしない。"""
    if (train_dogs is None) != (validation_dogs is None):
        raise ValueError("Train and validation dog counts must be given together")
    if previous_split_path is not None and (train_dogs is None or validation_dogs is None):
        raise ValueError("A previous split requires explicit train and validation dog counts")
    if (train_dogs is not None and validation_dogs is not None and
            (train_dogs < 1 or validation_dogs < 1)):
        raise ValueError("Train and validation groups must each contain at least one dog")
    if path.exists():
        split = json.loads(path.read_text(encoding="utf-8"))
        assigned = split["train"] + split["validation"] + split["test"]
        if len(assigned) != len(set(assigned)):
            raise ValueError("Saved split contains duplicate dogs")
        if any(not split[group] for group in ("train", "validation", "test")):
            raise ValueError("Saved split must contain dogs in every group")
        if train_dogs is not None and (len(split["train"]) != train_dogs or
                                       len(split["validation"]) != validation_dogs):
            raise ValueError("Saved split does not match requested group sizes")
        if previous_split_path is not None:
            previous = json.loads(previous_split_path.read_text(encoding="utf-8"))
            previous_dogs = previous["train"] + previous["validation"] + previous["test"]
            if (not previous["test"] or
                    len(previous_dogs) != len(set(previous_dogs)) or
                    set(previous["train"] + previous["validation"]) != set(dogs)):
                raise ValueError("Previous split does not preserve a valid test group")
            if set(split["train"] + split["validation"]) != set(dogs):
                raise ValueError("Saved unsealed groups do not match eligible dogs")
            if set(split["test"]) != set(previous["test"]):
                raise ValueError("Saved split does not preserve the previous test group")
        elif set(split["train"] + split["validation"]) != set(dogs):
            raise ValueError("Saved unsealed groups do not match eligible dogs")
        return split
    if previous_split_path is not None:
        assert train_dogs is not None and validation_dogs is not None
        previous = json.loads(previous_split_path.read_text(encoding="utf-8"))
        previous_dogs = previous["train"] + previous["validation"] + previous["test"]
        unsealed_dogs = previous["train"] + previous["validation"]
        if (len(previous_dogs) != len(set(previous_dogs)) or
                set(unsealed_dogs) != set(dogs)):
            raise ValueError("Previous split does not match eligible dogs")
        if not previous["test"]:
            raise ValueError("Previous split has no sealed test dogs")
        if len(previous_dogs) < 10:
            raise ValueError("At least 10 dogs are required for the requested split")
        if train_dogs + validation_dogs + len(previous["test"]) != len(previous_dogs):
            raise ValueError("Requested sizes must preserve the previous test group")
        # 既存テスト犬はそのまま固定し、残る犬だけを新しい訓練・検証群へ割り当てる。
        shuffled = np.random.default_rng(SEED).permutation(sorted(unsealed_dogs)).tolist()
        split = {"train": shuffled[:train_dogs],
                 "validation": shuffled[train_dogs:train_dogs + validation_dogs],
                 "test": previous["test"]}
    else:
        if len(dogs) < 10:
            raise ValueError("At least 10 dogs are required for the requested split")
        shuffled = np.random.default_rng(SEED).permutation(dogs).tolist()
        n_train = train_dogs if train_dogs is not None else int(len(dogs) * 0.8)
        n_validation = validation_dogs if validation_dogs is not None else int(len(dogs) * 0.1)
        if n_train + n_validation >= len(dogs):
            raise ValueError("Train and validation groups must leave at least one test dog")
        split = {"train": shuffled[:n_train], "validation": shuffled[n_train:n_train+n_validation],
                 "test": shuffled[n_train+n_validation:]}
    path.parent.mkdir(parents=True, exist_ok=True)
    # テスト犬の対応は別ファイルに固定し、画面や結果には表示しない。
    with path.open("x", encoding="utf-8") as handle:
        path.chmod(0o600)
        json.dump(split, handle, ensure_ascii=False, indent=2)
    return split


def outcomes_for_unsealed_dogs(path, permitted):
    workbook, header, rows = read_rows(path)
    failed_sessions = set()
    try:
        for row in rows:
            dog = row[header["DOG_NAME"]].value
            folder = str(row[header["FOLDER_PATH"]].value)
            if dog in permitted and folder.endswith("/PHASE1") and row[header["RESULT"]].value == 0:
                failed_sessions.add(row[header["SESSION_ID"]].value)
    finally:
        workbook.close()
    workbook, header, rows = read_rows(path)
    outcomes = {}
    try:
        for row in rows:
            dog = row[header["DOG_NAME"]].value
            if dog not in permitted:
                continue  # テスト犬の成否セルは参照しない。
            session, folder = row[header["SESSION_ID"]].value, str(row[header["FOLDER_PATH"]].value)
            phase = folder.rsplit("/", 1)[-1]
            if session not in failed_sessions or phase not in ("PHASE2", "PHASE3"):
                continue
            outcome = row[header["RESULT"]].value
            if outcome not in (0, 1):
                raise ValueError("Missing or invalid outcome in training/validation")
            key = (str(session), phase, dog)
            if key in outcomes:
                raise ValueError("Duplicate session and phase")
            outcomes[key] = 1 if outcome == 1 else 0
    finally:
        workbook.close()
    return outcomes


def training_and_validation_features(path, permitted):
    """封印した犬の行は数値に変換せず、試行ごとの辞書を構築する。"""
    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["dog"] not in permitted or row["phase"] not in ("PHASE2", "PHASE3"):
                continue
            key = (row["session"], row["phase"], row["dog"])
            label = (row["tier"], row["label"])
            if not label[1] or label[1] == "POINTING_TO_FOOD":
                continue
            if label in rows.setdefault(key, {}):
                raise ValueError("Duplicate tier and label in a trial")
            # 出現回数0のラベルは、平均・最大などが空欄でもゼロとして扱う。
            # それ以外の空欄は記録漏れの可能性があるため、黙って埋めずに止める。
            event_count = int(row["event_count"])
            values = {}
            for feature in FEATURES:
                if row[feature]:
                    values[feature] = float(row[feature])
                elif event_count == 0:
                    values[feature] = 0.0
                else:
                    raise ValueError("Missing feature for an observed label")
            rows[key][label] = values
    return rows


def make_matrix(rows, outcomes, split, require_two_classes=True):
    """Train内だけで列を選び、教師なしK-meansでは二値ラベル条件を課さない。"""
    if set(rows) != set(outcomes):
        raise ValueError("Feature and outcome trials do not match")
    # ファイルは全犬のラベル語彙を含むため、訓練犬で実際に出現したラベルだけを使う。
    labels = sorted({label for key, data in rows.items() if key[2] in split["train"]
                     for label, values in data.items() if values["event_count"] > 0})
    if not labels:
        raise ValueError("No labels observed in training")
    label_set = set(labels)
    catalog_features = [
        (label, feature) for label, feature in EXPERIMENT_1_FEATURES if label in label_set
    ]
    if not catalog_features:
        raise ValueError("No experiment 1 features are registered in the catalog")
    keys = sorted(rows)
    columns = pd.MultiIndex.from_tuples(catalog_features, names=["tier_label", "feature"])
    # その試行に現れなかったラベルは、出現なしとして全特徴量をゼロにする。
    absent = {feature: 0.0 for feature in FEATURES}
    x = pd.DataFrame([[rows[key].get(label, absent)[feature] for label, feature in catalog_features]
                      for key in keys], index=pd.MultiIndex.from_tuples(keys), columns=columns)
    y = pd.Series([outcomes[key] for key in keys], index=x.index)
    train = x.index.get_level_values(2).isin(split["train"])
    validation = x.index.get_level_values(2).isin(split["validation"])
    # 学習時に値が全欠損または一定なら標準化・識別に寄与しない。
    informative = x.loc[train].nunique(dropna=True) > 1
    x = x.loc[:, informative]
    if (x.shape[1] == 0 or (require_two_classes and y.loc[train].nunique() != 2)
            or not validation.any()):
        raise ValueError("Training needs informative features and nonempty validation; supervised training needs two classes")
    return x.loc[train], y.loc[train], x.loc[validation], y.loc[validation]


def run(session_file, features, output_dir, train_dogs=None, validation_dogs=None, previous_split_path=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    sealed_dogs = []
    if previous_split_path is not None:
        sealed_dogs = json.loads(previous_split_path.read_text(encoding="utf-8"))["test"]
    elif (output_dir / "sealed_split.json").is_file():
        # 保存済み分割で再実行するときも、Test 犬を先に除外してから対象犬を確認する。
        sealed_dogs = json.loads((output_dir / "sealed_split.json").read_text(encoding="utf-8"))["test"]
    if sealed_dogs and not set(sealed_dogs).issubset(phase1_dog_ids(session_file)):
        raise ValueError("A sealed test dog is missing from the session workbook")
    split = fixed_split(eligible_dogs(session_file, sealed_dogs), output_dir / "sealed_split.json",
                        train_dogs, validation_dogs, previous_split_path)
    permitted = set(split["train"] + split["validation"])
    outcomes = outcomes_for_unsealed_dogs(session_file, permitted)
    rows = training_and_validation_features(features, permitted)
    x_train, y_train, x_validation, y_validation = make_matrix(rows, outcomes, split)
    # scikit-learn の入力列名は文字列とし、名前・順序をモデルに保存する。
    names = [f"{tier}|{label}|{feature}" for (tier, label), feature in x_train.columns]
    x_train.columns = names
    x_validation.columns = names
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=1.0, max_iter=5000, random_state=SEED))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x_train, y_train)
    probability = model.predict_proba(x_validation)[:, 1]
    prediction = model.predict(x_validation)
    report = {
        "seed": SEED, "test_evaluated": False, "test_data_used": False,
        "train_dogs": len(split["train"]), "validation_dogs": len(split["validation"]),
        "train_trials": len(y_train), "validation_trials": len(y_validation),
        "train_class_counts": y_train.value_counts().sort_index().to_dict(),
        "validation_class_counts": y_validation.value_counts().sort_index().to_dict(),
        "input_features": len(names), "accuracy": accuracy_score(y_validation, prediction),
        "macro_f1": f1_score(y_validation, prediction, labels=[0, 1], average="macro", zero_division=cast(Any, 0)),
        "confusion_matrix_rows_true_columns_pred_0_1": confusion_matrix(y_validation, prediction, labels=[0, 1]).tolist(),
        "roc_auc": roc_auc_score(y_validation, probability) if y_validation.nunique() == 2 else None,
    }
    joblib.dump(model, output_dir / "model.joblib")
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (output_dir / "validation.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-dogs", type=int)
    parser.add_argument("--validation-dogs", type=int)
    parser.add_argument("--previous-split", type=Path,
                        help="新規分割時に維持する既存テスト犬を含む分割 JSON")
    args = parser.parse_args()
    run(args.session_file, args.features, args.output_dir, args.train_dogs,
        args.validation_dogs, args.previous_split)


if __name__ == "__main__":
    main()
