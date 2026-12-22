#!/usr/bin/env python3
"""アノテーション由来の特徴量を使う Experiment 3–9 を学習・検証する。

入力は対象試行の annotation.csv のみ。SESSION.xlsx は Phase 1 失敗セッションの特定と
成否・試行IDの解決に限る。固定犬分割は17/5/3で、Testの犬の結果・注釈パス・注釈内容は
解決も読み込みもしない。Trainのみで列を選び、標準化・PCA・モデル適合を行う。
TrainだけのGroupKFold=5学習曲線を出し、K-meansは成否を使わずSilhouetteだけを記録する。
E3/E4はcue終了からresponse開始まで0–5秒を対象にし、cue順の最初の未使用responseを
一対一対応する。E5は発話イベントを分母にした時間的パターンで、因果的中断を意味しない。
E6はE2の13対を両方向に数え、同じresponseが複数cueに数えられる。E7のエントロピーは
7ラベルのイベント数比率をlog(7)で正規化する。E8は窓の終わり直前5/10/15秒を窓の開始で切り詰め、
各区間を観測窓にclipし、率・割合を実際の観測窓長で正規化する。

再実行例:
 conda run -n gpu python scripts/train_annotation_demo_experiments_3_8.py \\
   --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \\
   --data-root /mnt/c/cronos_data_edit \\
   --split-file /home/lonebula/dev/cronos/data/others/pre_release_annotation_logistic_17_5_3/sealed_split.json \\
   --output-dir /home/lonebula/dev/cronos/data/others/annotation_experiments_3_9_20261222 \
   --window 1-1

--window は特徴量を取る区間 (annotation_windows.py: 1-1, 1-2, 1-3)。
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn  # pyright: ignore[reportMissingImports]
from annotation_windows import WINDOW_NAMES, onset_and_release, window_bounds
from compare_pre_release_classifiers import metrics, models
from pre_release_model_states import (classifier_state, kmeans_state,
                                      model_hyperparameters)
from sklearn.cluster import KMeans  # pyright: ignore[reportMissingImports]
from sklearn.exceptions import ConvergenceWarning  # type: ignore
from sklearn.pipeline import make_pipeline  # type: ignore
from sklearn.preprocessing import StandardScaler  # type: ignore
from train_annotation_demo_cooccurrence_logistic import (
    EXCLUDED_LABELS, SEED, annotation_paths, grouped_learning_curve,
    load_split, read_events, silhouette_or_none,
    trial_features as cooccurrence_trial_features, union_duration)
from train_pre_release_annotation_logistic import (FEATURE_CATALOG,
                                                   outcomes_for_unsealed_dogs)

SPEECH = ("HUMAN_VOCALIZATION", "SPEAKING_TO_DOG")
GAZE = ("DOG_GAZE", "LOOKING_AT_PARTICIPANT")
GAZE_FOOD = ("DOG_GAZE", "LOOKING_AT_PARTICIPANT_WITH_FOOD")
PRESENT = ("HUMAN_DOG_INTERACTION", "PRESENTING_FOOD")
TARGETED = SPEECH
OTHER_SPEECH = ("HUMAN_VOCALIZATION", "SPEAKING_OTHER")
LABELS = [
    ("DOG_BODY_CONTACT", "NOSE_TO_GROUND"), GAZE, GAZE_FOOD, PRESENT,
    ("HUMAN_VOCALIZATION", "LAUGHING"), OTHER_SPEECH, SPEECH,
]
E2_PAIRS = list(dict.fromkeys(
    ((row["tier_1"], row["label_1"]), (row["tier_2"], row["label_2"]))
    for row in FEATURE_CATALOG if row["exp2_pair_input"] == "1"))
RESPONSE_PAIRS = [(SPEECH, GAZE), (SPEECH, GAZE_FOOD), (PRESENT, GAZE_FOOD)]
WINDOWS = (5, 10, 15)


def _intervals(events, window_start=0.0, window_end=None):
    """注釈を指定窓へ切り詰め、点イベントと正の長さの区間を保持する。"""
    grouped = {}
    for tier, label, start, end in events:
        if label in EXCLUDED_LABELS or (tier, label) not in LABELS:
            continue
        if window_end is not None and (
                start >= window_end or end < window_start or
                (start < end == window_start)):
            continue
        clipped_start = max(start, window_start)
        clipped_end = end if window_end is None else min(end, window_end)
        if clipped_end < clipped_start:
            continue
        grouped.setdefault((tier, label), []).append((clipped_start, clipped_end))
    return grouped


def _matched_lags(cues, responses, max_lag=5.0):
    """各cueを時系列順に処理し、0–5秒後の最初の未使用responseを一対一対応する。"""
    unused = set(range(len(responses)))
    lags = []
    for _, cue_end in sorted(cues):
        candidates = [(start - cue_end, index) for index, (start, _) in enumerate(responses)
                      if index in unused and 0 <= start - cue_end <= max_lag]
        if candidates:
            lag, index = min(candidates, key=lambda item: (item[0], item[1]))
            unused.remove(index)
            lags.append(float(lag))
    return lags


def _pair_cooccurrence(left_intervals, right_intervals, duration):
    """E2の重なり有無・重なり時間割合を算出する。"""
    overlap_intervals, point_overlap = [], False
    for a0, a1 in left_intervals:
        for b0, b1 in right_intervals:
            start, end = max(a0, b0), min(a1, b1)
            if start < end:
                overlap_intervals.append((start, end))
            elif start == end:
                point_overlap |= ((a0 == a1 and b0 <= a0 < b1) or
                                  (b0 == b1 and a0 <= b0 < a1) or
                                  (a0 == a1 and b0 == b1 and a0 == b0))
    overlap = union_duration(overlap_intervals)
    return float(overlap > 0 or point_overlap), overlap / duration if duration > 0 else 0.0


def experiment_features(events, window="1-1"):
    """E3–E7の特徴量を、指定した窓 (annotation_windows.py) の区間だけから算出する。"""
    window_start, window_end = window_bounds(*onset_and_release(events), window)
    length = window_end - window_start
    grouped = _intervals(events, window_start, window_end)
    values = {}
    def put(experiment, key, value):
        values[f"E{experiment}|{key}"] = float(value)

    for cue, response in RESPONSE_PAIRS:
        lags = _matched_lags(grouped.get(cue, []), grouped.get(response, []))
        cue_count = len(grouped.get(cue, []))
        pair_id = f"pair|{cue[0]}|{cue[1]}|{response[0]}|{response[1]}|"
        values[f"E3|{pair_id}response_count"] = float(len(lags))
        values[f"E3|{pair_id}response_fraction"] = float(len(lags) / cue_count if cue_count else 0)
        values[f"E4|{pair_id}latency_median_sec"] = float(np.median(lags) if lags else 0)
        values[f"E4|{pair_id}latency_iqr_sec"] = float(np.percentile(lags, 75) - np.percentile(lags, 25) if lags else 0)
        values[f"E4|{pair_id}match_present"] = float(bool(lags))

    speech_events = grouped.get(SPEECH, [])
    gaze_events = grouped.get(GAZE, [])
    with_gaze = sum(any(s0 <= g0 <= s1 for g0, _ in gaze_events) for s0, s1 in speech_events)
    ending_after = sum(any(s0 <= g0 <= s1 and 0 <= s1 - g0 <= 1.0
                           for g0, _ in gaze_events)
                       for s0, s1 in speech_events)
    values["E5|annotation|HUMAN_VOCALIZATION|SPEAKING_TO_DOG|speech_with_gaze_onset_fraction"] = float(with_gaze / len(speech_events) if speech_events else 0)
    values["E5|annotation|HUMAN_VOCALIZATION|SPEAKING_TO_DOG|speech_ending_within_1s_after_gaze_onset_fraction"] = float(ending_after / len(speech_events) if speech_events else 0)

    for left, right in E2_PAIRS:
        for first, second in ((left, right), (right, left)):
            count = sum(1 for _, a_end in grouped.get(first, [])
                        for b_start, _ in grouped.get(second, [])
                        if 0 <= b_start - a_end <= 5.0)
            key = f"pair|{first[0]}|{first[1]}|{second[0]}|{second[1]}|count_per_minute"
            values[f"E6|{key}"] = float(count * 60 / length)

    def fraction(label):
        intervals = grouped.get(label, [])
        return union_duration(intervals) / length
    values["E7|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|dog_gaze_food_minus_without_food_duration_fraction"] = float(fraction(GAZE_FOOD) - fraction(GAZE))
    values["E7|annotation|HUMAN_VOCALIZATION|SPEAKING_TO_DOG|targeted_minus_other_speech_duration_fraction"] = float(fraction(TARGETED) - fraction(OTHER_SPEECH))
    counts = np.asarray([len(grouped.get(label, [])) for label in LABELS], dtype=float)
    if counts.sum() == 0:
        entropy = 0.0
    else:
        proportions = counts[counts > 0] / counts.sum()
        entropy = float(-np.sum(proportions * np.log(proportions)) / np.log(len(LABELS)))
    values["E7|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|normalized_event_count_entropy_7_labels"] = float(entropy)
    # エントロピー 0 は「イベントなし」と「1 ラベルだけ」の両方に出るため，区別用の指標を別に持つ
    values["E7|annotation|DOG_GAZE|LOOKING_AT_PARTICIPANT|no_event_indicator_7_labels"] = float(counts.sum() == 0)
    return values, (window_start, window_end), grouped


def window_features(events, window_bounds_sec):
    """E8で窓の終わり直前5/10/15秒のE2共起特徴量を実観測窓長で正規化する。"""
    window_start, cutoff = window_bounds_sec
    result = {}
    for seconds in WINDOWS:
        start = max(window_start, cutoff - seconds)
        observed_length = cutoff - start
        grouped = _intervals(events, start, cutoff)
        for label in LABELS:
            intervals = grouped.get(label, [])
            count = len(intervals)
            duration = union_duration(intervals)
            for measure, value in (("event_count", count), ("total_duration_sec", duration),
                                   ("duration_fraction", duration / observed_length),
                                   ("event_rate_per_minute", count * 60 / observed_length)):
                key = f"annotation|{label[0]}|{label[1]}|{seconds}s_{measure}"
                result[f"E8|{key}"] = float(value)
        for left, right in E2_PAIRS:
            present, fraction = _pair_cooccurrence(
                grouped.get(left, []), grouped.get(right, []), observed_length)
            for measure, value in (("concurrent_present", present), ("overlap_fraction", fraction)):
                key = f"pair|{left[0]}|{left[1]}|{right[0]}|{right[1]}|{seconds}s_{measure}"
                result[f"E8|{key}"] = float(value)
    return result


def _conditional_transition_rate(cue_intervals, response_intervals, max_lag=5.0):
    """cue終了後0–5秒以内に始まるresponseとの順序対数 ÷ cue区間数。

    cueがない試行は0。同じresponseが複数cueに対応すると1を超え得る。
    """
    if not cue_intervals:
        return 0.0
    pair_count = sum(
        1 for _, cue_end in cue_intervals
        for response_start, _ in response_intervals
        if 0.0 <= response_start - cue_end <= max_lag
    )
    return pair_count / len(cue_intervals)


def _conditional_cooccurrence_ratio(cue_intervals, response_intervals):
    """cueとresponseの重なり和集合時間 ÷ response和集合時間。分母0は0。"""
    response_duration = union_duration(response_intervals)
    if response_duration == 0:
        return 0.0
    overlap_intervals = []
    for cue_start, cue_end in cue_intervals:
        for response_start, response_end in response_intervals:
            start, end = max(cue_start, response_start), min(cue_end, response_end)
            if start < end:
                overlap_intervals.append((start, end))
    return union_duration(overlap_intervals) / response_duration


def experiment9_features(events, window="1-1"):
    """E9の39列を、E2と同じ窓切り詰めで欠損ラベルを0として返す。"""
    cooccurrence_values = cooccurrence_trial_features(events, window)
    window_start, window_end = window_bounds(*onset_and_release(events), window)
    grouped = _intervals(events, window_start, window_end)
    values = {}
    for row in FEATURE_CATALOG:
        if row.get("exp9_input") != "1":
            continue
        feature_id, measure = row["feature_id"], row["measure"]
        if row["feature_group"] == "annotation":
            key = ("base", (row["tier_1"], row["label_1"]), measure)
            value = cooccurrence_values.get(key, 0.0)
        elif measure == "overlap_fraction":
            first = (row["tier_1"], row["label_1"])
            second = (row["tier_2"], row["label_2"])
            key = ("pair", tuple(sorted((first, second))), measure)
            value = cooccurrence_values.get(key, 0.0)
        elif measure in {"conditional_transition_rate", "conditional_cooccurrence_ratio"}:
            cue = (row["tier_1"], row["label_1"])
            response = (row["tier_2"], row["label_2"])
            if measure == "conditional_transition_rate":
                value = _conditional_transition_rate(grouped.get(cue, []), grouped.get(response, []))
            else:
                value = _conditional_cooccurrence_ratio(grouped.get(cue, []), grouped.get(response, []))
        else:
            raise ValueError(f"Unsupported Experiment 9 measure: {measure}")
        values[f"E9|{feature_id}"] = float(value)
    return values


def trial_features(events, window="1-1"):
    """E3–E9の固定長特徴量を返す。E8の共起ペアはE2の13対に限定する。"""
    values, bounds, grouped = experiment_features(events, window)
    values.update(window_features(events, bounds))
    values.update(experiment9_features(events, window))
    return values


def _columns_for_experiment(experiment):
    """カタログの実験メンバーシップから入力列を順序固定で選ぶ。"""
    return [row["feature_id"] for row in FEATURE_CATALOG if row.get(f"exp{experiment}_input") == "1"]


def feature_matrix(paths, outcomes, train_dogs, validation_dogs, window="1-1"):
    """Train/Validationの許可された注釈だけを読む。Test犬のパスは受け取らない。"""
    values = {key: trial_features(read_events(path), window) for key, path in paths.items()}
    if set(values) != set(outcomes):
        raise ValueError("Feature and outcome trials do not match")
    keys = sorted(values)
    by_id = {row["feature_id"]: row for row in FEATURE_CATALOG}
    matrices = {}
    for experiment in range(3, 10):
        feature_ids = _columns_for_experiment(experiment)
        if not feature_ids:
            raise ValueError(f"No catalog features for Experiment {experiment}")
        rows = [by_id[feature_id] for feature_id in feature_ids]
        columns = [("pair", ((row["tier_1"], row["label_1"]),
                              (row["tier_2"], row["label_2"])), row["measure"])
                   if row["tier_2"] else
                   ("base", (row["tier_1"], row["label_1"]), row["measure"])
                   for row in rows]
        matrix = pd.DataFrame(
            [[values[key].get(f"E{experiment}|{feature_id}", 0.0)
              for feature_id in feature_ids] for key in keys],
            index=pd.MultiIndex.from_tuples(keys, names=("session", "phase", "dog")),
            columns=columns, dtype=float)
        if matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
            raise ValueError("Input features contain NaN or infinity")
        train_mask = matrix.index.get_level_values("dog").isin(train_dogs)
        validation_mask = matrix.index.get_level_values("dog").isin(validation_dogs)
        matrices[experiment] = (matrix.loc[train_mask], pd.Series([outcomes[k] for k in matrix.index[train_mask]], index=matrix.index[train_mask], dtype=int),
                                matrix.loc[validation_mask], pd.Series([outcomes[k] for k in matrix.index[validation_mask]], index=matrix.index[validation_mask], dtype=int), columns,
                                rows)
    return matrices


def kmeans_validation_metrics(model, x_validation):
    """成否を参照せず、ValidationのクラスタSilhouetteだけを返す。"""
    scaler = model.named_steps["standardscaler"]
    clusterer = model.named_steps["kmeans"]
    scaled = scaler.transform(x_validation)
    return {"silhouette": silhouette_or_none(scaled, clusterer.predict(scaled))}


def run(session_file, data_root, split_file, output_dir, window="1-1"):
    """既存分割のTrain/Validationだけを対象にモデル・曲線を作成する。"""
    split = load_split(split_file)
    train_dogs, validation_dogs = set(split["train"]), set(split["validation"])
    permitted = train_dogs | validation_dogs
    outcomes = outcomes_for_unsealed_dogs(session_file, permitted)
    if {key[2] for key in outcomes} != permitted:
        raise ValueError("Outcome dogs do not match the fixed Train/Validation split")
    # annotation_pathsのpermittedにTestを含めないため、Testの試行ID/パスを探索しない。
    paths = annotation_paths(session_file, data_root, permitted, set(outcomes))
    matrices = feature_matrix(paths, outcomes, train_dogs, validation_dogs, window)
    output_dir.mkdir(parents=True, exist_ok=True)
    experiments = {}
    for experiment, (x_train, y_train, x_validation, y_validation, _, catalog_rows) in matrices.items():
        informative = x_train.nunique(dropna=False) > 1
        x_train, x_validation = x_train.loc[:, informative], x_validation.loc[:, informative]
        selected = list(x_train.columns)
        selected_ids = [row["feature_id"] for row in catalog_rows
                        if ("pair", ((row["tier_1"], row["label_1"]),
                                      (row["tier_2"], row["label_2"])), row["measure"])
                        in selected or ("base", (row["tier_1"], row["label_1"]),
                                        row["measure"]) in selected]
        if not selected:
            # 窓が短く Train で値が変わる特徴量が残らない実験は評価不能として記録し、次の実験へ進む。
            experiments[str(experiment)] = {"status": "not_evaluable",
                                            "reason": "No informative Train features in this window",
                                            "input_feature_ids": []}
            continue
        reports, states, configurations = {}, {}, {}
        for method, model in models().items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(x_train, y_train)
            reports[method] = {"hyperparameters": model_hyperparameters(model),
                               "train": metrics(model, x_train, y_train),
                               "validation": metrics(model, x_validation, y_validation),
                               "warnings": [str(item.message) for item in caught]}
            states[method] = classifier_state(method, model, selected_ids, len(caught))
            configurations[method] = reports[method]["hyperparameters"]
        km = make_pipeline(StandardScaler(), KMeans(n_clusters=2, init="k-means++", n_init=10,
                                                   max_iter=300, tol=1e-4, random_state=SEED,
                                                   algorithm="lloyd"))
        km.fit(x_train)
        reports["K-means"] = {"hyperparameters": model_hyperparameters(km),
                              "validation": kmeans_validation_metrics(km, x_validation)}
        states["K-means"] = kmeans_state(km, selected_ids, x_train)
        configurations["K-means"] = reports["K-means"]["hyperparameters"]
        feature_set = f"experiment_{experiment}"
        curves = grouped_learning_curve(
            x_train, y_train, x_train.index.get_level_values("dog").to_numpy(),
            {feature_set: selected}, select_by_observed_labels=False)
        curves["experiment"] = f"Experiment {experiment}: Train-only dog-grouped learning curves"
        definitions = [{key: row.get(key, "") for key in ("feature_id", "feature_group", "tier_1", "label_1", "tier_2", "label_2", "measure", "definition_ja", "unit")} for row in catalog_rows if row["feature_id"] in selected_ids]
        (output_dir / f"experiment_{experiment}_feature_definitions.json").write_text(json.dumps(definitions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (output_dir / f"experiment_{experiment}_learning_curve.json").write_text(json.dumps(curves, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        experiments[str(experiment)] = {"input_feature_ids": selected_ids, "methods": configurations,
            "fitted_state": states, "validation": reports,
            "split": {"train_dogs": len(train_dogs), "validation_dogs": len(validation_dogs),
                      "test_dogs": len(split["test"]), "train_trials": len(y_train),
                      "validation_trials": len(y_validation), "test_used": False}}
    result = {"experiment": "Annotation demo Experiments 3-9", "window": window, "software": {"scikit_learn": sklearn.__version__},
              "scaling": "StandardScaler fit on Train only; applied unchanged to Validation",
              "test_data_used": False, "experiments": experiments}
    (output_dir / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", choices=WINDOW_NAMES, default="1-1")
    args = parser.parse_args()
    run(args.session_file, args.data_root, args.split_file, args.output_dir, args.window)


if __name__ == "__main__":
    main()
