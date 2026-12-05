"""探索開始区間の始点・中点を同じ犬分割で比較します (cronos#13)。"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import annot_from_sensor as af
import ml_quadrant as mq
import ml_select as ms
from ml_annotation import trial_features
from release_time import RELEASE_LABEL, release_times


def label_scores(boundaries, out):
    windows = pd.read_parquet(af.OUT / "windows.parquet")
    keys = pd.MultiIndex.from_frame(windows[["session", "phase"]])
    halves = {}
    for name, release in boundaries.items():
        times = release.loc[keys].to_numpy()
        halves[name] = np.where(windows.t0 + af.WIN / 2 < times, "前半", "後半")
    np.testing.assert_array_equal(windows.half, halves["midpoint"])
    moved = windows.loc[halves["start"] != halves["midpoint"]]
    moved.groupby(["session", "phase"]).size().rename("changed_windows").to_csv(out / "changed_windows.csv")
    rows = []
    for label in af.TARGETS:
        # 感度の比較にはラベルごとに同じセンサーの組を両境界・両区間に使います。
        group = ("部屋の音（カメラのマイク）" if label in ("dog_voc", "human_voice", "talk")
                 else "犬×人（骨格どうしの距離・向き）")
        cols = af.group_cols(list(windows), group)
        X = windows[cols].to_numpy(float)
        y = windows[f"y:{label}"].to_numpy(int)
        dogs = windows.dog.to_numpy()
        for half in ("前半", "後半"):
            base = halves["midpoint"] == half
            fold = np.full(len(y), -1)
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=af.SEED)
            for i, (_, test) in enumerate(cv.split(X[base], y[base], dogs[base])):
                fold[np.isin(dogs, dogs[base][test])] = i
            for name, halves_now in halves.items():
                keep = halves_now == half
                f = fold[keep]
                assert (f >= 0).all()
                scores = {}
                if min(y[keep].sum(), (1 - y[keep]).sum()) >= af.MIN_CLASS:
                    splits = [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in range(5)]
                    scores, _ = af.evaluate(X[keep], y[keep], dogs[keep], splits)
                rows.append(dict(label=label, group=group, half=half, boundary=name,
                                 n=int(keep.sum()), positive=int(y[keep].sum()), **scores))
        pd.DataFrame(rows).to_csv(out / "labels.csv", index=False)


def outcome_scores(events, boundaries, out):
    root = ms.DEV / "cronos/data/others/ml_quadrant"
    mods = json.loads((root / "mod_of_v2.json").read_text())
    sets = {name: mq.set_columns(mods, name) for name in ("A_pre", "A_post", "S_pre", "S_post")}
    cols = sum(sets.values(), [])
    reference = pd.read_parquet(root / "table_v2.parquet",
                                columns=["session", "phase", "dog", "dur", "res", *cols])
    y, dogs, dur = (reference[c].to_numpy() for c in ("res", "dog", "dur"))
    groups = events.groupby(["session", "phase"])
    tables = {}
    for name, release in boundaries.items():
        ann = []
        for row in reference.itertuples():
            key = (row.session, row.phase)
            ann.append(trial_features(groups.get_group(key), row.dur, release.loc[key]))
        sensor = mq.window_sensor_table(reference, release)
        tables[name] = pd.concat([pd.DataFrame(ann), sensor], axis=1)[cols]
    for name, target in [("start", "A"), ("midpoint", "S")]:
        cc = sum((v for k, v in sets.items() if k.startswith(target)), [])
        np.testing.assert_allclose(tables[name][cc], reference[cc], equal_nan=True, atol=1e-9)
    changes, scores = [], []
    for setting, cc in sets.items():
        before, after = (tables[key][cc] for key in ("start", "midpoint"))
        diff = ~np.isclose(before, after, equal_nan=True, rtol=1e-9, atol=1e-9)
        for col, count in zip(cc, diff.sum(axis=0)):
            changes.append(dict(setting=setting, feature=col, changed_trials=count, n=len(y)))
        for name, table in tables.items():
            X, _ = mq.mla.matrix(table, cc)
            # 既存の入れ子交差検証を使い、両境界で列選択・分類器・反復を固定します。
            combo = (5, "lr")
            for rep in range(ms.N_REP):
                prob, pred, _ = ms.oof(X, y, dogs, dur, "auc", False, [combo], rep)[combo]
                scores.append(dict(setting=setting, boundary=name, rep=rep, n=len(y),
                                   **ms.scores(prob, pred, y)))
        pd.DataFrame(scores).to_csv(out / "outcomes.csv", index=False)
    pd.DataFrame(changes).to_csv(out / "features.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["labels", "outcomes"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(af.EVENTS)
    starts = events[events.label == RELEASE_LABEL].groupby(["session", "phase"]).t0.min()
    boundaries = {"start": starts, "midpoint": release_times(events)}
    if args.task == "labels":
        label_scores(boundaries, args.out)
    else:
        outcome_scores(events, boundaries, args.out)


if __name__ == "__main__":
    main()
