#!/usr/bin/env python3
"""基礎特徴量を起点にした、より細かい解釈可能特徴量の設計と Mann-Whitney 検定。2026-12-26。

2026-12-26 ミーティングのアクション 4（統計検定で有意な特徴量を起点に、
解釈可能性を保ったままより細かい特徴量を設計する）に対応する。

目的:
  - 実験 1 の基礎特徴量（7 ラベル × 8 指標）に対し、同じラベルの区間から作る
    細分化特徴量（出現のタイミング・窓内の位置・前半後半の差 など）を追加で設計し、
    成功（16 試行）と失敗（56 試行）の Mann-Whitney U 検定（両側）+ BH 補正で
    「どの細分化特徴量が有意差を出しそうか」を調べる。
  - 単純な水増し（既存列の線形変換など）は行わない。新しい統計量のみを追加する。

対象: 実験 1〜9 と同じ 72 試行（Phase 1 失敗セッションの Phase 2・3）、窓 1-1（開始から放すまで）。

重要な注意: この検定は「特徴量設計の探索」であり、全 72 試行（Test を含む）に対して行う。
ここで有意だった列を機械学習の特徴量選択にそのまま使うと Test 情報のリークになるため、
学習に使う場合は Train fold 内だけで同じ選択をやり直すこと。

出力（--output-dir、既定は <data-root>/meeting_20270106/）:
  - fine_feature_values.csv: 全 72 試行 × (基礎 + 細分化) 特徴量の値
  - fine_feature_mannwhitney.csv: 特徴量ごとの U・p 値・BH q 値・Cliff の δ
  - fine_feature_summary.txt: 家族別の有意件数と上位特徴量の要約
  - fine_feature_top_cliff.png: |Cliff の δ| 上位の横棒グラフ（基礎 / 細分化を色分け）

実行例:
  conda run -n gpu python scripts/analyze_fine_grained_base_features.py \
    --session-file /mnt/c/cronos_data_edit/SESSION.xlsx \
    --data-root /mnt/c/cronos_data_edit \
    --output-dir /home/lonebula/dev/cronos/data/others/meeting_20270106
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 図の日本語には TrueType の IPAexGothic を使う（Noto CJK は PDF 埋め込みで崩れるため）
plt.rcParams["font.family"] = ["IPAexGothic", "DejaVu Sans"]

from annotation_windows import onset_and_release, window_bounds
from extract_pre_release_annotation_features import label_features, read_annotations
from gee_trial_duration_by_search_onset import load_trials
from train_annotation_demo_cooccurrence_logistic import annotation_paths
from train_annotation_demo_cv10_tuned import make_dog_cv10_split
from train_pre_release_annotation_logistic import (
    outcomes_for_unsealed_dogs, phase1_dog_ids,
)

# Cliff の δ を返す（正 = 成功群で値が大きい）。U は mannwhitneyu の第 1 群側。
def cliffs_delta_from_u(u: float, n1: int, n2: int) -> float:
    return 2.0 * u / (n1 * n2) - 1.0


def bh_qvalues(pvals: pd.Series) -> pd.Series:
    """Benjamini-Hochberg 法の q 値（単調化つき）。"""
    p = pvals.to_numpy(dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(ranked, 0.0, 1.0)
    return pd.Series(q, index=pvals.index)


def fine_features(clipped: list[tuple[float, float]], start: float, end: float) -> dict:
    """1 つの (tier, label) の区間リストから、基礎 8 指標より細かい解釈可能な統計量を作る。

    値が定義できない場合（出現なし・区間 1 本など）の扱いは各項目のコメントどおり。
    出現がない場合は「窓の最後に出た」扱い（遅延系 = 窓長、割合系 = 0 または 1）にする。
    """
    length = end - start
    onsets = np.array([s for s, _ in clipped])
    ends = np.array([e for _, e in clipped])
    durations = ends - onsets
    covered = durations.sum()

    # 前半 / 後半（窓を 2 等分）と 4 分位ごとの cover 割合
    # cover は区間を merge した union 長で数える（重なりを二重計数しない。label_features と同じ定義）
    def cover_in(a: float, b: float) -> float:
        segs = sorted((max(0.0, s - a), min(b, e) - a) for s, e in clipped)
        segs = [(s, e) for s, e in segs if e > s]
        total, cur_s, cur_e = 0.0, None, None
        for s, e in segs:
            if cur_s is None:
                cur_s, cur_e = s, e
            elif s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                total += cur_e - cur_s
                cur_s, cur_e = s, e
        if cur_s is not None:
            total += cur_e - cur_s
        return total / (b - a)

    quarters = [cover_in(start + i * length / 4, start + (i + 1) * length / 4) for i in range(4)]

    # 累積 cover が総 cover の 50% に達する時刻の割合（0 = 窓開始直後に集中、1 = 最後）
    if covered <= 0:
        cum50_frac = 1.0
    else:
        # 区間ごとに、窓開始からの累積 cover が総量の半分を超える時刻を探す
        cum, cum50_frac = 0.0, 1.0
        for s, e in clipped:
            if cum + (e - s) >= covered / 2:
                need = covered / 2 - cum
                cum50_frac = (s + need) - start if e > s else start
                cum50_frac = (cum50_frac - start) / length
                break
            cum += e - s

    if len(clipped):
        latency = float(onsets.min() - start)
        first_dur = float(durations.max() if False else durations[0])
        mean_onset_frac = float(np.mean((onsets - start) / length))
        gaps = np.diff(ends, n=1) if len(clipped) > 1 else np.array([])
        gap_mean = float(gaps.mean()) if len(gaps) else 0.0
        gap_max = float(gaps.max()) if len(gaps) else 0.0
    else:
        latency, first_dur, mean_onset_frac = length, 0.0, 1.0
        gap_mean = gap_max = 0.0

    return {
        # 出現のタイミング（遅延）
        "latency_first_sec": latency,
        "first_interval_duration_sec": first_dur,
        "mean_onset_frac": mean_onset_frac,
        # 窓内の位置（前半 / 後半は直接計算する。分位の和にすると連続区間を二重計数するため）
        "first_half_fraction": cover_in(start, start + length / 2),
        "second_half_fraction": cover_in(start + length / 2, end),
        "quarter1_fraction": quarters[0],
        "quarter2_fraction": quarters[1],
        "quarter3_fraction": quarters[2],
        "quarter4_fraction": quarters[3],
        # 出現回数の前半 / 後半
        "count_first_half": int(np.sum(onsets < start + length / 2)) if len(clipped) else 0,
        "count_second_half": int(np.sum(onsets >= start + length / 2)) if len(clipped) else 0,
        # 累積 cover の 50% 到達時刻（出現の集中位置）
        "cum50_time_frac": cum50_frac,
        # 区間間隔（反復の切り替わりの速さ）
        "inter_event_gap_mean_sec": gap_mean,
        "inter_event_gap_max_sec": gap_max,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", default="1-1", choices=["1-1", "1-2", "1-3"])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 実験 1〜9 と同一の対象 72 試行を組み立てる（Phase 1 失敗セッションの Phase 2・3）
    all_dogs = set(phase1_dog_ids(args.session_file))
    outcomes = outcomes_for_unsealed_dogs(args.session_file, all_dogs)
    permitted = {key[2] for key in outcomes}
    paths = annotation_paths(args.session_file, args.data_root, permitted, set(outcomes))
    trials = load_trials(args.data_root)
    split = make_dog_cv10_split(outcomes, n_folds=10, val_dogs_per_fold=5, seed=20261211)
    split_dogs = sorted(d for f in split["folds"] for d in f["test_dogs"])
    assert split_dogs == sorted(permitted), "対象犬が cv10_split と一致しない"

    rows = []
    # 全試行のラベルの和集合を使う（実験 1 と同様。出現しないラベルは 0/不在扱いで埋める）
    label_union: set[tuple[str, str]] = set()
    trial_events = {}
    for key in sorted(paths):
        events = read_annotations(paths[key])
        trial_events[key] = events
        for tier, label, _, _ in events:
            if label != "POINTING_TO_FOOD":
                label_union.add((tier, label))
    for key in sorted(paths):
        y = outcomes[key]
        events = trial_events[key]
        onset_start, release_mid = onset_and_release(events)
        start, end = window_bounds(onset_start, release_mid, args.window)
        by_label: dict[tuple[str, str], list[tuple[float, float]]] = {}
        for tier, label, s, e in events:
            if label == "POINTING_TO_FOOD":
                continue  # 実験 1 と同様、餌を指すラベルは解析対象外
            by_label.setdefault((tier, label), []).append((s, e))
        for (tier, label) in sorted(label_union):
            ev = by_label.get((tier, label), [])
            clipped = [c for c in
                       [(max(s, start), min(e, end)) for s, e in ev]
                       if c[1] > c[0]]
            base, _ = label_features(ev, start, end)
            row = {
                "session": key[0], "phase": key[1], "dog": key[2], "outcome": y,
                "tier": tier, "label": label, "window": args.window,
            }
            for k, v in base.items():
                row[f"base__{k}"] = 0.0 if v is None else float(v)
            for k, v in fine_features(clipped, start, end).items():
                row[f"fine__{k}"] = float(v)
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.output_dir / "fine_feature_values.csv", index=False)

    # Mann-Whitney（両側）+ 家族内 BH。家族は「基礎 8 指標」と「細分化特徴量」に分け、
    # (tier, label) の組み合わせごとに検定する（ラベルを横断して混ぜない）。
    feat_cols = [c for c in df.columns if c.startswith(("base__", "fine__"))]
    results = []
    for (tier, label), sub in df.groupby(["tier", "label"]):
        y_succ = sub[sub.outcome == 1]
        y_fail = sub[sub.outcome == 0]
        n1, n0 = len(y_succ), len(y_fail)
        if n1 < 3 or n0 < 3:
            continue  # 出現の少ないラベルは検定不適
        for col in feat_cols:
            family = "base" if col.startswith("base__") else "fine"
            u, p = mannwhitneyu(y_succ[col].to_numpy(dtype=float),
                                y_fail[col].to_numpy(dtype=float),
                                alternative="two-sided")
            results.append({
                "tier": tier, "label": label, "feature": col, "family": family,
                "n_success": n1, "n_failure": n0,
                "u_stat": float(u), "p_value": float(p),
                "cliffs_delta": cliffs_delta_from_u(float(u), n1, n0),
                "median_success": float(np.median(y_succ[col])),
                "median_failure": float(np.median(y_fail[col])),
            })
    mw = pd.DataFrame(results)
    # BH 補正は (tier, label) × family ごとに実施する
    mw["q_value"] = np.nan
    for (tier, label, fam), sub in mw.groupby(["tier", "label", "family"]):
        mw.loc[sub.index, "q_value"] = bh_qvalues(sub.p_value).to_numpy()
    mw["significant_q05"] = mw.q_value < 0.05
    mw.sort_values(["tier", "label", "p_value"]).to_csv(
        args.output_dir / "fine_feature_mannwhitney.csv", index=False)

    # 要約: 家族別の有意件数と、|δ| が大きい上位特徴量（ラベル付き）
    n_succ = int(df.groupby(["session", "phase", "dog"]).outcome.first().sum())
    n_trials = df.groupby(["session", "phase", "dog"]).ngroups
    lines = [f"対象: {n_trials} 試行（成功 {n_succ}・失敗 {n_trials - n_succ}），窓 {args.window}，"
             f"ラベル {df.groupby(['tier', 'label']).ngroups} 種"]
    for fam in ("base", "fine"):
        sub = mw[mw.family == fam]
        sig = sub[sub.significant_q05]
        lines.append(f"[{fam}] (tier,label)×特徴量 = {len(sub)} 本中 q<0.05 は {len(sig)} 本"
                     f"（{sig[['tier', 'label']].drop_duplicates().shape[0]} ラベル）")
        top = sub.reindex(sub.cliffs_delta.abs().sort_values(ascending=False).index).head(10)
        for _, r in top.iterrows():
            lines.append(f"   δ={r.cliffs_delta:+.3f}  q={r.q_value:.3f}  [{r.label}] {r.feature}"
                         f"（成功中央値 {r.median_success:.2f} / 失敗中央値 {r.median_failure:.2f}）")
    summary = "\n".join(lines)
    (args.output_dir / "fine_feature_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)

    # 図: |Cliff の δ| 上位 20 本（base と fine を色分け）
    top = mw.reindex(mw.cliffs_delta.abs().sort_values(ascending=False).index).head(20)
    top = top.iloc[::-1]
    colors = ["#3B6FB6" if f == "fine" else "#BBBBBB" for f in top.family]
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    ax.barh(range(len(top)), top.cliffs_delta, color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"[{r.label}] {r.feature.split('__', 1)[1]}"
                        for _, r in top.iterrows()], fontsize=8)
    ax.axvline(0, color="#333333", lw=0.8)
    for i, (_, r) in enumerate(top.iterrows()):
        ax.text(r.cliffs_delta + (0.01 if r.cliffs_delta >= 0 else -0.01), i,
                f"q={r.q_value:.3f}", va="center",
                ha="left" if r.cliffs_delta >= 0 else "right", fontsize=7)
    ax.set_xlabel("Cliff の δ（正 = 成功試行で大きい）")
    ax.set_title(f"成功 {n_succ} / 失敗 {n_trials - n_succ} 試行の Mann-Whitney 検定（窓 {args.window}）\n"
                 "青 = 細分化特徴量，灰 = 基礎 8 指標。ラベルは BH 補正後の q 値")
    fig.tight_layout()
    fig.savefig(args.output_dir / "fine_feature_top_cliff.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
