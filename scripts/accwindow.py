"""固定モデルに、解放後の加速度と、解放前の区間別の頭部方向を加えて比べます。

解放後の条件は解放の瞬間から w 秒間の加速度で、解放前の予測には使えません。
頭部方向は映像の首から鼻への向きで、入力は解放2秒前まで。評価は accsearch.py と同じ30分割です。
実行: accplus.py の後に bash scripts/heavy.sh python3 -W ignore scripts/accwindow.py
出力: data/others/accwindow/ (result.json, tab_accwindow.tex, accwindow.tex)
"""
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from accplus import DATA, GUARD, RAW, load, segments
from accsearch import mean_auc, motion

OUT = DATA / "accwindow"
WINDOWS = (2, 3, 5, 8, 10)


def turn_speed(t, angle, who, lag=0.2):
    """同じ追跡IDの約 lag 秒前と比べた、頭の向きの変化の速さ (度/秒) です。"""
    j = np.searchsorted(t, t - lag - 1e-6)
    dt = t - t[j]
    ok = (np.abs(dt - lag) < 0.04) & (who == who[j])
    change = np.abs((angle - angle[j] + np.pi) % (2 * np.pi) - np.pi)
    return np.degrees(np.where(ok, change / np.where(ok, dt, 1), np.nan))


def head(d):
    end = d["r"] - GUARD
    video = json.loads(Path(d["base"] + "_pose_rtmw3d.manifest.json").read_text())["video"]
    width, fps, rows = video["width"], video["fps"], []
    for q in json.loads((DATA / f"orient/raw/{d['id']}.json").read_text()):
        t, who, neck, nose, person, score = q[1], q[2], q[3], q[4], q[5], q[10]
        h = np.array(nose) - np.array(neck)
        if not 0 <= t < end or score < 0.3 or np.linalg.norm(h) < 0.005 * width:
            continue
        g = np.array(person) - np.array(nose) if person else np.zeros(2)
        far = np.linalg.norm(g) >= 0.025 * width
        rows.append((t, who, np.arctan2(h[1], h[0]), h @ g / np.linalg.norm(h) / np.linalg.norm(g) if far else np.nan))
    if len(rows) < 30:
        return [np.nan] * 8
    t, who, angle, cosine = map(np.array, zip(*rows))
    speed, out = turn_speed(t, angle, who), []
    for a, b in ((0, end / 3), (end / 3, 2 * end / 3), (2 * end / 3, end), (end - 5, end)):
        k = (t >= a) & (t < b)
        c, s = cosine[k & np.isfinite(cosine)], speed[k & np.isfinite(speed)]
        out += [(c > np.cos(np.pi / 4)).mean() if len(c) >= fps / 2 else np.nan,
                np.log(np.median(s) + 1) if len(s) >= fps / 2 else np.nan]
    return out


def trial(row, d):
    path, r = RAW / "CRONOS_SESSION" / row["session"] / row["phase"] / "movella_dot.csv", d["r"]
    t, v = load(path, r - GUARD)
    speed = row["pose"][-1]
    fixed = row["base"] + segments(t, np.linalg.norm(v[:, 4:], axis=1), r - GUARD) + [np.nan if speed is None else speed]
    t, v = load(path, r + max(WINDOWS))
    # 記録が窓の途中で終わる試行は、残った部分だけを使います。
    after = {w: list(motion(t, v, r, r + w, "post").values()) for w in WINDOWS}
    return fixed, after, head(d), t[-1] - r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, inputs = (json.loads((DATA / f).read_text()) for f in ("motion3/rows.json", "orient/inputs.json"))
    assert all((a["session"], a["phase"]) == (b["session"], b["phase"]) for a, b in zip(rows, inputs, strict=True))
    plan = json.loads((DATA / "accplus/inputs.json").read_text())["plan"][10:]
    y, use = np.array([r["y"] for r in rows]), np.array([i for i, r in enumerate(rows) if r.get("base")])
    assert len(use) == 116 and len(plan) == 30
    F = Parallel(-1)(delayed(trial)(rows[i], inputs[i]) for i in use)

    def full(values):
        X = np.full((len(rows), len(values[0])), np.nan)
        X[use] = values
        return X

    fixed = full([f[0] for f in F])
    extra = {f"post{w}": full([f[1][w] for f in F]) for w in WINDOWS} | {"head": full([f[2] for f in F])}
    sets = {"fixed": fixed} | {f"only_{k}": X for k, X in extra.items()} | {f"add_{k}": np.c_[fixed, X] for k, X in extra.items()}
    split = lambda s: {k: np.array(s[k]) for k in ("train", "test")}
    runs = Parallel(-1)(delayed(mean_auc)(X, y, [[split(s) for s in r]]) for X in sets.values() for r in plan)
    auc = np.array(runs).reshape(len(sets), len(plan), 2).mean(1)
    out = {k: {"logistic": a, "ensemble": b} for k, (a, b) in zip(sets, auc)}
    out["short"] = {w: int(sum(f[3] < w - 0.1 for f in F)) for w in WINDOWS}
    out["head_missing"] = int(np.isnan(extra["head"][use]).all(1).sum())
    (OUT / "result.json").write_text(json.dumps(out, indent=1))
    cell = lambda k: f"{out[k]['logistic']:.3f} & {out[k]['ensemble']:.3f}"
    line = lambda name, k: f"{name} & {cell('only_' + k)} & {cell('add_' + k)} \\\\\n"
    (OUT / "tab_accwindow.tex").write_text(
        "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n& \\multicolumn{2}{c}{単独} & \\multicolumn{2}{c}{固定モデルに追加} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n入力 & 回帰 & アンサンブル & 回帰 & アンサンブル \\\\\n\\midrule\n"
        f"固定モデルの入力 & {cell('fixed')} & -- & -- \\\\\n\\midrule\n"
        + "".join(line(f"解放後{w}秒間の加速度", f"post{w}") for w in WINDOWS)
        + "\\midrule\n" + line("解放前の頭の向きと回る速さ", "head") + "\\bottomrule\n\\end{tabular}\n")
    best = max(out[f"add_post{w}"][m] for w in WINDOWS for m in ("logistic", "ensemble"))
    values = {"post-best": f"{best:.3f}", "head-lr": f"{out['add_head']['logistic']:.3f}", "head-ens": f"{out['add_head']['ensemble']:.3f}",
              "head-missing": out["head_missing"], "short": out["short"][max(WINDOWS)]}
    (OUT / "accwindow.tex").write_text("".join(f"\\expandafter\\def\\csname nv@window-{k}\\endcsname{{{v}}}\n" for k, v in values.items()))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
