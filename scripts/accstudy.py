import math
import os
import re
import sys
from pathlib import Path

from annotation_bcd import bootstrap, extract, features, foldMetrics, folds, group_by, train_model
from bandacc import spectrum
from jscompat import UNDEFINED, div, hypot, js_max, js_min, js_number, stringify

names = ["median", "p90", "jerk", "change"]
extra = ["iqr", "active", "longest", "starts"]


# 閾値以上の連続区間を測ります。欠測を挟む上昇は開始に数えません。
def bouts(samples):
    start = None
    last = None
    longest = 0
    active = 0
    starts = 0
    seconds = 0
    for tick, magnitude in samples:
        dt = (tick - last) / 10000 if last is not None else math.nan
        linked = dt <= config["gap"]
        if linked:
            seconds += dt
        else:
            start = None
        if magnitude >= config["threshold"]:
            if linked and start is None:
                starts += 1
            if start is None:
                start = tick
            active += 1
            longest = js_max(longest, (tick - start) / 10000)
        else:
            start = None
        last = tick
    assert seconds > 0
    return [active / len(samples), longest, (starts * 60) / seconds]


config = {"rate": 60, "coverage": 0.9, "gap": 0.05, "threshold": 1}
temporalNames = ["lowMax", "lowMean", "onsetCV", "slope", "corrHalf"]


def mean(a):
    s = 0
    for x in a:
        s = s + x
    return div(s, len(a))


def _dot(x, y):
    s = 0
    for i, v in enumerate(x):
        s = s + v * y[i]
    return s


def _center(a):
    mu = mean(a)
    return [v - mu for v in a]


# 低加速度区間と上向きの閾値通過を計測します。空白をまたぐ組は使いません。
def temporal(samples, lag=30):
    low = []
    intervals = []
    pairs = []
    start = None
    lastOnset = None
    prev = None
    block = 0
    for i, (t, m) in enumerate(samples):
        gap = prev is not None and t - prev > config["gap"] * 10000
        if start is not None and (gap or m >= config["threshold"]):
            low.append((prev - start) / 10000)
            start = None
            if not gap:
                if lastOnset is not None:
                    intervals.append(t - lastOnset)
                lastOnset = t
        if gap:
            block = i
            lastOnset = None
        if m < config["threshold"] and start is None:
            start = t
        if i - block >= lag and abs(t - samples[i - lag][0] - (lag * 10000) / 60) <= 100:
            pairs.append([samples[i - lag][1], m])
        prev = t
    if start is not None:
        low.append((prev - start) / 10000)
    time = _center([(t - samples[0][0]) / 10000 for t, _ in samples])
    mag = _center([m for _, m in samples])
    x = _center([p[0] for p in pairs])
    y = _center([p[1] for p in pairs])
    den = math.sqrt(_dot(x, x) * _dot(y, y))
    delta = _center(intervals)
    return [
        js_max(*low) if low else 0,
        mean(low) if low else 0,
        div(math.sqrt(_dot(delta, delta) / len(intervals)), mean(intervals)) if len(intervals) >= 2 else None,
        div(_dot(time, mag), _dot(time, time)),
        _dot(x, y) / den if den else None,
    ]


# 閾値以上の区間の長さ別に、全有効標本に対する割合を求めます。
def durations(samples):
    state = {"start": None, "prev": None, "n": 0, "brief": 0, "sustained": 0}

    def finish():
        if not state["n"]:
            return
        span = (state["prev"] - state["start"]) / 10000
        if span <= 0.1:
            state["brief"] += state["n"]
        if span >= 0.5:
            state["sustained"] += state["n"]
        state["n"] = 0

    for t, m in samples:
        prev = state["prev"]
        if m < config["threshold"] or (prev is not None and (t - prev) / 10000 > config["gap"]):
            finish()
        if m >= config["threshold"]:
            if not state["n"]:
                state["start"] = t
            state["n"] += 1
        state["prev"] = t
    finish()
    return [state["brief"] / len(samples), state["sustained"] / len(samples)]


def quantile(values, p):
    a = sorted(values)
    r = p * (len(a) - 1)
    i = math.floor(r)
    return a[i] + (r - i) * (a[math.ceil(r)] - a[i])


# SampleTimeFine の起点をフェーズ開始とします。姿勢や注釈は加速度の入力に使いません。
def summarize(csv, release, bands=False, lags=(), vectors=None):
    meta, header, *lines = re.split(r"\r?\n", csv.strip())
    assert int(re.search(r"OutputRate:\s*(\d+)", meta, re.A).group(1)) == config["rate"]
    head = header.split(",")
    cols = [head.index(k) if k in head else -1 for k in ["SampleTimeFine", "FreeAcc_X", "FreeAcc_Y", "FreeAcc_Z"]]
    assert all(i >= 0 for i in cols)
    halves = [[], []]
    jerk = []
    first = None
    prev = None
    ticks = []
    samples = []
    for line in lines:
        parts = line.split(",")
        tick, *v = [js_number(parts[i]) if i < len(parts) and parts[i].strip() else math.nan for i in cols]
        if first is None:
            first = tick
        t = (tick - first) / 10000
        assert math.isfinite(t)
        if t >= release:
            break
        ticks.append(tick)
        if not all(math.isfinite(x) for x in v):
            continue
        halves[int(t >= release / 2)].append(hypot(*v))
        samples.append([tick, hypot(*v)])
        if vectors is not None:
            vectors.append(v)
        if prev:
            dt = (tick - prev[0]) / 10000
            assert dt > 0
            if dt <= config["gap"]:
                jerk.append(hypot(*[x - prev[1][i] for i, x in enumerate(v)]) / dt)
        prev = (tick, v)
    coverage = [len(a) / ((release / 2) * config["rate"]) for a in halves]
    if js_min(*coverage) < config["coverage"] or not jerk:
        return {"coverage": coverage, "x": None}
    a = halves[0] + halves[1]
    nominal = math.ceil(config["rate"] * release)
    assert (len(ticks) - 1) / config["rate"] < release
    step = quantile([v - ticks[i] for i, v in enumerate(ticks[1:])], 0.5)
    out = {
        "extra": [quantile(a, 0.75) - quantile(a, 0.25), *bouts(samples)],
        "duration": durations(samples),
        "temporal": temporal(samples),
    }
    if lags:
        out["correlations"] = [temporal(samples, k)[4] for k in lags]
        out["samples"] = samples
    if bands:
        out["spectrum"] = spectrum(samples)
    out.update(
        {
            "coverage": coverage,
            "step": step,
            "nominal": nominal,
            "observed": len(ticks),
            "x": [quantile(a, 0.5), quantile(a, 0.9), quantile(jerk, 0.5), mean(halves[1]) - mean(halves[0])],
        }
    )
    return out


def main(guard, compare, bands):
    dir = os.environ.get("CRONOS_DATA") or "/mnt/c/cronos_data_edit"
    all_ = extract(
        dir,
        lambda events: {
            "behavior": features(events)[:4],
            "release": js_min(*[(a + b) / 2000 for a, b in events[5]]),
        },
    )
    qc = []
    for r in all_:
        session, phase, x = r["session"], r["phase"], r["x"]
        # 記録長が54秒異なる試行を感度分析で除外します。
        if session == "S013" and phase == "PHASE2":
            qc.append({"reason": "durationMismatch"})
            continue
        # 既存の装着不良記録に基づく除外です。
        if re.fullmatch(r"S00[1-4]", session):
            qc.append({"reason": "sensor"})
            continue
        with open(os.path.join(dir, "CRONOS_SESSION", session, phase, "movella_dot.csv"), encoding="utf8") as f:
            csv = f.read()
        a = summarize(csv, x["release"] - guard, bands)
        qc.append({**a, "reason": "included" if a["x"] else "coverage"})
    keep = []
    for i, r in enumerate(all_):
        q = qc[i]
        if q.get("x"):
            tail = (q["spectrum"]["x"] if "spectrum" in q else UNDEFINED) if bands else q["temporal"] if compare else []
            r["acc"] = q["x"] + q["extra"] + q["duration"] + (tail if isinstance(tail, list) else [tail])
        else:
            r["acc"] = None
        if r["acc"]:
            keep.append(r)
    result = {
        "names": names
        + extra
        + ["brief", "sustained"]
        + (["slow", "middle", "fast", "period"] if bands else temporalNames if compare else []),
        "shorter": len([d for d in qc if d.get("x") and d["observed"] < d["nominal"]]),
        "steps": list(dict.fromkeys(d["step"] for d in qc if d.get("x"))),
        "config": config,
        "guard": guard,
        "qc": qc,
        "total": len(all_),
        "n": len(keep),
        "dogs": len({d["dog"] for d in keep}),
        "success": len([d for d in keep if d["y"]]),
        "fits": [],
    }
    runs = []
    predictions = []

    # 先に元の犬分割を再現し、その後に全条件で同じ試行を除きます。
    def subset(s, cols):
        return {
            k: [{**r, "x": [r["acc"][j] for j in cols] if cols is not None else r["x"]["behavior"]} for r in s[k] if r["acc"]]
            for k in ("train", "test")
        }

    allCols = list(range(len(names)))
    choices = sorted(
        [a for a in ([j for j in allCols if (i + 1) & (1 << j)] for i in range(15)) if len(a) >= 2],
        key=len,
    )
    if bands:
        sets = ["duration", "bands"]
    elif compare:
        sets = ["duration", "temporal", "correlation"]
    else:
        sets = ["behavior", "acc", *([] if guard else ["selected"]), "expanded", "duration"]
    for set_ in sets:
        for model in ("elastic_net", "ensemble"):
            oof = []
            for i, s in enumerate(folds(all_, 5, 94)):
                inner = folds(s["train"], 4, 950 + i)
                best = None
                if set_ == "selected":
                    candidates = choices
                elif set_ == "expanded":
                    candidates = [list(range(len(names + extra)))]
                elif set_ == "duration":
                    candidates = [list(range(len(result["names"][:10])))]
                elif set_ in ("temporal", "bands"):
                    candidates = [list(range(len(result["names"])))]
                elif set_ == "correlation":
                    candidates = [[j for j, k in enumerate(result["names"]) if j < 10 or k == "corrHalf"]]
                else:
                    candidates = [allCols if set_ == "acc" else None]
                for cols in candidates:
                    n = len(cols) if cols is not None else 4
                    f, hp = train_model(subset(s, cols)["train"], [subset(g, cols) for g in inner], n, model)
                    if not best or hp["inner_auc"] > best[2]["inner_auc"]:
                        best = (cols, n, hp, f)
                cols, n, hp, f = best
                sub = subset(s, cols)
                train, test = sub["train"], sub["test"]
                for g in [s, *inner]:
                    assert all(all(d["dog"] != r["dog"] for d in g["train"]) for r in g["test"])
                result["fits"].append(
                    {
                        "set": set_,
                        "model": model,
                        "fold": i + 1,
                        "columns": [result["names"][j] for j in cols] if cols is not None else UNDEFINED,
                        "w": f.w,
                        "hp": hp,
                    }
                )
                oof += [
                    {
                        "session": r["session"],
                        "phase": r["phase"],
                        "dog": r["dog"],
                        "y": r["y"],
                        "p": f.predict(r),
                        "thr": hp["threshold"],
                        "fold": i + 1,
                        "set": set_,
                        "model": model,
                    }
                    for r in test
                ]
            assert len(oof) == len(keep)
            predictions += oof
            runs.append(
                {
                    "set": set_,
                    "model": model,
                    "pooled": foldMetrics(oof),
                    "groups": group_by(oof, lambda d: d["dog"]),
                    "samples": [],
                }
            )
    bootstrap(runs, lambda k, v: result.__setitem__(k, v))
    result["metrics"] = [{"set": r["set"], "model": r["model"], **r["pooled"]} for r in runs]
    root = Path(__file__).resolve().parent.parent
    base = root.parent.parent.parent if root.parent.name == "worktrees" else root
    out = base / (
        ("data/others/bandacc" if bands else "data/others/temporal" if compare else "data/others/strict") + str(guard)
    )
    out.mkdir(parents=True, exist_ok=True)
    for k, v in {"result": result, "predictions": predictions}.items():
        (out / (k + ".json")).write_text(stringify(v, 2), encoding="utf8")
    print(result["n"], result["dogs"], result["success"])


if __name__ == "__main__":
    for seconds in (0, 1, 2):
        main(seconds, "--temporal" in sys.argv, "--bands" in sys.argv)
