import math
import os
import re
import struct
import subprocess
from pathlib import Path

from accstudy import summarize
from annotation_bcd import extract
from jscompat import hypot, js_max, js_min, js_number, js_round, log1p, stringify


def _at(a, i):
    """配列の範囲外や穴 (undefined) を NaN として読みます。"""
    return a[i] if 0 <= i < len(a) and a[i] is not None else math.nan


# 正のラグでは、映像より後の加速度を対応させます。
def peak(v, a, lo, hi):
    curve = []
    for k in range(-60, 61):
        n = 0
        x = y = xx = yy = xy = 0
        for i in range(lo, hi):
            u = _at(v, i)
            w = _at(a, i + k)
            if not math.isfinite(u + w):
                continue
            n += 1
            x += u
            y += w
            xx += u * u
            yy += w * w
            xy += u * w
        den = (n * xx - x * x) * (n * yy - y * y)
        if n >= 90 and den > 0:
            curve.append({"k": k, "n": n, "r": (n * xy - x * y) / math.sqrt(den)})
    if not curve:
        return None
    curve.sort(key=lambda d: -d["r"])
    best = curve[0]
    other = next((d for d in curve if abs(d["k"] - best["k"]) >= 15), None)
    zero = next((d for d in curve if not d["k"]), None)
    out = {**best}
    if zero is not None:
        out["zero"] = zero["r"]
    out["ok"] = bool(other) and best["r"] >= 0.3 and best["r"] - other["r"] >= 0.05 and abs(best["k"]) < 60
    return out


def check(dir, R):
    files = [s for s in sorted(os.listdir(dir)) if re.fullmatch(r"zed.*\.mp4", s, re.I)]
    assert len(files) == 1
    video = os.path.join(dir, files[0])
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", video],
        check=True,
        capture_output=True,
        encoding="utf8",
    ).stdout
    pts = sorted(js_number(s) for s in out.strip().split("\n"))
    assert all(math.isfinite(t) for t in pts)
    stem = os.path.basename(video)[: -len(".mp4")] if video.endswith(".mp4") else os.path.basename(video)
    with open(os.path.join(dir, "output", stem + "_dog_pose_vitpose_huge.npy"), "rb") as f:
        np = f.read()
    off = 10 + struct.unpack_from("<H", np, 8)[0]
    head = np[10:off].decode("ascii")
    assert "'<f4'" in head and "False" in head and "(" + str(len(pts)) + ", 17, 3)" in head, head + " " + str(len(pts))
    with open(os.path.join(dir, "movella_dot.csv"), encoding="utf8") as f:
        csv = f.read()
    base = summarize(csv, R)
    if not base["x"]:
        return None
    meta, _, *rows = csv.strip().split("\n")
    t0 = js_number(rows[0].split(",")[0])
    a = []
    v = [None] * len(pts)
    points = [None] * len(pts)
    prev = -1
    gap = 0
    unsafe = 0
    clock = 0
    for i, row in enumerate(rows):
        f = [js_number(s) for s in row.split(",")]
        t = (f[0] - t0) / 10000
        assert t > prev
        if i:
            gap = js_max(gap, t - prev)
        clock = js_max(clock, abs(t - i / 60))
        if t < R and t + 1 >= R:
            unsafe += 1
        prev = t
        j = js_round(t * 30)
        if j >= len(a):
            a.extend([None] * (j + 1 - len(a)))
        if a[j] is None:
            a[j] = []
        a[j].append(hypot(*f[5:8]))
    signal = []
    for i in range(len(a)):
        m = [x for g in a[max(0, i - 1) : i + 2] if g is not None for x in g]
        if m:
            s = 0
            for x in m:
                s = s + x
            signal.append(log1p(s / len(m)))
        else:
            signal.append(math.nan)

    def read(i, j, k):
        return struct.unpack_from("<f", np, off + 4 * ((17 * i + j) * 3 + k))[0]

    for i in range(len(pts)):
        if js_min(read(i, 3, 2), read(i, 4, 2)) >= 0.3:
            points[i] = [(read(i, 3, k) + read(i, 4, k)) / 2 for k in (0, 1)]
    for i in range(2, len(pts) - 2):
        l = points[i - 2]
        r = points[i + 2]
        if l and r:
            v[i] = log1p(hypot(l[0] - r[0], l[1] - r[1]))
    end = min(len(pts), len(signal)) - 62
    mid = math.floor((end + 62) / 2)
    return {
        "unknown": "SyncStatus: Unknown" in meta,
        "gap": gap,
        "clock": clock,
        "unsafe": unsafe,
        "videoError": js_max(*[abs(t - i / 30) for i, t in enumerate(pts)]),
        "durationDiff": prev + 1 / 60 - pts[-1] - 1 / 30,
        "full": peak(v, signal, 62, end),
        "early": peak(v, signal, 62, mid),
        "late": peak(v, signal, mid, end),
    }


if __name__ == "__main__":
    dir = os.environ.get("CRONOS_DATA") or "/mnt/c/cronos_data_edit"
    data = extract(dir, lambda e: js_min(*[(a + b) / 2000 for a, b in e[5]]))
    result = []
    for d in data:
        session, phase, x = d["session"], d["phase"], d["x"]
        if re.fullmatch(r"S00[1-4]", session):
            continue
        row = check(os.path.join(dir, "CRONOS_SESSION", session, phase), x)
        if row:
            result.append({"session": session, "phase": phase, **row})
    root = Path(__file__).resolve().parent.parent
    out = (root.parent.parent.parent if root.parent.name == "worktrees" else root) / "data/others/lagqc"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(stringify(result, 2), encoding="utf8")
    print(len(result))
