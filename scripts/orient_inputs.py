import math
import os
import re
import subprocess

from annotation_bcd import extract
from jscompat import js_min, js_number, stringify, text

dir = os.environ.get("CRONOS_DATA") or "/mnt/c/cronos_data_edit"


def xml(f):
    return subprocess.run(
        ["unzip", "-p", dir + "/SESSION.xlsx", "xl/" + f + ".xml"], check=True, capture_output=True, encoding="utf8"
    ).stdout


def _number(v):
    """JavaScript の +v です (整数は整数のまま持ちます)。"""
    f = js_number(v)
    return int(f) if math.isfinite(f) and f.is_integer() else f


s = [re.sub(r"<[^>]*>", "", m.group(1)) for m in re.finditer(r"<si>(.*?)</si>", xml("sharedStrings"), re.S)]
table = {}
for m in re.finditer(r"<row .*?</row>", xml("worksheets/sheet2"), re.S):
    cells = {k: s[int(v)] if 't="s"' in t else _number(v) for k, t, v in re.findall(r'<c r="([A-Z]+)\d+"([^>]*?)><v>(.*?)</v>', m.group(0), re.A)}
    A, B, C, E, F, G = (cells.get(k) for k in "ABCEFG")
    if E is None or E == "" or (isinstance(E, float) and math.isnan(E)):
        continue
    table.setdefault(",".join(text(v) for v in (A, B, C)), []).append([E, math.inf if F is None else F, G])
rows = extract(
    dir,
    lambda e: {"human": e[0], "food": e[1], "r": js_min(*[(a + b) / 2000 for a, b in e[5]])},
)
data = []
for id, d in enumerate(rows):
    session, phase, x = d["session"], d["phase"], d["x"]
    base = dir + "/CRONOS_SESSION/" + session + "/" + phase + "/output/"
    cam = "web" if (session + "," + phase + ",web") in table else "camera"
    file = next(
        (
            f
            for f in sorted(os.listdir(base))
            if ("web" in f if cam == "web" else "web" not in f and "camera" in f) and f.endswith("_pose_rtmw3d.json")
        ),
        None,
    )
    ids = table.get(session + "," + phase + "," + cam)
    if not file or not ids:
        raise RuntimeError(session + phase)
    data.append(
        {
            "session": session,
            "phase": phase,
            "id": id,
            "cam": cam,
            **x,
            "base": base + file.replace("_pose_rtmw3d.json", "", 1),
            "ids": ids,
        }
    )
with open("inputs.json", "w", encoding="utf8") as f:
    f.write(stringify(data))
