import json
import os
import re
from pathlib import Path

from annotation_bcd import extract
from jscompat import js_min, log, stringify

dir = os.environ.get("CRONOS_DATA") or "/mnt/c/cronos_data_edit"
root = Path(__file__).resolve().parent.parent
out = (root.parent.parent.parent if root.parent.name == "worktrees" else root) / "data/others/lagqc"
qc = json.loads((out / "result.json").read_text(encoding="utf8"))
trials = extract(dir, lambda e: js_min(*[(a + b) / 2000 for a, b in e[5]]))


def parse_int(s):
    """parseInt(s) です (先頭の整数部分)。"""
    return int(re.match(r"\s*([+-]?\d+)", s, re.A).group(1))


# 直前試行とはセンサ記録だけを照合し、成否は読み込みません。
for row in qc:
    session, phase = row["session"], row["phase"]
    R = next(x for x in trials if x["session"] == session and x["phase"] == phase)["x"]

    def read(p):
        with open(os.path.join(dir, "CRONOS_SESSION", session, p, "movella_dot.csv"), encoding="utf8") as f:
            lines = f.read().strip().split("\n")[2:]
        return [",".join(l.split(",")[:8]) for l in lines]

    prev = set(read("PHASE" + str(int(phase[-1]) - 1)))
    now = read(phase)
    pre = [l for l in now if (parse_int(l) - parse_int(now[0])) / 10000 < R]
    row["pre"] = len(pre)
    row["repeat"] = len([l for l in pre if l in prev])
    row["totalRepeat"] = len([l for l in now if l in prev])
    assert row["pre"] > 0
(out / "overlap.json").write_text(stringify(qc, 2), encoding="utf8")
log([[a["session"], a["phase"], a["pre"], a["repeat"], a["totalRepeat"]] for a in qc if a["repeat"]])
