import json
import math
import os
import sys

from jscompat import js_min, stringify

with open("inputs.json", encoding="utf8") as f:
    data = json.load(f)


def read(d, dog):
    file = d["base"] + ("_dog_pose_fmpose3d.json" if dog else "_pose_rtmw3d.json")
    out = {}
    sep = '\n    {\n      "frame_idx"' if dog else '\n  {\n    "frame_idx"'
    pending = ""
    started = False
    with open(file, encoding="utf8") as stream:
        while chunk := stream.read(1048576):
            parts = (pending + chunk).split(sep)
            pending = parts.pop()
            if not started and parts:
                parts.pop(0)
                started = True
            for part in parts:
                s = (sep + part).strip()
                r = json.loads(s[:-1] if s.endswith(",") else s)
                if r["timestamp_sec"] >= d["r"]:
                    return out
                i = r["frame_idx"]
                if dog:
                    if not r.get("bbox_observed"):
                        continue
                    kp = r["keypoints_2d_raw"]
                    pts = [[kp[j]["x"], kp[j]["y"]] if kp[j]["score"] >= 0.1 else None for j in (18, 24)]
                    if all(pts):
                        out[i] = [r["timestamp_sec"], *pts, js_min(*[kp[j]["score"] for j in (18, 24)]), kp[7]]
                else:
                    role = [e for e in d["ids"] if i >= e[0] and i <= (math.inf if e[1] is None else e[1])]
                    assert len(role) <= 1
                    id = role[0][2] if role else None
                    if id not in (1, 2) or isinstance(id, bool):
                        continue
                    person = next(
                        (
                            p
                            for p in r["people"]
                            if p.get("track_id") == id and p.get("detected") and not p.get("assignment_ambiguous")
                        ),
                        None,
                    )
                    if not person or person.get("keypoints_2d_raw") is None:
                        continue
                    kp = person["keypoints_2d_raw"]
                    pts = []
                    for j in (0, 3, 4, 5, 6):
                        p = kp[j] if j < len(kp) else None
                        score = p[2] if p is not None and len(p) > 2 else None
                        pts.append(p[:2] if score is not None and score >= 0.3 else None)
                    if pts[3] and pts[4]:
                        out[i] = [r["timestamp_sec"], id, *pts]
    raise RuntimeError("short file or unexpected format " + file)


for d in [x for x in data if x["id"] % 6 == int(sys.argv[1])]:
    dest = "raw/" + str(d["id"]) + ".json"
    frames = []
    assert d["ids"] and os.path.exists(d["base"] + "_dog_pose_fmpose3d.json")
    dog = read(d, True)
    human = read(d, False)
    for i, (t, neck, nose, score, tail) in dog.items():
        if i not in human:
            continue
        s, id, *pts = human[i]
        assert abs(t - s) < 0.002 and s < d["r"] and t < d["r"]
        frames.append([i, t, id, neck, nose, *pts, score, tail])
    with open(dest, "w", encoding="utf8") as f:
        f.write(stringify(frames))
