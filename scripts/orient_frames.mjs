import fs from "node:fs";
import assert from "node:assert/strict";
const data = JSON.parse(fs.readFileSync("inputs.json"));
async function read(d, dog) {
  const file = d.base + (dog ? "_dog_pose_fmpose3d.json" : "_pose_rtmw3d.json");
  const out = new Map();
  const sep = dog ? '\n    {\n      "frame_idx"' : '\n  {\n    "frame_idx"';
  let pending = "",
    started = false;
  for await (const chunk of fs.createReadStream(file, {
    encoding: "utf8",
    highWaterMark: 1048576,
  })) {
    const parts = (pending + chunk).split(sep);
    pending = parts.pop();
    if (!started && parts.length) {
      parts.shift();
      started = true;
    }
    for (let part of parts) {
      const r = JSON.parse((sep + part).trim().replace(/,$/, ""));
      if (r.timestamp_sec >= d.r) return out;
      const i = r.frame_idx;
      if (dog) {
        if (!r.bbox_observed) continue;
        const pts = [18, 24]
          .map((j) => r.keypoints_2d_raw[j])
          .map((p) => (p.score >= 0.1 ? [p.x, p.y] : null));
        if (pts.every(Boolean))
          out.set(i, [
            r.timestamp_sec,
            ...pts,
            Math.min(...[18, 24].map((j) => r.keypoints_2d_raw[j].score)),
            r.keypoints_2d_raw[7],
          ]);
      } else {
        const role = d.ids.filter(([a, b]) => i >= a && i <= (b ?? Infinity));
        assert(role.length <= 1);
        const id = role[0]?.[2];
        if (![1, 2].includes(id)) continue;
        const person = r.people.find(
          (p) => p.track_id === id && p.detected && !p.assignment_ambiguous,
        );
        if (!person?.keypoints_2d_raw) continue;
        const pts = [0, 3, 4, 5, 6]
          .map((j) => person.keypoints_2d_raw[j])
          .map((p) => (p?.[2] >= 0.3 ? p.slice(0, 2) : null));
        if (pts[3] && pts[4]) out.set(i, [r.timestamp_sec, id, ...pts]);
      }
    }
  }
  throw Error("short file or unexpected format " + file);
}
for (let d of data.filter((x) => x.id % 6 === +process.argv[2])) {
  const dest = "raw/" + d.id + ".json";
  const frames = [];
  assert(d.ids && fs.existsSync(d.base + "_dog_pose_fmpose3d.json"));
  {
    const dog = await read(d, true),
      human = await read(d, false);
    for (const [i, [t, neck, nose, score, tail]] of dog) {
      if (!human.has(i)) continue;
      const [s, id, ...pts] = human.get(i);
      assert(Math.abs(t - s) < 0.002 && s < d.r && t < d.r);
      frames.push([i, t, id, neck, nose, ...pts, score, tail]);
    }
  }
  fs.writeFileSync(dest, JSON.stringify(frames));
}
