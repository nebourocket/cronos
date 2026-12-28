import fs from "node:fs";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { extract } from "./annotation_bcd.mjs";
import { summarize } from "./accstudy.mjs";
import path from "node:path";

// 正のラグでは、映像より後の加速度を対応させます。
export function peak(v, a, lo, hi) {
  const curve = [];
  for (let k = -60; k <= 60; k++) {
    let n = 0,
      x = 0,
      y = 0,
      xx = 0,
      yy = 0,
      xy = 0;
    for (let i = lo; i < hi; i++) {
      const u = v[i],
        w = a[i + k];
      if (!Number.isFinite(u + w)) continue;
      n++;
      x += u;
      y += w;
      xx += u * u;
      yy += w * w;
      xy += u * w;
    }
    const den = (n * xx - x * x) * (n * yy - y * y);
    if (n >= 90 && den > 0)
      curve.push({ k, n, r: (n * xy - x * y) / Math.sqrt(den) });
  }
  if (!curve.length) return null;
  const best = curve.sort((x, y) => y.r - x.r)[0];
  const other = curve.find((d) => Math.abs(d.k - best.k) >= 15);
  return {
    ...best,
    zero: curve.find((d) => !d.k)?.r,
    ok:
      !!other &&
      best.r >= 0.3 &&
      best.r - other.r >= 0.05 &&
      Math.abs(best.k) < 60,
  };
}

function check(dir, R) {
  const files = fs.readdirSync(dir).filter((s) => /^zed.*\.mp4$/i.test(s));
  assert.equal(files.length, 1);
  const video = path.join(dir, files[0]);
  const pts = execFileSync(
    "ffprobe",
    [
      "-v",
      "error",
      "-select_streams",
      "v:0",
      "-show_entries",
      "packet=pts_time",
      "-of",
      "csv=p=0",
      video,
    ],
    { encoding: "utf8" },
  )
    .trim()
    .split("\n")
    .map(Number)
    .sort((a, b) => a - b);
  assert(pts.every(Number.isFinite));
  const np = fs.readFileSync(
    path.join(
      dir,
      "output",
      path.basename(video, ".mp4") + "_dog_pose_vitpose_huge.npy",
    ),
  );
  const off = 10 + np.readUInt16LE(8);
  const head = np.toString("ascii", 10, off);
  assert(
    head.includes("'<f4'") &&
      head.includes("False") &&
      head.includes("(" + pts.length + ", 17, 3)"),
    head + " " + pts.length,
  );
  const csv = fs.readFileSync(path.join(dir, "movella_dot.csv"), "utf8");
  const base = summarize(csv, R);
  if (!base.x) return null;
  const [meta, , ...rows] = csv.trim().split("\n");
  const t0 = +rows[0].split(",")[0],
    a = [],
    v = [],
    points = [];
  let prev = -1,
    gap = 0,
    unsafe = 0,
    clock = 0;
  for (const [i, row] of rows.entries()) {
    const f = row.split(",").map(Number),
      t = (f[0] - t0) / 10000;
    assert(t > prev);
    if (i) gap = Math.max(gap, t - prev);
    clock = Math.max(clock, Math.abs(t - i / 60));
    if (t < R && t + 1 >= R) unsafe++;
    prev = t;
    const j = Math.round(t * 30);
    (a[j] ??= []).push(Math.hypot(...f.slice(5, 8)));
  }
  const signal = Array.from({ length: a.length }, (_, i) => {
    const m = a.slice(Math.max(0, i - 1), i + 2).flat();
    return m.length ? Math.log1p(m.reduce((s, x) => s + x, 0) / m.length) : NaN;
  });
  for (let i = 0; i < pts.length; i++) {
    const read = (j, k) => np.readFloatLE(off + 4 * ((17 * i + j) * 3 + k));
    if (Math.min(read(3, 2), read(4, 2)) >= 0.3)
      points[i] = [0, 1].map((k) => (read(3, k) + read(4, k)) / 2);
  }
  for (let i = 2; i < pts.length - 2; i++) {
    const l = points[i - 2],
      r = points[i + 2];
    if (l && r) v[i] = Math.log1p(Math.hypot(l[0] - r[0], l[1] - r[1]));
  }
  const end = Math.min(pts.length, signal.length) - 62,
    mid = Math.floor((end + 62) / 2);
  return {
    unknown: meta.includes("SyncStatus: Unknown"),
    gap,
    clock,
    unsafe,
    videoError: Math.max(...pts.map((t, i) => Math.abs(t - i / 30))),
    durationDiff: prev + 1 / 60 - pts.at(-1) - 1 / 30,
    full: peak(v, signal, 62, end),
    early: peak(v, signal, 62, mid),
    late: peak(v, signal, mid, end),
  };
}
if (import.meta.main) {
  const dir = process.env.CRONOS_DATA || "/mnt/c/cronos_data_edit";
  const data = extract(dir, (e) =>
    Math.min(...e[5].map(([a, b]) => (a + b) / 2000)),
  );
  const result = [];
  for (const { session, phase, x } of data) {
    if (/^S00[1-4]$/.test(session)) continue;
    const row = check(path.join(dir, "CRONOS_SESSION", session, phase), x);
    if (row) result.push({ session, phase, ...row });
  }
  const root = path.resolve(import.meta.dirname, "..");
  const out = path.resolve(
    root,
    path.basename(path.dirname(root)) === "worktrees" ? "../../.." : ".",
    "data/others/lagqc",
  );
  fs.mkdirSync(out, { recursive: true });
  fs.writeFileSync(
    path.join(out, "result.json"),
    JSON.stringify(result, null, 2),
  );
  console.log(result.length);
}
