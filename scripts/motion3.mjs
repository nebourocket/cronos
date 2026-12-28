import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import {
  Worker,
  workerData,
  isMainThread,
  parentPort,
} from "node:worker_threads";
import { summarize } from "./accstudy.mjs";
import {
  extract,
  folds,
  tune,
  fit,
  foldMetrics,
  bootstrap,
} from "./annotation_bcd.mjs";
const rootDir = path.resolve(import.meta.dirname, "..");
const data = path.resolve(
  rootDir,
  path.basename(path.dirname(rootDir)) === "worktrees" ? "../../.." : ".",
  "data/others",
);
const read = (name) =>
  JSON.parse(fs.readFileSync(path.join(data, "orient", name + ".json")));
const models = ["elastic_net", "ensemble"];
const choices = [
  "baseline",
  "axes",
  "pattern",
  "pose",
  "minus",
  "plus",
  "both",
  "all",
  "early",
  "earlyAll",
];
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const rms = (a) => Math.sqrt(mean(a.map((x) => x * x)));
// 低活動を連続して観測した後の再開を数えます。欠測を跨ぎません。
export function patterns(samples) {
  let start,
    prev,
    count = 0,
    slow = 0,
    fast = 0,
    n = 0;
  for (const [t, m] of samples) {
    if (!prev || t - prev[0] > 500) start = undefined;
    else {
      const rate = (Math.abs(m - prev[1]) * 10000) / (t - prev[0]);
      n++;
      fast += rate >= 20;
      slow += rate < 2;
    }
    if (m < 1) start ??= t;
    else {
      if (start !== undefined && prev[0] - start >= 5000) count++;
      start = undefined;
    }
    prev = [t, m];
  }
  return [fast / n, slow / n, (count * 3600) / samples.length];
}
const sub = (a, b) => a.map((v, i) => v - b[i]),
  norm = (a) => Math.hypot(...a);
const cos = (a, b) => (a[0] * b[0] + a[1] * b[1]) / norm(a) / norm(b);
// 画像平面上の方向と、同一IDの両端の体幹中点の変位を使います。
function posture(d, end, offset = 0) {
  const { width: w, fps } = JSON.parse(
    fs.readFileSync(d.base + "_pose_rtmw3d.manifest.json"),
  ).video;
  const head = [],
    body = [],
    speed = [],
    track = new Map();
  for (const [i, t, id, n, b, c, , , , , score, tail] of read("raw/" + d.id)) {
    if (
      t + offset < 0 ||
      t + offset >= end ||
      !c ||
      score < 0.3 ||
      tail.score < 0.1
    )
      continue;
    const a = [tail.x, tail.y],
      h = sub(b, n),
      v = sub(n, a),
      line = sub(c, b);
    if (
      norm(h) < 0.005 * w ||
      norm(v) < 0.005 * w ||
      norm(line) < 0.025 * w ||
      norm(sub(b, a)) <= norm(v)
    )
      continue;
    head.push(cos(h, line));
    body.push(cos(v, line));
    const mid = n.map((x, j) => (x + a[j]) / 2);
    const p = track.get(i - Math.round(fps / 5));
    if (p && p.id === id && Math.abs(t - p.t - 0.2) < 0.04)
      speed.push(norm(sub(mid, p.mid)) / w / (t - p.t));
    track.set(i, { mid, t, id });
  }
  return [head, body, speed].map((x) =>
    x.length >= fps * 0.5 ? mean(x) : null,
  );
}
function inputs() {
  const dir = process.env.CRONOS_DATA || "/mnt/c/cronos_data_edit",
    meta = read("inputs");
  return extract(dir, (e) =>
    Math.min(...e[5].map(([a, b]) => (a + b) / 2000)),
  ).map(({ session, phase, dog, y, x }, i) => {
    const row = { session, phase, dog, y };
    if (
      /^S00[1-4]$/.test(session) ||
      (session === "S013" && phase === "PHASE2")
    )
      return row;
    const csv = fs.readFileSync(
      path.join(dir, "CRONOS_SESSION", session, phase, "movella_dot.csv"),
      "utf8",
    );
    assert(csv.includes("Sensor fusion Mode"));
    const d = meta[i];
    assert(d.session === session && d.phase === phase && d.r === x);
    for (const guard of [2, 3]) {
      const vectors = [],
        a = summarize(csv, x - guard, false, [30], vectors);
      if (!a.x) {
        assert(guard === 2);
        return row;
      }
      const base = [...a.x, ...a.extra, ...a.duration, ...a.correlations];
      const axes = [
        rms(vectors.map((v) => v[2])),
        rms(vectors.map(([u, v]) => Math.hypot(u, v))),
      ];
      const pattern = patterns(a.samples),
        pose = posture(d, x - guard);
      const all = [...base, ...axes, ...pattern, ...pose];
      assert(all.every((v) => v === null || Number.isFinite(v)));
      if (guard === 2)
        Object.assign(row, {
          base,
          baseline: base,
          axes: [...base, ...axes],
          pattern: [...base, ...pattern],
          pose: [...base, ...pose],
          minus: [...base, ...posture(d, x - guard, -1)],
          plus: [...base, ...posture(d, x - guard, 1)],
          both: [...base, ...axes, ...pattern],
          all,
        });
      else Object.assign(row, { early: base, earlyAll: all });
    }
    return row;
  });
}
function evaluate({ rows, choice }) {
  const subset = (s) =>
    Object.fromEntries(
      ["train", "test"].map((k) => [
        k,
        s[k]
          .filter((r) => r.base)
          .map((r) => ({
            ...r,
            x: r[choice],
          })),
      ]),
    );
  return folds(rows, 5, 94).map((s, i) => {
    const inner = folds(s.train, 4, 950 + i).map(subset);
    const outer = subset(s);
    for (const g of [outer, ...inner])
      assert(g.test.every((r) => g.train.every((t) => t.dog !== r.dog)));
    return models.map((model) => {
      const n = outer.train[0].x.length;
      const hp = tune(inner, n, model);
      const { w, predict } = fit(outer.train, n, hp);
      const scores = outer.test.map((r) => predict(r));
      return { hp, w, scores };
    });
  });
}
if (!isMainThread) parentPort.postMessage(evaluate(workerData));
else if (import.meta.main) {
  const rows = inputs();
  const candidates = await Promise.all(
    choices.map(
      (choice) =>
        new Promise((resolve, reject) => {
          const worker = new Worker(new URL(import.meta.url), {
            workerData: { rows, choice },
          });
          worker.once("message", resolve);
          worker.once("error", reject);
        }),
    ),
  );
  const runs = [],
    predictions = [];
  const outer = folds(rows, 5, 94);
  for (const [k, set] of choices.entries())
    for (const [j, model] of models.entries()) {
      const oof = outer.flatMap((s, i) => {
        return s.test
          .filter((r) => r.base)
          .map(({ session, phase, dog, y }, t) => ({
            set,
            model,
            session,
            phase,
            dog,
            y,
            fold: i + 1,
            p: candidates[k][i][j].scores[t],
          }));
      });
      assert.equal(oof.length, rows.filter((r) => r.base).length);
      predictions.push(...oof);
      runs.push({
        set,
        model,
        pooled: foldMetrics(oof),
        groups: Map.groupBy(oof, (d) => d.dog),
        samples: [],
      });
    }
  const result = {
    guards: [2, 3],
    choices,
    models,
    candidates,
    metrics: runs.map(({ set, model, pooled }) => ({ set, model, ...pooled })),
  };
  bootstrap(runs, (k, v) => (result[k] = v));
  const root = path.resolve(import.meta.dirname, "..");
  const out = path.resolve(
    root,
    path.basename(path.dirname(root)) === "worktrees" ? "../../.." : ".",
    "data/others/motion3",
  );
  fs.mkdirSync(out, { recursive: true });
  for (const [key, val] of Object.entries({ result, predictions, rows }))
    fs.writeFileSync(
      path.join(out, key + ".json"),
      JSON.stringify(val, null, 2),
    );
  console.table(result.metrics);
}
