import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { folds, tune, fit, foldMetrics, bootstrap } from "./annotation_bcd.mjs";
const rootDir = path.resolve(import.meta.dirname, "..");
const data = path.resolve(
  rootDir,
  path.basename(path.dirname(rootDir)) === "worktrees" ? "../../.." : ".",
  "data/others",
);
const read = (k) => JSON.parse(fs.readFileSync(path.join(data, k + ".json")));
const rows = read("motion3/rows");
const qc = read("lagqc/result");
const observed = rows.filter((r) => r.base);
assert.equal(observed.length, 116);
const checks = observed.map((r) =>
  qc.find((q) => q.session === r.session && q.phase === r.phase),
);
assert(checks.every((q) => q && q.unknown && Math.abs(q.durationDiff) < 0.04));
const inputs = {
  acc: (r) => r.base,
  pose: (r) => r.pose.slice(-3),
  direction: (r) => r.pose.slice(-3, -1),
  speed: (r) => r.pose.slice(-1),
  early: (r) => r.early,
  earlyPose: (r) => r.earlyAll.slice(-3),
  earlySpeed: (r) => r.earlyAll.slice(-1),
};
const models = ["elastic_net", "ensemble"];
// 加速度と姿勢で同じ犬分割を使い、内側の予測を同じ行順で保存します。
function branch(outer, inner, get, model) {
  const subset = (s) =>
    Object.fromEntries(
      ["train", "test"].map((k) => [
        k,
        s[k].filter((r) => r.base).map((r) => ({ ...r, x: get(r) })),
      ]),
    );
  const train = subset(outer),
    cv = inner.map(subset);
  const n = train.train[0].x.length;
  const hp = tune(cv, n, model);
  const val = cv.flatMap((s, fold) => {
    const f = fit(s.train, n, hp);
    return s.test.map((r) => ({ fold, y: r.y, p: f.predict(r) }));
  });
  const f = fit(train.train, n, hp);
  return { hp, w: f.w, val, scores: train.test.map((d) => f.predict(d)) };
}
const settings = {
  baseline: ["acc", "pose", 0],
  poseOnly: ["acc", "pose", 1],
  half: ["acc", "pose", 0.5],
  quarter: ["acc", "pose", 0.25],
  direction: ["acc", "direction", 0.25],
  speed: ["acc", "speed", 0.25],
  speedTuned: ["acc", "speed", null],
  speedEarly: ["early", "earlySpeed", 0.25],
  speedAvailable: ["acc", "speed", 0.25],
  tuned: ["acc", "pose", null],
  early: ["early", "earlyPose", 0.25],
  windows: ["acc", "early", 0.5],
};
const mix = (a, b, t) => (1 - t) * a + t * b;
const outer = folds(rows, 5, 94);
const candidates = outer.map((s, i) => {
  const inner = folds(s.train, 4, 950 + i);
  for (const g of [s, ...inner])
    assert(g.test.every((r) => g.train.every((t) => t.dog !== r.dog)));
  return Object.fromEntries(
    models.map((model) => [
      model,
      Object.fromEntries(
        Object.entries(inputs).map(([key, get]) => [
          key,
          branch(s, inner, get, model),
        ]),
      ),
    ]),
  );
});
const runs = [],
  predictions = [],
  weights = [];
for (const [set, [x, z, fixed]] of Object.entries(settings))
  for (const model of models) {
    const oof = outer.flatMap((s, i) => {
      const a = candidates[i][model][x],
        b = candidates[i][model][z];
      const score = (t) =>
        foldMetrics(a.val.map((r, j) => ({ ...r, p: mix(r.p, b.val[j].p, t) })))
          .roc_auc;
      const t =
        fixed ??
        [0, 0.125, 0.25, 0.5].reduce((u, v) => (score(v) > score(u) ? v : u));
      weights.push({ set, model, fold: i + 1, t });
      return s.test
        .filter((r) => r.base)
        .map(({ session, phase, dog, y, pose }, j) => ({
          set,
          model,
          session,
          phase,
          dog,
          y,
          fold: i + 1,
          p: mix(
            a.scores[j],
            b.scores[j],
            set === "speedAvailable" && pose.at(-1) === null ? 0 : t,
          ),
        }));
    });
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
  settings,
  weights,
  candidates,
  clear: checks.filter((q) => q.full?.ok).length,
  metrics: runs.map(({ set, model, pooled }) => ({ set, model, ...pooled })),
};
bootstrap(runs, (k, v) => (result[k] = v));
const out = path.join(data, "latepose");
fs.mkdirSync(out, { recursive: true });
for (const [key, val] of Object.entries({ result, predictions }))
  fs.writeFileSync(path.join(out, key + ".json"), JSON.stringify(val, null, 2));
console.table(
  result.metrics.map(({ model, set, roc_auc, macro_f1 }) => ({
    model,
    set,
    roc_auc,
    macro_f1,
  })),
);
