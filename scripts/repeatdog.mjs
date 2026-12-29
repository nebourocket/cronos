import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import {
  folds,
  foldMetrics,
  fit,
  tune,
  scale,
  forest,
} from "./annotation_bcd.mjs";
const rootDir = path.resolve(import.meta.dirname, "..");
const data = path.resolve(
  rootDir,
  path.basename(path.dirname(rootDir)) === "worktrees" ? "../../.." : ".",
  "data/others",
);
const out = path.join(data, "repeatdog");
fs.mkdirSync(out, { recursive: true });
const save = (k, v) =>
  fs.writeFileSync(path.join(out, k + ".json"), JSON.stringify(v, null, 2));
const read = (k) => JSON.parse(fs.readFileSync(path.join(data, k + ".json")));
import {
  Worker,
  isMainThread,
  workerData,
  parentPort,
} from "node:worker_threads";
const rows = read("motion3/rows");
const observed = rows.filter((r) => r.base);
assert.equal(observed.length, 116);
const qc = read("lagqc/result");
for (const r of observed) {
  const q = qc.find((d) => d.session === r.session && d.phase === r.phase);
  assert(q.unknown && Math.abs(q.durationDiff) < 0.04 && r.base.length === 11);
}
const all = Array.from({ length: 11 }, (_, i) => i);
const sets = [all, all.slice(0, 10), [0, 1, 2, 3, 4, 10], all.slice(5)];
const grid = [];
for (const kind of ["balanced", "balancedExtra"])
  for (const depth of [3, 2, 5])
    for (const [set, cols] of sets.entries())
      grid.push({ kind, depth, set, cols });
function subset({ train, test }) {
  assert(test.every((r) => train.every((d) => d.dog !== r.dog)));
  return {
    train: train.filter((r) => r.base),
    test: test.filter((r) => r.base),
  };
}
function predict({ train, test }, { kind, depth, cols }, treesN = 100) {
  const row = (r) => ({ x: cols.map((j) => r.base[j]), y: r.y });
  const a = train.map(row),
    tr = scale(a, cols.length);
  const f = forest(
    a.map(tr),
    a.map((d) => d.y),
    cols.map((_, j) => j),
    depth,
    kind,
    940,
    treesN,
  );
  return test.map((d) => f(tr(row(d))));
}
function repeat(rep) {
  return folds(rows, 5, 94 + rep).map((s, i) => {
    const outer = subset(s),
      inner = folds(s.train, 4, 950 + 5 * rep + i).map(subset);
    const auc = grid.map(
      (h) =>
        foldMetrics(
          inner.flatMap((g, fold) =>
            predict(g, h).map((p, j) => ({ p, y: g.test[j].y, fold })),
          ),
        ).roc_auc,
    );
    assert(auc.every(Number.isFinite));
    const best = (indices) =>
      indices.reduce((k, j) => (auc[j] > auc[k] ? j : k));
    const rf = best(grid.keys().toArray().slice(0, 12)),
      extra = best(grid.keys().toArray().slice(12));
    const chosen = best([rf, extra]);
    const scores = {};
    for (const k of new Set([0, 12, rf, extra]))
      scores[k] = predict(outer, grid[k]);
    const en = fit(
      outer.train.map((r) => ({ x: r.base, y: r.y })),
      11,
      { lambda: 0.05, alpha: 0.25 },
    );
    const bigRF = predict(outer, grid[0], 1000),
      bigET = predict(outer, grid[12], 1000),
      previous = late(outer, inner);
    const predictions = outer.test.map((r, j) => ({
      id: observed.indexOf(r),
      dog: r.dog,
      y: r.y,
      fold: i + 1,
      bigRF: bigRF[j],
      bigET: bigET[j],
      bigMix: (bigRF[j] + bigET[j]) / 2,
      fixedMix: (scores[0][j] + scores[12][j]) / 2,
      previous: previous[j],
      hybrid: (bigRF[j] + previous[j]) / 2,
      baseline: scores[0][j],
      extra: scores[12][j],
      en: en.predict({ x: r.base }),
      rfTune: scores[rf][j],
      extraTune: scores[extra][j],
      selected: scores[chosen][j],
      average: (scores[rf][j] + scores[extra][j]) / 2,
    }));
    return { auc, rf, extra, chosen, predictions };
  });
}
if (!isMainThread) parentPort.postMessage(repeat(workerData));
else {
  const runs = await Promise.all(
    Array.from(
      { length: 10 },
      (_, workerData) =>
        new Promise((resolve, reject) => {
          new Worker(new URL(import.meta.url), { workerData })
            .once("message", resolve)
            .once("error", reject);
        }),
    ),
  );
  save("runs", runs);
  save("grid", grid);
}
// 同じ犬の抽出回数を全反復・全条件に共通にし、反復平均の差を評価します。
if (isMainThread) {
  const runs = read("repeatdog/runs").map((r) =>
    r.flatMap((g) => g.predictions),
  );
  const methods = [
    "baseline",
    "extra",
    "en",
    "rfTune",
    "extraTune",
    "selected",
    "average",
    "fixedMix",
    "bigRF",
    "bigET",
    "bigMix",
    "previous",
    "hybrid",
  ];
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const dogs = [...new Set(observed.map((r) => r.dog))];
  const metrics = methods.map((k) => {
    const scores = runs.map((r) =>
      r.map((d) => ({ fold: d.fold, dog: d.dog, y: d.y, p: d[k] })),
    );
    const stats = scores.map(foldMetrics);
    const groups = scores.map((r) => Map.groupBy(r, (d) => d.dog));
    let seed = 9494;
    const boot = [];
    for (let b = 0; b < 2000; b++) {
      const sample = dogs.map(
        () =>
          dogs[
            Math.floor(
              ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) /
                4294967296) *
                dogs.length,
            )
          ],
      );
      const values = groups.map(
        (g) => foldMetrics(sample.flatMap((d) => g.get(d))).roc_auc,
      );
      boot.push(values.every(Number.isFinite) ? mean(values) : null);
    }
    return { k, stats, boot };
  });
  const ci = (a) => {
    const v = a.filter(Number.isFinite).sort((x, y) => x - y);
    const q = (t) => {
      const i = t * (v.length - 1),
        j = Math.floor(i);
      return v[j] + (i - j) * (v[Math.ceil(i)] - v[j]);
    };
    return [q(0.025), q(0.975), v.length];
  };
  const results = metrics.map(({ k, stats, boot }) => {
    const vals = stats.map((s) => s.roc_auc);
    const avg = Object.fromEntries(
      ["roc_auc", "macro_f1", "balanced_accuracy", "ap"].map((key) => [
        key,
        mean(stats.map((s) => s[key])),
      ]),
    );
    return {
      k,
      ...avg,
      min: Math.min(...vals),
      max: Math.max(...vals),
      first: vals[0],
      ci: ci(boot),
      delta: avg.roc_auc - mean(metrics[0].stats.map((s) => s.roc_auc)),
      paired: ci(
        boot.map((v, i) =>
          v === null || metrics[0].boot[i] === null
            ? null
            : v - metrics[0].boot[i],
        ),
      ),
    };
  });
  save("result", results);
  save(
    "metrics",
    metrics.map(({ k, stats }) => ({ k, stats })),
  );
  console.table(
    results.map(({ k, roc_auc, min, max, macro_f1, delta }) => ({
      k,
      roc_auc,
      min,
      max,
      macro_f1,
      delta,
    })),
  );
}
// 既報の加速度・体幹速度統合も同じ反復で学習し直します。
function late(outer, inner) {
  const branches = [(r) => r.base, (r) => r.pose.slice(-1)].map((get) => {
    const subset = (s) =>
      Object.fromEntries(
        ["train", "test"].map((k) => [
          k,
          s[k].map((r) => ({ x: get(r), y: r.y })),
        ]),
      );
    const cv = inner.map(subset),
      n = get(outer.train[0]).length,
      hp = tune(cv, n, "elastic_net");
    const apply = (s) => s.test.map(fit(s.train, n, hp).predict);
    const val = cv.flatMap((s, fold) =>
      apply(s).map((p, j) => ({ fold, p, y: s.test[j].y })),
    );
    return { val, scores: apply(subset(outer)) };
  });
  const [a, b] = branches;
  const mix = (u, v, t) => (1 - t) * u + t * v;
  const score = (t) =>
    foldMetrics(a.val.map((r, i) => ({ ...r, p: mix(r.p, b.val[i].p, t) })))
      .roc_auc;
  const t = [0, 0.125, 0.25, 0.5].reduce((u, v) =>
    score(v) > score(u) ? v : u,
  );
  return a.scores.map((p, j) => mix(p, b.scores[j], t));
}
