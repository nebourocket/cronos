import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import {
  Worker,
  workerData,
  isMainThread,
  parentPort,
} from "node:worker_threads";
import { summarize, bouts, durations } from "./accstudy.mjs";
import {
  extract,
  folds,
  tune,
  fit,
  foldMetrics,
  bootstrap,
} from "./annotation_bcd.mjs";
const lags = [30, 6, 15, 45, 60];
const guard = 2;
const models = ["elastic_net", "ensemble"];
const choices = [false, true].flatMap((log) =>
  lags.map((lag, index) => ({ lag, index, log })),
);
const thresholds = [0.5, 1.5, 2, "relative"];
choices.push(
  { multi: true },
  ...thresholds.map((threshold) => ({ threshold })),
  { rfWeight: 0.25 },
  { rfWeight: 0.75 },
  { edge: true },
);
export function alternative(samples, median, threshold) {
  const level = threshold === "relative" ? 2 * median : threshold;
  assert(level > 0);
  const scaled = samples.map(([t, v]) => [t, v / level]);
  return [...bouts(scaled), ...durations(scaled)];
}
function inputs() {
  const dir = process.env.CRONOS_DATA || "/mnt/c/cronos_data_edit";
  const all = extract(dir, (e) =>
    Math.min(...e[5].map(([a, b]) => (a + b) / 2000)),
  );
  return all.map(({ session, phase, dog, y, x }) => {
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
    const a = summarize(csv, x - guard, false, lags);
    if (!a.x) return row;
    return {
      ...row,
      base: [...a.x, ...a.extra, ...a.duration],
      corr: a.correlations,
      edge: edgeContrast(a.samples, x - guard),
      alternative: thresholds.map((t) => alternative(a.samples, a.x[0], t)),
    };
  });
}
// 各候補の学習と評価を別々に行い、候補の選択には内側の指標だけを使います。
function evaluate({ rows, choice }) {
  const { index = 0, log, multi, threshold } = choice;
  const subset = (s) =>
    Object.fromEntries(
      ["train", "test"].map((k) => [
        k,
        s[k]
          .filter((r) => r.base)
          .map((r) => ({
            ...r,
            x: [
              ...(threshold
                ? [
                    ...r.base.slice(0, 5),
                    ...r.alternative[thresholds.indexOf(threshold)],
                  ]
                : r.base
              ).map((v, j) =>
                log && [0, 1, 2, 3, 4, 6, 7].includes(j)
                  ? Math.sign(v) * Math.log1p(Math.abs(v))
                  : v,
              ),
              ...(multi ? r.corr : [r.corr[index]]),
              ...(choice.edge ? r.edge : []),
            ],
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
      const hp = tune(inner, n, model, choice.rfWeight);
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
    predictions = [],
    fits = [];
  const outer = folds(rows, 5, 94);
  for (const set of [
    "baseline",
    "lag",
    "log",
    "joint",
    "average",
    "multi",
    "relative",
    "cut",
    "blend",
    "mix",
    "fixedLog",
    "edge",
  ])
    for (const [j, model] of models.entries()) {
      if (set === "mix" && model !== "ensemble") continue;
      const oof = outer.flatMap((s, i) => {
        const options = candidates.map((c, k) => ({ k, ...c[i][j] }));
        const allowed = options.filter(({ k }) => {
          const c = choices[k];
          if (set === "edge") return c.edge;
          if (c.edge) return false;
          if (set === "fixedLog") return k === 5;
          if (set === "mix") return k === 0 || c.rfWeight !== undefined;
          if (c.rfWeight !== undefined) return false;
          if (set === "multi") return c.multi;
          if (set === "relative") return c.threshold === "relative";
          if (set === "cut" || set === "blend")
            return k === 0 || c.threshold !== undefined;
          if (c.multi || c.threshold) return false;
          if (set === "baseline") return k === 0;
          if (set === "lag") return !c.log;
          if (set === "log") return c.log;
          return true;
        });
        const picked =
          set === "average" || set === "blend"
            ? allowed
            : [
                allowed.reduce((a, b) =>
                  b.hp.inner_auc > a.hp.inner_auc ? b : a,
                ),
              ];
        fits.push({ set, model, fold: i + 1, indices: picked.map((x) => x.k) });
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
            p: picked.reduce((sum, c) => sum + c.scores[t], 0) / picked.length,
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
    guard,
    choices,
    models,
    fits,
    candidates,
    metrics: runs.map(({ set, model, pooled }) => ({ set, model, ...pooled })),
  };
  bootstrap(runs, (k, v) => (result[k] = v));
  const root = path.resolve(import.meta.dirname, "..");
  const out = path.resolve(
    root,
    path.basename(path.dirname(root)) === "worktrees" ? "../../.." : ".",
    "data/others/lagfit",
  );
  fs.mkdirSync(out, { recursive: true });
  for (const [key, val] of Object.entries({ result, predictions, rows }))
    fs.writeFileSync(
      path.join(out, key + ".json"),
      JSON.stringify(val, null, 2),
    );
  console.table(result.metrics);
}

// 観察区間の両端で活動量を比較します。標本不足の窓は補完対象です。
export function edgeContrast(samples, end) {
  if (end < 6) return [null, null];
  const a = [],
    b = [];
  for (const [tick, m] of samples) {
    const t = (tick - samples[0][0]) / 10000;
    if (t < 3) a.push(m);
    if (t >= end - 3 && t < end) b.push(m);
  }
  if (Math.min(a.length, b.length) < 162) return [null, null];
  const mean = (x) => x.reduce((s, v) => s + v, 0) / x.length;
  const active = (x) => x.filter((v) => v >= 1).length / x.length;
  return [mean(b) - mean(a), active(b) - active(a)];
}
