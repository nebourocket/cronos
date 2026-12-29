import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import {
  folds,
  foldMetrics,
  bootstrap,
  scale,
  forest,
} from "./annotation_bcd.mjs";
const rootDir = path.resolve(import.meta.dirname, "..");
const data = path.resolve(
  rootDir,
  path.basename(path.dirname(rootDir)) === "worktrees" ? "../../.." : ".",
  "data/others",
);
const out = path.join(data, "stackdog");
fs.mkdirSync(out, { recursive: true });
const save = (k, v) =>
  fs.writeFileSync(path.join(out, k + ".json"), JSON.stringify(v, null, 2));
const read = (k) => JSON.parse(fs.readFileSync(path.join(data, k + ".json")));
const rows = read("motion3/rows"),
  qc = read("lagqc/result");
const old = read("latepose/predictions");
const examples = rows.filter((r) => r.base);
assert.equal(examples.length, 116);
const key = (r) => r.session + "/" + r.phase;
const ids = (part) =>
  part.filter((r) => r.base).map((r) => examples.indexOf(r));
const split = ({ train, test }) => {
  assert(test.every((r) => train.every((t) => t.dog !== r.dog)));
  return { train: ids(train), test: ids(test) };
};
const plan = folds(rows, 5, 94).map((s, i) => ({
  ...split(s),
  inner: folds(s.train, 4, 950 + i).map(split),
}));
const X = examples.map((r) => {
  const q = qc.find((d) => key(d) === key(r));
  assert(q.unknown && Math.abs(q.durationDiff) < 0.04);
  assert.equal(r.base.length, 11);
  return [...r.base, ...r.pose.slice(-3)];
});
const y = examples.map((r) => r.y);
const input = { X, y, plan };
if (process.argv[2] === "prepare") save("input", input);
else {
  assert.deepEqual(read("stackdog/input"), input);
  const predictions = [],
    runs = [];
  function add(set, scores) {
    assert.equal(scores.length, 116);
    const oof = plan.flatMap((s, i) =>
      s.test.map((j) => {
        const { session, phase, dog, y } = examples[j],
          p = scores[j];
        assert(Number.isFinite(p) && p >= 0 && p <= 1);
        return { set, session, phase, dog, y, fold: i + 1, p };
      }),
    );
    predictions.push(...oof);
    runs.push({
      set,
      model: "comparison",
      pooled: foldMetrics(oof),
      groups: Map.groupBy(oof, (d) => d.dog),
      samples: [],
    });
  }
  for (const [name, set, model] of [
    ["previous", "speedTuned", "elastic_net"],
    ["acc", "baseline", "ensemble"],
  ]) {
    const base = old.filter((r) => r.set === set && r.model === model);
    add(
      name,
      examples.map((d, j) => {
        const p = base.find((r) => key(r) === key(d));
        assert(
          p.dog === d.dog && p.y === d.y && plan[p.fold - 1].test.includes(j),
        );
        return p.p;
      }),
    );
  }
  for (const [set, p] of Object.entries(read("stackdog/scores"))) add(set, p);
  const seeds = [];
  const aggregate = X.map(() => 0);
  for (let seed = 940; seed < 960; seed++) {
    const pairs = plan.flatMap(({ train, test }, fold) => {
      const trainRows = train.map((i) => ({ x: X[i].slice(0, 11) })),
        transform = scale(trainRows, 11);
      const f = forest(
        trainRows.map(transform),
        train.map((i) => y[i]),
        Array.from({ length: 11 }, (_, j) => j),
        3,
        "balanced",
        seed,
      );
      return test.map((i) => {
        const p = f(transform({ x: X[i].slice(0, 11) }));
        aggregate[i] += p;
        if (seed === 940) assert.equal(p, read("stackdog/scores").balanced[i]);
        return { fold, y: y[i], p };
      });
    });
    seeds.push({ seed, ...foldMetrics(pairs) });
  }
  save("seeds", seeds);
  add("aggregate", aggregate.map(p => p / seeds.length));
  const result = {
    metrics: runs.map(({ set, pooled }) => ({ set, ...pooled })),
  };
  bootstrap(runs, (k, v) => (result[k] = v));
  save("result", result);
  save("predictions", predictions);
  console.table(
    result.metrics.map(({ set, roc_auc, macro_f1, balanced_accuracy, ap }) => ({
      set,
      roc_auc,
      macro_f1,
      balanced_accuracy,
      ap,
    })),
  );
}
