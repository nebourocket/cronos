import fs from "node:fs";
import assert from "node:assert/strict";
import {
  extract,
  folds,
  fit,
  tune,
  foldMetrics,
  bootstrap,
  metrics,
} from "./annotation_bcd.mjs";
const read = (f) => JSON.parse(fs.readFileSync(f + ".json"));
const data = read("inputs"),
  rows = extract(process.env.CRONOS_DATA || "/mnt/c/cronos_data_edit");
const result = {
  trials: rows.length,
  success: rows.filter((d) => d.y).length,
  dogs: new Set(rows.map((d) => d.dog)).size,
};
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const sub = (a, b) => a.map((x, j) => x - b[j]),
  norm = (a) => Math.hypot(...a);
const cos = (a, b) =>
  a.reduce((s, x, j) => s + x * b[j], 0) / norm(a) / norm(b);
const settings = {
  confidence: 0.3,
  overlap: 0.025,
  tailConfidence: 0.1,
  minSeconds: 0.5,
  dogLength: 0.005,
  humanLength: 0.003,
};
result.settings = settings;
// 目視判定は撮影時の各試行・フレームに対応します。
const checks = fs
  .readFileSync(new URL("orient_review.csv", import.meta.url), "utf8")
  .trim()
  .split("\n")
  .slice(1)
  .map((l) => {
    const [session, phase, cam, frame, status] = l.split(",");
    return { session, phase, cam, frame: +frame, status };
  });
const series = { raw: [], clean: [] };
const features = [];
assert.equal(rows.length, data.length);
for (const d of data) {
  const row = rows[d.id];
  assert.equal(row.session, d.session);
  assert.equal(row.phase, d.phase);
  const { width: w, fps } = read(d.base + "_pose_rtmw3d.manifest").video;
  const samples = [];
  for (const [i, t, id, n, b, c, l, r, , , score, tail] of read(
    "raw/" + d.id,
  )) {
    assert(
      t >= 0 &&
        t < d.r &&
        d.ids.some(
          ([start, end, k]) =>
            i >= start &&
            i <= (end ?? Infinity) &&
            id === k &&
            [1, 2].includes(k),
        ),
    );
    if (!c || !l || !r) continue;
    const dog = sub(b, n),
      human = sub(
        c,
        l.map((x, k) => (x + r[k]) / 2),
      ),
      line = sub(c, b);
    if (
      norm(dog) < w * settings.dogLength ||
      norm(human) < w * settings.humanLength ||
      !norm(line)
    )
      continue;
    const base = [tail.x, tail.y];
    const clean =
      score >= settings.confidence &&
      norm(line) >= settings.overlap * w &&
      (tail.score < settings.tailConfidence ||
        norm(sub(b, base)) > norm(sub(n, base)));
    for (const q of checks)
      if (
        q.session === d.session &&
        q.phase === d.phase &&
        q.cam === d.cam &&
        q.frame === i
      )
        q.clean = clean;
    samples.push({
      clean,
      dog: row.dog,
      y: +[...d.human, ...d.food].some(
        ([a, b]) => a <= t * 1000 && t * 1000 < b,
      ),
      toward: cos(dog, line),
      opposite: -cos(dog, human),
    });
  }
  const entry = {};
  for (const key of Object.keys(series)) {
    const a = samples.filter((s) => key === "raw" || s.clean);
    const ok = a.length >= fps * settings.minSeconds;
    if (ok) series[key].push(...a);
    entry[key] = ok ? mean(a.map((s) => s.toward)) : null;
  }
  features.push(entry);
}
assert(checks.every((x) => typeof x.clean === "boolean"));
result.checks = checks;
result.features = features;
for (const [key, a] of Object.entries(series)) {
  const pairs = [];
  for (const g of Map.groupBy(a, (d) => d.dog).values()) {
    const values = ["opposite", "toward"].map(
      (k) => metrics(g.map((d) => ({ p: d[k], y: d.y }))).roc_auc,
    );
    if (!values.includes(null)) pairs.push(values);
  }
  result[key] = {
    frames: a.length,
    trials: features.filter((d) => d[key] !== null).length,
    dogs: pairs.length,
    opposite: mean(pairs.map((a) => a[0])),
    toward: mean(pairs.map((a) => a[1])),
    wins: pairs.filter(([a, b]) => b > a).length,
  };
}
const runs = [],
  predictions = [],
  fits = [];
for (const set of ["B", "raw", "clean"]) {
  const n = set === "B" ? 4 : 5;
  const input = rows.map((r, i) => ({
    ...r,
    x: r.x.slice(0, 4).concat(set === "B" ? [] : [features[i][set]]),
  }));
  const outer = folds(input, 5, 94);
  for (const model of ["elastic_net", "ensemble"]) {
    const oof = outer.flatMap(({ train, test }, i) => {
      const inner = folds(train, 4, 950 + i);
      for (const s of [{ train, test }, ...inner])
        assert(s.train.every((a) => s.test.every((b) => b.dog !== a.dog)));
      const hp = tune(inner, n, model);
      const { predict, w } = fit(train, n, hp);
      fits.push({ set, model, fold: i + 1, hp, w });
      return test.map(({ x, ...d }) => ({
        ...d,
        set,
        model,
        fold: i + 1,
        p: predict({ x }),
      }));
    });
    predictions.push(...oof);
    runs.push({
      set,
      model,
      pooled: foldMetrics(oof),
      groups: Map.groupBy(oof, (r) => r.dog),
      samples: [],
    });
  }
}
bootstrap(runs, (name, values) => (result[name] = values));
result.fits = fits;
result.metrics = runs.map(({ set, model, pooled }) => ({
  set,
  model,
  ...pooled,
}));
fs.writeFileSync("predictions.json", JSON.stringify(predictions));
fs.writeFileSync("results.json", JSON.stringify(result, null, 2));
