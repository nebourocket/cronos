import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import {
  extract,
  features,
  folds,
  fit,
  tune,
  foldMetrics,
  bootstrap,
} from "./annotation_bcd.mjs";
const names = ["median", "p90", "jerk", "change"];
const extra = ["iqr", "active", "longest", "starts"];
// 閾値以上の連続区間を測ります。欠測を挟む上昇は開始に数えません。
export function bouts(samples) {
  let start, last, longest = 0, active = 0, starts = 0, seconds = 0;
  for (const [tick, magnitude] of samples) {
    const dt = (tick - last) / 10000;
    const linked = dt <= config.gap;
    if (linked) seconds += dt;
    else start = undefined;
    if (magnitude >= config.threshold) {
      if (linked && start === undefined) starts++;
      start ??= tick;
      active++;
      longest = Math.max(longest, (tick - start) / 10000);
    } else start = undefined;
    last = tick;
  }
  assert(seconds > 0);
  return [active / samples.length, longest, starts * 60 / seconds];
}
const config = { rate: 60, coverage: 0.9, gap: 0.05, threshold: 1 };
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
function quantile(values, p) {
  const a = values.slice().sort((x, y) => x - y),
    r = p * (a.length - 1),
    i = Math.floor(r);
  return a[i] + (r - i) * (a[Math.ceil(r)] - a[i]);
}
// SampleTimeFine の起点をフェーズ開始とします。姿勢や注釈は加速度の入力に使いません。
export function summarize(csv, release) {
  const [meta, header, ...lines] = csv.trim().split(/\r?\n/);
  assert.equal(+meta.match(/OutputRate:\s*(\d+)/)[1], config.rate);
  const cols = ["SampleTimeFine", "FreeAcc_X", "FreeAcc_Y", "FreeAcc_Z"].map(
    (k) => header.split(",").indexOf(k),
  );
  assert(cols.every((i) => i >= 0));
  const halves = [[], []],
    jerk = [];
  let first, prev;
  const ticks = [], samples = [];
  for (const line of lines) {
    const parts = line.split(",");
    const [tick, ...v] = cols.map((i) =>
      parts[i]?.trim() ? Number(parts[i]) : NaN,
    );
    first ??= tick;
    const t = (tick - first) / 10000;
    assert(Number.isFinite(t));
    if (t >= release) break;
    ticks.push(tick);
    if (!v.every(Number.isFinite)) continue;
    halves[+(t >= release / 2)].push(Math.hypot(...v));
    samples.push([tick, Math.hypot(...v)]);
    if (prev) {
      const dt = (tick - prev.tick) / 10000;
      assert(dt > 0);
      if (dt <= config.gap)
        jerk.push(Math.hypot(...v.map((x, i) => x - prev.v[i])) / dt);
    }
    prev = { tick, v };
  }
  const coverage = halves.map((a) => a.length / ((release / 2) * config.rate));
  if (Math.min(...coverage) < config.coverage || !jerk.length)
    return { coverage, x: null };
  const a = halves.flat();
  const nominal = Math.ceil(config.rate * release);
  assert((ticks.length - 1) / config.rate < release);
  const step = quantile(
    ticks.slice(1).map((v, i) => v - ticks[i]),
    0.5,
  );
  return {
    extra: [quantile(a, 0.75) - quantile(a, 0.25), ...bouts(samples)],
    coverage,
    step,
    nominal,
    observed: ticks.length,
    x: [
      quantile(a, 0.5),
      quantile(a, 0.9),
      quantile(jerk, 0.5),
      mean(halves[1]) - mean(halves[0]),
    ],
  };
}
function main() {
  const dir = process.env.CRONOS_DATA || "/mnt/c/cronos_data_edit";
  const all = extract(dir, (events) => ({
    behavior: features(events).slice(0, 4),
    release: Math.min(...events[5].map(([a, b]) => (a + b) / 2000)),
  }));
  const qc = all.map(({ session, phase, x }) => {
    // 既存の装着不良記録に基づく除外です。
    if (/^S00[1-4]$/.test(session)) return { reason: "sensor" };
    const csv = fs.readFileSync(
      path.join(dir, "CRONOS_SESSION", session, phase, "movella_dot.csv"),
      "utf8",
    );
    const a = summarize(csv, x.release);
    return { ...a, reason: a.x ? "included" : "coverage" };
  });
  const keep = all.filter((r, i) => {
    r.acc = qc[i].x?.concat(qc[i].extra);
    return r.acc;
  });
  const result = {
    names: names.concat(extra),
    shorter: qc.filter((d) => d.x && d.observed < d.nominal).length,
    steps: [...new Set(qc.filter((d) => d.x).map((d) => d.step))],
    config,
    qc,
    total: all.length,
    n: keep.length,
    dogs: new Set(keep.map((d) => d.dog)).size,
    success: keep.filter((d) => d.y).length,
    fits: [],
  };
  const runs = [],
    predictions = [];
  // 先に元の犬分割を再現し、その後に全条件で同じ試行を除きます。
  const subset = (s, cols) =>
    Object.fromEntries(
      ["train", "test"].map((k) => [
        k,
        s[k]
          .filter((r) => r.acc)
          .map((r) => ({
            ...r,
            x: cols ? cols.map((j) => r.acc[j]) : r.x.behavior,
          })),
      ]),
    );
  const allCols = names.map((_, i) => i);
  const choices = Array.from({ length: 15 }, (_, i) =>
    allCols.filter((j) => (i + 1) & (1 << j)),
  )
    .filter((a) => a.length >= 2)
    .sort((a, b) => a.length - b.length);
  for (const set of ["behavior", "acc", "selected", "expanded"])
    for (const model of ["elastic_net", "ensemble"]) {
      const oof = folds(all, 5, 94).flatMap((s, i) => {
        const inner = folds(s.train, 4, 950 + i);
        let best;
        for (const cols of set === "selected"
          ? choices
          : set === "expanded" ? [result.names.map((_, j) => j)]
          : [set === "acc" ? allCols : null]) {
          const n = cols?.length ?? 4;
          const hp = tune(
            inner.map((g) => subset(g, cols)),
            n,
            model,
          );
          if (!best || hp.inner_auc > best.hp.inner_auc) best = { cols, n, hp };
        }
        const { cols, n, hp } = best;
        const { train, test } = subset(s, cols);
        for (const g of [s, ...inner])
          assert(g.test.every((r) => g.train.every((d) => d.dog !== r.dog)));
        const { w, predict } = fit(train, n, hp);
        result.fits.push({
          set,
          model,
          fold: i + 1,
          columns: cols?.map((j) => result.names[j]),
          w,
          hp,
        });
        return test.map((r) => ({
          session: r.session,
          phase: r.phase,
          dog: r.dog,
          y: r.y,
          p: predict(r),
          fold: i + 1,
          set,
          model,
        }));
      });
      assert.equal(oof.length, keep.length);
      predictions.push(...oof);
      runs.push({
        set,
        model,
        pooled: foldMetrics(oof),
        groups: Map.groupBy(oof, (d) => d.dog),
        samples: [],
      });
    }
  bootstrap(runs, (k, v) => (result[k] = v));
  result.metrics = runs.map(({ set, model, pooled }) => ({
    set,
    model,
    ...pooled,
  }));
  const root = path.resolve(import.meta.dirname, "..");
  const out = path.resolve(
    root,
    path.basename(path.dirname(root)) === "worktrees" ? "../../.." : ".",
    "data/others/bouts",
  );
  fs.mkdirSync(out, { recursive: true });
  for (const [k, v] of Object.entries({ result, predictions }))
    fs.writeFileSync(path.join(out, k + ".json"), JSON.stringify(v, null, 2));
  console.log(result.n, result.dogs, result.success);
}
if (import.meta.main) main();
