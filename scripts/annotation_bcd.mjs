/**
 * SESSION.xlsx の Sheet1 で C 列のフォルダに注釈がある試行2・3だけを使います。
 * 1行は1試行で、N 列の犬を分割と再標本化の単位、I 列の成功を1とします。
 * 時刻はミリ秒です。最初の探索開始合図の中点で示範を区切ります。
 * 特徴の順は feature_catalog.csv の bcd 行に対応し、欠測は学習内中央値で補います。
 * 内側の分割内ROC AUCを成功・失敗のペア数で加重した値の最大（同点は先頭）で設定を選び、外側学習で再適合します。
 * RFは非ゼロ係数の列だけを使い、全列がゼロなら各木は根の成功割合を返します。
 * 信頼区間は固定したOOF予測の犬単位の変動で、再学習の変動は含みません。
 */
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
const names =
  "gaze gaze_food nose speech_rate response latency gaze_pre gaze_post nose_post".split(
    " ",
  );
const root = path.resolve(import.meta.dirname, "..");
const repo =
  path.basename(path.dirname(root)) === "worktrees"
    ? path.resolve(root, "../../..")
    : root;
const output = path.join(repo, "data/others/annotation_bcd");
const labels = [
  "LOOKING_AT_PARTICIPANT",
  "LOOKING_AT_PARTICIPANT_WITH_FOOD",
  "NOSE_TO_GROUND",
  "SPEAKING_TO_DOG",
  "PRESENTING_FOOD",
  "FOOD_SEARCH_INITIATION",
];
function merge(events) {
  const out = [];
  for (const [a, b] of [...events].sort(([a], [b]) => a - b)) {
    const last = out.at(-1);
    if (last && a <= last[1]) last[1] = Math.max(b, last[1]);
    else out.push([a, b]);
  }
  return out;
}
export function features([human, food, nose, talk, show, release]) {
  const r = Math.min(...release.map(([a, b]) => (a + b) / 2));
  assert(Number.isFinite(r) && r >= 2000);
  const frac = (events, a = 0, b = r) =>
    merge(events).reduce(
      (s, [l, h]) => s + Math.max(0, Math.min(h, b) - Math.max(l, a)),
      0,
    ) /
    (b - a);
  const gaze = merge([...human, ...food]),
    speech = talk.filter(([t]) => t < r);
  const first = Math.min(...show.map(([a]) => a));
  const look = gaze.find(([a, b]) => a < r && b > first);
  const hits = speech.filter(([t]) =>
    gaze.some(([a]) => a >= t && a <= t + 2000 && a < r),
  );
  return [
    frac(human),
    frac(food),
    frac(nose),
    (speech.length * 60000) / r,
    speech.length ? hits.length / speech.length : null,
    first < r && look ? Math.max(0, look[0] - first) / 1000 : null,
    frac(gaze, r - 2000, r),
    frac(gaze, r, r + 2000),
    frac(nose, r, r + 2000),
  ];
}
export function extract(dir, describe = features) {
  const xml = (file) =>
    execFileSync(
      "unzip",
      ["-p", path.join(dir, "SESSION.xlsx"), "xl/" + file + ".xml"],
      { encoding: "utf8", maxBuffer: 1e7 },
    );
  const strings = [
    ...xml("sharedStrings").matchAll(/<si><t[^>]*>(.*?)<\/t>/g),
  ].map((m) => m[1]);
  const rows = [];
  // SESSION.xlsx の保存済みの値を使い、対象のフォルダだけを読みます。
  for (const [row] of xml("worksheets/sheet1").matchAll(/<row .*?<\/row>/gs)) {
    const folder = row.match(/<v>(CRONOS_SESSION\/(S\d+)\/(PHASE[23]))<\/v>/);
    if (!folder) continue;
    const file = path.join(dir, folder[1], "annotation.eaf");
    if (!fs.existsSync(file)) continue;
    const cells = Object.fromEntries(
      [
        ...row.matchAll(
          /<c r="([A-Z]+)\d+"([^>]*)>(?:(?!<\/c>).)*?<v>(.*?)<\/v>/gs,
        ),
      ].map(([, k, t, v]) => [k, t.includes('t="s"') ? strings[+v] : v]),
    );
    const { N: dog, I: y } = cells;
    assert(dog && /^[01]$/.test(y), folder[1]);
    const eaf = fs.readFileSync(file, "utf8");
    const times = Object.fromEntries(
      [...eaf.matchAll(/TIME_SLOT_ID="(.*?)"\s+TIME_VALUE="(\d+)"/g)].map(
        ([, k, v]) => [k, +v],
      ),
    );
    const events = labels.map(() => []);
    for (const [, a, b, label] of eaf.matchAll(
      /TIME_SLOT_REF1="([^"]+)"\s+TIME_SLOT_REF2="([^"]+)"[^>]*>\s*<ANNOTATION_VALUE>(.*?)<\/ANNOTATION_VALUE>/g,
    )) {
      const j = labels.indexOf(label);
      if (j >= 0) {
        assert(times[a] < times[b]);
        events[j].push([times[a], times[b]]);
      }
    }
    labels.forEach((l, i) =>
      assert.equal(
        events[i].length,
        eaf.split(">" + l + "</ANNOTATION_VALUE>").length - 1,
      ),
    );
    rows.push({
      session: folder[2],
      phase: folder[3],
      dog,
      y: +y,
      x: describe(events),
    });
  }
  const expected = fs.globSync("CRONOS_SESSION/*/PHASE[23]/annotation.eaf", {
    cwd: dir,
  });
  assert.deepEqual(
    rows
      .map(
        (d) =>
          "CRONOS_SESSION/" + d.session + "/" + d.phase + "/annotation.eaf",
      )
      .sort(),
    expected.sort(),
  );
  return rows;
}
function csv(name, rows) {
  const keys = Object.keys(rows[0]);
  fs.mkdirSync(output, { recursive: true });
  fs.writeFileSync(
    path.join(output, name + ".csv"),
    [keys, ...rows.map((row) => keys.map((k) => row[k]))]
      .map((r) =>
        r
          .map((v) => {
            assert(v === null || typeof v === "string" || Number.isFinite(v));
            assert(!/[,\n"]/.test(v));
            return v;
          })
          .join(","),
      )
      .join("\n") + "\n",
  );
}
function main() {
  const rows = extract(process.env.CRONOS_DATA || "/mnt/c/cronos_data_edit");
  csv(
    "features",
    rows.map(({ x, ...d }) => ({
      ...d,
      ...Object.fromEntries(names.map((n, i) => [n, x[i]])),
    })),
  );
  console.log(
    rows.length,
    new Set(rows.map((d) => d.dog)).size,
    rows.filter((d) => d.y).length,
  );
  evaluate(rows);
}
function random(seed) {
  return () =>
    (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
}
function shuffle(values, rng) {
  const a = [...values];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
export function folds(rows, k, seed) {
  const dogs = shuffle(new Set(rows.map((d) => d.dog)), random(seed));
  return Array.from({ length: k }, (_, i) => {
    const held = new Set(dogs.filter((_, j) => j % k === i));
    const train = rows.filter((d) => !held.has(d.dog)),
      test = rows.filter((d) => held.has(d.dog));
    assert.equal(new Set(train.map((d) => d.y)).size, 2);
    return { train, test };
  });
}
const sum = (a) => a.reduce((x, y) => x + y, 0);
const mean = (a) => sum(a) / a.length;
const sd = (a) => {
  const m = mean(a);
  return Math.sqrt(mean(a.map((x) => (x - m) ** 2)));
};
function quantile(a, p) {
  const i = (a.length - 1) * p,
    l = Math.floor(i);
  return a[l] + (a[Math.ceil(i)] - a[l]) * (i - l);
}
export function scale(train, n) {
  const params = Array.from({ length: n }, (_, i) => {
    const col = train.map((d) => d.x[i]);
    const obs = col.filter((v) => v !== null).sort((a, b) => a - b);
    assert(obs.length);
    const median = quantile(obs, 0.5),
      filled = col.map((v) => v ?? median);
    return { median, m: mean(filled), s: sd(filled) || 1 };
  });
  return (d) =>
    params.map(({ median, m, s }, j) => ((d.x[j] ?? median) - m) / s);
}
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
// 平均負対数尤度に L1 と L2 を加え、近接勾配法で最小化します。
function logistic(X, Y, lambda, alpha) {
  const w = X[0].map(() => 0),
    step = 1 / ((w.length + 1) / 4 + lambda * (1 - alpha));
  let bias = 0;
  for (let iter = 0; iter < 50000; iter++) {
    const err = X.map((x, i) => sigmoid(bias + dot(w, x)) - Y[i]);
    const db = step * mean(err);
    bias -= db;
    let delta = Math.abs(db);
    for (let j = 0; j < w.length; j++) {
      let g = 0;
      for (let i = 0; i < X.length; i++) g += X[i][j] * err[i];
      const z = w[j] - step * (g / X.length + lambda * (1 - alpha) * w[j]);
      const v = Math.sign(z) * Math.max(0, Math.abs(z) - step * lambda * alpha);
      delta = Math.max(delta, Math.abs(w[j] - v));
      w[j] = v;
    }
    if (delta < 1e-8) return { w, p: (x) => sigmoid(bias + dot(w, x)) };
  }
  throw Error("Elastic Net failed to converge");
}
// 犬別分割後の学習試行から復元抽出し、各節点で候補列を再抽選します。
export function forest(X, Y, cols, depth, kind = "rf", seed = 940, treesN = 100) {
  const rng = random(seed);
  function tree(ids, h) {
    const pos = sum(ids.map((i) => Y[i])),
      n = ids.length;
    if (!h || !pos || pos === n) return () => pos / n;
    let best = (pos * pos) / n,
      split;
    for (const j of shuffle(cols, rng).slice(
      0,
      Math.floor(Math.sqrt(cols.length)),
    )) {
      const order = [...ids].sort((a, b) => X[a][j] - X[b][j]);
      const cut =
        kind === "extra" || kind === "balancedExtra"
          ? X[order[0]][j] + rng() * (X[order[n - 1]][j] - X[order[0]][j])
          : null;
      let a = 0;
      for (let k = 1; k < n; k++) {
        a += Y[order[k - 1]];
        const l = X[order[k - 1]][j],
          r = X[order[k]][j];
        if (k < 3 || n - k < 3 || l === r) continue;
        if (cut !== null && !(l <= cut && cut < r)) continue;
        const score = (a * a) / k + (pos - a) ** 2 / (n - k);
        if (score !== null && score > best) {
          best = score;
          split = { j, t: cut ?? (l + r) / 2, order, k };
        }
      }
    }
    if (!split) return () => pos / n;
    const { j, t, order, k } = split,
      left = tree(order.slice(0, k), h - 1),
      right = tree(order.slice(k), h - 1);
    return (x) => (x[j] <= t ? left(x) : right(x));
  }
  const ids = Y.map((_, i) => i);
  const classes = [0, 1].map((y) => ids.filter((i) => Y[i] === y));
  const count = Math.min(...classes.map((c) => c.length));
  function sample() {
    if (kind === "extra") return ids;
    if (kind === "balanced" || kind === "balancedExtra")
      return classes.flatMap((c) =>
        Array.from({ length: count }, () => c[Math.floor(rng() * c.length)]),
      );
    return Y.map(() => Math.floor(rng() * Y.length));
  }
  const trees = Array.from({ length: treesN }, () => tree(sample(), depth));
  return (x) => mean(trees.map((f) => f(x)));
}
export function fit(train, n, { lambda, alpha, depth, rfWeight = 0.5 }) {
  const trans = scale(train, n),
    X = train.map(trans),
    Y = train.map((d) => d.y);
  const { w, p } = logistic(X, Y, lambda, alpha);
  const cols = w.flatMap((v, i) => (v ? [i] : []));
  const rf = depth ? forest(X, Y, cols, depth) : null;
  return {
    w,
    predict: (d) => {
      const x = trans(d);
      return rf ? (1 - rfWeight) * p(x) + rfWeight * rf(x) : p(x);
    },
  };
}
const ratio = (a, b) => (b ? a / b : 0);
export function metrics(rows) {
  let tp = 0,
    fp = 0,
    tn = 0,
    fn = 0;
  for (const { y, p } of rows) {
    if (p >= 0.5) {
      if (y) tp++;
      else fp++;
    } else if (y) fn++;
    else tn++;
  }
  const P = tp + fn,
    N = tn + fp,
    n = P + N;
  const sorted = [...rows].sort((a, b) => b.p - a.p);
  let hits = 0,
    auc = 0,
    ap = 0;
  for (let i = 0; i < n; ) {
    let j = i,
      k = 0;
    while (j < n && sorted[j].p === sorted[i].p) k += sorted[j++].y;
    auc += (j - i - k) * (hits + k / 2);
    hits += k;
    ap += (k * hits) / j;
    i = j;
  }
  const recall = ratio(tp, P),
    specificity = ratio(tn, N),
    f1 = ratio(2 * tp, 2 * tp + fp + fn);
  return {
    n,
    tp,
    fp,
    tn,
    fn,
    accuracy: (tp + tn) / n,
    precision: ratio(tp, tp + fp),
    recall,
    specificity,
    f1,
    macro_f1: (f1 + ratio(2 * tn, 2 * tn + fp + fn)) / 2,
    roc_auc: P && N ? auc / (P * N) : null,
    balanced_accuracy: P && N ? (recall + specificity) / 2 : null,
    ap: P ? ap / P : null,
  };
}
export function foldMetrics(rows) {
  const pooled = metrics(rows);
  let pairs = 0,
    positives = 0,
    auc = 0,
    ap = 0;
  for (const fold of Map.groupBy(rows, (row) => row.fold).values()) {
    const m = metrics(fold);
    const positive = m.tp + m.fn;
    const pairCount = positive * (m.tn + m.fp);
    if (m.roc_auc !== null) auc += m.roc_auc * pairCount;
    if (m.ap !== null) ap += m.ap * positive;
    pairs += pairCount;
    positives += positive;
  }
  return {
    ...pooled,
    roc_auc: pairs ? auc / pairs : null,
    ap: positives ? ap / positives : null,
  };
}
export function tune(inner, n, model, rfWeight) {
  let best = -1,
    params;
  for (const lambda of [0.01, 0.05, 0.1])
    for (const alpha of [0.25, 0.75])
      for (const depth of model === "ensemble" ? [2, 3] : [0]) {
        const hp = { lambda, alpha, depth, rfWeight };
        const val = inner.flatMap(({ train, test }, fold) => {
          const f = fit(train, n, hp);
          return test.map((d) => ({ fold, y: d.y, p: f.predict(d) }));
        });
        const score = foldMetrics(val).roc_auc;
        if (score !== null && score > best) {
          best = score;
          params = { ...hp, inner_auc: score };
        }
      }
  assert(params, "内側の検証分割に成功・失敗のペアがありません");
  return params;
}
function evaluate(rows) {
  const outer = folds(rows, 5, 94);
  const predictions = [],
    scores = [],
    stability = [],
    fits = [],
    runs = [];
  for (const [set, n] of Object.entries({ B: 4, C: 7, D: 9 }))
    for (const model of ["elastic_net", "ensemble"]) {
      const base = { condition: "nested", set, model },
        weights = [];
      const oof = outer.flatMap(({ train, test }, i) => {
        const hp = tune(folds(train, 4, 950 + i), n, model);
        const { w, predict } = fit(train, n, hp);
        weights.push(w);
        fits.push({
          set,
          model,
          fold: i + 1,
          ...hp,
          ...Object.fromEntries(w.map((v, j) => [names[j], v])),
        });
        const key = { ...base, fold: i + 1, split: "test" };
        const result = test.map(({ x, ...d }) => {
          const p = predict({ ...d, x });
          return { ...key, ...d, p, pred: +(p >= 0.5) };
        });
        scores.push({ ...key, ...metrics(result) });
        return result;
      });
      const pooled = foldMetrics(oof);
      scores.push({ ...base, fold: "pooled", split: "test", ...pooled });
      predictions.push(...oof);
      runs.push({
        set,
        model,
        pooled,
        groups: Map.groupBy(oof, (d) => d.dog),
        samples: [],
      });
      for (let j = 0; j < n; j++) {
        const a = weights.map((w) => w[j]);
        stability.push({
          set,
          model,
          feature: names[j],
          selection_frequency: a.filter(Boolean).length / a.length,
          coef_mean: mean(a),
          coef_sd: sd(a),
          positive_frequency: a.filter((v) => v > 0).length / a.length,
          negative_frequency: a.filter((v) => v < 0).length / a.length,
        });
      }
    }
  csv("predictions", predictions);
  csv("metrics", scores);
  csv("stability", stability);
  csv(
    "fits",
    fits.map((d) => ({
      ...Object.fromEntries(names.map((n) => [n, null])),
      ...d,
    })),
  );
  bootstrap(runs);
}
export function bootstrap(runs, write = csv) {
  const rng = random(9494),
    dogs = [...runs[0].groups.keys()];
  for (let i = 0; i < 2000; i++) {
    const sample = dogs.map(() => dogs[Math.floor(rng() * dogs.length)]);
    for (const r of runs)
      r.samples.push(foldMetrics(sample.flatMap((d) => r.groups.get(d))));
  }
  const ci = [],
    differences = [];
  for (const [i, r] of runs.entries())
    for (const metric of ["roc_auc", "macro_f1", "balanced_accuracy", "ap"]) {
      for (const ref of [null, ...runs.slice(0, i)]) {
        const values = r.samples
          .flatMap((s, j) => {
            const baseline = ref ? ref.samples[j][metric] : 0;
            return s[metric] === null || baseline === null
              ? []
              : [s[metric] - baseline];
          })
          .sort((a, b) => a - b);
        const result = {
          set: r.set,
          model: r.model,
          ...(ref ? { ref_set: ref.set, ref_model: ref.model } : {}),
          metric,
          estimate:
            r.pooled[metric] === null || (ref && ref.pooled[metric] === null)
              ? null
              : r.pooled[metric] - (ref ? ref.pooled[metric] : 0),
          lo: values.length ? quantile(values, 0.025) : null,
          hi: values.length ? quantile(values, 0.975) : null,
          valid: values.length,
        };
        if (ref) differences.push(result);
        else ci.push(result);
      }
    }
  write("ci", ci);
  write("differences", differences);
}
if (import.meta.main) main();
