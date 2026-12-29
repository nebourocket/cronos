import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import assert from "node:assert/strict";
import { scale, fit, forest, foldMetrics } from "./annotation_bcd.mjs";
const dir = process.cwd();
const { X, y, plan } = JSON.parse(fs.readFileSync("input.json"));
const lib = path.resolve(process.env.STACK_LIB);
const koffi = createRequire(path.join(lib, "package.json"))("koffi");
const l = koffi.load(path.join(lib, "lib_lightgbm.so"));
function call(sig, ...args) {
  if (l.func("int LGBM_" + sig)(...args))
    throw Error(l.func("const char* LGBM_GetLastError()")());
}
function boost(train, test) {
  const data = [null],
    model = [null],
    done = [0];
  const params =
    "objective=binary num_threads=1 verbosity=-1 num_leaves=6 max_depth=3 min_data_in_leaf=6 learning_rate=0.07 lambda_l2=2 seed=94";
  fs.writeFileSync(
    "train.tsv",
    train.map((r) => [r.y, ...r.x].join("\t")).join("\n") + "\n",
  );
  fs.writeFileSync(
    "test.tsv",
    test.map((r) => r.x.join("\t")).join("\n") + "\n",
  );
  call(
    "DatasetCreateFromFile(const char*,const char*,void*,_Out_ void**)",
    "train.tsv",
    params,
    null,
    data,
  );
  call("BoosterCreate(void*,const char*,_Out_ void**)", data[0], params, model);
  for (let i = 0; i < 50; i++) {
    call("BoosterUpdateOneIter(void*,_Out_ int*)", model[0], done);
    if (done[0]) break;
  }
  call(
    "BoosterPredictForFile(void*,const char*,int,int,int,int,const char*,const char*)",
    model[0],
    "test.tsv",
    0,
    0,
    0,
    -1,
    "num_threads=1",
    "lgb.txt",
  );
  call("BoosterFree(void*)", model[0]);
  call("DatasetFree(void*)", data[0]);
  const cat = (...args) =>
    execFileSync(path.join(lib, "catboost"), args, {
      stdio: ["ignore", "ignore", "inherit"],
    });
  cat(
    "fit",
    "-f",
    "train.tsv",
    "--loss-function",
    "Logloss",
    "--iterations",
    "50",
    "--depth",
    "3",
    "--learning-rate",
    "0.07",
    "--random-seed",
    "94",
    "-T",
    "1",
    "-m",
    "model.cbm",
  );
  cat(
    "calc",
    "--input-path",
    "test.tsv",
    "--column-description",
    "features.cd",
    "-m",
    "model.cbm",
    "--prediction-type",
    "Probability",
    "-T",
    "1",
    "-o",
    "cat.txt",
  );
  const load = (file, start) =>
    fs
      .readFileSync(file, "utf8")
      .trim()
      .split("\n")
      .slice(start)
      .map((x) => Number(x.split("\t").at(-1)));
  const a = load("cat.txt", 1),
    b = load("lgb.txt", 0);
  assert(a.length === test.length && b.length === test.length);
  return [a, b];
}
fs.writeFileSync(
  "features.cd",
  Array.from({ length: 11 }, (_, i) => i + "\tNum").join("\n") + "\n",
);
const acc = Array.from({ length: 11 }, (_, i) => i);
function predict({ train, test }) {
  const rows = (ids, cols) =>
    ids.map((i) => ({ x: cols.map((j) => X[i][j]), y: y[i] }));
  function branch(cols, kind) {
    const a = rows(train, cols),
      b = rows(test, cols);
    if (kind === "en")
      return b.map(fit(a, cols.length, { lambda: 0.05, alpha: 0.25 }).predict);
    const tr = scale(a, cols.length),
      f = forest(
        a.map(tr),
        a.map((d) => d.y),
        cols.map((_, j) => j),
        3,
        kind,
      );
    return b.map((d) => f(tr(d)));
  }
  const a = rows(train, acc),
    tr = scale(a, 11);
  const transform = (r) => ({ x: tr(r), y: r.y });
  const [cat, lgb] = boost(a.map(transform), rows(test, acc).map(transform));
  const lists = [
    branch(acc, "en"),
    branch(acc, "rf"),
    branch(acc, "extra"),
    cat,
    lgb,
    branch(acc, "balanced"),
    branch([0, 1, 2, 3, 4], "en"),
    branch([5, 6, 7, 8, 9], "rf"),
    branch([3, 7, 8, 9, 10], "extra"),
    branch([13], "en"),
    branch([11, 12], "en"),
  ];
  return test.map((id, j) => ({ id, x: lists.map((v) => v[j]) }));
}
const scores = {},
  audit = [];
const avg = (a) => a.reduce((s, v) => s + v, 0) / a.length;
for (const s of plan) {
  const val = s.inner.flatMap((split, fold) =>
    predict(split).map((r) => ({ ...r, y: y[r.id], fold })),
  );
  assert.deepEqual(val.map((r) => r.id).sort(), [...s.train].sort());
  const test = predict(s);
  const record = { val, test, weights: {} };
  const put = (k, f) => {
    scores[k] ??= Array(X.length);
    for (const r of test) scores[k][r.id] = f(r);
  };
  const subset = (r, cols) => cols.map((j) => r.x[j]);
  const base = [0, 1, 2, 3];
  for (const [j, k] of [
    "en",
    "rf",
    "extra",
    "cat",
    "light",
    "balanced",
  ].entries())
    put(k, (r) => r.x[j]);
  put("mean", (r) => avg(subset(r, base)));
  put("rank", (r) =>
    avg(
      base.map((j) =>
        avg(
          val.map((v) => (v.x[j] < r.x[j] ? 1 : v.x[j] === r.x[j] ? 0.5 : 0)),
        ),
      ),
    ),
  );
  // 内側の犬別検証予測だけで非負の重みを選びます。
  const mix = (r, w) => avg(base.map((j) => r.x[j] * w[j]));
  let best = -1;
  for (let a = 0; a <= 4; a++)
    for (let b = 0; b <= 4 - a; b++)
      for (let c = 0; c <= 4 - a - b; c++) {
        const w = [a, b, c, 4 - a - b - c],
          auc = foldMetrics(val.map((r) => ({ ...r, p: mix(r, w) }))).roc_auc;
        if (auc > best) {
          best = auc;
          record.mix = w;
        }
      }
  put("weighted", (r) => mix(r, record.mix));
  for (const [k, cols] of Object.entries({
    stack: base,
    expanded: [0, 1, 2, 3, 4, 5],
    groups: [6, 7, 8, 9, 10],
    activity: [6, 7, 8],
    speed: [0, 1, 2, 3, 9],
  })) {
    const f = fit(
      val.map((r) => ({ x: subset(r, cols), y: r.y })),
      cols.length,
      { lambda: 0.1, alpha: 0 },
    );
    record.weights[k] = f.w;
    put(k, (r) => f.predict({ x: subset(r, cols) }));
  }
  audit.push(record);
}
for (const a of Object.values(scores))
  assert([...a].every((p) => Number.isFinite(p) && p >= 0 && p <= 1));
for (const [k, v] of Object.entries({ scores, audit }))
  fs.writeFileSync(path.join(dir, k + ".json"), JSON.stringify(v));
