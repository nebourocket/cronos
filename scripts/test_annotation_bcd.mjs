import test from "node:test";
import assert from "node:assert/strict";
import { features, foldMetrics } from "./annotation_bcd.mjs";
test("windows", () => {
  assert.deepEqual(
    features([
      [[3000, 4500]],
      [[4000, 6000]],
      [[5000, 8000]],
      [
        [1000, 1200],
        [4000, 4100],
      ],
      [[2000, 2200]],
      [[4900, 5100]],
    ]),
    [0.3, 0.2, 0, 24, 0.5, 1, 1, 0.5, 1],
  );
  assert.deepEqual(features([[], [], [], [], [], [[4900, 5100]]]), [
    0,
    0,
    0,
    0,
    null,
    null,
    0,
    0,
    0,
  ]);
});
import { folds, metrics, tune } from "./annotation_bcd.mjs";
test("nested groups", () => {
  const rows = Array.from({ length: 60 }, (_, i) => ({
    dog: i >> 1,
    y: i % 2,
  }));
  const check = ({ train, test }) =>
    assert(!train.some((a) => test.some((b) => a.dog === b.dog)));
  for (const outer of folds(rows, 5, 94)) {
    check(outer);
    folds(outer.train, 4, 950).forEach(check);
  }
});
test("ties and AP", () => {
  const m = metrics([
    { y: 1, p: 0.8 },
    { y: 0, p: 0.8 },
    { y: 1, p: 0.2 },
  ]);
  assert.equal(m.roc_auc, 0.25);
  assert.equal(m.ap, (0.5 + 2 / 3) / 2);
  assert.equal(m.balanced_accuracy, 0.25);
  assert.equal(m.macro_f1, 0.25);
});
test("ranking metrics use only scores from the same fold", () => {
  const rows = [
    { fold: 1, y: 1, p: 0.3 },
    { fold: 1, y: 0, p: 0.2 },
    { fold: 2, y: 1, p: 0.7 },
    { fold: 2, y: 1, p: 0.6 },
    { fold: 2, y: 0, p: 0.8 },
    { fold: 2, y: 0, p: 0.9 },
  ];
  const result = foldMetrics(rows);
  assert.equal(result.roc_auc, 1 / 5);
  assert.equal(result.ap, (1 + 2 * (1 / 3 + 2 / 4) / 2) / 3);
  assert.equal(result.balanced_accuracy, metrics(rows).balanced_accuracy);
  assert.equal(result.macro_f1, metrics(rows).macro_f1);
  const singleClassFolds = foldMetrics([
    { fold: 1, y: 1, p: 0.2 },
    { fold: 2, y: 0, p: 0.9 },
  ]);
  assert.equal(singleClassFolds.roc_auc, null);
  assert.equal(singleClassFolds.ap, 1);
  assert.equal(singleClassFolds.balanced_accuracy, 0);
});
test("tuning rejects inner folds with no comparable pairs", () => {
  const train = [{ y: 0, x: [0] }, { y: 1, x: [1] }];
  const inner = train.map((row) => ({ train, test: [row] }));
  assert.throws(() => tune(inner, 1, "elastic_net"), /成功・失敗のペアがありません/);
});
