import test from "node:test";
import assert from "node:assert/strict";
import { summarize, bouts } from "./accstudy.mjs";

function recording(change) {
  const rows = [
    "OutputRate: 60",
    "SampleTimeFine,FreeAcc_X,FreeAcc_Y,FreeAcc_Z,Quat_W",
  ];
  for (let i = 0; i <= 120; i++) {
    const a = change(i);
    if (a !== null)
      rows.push([2000 + Math.round((i * 10000) / 60), ...a, i].join(","));
  }
  return rows.join("\n");
}
test("解放時点以降を含めず前後半の差と合成加速度を計算", () => {
  const a = summarize(
    recording((i) =>
      i < 60 ? [0, 0, 0] : i < 120 ? [3, 4, 0] : [999, 999, 999],
    ),
    2,
  );
  assert.deepEqual(a.x, [2.5, 5, 0, 5]);
  assert.deepEqual(a.extra.slice(0, 3), [5, 0.5, 0.9833]);
});
test("各半分で9割未満なら除外", () => {
  assert.equal(
    summarize(
      recording((i) => (i >= 1 && i < 8 ? null : [1, 0, 0])),
      2,
    ).x,
    null,
  );
  assert.notEqual(
    summarize(
      recording((i) => (i >= 1 && i < 7 ? null : [1, 0, 0])),
      2,
    ).x,
    null,
  );
});
test("欠測の前後で加速度を差分しない", () => {
  const a = summarize(
    recording((i) => (i < 58 ? [1, 0, 0] : i < 62 ? null : [-1, 0, 0])),
    2,
  );
  assert.deepEqual(a.x, [1, 1, 0, 0]);
});
test("空白をまたぐ差分を除いた場合だけ変化の中央値がゼロになる", () => {
  const a = summarize(
    recording((i) => {
      if (i >= 57 && i < 62) return null;
      return [i < 58 ? i : 100, 0, 0];
    }),
    2,
  );
  assert.equal(a.x[2], 0);
});
test("閾値と同値を含め、長い空白で持続を切り、再開を数えない", () => {
  assert.deepEqual(bouts([[0, 0], [500, 1], [1000, 2], [1501, 3]]),
    [0.75, 0.05, 600]);
});
