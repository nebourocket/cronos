import test from "node:test";
import assert from "node:assert/strict";
import { peak } from "./lagqc.mjs";
import { durations } from "./accstudy.mjs";

test("正負の既知ラグを再検出し、平坦な系列では推定しません", () => {
  const v = Array.from({ length: 500 }, (_, i) => Math.sin(i * i));
  for (const k of [-25, 0, 12]) {
    const p = peak(
      v,
      v.map((_, i) => v[i - k]),
      60,
      440,
    );
    assert.equal(p.k, k);
    assert(p.ok);
  }
  assert.equal(
    peak(
      v,
      v.map(() => 1),
      60,
      440,
    ),
    null,
  );
  assert(
    !peak(
      v,
      v.map((_, i) => v[i - 60]),
      60,
      440,
    ).ok,
  );
});
test("短い区間と持続区間の端点、空白、末尾の処理を確認します", () => {
  const a = [
    [0, 0],
    [100, 1],
    [600, 1],
    [1100, 1],
    ...Array.from({ length: 11 }, (_, i) => [2000 + i * 500, 2]),
  ];
  assert.deepEqual(durations(a), [3 / 15, 11 / 15]);
  assert.deepEqual(
    durations([
      [0, 1],
      [200, 0],
      [300, 1],
    ]),
    [2 / 3, 0],
  );
});
