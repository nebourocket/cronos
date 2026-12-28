import test from "node:test";
import assert from "node:assert/strict";
import { temporal } from "./accstudy.mjs";

test("低加速度区間を欠測で分け、端の標本を含めます", () => {
  const x = temporal([
    [0, 0],
    [500, 0],
    [1001, 0],
    [1201, 0],
    [1401, 1],
    [1601, 0],
  ]);
  assert.equal(x[0], 0.05);
  assert(Math.abs(x[1] - 0.07 / 3) < 1e-10);
  assert.equal(x[2], null);
  assert.equal(x[4], null);
});
test("上向き通過の間隔を測り、空白をまたぐ間隔は除外します", () => {
  const a = [0, 1, 0, 1, 0, 0, 0, 1].map((x, i) => [i * 100, x]);
  assert.equal(temporal([...a, [2000, 0], [2100, 1]])[2], 1 / 3);
});
test("直線の傾き、半秒の相関と定数系列を区別します", () => {
  const a = Array.from({ length: 60 }, (_, i) => [
    i * 167,
    1 + (i * 167) / 10000,
  ]);
  const x = temporal(a);
  assert(Math.abs(x[3] - 1) < 1e-10 && Math.abs(x[4] - 1) < 1e-10);
  assert.deepEqual(temporal(a.map(([t]) => [t, 1])), [0, 0, null, 0, null]);
  assert.equal(temporal(a.map(([t, m], i) => [i * 200, m]))[4], null);
});
