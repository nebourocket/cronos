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
test("指定した標本差で正弦波の半周期と一周期を区別し、欠測はまたぎません", () => {
  const a = Array.from({ length: 120 }, (_, i) => [
    Math.round((10000 * i) / 60),
    2 + Math.sin((2 * Math.PI * i) / 30),
  ]);
  assert(Math.abs(temporal(a, 15)[4] + 1) < 1e-10);
  assert(Math.abs(temporal(a, 30)[4] - 1) < 1e-10);
  assert.equal(temporal(a.slice(0, 10).concat(a.slice(90, 100)), 15)[4], null);
});

import { alternative, edgeContrast } from "./lagfit.mjs";
test("試行内の強さが一様に変わっても相対閾値の集計は一致します", () => {
  const a = [
    [0, 0],
    [500, 1],
    [1000, 2],
    [1500, 3],
    [2000, 0],
  ];
  const b = a.map(([t, m]) => [t, m * 3]);
  assert.deepEqual(
    alternative(a, 1, "relative"),
    alternative(b, 3, "relative"),
  );
  assert.deepEqual(alternative(a, 1, "relative"), alternative(a, 1, 2));
  assert.equal(alternative(a, 1, 2)[0], 0.4);
});
test("両端の差に終点は含めず、標本不足なら欠測にします", () => {
  const a = Array.from({ length: 361 }, (_, i) => [
    Math.round((i * 10000) / 60),
    i < 180 ? 0 : i === 360 ? 100 : 2,
  ]);
  assert.deepEqual(edgeContrast(a, 6), [2, 1]);
  assert.deepEqual(edgeContrast(a.slice(0, 340), 6), [null, null]);
});
