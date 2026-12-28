import test from "node:test";
import assert from "node:assert/strict";
import { spectrum } from "./bandacc.mjs";
const signal = (hz, n) =>
  Array.from({ length: n }, (_, i) => [
    Math.round((i * 10000) / 60),
    2 + Math.sin((2 * Math.PI * hz * i) / 60),
  ]);
test("既知の正弦波の帯域パワーと周期を復元します", () => {
  [1, 3, 7].forEach((hz, j) => {
    const { windows, x } = spectrum(signal(hz, 240));
    assert.equal(windows, 3);
    assert.equal(x[3], 1 / hz);
    assert(Math.abs(x[j] - 0.5) < 1e-10);
  });
});
test("欠測をまたぐ窓を使わず、一定信号では周期を欠測とします", () => {
  const a = signal(0, 180);
  assert.deepEqual(spectrum(a).x, [0, 0, 0, null]);
  a.splice(90, 1);
  assert.deepEqual(spectrum(a), { windows: 0, x: [null, null, null, null] });
});
