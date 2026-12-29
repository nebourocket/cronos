// accplus.py の入力を書き出します。犬の分割と注釈の読み取りは既存の実装をそのまま使います。
import fs from "node:fs";
import path from "node:path";
import { extract, folds } from "./annotation_bcd.mjs";
const [data, out] = process.argv.slice(2);
const rows = JSON.parse(
  fs.readFileSync(path.join(data, "motion3/rows.json")),
).map((r, i) => ({ ...r, i }));
const ids = (a) => a.filter((r) => r.base).map((r) => r.i);
const split = ({ train, test }) => ({ train: ids(train), test: ids(test) });
const plan = Array.from({ length: 40 }, (_, rep) =>
  folds(rows, 5, 94 + rep).map((s, i) => ({
    ...split(s),
    inner: folds(s.train, 4, 950 + 5 * rep + i).map(split),
  })),
);
const merge = (events) => {
  const o = [];
  for (const [a, b] of [...events].sort((x, y) => x[0] - y[0]))
    if (o.length && a <= o.at(-1)[1]) o.at(-1)[1] = Math.max(o.at(-1)[1], b);
    else o.push([a, b]);
  return o;
};
// 解放2秒前までの注視・鼻接地の時間割合と発話頻度です。
const annotation = extract(
  process.env.CRONOS_DATA || "/mnt/c/cronos_data_edit",
  ([human, food, nose, talk, , release]) => {
    const end = Math.min(...release.map(([a, b]) => (a + b) / 2)) - 2000;
    const frac = (ev) =>
      merge(ev).reduce((s, [a, b]) => s + Math.max(0, Math.min(b, end) - a), 0) /
      end;
    return [
      frac(human),
      frac(food),
      frac(nose),
      (talk.filter(([t]) => t < end).length * 60000) / end,
    ];
  },
);
fs.writeFileSync(out, JSON.stringify({ plan, annotation }));
