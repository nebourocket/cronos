import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { extract } from "./annotation_bcd.mjs";
const dir = process.env.CRONOS_DATA || "/mnt/c/cronos_data_edit";
const root = path.resolve(import.meta.dirname, "..");
const out = path.resolve(
  root,
  path.basename(path.dirname(root)) === "worktrees" ? "../../.." : ".",
  "data/others/lagqc",
);
const qc = JSON.parse(fs.readFileSync(path.join(out, "result.json")));
const trials = extract(dir, (e) =>
  Math.min(...e[5].map(([a, b]) => (a + b) / 2000)),
);
// 直前試行とはセンサ記録だけを照合し、成否は読み込みません。
for (const row of qc) {
  const { session, phase } = row;
  const R = trials.find((x) => x.session === session && x.phase === phase).x;
  const read = (p) =>
    fs
      .readFileSync(
        path.join(dir, "CRONOS_SESSION", session, p, "movella_dot.csv"),
        "utf8",
      )
      .trim()
      .split("\n")
      .slice(2)
      .map((l) => l.split(",").slice(0, 8).join(","));
  const prev = new Set(read("PHASE" + (+phase.at(-1) - 1)));
  const now = read(phase);
  const pre = now.filter((l) => (parseInt(l) - parseInt(now[0])) / 10000 < R);
  row.pre = pre.length;
  row.repeat = pre.filter((l) => prev.has(l)).length;
  row.totalRepeat = now.filter((l) => prev.has(l)).length;
  assert(row.pre > 0);
}
fs.writeFileSync(path.join(out, "overlap.json"), JSON.stringify(qc, null, 2));
console.log(
  qc
    .filter((a) => a.repeat)
    .map((a) => [a.session, a.phase, a.pre, a.repeat, a.totalRepeat]),
);
