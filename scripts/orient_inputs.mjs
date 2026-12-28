import { extract } from "./annotation_bcd.mjs";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
const dir = process.env.CRONOS_DATA || "/mnt/c/cronos_data_edit";
const xml = (f) =>
  execFileSync("unzip", ["-p", dir + "/SESSION.xlsx", "xl/" + f + ".xml"], {
    encoding: "utf8",
    maxBuffer: 1e7,
  });
const s = [...xml("sharedStrings").matchAll(/<si>(.*?)<\/si>/gs)].map((m) =>
  m[1].replace(/<[^>]*>/g, ""),
);
const table = {};
for (const [row] of xml("worksheets/sheet2").matchAll(/<row .*?<\/row>/gs)) {
  const { A, B, C, D, E, F, G } = Object.fromEntries(
    [...row.matchAll(/<c r="([A-Z]+)\d+"([^>]*?)><v>(.*?)<\/v>/g)].map(
      ([, k, t, v]) => [k, t.includes('t="s"') ? s[+v] : +v],
    ),
  );
  if (!E && E !== 0) {
    continue;
  }
  (table[[A, B, C]] ??= []).push([E, F ?? Infinity, G]);
}
const data = extract(dir, ([human, food, , , , release]) => ({
  human,
  food,
  r: Math.min(...release.map(([a, b]) => (a + b) / 2000)),
})).map(({ session, phase, x }, id) => {
  const base = dir + "/CRONOS_SESSION/" + session + "/" + phase + "/output/";
  const cam = table[[session, phase, "web"]] ? "web" : "camera";
  const file = fs
    .readdirSync(base)
    .find(
      (f) =>
        (cam === "web"
          ? f.includes("web")
          : !f.includes("web") && f.includes("camera")) &&
        f.endsWith("_pose_rtmw3d.json"),
    );
  const ids = table[[session, phase, cam]];
  if (!file || !ids) throw Error(session + phase);
  return {
    session,
    phase,
    id,
    cam,
    ...x,
    base: base + file?.replace("_pose_rtmw3d.json", ""),
    ids,
  };
});
fs.writeFileSync("inputs.json", JSON.stringify(data));
