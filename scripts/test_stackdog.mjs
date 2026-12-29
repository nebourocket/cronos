import test from "node:test";
import assert from "node:assert/strict";
import { forest } from "./annotation_bcd.mjs";
test("均衡抽出では分岐のない木の成功率は半分です", () => {
  const y = [0,0,0,0,0,0,0,1,1];
  const x = y.map(() => [1]);
  assert.equal(forest(x,y,[0],3,"balanced")([1]),0.5);
  assert.equal(forest(x,y,[0],3,"balancedExtra")([1]),0.5);
  assert.ok(Math.abs(forest(x,y,[0],3,"extra")([1])-2/9)<1e-10);
});
test("木の乱数を固定すると予測が一致します", () => {
  const x = Array.from({length:24},(_,i)=>[i]);
  for(const kind of ["rf","extra","balanced","balancedExtra"]){
    const predict = () => x.map(forest(x,x.map(([i])=>+(i>15)),[0],3,kind));
    const p=predict();
    assert.deepEqual(p,predict());
    assert.ok(p[0]<p.at(-1));
  }
});
