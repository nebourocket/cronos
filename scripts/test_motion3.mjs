import test from "node:test";
import assert from "node:assert/strict";
import {patterns} from "./motion3.mjs";
test("低活動が0.5秒続いた直後に再開した場合だけ数えます",()=>{
  const low=Array.from({length:11},(_,i)=>[i*500,0]);
  assert.deepEqual(patterns([...low,[5500,1]]),[1/11,10/11,300]);
  assert.equal(patterns([...low,[5501,1]])[2],0);
  assert.equal(patterns([...low.slice(1),[5500,1]])[2],0);
});
