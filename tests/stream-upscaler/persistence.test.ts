import assert from "node:assert/strict";
import { test } from "node:test";
import { restartIfStoreIsDetached } from "../../plugins/stream-upscaler/src/persistence.ts";

const failing = () => {
  throw new Error("Cannot flush an object that is not a shelter storage proxy");
};
const nextTick = () => new Promise((resolve) => setTimeout(resolve));

test("persistent storage does not cause a restart", async () => {
  let restarts = 0;
  assert.equal(restartIfStoreIsDetached({}, () => {}, () => restarts++), false);
  await nextTick();
  assert.equal(restarts, 0);
});

test("detached storage causes exactly one restart", async () => {
  let restarts = 0;
  const store = {};
  assert.equal(restartIfStoreIsDetached(store, failing, () => restarts++), true);
  assert.equal(restartIfStoreIsDetached(store, failing, () => restarts++), false);
  await nextTick();
  assert.equal(restarts, 1);
});
