import assert from "node:assert/strict";
import { test } from "node:test";
import { FrameRate } from "../../plugins/stream-upscaler/src/frame-rate.ts";

test("counts only the frames from the last second", () => {
  const rate = new FrameRate();
  let current = 0;
  for (let i = 0; i < 90; i++) current = rate.add(i * (1000 / 30));
  assert.equal(current, 30);
  assert.equal(rate.add(10_000), 1);
});
