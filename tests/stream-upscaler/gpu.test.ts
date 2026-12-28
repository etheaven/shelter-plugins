import assert from "node:assert/strict";
import { test } from "node:test";
import { decodeBase64 } from "../../plugins/stream-upscaler/src/base64.ts";
import { keepsUp } from "../../plugins/stream-upscaler/src/gpu.ts";

const hd = { width: 1280, height: 720 };
const fullHd = { width: 1920, height: 1080 };

test("only a measured and fast enough network counts as one the card keeps up with", () => {
  assert.equal(keepsUp(null), false);
  assert.equal(keepsUp(9.9), true);
  assert.equal(keepsUp(17.9), false);
  assert.equal(keepsUp(Infinity), false);
});

test("a larger stream or one with more frames needs a faster card", () => {
  assert.equal(keepsUp(9, hd, 30), true);
  assert.equal(keepsUp(9, fullHd, 30), false);
  assert.equal(keepsUp(9, hd, 60), true);
  assert.equal(keepsUp(14, hd, 60), false);
  assert.equal(keepsUp(5, fullHd, 60), true);
  assert.equal(keepsUp(6, fullHd, 60), false);
});

test("weights are unpacked from text byte by byte", () => {
  const bytes = Uint8Array.from({ length: 1000 }, (_, i) => (i * 37) % 256);
  assert.deepEqual(new Uint8Array(decodeBase64(Buffer.from(bytes).toString("base64"))), bytes);
});
