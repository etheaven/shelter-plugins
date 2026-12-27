import assert from "node:assert/strict";
import { test } from "node:test";
import { decodeBase64 } from "../../plugins/stream-upscaler/src/base64.ts";
import { bestNetwork, keepsUp, preparationOrder } from "../../plugins/stream-upscaler/src/gpu.ts";

test("only a measured and fast enough network counts as one the card keeps up with", () => {
  assert.equal(keepsUp(null), false);
  assert.equal(keepsUp(9.9), true);
  assert.equal(keepsUp(17.9), false);
});

test("a card gets the best network it keeps up with", () => {
  assert.equal(bestNetwork({ detailed: 9.3, medium: null }), "detailed");
  assert.equal(bestNetwork({ detailed: 32.8, medium: 12.9 }), "medium");
  assert.equal(bestNetwork({ detailed: Infinity, medium: 12.9 }), "medium");
  assert.equal(bestNetwork({ detailed: 32.8, medium: null }), null);
  assert.equal(bestNetwork({ detailed: 90, medium: 40 }), null);
});

test("Apple chips get the medium network first, other cards the detailed one", () => {
  assert.deepEqual(preparationOrder("apple"), ["medium", "detailed"]);
  assert.deepEqual(preparationOrder("nvidia"), ["detailed", "medium"]);
});

test("weights are unpacked from text byte by byte", () => {
  const bytes = Uint8Array.from({ length: 1000 }, (_, i) => (i * 37) % 256);
  assert.deepEqual(new Uint8Array(decodeBase64(Buffer.from(bytes).toString("base64"))), bytes);
});
