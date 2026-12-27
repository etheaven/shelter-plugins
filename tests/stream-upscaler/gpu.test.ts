import assert from "node:assert/strict";
import { test } from "node:test";
import { decodeBase64 } from "../../plugins/stream-upscaler/src/base64.ts";
import { keepsUp } from "../../plugins/stream-upscaler/src/gpu.ts";

test("podrobnú sieť dostane len zmeraná a dosť rýchla karta", () => {
  assert.equal(keepsUp({ milliseconds: null }), false);
  assert.equal(keepsUp({ milliseconds: 9.9 }), true);
  assert.equal(keepsUp({ milliseconds: 17.9 }), false);
});

test("váhy sa z textu rozbalia bajt po bajte", () => {
  const bytes = Uint8Array.from({ length: 1000 }, (_, i) => (i * 37) % 256);
  assert.deepEqual(new Uint8Array(decodeBase64(Buffer.from(bytes).toString("base64"))), bytes);
});
