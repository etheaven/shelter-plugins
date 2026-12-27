import assert from "node:assert/strict";
import { test } from "node:test";
import { methodName } from "../../plugins/stream-upscaler/src/pipeline.ts";

const light = { shape: "light" };
const detailed = { shape: "detailed" };
const name = (gpu: object, options: object) =>
  methodName(gpu as Parameters<typeof methodName>[0], { mode: "ai", detail: "auto", ...options } as Parameters<typeof methodName>[1]);

test("the status says so while the detailed network is getting ready", () => {
  const preparing = { networks: { light, detailed: null }, milliseconds: null };
  assert.equal(name(preparing, {}), "light network, detailed one is getting ready");
  assert.equal(name(preparing, { detail: "light" }), "light network");
  assert.equal(name(preparing, { mode: "fsr" }), "FSR");
});

test("once measured, the card's speed decides, unless the user chose otherwise", () => {
  const fast = { networks: { light, detailed }, milliseconds: 9.9 };
  const slow = { networks: { light, detailed }, milliseconds: 40 };
  assert.equal(name(fast, {}), "detailed network");
  assert.equal(name(slow, {}), "light network");
  assert.equal(name(slow, { detail: "high" }), "detailed network");
});

test("a network that is still being measured is reported as getting ready", () => {
  const measuring = { networks: { light, detailed }, milliseconds: null };
  assert.equal(name(measuring, {}), "light network, detailed one is getting ready");
});
