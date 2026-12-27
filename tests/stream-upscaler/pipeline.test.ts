import assert from "node:assert/strict";
import { test } from "node:test";
import { methodName } from "../../plugins/stream-upscaler/src/pipeline.ts";

const light = { shape: "light" };
const medium = { shape: "medium" };
const detailed = { shape: "detailed" };
const name = (gpu: object, options: object = {}) =>
  methodName(
    { preparing: null, ...gpu } as Parameters<typeof methodName>[0],
    { mode: "ai", detail: "auto", ...options } as Parameters<typeof methodName>[1],
  );

test("the status says which network is in use and which one is getting ready", () => {
  const opened = {
    networks: { light, medium: null, detailed: null },
    milliseconds: { medium: null, detailed: null },
    preparing: "detailed",
  };
  assert.equal(name(opened), "light network, detailed one is getting ready");
  assert.equal(name(opened, { detail: "high" }), "light network, detailed one is getting ready");
  assert.equal(name(opened, { detail: "light" }), "light network");
  assert.equal(name(opened, { mode: "fsr" }), "FSR");
  const halfway = { networks: { light, medium, detailed: null }, milliseconds: { medium: 12.8, detailed: null }, preparing: "detailed" };
  assert.equal(name(halfway), "medium network, detailed one is getting ready");
});

test("a network that is still being measured is not used yet", () => {
  const measuring = { networks: { light, medium: null, detailed }, milliseconds: { medium: null, detailed: null }, preparing: "detailed" };
  assert.equal(name(measuring), "light network, detailed one is getting ready");
  assert.equal(name(measuring, { detail: "high" }), "detailed network");
});

test("once measured, the card's speed decides, unless the user chose otherwise", () => {
  const fast = { networks: { light, medium: null, detailed }, milliseconds: { medium: null, detailed: 9.3 } };
  assert.equal(name(fast), "detailed network");
  assert.equal(name(fast, { detail: "light" }), "light network");
  const slower = { networks: { light, medium, detailed }, milliseconds: { medium: 12.8, detailed: 32.8 } };
  assert.equal(name(slower), "medium network");
  assert.equal(name(slower, { detail: "high" }), "detailed network");
  const slow = { networks: { light, medium, detailed }, milliseconds: { medium: 40, detailed: 110 } };
  assert.equal(name(slow), "light network");
});

test("a network that could not be prepared is not used even when the user asks for it", () => {
  const broken = { networks: { light, medium, detailed: null }, milliseconds: { medium: 12.8, detailed: Infinity } };
  assert.equal(name(broken, { detail: "high" }), "medium network");
});
