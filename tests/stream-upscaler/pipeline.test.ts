import assert from "node:assert/strict";
import { test } from "node:test";
import { methodName } from "../../plugins/stream-upscaler/src/pipeline.ts";

const light = { shape: "ľahká" };
const detailed = { shape: "podrobná" };
const name = (gpu: object, options: object) =>
  methodName(gpu as Parameters<typeof methodName>[0], { mode: "ai", detail: "auto", ...options } as Parameters<typeof methodName>[1]);

test("kým sa podrobná sieť pripravuje, stav to povie", () => {
  const preparing = { networks: { light, detailed: null }, milliseconds: null };
  assert.equal(name(preparing, {}), "ľahká sieť, podrobná sa pripravuje");
  assert.equal(name(preparing, { detail: "light" }), "ľahká sieť");
  assert.equal(name(preparing, { mode: "fsr" }), "FSR");
});

test("po zmeraní rozhodne rýchlosť karty, ak si používateľ nevybral inak", () => {
  const fast = { networks: { light, detailed }, milliseconds: 9.9 };
  const slow = { networks: { light, detailed }, milliseconds: 40 };
  assert.equal(name(fast, {}), "podrobná sieť");
  assert.equal(name(slow, {}), "ľahká sieť");
  assert.equal(name(slow, { detail: "high" }), "podrobná sieť");
});

test("sieť, ktorá sa ešte len meria, sa hlási ako pripravovaná", () => {
  const measuring = { networks: { light, detailed }, milliseconds: null };
  assert.equal(name(measuring, {}), "ľahká sieť, podrobná sa pripravuje");
});
