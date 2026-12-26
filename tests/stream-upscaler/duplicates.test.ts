import assert from "node:assert/strict";
import { test } from "node:test";
import { otherCopies } from "../../plugins/stream-upscaler/src/duplicates.ts";

const upscaler = { js: 'log(["[stream-upscaler]", error])' };
const unrelated = { js: "console" };

test("nájde inú spustenú kópiu, aj keď sa volá inak", () => {
  const installed = { "stary-subor": upscaler, "z-adresy": upscaler, "iny-plugin": unrelated };
  assert.deepEqual(otherCopies("z-adresy", Object.keys(installed), installed), ["stary-subor"]);
});

test("vypnutej kópie ani iných pluginov si nevšíma", () => {
  const installed = { "stary-subor": upscaler, "z-adresy": upscaler, "iny-plugin": unrelated };
  assert.deepEqual(otherCopies("z-adresy", ["z-adresy", "iny-plugin"], installed), []);
  assert.deepEqual(otherCopies("z-adresy", ["z-adresy", "zmazany"], installed), []);
});
