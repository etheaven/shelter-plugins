import assert from "node:assert/strict";
import { test } from "node:test";
import { otherCopies } from "../../plugins/stream-upscaler/src/duplicates.ts";

const upscaler = { js: 'log(["[stream-upscaler]", error])' };
const unrelated = { js: "console" };

test("finds another running copy even under a different name", () => {
  const installed = { "stary-subor": upscaler, "from-url": upscaler, "other-plugin": unrelated };
  assert.deepEqual(otherCopies("from-url", Object.keys(installed), installed), ["stary-subor"]);
});

test("ignores a copy that is off, and other plugins", () => {
  const installed = { "stary-subor": upscaler, "from-url": upscaler, "other-plugin": unrelated };
  assert.deepEqual(otherCopies("from-url", ["from-url", "other-plugin"], installed), []);
  assert.deepEqual(otherCopies("from-url", ["from-url", "deleted"], installed), []);
});
