import assert from "node:assert/strict";
import { test } from "node:test";
import { methodName, type Mode } from "../../plugins/stream-upscaler/src/pipeline.ts";

const network = {} as Parameters<typeof methodName>[0]["network"];
const name = (milliseconds: number | null, used: Mode, wanted: Mode = "ai") => methodName({ network, milliseconds }, used, wanted);

test("the status says what is upscaling", () => {
  assert.equal(name(1.9, "ai"), "neural network");
  assert.equal(name(1.9, "fsr", "fsr"), "FSR");
});

test("when FSR stands in for the network, the status says why", () => {
  assert.equal(methodName({ network: null, milliseconds: null }, "fsr", "ai"), "FSR, the neural network is getting ready");
  assert.equal(name(null, "fsr"), "FSR, the neural network is getting ready");
  assert.equal(name(40, "fsr"), "FSR, the neural network is too slow for this stream");
  assert.equal(methodName({ network: null, milliseconds: Infinity }, "fsr", "ai"), "FSR, the neural network is too slow for this stream");
});
