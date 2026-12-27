import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { DETAILED_SHAPE, LIGHT_SHAPE, MEDIUM_SHAPE } from "../../plugins/stream-upscaler/src/network-shapes.ts";
import type { LayerPass } from "../../plugins/stream-upscaler/src/shaders/layer-pass.ts";
import {
  FIX_GROUPS,
  parseUpscalerWeights,
  upscalerPasses,
  type UpscalerShape,
  type UpscalerWeights,
} from "../../plugins/stream-upscaler/src/shaders/upscaler.ts";

const load = (name: string, shape: UpscalerShape) => {
  const file = readFileSync(new URL(`../../plugins/stream-upscaler/src/shaders/${name}.bin`, import.meta.url));
  return parseUpscalerWeights(new Float16Array(file.buffer.slice(file.byteOffset, file.byteOffset + file.length)), shape);
};
const networks = [
  load("upscaler-light", LIGHT_SHAPE),
  load("upscaler-medium", MEDIUM_SHAPE),
  load("upscaler-detailed", DETAILED_SHAPE),
];

/** Shaders by layer, the last layer is split into the colour correction and the memory. */
const byLayer = (weights: UpscalerWeights, halfPrecision: boolean, constantWeights: boolean): LayerPass[][] => {
  const { first, middle, fix, memory } = upscalerPasses(weights, { halfPrecision, constantWeights });
  return [first, ...middle, [...fix, ...memory]];
};
const outputsOf = (passes: LayerPass[]) => passes.flatMap(({ outputs }) => outputs).sort((a, b) => a - b);
const upTo = (count: number) => Array.from({ length: count }, (_, i) => i);

test("weights in code: every matrix is there exactly once and the code contains no nonsense", () => {
  for (const weights of networks)
    byLayer(weights, true, true).forEach((passes, i) => {
      const matrices = passes.flatMap(({ code }) => code().match(/\bM\([^)]*\)/g) ?? []);
      assert.equal(matrices.length * 16, weights.layers[i].kernels.length);
      assert.ok(passes.every(({ code, uniform }) => uniform === null && !/undefined|NaN|Infinity/.test(code())));
    });
});

test("weights in a uniform: all are passed, each is used and they fit into the guaranteed 64 kB", () => {
  for (const weights of networks)
    for (const half of [true, false])
      byLayer(weights, half, false).forEach((passes, i) => {
        const sent = passes.flatMap(({ uniform }) => [...uniform!]).sort();
        assert.deepEqual(sent, [...Float32Array.from(weights.layers[i].kernels)].sort());
        for (const { code, uniform } of passes) {
          assert.equal(new Set(code().match(/weights\[\d+\]/g)).size, uniform!.length / 16);
          assert.ok(uniform!.length * (half ? 2 : 4) <= 65536);
        }
      });
});

test("shaders write every texture layer exactly once and at most four at a time", () => {
  for (const { shape, layers } of networks) {
    const { first, middle, fix, memory } = upscalerPasses({ shape, layers }, { halfPrecision: true, constantWeights: true });
    for (const passes of [first, ...middle]) assert.deepEqual(outputsOf(passes), upTo(shape.groups));
    assert.deepEqual(outputsOf(fix), upTo(FIX_GROUPS));
    assert.deepEqual(outputsOf(memory), upTo(shape.memoryGroups));
    assert.ok([first, ...middle, fix, memory].flat().every(({ outputs }) => outputs.length <= 4));
  }
});

test("only the last middle layer adds the output of the first layer", () => {
  const { middle } = upscalerPasses(networks[0], { halfPrecision: true, constantWeights: true });
  assert.deepEqual(
    middle.map((passes) => passes.every(({ code }) => code().includes("var first:"))),
    middle.map((_, i) => i === middle.length - 1),
  );
});

test("a damaged weights file is rejected", () => {
  assert.throws(() => parseUpscalerWeights(new Float32Array(10), LIGHT_SHAPE), /wrong size/);
});
