import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  FEATURE_LAYERS,
  firstLayerPasses,
  lastLayerPasses,
  middleLayerPasses,
  parseUpscalerWeights,
} from "../../plugins/stream-upscaler/src/shaders/cnn.ts";

const load = (name: string, groups: number) => {
  const file = readFileSync(new URL(`../../plugins/stream-upscaler/src/shaders/${name}.bin`, import.meta.url));
  return parseUpscalerWeights(new Float16Array(file.buffer.slice(file.byteOffset, file.byteOffset + file.length)), groups);
};
const light = load("upscaler-light", 2);
const detailed = load("upscaler-detailed", 4);
const allPasses = (weights: typeof light, halfPrecision = true, manyConstants = false) => {
  const target = { halfPrecision, manyConstants };
  return [
  firstLayerPasses(weights, target),
  ...Array.from({ length: FEATURE_LAYERS - 1 }, (_, i) => middleLayerPasses(weights, i + 1, target)),
  lastLayerPasses(weights, target),
  ];
};

test("ľahká sieť, a na NVIDII aj podrobná, má každú váhu v kóde práve raz", () => {
  for (const weights of [light, detailed])
  allPasses(weights, true, true).forEach((passes, i) => {
    const matrices = passes.flatMap(({ code }) => code.match(/\bM\([^)]*\)/g) ?? []);
    assert.equal(matrices.length * 16, weights.layers[i].kernels.length);
    assert.ok(passes.every(({ code, uniform }) => uniform === null && !/undefined|NaN|Infinity/.test(code)));
  });
});

test("podrobná sieť odovzdá všetky váhy cez uniform a každú použije", () => {
  allPasses(detailed).forEach((passes, i) => {
    const sent = passes.flatMap(({ uniform }) => [...uniform!]).sort();
    assert.deepEqual(sent, [...Float32Array.from(detailed.layers[i].kernels)].sort());
    for (const { code, uniform } of passes)
      assert.equal(new Set(code.match(/weights\[\d+\]/g)).size, uniform!.length / 16);
  });
});

test("váhy sa zmestia do zaručených 64 kB uniformu aj bez podpory f16", () => {
  for (const half of [true, false])
    for (const { uniform } of allPasses(detailed, half).flat())
      assert.ok(uniform!.length * (half ? 2 : 4) <= 65536, `${uniform!.length}`);
});

test("vrstvy pokryjú všetky výstupné kanály a poškodený súbor sa odmietne", () => {
  assert.deepEqual(allPasses(detailed).map((passes) => passes.flatMap(({ outputs }) => outputs).length), [4, 4, 4, 4, 4, 4, 4, 3]);
  assert.throws(() => parseUpscalerWeights(new Float32Array(10), 2), /nesprávnu veľkosť/);
});
