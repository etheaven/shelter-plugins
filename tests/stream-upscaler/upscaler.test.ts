import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { DETAILED_SHAPE, LIGHT_SHAPE } from "../../plugins/stream-upscaler/src/network-shapes.ts";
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
const networks = [load("upscaler-light", LIGHT_SHAPE), load("upscaler-detailed", DETAILED_SHAPE)];

/** Shadery po vrstvách, posledná vrstva je rozdelená na opravu farieb a pamäť. */
const byLayer = (weights: UpscalerWeights, halfPrecision: boolean, constantWeights: boolean): LayerPass[][] => {
  const { first, middle, fix, memory } = upscalerPasses(weights, { halfPrecision, constantWeights });
  return [first, ...middle, [...fix, ...memory]];
};
const outputsOf = (passes: LayerPass[]) => passes.flatMap(({ outputs }) => outputs).sort((a, b) => a - b);
const upTo = (count: number) => Array.from({ length: count }, (_, i) => i);

test("váhy v kóde: každá matica je tam práve raz a kód neobsahuje nezmysly", () => {
  for (const weights of networks)
    byLayer(weights, true, true).forEach((passes, i) => {
      const matrices = passes.flatMap(({ code }) => code.match(/\bM\([^)]*\)/g) ?? []);
      assert.equal(matrices.length * 16, weights.layers[i].kernels.length);
      assert.ok(passes.every(({ code, uniform }) => uniform === null && !/undefined|NaN|Infinity/.test(code)));
    });
});

test("váhy cez uniform: odovzdajú sa všetky, každá sa použije a zmestí sa do zaručených 64 kB", () => {
  for (const weights of networks)
    for (const half of [true, false])
      byLayer(weights, half, false).forEach((passes, i) => {
        const sent = passes.flatMap(({ uniform }) => [...uniform!]).sort();
        assert.deepEqual(sent, [...Float32Array.from(weights.layers[i].kernels)].sort());
        for (const { code, uniform } of passes) {
          assert.equal(new Set(code.match(/weights\[\d+\]/g)).size, uniform!.length / 16);
          assert.ok(uniform!.length * (half ? 2 : 4) <= 65536);
        }
      });
});

test("shadery zapíšu každú vrstvu textúry práve raz a najviac štyri naraz", () => {
  for (const { shape, layers } of networks) {
    const { first, middle, fix, memory } = upscalerPasses({ shape, layers }, { halfPrecision: true, constantWeights: true });
    for (const passes of [first, ...middle]) assert.deepEqual(outputsOf(passes), upTo(shape.groups));
    assert.deepEqual(outputsOf(fix), upTo(FIX_GROUPS));
    assert.deepEqual(outputsOf(memory), upTo(shape.memoryGroups));
    assert.ok([first, ...middle, fix, memory].flat().every(({ outputs }) => outputs.length <= 4));
  }
});

test("výstup prvej vrstvy pripočíta len posledná stredná vrstva", () => {
  const { middle } = upscalerPasses(networks[0], { halfPrecision: true, constantWeights: true });
  assert.deepEqual(
    middle.map((passes) => passes.every(({ code }) => code.includes("var first:"))),
    middle.map((_, i) => i === middle.length - 1),
  );
});

test("poškodený súbor s váhami sa odmietne", () => {
  assert.throws(() => parseUpscalerWeights(new Float32Array(10), LIGHT_SHAPE), /nesprávnu veľkosť/);
});
