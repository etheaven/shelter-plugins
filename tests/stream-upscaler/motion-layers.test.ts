import assert from "node:assert/strict";
import { test } from "node:test";
import { gatherShader, gatherWorkgroups } from "../../plugins/stream-upscaler/src/interpolation/gather.ts";
import {
  convolutionShader,
  convolutionWorkgroups,
  range,
  styleFor,
  usesConstants,
  type ConvolutionSpec,
  type LayerValues,
} from "../../plugins/stream-upscaler/src/interpolation/layers.ts";
import { blockOutputShader, blockOutputUsesConstants, featureShader } from "../../plugins/stream-upscaler/src/interpolation/upsampling.ts";

const STYLES = [styleFor("nvidia", true), styleFor("apple", true), styleFor("amd", false)];
const FULL = { width: 1280, height: 768 };
/** Size of the smallest picture and channel groups of every block. */
const BLOCKS = [
  { width: 10, height: 6, groups: 48 },
  { width: 40, height: 24, groups: 24 },
  { width: 80, height: 48, groups: 16 },
  { width: 160, height: 96, groups: 6 },
];
const SCALES = [32, 8, 4, 2];

/** Weights in which every number is different, so that each can be found in the code. */
const values = (matrices: number, groups: number): LayerValues => ({
  weights: Float16Array.from({ length: matrices * 16 }, (_, i) => i),
  biases: Float16Array.from({ length: groups * 4 }, (_, i) => i),
});
const residual = ({ width, height, groups }: (typeof BLOCKS)[number]): ConvolutionSpec => ({
  output: { width, height },
  inputGroups: groups,
  outputGroups: groups,
  stride: 1,
  residual: true,
});
const matricesIn = (code: string) => (code.match(/\bM\([\d.,-]+\)/g) ?? []).length;

/** What every WebGPU card has to allow: 256 invocations in a workgroup and 16 kB of memory they share. */
function assertWithinLimits(code: string) {
  const [, ...sizes] = /@workgroup_size\((\d+), (\d+)(?:, (\d+))?\)/.exec(code)!;
  assert.ok(sizes.map((size) => Number(size ?? 1)).reduce((a, b) => a * b) <= 256);
  const constants = (code.match(/var<workgroup> \w+: array<(.*), (\d+)>;/) ?? []).slice(1);
  if (constants.length) {
    const vectors = /colors|Sample/.test(constants[0]) ? 5 : (code.match(/struct Sums \{ (.*) \}/)?.[1].split(",").length ?? Number(/, (\d+)/.exec(constants[0])?.[1]));
    assert.ok(vectors * 16 * Number(constants[1]) <= 16384);
  }
  assert.doesNotMatch(code, /undefined|NaN|Infinity/);
}

test("shaders of every layer fit the limits of all cards", () => {
  for (const style of STYLES) {
    BLOCKS.forEach((block, i) => {
      const { width, height, groups } = block;
      assertWithinLimits(convolutionShader(residual(block), style, values(groups * groups * 9, groups)));
      const output = { input: { width, height }, inputGroups: groups, layers: i === 3 ? 2 : 4 };
      assertWithinLimits(blockOutputShader(output, style, values(groups * 13 * 16, 13)));
      assertWithinLimits(gatherShader({ full: FULL, scale: SCALES[i], previous: SCALES.slice(0, i) }, style.sampleInParts));
    });
    assertWithinLimits(featureShader({ input: { width: 640, height: 384 }, inputGroups: 4 }, style, values(64, 1)));
  }
});

test("a layer with weights in the code contains every matrix exactly once", () => {
  const nvidia = styleFor("nvidia", true);
  const narrow = BLOCKS[3];
  assert.equal(matricesIn(convolutionShader(residual(narrow), nvidia, values(324, 6))), 324);
  assert.equal(matricesIn(featureShader({ input: narrow, inputGroups: 4 }, nvidia, values(64, 1))), 64);
  // The last block needs only the shift and the mask, 5 channels out of 13.
  assert.equal(matricesIn(blockOutputShader({ input: narrow, inputGroups: 6, layers: 2 }, nvidia, values(13 * 16 * 6, 13))), 5 * 16 * 6);
});

test("only narrow layers have weights in the code, and never on Apple chips", () => {
  const [nvidia, apple] = STYLES;
  assert.deepEqual(BLOCKS.map((block) => usesConstants(residual(block), nvidia)), [false, false, false, true]);
  assert.ok(BLOCKS.every((block) => !usesConstants(residual(block), apple)));
  assert.equal(blockOutputUsesConstants({ input: BLOCKS[3], inputGroups: 6, layers: 2 }, nvidia), true);
  assert.equal(blockOutputUsesConstants({ input: BLOCKS[2], inputGroups: 16, layers: 4 }, nvidia), false);
});

test("the workgroups cover the whole output, including the stripes and all channels", () => {
  for (const style of STYLES)
    for (const block of BLOCKS) {
      const spec = residual(block);
      const [x, y, z] = convolutionWorkgroups(spec, style);
      if (usesConstants(spec, style)) {
        assert.deepEqual([x, y, z], [20, 12, 1]);
        continue;
      }
      const { pixels, outputs, parts } = style.divide(spec.output);
      const tileWidth = parts === 1 ? 8 : 4;
      assert.ok(x * tileWidth * pixels >= block.width);
      assert.ok(y * 4 >= block.height);
      assert.ok(z * outputs >= block.groups);
    }
  for (const inParts of [true, false])
    SCALES.forEach((scale, i) => {
      const [x, y] = gatherWorkgroups({ full: FULL, scale, previous: SCALES.slice(0, i) }, inParts);
      const tile = inParts ? 4 : 8;
      assert.ok(x * tile >= FULL.width / scale && y * tile >= FULL.height / scale);
    });
});

test("a gather shader samples every previous block and writes all channel groups", () => {
  for (const inParts of [true, false]) {
    const first = gatherShader({ full: FULL, scale: 32, previous: [] }, inParts);
    assert.doesNotMatch(first, /flow0|extraA/);
    const last = gatherShader({ full: FULL, scale: 2, previous: [32, 8, 4] }, inParts);
    for (const name of [...range(3).map((i) => `flow${i}`), "mask", "extraA", "extraB"]) assert.match(last, new RegExp(`var ${name}:`));
    for (const group of [4, 5, 6]) assert.match(last, new RegExp(`store\\(cell, ${group}u`));
  }
});
