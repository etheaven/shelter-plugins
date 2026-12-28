import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { shareTextures } from "../../plugins/stream-upscaler/src/network.ts";
import { networkProgram, type NetworkProgram } from "../../plugins/stream-upscaler/src/shaders/upscaler.ts";
import {
  COLOR_GROUPS,
  FIX_GROUPS,
  layerGroups,
  parseWeights,
  range,
  TAPS,
  type Layer,
  type NetworkShape,
  type NetworkWeights,
} from "../../plugins/stream-upscaler/src/shaders/weights.ts";

const SHAPE: NetworkShape = { groups: 3, memoryGroups: 1, middleLayers: 4 };

/** Repeatable random numbers from 0 to 1. */
function randomNumbers(seed: number) {
  let state = seed;
  return () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 32;
}

/**
 * A random network with few weights. The third middle layer changes nothing and the second one leaves the last group alone.
 * No middle layer changes the `untouched` group.
 */
function sparseWeights(seed = 1, untouched = -1): NetworkWeights {
  const random = randomNumbers(seed);
  const layers = layerGroups(SHAPE).map(([inputs, outputs], layer): Layer => {
    const isMiddle = layer > 0 && layer <= SHAPE.middleLayers;
    const isSilent = (output: number) => layer === 3 || (layer === 2 && output === 2) || (isMiddle && output === untouched);
    const kernels = Float32Array.from({ length: inputs * outputs * 144 }, (_, i) =>
      isSilent(Math.floor(i / (inputs * 144))) || random() > 0.1 ? 0 : Math.fround(random() - 0.5),
    );
    const bias = Float32Array.from({ length: outputs * 4 }, (_, i) => (isSilent(i >> 2) ? 0 : random() - 0.5));
    return { kernels, bias };
  });
  return { shape: SHAPE, layers };
}

/** The file format as the training writes it. */
function pack({ shape, layers }: NetworkWeights): ArrayBuffer {
  const header = Uint16Array.of(shape.groups, shape.memoryGroups, shape.middleLayers);
  const parts = layers.flatMap(({ kernels, bias }) => {
    const mask = new Uint16Array(Math.ceil(kernels.length / 16));
    kernels.forEach((value, i) => value !== 0 && (mask[i >> 4] |= 1 << (i & 15)));
    return [mask, new Float16Array(kernels.filter((value) => value !== 0)), new Float16Array(bias)];
  });
  const bytes = [header, ...parts].flatMap(({ buffer }) => [...new Uint8Array(buffer)]);
  return Uint8Array.from(bytes).buffer;
}

/** A direct calculation of the network for one row of points, to compare the shaders with. */
type Points = number[][];
const leaky = (x: number) => Math.max(x, 0.1 * x);

function convolve({ kernels, bias }: Layer, inputs: number, input: (x: number, y: number) => number[], x: number, y: number): number[] {
  return Array.from(bias, (start, output) =>
    TAPS.reduce((sum, [dx, dy], tap) => {
      const values = input(x + dx, y + dy);
      const block = (Math.floor(output / 4) * inputs) * 144;
      return values.reduce((total, value, c) => total + value * kernels[block + (Math.floor(c / 4) * 9 + tap) * 16 + (c % 4) * 4 + (output % 4)], sum);
    }, start),
  );
}

const SIZE = 5;
const at = (points: Points, x: number, y: number) => {
  const clamp = (v: number) => Math.min(SIZE - 1, Math.max(0, v));
  return points[clamp(y) * SIZE + clamp(x)];
};
const everywhere = (compute: (x: number, y: number) => number[]): Points => range(SIZE * SIZE).map((i) => compute(i % SIZE, Math.floor(i / SIZE)));

function reference({ shape, layers }: NetworkWeights, colors: Points, memory: Points): Points {
  const inputs = (x: number, y: number) => [...at(colors, x, y).map((v) => v - 0.5), ...at(memory, x, y)];
  const first = everywhere((x, y) => convolve(layers[0], COLOR_GROUPS + shape.memoryGroups, inputs, x, y).map(leaky));
  let features = first;
  for (const layer of layers.slice(1, -1)) {
    const before = features;
    features = everywhere((x, y) => convolve(layer, shape.groups, (u, v) => at(before, u, v), x, y).map((v, c) => leaky(v) + at(before, x, y)[c]));
  }
  const joined = features.map((values, i) => values.map((v, c) => v + first[i][c]));
  return everywhere((x, y) => convolve(layers[layers.length - 1], shape.groups, (u, v) => at(joined, u, v), x, y));
}

type Texture = Points[];
interface Bindings {
  source: Points;
  memory: Texture;
  textures: Texture[];
}

/** Runs the sums of a generated shader line by line and returns the variables `s0`, `s1`… for one point. */
function runSums(code: string, bindings: Bindings, x: number, y: number): number[] {
  const sums = [...code.matchAll(/var s(\d+): F = (\S+);/g)].map(([, , value]) => Number(value));
  for (const [, body] of code.matchAll(/\{\s+let q = (.*?)\n  \}/gs)) {
    const [, dx, dy] = /vec2i\((-?\d), (-?\d)\)/.exec(body)!.map(Number);
    const values = new Map<string, number[]>();
    for (const [, name, expression] of body.matchAll(/let (\w+) = (.*?);(?= |\n)/g)) values.set(name, load(expression, bindings, x + dx, y + dy));
    for (const [, target, weight, name, axis, same] of body.matchAll(/s(\d+) = fma\((\S+), (\w+)\.(\w), s(\d+)\)/g)) {
      assert.equal(target, same);
      sums[Number(target)] += Number(weight) * values.get(name)!["xyzw".includes(axis) ? "xyzw".indexOf(axis) : "rgb".indexOf(axis)];
    }
  }
  return sums;
}

function load(expression: string, { source, memory, textures }: Bindings, x: number, y: number): number[] {
  const pixel = /source, q \* 2 \+ vec2i\((\d), (\d)\)/.exec(expression);
  if (pixel) return [0, 1, 2].map((color) => at(source, x, y)[color * 4 + Number(pixel[1]) + 2 * Number(pixel[2])]);
  const reads = [...expression.matchAll(/textureLoad\((\w+), q, (\d+), 0\)/g)].map(([, name, layer]) =>
    at((name === "memory" ? memory : textures[Number(name.slice(1))])[Number(layer)], x, y),
  );
  const factor = expression.startsWith("F(2.0)") ? 2 : 1;
  return [0, 1, 2, 3].map((c) => factor * reads.reduce((sum, values) => sum + values[c], 0));
}

/** Runs all steps, including what the shaders write at the end. */
function run(program: NetworkProgram, colors: Points, memory: Points): Points {
  const bindings: Bindings = { source: colors, memory: [memory], textures: [] };
  const read = (name: string, layer: string, x: number, y: number) => at(bindings.textures[Number(name)][Number(layer)], x, y);
  for (const step of [program.first, ...program.middle]) {
    const code = step.code();
    const sums = everywhere((x, y) => runSums(code, bindings, x, y));
    const stores = [...code.matchAll(/textureStore\(result, p, (\d+), vec4f\((.*)\)\);/g)];
    assert.deepEqual(stores.map(([, layer]) => Number(layer)), range(step.layers));
    const added = stores.map(([, , value]) => [...value.matchAll(/textureLoad\(t(\d+), p, (\d+), 0\)/g)]);
    bindings.textures.push(
      added.map((places, i) =>
        everywhere((x, y) => range(4).map((c) => leaky(at(sums, x, y)[i * 4 + c]) + places.reduce((sum, [, name, layer]) => sum + read(name, layer, x, y)[c], 0))),
      ),
    );
  }
  const code = program.last.code();
  return everywhere((x, y) => runSums(code, bindings, x, y));
}

const randomPoints = (channels: number, seed: number): Points => {
  const random = randomNumbers(seed);
  return range(SIZE * SIZE).map(() => range(channels).map(random));
};

test("the shaders compute the same as the network itself", () => {
  for (const [seed, untouched] of [[1, -1], [2, 0], [3, 1]]) {
    const weights = sparseWeights(seed, untouched);
    const [colors, memory] = [randomPoints(12, seed + 10), randomPoints(4, seed + 20)];
    const expected = reference(weights, colors, memory).flat();
    const actual = run(networkProgram(weights, true), colors, memory).flat();
    assert.equal(actual.length, expected.length);
    actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < 1e-3, `${value} instead of ${expected[i]}`));
  }
});

test("a layer without weights has no shader, unchanged channels are not written and zero weights are not in the code", () => {
  const weights = sparseWeights();
  const { first, middle, last } = networkProgram(weights, false);
  assert.deepEqual(middle.map(({ layers }) => layers), [3, 2, 3]);
  const used = weights.layers.flatMap(({ kernels }) => [...kernels]).filter((value) => value !== 0).length;
  const written = [first, ...middle, last].flatMap(({ code }) => code().match(/fma\(/g) ?? []).length;
  assert.equal(written, used);
  assert.ok([first, ...middle, last].every(({ code }) => !/undefined|NaN|Infinity|enable f16/.test(code())));
});

test("the file with weights is read back exactly and a damaged one is rejected", () => {
  const weights = sparseWeights();
  const file = pack(weights);
  const halves = (values: Float32Array) => [...new Float16Array(values)];
  assert.deepEqual(parseWeights(file).shape, SHAPE);
  parseWeights(file).layers.forEach(({ kernels, bias }, i) => {
    assert.deepEqual([...kernels], halves(weights.layers[i].kernels));
    assert.deepEqual([...bias], halves(weights.layers[i].bias));
  });
  assert.throws(() => parseWeights(file.slice(0, -2)), /too short/);
  assert.throws(() => parseWeights(Uint8Array.from([...new Uint8Array(file), 0, 0]).buffer), /too long/);
});

test("the shipped networks can be read and fit the limits every card has", () => {
  for (const name of ["upscaler-desktop", "upscaler-apple"]) {
    const file = readFileSync(new URL(`../../plugins/stream-upscaler/src/shaders/${name}.bin`, import.meta.url));
    const weights = parseWeights(file.buffer.slice(file.byteOffset, file.byteOffset + file.length));
    const { first, middle, last } = networkProgram(weights, true);
    assert.equal(last.layers, FIX_GROUPS);
    assert.equal(first.layers, weights.shape.groups);
    // 16 textures to read and 4 to write are guaranteed. The last step also reads the memory.
    for (const { reads } of [...middle, last]) assert.ok(reads.length <= 15);
  }
});

test("steps share textures, but never overwrite anything that a later step still reads", () => {
  const steps = [
    { layers: 3, reads: [] },
    { layers: 3, reads: [0] },
    { layers: 2, reads: [1] },
    { layers: 3, reads: [2] },
    { layers: 3, reads: [2, 3] },
    { layers: 7, reads: [0, 4] },
  ];
  const textures = shareTextures(steps);
  assert.deepEqual(textures, [
    { layers: 3, owners: [0] },
    { layers: 3, owners: [1, 3] },
    { layers: 2, owners: [2] },
    { layers: 3, owners: [4] },
  ]);
  const textureOf = (step: number) => textures.findIndex(({ owners }) => owners.includes(step));
  steps.forEach(({ reads }, reader) =>
    reads.forEach((step) => {
      const overwritten = textures[textureOf(step)].owners.some((owner) => owner > step && owner <= reader);
      assert.equal(overwritten, false);
    }),
  );
});
