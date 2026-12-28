import { prelude } from "./common.ts";
import { COLOR_GROUPS, FIX_GROUPS, range, TAPS, type Layer, type NetworkWeights } from "./weights.ts";

/**
 * Shaders of the upscaling network. Most of its weights are zero. Every remaining weight is a number in the code, so the zero ones
 * cost nothing. A shader reads only the channels that some weight needs, and a middle layer writes only
 * the channels it really changes. The others stay where an earlier layer has put them.
 */

/** One layer of a texture with four channels. `texture` is the number of the step that wrote it. */
interface Place {
  texture: number;
  layer: number;
}

export interface NetworkStep {
  code: () => string;
  /** Numbers of the earlier steps whose textures the shader reads, in the order of its bindings. */
  reads: number[];
  /** How many layers of its own texture the step writes. */
  layers: number;
}

export interface NetworkProgram {
  /** Reads the frame and the memory. */
  first: NetworkStep;
  middle: NetworkStep[];
  /** Writes the colour corrections and the new memory. */
  last: NetworkStep;
}

const CHANNELS = 4;
const AXES = "xyzw";
const COLORS = "rgb";
/** Channels of the first layer with the colours of 2×2 pixels. */
const COLOR_CHANNELS = COLOR_GROUPS * CHANNELS;
/** No real value gets this high, but the compiler does not know that. */
const NEVER = "30000.0";
const WORKGROUP = 8;

const number = (value: number) => String(Number(value.toPrecision(5)));

/** The weight between two channels at one kernel point. */
const weightOf = ({ kernels }: Layer, inputs: number, output: number, input: number, tap: number) => {
  const block = (Math.floor(output / CHANNELS) * inputs + Math.floor(input / CHANNELS)) * TAPS.length + tap;
  return kernels[(block * CHANNELS + (input % CHANNELS)) * CHANNELS + (output % CHANNELS)];
};

/** The weights of one kernel point that are not zero, by output channels. */
type Terms = { input: number; weight: number }[][];

function termsAt(layer: Layer, inputs: number, outputs: number[], tap: number): Terms {
  return outputs.map((output) =>
    range(inputs * CHANNELS)
      .map((input) => ({ input, weight: weightOf(layer, inputs, output, input, tap) }))
      .filter(({ weight }) => weight !== 0),
  );
}

const usedInputs = (terms: Terms) => [...new Set(terms.flat().map(({ input }) => input))].sort((a, b) => a - b);

interface Sums {
  layer: Layer;
  /** Channel groups of the input. */
  inputs: number;
  /** Computed channels, each goes into a variable `s0`, `s1`… in this order. */
  outputs: number[];
  /** Code that loads the listed input channels at point `q`. */
  load: (channels: number[]) => string;
  /** The loaded value of one channel. */
  value: (channel: number) => string;
}

/**
 * Sums by kernel points. Reading each point formally depends on the previous sums, otherwise the compiler would read
 * all points in advance and run out of registers.
 */
function sums({ layer, inputs, outputs, load, value }: Sums): string {
  const last = outputs.length - 1;
  const points = TAPS.map(([x, y], tap) => {
    const terms = termsAt(layer, inputs, outputs, tap);
    const used = usedInputs(terms);
    if (!used.length) return "";
    const adding = terms.flatMap((items, i) => items.map(({ input, weight }) => `s${i} = fma(${number(weight)}, ${value(input)}, s${i});`));
    return `{
    let q = clamp(p + vec2i(${x}, ${y}) + i32(s0 + s${last} > ${NEVER}), vec2i(0), size - 1);
    ${load(used)}
    ${adding.join("\n    ")}
  }`;
  });
  return `${outputs.map((output, i) => `var s${i}: F = ${number(layer.bias[output])};`).join(" ")}
  ${points.filter(Boolean).join("\n  ")}`;
}

const vector = (first: number) => `V(${range(CHANNELS).map((i) => `s${first + i}`).join(", ")})`;

interface Shader {
  halfPrecision: boolean;
  /** Declarations of the inputs, without the binding numbers. */
  inputs: string[];
  /** Declarations of the outputs. */
  outputs: string[];
  /** The texture that determines the size. */
  sized: string;
  functions?: string;
  body: string;
}

const shader = ({ halfPrecision, inputs, outputs, sized, functions = "", body }: Shader) => `${prelude(halfPrecision)}
fn leaky(v: V) -> V { return max(v, v * F(0.1)); }
${functions}
${[...inputs, ...outputs].map((declaration, i) => `@group(0) @binding(${i}) var ${declaration};`).join("\n")}
@compute @workgroup_size(${WORKGROUP}, ${WORKGROUP}) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(${sized}).xy);
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
  ${body}
}`;

const layered = (name: string) => `${name}: texture_2d_array<f32>`;
const written = (name: string) => `${name}: texture_storage_2d_array<rgba16float, write>`;

/** Joins the new frame with the memory. Colours are shifted by a half, which is already counted in the constant. */
function firstStep({ shape, layers: [layer] }: NetworkWeights, halfPrecision: boolean): NetworkStep {
  const inputs = COLOR_GROUPS + shape.memoryGroups;
  const outputs = range(shape.groups * CHANNELS);
  const shifted = { ...layer, bias: layer.bias.map((bias, output) => bias - 0.5 * colorWeight(layer, inputs, output)) };
  const load = (channels: number[]) => {
    const pixels = [...new Set(channels.filter((c) => c < COLOR_CHANNELS).map((c) => c % CHANNELS))];
    const groups = [...new Set(channels.filter((c) => c >= COLOR_CHANNELS).map((c) => Math.floor((c - COLOR_CHANNELS) / CHANNELS)))];
    return [
      ...pixels.map((i) => `let c${i} = V(textureLoad(source, q * 2 + vec2i(${i & 1}, ${i >> 1}), 0));`),
      ...groups.map((group) => `let m${group} = V(textureLoad(memory, q, ${group}, 0));`),
    ].join(" ");
  };
  const value = (channel: number) => {
    if (channel < COLOR_CHANNELS) return `c${channel % CHANNELS}.${COLORS[Math.floor(channel / CHANNELS)]}`;
    return `m${Math.floor((channel - COLOR_CHANNELS) / CHANNELS)}.${AXES[channel % CHANNELS]}`;
  };
  const code = () =>
    shader({
      halfPrecision,
      inputs: ["source: texture_2d<f32>", layered("memory")],
      outputs: [written("result")],
      sized: "memory",
      body: `${sums({ layer: shifted, inputs, outputs, load, value })}
  ${range(shape.groups).map((group) => `textureStore(result, p, ${group}, vec4f(leaky(${vector(group * CHANNELS)})));`).join("\n  ")}`,
    });
  return { code, reads: [], layers: shape.groups };
}

const colorWeight = (layer: Layer, inputs: number, output: number) =>
  TAPS.flatMap((_, tap) => range(COLOR_CHANNELS).map((input) => weightOf(layer, inputs, output, input, tap))).reduce((a, b) => a + b, 0);

/** Which channel groups the layer reads and which it changes. */
function usage(layer: Layer, groups: number) {
  const isUsed = (output: number, input: number) =>
    range(TAPS.length * CHANNELS * CHANNELS).some((i) => layer.kernels[(output * groups + input) * TAPS.length * CHANNELS * CHANNELS + i] !== 0);
  const hasBias = (output: number) => range(CHANNELS).some((i) => layer.bias[output * CHANNELS + i] !== 0);
  const all = range(groups);
  return {
    reads: all.filter((input) => all.some((output) => isUsed(output, input))),
    changes: all.filter((output) => hasBias(output) || all.some((input) => isUsed(output, input))),
  };
}

/** Numbers the textures a shader reads, and writes the code that reads a channel group from its place. */
function reader(places: Place[]) {
  const reads = [...new Set(places.map(({ texture }) => texture))].sort((a, b) => a - b);
  return {
    reads,
    inputs: reads.map((texture) => layered(`t${texture}`)),
    at: ({ texture, layer }: Place, point: string) => `V(textureLoad(t${texture}, ${point}, ${layer}, 0))`,
  };
}

interface MiddleLayer {
  layer: Layer;
  /** Where the channel groups are before this layer. */
  places: Place[];
  changes: number[];
  /** Changed groups to which the output of the first layer is added right away, because nothing else reads them. */
  finished: Set<number>;
  halfPrecision: boolean;
}

/** Only adds to its input, so the groups it has no weights for stay as they are. */
function middleStep({ layer, places, changes, finished, halfPrecision }: MiddleLayer): NetworkStep {
  const groups = places.length;
  const outputs = changes.flatMap((group) => range(CHANNELS).map((i) => group * CHANNELS + i));
  const { reads: used } = usage(layer, groups);
  const start = (group: number): Place => ({ texture: 0, layer: group });
  const needed = [...used, ...changes].map((group) => places[group]);
  const source = reader([...needed, ...[...finished].map(start)]);
  const load = (channels: number[]) =>
    [...new Set(channels.map((channel) => Math.floor(channel / CHANNELS)))].map((group) => `let v${group} = ${source.at(places[group], "q")};`).join(" ");
  const store = (group: number, i: number) => {
    const first = finished.has(group) ? ` + ${source.at(start(group), "p")}` : "";
    return `textureStore(result, p, ${i}, vec4f(leaky(${vector(i * CHANNELS)}) + ${source.at(places[group], "p")}${first}));`;
  };
  const code = () =>
    shader({
      halfPrecision,
      inputs: source.inputs,
      outputs: [written("result")],
      sized: `t${source.reads[0]}`,
      body: `${sums({ layer, inputs: groups, outputs, load, value: (channel) => `v${Math.floor(channel / CHANNELS)}.${AXES[channel % CHANNELS]}` })}
  ${changes.map(store).join("\n  ")}`,
    });
  return { code, reads: source.reads, layers: changes.length };
}

/** The new memory is a blend of the old and new value, so it cannot diverge even after hours. */
const RENEW = `fn renew(old: V, gate: V, next: V) -> V {
  let bounded = clamp(next, V(-1.0), V(1.0));
  return old + (bounded + (next - bounded) * F(0.01) - old) / (exp(-gate) + F(1.0));
}`;

/** The input of the last layer is the sum of the first and the last features. */
function lastStep({ shape, layers }: NetworkWeights, places: Place[], finished: Set<number>, halfPrecision: boolean): NetworkStep {
  const layer = layers[layers.length - 1];
  const { groups, memoryGroups } = shape;
  const outputs = range((FIX_GROUPS + 2 * memoryGroups) * CHANNELS);
  const start = (group: number): Place => ({ texture: 0, layer: group });
  const isUntouched = (group: number) => places[group].texture === 0;
  const parts = (group: number) => (finished.has(group) || isUntouched(group) ? [places[group]] : [places[group], start(group)]);
  const source = reader(range(groups).flatMap(parts));
  const load = (channels: number[]) =>
    [...new Set(channels.map((channel) => Math.floor(channel / CHANNELS)))]
      .map((group) => {
        const sum = parts(group).map((place) => source.at(place, "q")).join(" + ");
        return `let v${group} = ${isUntouched(group) ? `F(2.0) * ${sum}` : sum};`;
      })
      .join(" ");
  const renewed = (group: number) => {
    const [gate, next] = [FIX_GROUPS + group, FIX_GROUPS + memoryGroups + group].map((i) => vector(i * CHANNELS));
    return `textureStore(renewed, p, ${group}, vec4f(renew(V(textureLoad(memory, p, ${group}, 0)), ${gate}, ${next})));`;
  };
  const code = () =>
    shader({
      halfPrecision,
      inputs: [...source.inputs, layered("memory")],
      outputs: [written("fixes"), written("renewed")],
      sized: "memory",
      functions: RENEW,
      body: `${sums({ layer, inputs: groups, outputs, load, value: (channel) => `v${Math.floor(channel / CHANNELS)}.${AXES[channel % CHANNELS]}` })}
  ${range(FIX_GROUPS).map((group) => `textureStore(fixes, p, ${group}, vec4f(${vector(group * CHANNELS)}));`).join("\n  ")}
  ${range(memoryGroups).map(renewed).join("\n  ")}`,
    });
  return { code, reads: source.reads, layers: FIX_GROUPS };
}

export function networkProgram(weights: NetworkWeights, halfPrecision: boolean): NetworkProgram {
  const { groups, middleLayers } = weights.shape;
  const middleWeights = weights.layers.slice(1, 1 + middleLayers);
  const uses = middleWeights.map((layer) => usage(layer, groups));
  const lastChange = range(groups).map((group) => uses.reduce((found, { changes }, i) => (changes.includes(group) ? i : found), -1));
  const readLater = (group: number) => uses.some(({ reads }, i) => i > lastChange[group] && reads.includes(group));
  const finished = new Set(range(groups).filter((group) => lastChange[group] >= 0 && !readLater(group)));

  let places = range(groups).map((group): Place => ({ texture: 0, layer: group }));
  const middle: NetworkStep[] = [];
  middleWeights.forEach((layer, i) => {
    const { changes } = uses[i];
    if (!changes.length) return;
    const texture = middle.length + 1;
    const done = new Set(changes.filter((group) => finished.has(group) && lastChange[group] === i));
    middle.push(middleStep({ layer, places, changes, finished: done, halfPrecision }));
    places = places.map((place, group) => (changes.includes(group) ? { texture, layer: changes.indexOf(group) } : place));
  });
  return { first: firstStep(weights, halfPrecision), middle, last: lastStep(weights, places, finished, halfPrecision) };
}
