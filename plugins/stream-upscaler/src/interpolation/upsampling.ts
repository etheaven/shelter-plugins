import { constantBias, constantMatrix, lines, prelude, range, storedWeights, type Grid, type LayerValues, type Style } from "./layers.ts";

/**
 * Transposed 4×4 convolution with stride 2: every output pixel takes the four nearest input pixels.
 * The input is a texture with a zero border, the outputs are without one.
 */
export interface UpsamplingSpec {
  input: Grid;
  inputGroups: number;
}

/** Output pixels of one invocation, and the input pixels it reads: always 2×2. */
const CORNERS = range(4).map((i) => ({ x: i & 1, y: i >> 1 }));
const KERNEL_POINTS = 16;
const INPUT = "@group(0) @binding(0) var data: texture_2d_array<f32>;";

/** The kernel point that joins an output corner with an input corner. */
const kernelPoint = (output: (typeof CORNERS)[number], input: (typeof CORNERS)[number]) =>
  (2 * (1 - input.y) + output.y) * 4 + 2 * (1 - input.x) + output.x;

/** Weights in the code, or in buffers read at a fixed index. */
function weightAccess({ halfPrecision, constantWeights }: Style, values: LayerValues, matrices: number, groups: number) {
  if (constantWeights) {
    return { declaration: "", matrix: (i: number) => constantMatrix(values, i), bias: (o: number) => constantBias(values, o) };
  }
  return {
    declaration: storedWeights(halfPrecision, matrices, groups, 2),
    matrix: (i: number) => `weight(${i}u)`,
    bias: (o: number) => `bias(${o}u)`,
  };
}

/** Last layer of the encoder: four features per pixel at full resolution. */
export function featureShader({ input, inputGroups: inputs }: UpsamplingSpec, style: Style, values: LayerValues): string {
  const { declaration, matrix, bias } = weightAccess(style, values, KERNEL_POINTS * inputs, 1);
  const read = (corner: (typeof CORNERS)[number]) => `{
    let q = vec2i(id.xy) + vec2i(${corner.x}, ${corner.y});
    ${lines(inputs, (i) => `let v${i} = V(textureLoad(data, q, ${i}, 0));`)}
    ${CORNERS.map((output, n) => `s${n} += ${range(inputs).map((i) => `${matrix(kernelPoint(output, corner) * inputs + i)} * v${i}`).join(" + ")};`).join("\n")}
  }`;
  return `${prelude(style.halfPrecision)}
${INPUT}
@group(0) @binding(1) var features: texture_storage_2d<rgba16float, write>;
${declaration}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x > ${input.width}u || id.y > ${input.height}u) { return; }
  ${lines(CORNERS.length, (n) => `var s${n} = ${bias(0)};`)}
  ${CORNERS.map(read).join("\n")}
  let corner = vec2i(id.xy) * 2 - 1;
  ${CORNERS.map(({ x, y }, n) => `store(corner + vec2i(${x}, ${y}), vec4f(s${n}));`).join("\n")}
}
fn store(p: vec2i, value: vec4f) {
  if (all(p >= vec2i(0)) && all(p < vec2i(${input.width * 2}, ${input.height * 2}))) { textureStore(features, p, value); }
}`;
}

/** What a block estimates, one texture layer each, and the first network channel in it. */
const OUTPUTS = [
  { first: 0, channels: 4 },
  { first: 4, channels: 1 },
  { first: 5, channels: 4 },
  { first: 9, channels: 4 },
];
/** Texture layers with the output of a block. The last block needs only the first two. */
export const BLOCK_LAYERS = { flow: 0, mask: 1, extraA: 2, extraB: 3 } as const;
const channelCount = (layers: number) => Math.max(...OUTPUTS.slice(0, layers).map(({ first, channels }) => first + channels));

/** Last layer of a block. Every channel comes out as 2×2 pixels. */
export interface BlockOutputSpec extends UpsamplingSpec {
  /** How many of the texture layers are needed. */
  layers: number;
}

const RESULT = "@group(0) @binding(1) var result: texture_storage_2d_array<rgba16float, write>;";
/** The last block has many pixels and few channels, the others the opposite. */
const isNarrow = ({ inputGroups }: BlockOutputSpec) => inputGroups <= 8;

export const blockOutputUsesConstants = (spec: BlockOutputSpec, { constantWeights }: Style) => constantWeights && isNarrow(spec);

export const blockOutputShader = (spec: BlockOutputSpec, style: Style, values: LayerValues) =>
  isNarrow(spec) ? narrowBlockOutput(spec, style, values) : wideBlockOutput(spec, style);

/** How the work of a wide block is divided. The four kernel points of a channel either share one invocation, or have one each. */
function divisionOf({ sampleInParts }: Style) {
  return sampleInParts ? { pixels: 4, parts: 4 } : { pixels: 2, parts: 1 };
}

export function blockOutputWorkgroups(spec: BlockOutputSpec, style: Style): [number, number, number] {
  const { width, height } = spec.input;
  if (isNarrow(spec)) return [Math.ceil((width + 1) / 8), Math.ceil((height + 1) / 8), 1];
  const stripe = stripeWidth(spec.input, divisionOf(style).pixels);
  return [Math.ceil((stripe * 2) / TILE.width), Math.ceil((height * 2) / TILE.height), spec.layers];
}

/** One invocation computes the four outputs that share the same four input pixels, one after another. */
function narrowBlockOutput({ input, inputGroups: inputs, layers }: BlockOutputSpec, style: Style, values: LayerValues): string {
  const channels = channelCount(layers);
  const { declaration, matrix, bias } = weightAccess(style, values, channels * KERNEL_POINTS * inputs, channels);
  const texel = ({ first, channels: count }: (typeof OUTPUTS)[number], s: number) =>
    range(4).map((c) => (c < count ? `f32(s${first + c}[${s}])` : "0.0")).join(", ");
  const compute = (output: (typeof CORNERS)[number]) => `{
    ${lines(channels, (o) => `var s${o} = ${bias(o)};`)}
    ${CORNERS.map((corner) => `{
      ${lines(inputs, (i) => `let v${i} = V(textureLoad(data, q + vec2i(${corner.x}, ${corner.y}), ${i}, 0));`)}
      ${lines(channels, (o) => `s${o} += ${range(inputs).map((i) => `${matrix((o * KERNEL_POINTS + kernelPoint(output, corner)) * inputs + i)} * v${i}`).join(" + ")};`)}
    }`).join("\n")}
    let p = q * 2 - 1 + vec2i(${output.x}, ${output.y});
    if (all(p >= vec2i(0)) && all(p < vec2i(${input.width * 2}, ${input.height * 2}))) {
      ${CORNERS.map(({ x, y }, s) => OUTPUTS.slice(0, layers).map((item, layer) => `textureStore(result, p * 2 + vec2i(${x}, ${y}), ${layer}, vec4f(${texel(item, s)}));`).join(" ")).join("\n")}
    }
  }`;
  return `${prelude(style.halfPrecision)}
${INPUT}
${RESULT}
${declaration}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x > ${input.width}u || id.y > ${input.height}u) { return; }
  let q = vec2i(id.xy);
  ${CORNERS.map(compute).join("\n")}
}`;
}

/** Input groups read in one step of the inner loop. Every wide block has a multiple of four of them. */
const STEP = 4;
/** Pixels of one workgroup. */
const TILE = { width: 4, height: 2 };
/** The width of one stripe of input pixels. Pixels of different stripes are computed with the same weights. */
const stripeWidth = ({ width }: Grid, pixels: number) => Math.ceil(width / pixels);

/**
 * Four invocations share one pixel. First each of them computes one channel for all four small pixels,
 * then they exchange the results and each writes one small pixel with all channels.
 * On some cards even the four kernel points of one channel have their own invocations.
 */
function wideBlockOutput({ input, inputGroups: inputs, layers }: BlockOutputSpec, style: Style): string {
  const { pixels, parts } = divisionOf(style);
  const channels = channelCount(layers);
  const stripe = stripeWidth(input, pixels);
  const names = range(pixels).map((x) => `s${x}`);
  const list = (values: number[]) => values.map((value) => `${value}u`).join(", ");
  const sum = (x: number, channel: number) => range(parts).map((n) => `shared_sums[tile + ${channel * parts + n}u][${x}][part]`).join(" + ");
  const texel = (x: number) => range(4).map((channel) => `f32(${sum(x, channel)})`).join(", ");
  return `${prelude(style.halfPrecision)}
${INPUT}
${RESULT}
${storedWeights(style.halfPrecision, channels * KERNEL_POINTS * inputs, channels, 2)}
const FIRST = array<u32, ${layers}>(${list(OUTPUTS.slice(0, layers).map(({ first }) => first))});
const COUNT = array<u32, ${layers}>(${list(OUTPUTS.slice(0, layers).map(({ channels: count }) => count))});
var<workgroup> shared_sums: array<array<V, ${pixels}>, ${TILE.width * TILE.height * 4 * parts}>;
@compute @workgroup_size(${4 * parts}, ${TILE.width}, ${TILE.height})
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let p = vec2i(group.xy * vec2u(${TILE.width}u, ${TILE.height}u) + local.yz);
  let part = local.x / ${parts}u;
  let point = i32(local.x % ${parts}u);
  let tile = (local.z * ${TILE.width}u + local.y) * ${4 * parts}u;
  ${names.map((name) => `var ${name} = V(0.0);`).join(" ")}
  if (part < COUNT[group.z]) {
    let channel = FIRST[group.z] + part;
    if (point == 0) { ${names.map((name) => `${name} = bias(channel);`).join(" ")} }
    let near = (p + 1) / 2;
    for (var t = point; t < 4; t += ${parts}) {
      let q = near - vec2i(t & 1, t >> 1);
      let k = p + 1 - 2 * q;
      let row = (channel * ${KERNEL_POINTS}u + u32(k.y * 4 + k.x)) * ${inputs}u;
      for (var i = 0u; i < ${inputs}u; i += ${STEP}u) {
        ${lines(STEP, (n) => names.map((_, x) => `let v${n}_${x} = V(textureLoad(data, q + vec2i(${x * stripe + 1}, 1), i + ${n}u, 0));`).join(" "))}
        ${lines(STEP, (n) => `{ let m = weight(row + i + ${n}u); ${names.map((name, x) => `${name} += m * v${n}_${x};`).join(" ")} }`)}
      }
    }
  }
  shared_sums[tile + local.x] = array<V, ${pixels}>(${names.join(", ")});
  workgroupBarrier();
  if (point != 0 || p.x >= ${stripe * 2} || p.y >= ${input.height * 2}) { return; }
  let cell = p * 2 + vec2i(vec2u(part & 1u, part >> 1u));
  ${names.map((_, x) => `if (p.x + ${x * stripe * 2} < ${input.width * 2}) { textureStore(result, cell + vec2i(${x * stripe * 4}, 0), group.z, vec4f(${texel(x)})); }`).join("\n  ")}
}`;
}
