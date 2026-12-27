import { prelude as types } from "../shaders/common.ts";

/**
 * Shaders for the layers of the RIFE network. Data lies in buffers in groups of four channels:
 * index = (y * width + x) * groups + group number.
 * Weights are 4×4 matrices in the order [output group][kernel point][input group].
 */
export interface Grid {
  width: number;
  height: number;
}

/** Weights of one layer, exactly as they lie in the file. */
export interface LayerValues {
  weights: ArrayLike<number>;
  biases: ArrayLike<number>;
}

export type Activation = "leaky" | "leaky-residual";

const LEAKY_SLOPE = 0.2;

const prelude = (halfPrecision: boolean) => `${types(halfPrecision)}
fn leaky(v: V) -> V { return max(v, v * F(${LEAKY_SLOPE})); }`;

const times = (count: number, body: (i: number) => string) => Array.from({ length: count }, (_, i) => body(i)).join("\n");

interface ConvolutionSpec {
  input: Grid;
  inputGroups: number;
  outputGroups: number;
  stride: 1 | 2;
  activation: Activation;
  /** The first layer reads the image directly, the others read a buffer. */
  source: "buffer" | "image";
  halfPrecision: boolean;
  /** Weights placed directly in the code. On NVIDIA this is much faster for small layers. */
  constants?: LayerValues;
}

/** Up to this size the whole input fits into registers and one invocation computes all channels at once. */
const MAX_UNROLLED_GROUPS = 8;

export const usesUnrolled = (spec: Pick<ConvolutionSpec, "inputGroups" | "outputGroups">) =>
  Math.max(spec.inputGroups, spec.outputGroups) <= MAX_UNROLLED_GROUPS;

/** Number of workgroups for an output of the given size. */
export function convolutionWorkgroups(
  spec: Pick<ConvolutionSpec, "inputGroups" | "outputGroups">,
  { width, height }: Grid,
): [number, number, number] {
  return usesUnrolled(spec)
    ? [Math.ceil(width / 8), Math.ceil(height / 8), 1]
    : [Math.ceil(width / 4), Math.ceil(height / 4), Math.ceil(spec.outputGroups / 4)];
}

/** 3×3 convolution with zero padding. */
export function convolutionShader(spec: ConvolutionSpec): string {
  return usesUnrolled(spec) ? unrolledConvolution(spec) : wideConvolution(spec);
}

function convolutionHeader({ source, halfPrecision, constants }: ConvolutionSpec) {
  return `${prelude(halfPrecision)}
@group(0) @binding(0) ${source === "image" ? "var image: texture_2d<f32>;" : "var<storage, read> data: array<V>;"}
${
    constants
      ? "@group(0) @binding(1) var<storage, read_write> result: array<V>;"
      : `@group(0) @binding(1) var<storage, read> weights: array<M>;
@group(0) @binding(2) var<storage, read> biases: array<V>;
@group(0) @binding(3) var<storage, read_write> result: array<V>;`
  }`;
}

/** One invocation = one pixel, all channels. Summed by kernel points, so that few registers are enough. */
function unrolledConvolution(spec: ConvolutionSpec): string {
  const { input, inputGroups: inputs, outputGroups: outputs, stride, activation, source, constants } = spec;
  const [width, height] = [input.width / stride, input.height / stride];
  const inputIndexes = Array.from({ length: inputs }, (_, i) => i);
  const literal = (list: ArrayLike<number>, at: number, count: number) =>
    Array.from({ length: count }, (_, i) => String(Number(list[at + i].toPrecision(4)))).join(",");
  const weight = (i: number) => (constants ? `M(${literal(constants.weights, i * 16, 16)})` : `weights[${i}]`);
  const bias = (o: number) => (constants ? `V(${literal(constants.biases, o * 4, 4)})` : `biases[${o}]`);
  const read =
    source === "image"
      ? () => "V(vec4f(saturate(textureLoad(image, min(c, vec2i(textureDimensions(image)) - 1), 0).rgb), 0.0))"
      : (i: number) => `data[at + ${i}]`;
  const tap = (k: number) => `{
    let q = p + vec2i(${(k % 3) - 1}, ${Math.floor(k / 3) - 1});
    let c = clamp(q, vec2i(0), vec2i(${input.width - 1}, ${input.height - 1}));
    let inside = select(F(0), F(1), all(q == c));
    ${source === "image" ? "" : `let at = (c.y * ${input.width} + c.x) * ${inputs};`}
    ${inputIndexes.map((i) => `let v${i} = ${read(i)} * inside;`).join(" ")}
    ${times(outputs, (o) => `s${o} += ${inputIndexes.map((i) => `${weight((o * 9 + k) * inputs + i)} * v${i}`).join(" + ")};`)}
  }`;
  const residual = (o: number) =>
    activation === "leaky-residual" ? ` + data[(p.y * ${input.width} + p.x) * ${inputs} + ${o}]` : "";
  return `${convolutionHeader(spec)}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${width}u || id.y >= ${height}u) { return; }
  let p = vec2i(id.xy) * ${stride};
  ${times(outputs, (o) => `var s${o} = ${bias(o)};`)}
  ${times(9, tap)}
  let target_at = (id.y * ${width}u + id.x) * ${outputs}u;
  ${times(outputs, (o) => `result[target_at + ${o}u] = leaky(s${o}${residual(o)});`)}
}`;
}

/** One invocation = one pixel and one group of channels. Wide layers have few pixels, so they are split by channels too. */
function wideConvolution(spec: ConvolutionSpec): string {
  const { input, inputGroups: inputs, outputGroups: outputs, stride, activation } = spec;
  const [width, height] = [input.width / stride, input.height / stride];
  return `${convolutionHeader(spec)}
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${width}u || id.y >= ${height}u || id.z >= ${outputs}u) { return; }
  let p = vec2i(id.xy) * ${stride};
  var sum = biases[id.z];
  for (var k = 0u; k < 9u; k++) {
    let q = p + vec2i(i32(k % 3u) - 1, i32(k / 3u) - 1);
    if (any(q < vec2i(0)) || q.x >= ${input.width} || q.y >= ${input.height}) { continue; }
    let start = u32(q.y * ${input.width} + q.x) * ${inputs}u;
    let w = (id.z * 9u + k) * ${inputs}u;
    for (var i = 0u; i < ${inputs}u; i++) { sum += weights[w + i] * data[start + i]; }
  }
  let at = (id.y * ${width}u + id.x) * ${outputs}u + id.z;
  result[at] = leaky(sum${activation === "leaky-residual" ? ` + data[u32(p.y * ${input.width} + p.x) * ${inputs}u + id.z]` : ""});
}`;
}

interface TransposedSpec {
  input: Grid;
  inputGroups: number;
  halfPrecision: boolean;
}

/** Shared core of the transposed 4×4 convolution with stride 2: every output takes four input pixels. */
function transposedCore({ input, inputGroups: inputs, halfPrecision }: TransposedSpec) {
  return `${prelude(halfPrecision)}
@group(0) @binding(0) var<storage, read> data: array<V>;
@group(0) @binding(1) var<storage, read> weights: array<M>;
@group(0) @binding(2) var<storage, read> biases: array<V>;
fn transposed(p: vec2i, o: u32) -> V {
  var sum = biases[o];
  let near = (p + 1) / 2;
  for (var t = 0; t < 4; t++) {
    let q = near - vec2i(t & 1, t >> 1);
    if (any(q < vec2i(0)) || q.x >= ${input.width} || q.y >= ${input.height}) { continue; }
    let k = p + 1 - 2 * q;
    let start = u32(q.y * ${input.width} + q.x) * ${inputs}u;
    let w = (o * 16u + u32(k.y * 4 + k.x)) * ${inputs}u;
    for (var i = 0u; i < ${inputs}u; i++) { sum += weights[w + i] * data[start + i]; }
  }
  return sum;
}`;
}

/** Last layer of the encoder: four features per pixel at full resolution. */
export function featureShader(spec: TransposedSpec): string {
  return `${transposedCore(spec)}
@group(0) @binding(3) var features: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${spec.input.width * 2}u || id.y >= ${spec.input.height * 2}u) { return; }
  textureStore(features, id.xy, vec4f(transposed(vec2i(id.xy), 0u)));
}`;
}

/** The textures a block writes to, and the first network channel in each of them. */
const BLOCK_TEXTURES = [
  { name: "flow", first: 0, count: 4 },
  { name: "mask", first: 4, count: 1 },
  { name: "extraA", first: 5, count: 4 },
  { name: "extraB", first: 9, count: 4 },
];

/** Last layer of a block, including the shuffle of four channels into 2×2 pixels. */
export function blockOutputShader(spec: TransposedSpec): string {
  return spec.inputGroups <= MAX_UNROLLED_GROUPS ? narrowBlockOutput(spec) : wideBlockOutput(spec);
}

export function blockOutputWorkgroups({ input, inputGroups }: TransposedSpec): [number, number, number] {
  const tile = inputGroups <= MAX_UNROLLED_GROUPS ? 8 : 4;
  return [Math.ceil((input.width * 2) / tile), Math.ceil((input.height * 2) / tile), 1];
}

const blockTextureBindings = () =>
  BLOCK_TEXTURES.map(
    ({ name }, i) => `@group(0) @binding(${3 + i}) var ${name}: texture_storage_2d<rgba16float, write>;`,
  ).join("\n");

/** Narrow blocks have many pixels, so one invocation computes all channels at once. */
function narrowBlockOutput({ input, inputGroups: inputs, halfPrecision }: TransposedSpec): string {
  const channels = BLOCK_TEXTURES.reduce((total, { count }) => total + count, 0);
  const value = (first: number, count: number, i: number) => (i < count ? `f32(sum[${first + i}][s])` : "0.0");
  return `${prelude(halfPrecision)}
@group(0) @binding(0) var<storage, read> data: array<V>;
@group(0) @binding(1) var<storage, read> weights: array<M>;
@group(0) @binding(2) var<storage, read> biases: array<V>;
${blockTextureBindings()}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${input.width * 2}u || id.y >= ${input.height * 2}u) { return; }
  let p = vec2i(id.xy);
  let near = (p + 1) / 2;
  var sum: array<V, ${channels}>;
  for (var o = 0u; o < ${channels}u; o++) { sum[o] = biases[o]; }
  for (var t = 0; t < 4; t++) {
    let q = near - vec2i(t & 1, t >> 1);
    if (any(q < vec2i(0)) || q.x >= ${input.width} || q.y >= ${input.height}) { continue; }
    let k = p + 1 - 2 * q;
    let start = u32(q.y * ${input.width} + q.x) * ${inputs}u;
    for (var o = 0u; o < ${channels}u; o++) {
      let w = (o * 16u + u32(k.y * 4 + k.x)) * ${inputs}u;
      for (var i = 0u; i < ${inputs}u; i++) { sum[o] += weights[w + i] * data[start + i]; }
    }
  }
  for (var s = 0u; s < 4u; s++) {
    let cell = id.xy * 2u + vec2u(s & 1u, s >> 1u);
    ${BLOCK_TEXTURES.map(
      ({ name, first, count }) =>
        `textureStore(${name}, cell, vec4f(${[0, 1, 2, 3].map((i) => value(first, count, i)).join(", ")}));`,
    ).join("\n    ")}
  }
}`;
}

/** The z axis picks the texture, so that even a few pixels with many channels keep the whole GPU busy. */
function wideBlockOutput(spec: TransposedSpec): string {
  const branch = ({ name, first, count }: (typeof BLOCK_TEXTURES)[number], z: number) => {
    const channels = Array.from({ length: count }, (_, i) => i);
    const value = (i: number) => (i < count ? `f32(c${i}[s])` : "0.0");
    return `case ${z}u: {
      ${channels.map((i) => `let c${i} = transposed(p, ${first + i}u);`).join(" ")}
      for (var s = 0u; s < 4u; s++) {
        textureStore(${name}, id.xy * 2u + vec2u(s & 1u, s >> 1u), vec4f(${[0, 1, 2, 3].map(value).join(", ")}));
      }
    }`;
  };
  return `${transposedCore(spec)}
${blockTextureBindings()}
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${spec.input.width * 2}u || id.y >= ${spec.input.height * 2}u) { return; }
  let p = vec2i(id.xy);
  switch (id.z) {
    ${BLOCK_TEXTURES.map(branch).join("\n    ")}
    default: {}
  }
}`;
}

/** Sum of the shifts from all blocks so far, at full resolution. */
export const flowSum = (scales: number[]) => /* wgsl */ `
fn totalFlow(uv: vec2f) -> vec4f {
  return ${scales.map((scale, i) => `textureSampleLevel(flow${i}, bilinear, uv, 0.0) * ${scale.toFixed(1)}`).join(" + ")};
}`;

interface GatherSpec {
  /** Network size at full resolution (padded to a multiple of 128). */
  full: Grid;
  scale: number;
  /** Scales of the previous blocks. Empty for the first block. */
  previous: number[];
  halfPrecision: boolean;
}

export const FIRST_GATHER_GROUPS = 4;
export const NEXT_GATHER_GROUPS = 7;

/**
 * Prepares the input of a block: frames and features shifted by the estimate so far.
 * Downscaling in the original network reads only the 2×2 centre pixels, so only those need computing.
 */
export function gatherShader({ full, scale, previous, halfPrecision }: GatherSpec): string {
  const groups = previous.length ? NEXT_GATHER_GROUPS : FIRST_GATHER_GROUPS;
  const n = previous.length;
  const texture = (binding: number, name: string) => `@group(0) @binding(${binding}) var ${name}: texture_2d<f32>;`;
  const points = scale === 1 ? "array<vec2f, 1>(vec2f(0.5))" : gatherPoints(scale);
  const count = scale === 1 ? 1 : 4;
  const first = `
    sum[0] += vec4f(a.rgb, b.r);
    sum[1] += vec4f(b.gb, fa.rg);
    sum[2] += vec4f(fa.ba, fb.rg);
    sum[3] += vec4f(fb.ba, settings.x, 0.0);`;
  const next = `
    let m = textureSampleLevel(mask, bilinear, uv, 0.0).r;
    let ea = textureSampleLevel(extraA, bilinear, uv, 0.0);
    let eb = textureSampleLevel(extraB, bilinear, uv, 0.0);
    sum[0] += vec4f(a.rgb, b.r);
    sum[1] += vec4f(b.gb, fa.rg);
    sum[2] += vec4f(fa.ba, fb.rg);
    sum[3] += vec4f(fb.ba, settings.x, m);
    sum[4] += ea;
    sum[5] += eb;
    sum[6] += flow / ${scale.toFixed(1)};`;
  return `${prelude(halfPrecision)}
@group(0) @binding(0) var<uniform> settings: vec4f;
@group(0) @binding(1) var bilinear: sampler;
${["imageA", "imageB", "featuresA", "featuresB"].map((name, i) => texture(2 + i, name)).join("\n")}
@group(0) @binding(6) var<storage, read_write> result: array<V>;
${previous.map((_, i) => texture(7 + i, `flow${i}`)).join("\n")}
${n ? ["mask", "extraA", "extraB"].map((name, i) => texture(7 + n + i, name)).join("\n") : ""}
${n ? flowSum(previous) : ""}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2u(${full.width / scale}u, ${full.height / scale}u);
  if (any(id.xy >= size)) { return; }
  let full = vec2f(${full.width}.0, ${full.height}.0);
  let imageSize = vec2f(textureDimensions(imageA));
  var points = ${points};
  var sum: array<vec4f, ${groups}>;
  for (var k = 0; k < ${count}; k++) {
    let p = vec2f(id.xy) * ${scale.toFixed(1)} + points[k];
    let uv = p / full;
    let flow = ${n ? "totalFlow(uv)" : "vec4f(0.0)"};
    let a = textureSampleLevel(imageA, bilinear, (p + flow.xy) / imageSize, 0.0);
    let b = textureSampleLevel(imageB, bilinear, (p + flow.zw) / imageSize, 0.0);
    let fa = textureSampleLevel(featuresA, bilinear, (p + flow.xy) / full, 0.0);
    let fb = textureSampleLevel(featuresB, bilinear, (p + flow.zw) / full, 0.0);
    ${n ? next : first}
  }
  let at = (id.y * size.x + id.x) * ${groups}u;
  for (var g = 0u; g < ${groups}u; g++) { result[at + g] = V(sum[g] / ${count}.0); }
}`;
}

function gatherPoints(scale: number) {
  const low = (scale / 2 - 0.5).toFixed(1);
  const high = (scale / 2 + 0.5).toFixed(1);
  return `array<vec2f, 4>(vec2f(${low}, ${low}), vec2f(${high}, ${low}), vec2f(${low}, ${high}), vec2f(${high}, ${high}))`;
}
