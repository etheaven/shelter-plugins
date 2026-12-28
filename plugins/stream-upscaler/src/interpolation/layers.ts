import { prelude as types } from "../shaders/common.ts";

/**
 * Shaders for the layers of the RIFE network. Channels go in groups of four, each group is one layer of a texture.
 * Around every texture there is a border one pixel wide that stays zero, so the edges need no special care.
 * Weights are 4×4 matrices in the order [output group][kernel point][input group].
 *
 * A layer with stride 2 reads a folded texture: 2×2 pixels lie in one point, each in its own texture layers.
 * Neighbouring invocations then read neighbouring points, which is about four times faster than skipping every other one.
 */
export interface Grid {
  width: number;
  height: number;
}

/** Weights of one layer, exactly as they lie in the file. */
export interface LayerValues {
  weights: Float16Array;
  biases: Float16Array;
}

/** How invocations divide the work of one layer. */
export interface Division {
  /**
   * Distant pixels that one invocation computes with the weights it has loaded. Neighbouring invocations still read
   * neighbouring pixels, which textures need to be fast.
   */
  pixels: number;
  /** Output groups computed by one invocation. */
  outputs: number;
  /** Invocations that share the kernel points of one output. A small layer would otherwise mostly wait for memory. */
  parts: number;
}

/** What the shaders of this card should look like. */
export interface Style {
  halfPrecision: boolean;
  /** Weights of narrow layers placed directly in the code. NVIDIA is several times faster with them. */
  constantWeights: boolean;
  /** Four invocations sample the four pixels that are averaged, instead of one sampling them all. */
  sampleInParts: boolean;
  divide: (output: Grid) => Division;
}

/** Below this many pixels a layer cannot keep a whole Apple chip busy. */
const SMALL_GRID = 500;

/** Measured on an RTX 4090 slowed down to the speed of an RTX 4060 Ti, and on an M4 Pro. */
export function styleFor(vendor: string, supportsHalf: boolean): Style {
  if (vendor === "apple") {
    const usual = { pixels: 2, outputs: 2, parts: 1 };
    const small = { pixels: 1, outputs: 2, parts: 3 };
    const divide = ({ width, height }: Grid) => (width * height < SMALL_GRID ? small : usual);
    return { halfPrecision: supportsHalf, constantWeights: false, sampleInParts: false, divide };
  }
  // NVIDIA computes 32-bit numbers just as fast and compiles them twice as fast.
  const halfPrecision = supportsHalf && vendor !== "nvidia";
  return { halfPrecision, constantWeights: true, sampleInParts: true, divide: () => ({ pixels: 4, outputs: 1, parts: KERNEL_POINTS }) };
}

const LEAKY_SLOPE = 0.2;
const KERNEL_POINTS = 9;
/** Wider layers have too many weights to be placed in the code. */
const MAX_CONSTANT_GROUPS = 8;

export const range = (count: number) => Array.from({ length: count }, (_, i) => i);
export const lines = (count: number, body: (i: number) => string) => range(count).map(body).join("\n");

export const prelude = (halfPrecision: boolean) => `${types(halfPrecision)}
fn leaky(v: V) -> V { return max(v, v * F(${LEAKY_SLOPE})); }`;

const literal = (values: ArrayLike<number>, start: number, count: number) =>
  range(count)
    .map((i) => String(Number(values[start + i].toPrecision(5))))
    .join(",");

/** The matrix with the given number and the shift of one output group, as numbers in the code. */
export const constantMatrix = ({ weights }: LayerValues, index: number) => `M(${literal(weights, index * 16, 16)})`;
export const constantBias = ({ biases }: LayerValues, group: number) => `V(${literal(biases, group * 4, 4)})`;

/**
 * Weights in a buffer, always stored in half precision. A card without half precision, or one that is faster without it,
 * unpacks them itself.
 */
export function storedWeights(halfPrecision: boolean, matrices: number, groups: number, firstBinding: number): string {
  const binding = (i: number, name: string, type: string) =>
    `@group(0) @binding(${firstBinding + i}) var<storage, read> ${name}: ${type};`;
  if (halfPrecision) {
    return `${binding(0, "weights", `array<M, ${matrices}>`)}
${binding(1, "biases", `array<V, ${groups}>`)}
fn weight(i: u32) -> M { return weights[i]; }
fn bias(i: u32) -> V { return biases[i]; }`;
  }
  return `${binding(0, "weights", `array<vec4u, ${matrices * 2}>`)}
${binding(1, "biases", `array<vec2u, ${groups}>`)}
fn unpack(v: vec2u) -> V { return vec4f(unpack2x16float(v.x), unpack2x16float(v.y)); }
fn weight(i: u32) -> M {
  let a = weights[i * 2u];
  let b = weights[i * 2u + 1u];
  return M(unpack(a.xy), unpack(a.zw), unpack(b.xy), unpack(b.zw));
}
fn bias(i: u32) -> V { return unpack(biases[i]); }`;
}

export interface ConvolutionSpec {
  output: Grid;
  inputGroups: number;
  outputGroups: number;
  /** With stride 2 the input is a folded texture. */
  stride: 1 | 2;
  /** The next layer has stride 2, so it needs a folded texture. */
  folded?: boolean;
  /** Adds the input to the result. */
  residual?: boolean;
  /** The first layer reads the picture itself. It is computed as if the picture had this size. */
  image?: Grid;
}

const isNarrow = ({ inputGroups, outputGroups }: ConvolutionSpec) =>
  Math.max(inputGroups, outputGroups) <= MAX_CONSTANT_GROUPS;

/** Whether the shader has the weights in its code, or expects them in buffers. */
export const usesConstants = (spec: ConvolutionSpec, { constantWeights }: Style) => constantWeights && isNarrow(spec);

/** Number of workgroups for the layer. */
export function convolutionWorkgroups(spec: ConvolutionSpec, style: Style): [number, number, number] {
  const { width, height } = spec.output;
  if (usesConstants(spec, style)) return [Math.ceil(width / 8), Math.ceil(height / 8), 1];
  const division = style.divide(spec.output);
  const tile = tileOf(division);
  const stripe = Math.ceil(width / division.pixels);
  return [Math.ceil(stripe / tile.width), Math.ceil(height / tile.height), Math.ceil(spec.outputGroups / division.outputs)];
}

/** Pixels of one workgroup. Cards run 32 invocations at once, a smaller group would leave some of them idle. */
const tileOf = ({ parts }: Division): Grid => (parts === 1 ? { width: 8, height: 4 } : { width: 4, height: 4 });

/** 3×3 convolution. Reads and writes textures with a zero border. */
export const convolutionShader = (spec: ConvolutionSpec, style: Style, values: LayerValues) =>
  usesConstants(spec, style) ? constantConvolution(spec, style, values) : storedConvolution(spec, style);

/**
 * Defines `load`, which reads one input group at a kernel point of pixel `p`. The point is counted from the top left one,
 * so with the border it needs no shift.
 */
function input({ image, stride, inputGroups }: ConvolutionSpec) {
  if (image) {
    return `@group(0) @binding(0) var data: texture_2d<f32>;
fn load(p: vec2i, point: vec2i, group: u32) -> V {
  let q = p * ${stride} + point - 1;
  let color = textureLoad(data, clamp(q, vec2i(0), vec2i(textureDimensions(data)) - 1), 0).rgb;
  return V(select(vec4f(0.0), vec4f(saturate(color), 0.0), all(q >= vec2i(0)) && all(q < vec2i(${image.width}, ${image.height}))));
}`;
  }
  const texel = stride === 1
    ? "p + point, group"
    : `p + ((point + 1) >> vec2u(1u)), group + ${inputGroups}u * u32(((point.x + 1) & 1) + 2 * ((point.y + 1) & 1))`;
  return `@group(0) @binding(0) var data: texture_2d_array<f32>;
fn load(p: vec2i, point: vec2i, group: u32) -> V { return V(textureLoad(data, ${texel}, 0)); }`;
}

/** Defines `store`, which writes one output group of pixel `p`. */
export const output = (binding: number, groups: number, folded = false) => `
@group(0) @binding(${binding}) var result: texture_storage_2d_array<rgba16float, write>;
fn store(p: vec2i, group: u32, value: vec4f) {
  ${folded
    ? `textureStore(result, (p >> vec2u(1u)) + 1, group + ${groups}u * u32((p.x & 1) + 2 * (p.y & 1)), value);`
    : "textureStore(result, p + 1, group, value);"}
}`;

/** One invocation computes all channels of one pixel. Summed by kernel points, so that few registers are enough. */
function constantConvolution(spec: ConvolutionSpec, { halfPrecision }: Style, values: LayerValues): string {
  const { inputGroups: inputs, outputGroups: outputs } = spec;
  const { width, height } = spec.output;
  const matrix = (o: number, k: number, i: number) => constantMatrix(values, (o * KERNEL_POINTS + k) * inputs + i);
  const point = (k: number) => `{
    ${lines(inputs, (i) => `let v${i} = load(p, vec2i(${k % 3}, ${Math.floor(k / 3)}), ${i}u);`)}
    ${lines(outputs, (o) => `s${o} += ${range(inputs).map((i) => `${matrix(o, k, i)} * v${i}`).join(" + ")};`)}
  }`;
  return `${prelude(halfPrecision)}
${input(spec)}
${output(1, outputs, spec.folded)}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${width}u || id.y >= ${height}u) { return; }
  let p = vec2i(id.xy);
  ${lines(outputs, (o) => `var s${o} = ${constantBias(values, o)};`)}
  ${lines(KERNEL_POINTS, point)}
  ${lines(outputs, (o) => `store(p, ${o}u, vec4f(leaky(s${o}${spec.residual ? ` + load(p, vec2i(1), ${o}u)` : ""})));`)}
}`;
}

/** Input groups read in one step of the inner loop. */
const STEP = 4;

/** Weights come from a buffer. How the work is divided between invocations is described in `Division`. */
function storedConvolution(spec: ConvolutionSpec, style: Style): string {
  const { inputGroups: inputs, outputGroups: outputs, residual } = spec;
  const { width, height } = spec.output;
  const division = style.divide(spec.output);
  const { pixels, outputs: perCall, parts } = division;
  const tile = tileOf(division);
  const stripe = Math.ceil(width / pixels);
  const sums = range(pixels).flatMap((x) => range(perCall).map((o) => ({ x, o, name: `s${x}_${o}` })));
  const steps = range(Math.ceil(inputs / STEP)).map((n) => range(Math.min(STEP, inputs - n * STEP)).map((i) => n * STEP + i));
  const step = (groups: number[]) => `{
      ${groups.flatMap((i) => range(pixels).map((x) => `let v${i}_${x} = load(p + vec2i(${x * stripe}, 0), point, ${i}u);`)).join("\n")}
      ${groups.flatMap((i) => range(perCall).map((o) => `{ let m = weight(row${o} + ${i}u); ${range(pixels).map((x) => `s${x}_${o} += m * v${i}_${x};`).join(" ")} }`)).join("\n")}
    }`;
  const write = ({ x, o, name }: (typeof sums)[number]) => {
    const sum = parts === 1 ? name : range(parts).map((part) => `shared_sums[${part * tile.width * tile.height}u + place].${name}`).join(" + ");
    return `if (first + ${o}u < ${outputs}u && p.x + ${x * stripe} < ${width}) {
    let at = p + vec2i(${x * stripe}, 0);
    store(at, first + ${o}u, vec4f(leaky(${sum} + bias(first + ${o}u)${residual ? ` + load(at, vec2i(1), first + ${o}u)` : ""})));
  }`;
  };
  return `${prelude(style.halfPrecision)}
${input(spec)}
${output(1, outputs, spec.folded)}
${storedWeights(style.halfPrecision, outputs * KERNEL_POINTS * inputs, outputs, 2)}
${parts > 1 ? sharedSums(sums.map(({ name }) => name), parts * tile.width * tile.height) : ""}
@compute @workgroup_size(${tile.width}, ${tile.height}, ${parts})
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let p = vec2i(group.xy * vec2u(${tile.width}u, ${tile.height}u) + local.xy);
  let first = group.z * ${perCall}u;
  let place = local.y * ${tile.width}u + local.x;
  ${sums.map(({ name }) => `var ${name} = V(0.0);`).join(" ")}
  for (var k = local.z * ${KERNEL_POINTS / parts}u; k < (local.z + 1u) * ${KERNEL_POINTS / parts}u; k++) {
    let point = vec2i(vec2u(k % 3u, k / 3u));
    ${lines(perCall, (o) => `let row${o} = ((first + ${o}u) * ${KERNEL_POINTS}u + k) * ${inputs}u;`)}
    ${steps.map(step).join("\n")}
  }
  ${parts > 1 ? `shared_sums[local.z * ${tile.width * tile.height}u + place] = Sums(${sums.map(({ name }) => name).join(", ")});\n  workgroupBarrier();` : ""}
  if (local.z != 0u || p.x >= ${stripe} || p.y >= ${height}) { return; }
  ${sums.map(write).join("\n  ")}
}`;
}

const sharedSums = (names: string[], count: number) => `struct Sums { ${names.map((name) => `${name}: V`).join(", ")} }
var<workgroup> shared_sums: array<Sums, ${count}>;`;
