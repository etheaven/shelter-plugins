import { prelude } from "./common.ts";

/** Shared base for the 3×3 convolutions of the upscaling network. Channels go in groups of four, each is one texture layer. */
export interface Layer {
  /** 4×4 matrices by columns in the order [output group][input group][kernel point]. */
  kernels: ArrayLike<number>;
  bias: ArrayLike<number>;
}

export interface LayerShape {
  inputs: number;
  outputs: number;
}

export interface ShaderTarget {
  halfPrecision: boolean;
  /**
   * Weights directly in the shader code. NVIDIA is several times faster with them, Apple on the contrary slower
   * (measured on an RTX 4090 and an M4 Pro), so there they go through a uniform.
   */
  constantWeights: boolean;
}

/** A shader that computes part of the outputs of one layer. */
export interface LayerPass {
  code: string;
  /** The output texture layers it writes to. */
  outputs: number[];
  /** Matrices for the uniform one after another, or `null` when they are in the code. */
  uniform: Float32Array | null;
}

export const TAPS = [-1, 0, 1].flatMap((y) => [-1, 0, 1].map((x) => [x, y] as const));
const MATRIX_SIZE = 16;
/** One shader may write this many textures on any card. */
const MAX_OUTPUTS = 4;

export const range = (count: number) => Array.from({ length: count }, (_, i) => i);
export const chunks = <T>(items: T[], size = MAX_OUTPUTS): T[][] =>
  range(Math.ceil(items.length / size)).map((i) => items.slice(i * size, (i + 1) * size));

const list = (values: ArrayLike<number>, start: number, count: number) =>
  range(count)
    .map((i) => String(Number(values[start + i].toPrecision(5))))
    .join(",");

/** Splits the continuous weights from the file into layers. */
export function splitWeights(values: ArrayLike<number>, shapes: LayerShape[]): Layer[] {
  let offset = 0;
  const take = (count: number) => {
    const part = Array.from({ length: count }, (_, i) => values[offset + i]);
    offset += count;
    return part;
  };
  const layers = shapes.map(({ inputs, outputs }) => ({
    kernels: take(inputs * outputs * TAPS.length * MATRIX_SIZE),
    bias: take(outputs * 4),
  }));
  if (offset !== values.length) throw new Error("The upscaling network weights have the wrong size");
  return layers;
}

interface Convolution {
  layer: Layer;
  /** How many groups the layer's input has. */
  inputs: number;
  /** The output groups the shader computes into variables `s0`, `s1`… in order. */
  sums: number[];
  /** Input textures. */
  bindings: string[];
  /** Code that loads the input at point `q` into variables `v0`, `v1`… */
  read: string;
  /** Output texture layers and the expression written to each of them. */
  outputs: { index: number; value: string }[];
  /** The texture that determines the size. */
  sized: string;
  target: ShaderTarget;
}

/** One invocation computes one pixel. Summed by kernel points, so that few registers are enough. */
export function convolutionPass(convolution: Convolution): LayerPass {
  const { layer, inputs, sums, bindings, read, outputs, sized, target } = convolution;
  const uniform: number[] = [];
  const matrix = (index: number) => {
    const at = index * MATRIX_SIZE;
    if (target.constantWeights) return `M(${list(layer.kernels, at, MATRIX_SIZE)})`;
    for (let i = 0; i < MATRIX_SIZE; i++) uniform.push(layer.kernels[at + i]);
    return `weights[${uniform.length / MATRIX_SIZE - 1}]`;
  };
  const taps = TAPS.map(([x, y], tap) => {
    const sum = (output: number) =>
      range(inputs)
        .map((input) => `${matrix((output * inputs + input) * TAPS.length + tap)} * v${input}`)
        .join(" + ");
    return `{
    let q = clamp(p + vec2i(${x}, ${y}), vec2i(0), size - 1);
    ${read}
    ${sums.map((output, i) => `s${i} += ${sum(output)};`).join("\n    ")}
  }`;
  }).join("\n  ");
  const declarations = [
    ...bindings,
    ...outputs.map((_, i) => `var out${i}: texture_storage_2d<rgba16float, write>;`),
    ...(uniform.length ? [`var<uniform> weights: array<M, ${uniform.length / MATRIX_SIZE}>;`] : []),
  ];
  const code = /* wgsl */ `
${prelude(target.halfPrecision)}
fn leaky(v: V) -> V { return max(v, v * F(0.1)); }
fn renew(old: V, gate: V, next: V) -> V {
  let bounded = clamp(next, V(-1.0), V(1.0));
  return old + (bounded + (next - bounded) * F(0.01) - old) / (exp(-gate) + F(1.0));
}
${declarations.map((declaration, i) => `@group(0) @binding(${i}) ${declaration}`).join("\n")}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(${sized}));
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
  ${sums.map((output, i) => `var s${i} = V(${list(layer.bias, output * 4, 4)});`).join(" ")}
  ${taps}
  ${outputs.map(({ value }, i) => `textureStore(out${i}, p, vec4f(${value}));`).join("\n  ")}
}`;
  return { code, outputs: outputs.map(({ index }) => index), uniform: uniform.length ? new Float32Array(uniform) : null };
}
