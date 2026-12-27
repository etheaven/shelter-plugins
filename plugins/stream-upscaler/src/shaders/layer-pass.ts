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
  /** Assembles the shader code. All of them at once would freeze the window, so each is assembled only when its turn comes. */
  code: () => string;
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
  const uniform = convolution.target.constantWeights ? null : usedMatrices(convolution);
  return { code: () => convolutionCode(convolution), outputs: convolution.outputs.map(({ index }) => index), uniform };
}

/** Matrices in the order the shader uses them: by kernel points, then outputs, then inputs. */
function usedMatrices({ layer: { kernels }, inputs, sums }: Convolution): Float32Array {
  const starts = TAPS.flatMap((_, tap) =>
    sums.flatMap((output) => range(inputs).map((input) => ((output * inputs + input) * TAPS.length + tap) * MATRIX_SIZE)),
  );
  return Float32Array.from({ length: starts.length * MATRIX_SIZE }, (_, i) => kernels[starts[Math.floor(i / MATRIX_SIZE)] + (i % MATRIX_SIZE)]);
}

function convolutionCode({ layer, inputs, sums, bindings, read, outputs, sized, target }: Convolution): string {
  const taps = TAPS.map(([x, y], tap) => {
    const matrix = (sum: number, input: number) => {
      if (!target.constantWeights) return `weights[${(tap * sums.length + sum) * inputs + input}]`;
      return `M(${list(layer.kernels, ((sums[sum] * inputs + input) * TAPS.length + tap) * MATRIX_SIZE, MATRIX_SIZE)})`;
    };
    const total = (sum: number) =>
      range(inputs)
        .map((input) => `${matrix(sum, input)} * v${input}`)
        .join(" + ");
    return `{
    let q = clamp(p + vec2i(${x}, ${y}), vec2i(0), size - 1);
    ${read}
    ${sums.map((_, i) => `s${i} += ${total(i)};`).join("\n    ")}
  }`;
  }).join("\n  ");
  const declarations = [
    ...bindings,
    ...outputs.map((_, i) => `var out${i}: texture_storage_2d<rgba16float, write>;`),
    ...(target.constantWeights ? [] : [`var<uniform> weights: array<M, ${TAPS.length * sums.length * inputs}>;`]),
  ];
  return /* wgsl */ `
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
}
