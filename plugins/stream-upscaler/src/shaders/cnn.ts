import { prelude } from "./common.ts";

/**
 * Zväčšovacia sieť v tvare Anime4K Upscale CNN x2 (bloc97, licencia MIT), váhy sú dotrénované
 * na hrách a drobnom texte po kompresii. Váhy sú v shaderi ako konštanty, aby ich prekladač zjednodušil.
 */
export interface Layer {
  /** Matice 4×4 po stĺpcoch v poradí [výstupná štvorica][vstupná štvorica][bod jadra]. */
  kernels: ArrayLike<number>;
  bias: ArrayLike<number>;
}

export interface UpscalerWeights {
  /** Počet štvoríc kanálov v každej vrstve. */
  groups: number;
  layers: Layer[];
}

export const FEATURE_LAYERS = 7;
/** Oprava pre R, G a B, vždy po štyroch podpixeloch. */
export const OUTPUT_GROUPS = 3;
const MATRIX_SIZE = 16;
const TAPS = [-1, 0, 1].flatMap((y) => [-1, 0, 1].map((x) => [x, y] as const));

const range = (count: number) => Array.from({ length: count }, (_, i) => i);
const text = (value: number) => String(Number(value.toPrecision(5)));
const slice = (values: ArrayLike<number>, start: number, count: number) =>
  range(count)
    .map((i) => text(values[start + i]))
    .join(",");
const matrix = ({ kernels }: Layer, index: number) => `M(${slice(kernels, index * MATRIX_SIZE, MATRIX_SIZE)})`;
const vector = ({ bias }: Layer, group: number) => `V(${slice(bias, group * 4, 4)})`;

/** Rozdelí súvislé váhy na vrstvy: prvá 3×3, šesť stredných 3×3 a posledná 1×1. */
export function parseUpscalerWeights(values: ArrayLike<number>, groups: number): UpscalerWeights {
  const shapes = [
    { inputs: 1, outputs: groups, taps: TAPS.length },
    ...range(FEATURE_LAYERS - 1).map(() => ({ inputs: groups * 2, outputs: groups, taps: TAPS.length })),
    { inputs: groups * 2 * FEATURE_LAYERS, outputs: OUTPUT_GROUPS, taps: 1 },
  ];
  let offset = 0;
  const take = (count: number) => {
    const part = range(count).map((i) => values[offset + i]);
    offset += count;
    return part;
  };
  const layers = shapes.map(({ inputs, outputs, taps }) => ({
    kernels: take(inputs * outputs * taps * MATRIX_SIZE),
    bias: take(outputs * 4),
  }));
  if (offset !== values.length) throw new Error("Váhy zväčšovacej siete majú nesprávnu veľkosť");
  return { groups, layers };
}

/**
 * Úzka sieť má váhy vždy ako konštanty v shaderi. Pri širokej záleží na karte: NVIDIA je s konštantami
 * trikrát rýchlejšia, Apple trikrát pomalšia (merané na RTX 4090 a M4 Pro), preto tam idú cez uniform.
 */
const MAX_CONSTANT_GROUPS = 2;

export interface ShaderTarget {
  halfPrecision: boolean;
  /** Či karta zvláda aj veľa konštánt naraz. */
  manyConstants: boolean;
}

const usesConstants = (groups: number, { manyConstants }: ShaderTarget) => manyConstants || groups <= MAX_CONSTANT_GROUPS;
/** Zaručená veľkosť uniformu je 64 kB, matica zaberá v polovičnej presnosti 32 a v plnej 64 bajtov. */
const UNIFORM_BYTES = 65536;
const MAX_OUTPUTS = 4;

/** Shader, ktorý počíta vymenované štvorice výstupných kanálov. */
export interface LayerPass {
  code: string;
  outputs: number[];
  /** Matice pre uniform za sebou, alebo `null`, keď sú priamo v kóde. */
  uniform: Float32Array | null;
}

const splitOutputs = (outputs: number, matricesPerOutput: number, groups: number, target: ShaderTarget): number[][] => {
  const perUniform = Math.floor(UNIFORM_BYTES / (matricesPerOutput * (target.halfPrecision ? 32 : 64)));
  const size = usesConstants(groups, target) ? MAX_OUTPUTS : Math.max(1, Math.min(MAX_OUTPUTS, perUniform));
  return range(Math.ceil(outputs / size)).map((i) => range(outputs).slice(i * size, (i + 1) * size));
};

/** Odovzdáva matice shaderu: úzkej sieti ako konštanty, širokej cez uniform. */
class MatrixSource {
  private readonly values: number[] = [];
  private readonly constant: boolean;
  private readonly layer: Layer;

  constructor(layer: Layer, constant: boolean) {
    this.layer = layer;
    this.constant = constant;
  }

  get(index: number): string {
    if (this.constant) return matrix(this.layer, index);
    const at = this.values.length / MATRIX_SIZE;
    for (let i = 0; i < MATRIX_SIZE; i++) this.values.push(this.layer.kernels[index * MATRIX_SIZE + i]);
    return `weights[${at}]`;
  }

  get uniform() {
    return this.constant ? null : new Float32Array(this.values);
  }
}

interface PassParts {
  bindings: string[];
  /** Textúra, podľa ktorej sa určí rozmer. */
  sized: string;
  layer: Layer;
  outputs: number[];
  body: string;
  matrices: MatrixSource;
  target: ShaderTarget;
}

function assemble({ bindings, sized, layer, outputs, body, matrices, target }: PassParts): LayerPass {
  const { uniform } = matrices;
  const declarations = [
    ...bindings,
    ...outputs.map((o) => `var out${o}: texture_storage_2d<rgba16float, write>;`),
    ...(uniform ? [`var<uniform> weights: array<M, ${uniform.length / MATRIX_SIZE}>;`] : []),
  ];
  const code = /* wgsl */ `
${prelude(target.halfPrecision)}
${declarations.map((declaration, i) => `@group(0) @binding(${i}) ${declaration}`).join("\n")}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(${sized}));
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
  ${outputs.map((o) => `var s${o} = ${vector(layer, o)};`).join(" ")}
  ${body}
  ${outputs.map((o) => `textureStore(out${o}, p, vec4f(s${o}));`).join(" ")}
}`;
  return { code, outputs, uniform };
}

export function firstLayerPasses({ groups, layers }: UpscalerWeights, target: ShaderTarget): LayerPass[] {
  const [layer] = layers;
  return splitOutputs(groups, TAPS.length, groups, target).map((outputs) => {
    const matrices = new MatrixSource(layer, usesConstants(groups, target));
    const body = TAPS.map(
      ([x, y], k) => `{
    let v = V(textureLoad(source, clamp(p + vec2i(${x}, ${y}), vec2i(0), size - 1), 0));
    ${outputs.map((o) => `s${o} += ${matrices.get(o * TAPS.length + k)} * v;`).join(" ")}
  }`,
    ).join("\n  ");
    const bindings = ["var source: texture_2d<f32>;"];
    return assemble({ bindings, sized: "source", layer, outputs, body, matrices, target });
  });
}

/** Každý vstup sa rozdelí na kladnú a zápornú časť, sieť tak má dvojnásobok kanálov zadarmo. */
const splitSigns = (texture: string, at: string, groups: number) =>
  range(groups)
    .map(
      (g) =>
        `let v${g} = V(textureLoad(${texture}, ${at}, ${g}, 0)); let p${g} = max(v${g}, V()); let n${g} = max(-v${g}, V());`,
    )
    .join("\n    ");
const signed = (i: number, groups: number) => (i < groups ? `p${i}` : `n${i - groups}`);

export function middleLayerPasses(
  { groups, layers }: UpscalerWeights,
  index: number,
  target: ShaderTarget,
): LayerPass[] {
  const layer = layers[index];
  const inputs = groups * 2;
  return splitOutputs(groups, inputs * TAPS.length, groups, target).map((outputs) => {
    const matrices = new MatrixSource(layer, usesConstants(groups, target));
    const sum = (o: number, k: number) =>
      range(inputs)
        .map((i) => `${matrices.get((o * inputs + i) * TAPS.length + k)} * ${signed(i, groups)}`)
        .join(" + ");
    const body = TAPS.map(
      ([x, y], k) => `{
    let q = clamp(p + vec2i(${x}, ${y}), vec2i(0), size - 1);
    ${splitSigns("features", "q", groups)}
    ${outputs.map((o) => `s${o} += ${sum(o, k)};`).join("\n    ")}
  }`,
    ).join("\n  ");
    const bindings = ["var features: texture_2d_array<f32>;"];
    return assemble({ bindings, sized: "features", layer, outputs, body, matrices, target });
  });
}

/** Spojí výstupy všetkých vrstiev do opravy farieb. */
export function lastLayerPasses({ groups, layers }: UpscalerWeights, target: ShaderTarget): LayerPass[] {
  const layer = layers[FEATURE_LAYERS];
  const inputs = groups * 2;
  return splitOutputs(OUTPUT_GROUPS, inputs * FEATURE_LAYERS, groups, target).map((outputs) => {
    const matrices = new MatrixSource(layer, usesConstants(groups, target));
    const sum = (o: number, n: number) =>
      range(inputs)
        .map((i) => `${matrices.get((o * FEATURE_LAYERS + n) * inputs + i)} * ${signed(i, groups)}`)
        .join(" + ");
    const body = range(FEATURE_LAYERS)
      .map(
        (n) => `{
    ${splitSigns(`features${n}`, "p", groups)}
    ${outputs.map((o) => `s${o} += ${sum(o, n)};`).join("\n    ")}
  }`,
      )
      .join("\n  ");
    const bindings = range(FEATURE_LAYERS).map((n) => `var features${n}: texture_2d_array<f32>;`);
    return assemble({ bindings, sized: "features0", layer, outputs, body, matrices, target });
  });
}
