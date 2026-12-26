import { prelude as types } from "../shaders/common.ts";

/**
 * Shadery pre vrstvy siete RIFE. Dáta ležia v bufferoch po štvoriciach kanálov:
 * index = (y * šírka + x) * štvorice + poradie štvorice.
 * Váhy sú matice 4×4 v poradí [výstupná štvorica][bod jadra][vstupná štvorica].
 */
export interface Grid {
  width: number;
  height: number;
}

/** Váhy jednej vrstvy tak, ako ležia v súbore. */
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
  /** Prvá vrstva číta priamo obrázok, ostatné buffer. */
  source: "buffer" | "image";
  halfPrecision: boolean;
  /** Váhy vložené priamo do kódu. Na NVIDII je to pri malých vrstvách výrazne rýchlejšie. */
  constants?: LayerValues;
}

/** Do tejto veľkosti sa celý vstup zmestí do registrov a jedno spustenie počíta všetky kanály naraz. */
const MAX_UNROLLED_GROUPS = 8;

export const usesUnrolled = (spec: Pick<ConvolutionSpec, "inputGroups" | "outputGroups">) =>
  Math.max(spec.inputGroups, spec.outputGroups) <= MAX_UNROLLED_GROUPS;

/** Počet pracovných skupín pre výstup danej veľkosti. */
export function convolutionWorkgroups(
  spec: Pick<ConvolutionSpec, "inputGroups" | "outputGroups">,
  { width, height }: Grid,
): [number, number, number] {
  return usesUnrolled(spec)
    ? [Math.ceil(width / 8), Math.ceil(height / 8), 1]
    : [Math.ceil(width / 4), Math.ceil(height / 4), Math.ceil(spec.outputGroups / 4)];
}

/** Konvolúcia 3×3 s nulovým okrajom. */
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

/** Jedno spustenie = jeden pixel, všetky kanály. Súčet sa tvorí po bodoch jadra, aby stačilo málo registrov. */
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

/** Jedno spustenie = jeden pixel a jedna štvorica kanálov. Široké vrstvy majú málo pixelov, preto sa delia aj podľa kanálov. */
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

/** Spoločné jadro transponovanej konvolúcie 4×4 s krokom 2: každý výstup berie štyri vstupné pixely. */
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

/** Posledná vrstva kódovača: štyri príznaky na pixel v plnom rozlíšení. */
export function featureShader(spec: TransposedSpec): string {
  return `${transposedCore(spec)}
@group(0) @binding(3) var features: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${spec.input.width * 2}u || id.y >= ${spec.input.height * 2}u) { return; }
  textureStore(features, id.xy, vec4f(transposed(vec2i(id.xy), 0u)));
}`;
}

/** Textúry, do ktorých blok zapisuje, a prvý kanál siete v každej z nich. */
const BLOCK_TEXTURES = [
  { name: "flow", first: 0, count: 4 },
  { name: "mask", first: 4, count: 1 },
  { name: "extraA", first: 5, count: 4 },
  { name: "extraB", first: 9, count: 4 },
];

/** Posledná vrstva bloku vrátane preusporiadania štyroch kanálov na 2×2 pixely. */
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

/** Úzke bloky majú veľa pixelov, preto jedno spustenie počíta všetky kanály naraz. */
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

/** Os z vyberá textúru, aby aj pár pixelov s mnohými kanálmi zamestnalo celú GPU. */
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

/** Súčet posunov zo všetkých doterajších blokov v plnom rozlíšení. */
export const flowSum = (scales: number[]) => /* wgsl */ `
fn totalFlow(uv: vec2f) -> vec4f {
  return ${scales.map((scale, i) => `textureSampleLevel(flow${i}, bilinear, uv, 0.0) * ${scale.toFixed(1)}`).join(" + ")};
}`;

interface GatherSpec {
  /** Rozmer siete v plnom rozlíšení (doplnený na násobok 128). */
  full: Grid;
  scale: number;
  /** Mierky predošlých blokov. Pri prvom bloku prázdne. */
  previous: number[];
  halfPrecision: boolean;
}

export const FIRST_GATHER_GROUPS = 4;
export const NEXT_GATHER_GROUPS = 7;

/**
 * Pripraví vstup bloku: snímky a príznaky posunuté podľa doterajšieho odhadu.
 * Zmenšenie v pôvodnej sieti číta len 2×2 stredové pixely, preto stačí počítať iba tie.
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
