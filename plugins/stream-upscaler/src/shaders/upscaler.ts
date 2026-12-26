import { chunks, convolutionPass, range, splitWeights, type Layer, type LayerPass, type ShaderTarget } from "./layer-pass.ts";

/**
 * Sieť, ktorá z 1280×720 kreslí priamo 1920×1080. Počíta v polovičnom rozlíšení: štyri vstupné pixely sú vždy
 * presne deväť výstupných, takže text trafí mriežku monitora. Pamätá si predošlé snímky a text, ktorý
 * kompresia miestami vymaže, si z nich poskladá.
 */
export interface UpscalerShape {
  /** Štvorice kanálov v stredných vrstvách. */
  groups: number;
  /** Štvorice kanálov pamäte. */
  memoryGroups: number;
  middleLayers: number;
}

export interface UpscalerWeights {
  shape: UpscalerShape;
  layers: Layer[];
}

/** Všetky shadery siete v poradí, v akom sa spúšťajú. */
export interface UpscalerPasses {
  first: LayerPass[];
  middle: LayerPass[][];
  /** Oprava farieb pre každý z deviatich výstupných pixelov a jedno číslo, nakoľko je na mieste text. */
  fix: LayerPass[];
  memory: LayerPass[];
}

/** Koľko výstupných pixelov pripadá na dva vstupné. */
export const OUTPUT_PIXELS = 3;
export const SCALE = OUTPUT_PIXELS / 2;
/** Tri farby pre deväť pixelov a jeden kanál s textom, spolu 28 kanálov. */
export const FIX_GROUPS = 7;
/** Štyri pixely po troch farbách. */
const COLOR_GROUPS = 3;

export function parseUpscalerWeights(values: ArrayLike<number>, shape: UpscalerShape): UpscalerWeights {
  const { groups, memoryGroups, middleLayers } = shape;
  const layers = splitWeights(values, [
    { inputs: COLOR_GROUPS + memoryGroups, outputs: groups },
    ...range(middleLayers).map(() => ({ inputs: groups, outputs: groups })),
    { inputs: groups, outputs: FIX_GROUPS + 2 * memoryGroups },
  ]);
  return { shape, layers };
}

const readLayers = (texture: string, count: number, first = 0) =>
  range(count)
    .map((i) => `let v${first + i} = V(textureLoad(${texture}, q, ${i}, 0));`)
    .join(" ");

const READ_PIXELS = `let a = textureLoad(source, q * 2, 0).rgb; let b = textureLoad(source, q * 2 + vec2i(1, 0), 0).rgb;
    let c = textureLoad(source, q * 2 + vec2i(0, 1), 0).rgb; let d = textureLoad(source, q * 2 + vec2i(1, 1), 0).rgb;
    ${["r", "g", "b"].map((x, i) => `let v${i} = V(vec4f(a.${x}, b.${x}, c.${x}, d.${x}) - 0.5);`).join(" ")}`;

/** Prvá vrstva spojí novú snímku s pamäťou. */
function firstPasses({ shape: { groups, memoryGroups }, layers }: UpscalerWeights, target: ShaderTarget) {
  return chunks(range(groups)).map((sums) =>
    convolutionPass({
      layer: layers[0],
      inputs: COLOR_GROUPS + memoryGroups,
      sums,
      bindings: ["var source: texture_2d<f32>;", "var memory: texture_2d_array<f32>;"],
      read: `${READ_PIXELS}\n    ${readLayers("memory", memoryGroups, COLOR_GROUPS)}`,
      outputs: sums.map((index, i) => ({ index, value: `leaky(s${i})` })),
      sized: "memory",
      target,
    }),
  );
}

/** Stredné vrstvy k svojmu vstupu len pridávajú. Posledná k nemu pripočíta aj výstup prvej vrstvy. */
function middlePasses({ shape: { groups, middleLayers }, layers }: UpscalerWeights, index: number, target: ShaderTarget) {
  const isLast = index === middleLayers - 1;
  const input = (texture: string, group: number) => `V(textureLoad(${texture}, p, ${group}, 0))`;
  return chunks(range(groups)).map((sums) =>
    convolutionPass({
      layer: layers[1 + index],
      inputs: groups,
      sums,
      bindings: ["features", ...(isLast ? ["first"] : [])].map((name) => `var ${name}: texture_2d_array<f32>;`),
      read: readLayers("features", groups),
      outputs: sums.map((group, i) => ({
        index: group,
        value: `leaky(s${i}) + ${input("features", group)}${isLast ? ` + ${input("first", group)}` : ""}`,
      })),
      sized: "features",
      target,
    }),
  );
}

function fixPasses({ shape: { groups }, layers }: UpscalerWeights, target: ShaderTarget) {
  return chunks(range(FIX_GROUPS)).map((sums) =>
    convolutionPass({
      layer: layers[layers.length - 1],
      inputs: groups,
      sums,
      bindings: ["var features: texture_2d_array<f32>;"],
      read: readLayers("features", groups),
      outputs: sums.map((index, i) => ({ index, value: `s${i}` })),
      sized: "features",
      target,
    }),
  );
}

/** Nová pamäť je zmes starej a novej hodnoty, preto sa ani po hodinách nemôže rozísť. */
function memoryPasses({ shape: { groups, memoryGroups }, layers }: UpscalerWeights, target: ShaderTarget) {
  return chunks(range(memoryGroups), 2).map((part) =>
    convolutionPass({
      layer: layers[layers.length - 1],
      inputs: groups,
      sums: part.flatMap((group) => [FIX_GROUPS + group, FIX_GROUPS + memoryGroups + group]),
      bindings: ["features", "memory"].map((name) => `var ${name}: texture_2d_array<f32>;`),
      read: readLayers("features", groups),
      outputs: part.map((index, i) => ({ index, value: `renew(V(textureLoad(memory, p, ${index}, 0)), s${2 * i}, s${2 * i + 1})` })),
      sized: "features",
      target,
    }),
  );
}

export function upscalerPasses(weights: UpscalerWeights, target: ShaderTarget): UpscalerPasses {
  return {
    first: firstPasses(weights, target),
    middle: range(weights.shape.middleLayers).map((index) => middlePasses(weights, index, target)),
    fix: fixPasses(weights, target),
    memory: memoryPasses(weights, target),
  };
}
