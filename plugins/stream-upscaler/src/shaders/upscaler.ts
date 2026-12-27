import { chunks, convolutionPass, range, splitWeights, type Layer, type LayerPass, type ShaderTarget } from "./layer-pass.ts";

/**
 * A network that draws 1920×1080 directly from 1280×720. It computes at half resolution: four input pixels are always
 * exactly nine output pixels, so text lands on the monitor's grid. It remembers previous frames and uses them
 * to piece together text that compression erases in places.
 */
export interface UpscalerShape {
  /** Channel groups in the middle layers. */
  groups: number;
  /** Channel groups of the memory. */
  memoryGroups: number;
  middleLayers: number;
}

export interface UpscalerWeights {
  shape: UpscalerShape;
  layers: Layer[];
}

/** All shaders of the network in the order they run. */
export interface UpscalerPasses {
  first: LayerPass[];
  middle: LayerPass[][];
  /** A colour correction for each of the nine output pixels and one number for how much text is in the spot. */
  fix: LayerPass[];
  memory: LayerPass[];
}

/** How many output pixels there are for two input pixels. */
export const OUTPUT_PIXELS = 3;
export const SCALE = OUTPUT_PIXELS / 2;
/** Three colours for nine pixels and one text channel, 28 channels in total. */
export const FIX_GROUPS = 7;
/** Four pixels of three colours. */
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

/** The first layer joins the new frame with the memory. */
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

/** Middle layers only add to their input. The last one also adds the output of the first layer. */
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

/** The new memory is a blend of the old and new value, so it cannot diverge even after hours. */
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
