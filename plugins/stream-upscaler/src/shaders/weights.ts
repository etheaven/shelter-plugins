export const range = (count: number) => Array.from({ length: count }, (_, i) => i);

/** Points of a 3×3 kernel in the order their weights are stored. */
export const TAPS = [-1, 0, 1].flatMap((y) => [-1, 0, 1].map((x) => [x, y] as const));

/**
 * A network that draws 1920×1080 directly from 1280×720. It computes at half resolution: four input pixels are always
 * exactly nine output pixels, so text lands on the monitor's grid. It remembers previous frames and uses them
 * to piece together text that compression erases in places.
 */
export interface NetworkShape {
  /** Channel groups in the middle layers. Channels go in groups of four, each is one texture layer. */
  groups: number;
  /** Channel groups of the memory. */
  memoryGroups: number;
  middleLayers: number;
}

/** A 3×3 convolution. */
export interface Layer {
  /** 4×4 matrices by columns in the order [output group][input group][kernel point]. Most values are zero. */
  kernels: Float32Array;
  bias: Float32Array;
}

export interface NetworkWeights {
  shape: NetworkShape;
  /** The first layer, the middle ones and the last one. */
  layers: Layer[];
}

/** How many output pixels there are for two input pixels. */
export const OUTPUT_PIXELS = 3;
/** Three colours for nine pixels and one text channel, 28 channels in total. */
export const FIX_GROUPS = 7;
/** Four pixels of three colours. */
export const COLOR_GROUPS = 3;

/** Input and output channel groups of all layers. The memory comes out twice, as new values and how much to use them. */
export function layerGroups({ groups, memoryGroups, middleLayers }: NetworkShape): [number, number][] {
  return [
    [COLOR_GROUPS + memoryGroups, groups],
    ...range(middleLayers).map((): [number, number] => [groups, groups]),
    [groups, FIX_GROUPS + 2 * memoryGroups],
  ];
}

const MATRIX_SIZE = 16;

/**
 * The file starts with the shape of the network. Every layer then has one bit per weight that says whether it is non-zero,
 * padded to 16 bits, followed by the non-zero weights and the biases in half precision.
 */
export function parseWeights(file: ArrayBuffer): NetworkWeights {
  let offset = 0;
  const take = (bytes: number) => {
    if (offset + bytes > file.byteLength) throw new Error("The upscaling network file is too short");
    const part = file.slice(offset, offset + bytes);
    offset += bytes;
    return part;
  };
  const halves = (count: number) => new Float16Array(take(count * 2));
  const [groups, memoryGroups, middleLayers] = new Uint16Array(take(6));
  const shape = { groups, memoryGroups, middleLayers };
  const layers = layerGroups(shape).map(([inputs, outputs]) => {
    const count = inputs * outputs * TAPS.length * MATRIX_SIZE;
    const mask = new Uint16Array(take(Math.ceil(count / 16) * 2));
    const isUsed = (i: number) => ((mask[i >> 4] >> (i & 15)) & 1) === 1;
    const used = range(count).filter(isUsed);
    const values = halves(used.length);
    const kernels = new Float32Array(count);
    used.forEach((position, i) => (kernels[position] = values[i]));
    return { kernels, bias: Float32Array.from(halves(outputs * 4)) };
  });
  if (offset !== file.byteLength) throw new Error("The upscaling network file is too long");
  return { shape, layers };
}
