import { compileCompute } from "./compile.ts";
import type { Size } from "./geometry.ts";
import { networkProgram, type NetworkProgram, type NetworkStep } from "./shaders/upscaler.ts";
import { FIX_GROUPS, OUTPUT_PIXELS, type NetworkWeights } from "./shaders/weights.ts";

/** The upscaling network ready on the GPU, shared by all videos. */
export interface UpscalerNetwork {
  program: NetworkProgram;
  memoryGroups: number;
  first: GPUComputePipeline;
  middle: GPUComputePipeline[];
  last: GPUComputePipeline;
}

export interface ComputePass {
  pipeline: GPUComputePipeline;
  bindings: GPUBindGroup;
}

/** The network connected to one video. */
export interface NetworkRun {
  /** Number of points to compute. */
  grid: Size;
  /** Passes for even and odd frames. Two memories take turns: one is read while the other is written. */
  turns: ComputePass[][];
  /** The correction to bicubic upscaling, an input for `COMBINE`. */
  fixes: GPUTexture;
  output: Size;
}

export type CreateTexture = (size: Size, layers?: number) => GPUTexture;
export type Bind = (pipeline: GPURenderPipeline | GPUComputePipeline, resources: GPUBindingResource[]) => GPUBindGroup;

export async function buildNetwork(device: GPUDevice, vendor: string, weights: NetworkWeights): Promise<UpscalerNetwork> {
  // Apple chips are faster with half precision, NVIDIA cards without it (measured on an M4 Pro and an RTX 4090).
  const halfPrecision = vendor === "apple" && device.features.has("shader-f16");
  const program = networkProgram(weights, halfPrecision);
  const compile = ({ code }: NetworkStep) => compileCompute(device, "upscaler", code);
  const [first, last, ...middle] = await Promise.all([program.first, program.last, ...program.middle].map(compile));
  return { program, memoryGroups: weights.shape.memoryGroups, first, middle, last };
}

interface SharedTexture {
  layers: number;
  /** Numbers of the steps that write into it, one after another. */
  owners: number[];
}

/**
 * Decides which steps write into the same texture. A texture is free again after the last step that reads it,
 * without this the network would take up to three times as much memory.
 */
export function shareTextures(steps: Pick<NetworkStep, "reads" | "layers">[]): SharedTexture[] {
  const lastRead = steps.map((_, i) => steps.reduce((last, { reads }, reader) => (reads.includes(i) ? reader : last), i));
  const textures: SharedTexture[] = [];
  steps.slice(0, -1).forEach(({ layers }, i) => {
    const free = textures.find((texture) => texture.layers === layers && texture.owners.every((owner) => lastRead[owner] < i));
    if (free) free.owners.push(i);
    else textures.push({ layers, owners: [i] });
  });
  return textures;
}

const LAYERED: GPUTextureViewDescriptor = { dimension: "2d-array" };

export function connectNetwork(network: UpscalerNetwork, frame: GPUTexture, texture: CreateTexture, bind: Bind): NetworkRun {
  const { program, memoryGroups } = network;
  const grid = { width: Math.max(1, Math.floor(frame.width / 2)), height: Math.max(1, Math.floor(frame.height / 2)) };
  const view = (layers: number) => texture(grid, layers).createView(LAYERED);
  const memories = [view(memoryGroups), view(memoryGroups)];
  const results: GPUTextureView[] = [];
  for (const { layers, owners } of shareTextures([program.first, ...program.middle, program.last])) {
    const shared = view(layers);
    for (const step of owners) results[step] = shared;
  }
  const fixes = texture(grid, FIX_GROUPS);
  const pass = (pipeline: GPUComputePipeline, resources: GPUTextureView[]) => ({ pipeline, bindings: bind(pipeline, resources) });
  const inputs = ({ reads }: NetworkStep) => reads.map((step) => results[step]);

  const middle = program.middle.map((step, i) => pass(network.middle[i], [...inputs(step), results[i + 1]]));
  const turns = [memories, [...memories].reverse()].map(([known, renewed]) => [
    pass(network.first, [frame.createView(), known, results[0]]),
    ...middle,
    pass(network.last, [...inputs(program.last), known, fixes.createView(LAYERED), renewed]),
  ]);
  return { grid, turns, fixes, output: { width: grid.width * OUTPUT_PIXELS, height: grid.height * OUTPUT_PIXELS } };
}
