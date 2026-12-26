import type { Size } from "./geometry.ts";
import type { LayerPass } from "./shaders/layer-pass.ts";
import { FIX_GROUPS, OUTPUT_PIXELS, upscalerPasses, type UpscalerShape, type UpscalerWeights } from "./shaders/upscaler.ts";

/** Jeden výpočtový krok a vrstvy textúry, ktoré zapíše. */
interface NetworkStep {
  pipeline: GPUComputePipeline;
  outputs: number[];
  weights: GPUBuffer | null;
}

/** Zväčšovacia sieť pripravená na GPU, spoločná pre všetky videá. */
export interface UpscalerNetwork {
  shape: UpscalerShape;
  first: NetworkStep[];
  middle: NetworkStep[][];
  fix: NetworkStep[];
  memory: NetworkStep[];
}

export interface ComputePass {
  pipeline: GPUComputePipeline;
  bindings: GPUBindGroup;
  /** Počet bodov, ktoré treba spočítať. */
  grid: Size;
}

/** Sieť napojená na jedno video. */
export interface NetworkRun {
  passes: ComputePass[];
  /** Oprava k bikubickému zväčšeniu, vstup pre `COMBINE`. */
  fixes: GPUTexture;
  output: Size;
  /** Po výpočte snímky odloží jej pamäť pre ďalšiu. */
  remember: (encoder: GPUCommandEncoder) => void;
}

export type CreateTexture = (size: Size, layers?: number) => GPUTexture;
export type Bind = (
  pipeline: GPURenderPipeline | GPUComputePipeline,
  resources: GPUBindingResource[],
) => GPUBindGroup;

function uploadUniform(device: GPUDevice, values: Float16Array | Float32Array): GPUBuffer {
  const usage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  const buffer = device.createBuffer({ size: values.byteLength, usage });
  device.queue.writeBuffer(buffer, 0, values as unknown as BufferSource);
  return buffer;
}

export async function buildNetwork(device: GPUDevice, vendor: string, weights: UpscalerWeights): Promise<UpscalerNetwork> {
  const halfPrecision = device.features.has("shader-f16");
  const step = async ({ code, outputs, uniform }: LayerPass): Promise<NetworkStep> => {
    const compute = { module: device.createShaderModule({ label: "upscaler", code }) };
    return {
      outputs,
      weights: uniform && uploadUniform(device, halfPrecision ? new Float16Array(uniform) : uniform),
      pipeline: await device.createComputePipelineAsync({ label: "upscaler", layout: "auto", compute }),
    };
  };
  const steps = (passes: LayerPass[]) => Promise.all(passes.map(step));
  const passes = upscalerPasses(weights, { halfPrecision, constantWeights: vendor !== "apple" });
  const [first, fix, memory, ...middle] = await Promise.all([passes.first, passes.fix, passes.memory, ...passes.middle].map(steps));
  return { shape: weights.shape, first, middle, fix, memory };
}

export function connectNetwork(
  { shape, first, middle, fix, memory }: UpscalerNetwork,
  frame: GPUTexture,
  texture: CreateTexture,
  bind: Bind,
): NetworkRun {
  const grid = { width: Math.max(1, Math.floor(frame.width / 2)), height: Math.max(1, Math.floor(frame.height / 2)) };
  const passes: ComputePass[] = [];
  const layered = (item: GPUTexture) => item.createView({ dimension: "2d-array" });
  const single = (item: GPUTexture, baseArrayLayer: number) =>
    item.createView({ dimension: "2d", baseArrayLayer, arrayLayerCount: 1 });
  const run = (steps: NetworkStep[], inputs: GPUTextureView[], result: GPUTexture) => {
    for (const { pipeline, outputs, weights } of steps) {
      const targets = outputs.map((output) => single(result, output));
      const extra = weights ? [{ buffer: weights }] : [];
      passes.push({ pipeline, bindings: bind(pipeline, [...inputs, ...targets, ...extra]), grid });
    }
    return result;
  };

  const known = texture(grid, shape.memoryGroups);
  const renewed = texture(grid, shape.memoryGroups);
  const start = run(first, [frame.createView(), layered(known)], texture(grid, shape.groups));
  const pair = [texture(grid, shape.groups), texture(grid, shape.groups)];
  const features = middle.reduce((input, steps, i) => {
    const isLast = i === middle.length - 1;
    return run(steps, [layered(input), ...(isLast ? [layered(start)] : [])], pair[i % 2]);
  }, start);
  const fixes = run(fix, [layered(features)], texture(grid, FIX_GROUPS));
  run(memory, [layered(features), layered(known)], renewed);

  return {
    passes,
    fixes,
    output: { width: grid.width * OUTPUT_PIXELS, height: grid.height * OUTPUT_PIXELS },
    remember: (encoder) =>
      encoder.copyTextureToTexture({ texture: renewed }, { texture: known }, [grid.width, grid.height, shape.memoryGroups]),
  };
}
