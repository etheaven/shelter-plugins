import {
  FEATURE_LAYERS,
  firstLayerPasses,
  lastLayerPasses,
  middleLayerPasses,
  type LayerPass,
  type UpscalerWeights,
} from "./shaders/cnn.ts";
import { EASU, SHARPEN } from "./shaders/fsr.ts";
import { COMBINE, COPY_VIDEO, DOWNSCALE } from "./shaders/scale.ts";

export const WORK_FORMAT: GPUTextureFormat = "rgba16float";

/** Jeden krok vrstvy a štvorice kanálov, ktoré zapíše. */
export interface NetworkStep {
  pipeline: GPUComputePipeline;
  outputs: number[];
  weights: GPUBuffer | null;
}

/** Zväčšovacia sieť pripravená na GPU, vrstvy v poradí. */
export interface UpscalerNetwork {
  groups: number;
  layers: NetworkStep[][];
}

export interface Programs {
  copyVideo: GPURenderPipeline;
  combine: GPURenderPipeline;
  downscale: GPURenderPipeline;
  easu: GPURenderPipeline;
  sharpen: GPURenderPipeline;
}

export interface Gpu {
  /** Výrobca a architektúra, napríklad „nvidia lovelace“. */
  name: string;
  vendor: string;
  device: GPUDevice;
  canvasFormat: GPUTextureFormat;
  sampler: GPUSampler;
  programs: Programs;
  /** Ľahká sieť je vždy, podrobná až keď sa pripraví. */
  networks: { light: UpscalerNetwork; detailed: UpscalerNetwork | null };
  /** Či podrobná sieť na tejto karte stíha v reálnom čase. */
  detailedIsFast: boolean;
}

export class GpuUnavailableError extends Error {}

async function requestDevice(): Promise<Pick<Gpu, "device" | "name" | "vendor">> {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info?.isFallbackAdapter) throw new GpuUnavailableError("WebGPU adapter nie je dostupný");
  const requiredFeatures: GPUFeatureName[] = adapter.features.has("shader-f16") ? ["shader-f16"] : [];
  const { vendor, architecture } = adapter.info;
  const device = await adapter.requestDevice({ label: "stream-upscaler", requiredFeatures });
  return { device, vendor, name: `${vendor} ${architecture}`.trim() };
}

function uploadUniform(device: GPUDevice, values: Float16Array | Float32Array): GPUBuffer {
  const usage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  const buffer = device.createBuffer({ size: values.byteLength, usage });
  device.queue.writeBuffer(buffer, 0, values as unknown as BufferSource);
  return buffer;
}

export async function buildNetwork(
  { device, vendor }: Pick<Gpu, "device" | "vendor">,
  weights: UpscalerWeights,
): Promise<UpscalerNetwork> {
  const halfPrecision = device.features.has("shader-f16");
  const target = { halfPrecision, manyConstants: vendor !== "apple" };
  const step = async ({ code, outputs, uniform }: LayerPass): Promise<NetworkStep> => {
    const compute = { module: device.createShaderModule({ label: "upscaler", code }) };
    return {
      outputs,
      weights: uniform && uploadUniform(device, halfPrecision ? new Float16Array(uniform) : uniform),
      pipeline: await device.createComputePipelineAsync({ label: "upscaler", layout: "auto", compute }),
    };
  };
  const passes = [
    firstLayerPasses(weights, target),
    ...Array.from({ length: FEATURE_LAYERS - 1 }, (_, i) => middleLayerPasses(weights, i + 1, target)),
    lastLayerPasses(weights, target),
  ];
  return { groups: weights.groups, layers: await Promise.all(passes.map((layer) => Promise.all(layer.map(step)))) };
}

async function buildPrograms(device: GPUDevice, canvasFormat: GPUTextureFormat): Promise<Programs> {
  const render = (label: string, code: string, format = WORK_FORMAT) => {
    const module = device.createShaderModule({ label, code });
    return device.createRenderPipelineAsync({
      label,
      layout: "auto",
      vertex: { module },
      fragment: { module, targets: [{ format }] },
    });
  };
  const [copyVideo, combine, downscale, easu, sharpen] = await Promise.all([
    render("copy-video", COPY_VIDEO),
    render("combine", COMBINE),
    render("downscale", DOWNSCALE),
    render("easu", EASU),
    render("sharpen", SHARPEN, canvasFormat),
  ]);
  return { copyVideo, combine, downscale, easu, sharpen };
}

export async function openGpu(lightWeights: UpscalerWeights): Promise<Gpu> {
  const { device, name, vendor } = await requestDevice();
  const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  const [programs, light] = await Promise.all([
    buildPrograms(device, canvasFormat),
    buildNetwork({ device, vendor }, lightWeights),
  ]);
  return {
    name,
    vendor,
    device,
    canvasFormat,
    sampler: device.createSampler({ magFilter: "linear", minFilter: "linear" }),
    programs,
    networks: { light, detailed: null },
    detailedIsFast: false,
  };
}
