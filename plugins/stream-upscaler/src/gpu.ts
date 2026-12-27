import { buildNetwork, type UpscalerNetwork } from "./network.ts";
import { EASU, SHARPEN } from "./shaders/fsr.ts";
import { COMBINE, COPY_VIDEO, DOWNSCALE } from "./shaders/scale.ts";
import type { UpscalerWeights } from "./shaders/upscaler.ts";

export const WORK_FORMAT: GPUTextureFormat = "rgba16float";

export interface Programs {
  copyVideo: GPURenderPipeline;
  combine: GPURenderPipeline;
  downscale: GPURenderPipeline;
  easu: GPURenderPipeline;
  sharpen: GPURenderPipeline;
}

export interface Gpu {
  /** Vendor and architecture, for example "nvidia lovelace". */
  name: string;
  vendor: string;
  device: GPUDevice;
  canvasFormat: GPUTextureFormat;
  sampler: GPUSampler;
  programs: Programs;
  /** The light network is always there, the detailed one only once it is ready. */
  networks: { light: UpscalerNetwork; detailed: UpscalerNetwork | null };
  /** Milliseconds per frame with the detailed network. `null` until measured, infinity if it could not be prepared. */
  milliseconds: number | null;
}

/** At 30 frames per second this leaves half the time for the in-between frames and for Discord itself. */
const MAX_MILLISECONDS = 17;

/** Whether this card can run the detailed network in real time. */
export const keepsUp = ({ milliseconds }: Pick<Gpu, "milliseconds">) =>
  milliseconds !== null && milliseconds <= MAX_MILLISECONDS;

/** Half precision computes faster, timestamps are needed to measure the card. */
const USEFUL_FEATURES: GPUFeatureName[] = ["shader-f16", "timestamp-query"];

export class GpuUnavailableError extends Error {}

async function requestDevice(): Promise<Pick<Gpu, "device" | "name" | "vendor">> {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info?.isFallbackAdapter) throw new GpuUnavailableError("No WebGPU adapter is available");
  const requiredFeatures = USEFUL_FEATURES.filter((feature) => adapter.features.has(feature));
  const { vendor, architecture } = adapter.info;
  const device = await adapter.requestDevice({ label: "stream-upscaler", requiredFeatures });
  return { device, vendor, name: `${vendor} ${architecture}`.trim() };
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
    buildNetwork(device, vendor, lightWeights),
  ]);
  return {
    name,
    vendor,
    device,
    canvasFormat,
    sampler: device.createSampler({ magFilter: "linear", minFilter: "linear" }),
    programs,
    networks: { light, detailed: null },
    milliseconds: null,
  };
}
