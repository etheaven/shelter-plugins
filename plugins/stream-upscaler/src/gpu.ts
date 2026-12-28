import type { Size } from "./geometry.ts";
import type { UpscalerNetwork } from "./network.ts";
import { EASU, SHARPEN, SURROUNDINGS } from "./shaders/fsr.ts";
import { COMBINE, COPY_VIDEO, DOWNSCALE } from "./shaders/scale.ts";

export const WORK_FORMAT: GPUTextureFormat = "rgba16float";

export interface Programs {
  copyVideo: GPURenderPipeline;
  combine: GPURenderPipeline;
  downscale: GPURenderPipeline;
  easu: GPURenderPipeline;
  surroundings: GPURenderPipeline;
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
  /** The upscaling network, `null` until it is compiled. FSR takes over in the meantime. */
  network: UpscalerNetwork | null;
  /** Time of one 720p frame with the network. `null` until measured, infinity if the network could not be prepared. */
  milliseconds: number | null;
}

/** The frame on which the network is measured. */
export const MEASURED_FRAME: Size = { width: 1280, height: 720 };
/** Half the time between frames at 30 per second. The rest is for the in-between frames and for Discord itself. */
const MAX_MILLISECONDS = 17;
/** Streams with more frames get no in-between ones, so the network may take a larger share of the time. */
const MAX_MILLISECONDS_FAST = 12;
const FAST_RATE = 45;

/** Whether a card with this time per 720p frame can run the network in real time on a stream like this. */
export function keepsUp(milliseconds: number | null, { width, height }: Size = MEASURED_FRAME, rate = 30): boolean {
  if (milliseconds === null) return false;
  const share = (width * height) / (MEASURED_FRAME.width * MEASURED_FRAME.height);
  return milliseconds * share <= (rate > FAST_RATE ? MAX_MILLISECONDS_FAST : MAX_MILLISECONDS);
}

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
  const [copyVideo, combine, downscale, easu, surroundings, sharpen] = await Promise.all([
    render("copy-video", COPY_VIDEO),
    render("combine", COMBINE),
    render("downscale", DOWNSCALE),
    render("easu", EASU),
    render("surroundings", SURROUNDINGS),
    render("sharpen", SHARPEN, canvasFormat),
  ]);
  return { copyVideo, combine, downscale, easu, surroundings, sharpen };
}

export async function openGpu(): Promise<Gpu> {
  const { device, name, vendor } = await requestDevice();
  const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  const programs = await buildPrograms(device, canvasFormat);
  return {
    name,
    vendor,
    device,
    canvasFormat,
    sampler: device.createSampler({ magFilter: "linear", minFilter: "linear" }),
    programs,
    network: null,
    milliseconds: null,
  };
}
