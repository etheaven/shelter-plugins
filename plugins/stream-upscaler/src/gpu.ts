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
    detailedIsFast: false,
  };
}
