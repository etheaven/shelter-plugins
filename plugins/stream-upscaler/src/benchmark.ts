import type { Gpu } from "./gpu.ts";
import { buildNetwork } from "./network.ts";
import { UpscalePipeline, type FrameOptions } from "./pipeline.ts";
import type { UpscalerWeights } from "./shaders/upscaler.ts";

/** Pri 30 snímkach za sekundu ostane polovica času na medzisnímky a na samotný Discord. */
const MAX_MILLISECONDS = 17;
const FRAMES = 12;
const MIN_ROUNDS = 3;
/** Karta sa z úsporného režimu prebúdza postupne, tak dlho jej treba dávať prácu. */
const WAKE_UP_MS = 800;
const SOURCE = { width: 1280, height: 720 };
const OUTPUT = { width: 1920, height: 1080 };
const OPTIONS: FrameOptions = { mode: "ai", detail: "high", sharpness: 0.5, split: 0, vivid: 0 };

/** Pripraví podrobnú sieť a zmeria, či ju táto karta stíha. Beží na pozadí, kým stream ide ľahkou. */
export async function addDetailedNetwork(gpu: Gpu, weights: UpscalerWeights): Promise<number> {
  gpu.networks.detailed = await buildNetwork(gpu.device, gpu.vendor, weights);
  const milliseconds = await measure(gpu);
  gpu.detailedIsFast = milliseconds <= MAX_MILLISECONDS;
  return milliseconds;
}

/** Čas najrýchlejšieho kola. Prvé bývajú aj niekoľkokrát pomalšie, lebo karta ešte nemá plný takt. */
export async function fastestRound(run: () => Promise<number>, now = () => performance.now()): Promise<number> {
  const started = now();
  let best = Infinity;
  for (let round = 0; round < MIN_ROUNDS || now() - started < WAKE_UP_MS; round++) best = Math.min(best, await run());
  return best;
}

async function measure(gpu: Gpu): Promise<number> {
  const { device, canvasFormat } = gpu;
  const target = device.createTexture({
    size: [OUTPUT.width, OUTPUT.height],
    format: canvasFormat,
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const image = new OffscreenCanvas(SOURCE.width, SOURCE.height);
  image.getContext("2d")!.fillRect(0, 0, SOURCE.width, SOURCE.height);
  const frame = new VideoFrame(image, { timestamp: 0 });
  const pipeline = new UpscalePipeline(gpu);
  const milliseconds = await fastestRound(async () => {
    const started = performance.now();
    for (let i = 0; i < FRAMES; i++) pipeline.render(frame, SOURCE, target, OPTIONS);
    await device.queue.onSubmittedWorkDone();
    return (performance.now() - started) / FRAMES;
  });
  frame.close();
  target.destroy();
  pipeline.dispose();
  return milliseconds;
}
