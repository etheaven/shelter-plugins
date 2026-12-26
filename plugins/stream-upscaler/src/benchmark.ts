import { buildNetwork, type Gpu } from "./gpu.ts";
import { UpscalePipeline, type FrameOptions } from "./pipeline.ts";
import type { UpscalerWeights } from "./shaders/cnn.ts";

/** Pri 30 snímkach za sekundu musí ostať väčšina času na medzisnímky a na samotný Discord. */
const MAX_MILLISECONDS = 11;
const FRAMES = 12;
const SOURCE = { width: 1280, height: 720 };
const OUTPUT = { width: 1920, height: 1080 };
const OPTIONS: FrameOptions = { mode: "ai", detail: "high", sharpness: 0.5, split: 0, vivid: 0 };

/** Pripraví podrobnú sieť a zmeria, či ju táto karta stíha. Beží na pozadí, kým stream ide ľahkou. */
export async function addDetailedNetwork(gpu: Gpu, weights: UpscalerWeights): Promise<number> {
  gpu.networks.detailed = await buildNetwork(gpu, weights);
  const milliseconds = await measure(gpu);
  gpu.detailedIsFast = milliseconds <= MAX_MILLISECONDS;
  return milliseconds;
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
  const run = async (count: number) => {
    const started = performance.now();
    for (let i = 0; i < count; i++) pipeline.render(frame, SOURCE, target, OPTIONS);
    await device.queue.onSubmittedWorkDone();
    return (performance.now() - started) / count;
  };
  // Prvé snímky len zobudia kartu z úsporného režimu.
  await run(FRAMES);
  await run(FRAMES);
  const milliseconds = await run(FRAMES);
  frame.close();
  target.destroy();
  pipeline.dispose();
  return milliseconds;
}
