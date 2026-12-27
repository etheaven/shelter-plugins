import type { Gpu } from "./gpu.ts";
import { UpscalePipeline, type FrameOptions } from "./pipeline.ts";

const MIN_ROUNDS = 3;
/** Karta sa z úsporného režimu prebúdza postupne, tak dlho jej treba dávať prácu. */
const WAKE_UP_MS = 800;
const SOURCE = { width: 1280, height: 720 };
const OUTPUT = { width: 1920, height: 1080 };
const OPTIONS: FrameOptions = { mode: "ai", detail: "high", sharpness: 0.5, split: 0, vivid: 0 };
/** Začiatok a koniec v nanosekundách. */
const TIMES_BYTES = 16;

/** Vykreslí skúšobnú snímku. Do `times` karta zapíše jej začiatok a koniec. */
type Render = (times?: GPUQuerySet) => void;

/** Čas najrýchlejšieho kola. Prvé bývajú aj niekoľkokrát pomalšie, lebo karta ešte nemá plný takt. */
export async function fastestRound(run: () => Promise<number>, now = () => performance.now()): Promise<number> {
  const started = now();
  let best = Infinity;
  for (let round = 0; round < MIN_ROUNDS || now() - started < WAKE_UP_MS; round++) best = Math.min(best, await run());
  return best;
}

/** Hodiny na karte. Práca, ktorú popri skúške robí sledovaný stream, sa do nich neráta. */
async function measureOnGpu(device: GPUDevice, render: Render): Promise<number> {
  const times = device.createQuerySet({ type: "timestamp", count: 2 });
  const resolved = device.createBuffer({ size: TIMES_BYTES, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const readable = device.createBuffer({ size: TIMES_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const milliseconds = await fastestRound(async () => {
    render(times);
    const encoder = device.createCommandEncoder();
    encoder.resolveQuerySet(times, 0, 2, resolved, 0);
    encoder.copyBufferToBuffer(resolved, 0, readable, 0, TIMES_BYTES);
    device.queue.submit([encoder.finish()]);
    await readable.mapAsync(GPUMapMode.READ);
    const [started, finished] = new BigUint64Array(readable.getMappedRange().slice(0));
    readable.unmap();
    return finished > started ? Number(finished - started) / 1e6 : Infinity;
  });
  for (const item of [times, resolved, readable]) item.destroy();
  return milliseconds;
}

/** Na karte bez vlastných hodín ostáva čakať, kým je snímka hotová. */
const measureByWaiting = (device: GPUDevice, render: Render) =>
  fastestRound(async () => {
    const started = performance.now();
    render();
    await device.queue.onSubmittedWorkDone();
    return performance.now() - started;
  });

/** Zmeria, koľko milisekúnd trvá karte jedna snímka podrobnou sieťou. Sieť už musí byť pripravená. */
export async function measureDetailedNetwork(gpu: Gpu): Promise<number> {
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
  const render: Render = (times) => pipeline.render(frame, SOURCE, target, OPTIONS, undefined, times);
  const onGpu = device.features.has("timestamp-query") ? await measureOnGpu(device, render) : Infinity;
  const milliseconds = Number.isFinite(onGpu) ? onGpu : await measureByWaiting(device, render);
  frame.close();
  target.destroy();
  pipeline.dispose();
  return milliseconds;
}
