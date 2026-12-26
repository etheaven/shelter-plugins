import { sameSize, type Size } from "../geometry.ts";
import { WORK_FORMAT, type Gpu } from "../gpu.ts";
import type { FrameOptions, UpscalePipeline } from "../pipeline.ts";
import type { EncodedFrame, MotionNetwork } from "./network.ts";
import { Pacer } from "./pacer.ts";

interface Slot extends EncodedFrame {
  /** Zväčšená a doostrená snímka. */
  output: GPUTexture;
}

/** Tri snímky: zobrazovaná, predošlá a práve počítaná sa nesmú prepisovať. */
const FRAME_SLOTS = 3;
const BETWEEN_SLOTS = 2;
const FIRST_LATENCY_MS = 12;
const LATENCY_SMOOTHING = 0.1;

/** Zväčšuje snímky, dopočítava medzi ne ďalšie a vydáva ich na plátno v pravidelných časoch. */
export class SmoothStream {
  readonly pacer = new Pacer();
  private readonly gpu: Gpu;
  private readonly network: MotionNetwork;
  private readonly pipeline: UpscalePipeline;
  private slots: Slot[] = [];
  private betweens: GPUTexture[] = [];
  private source: Size = { width: 0, height: 0 };
  private output: Size = { width: 0, height: 0 };
  private split = 0;
  private latency = FIRST_LATENCY_MS;

  constructor(gpu: Gpu, network: MotionNetwork, pipeline: UpscalePipeline) {
    this.gpu = gpu;
    this.network = network;
    this.pipeline = pipeline;
  }

  /** Ako dlho trvá GPU spracovať snímku vrátane medzisnímky. */
  get milliseconds() {
    return this.latency;
  }

  push(video: HTMLVideoElement, source: Size, output: Size, options: FrameOptions, now: number) {
    const { device } = this.gpu;
    this.resize(source, output);
    if (this.split !== options.split) {
      this.split = options.split;
      this.network.configure(options.split);
    }
    const { frame, between } = this.pacer.push(now, this.latency, true);
    const current = this.slots[frame % FRAME_SLOTS];
    this.pipeline.render(video, source, current.output, options, current.image);

    const encoder = device.createCommandEncoder({ label: "smooth-stream" });
    this.network.encode(encoder, current);
    if (between) {
      const previous = this.slots[(frame - 1) % FRAME_SLOTS];
      this.network.estimate(encoder, previous, current);
      this.network.blend(encoder, previous.output, current.output, this.betweens[frame % BETWEEN_SLOTS]);
    }
    device.queue.submit([encoder.finish()]);
    this.measure();
  }

  /** Skopíruje na plátno záber, ktorému práve prišiel čas. Vráti, či sa niečo zmenilo. */
  present(now: number, target: () => GPUTexture): boolean {
    const shot = this.pacer.take(now);
    if (!shot) return false;
    const texture =
      shot.kind === "between" ? this.betweens[shot.frame % BETWEEN_SLOTS] : this.slots[shot.frame % FRAME_SLOTS].output;
    const encoder = this.gpu.device.createCommandEncoder({ label: "present" });
    encoder.copyTextureToTexture({ texture }, { texture: target() }, [this.output.width, this.output.height]);
    this.gpu.device.queue.submit([encoder.finish()]);
    return true;
  }

  dispose() {
    this.release();
  }

  private async measure() {
    const started = performance.now();
    await this.gpu.device.queue.onSubmittedWorkDone();
    this.latency += (performance.now() - started - this.latency) * LATENCY_SMOOTHING;
  }

  private resize(source: Size, output: Size) {
    if (sameSize(source, this.source) && sameSize(output, this.output)) return;
    this.release();
    this.source = source;
    this.output = output;
    this.slots = Array.from({ length: FRAME_SLOTS }, () => ({
      image: this.texture(source, WORK_FORMAT, GPUTextureUsage.COPY_DST),
      features: this.network.createFeatures(),
      output: this.outputTexture(),
    }));
    this.betweens = Array.from({ length: BETWEEN_SLOTS }, () => this.outputTexture());
  }

  private release() {
    this.slots.forEach(({ image, features, output }) => [image, features, output].forEach((item) => item.destroy()));
    this.betweens.forEach((texture) => texture.destroy());
    this.slots = [];
    this.betweens = [];
    this.pacer.reset();
  }

  private outputTexture() {
    return this.texture(this.output, this.gpu.canvasFormat, GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
  }

  private texture({ width, height }: Size, format: GPUTextureFormat, usage: GPUTextureUsageFlags) {
    return this.gpu.device.createTexture({
      size: [width, height],
      format,
      usage: usage | GPUTextureUsage.TEXTURE_BINDING,
    });
  }
}
