import { sameSize, type Size } from "./geometry.ts";
import { decodeBase64 } from "./base64.ts";
import { measureNetwork } from "./benchmark.ts";
import { keepsUp, openGpu, preparationOrder, type BetterNetwork, type Gpu } from "./gpu.ts";
import { MotionNetwork } from "./interpolation/network.ts";
import motionWeights from "./interpolation/rife.bin";
import { buildNetwork } from "./network.ts";
import { DETAILED_SHAPE, LIGHT_SHAPE, MEDIUM_SHAPE } from "./network-shapes.ts";
import detailedWeights from "./shaders/upscaler-detailed.bin";
import lightWeights from "./shaders/upscaler-light.bin";
import mediumWeights from "./shaders/upscaler-medium.bin";
import { parseUpscalerWeights, type UpscalerShape } from "./shaders/upscaler.ts";
import { StreamOverlay, type FrameReport, type OverlayOptions } from "./overlay.ts";
import type { MountPanel } from "./panel.ts";
import { Sequence } from "./workload.ts";

interface ManagerConfig {
  options: () => OverlayOptions | null;
  mountPanel: MountPanel;
  onReport: (report: FrameReport) => void;
  onError: (error: unknown) => void;
}

interface CachedNetwork {
  source: Size;
  ready: MotionNetwork | null;
}

/** A stream changes resolution quickly at the start, the network is prepared only once it settles. */
const STABLE_SOURCE_MS = 1500;
/** Something else, such as a game starting, may load the card during the first measurement. A slow result is measured again during a stream. */
const RECHECK_MS = [20_000, 120_000];

const NETWORK_FILES: Record<BetterNetwork, { weights: string; shape: UpscalerShape }> = {
  medium: { weights: mediumWeights, shape: MEDIUM_SHAPE },
  detailed: { weights: detailedWeights, shape: DETAILED_SHAPE },
};

const loadUpscaler = (file: string, shape: UpscalerShape) =>
  parseUpscalerWeights(new Float16Array(decodeBase64(file)), shape);

/** Holds one GPU device and one overlay for every video being watched. */
export class UpscaleManager {
  private readonly config: ManagerConfig;
  private readonly overlays = new Map<HTMLVideoElement, StreamOverlay>();
  private readonly waiting = new Set<HTMLVideoElement>();
  private readonly preparations = new Sequence();
  private gpu: Promise<Gpu> | null = null;
  private network: CachedNetwork | null = null;
  private candidate: { source: Size; since: number } | null = null;
  private stopped = false;

  constructor(config: ManagerConfig) {
    this.config = config;
  }

  /** Safe to call repeatedly for the same video. */
  async attach(video: HTMLVideoElement) {
    if (this.stopped || this.overlays.has(video) || this.waiting.has(video)) return;
    this.waiting.add(video);
    try {
      const gpu = await this.device();
      if (this.stopped || !video.isConnected) return;
      this.overlays.set(video, this.createOverlay(video, gpu));
      for (const delay of RECHECK_MS) setTimeout(() => this.recheck(gpu), delay);
    } catch (error) {
      this.config.onError(error);
    } finally {
      this.waiting.delete(video);
    }
  }

  /** Whether nothing is being processed right now. */
  get isIdle() {
    return this.overlays.size === 0 && this.waiting.size === 0;
  }

  flash() {
    this.overlays.forEach((overlay) => overlay.flash());
  }

  stop() {
    this.stopped = true;
    this.release();
    this.gpu?.then(({ device }) => device.destroy()).catch(() => {}); // the error was already reported in attach
    this.gpu = null;
  }

  private createOverlay(video: HTMLVideoElement, gpu: Gpu) {
    return new StreamOverlay({
      video,
      gpu,
      options: this.config.options,
      motionNetwork: (source) => this.motionNetwork(gpu, source),
      mountPanel: this.config.mountPanel,
      onReport: this.config.onReport,
      onError: this.config.onError,
      onDetached: () => this.overlays.delete(video),
    });
  }

  /** Returns the network if it is ready, otherwise starts preparing it in the background and returns `null` for now. */
  private motionNetwork(gpu: Gpu, source: Size): MotionNetwork | null {
    if (this.network && sameSize(this.network.source, source)) return this.network.ready;
    const now = performance.now();
    if (!this.candidate || !sameSize(this.candidate.source, source)) this.candidate = { source, since: now };
    if (now - this.candidate.since < STABLE_SOURCE_MS) return null;

    this.network?.ready?.dispose();
    const created: CachedNetwork = { source, ready: null };
    this.network = created;
    this.preparations.add(() => this.addMotionNetwork(gpu, created)).catch(this.report);
    return null;
  }

  private async addMotionNetwork(gpu: Gpu, target: CachedNetwork) {
    if (this.network !== target) return;
    const ready = await MotionNetwork.create(gpu, target.source, decodeBase64(motionWeights));
    if (this.network === target) target.ready = ready;
    else ready.dispose();
  }

  private release() {
    [...this.overlays.values()].forEach((overlay) => overlay.dispose());
    this.network?.ready?.dispose();
    this.network = null;
  }

  /** After a failure or a lost GPU, the next video tries to open it again. */
  private device(): Promise<Gpu> {
    this.gpu ??= openGpu(loadUpscaler(lightWeights, LIGHT_SHAPE)).then(
      (gpu) => {
        this.addBetterNetworks(gpu);
        gpu.device.lost.then(() => this.recover());
        return gpu;
      },
      (error) => {
        this.gpu = null;
        throw error;
      },
    );
    return this.gpu;
  }

  /** Better networks are prepared in the background while the light one upscales the stream. */
  private async addBetterNetworks(gpu: Gpu) {
    for (const name of preparationOrder(gpu.vendor)) {
      if (keepsUp(gpu.milliseconds.detailed) || !(await this.isCurrent(gpu))) return;
      gpu.preparing = name;
      await this.addNetwork(gpu, name);
      gpu.preparing = null;
    }
  }

  /** Not once the plugin is turned off or the GPU was lost and opened again. */
  private async isCurrent(gpu: Gpu) {
    const current = await this.gpu?.catch(() => null);
    return !this.stopped && current === gpu;
  }

  private async addNetwork(gpu: Gpu, name: BetterNetwork) {
    const { weights, shape } = NETWORK_FILES[name];
    try {
      gpu.networks[name] = await buildNetwork(gpu.device, gpu.vendor, loadUpscaler(weights, shape));
      await this.measure(gpu, name);
    } catch (error) {
      gpu.milliseconds[name] = Infinity;
      this.report(error);
    }
  }

  private measure(gpu: Gpu, name: BetterNetwork) {
    return this.preparations.add(async () => {
      const network = gpu.networks[name];
      if (network && (await this.isCurrent(gpu))) gpu.milliseconds[name] = await measureNetwork(gpu, network);
    });
  }

  private recheck(gpu: Gpu) {
    if (this.overlays.size === 0) return;
    for (const name of preparationOrder(gpu.vendor)) {
      const milliseconds = gpu.milliseconds[name];
      if (milliseconds !== null && !keepsUp(milliseconds)) this.measure(gpu, name).catch(this.report);
    }
  }

  /** Turning the plugin off interrupts unfinished preparation, the user does not care about that. */
  private readonly report = (error: unknown) => {
    if (!this.stopped) this.config.onError(error);
  };

  private recover() {
    if (this.stopped) return;
    const videos = [...this.overlays.keys()];
    this.gpu = null;
    this.release();
    videos.forEach((video) => this.attach(video));
  }
}
