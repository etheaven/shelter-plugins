import { sameSize, type Size } from "./geometry.ts";
import { decodeBase64 } from "./base64.ts";
import { measureDetailedNetwork } from "./benchmark.ts";
import { keepsUp, openGpu, type Gpu } from "./gpu.ts";
import { MotionNetwork } from "./interpolation/network.ts";
import motionWeights from "./interpolation/rife.bin";
import { buildNetwork } from "./network.ts";
import { DETAILED_SHAPE, LIGHT_SHAPE } from "./network-shapes.ts";
import detailedWeights from "./shaders/upscaler-detailed.bin";
import lightWeights from "./shaders/upscaler-light.bin";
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

/** Stream na začiatku rýchlo mení rozlíšenie, sieť sa pripraví až pre ustálené. */
const STABLE_SOURCE_MS = 1500;
/** Kartu môže pri prvom meraní zaťažiť niečo iné, napríklad štart hry. Ak vyjde pomalá, pri streame sa zmeria znova. */
const RECHECK_MS = [20_000, 120_000];

const loadUpscaler = (file: string, shape: UpscalerShape) =>
  parseUpscalerWeights(new Float16Array(decodeBase64(file)), shape);

/** Drží jedno GPU zariadenie a jedno prekrytie na každé sledované video. */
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

  /** Bezpečné volať opakovane pre to isté video. */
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

  /** Či sa práve nič nespracúva. */
  get isIdle() {
    return this.overlays.size === 0 && this.waiting.size === 0;
  }

  flash() {
    this.overlays.forEach((overlay) => overlay.flash());
  }

  stop() {
    this.stopped = true;
    this.release();
    this.gpu?.then(({ device }) => device.destroy()).catch(() => {}); // chyba už bola ohlásená v attach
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

  /** Vráti pripravenú sieť, inak ju na pozadí začne pripravovať a zatiaľ vráti `null`. */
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

  /** Po neúspechu alebo strate GPU sa pri ďalšom videu skúsi otvoriť znova. */
  private device(): Promise<Gpu> {
    this.gpu ??= openGpu(loadUpscaler(lightWeights, LIGHT_SHAPE)).then(
      (gpu) => {
        this.addDetailedNetwork(gpu).catch((error) => {
          gpu.milliseconds = Infinity;
          this.report(error);
        });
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

  /** Podrobná sieť sa pripraví na pozadí, kým stream zväčšuje ľahká. */
  private async addDetailedNetwork(gpu: Gpu) {
    const weights = loadUpscaler(detailedWeights, DETAILED_SHAPE);
    gpu.networks.detailed = await buildNetwork(gpu.device, gpu.vendor, weights);
    await this.measure(gpu);
  }

  private measure(gpu: Gpu) {
    return this.preparations.add(async () => {
      if (this.stopped || (await this.gpu) !== gpu) return;
      gpu.milliseconds = await measureDetailedNetwork(gpu);
    });
  }

  private recheck(gpu: Gpu) {
    const isSlow = gpu.networks.detailed && gpu.milliseconds !== null && !keepsUp(gpu);
    if (isSlow && this.overlays.size > 0) this.measure(gpu).catch(this.report);
  }

  /** Vypnutie pluginu preruší rozrobené prípravy, to používateľa nezaujíma. */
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
