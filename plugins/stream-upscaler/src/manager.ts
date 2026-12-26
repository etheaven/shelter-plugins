import { sameSize, type Size } from "./geometry.ts";
import { addDetailedNetwork } from "./benchmark.ts";
import { openGpu, type Gpu } from "./gpu.ts";
import { MotionNetwork } from "./interpolation/network.ts";
import motionWeights from "./interpolation/rife.bin";
import { parseUpscalerWeights } from "./shaders/cnn.ts";
import detailedWeights from "./shaders/upscaler-detailed.bin";
import lightWeights from "./shaders/upscaler-light.bin";
import { StreamOverlay, type FrameReport, type OverlayOptions } from "./overlay.ts";
import type { MountPanel } from "./panel.ts";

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

const decodeBase64 = (text: string) => Uint8Array.from(atob(text), (letter) => letter.charCodeAt(0)).buffer;

/** Počet štvoríc kanálov v súboroch s váhami. */
const LIGHT_GROUPS = 2;
const DETAILED_GROUPS = 4;

const loadUpscaler = (file: string, groups: number) =>
  parseUpscalerWeights(new Float16Array(decodeBase64(file)), groups);

/** Drží jedno GPU zariadenie a jedno prekrytie na každé sledované video. */
export class UpscaleManager {
  private readonly config: ManagerConfig;
  private readonly overlays = new Map<HTMLVideoElement, StreamOverlay>();
  private readonly waiting = new Set<HTMLVideoElement>();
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
    MotionNetwork.create(gpu, source, decodeBase64(motionWeights)).then((ready) => {
      if (this.network === created) created.ready = ready;
      else ready.dispose();
    }, this.config.onError);
    return null;
  }

  private release() {
    [...this.overlays.values()].forEach((overlay) => overlay.dispose());
    this.network?.ready?.dispose();
    this.network = null;
  }

  /** Po neúspechu alebo strate GPU sa pri ďalšom videu skúsi otvoriť znova. */
  private device(): Promise<Gpu> {
    this.gpu ??= openGpu(loadUpscaler(lightWeights, LIGHT_GROUPS)).then(
      (gpu) => {
        addDetailedNetwork(gpu, loadUpscaler(detailedWeights, DETAILED_GROUPS)).then((milliseconds) => {
          gpu.name += ` (${milliseconds.toFixed(1)} ms)`;
        }, this.config.onError);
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

  private recover() {
    if (this.stopped) return;
    const videos = [...this.overlays.keys()];
    this.gpu = null;
    this.release();
    videos.forEach((video) => this.attach(video));
  }
}
