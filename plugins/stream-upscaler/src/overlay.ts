import { describeReport } from "./describe.ts";
import { FrameRate } from "./frame-rate.ts";
import { Fullscreen } from "./fullscreen.ts";
import { planOutput, type Size } from "./geometry.ts";
import type { Gpu } from "./gpu.ts";
import type { MotionNetwork } from "./interpolation/network.ts";
import { SmoothPolicy, type SmoothMode } from "./interpolation/policy.ts";
import { SmoothStream } from "./interpolation/smooth-stream.ts";
import { StreamPanel, type MountPanel } from "./panel.ts";
import { UpscalePipeline, type FrameOptions } from "./pipeline.ts";
import { measureRefreshRate } from "./refresh-rate.ts";

export interface OverlayOptions extends FrameOptions {
  smooth: SmoothMode;
}

export interface FrameReport {
  /** Karta, na ktorej plugin počíta. */
  gpu: string;
  /** Čím plugin obraz upravuje. */
  method: string;
  source: Size;
  output: Size;
  sourceRate: number;
  shownRate: number;
  /** Snímky vynechané, lebo GPU nestíhala. */
  skipped: number;
  /** Medzisnímky sú vypnuté, lebo ich GPU nestíhala počítať. */
  overloaded: boolean;
  /** Ľavá polovica ukazuje pôvodný obraz. */
  compared: boolean;
}

interface OverlayConfig {
  video: HTMLVideoElement;
  gpu: Gpu;
  /** `null` znamená, že je upscaling vypnutý. */
  options: () => OverlayOptions | null;
  /** Sieť na medzisnímky pre daný rozmer, alebo `null`, kým sa pripravuje. */
  motionNetwork: (source: Size) => MotionNetwork | null;
  mountPanel: MountPanel;
  onReport: (report: FrameReport) => void;
  onError: (error: unknown) => void;
  onDetached: () => void;
}

const MAX_FRAMES_IN_FLIGHT = 2;
const DEFAULT_REFRESH_RATE = 60;
const DISABLED_TEXT = "Vypnuté, vidíš pôvodný stream";
const TOO_SMALL_TEXT = "Okno so streamom je príliš malé";
const COPIED_STYLES = ["objectFit", "objectPosition", "borderRadius", "transform", "transformOrigin", "zIndex"] as const;

/** Plátno položené presne na video. Pôvodné video ostáva pod ním nedotknuté. */
export class StreamOverlay {
  private readonly config: OverlayConfig;
  private readonly canvas: HTMLCanvasElement;
  private readonly context: GPUCanvasContext;
  private readonly pipeline: UpscalePipeline;
  private readonly view: Window & typeof globalThis;
  private readonly resizeObserver: ResizeObserver;
  private readonly panel: StreamPanel;
  private readonly fullscreen: Fullscreen;
  private readonly policy = new SmoothPolicy();
  private readonly arrivals = new FrameRate();
  private readonly presentations = new FrameRate();
  private smooth: { network: MotionNetwork; stream: SmoothStream } | null = null;
  private report: FrameReport | null = null;
  private refreshRate = DEFAULT_REFRESH_RATE;
  private videoRequest = 0;
  private displayRequest = 0;
  private inFlight = 0;
  private skipped = 0;
  private disposed = false;

  constructor(config: OverlayConfig) {
    this.config = config;
    const { video, gpu } = config;
    this.view = video.ownerDocument.defaultView!;
    this.canvas = video.ownerDocument.createElement("canvas");
    this.canvas.dataset.streamUpscaler = "";
    this.canvas.setAttribute("aria-hidden", "true");
    Object.assign(this.canvas.style, { position: "absolute", pointerEvents: "none", display: "none" });
    this.fullscreen = new Fullscreen(video);
    const toggleFullscreen = () => void this.fullscreen.toggle().catch(config.onError);
    this.panel = new StreamPanel(video, (host) => config.mountPanel(host, toggleFullscreen));
    this.panel.flash();
    this.context = this.canvas.getContext("webgpu")!;
    // Nie "opaque": pod úplne nepriehľadným plátnom Chromium video takmer prestane obnovovať
    // a snímky by chodili len raz za sekundu.
    this.context.configure({
      device: gpu.device,
      format: gpu.canvasFormat,
      alphaMode: "premultiplied",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
    });
    this.pipeline = new UpscalePipeline(gpu);
    // Po odobratí videa zo stránky sa jeho veľkosť zmení na nulu a observer sa ozve.
    this.resizeObserver = new this.view.ResizeObserver(() => {
      if (!video.isConnected) this.dispose();
    });
    this.resizeObserver.observe(video);
    measureRefreshRate(this.view).then((rate) => (this.refreshRate = rate));
    this.requestVideoFrame();
  }

  /** Na chvíľu ukáže na videu, čo plugin práve robí. */
  flash() {
    this.panel.flash();
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.config.video.cancelVideoFrameCallback(this.videoRequest);
    this.stopSmoothing();
    this.resizeObserver.disconnect();
    this.context.unconfigure();
    this.canvas.remove();
    this.fullscreen.dispose();
    this.panel.dispose();
    this.pipeline.dispose();
    this.config.onDetached();
  }

  private requestVideoFrame() {
    this.videoRequest = this.config.video.requestVideoFrameCallback((now) => {
      if (this.disposed) return;
      this.requestVideoFrame();
      try {
        this.handleVideoFrame(now);
      } catch (error) {
        this.hide(String(error));
        this.config.onError(error);
      }
    });
  }

  private handleVideoFrame(now: number) {
    const { video, options } = this.config;
    const sourceRate = this.arrivals.add(now);
    const active = options();
    const source = { width: video.videoWidth, height: video.videoHeight };
    if (!active) return this.hide(DISABLED_TEXT);
    const plan = this.plan(source);
    if (!plan) return this.hide(TOO_SMALL_TEXT);
    if (this.inFlight >= MAX_FRAMES_IN_FLIGHT) {
      this.skipped++;
      return;
    }

    const { output, enlarge } = plan;
    const settings: OverlayOptions = enlarge ? active : { ...active, mode: "fsr" };
    this.place(output);
    this.report = {
      gpu: this.config.gpu.name,
      method: enlarge ? this.pipeline.method(settings) : "len doostrenie",
      source,
      output,
      sourceRate,
      shownRate: this.report?.shownRate ?? 0,
      skipped: this.skipped,
      overloaded: active.smooth !== "off" && this.policy.isBlocked(now),
      compared: active.split > 0,
    };
    const smooth = this.updateSmoothing(settings, source, sourceRate, now);
    if (smooth) {
      smooth.stream.push(video, source, output, settings, now);
    } else {
      this.pipeline.render(video, source, this.context.getCurrentTexture(), settings);
      this.presented(now);
    }
    this.track();
  }

  /** Zapne alebo vypne medzisnímky podľa nastavenia, rýchlosti streamu a výkonu GPU. */
  private updateSmoothing(options: OverlayOptions, source: Size, sourceRate: number, now: number) {
    const { gpu } = this.config;
    const { smooth: mode } = options;
    const lighten = () => {
      const possible = options.mode === "ai" && options.detail === "auto" && gpu.detailedIsFast;
      if (possible) gpu.detailedIsFast = false;
      return possible;
    };
    const milliseconds = this.smooth?.stream.milliseconds ?? 0;
    const wanted = this.policy.decide({ mode, sourceRate, refreshRate: this.refreshRate, milliseconds, now, lighten });
    const network = wanted ? this.config.motionNetwork(source) : null;
    if (network && this.smooth?.network === network) return this.smooth;
    this.stopSmoothing();
    if (!network) return null;
    this.smooth = { network, stream: new SmoothStream(this.config.gpu, network, this.pipeline) };
    this.requestDisplayFrame();
    return this.smooth;
  }

  private stopSmoothing() {
    if (!this.smooth) return;
    this.view.cancelAnimationFrame(this.displayRequest);
    this.smooth.stream.dispose();
    this.smooth = null;
  }

  private requestDisplayFrame() {
    this.displayRequest = this.view.requestAnimationFrame((now) => {
      if (this.disposed || !this.smooth) return;
      this.requestDisplayFrame();
      const halfRefresh = 500 / this.refreshRate;
      if (this.smooth.stream.present(now + halfRefresh, () => this.context.getCurrentTexture())) this.presented(now);
    });
  }

  private presented(now: number) {
    this.canvas.style.display = "block";
    if (!this.report) return;
    this.report = { ...this.report, shownRate: this.presentations.add(now) };
    this.config.onReport(this.report);
    this.panel.update(describeReport(this.report));
  }

  private plan(source: Size) {
    const { video } = this.config;
    const box = video.getBoundingClientRect();
    const { objectFit } = this.view.getComputedStyle(video);
    return planOutput(source, box, this.view.devicePixelRatio, objectFit);
  }

  private hide(reason: string) {
    this.stopSmoothing();
    this.panel.update(reason);
    if (this.canvas.style.display === "none") return;
    this.canvas.style.display = "none";
    this.report = null;
  }

  /** Zosúladí polohu a vzhľad plátna s videom, aj keď ho Discord medzitým presunul. */
  private place({ width, height }: Size) {
    const { video } = this.config;
    if (this.canvas.previousElementSibling !== video) video.after(this.canvas);
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;

    const computed = this.view.getComputedStyle(video);
    const style: Record<string, string> = {
      left: `${video.offsetLeft}px`,
      top: `${video.offsetTop}px`,
      width: `${video.offsetWidth}px`,
      height: `${video.offsetHeight}px`,
    };
    for (const name of COPIED_STYLES) style[name] = computed[name];
    for (const [name, value] of Object.entries(style)) {
      const current = this.canvas.style as unknown as Record<string, string>;
      if (current[name] !== value) current[name] = value;
    }
  }

  private async track() {
    this.inFlight++;
    await this.config.gpu.device.queue.onSubmittedWorkDone();
    this.inFlight--;
  }
}
