import { describeGpu, describeReport } from "./describe.ts";
import { FrameRate } from "./frame-rate.ts";
import { Fullscreen } from "./fullscreen.ts";
import { centeredCorner, planOutput, type Size } from "./geometry.ts";
import { keepsUp, type Gpu } from "./gpu.ts";
import type { MotionNetwork } from "./interpolation/network.ts";
import { NetworkPolicy, SmoothPolicy, type SmoothMode } from "./interpolation/policy.ts";
import { SmoothStream } from "./interpolation/smooth-stream.ts";
import { StreamPanel, type MountPanel } from "./panel.ts";
import { methodName, UpscalePipeline, type FrameOptions } from "./pipeline.ts";
import { measureRefreshRate } from "./refresh-rate.ts";

export interface OverlayOptions extends FrameOptions {
  smooth: SmoothMode;
}

export interface FrameReport {
  /** The card the plugin computes on. */
  gpu: string;
  /** What the plugin is processing the picture with. */
  method: string;
  source: Size;
  output: Size;
  sourceRate: number;
  shownRate: number;
  /** Frames skipped because the GPU could not keep up. */
  skipped: number;
  /** Frame interpolation is off because the GPU could not keep up with it. */
  overloaded: boolean;
  /** The left half shows the original picture. */
  compared: boolean;
}

interface OverlayConfig {
  video: HTMLVideoElement;
  gpu: Gpu;
  /** `null` means that upscaling is off. */
  options: () => OverlayOptions | null;
  /** The frame interpolation network for the given size, or `null` while it is being prepared. */
  motionNetwork: (source: Size) => MotionNetwork | null;
  mountPanel: MountPanel;
  onReport: (report: FrameReport) => void;
  onError: (error: unknown) => void;
  onDetached: () => void;
}

const MAX_FRAMES_IN_FLIGHT = 2;
const DEFAULT_REFRESH_RATE = 60;
const DISABLED_TEXT = "Off, this is the original stream";
const TOO_SMALL_TEXT = "The stream window is too small";
const COPIED_STYLES = ["objectFit", "objectPosition", "borderRadius", "transform", "transformOrigin", "zIndex"] as const;
/** How many pixels the canvas may be off the display grid. */
const ALIGN_TOLERANCE = 0.01;
/** The browser shortens longer numbers, so comparing with the old value would never match. */
const px = (value: number) => `${Number(value.toFixed(3))}px`;

/** A canvas placed exactly over the video. The original video stays untouched underneath. */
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
  private readonly networkPolicy = new NetworkPolicy();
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
    // Not "opaque": under a fully opaque canvas Chromium almost stops updating the video
    // and frames would arrive only once a second.
    this.context.configure({
      device: gpu.device,
      format: gpu.canvasFormat,
      alphaMode: "premultiplied",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
    });
    this.pipeline = new UpscalePipeline(gpu);
    // When the video is removed from the page its size becomes zero and the observer fires.
    this.resizeObserver = new this.view.ResizeObserver(() => {
      if (!video.isConnected) this.dispose();
    });
    this.resizeObserver.observe(video);
    measureRefreshRate(this.view).then((rate) => (this.refreshRate = rate));
    this.requestVideoFrame();
  }

  /** Briefly shows on the video what the plugin is doing. */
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
    const { output, enlarge } = plan;
    const settings = this.adjust(active, enlarge, source, sourceRate, now);
    const skip = this.inFlight >= MAX_FRAMES_IN_FLIGHT;
    if (!this.smooth && settings.mode === "ai") this.networkPolicy.record(skip, now);
    if (skip) {
      this.skipped++;
      return;
    }

    this.place(output);
    this.report = {
      gpu: describeGpu(this.config.gpu),
      method: enlarge ? methodName(this.config.gpu, settings.mode, active.mode) : "sharpening only",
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

  /** The network steps aside for FSR when there is nothing to enlarge, or when the card cannot keep up with it. */
  private adjust(options: OverlayOptions, enlarge: boolean, source: Size, sourceRate: number, now: number): OverlayOptions {
    const { network, milliseconds } = this.config.gpu;
    const isReady = network && keepsUp(milliseconds, source, sourceRate) && !this.networkPolicy.isResting(now);
    return enlarge && isReady ? options : { ...options, mode: "fsr" };
  }

  /** Turns frame interpolation on or off by the setting, the stream's frame rate and the GPU's speed. */
  private updateSmoothing({ smooth: mode }: OverlayOptions, source: Size, sourceRate: number, now: number) {
    const milliseconds = this.smooth?.stream.milliseconds ?? 0;
    const wanted = this.policy.decide({ mode, sourceRate, refreshRate: this.refreshRate, milliseconds, now });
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

  /** Aligns the canvas with the video in position and looks, even if Discord has moved it meanwhile. */
  private place(output: Size) {
    const { video } = this.config;
    if (this.canvas.previousElementSibling !== video) video.after(this.canvas);
    if (this.canvas.width !== output.width) this.canvas.width = output.width;
    if (this.canvas.height !== output.height) this.canvas.height = output.height;

    const computed = this.view.getComputedStyle(video);
    const centered = computed.objectFit === "contain" && computed.objectPosition === "50% 50%";
    if (centered && computed.transform === "none") return this.placeOnPixels(output, computed);
    const box = { left: video.offsetLeft, top: video.offsetTop, width: video.offsetWidth, height: video.offsetHeight };
    this.style(Object.fromEntries(COPIED_STYLES.map((name) => [name, computed[name]])));
    this.style(Object.fromEntries(Object.entries(box).map(([name, value]) => [name, px(value)])));
  }

  /** The usual case: one canvas pixel is exactly one display pixel. */
  private placeOnPixels({ width, height }: Size, { borderRadius, zIndex }: CSSStyleDeclaration) {
    const { video } = this.config;
    const { devicePixelRatio } = this.view;
    this.style({
      objectFit: "fill",
      borderRadius,
      zIndex,
      transform: "none",
      width: px(width / devicePixelRatio),
      height: px(height / devicePixelRatio),
    });
    const wanted = centeredCorner({ width, height }, video.getBoundingClientRect(), devicePixelRatio);
    const current = this.canvas.getBoundingClientRect();
    // A hidden canvas has no position. It is aligned on the next frame.
    if (!current.width) return this.style({ left: px(video.offsetLeft), top: px(video.offsetTop) });
    for (const side of ["left", "top"] as const) {
      const shift = wanted[side] - current[side];
      if (Math.abs(shift) > ALIGN_TOLERANCE) this.style({ [side]: px(parseFloat(this.canvas.style[side]) + shift) });
    }
  }

  private style(values: Record<string, string>) {
    const current = this.canvas.style as unknown as Record<string, string>;
    for (const [name, value] of Object.entries(values)) if (current[name] !== value) current[name] = value;
  }

  private async track() {
    this.inFlight++;
    await this.config.gpu.device.queue.onSubmittedWorkDone();
    this.inFlight--;
  }
}
