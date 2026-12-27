import { sameSize, type Size } from "./geometry.ts";
import { keepsUp, WORK_FORMAT, type Gpu } from "./gpu.ts";
import { connectNetwork, type Bind, type CreateTexture, type NetworkRun, type UpscalerNetwork } from "./network.ts";

export type Mode = "ai" | "fsr";
/** Ktorú sieť použiť: podľa výkonu karty, vždy podrobnú, alebo vždy ľahkú. */
export type Detail = "auto" | "high" | "light";

export interface FrameOptions {
  mode: Mode;
  detail: Detail;
  /** 0 až 1 */
  sharpness: number;
  /** Aká časť obrazu zľava ostane pôvodná, 0 = nič. */
  split: number;
  /** Miestny kontrast a farby, 0 až 1. */
  vivid: number;
}

interface DrawPass {
  pipeline: GPURenderPipeline;
  bindings: GPUBindGroup;
  target: GPUTextureView;
  timestampWrites?: GPURenderPassTimestampWrites;
}

interface Chain {
  /** `null` znamená FSR bez siete. */
  network: UpscalerNetwork | null;
  source: Size;
  output: Size;
  frame: GPUTexture;
  /** `null`, keď zväčšuje len FSR. */
  run: NetworkRun | null;
  passes: DrawPass[];
  sharpenBindings: GPUBindGroup;
  textures: GPUTexture[];
  sizeBuffer: GPUBuffer;
}

type NetworkChoice = Pick<Gpu, "networks" | "milliseconds">;

function pickNetwork(gpu: NetworkChoice, detail: Detail): UpscalerNetwork {
  const wanted = detail === "high" || (detail === "auto" && keepsUp(gpu));
  return (wanted && gpu.networks.detailed) || gpu.networks.light;
}

/** Čím sa pri týchto nastaveniach zväčšuje. */
export function methodName(gpu: NetworkChoice, { mode, detail }: Pick<FrameOptions, "mode" | "detail">): string {
  if (mode === "fsr") return "FSR";
  if (pickNetwork(gpu, detail) === gpu.networks.detailed) return "podrobná sieť";
  const isPreparing = detail !== "light" && gpu.milliseconds === null;
  return isPreparing ? "ľahká sieť, podrobná sa pripravuje" : "ľahká sieť";
}

const WORKGROUP = 8;
const SETTINGS_BYTES = 32;

/** Reťaz GPU prechodov pre jedno video. Textúry sa vytvoria znova len pri zmene rozmerov. */
export class UpscalePipeline {
  private readonly gpu: Gpu;
  private readonly settings: GPUBuffer;
  private chain: Chain | null = null;
  /** Niektoré klienty podávajú snímky, ktoré GPU nevie čítať priamo. Vtedy sa kopírujú. */
  private copyFrames = false;

  constructor(gpu: Gpu) {
    this.gpu = gpu;
    this.settings = gpu.device.createBuffer({
      size: SETTINGS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  usesDetailedNetwork({ mode, detail }: FrameOptions): boolean {
    return mode === "ai" && pickNetwork(this.gpu, detail) === this.gpu.networks.detailed;
  }

  method(options: FrameOptions): string {
    return methodName(this.gpu, options);
  }

  /**
   * `capture` dostane kópiu snímky v pôvodnom rozlíšení, z nej sa počíta pohyb.
   * Do `times` karta zapíše, kedy so snímkou začala a kedy skončila.
   */
  render(
    video: HTMLVideoElement | VideoFrame,
    source: Size,
    target: GPUTexture,
    options: FrameOptions,
    capture?: GPUTexture,
    times?: GPUQuerySet,
  ) {
    const { device, programs } = this.gpu;
    const output = { width: target.width, height: target.height };
    const chain = this.prepare(source, output, options.mode === "ai" ? pickNetwork(this.gpu, options.detail) : null);
    device.queue.writeBuffer(
      this.settings,
      0,
      new Float32Array([output.width, output.height, options.sharpness, options.split, options.vivid, 0, 0, 0]),
    );

    const encoder = device.createCommandEncoder();
    this.loadFrame(encoder, video, source, chain.frame, times && { querySet: times, beginningOfPassWriteIndex: 0 });
    if (capture) encoder.copyTextureToTexture({ texture: chain.frame }, { texture: capture }, [source.width, source.height]);
    if (chain.run) this.compute(encoder, chain.run);
    for (const pass of chain.passes) this.draw(encoder, pass);
    this.draw(encoder, {
      pipeline: programs.sharpen,
      bindings: chain.sharpenBindings,
      target: target.createView(),
      timestampWrites: times && { querySet: times, endOfPassWriteIndex: 1 },
    });
    device.queue.submit([encoder.finish()]);
  }

  private loadFrame(
    encoder: GPUCommandEncoder,
    video: HTMLVideoElement | VideoFrame,
    source: Size,
    frame: GPUTexture,
    timestampWrites?: GPURenderPassTimestampWrites,
  ) {
    const { device, programs } = this.gpu;
    if (this.copyFrames) {
      device.queue.copyExternalImageToTexture({ source: video }, { texture: frame }, [source.width, source.height]);
      return;
    }
    try {
      const bindings = this.bind(programs.copyVideo, [device.importExternalTexture({ source: video })]);
      this.draw(encoder, { pipeline: programs.copyVideo, bindings, target: frame.createView(), timestampWrites });
    } catch {
      this.copyFrames = true;
      this.loadFrame(encoder, video, source, frame);
    }
  }

  dispose() {
    this.release();
    this.settings.destroy();
  }

  private release() {
    this.chain?.textures.forEach((texture) => texture.destroy());
    this.chain?.sizeBuffer.destroy();
    this.chain = null;
  }

  private prepare(source: Size, output: Size, network: UpscalerNetwork | null): Chain {
    const current = this.chain;
    if (current && current.network === network && sameSize(current.source, source) && sameSize(current.output, output))
      return current;
    this.release();
    this.chain = this.build(source, output, network);
    return this.chain;
  }

  private build(source: Size, output: Size, network: UpscalerNetwork | null): Chain {
    const { device, programs, sampler } = this.gpu;
    const textures: GPUTexture[] = [];
    const texture: CreateTexture = ({ width, height }, layers = 1) => {
      const usage =
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST;
      const created = device.createTexture({ size: [width, height, layers], format: WORK_FORMAT, usage });
      textures.push(created);
      return created;
    };
    const sizeBuffer = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(sizeBuffer, 0, new Float32Array([output.width, output.height]));

    const frame = texture(source);
    const passes: DrawPass[] = [];
    const run = network && connectNetwork(network, frame, texture, this.bind);
    let image = frame;
    if (run) {
      image = texture(run.output);
      const bindings = this.bind(programs.combine, [frame.createView(), run.fixes.createView({ dimension: "2d-array" })]);
      passes.push({ pipeline: programs.combine, bindings, target: image.createView() });
    }
    if (!sameSize(image, output)) {
      const scaled = texture(output);
      const pipeline = output.width > image.width ? programs.easu : programs.downscale;
      const bindings = this.bind(pipeline, [image.createView(), { buffer: sizeBuffer }]);
      passes.push({ pipeline, bindings, target: scaled.createView() });
      image = scaled;
    }
    const sharpenBindings = this.bind(programs.sharpen, [
      image.createView(),
      frame.createView(),
      sampler,
      { buffer: this.settings },
    ]);
    return { network, source, output, frame, run, passes, sharpenBindings, textures, sizeBuffer };
  }

  private readonly bind: Bind = (pipeline, resources) =>
    this.gpu.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: resources.map((resource, binding) => ({ binding, resource })),
    });

  private draw(encoder: GPUCommandEncoder, { pipeline, bindings, target, timestampWrites }: DrawPass) {
    const pass = encoder.beginRenderPass({
      timestampWrites,
      colorAttachments: [{ view: target, loadOp: "clear", storeOp: "store" }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.draw(3);
    pass.end();
  }

  private compute(encoder: GPUCommandEncoder, { passes, remember }: NetworkRun) {
    const pass = encoder.beginComputePass({ label: "upscaler" });
    for (const { pipeline, bindings, grid } of passes) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      pass.dispatchWorkgroups(Math.ceil(grid.width / WORKGROUP), Math.ceil(grid.height / WORKGROUP));
    }
    pass.end();
    remember(encoder);
  }
}
