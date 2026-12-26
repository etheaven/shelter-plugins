import { sameSize, type Size } from "./geometry.ts";
import { WORK_FORMAT, type Gpu, type NetworkStep, type UpscalerNetwork } from "./gpu.ts";
import { OUTPUT_GROUPS } from "./shaders/cnn.ts";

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

interface Pass {
  pipeline: GPURenderPipeline | GPUComputePipeline;
  bindings: GPUBindGroup;
  /** Cieľ vykresľovania. Pri výpočtovom prechode chýba. */
  target?: GPUTextureView;
}

interface Chain {
  /** `null` znamená FSR bez siete. */
  network: UpscalerNetwork | null;
  source: Size;
  output: Size;
  frame: GPUTexture;
  passes: Pass[];
  sharpenBindings: GPUBindGroup;
  textures: GPUTexture[];
  sizeBuffer: GPUBuffer;
}

type CreateTexture = (size: Size, layers?: number) => GPUTexture;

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

  /** Čím sa pri týchto nastaveniach zväčšuje. */
  method({ mode, detail }: FrameOptions): string {
    if (mode === "fsr") return "FSR";
    return this.pickNetwork(detail) === this.gpu.networks.light ? "ľahká sieť" : "podrobná sieť";
  }

  /** `capture` dostane kópiu snímky v pôvodnom rozlíšení, z nej sa počíta pohyb. */
  render(
    video: HTMLVideoElement | VideoFrame,
    source: Size,
    target: GPUTexture,
    options: FrameOptions,
    capture?: GPUTexture,
  ) {
    const { device, programs } = this.gpu;
    const output = { width: target.width, height: target.height };
    const chain = this.prepare(source, output, options.mode === "ai" ? this.pickNetwork(options.detail) : null);
    device.queue.writeBuffer(
      this.settings,
      0,
      new Float32Array([output.width, output.height, options.sharpness, options.split, options.vivid, 0, 0, 0]),
    );

    const encoder = device.createCommandEncoder();
    this.loadFrame(encoder, video, source, chain.frame);
    if (capture) encoder.copyTextureToTexture({ texture: chain.frame }, { texture: capture }, [source.width, source.height]);
    for (const pass of chain.passes) {
      if (pass.target) this.draw(encoder, pass);
      else this.compute(encoder, pass, source);
    }
    this.draw(encoder, {
      pipeline: programs.sharpen,
      bindings: chain.sharpenBindings,
      target: target.createView(),
    });
    device.queue.submit([encoder.finish()]);
  }

  private loadFrame(encoder: GPUCommandEncoder, video: HTMLVideoElement | VideoFrame, source: Size, frame: GPUTexture) {
    const { device, programs } = this.gpu;
    if (this.copyFrames) {
      device.queue.copyExternalImageToTexture({ source: video }, { texture: frame }, [source.width, source.height]);
      return;
    }
    try {
      const bindings = this.bind(programs.copyVideo, [device.importExternalTexture({ source: video })]);
      this.draw(encoder, { pipeline: programs.copyVideo, bindings, target: frame.createView() });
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

  private pickNetwork(detail: Detail): UpscalerNetwork {
    const { networks, detailedIsFast } = this.gpu;
    const wanted = detail === "high" || (detail === "auto" && detailedIsFast);
    return (wanted && networks.detailed) || networks.light;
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
    const enlarged = network ? this.buildNetwork(network, frame, source, texture) : { image: frame, passes: [] };
    const passes = [...enlarged.passes];
    let image = enlarged.image;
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
    return { network, source, output, frame, passes, sharpenBindings, textures, sizeBuffer };
  }

  /** Vrstvy siete, výsledkom je obraz s dvojnásobným rozlíšením. */
  private buildNetwork(network: UpscalerNetwork, frame: GPUTexture, source: Size, texture: CreateTexture) {
    const { programs } = this.gpu;
    const { groups, layers } = network;
    const layered = (item: GPUTexture) => item.createView({ dimension: "2d-array" });
    const passes: Pass[] = [];
    const single = (item: GPUTexture, baseArrayLayer: number) =>
      item.createView({ dimension: "2d", baseArrayLayer, arrayLayerCount: 1 });
    const run = (steps: NetworkStep[], inputs: GPUTextureView[], layers: number) => {
      const result = texture(source, layers);
      for (const { pipeline, outputs, weights } of steps) {
        const targets = outputs.map((output) => single(result, output));
        const extra = weights ? [{ buffer: weights }] : [];
        passes.push({ pipeline, bindings: this.bind(pipeline, [...inputs, ...targets, ...extra]) });
      }
      return result;
    };

    const [first, ...rest] = layers;
    const last = rest.pop()!;
    const features = [run(first, [frame.createView()], groups)];
    for (const steps of rest) features.push(run(steps, [layered(features[features.length - 1])], groups));
    const fixes = run(last, features.map(layered), OUTPUT_GROUPS);

    const image = texture({ width: source.width * 2, height: source.height * 2 });
    const bindings = this.bind(programs.combine, [frame.createView(), layered(fixes)]);
    passes.push({ pipeline: programs.combine, bindings, target: image.createView() });
    return { image, passes };
  }

  private bind(pipeline: GPURenderPipeline | GPUComputePipeline, resources: GPUBindingResource[]) {
    return this.gpu.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: resources.map((resource, binding) => ({ binding, resource })),
    });
  }

  private draw(encoder: GPUCommandEncoder, { pipeline, bindings, target }: Pass) {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target!, loadOp: "clear", storeOp: "store" }],
    });
    pass.setPipeline(pipeline as GPURenderPipeline);
    pass.setBindGroup(0, bindings);
    pass.draw(3);
    pass.end();
  }

  private compute(encoder: GPUCommandEncoder, { pipeline, bindings }: Pass, { width, height }: Size) {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline as GPUComputePipeline);
    pass.setBindGroup(0, bindings);
    pass.dispatchWorkgroups(Math.ceil(width / WORKGROUP), Math.ceil(height / WORKGROUP));
    pass.end();
  }
}
