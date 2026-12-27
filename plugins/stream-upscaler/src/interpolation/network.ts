import { compileCompute } from "../compile.ts";
import { WORK_FORMAT, type Gpu } from "../gpu.ts";
import {
  type Activation,
  blockOutputShader,
  blockOutputWorkgroups,
  convolutionShader,
  convolutionWorkgroups,
  featureShader,
  FIRST_GATHER_GROUPS,
  gatherShader,
  NEXT_GATHER_GROUPS,
  type Grid,
  type LayerValues,
  usesUnrolled,
} from "./layers.ts";
import { comparisonShader, compositeShader } from "./composite.ts";

/** Sieť zmenšuje obraz až 128-krát, preto musí byť rozmer jeho násobkom. */
const ALIGNMENT = 128;
/**
 * Pôvodná sieť má päť blokov s mierkami 32, 16, 8, 4 a 1. Bez druhého a s posledným v mierke 2 je o tretinu
 * rýchlejšia, pohyb je horší o 0,5 dB a text o 0,4 dB lepší.
 */
const SCALES = [32, 8, 4, 2];
const WIDTHS = [192, 96, 64, 24];
const RESIDUAL_LAYERS = 8;
const ENCODER_GROUPS = 4;
const BLOCK_OUTPUT_GROUPS = 13;
/** Priemerný rozdiel posunutých snímok, nad ktorým ide o strih a medzisnímka sa nerobí. */
const MAX_DISAGREEMENT = 0.06;

export const alignedGrid = ({ width, height }: Grid): Grid => ({
  width: Math.ceil(width / ALIGNMENT) * ALIGNMENT,
  height: Math.ceil(height / ALIGNMENT) * ALIGNMENT,
});

interface LayerBuffers {
  weights: GPUBuffer;
  biases: GPUBuffer;
  values: LayerValues;
}

interface Step {
  pipeline: GPUComputePipeline;
  bindings: GPUBindGroup;
  workgroups: [number, number, number];
}

/** Snímka pripravená na interpoláciu: obraz v pôvodnom rozlíšení a jeho príznaky. */
export interface EncodedFrame {
  image: GPUTexture;
  features: GPUTexture;
}

interface BlockOutput {
  flow: GPUTexture;
  mask: GPUTexture;
  extraA: GPUTexture;
  extraB: GPUTexture;
}

const tiles = ({ width, height }: Grid): [number, number, number] => [Math.ceil(width / 8), Math.ceil(height / 8), 1];
const half = ({ width, height }: Grid): Grid => ({ width: width / 2, height: height / 2 });
const shrink = ({ width, height }: Grid, by: number): Grid => ({ width: width / by, height: height / by });

/** Odhad pohybu medzi dvoma snímkami sieťou RIFE 4.25 lite (hzwer, licencia MIT). */
export class MotionNetwork {
  readonly full: Grid;
  private readonly device: GPUDevice;
  private readonly targetFormat: GPUTextureFormat;
  private readonly source: Grid;
  private readonly disagreement: GPUBuffer;
  private readonly halfPrecision: boolean;
  /** NVIDIA počíta malé vrstvy najrýchlejšie, keď sú váhy priamo v kóde. */
  private readonly constantWeights: boolean;
  private readonly sampler: GPUSampler;
  private readonly settings: GPUBuffer;
  private readonly layers: LayerBuffers[];
  private readonly buffers: GPUBuffer[] = [];
  private readonly textures: GPUTexture[] = [];
  private readonly outputs: BlockOutput[];
  private readonly pipelines = new Map<string, Promise<GPUComputePipeline>>();
  private encoderSteps: GPUComputePipeline[] = [];
  private encoderBuffers: GPUBuffer[] = [];
  private motionSteps: ((a: EncodedFrame, b: EncodedFrame) => Step)[][] = [];
  private composite!: GPURenderPipeline;
  private comparison!: GPUComputePipeline;
  private readonly advantage: GPUTexture;

  private constructor({ device, canvasFormat, vendor }: Gpu, source: Grid, weights: ArrayBuffer) {
    this.device = device;
    this.targetFormat = canvasFormat;
    this.constantWeights = vendor !== "apple";
    this.source = source;
    this.full = alignedGrid(source);
    this.halfPrecision = device.features.has("shader-f16");
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    this.settings = this.buffer(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.disagreement = this.buffer(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.advantage = this.texture(source);
    this.configure(0);
    this.layers = this.uploadWeights(weights);
    this.outputs = SCALES.map((scale) => this.blockOutput(shrink(this.full, scale)));
  }

  static async create(gpu: Gpu, source: Grid, weights: ArrayBuffer): Promise<MotionNetwork> {
    const network = new MotionNetwork(gpu, source, weights);
    await network.build();
    return network;
  }

  /** `split` je časť obrazu zľava, ktorá sa pri porovnaní nedopočítava. */
  configure(split: number) {
    const { width, height } = this.source;
    this.device.queue.writeBuffer(this.settings, 0, new Float32Array([0.5, width, height, split]));
  }

  createFeatures(): GPUTexture {
    return this.texture(this.full);
  }

  /** Spočíta príznaky novej snímky. Pri ďalšej dvojici sa použijú znova. */
  encode(encoder: GPUCommandEncoder, { image, features }: EncodedFrame) {
    const pass = encoder.beginComputePass({ label: "rife-encode" });
    const [first, second, third] = this.encoderBuffers;
    const grid = half(this.full);
    const sources: GPUBindingResource[] = [image.createView(), { buffer: first }, { buffer: second }, { buffer: third }];
    const targets: GPUBindingResource[] = [{ buffer: first }, { buffer: second }, { buffer: third }, features.createView()];
    this.encoderSteps.forEach((pipeline, i) => {
      const weights = i < 3 && this.constantWeights ? [] : this.weightBindings(i);
      const bindings = this.bind(pipeline, [sources[i], ...weights, targets[i]]);
      this.dispatch(pass, { pipeline, bindings, workgroups: tiles(i === 3 ? this.full : grid) });
    });
    pass.end();
  }

  /** Odhadne pohyb v strede medzi snímkami `a` a `b`. */
  estimate(encoder: GPUCommandEncoder, a: EncodedFrame, b: EncodedFrame) {
    this.motionSteps.forEach((steps, i) => {
      const pass = encoder.beginComputePass({ label: `rife-block-${i}` });
      for (const step of steps) this.dispatch(pass, step(a, b));
      pass.end();
    });
    encoder.clearBuffer(this.disagreement);
    const pass = encoder.beginComputePass({ label: "rife-compare" });
    const inputs = [...this.warpInputs(a.image, b.image), { buffer: this.disagreement }, this.advantage.createView()];
    const bindings = this.bind(this.comparison, inputs);
    this.dispatch(pass, { pipeline: this.comparison, bindings, workgroups: tiles(this.source) });
    pass.end();
  }

  /** Vykreslí medzisnímku zo zväčšených snímok do `target`. */
  blend(encoder: GPUCommandEncoder, a: GPUTexture, b: GPUTexture, target: GPUTexture) {
    const { mask } = this.outputs[this.outputs.length - 1];
    const bindings = this.bind(this.composite, [
      ...this.warpInputs(a, b),
      mask.createView(),
      { buffer: this.disagreement },
      this.advantage.createView(),
    ]);
    const pass = encoder.beginRenderPass({
      label: "rife-blend",
      colorAttachments: [{ view: target.createView(), loadOp: "clear", storeOp: "store" }],
    });
    pass.setPipeline(this.composite);
    pass.setBindGroup(0, bindings);
    pass.draw(3);
    pass.end();
  }

  dispose() {
    for (const { weights, biases } of this.layers) [weights, biases].forEach((buffer) => buffer.destroy());
    this.buffers.forEach((buffer) => buffer.destroy());
    this.textures.forEach((texture) => texture.destroy());
  }

  private warpInputs(a: GPUTexture, b: GPUTexture): GPUBindingResource[] {
    const flows = this.outputs.map(({ flow }) => flow.createView());
    return [{ buffer: this.settings }, this.sampler, a.createView(), b.createView(), ...flows];
  }

  private async build() {
    const [composite, comparison] = await Promise.all([
      this.buildComposite(),
      this.pipeline(comparisonShader(this.full, SCALES)),
      this.buildEncoder(),
      this.buildBlocks(),
    ]);
    this.composite = composite;
    this.comparison = comparison;
  }

  private buildComposite() {
    const module = this.device.createShaderModule({ code: compositeShader(this.full, SCALES, MAX_DISAGREEMENT) });
    return this.device.createRenderPipelineAsync({
      label: "rife-blend",
      layout: "auto",
      vertex: { module },
      fragment: { module, targets: [{ format: this.targetFormat }] },
    });
  }

  private async buildEncoder() {
    const grid = half(this.full);
    const common = (layer: number) =>
      ({
        outputGroups: ENCODER_GROUPS,
        activation: "leaky",
        halfPrecision: this.halfPrecision,
        constants: this.constantWeights ? this.layers[layer].values : undefined,
      }) as const;
    this.encoderBuffers = [0, 1, 2].map(() => this.features(grid, ENCODER_GROUPS));
    this.encoderSteps = await Promise.all([
      this.pipeline(convolutionShader({ ...common(0), input: this.full, inputGroups: 1, stride: 2, source: "image" })),
      this.pipeline(convolutionShader({ ...common(1), input: grid, inputGroups: ENCODER_GROUPS, stride: 1, source: "buffer" })),
      this.pipeline(convolutionShader({ ...common(2), input: grid, inputGroups: ENCODER_GROUPS, stride: 1, source: "buffer" })),
      this.pipeline(featureShader({ input: grid, inputGroups: ENCODER_GROUPS, halfPrecision: this.halfPrecision })),
    ]);
  }

  private async buildBlocks() {
    this.motionSteps = await Promise.all(SCALES.map((_, i) => this.buildBlock(i)));
  }

  private async buildBlock(index: number) {
    const { halfPrecision, full } = this;
    const scale = SCALES[index];
    const groups = WIDTHS[index] / 4;
    const middleGroups = Math.ceil(groups / 2);
    const inputGroups = index ? NEXT_GATHER_GROUPS : FIRST_GATHER_GROUPS;
    const [grid, middle, small] = [1, 2, 4].map((by) => shrink(full, scale * by));
    const firstLayer = 4 + index * (RESIDUAL_LAYERS + 3);
    const inlined = (inputs: number, outputs: number) =>
      this.constantWeights && usesUnrolled({ inputGroups: inputs, outputGroups: outputs });
    const conv = (n: number, input: Grid, inputs: number, outputs: number, stride: 1 | 2, activation: Activation) => {
      const constants = inlined(inputs, outputs) ? this.layers[firstLayer + n].values : undefined;
      const shape = { input, inputGroups: inputs, outputGroups: outputs, stride, activation };
      return this.pipeline(convolutionShader({ ...shape, source: "buffer", halfPrecision, constants }));
    };
    const residualIndexes = Array.from({ length: RESIDUAL_LAYERS }, (_, i) => i);

    const [gather, first, second, output, ...residuals] = await Promise.all([
      this.pipeline(gatherShader({ full, scale, previous: SCALES.slice(0, index), halfPrecision })),
      conv(0, grid, inputGroups, middleGroups, 2, "leaky"),
      conv(1, middle, middleGroups, groups, 2, "leaky"),
      this.pipeline(blockOutputShader({ input: small, inputGroups: groups, halfPrecision })),
      ...residualIndexes.map((i) => conv(2 + i, small, groups, groups, 1, "leaky-residual")),
    ]);

    const gathered = this.features(grid, inputGroups);
    const between = this.features(middle, middleGroups);
    const pair = [this.features(small, groups), this.features(small, groups)];
    const step = (
      pipeline: GPUComputePipeline,
      n: number,
      source: GPUBuffer,
      targets: GPUBindingResource[],
      workgroups: Step["workgroups"],
      constant = false,
    ): Step => {
      const resources = [{ buffer: source }, ...(constant ? [] : this.weightBindings(firstLayer + n)), ...targets];
      return { pipeline, workgroups, bindings: this.bind(pipeline, resources) };
    };
    const convolve = (inputs: number, outputs: number, size: Grid) =>
      convolutionWorkgroups({ inputGroups: inputs, outputGroups: outputs }, size);
    const { flow, mask, extraA, extraB } = this.outputs[index];
    const outputs = [flow, mask, extraA, extraB].map((item) => item.createView());
    const fixed = [
      step(first, 0, gathered, [{ buffer: between }], convolve(inputGroups, middleGroups, middle), inlined(inputGroups, middleGroups)),
      step(second, 1, between, [{ buffer: pair[0] }], convolve(middleGroups, groups, small), inlined(middleGroups, groups)),
      ...residualIndexes.map((i) => {
        const target = [{ buffer: pair[(i + 1) % 2] }];
        return step(residuals[i], 2 + i, pair[i % 2], target, convolve(groups, groups, small), inlined(groups, groups));
      }),
      step(output, 2 + RESIDUAL_LAYERS, pair[0], outputs, blockOutputWorkgroups({ input: small, inputGroups: groups, halfPrecision })),
    ];
    const gatherStep = (a: EncodedFrame, b: EncodedFrame): Step => ({
      pipeline: gather,
      workgroups: tiles(grid),
      bindings: this.bind(gather, this.gatherInputs(index, a, b, gathered)),
    });
    return [gatherStep, ...fixed.map((item) => () => item)];
  }

  private gatherInputs(index: number, a: EncodedFrame, b: EncodedFrame, target: GPUBuffer): GPUBindingResource[] {
    const images = [a.image, b.image, a.features, b.features].map((item) => item.createView());
    const flows = this.outputs.slice(0, index).map(({ flow }) => flow.createView());
    const previous = index ? this.outputs[index - 1] : null;
    const extras = previous ? [previous.mask, previous.extraA, previous.extraB].map((item) => item.createView()) : [];
    return [{ buffer: this.settings }, this.sampler, ...images, { buffer: target }, ...flows, ...extras];
  }

  private weightBindings(layer: number): GPUBindingResource[] {
    const { weights, biases } = this.layers[layer];
    return [{ buffer: weights }, { buffer: biases }];
  }

  private blockOutput(size: Grid): BlockOutput {
    return { flow: this.texture(size), mask: this.texture(size), extraA: this.texture(size), extraB: this.texture(size) };
  }

  /** Rovnaký kód použijú viaceré vrstvy, preklad stačí raz. */
  private pipeline(code: string): Promise<GPUComputePipeline> {
    const existing = this.pipelines.get(code);
    if (existing) return existing;
    // Podrobná sieť sa prekladá dlho, dvojnásobok snímok je hotový skôr a vidno ho viac.
    const created = compileCompute(this.device, "rife", code, true);
    this.pipelines.set(code, created);
    return created;
  }

  /** Tvary všetkých vrstiev v poradí, v akom sú váhy uložené v súbore: [vstup, výstup, body jadra]. */
  private static layerShapes(): [number, number, number][] {
    const encoder: [number, number, number][] = [[1, 4, 9], [4, 4, 9], [4, 4, 9], [4, 1, 16]];
    const blocks = WIDTHS.flatMap((width, i): [number, number, number][] => {
      const groups = width / 4;
      const middle = Math.ceil(groups / 2);
      const input = i ? NEXT_GATHER_GROUPS : FIRST_GATHER_GROUPS;
      const residual = Array.from({ length: RESIDUAL_LAYERS }, (): [number, number, number] => [groups, groups, 9]);
      return [[input, middle, 9], [middle, groups, 9], ...residual, [groups, BLOCK_OUTPUT_GROUPS, 16]];
    });
    return [...encoder, ...blocks];
  }

  private uploadWeights(data: ArrayBuffer): LayerBuffers[] {
    const values = new Float16Array(data);
    let offset = 0;
    const take = (count: number) => {
      const part = values.subarray(offset, offset + count);
      if (part.length !== count) throw new Error("Súbor s váhami siete má nesprávnu veľkosť");
      offset += count;
      return { part, buffer: this.storage(this.halfPrecision ? part : new Float32Array(part)) };
    };
    const layers = MotionNetwork.layerShapes().map(([input, output, taps]) => {
      const weights = take(input * output * taps * 16);
      const biases = take(output * 4);
      return {
        weights: weights.buffer,
        biases: biases.buffer,
        values: { weights: weights.part, biases: biases.part },
      };
    });
    if (offset !== values.length) throw new Error("Súbor s váhami siete má nesprávnu veľkosť");
    return layers;
  }

  private storage(data: Float16Array | Float32Array): GPUBuffer {
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const buffer = this.device.createBuffer({ size: data.byteLength, usage });
    this.device.queue.writeBuffer(buffer, 0, data as unknown as BufferSource);
    return buffer;
  }

  private buffer(size: number, usage: GPUBufferUsageFlags): GPUBuffer {
    const buffer = this.device.createBuffer({ size, usage });
    this.buffers.push(buffer);
    return buffer;
  }

  private features({ width, height }: Grid, groups: number): GPUBuffer {
    return this.buffer(width * height * groups * (this.halfPrecision ? 8 : 16), GPUBufferUsage.STORAGE);
  }

  private texture({ width, height }: Grid): GPUTexture {
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    const created = this.device.createTexture({ size: [width, height], format: WORK_FORMAT, usage });
    this.textures.push(created);
    return created;
  }

  private bind(pipeline: GPUComputePipeline | GPURenderPipeline, resources: GPUBindingResource[]) {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: resources.map((resource, binding) => ({ binding, resource })),
    });
  }

  private dispatch(pass: GPUComputePassEncoder, { pipeline, bindings, workgroups }: Step) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.dispatchWorkgroups(...workgroups);
  }
}
