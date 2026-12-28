import { compileCompute } from "../compile.ts";
import { WORK_FORMAT, type Gpu } from "../gpu.ts";
import { comparisonShader, compositeShader, STILLNESS } from "./composite.ts";
import { FIRST_GATHER_GROUPS, gatherGroups, gatherShader, gatherWorkgroups, NEXT_GATHER_GROUPS } from "./gather.ts";
import {
  convolutionShader,
  convolutionWorkgroups,
  type ConvolutionSpec,
  type Grid,
  type LayerValues,
  range,
  type Style,
  styleFor,
  usesConstants,
} from "./layers.ts";
import {
  BLOCK_LAYERS,
  blockOutputShader,
  blockOutputUsesConstants,
  blockOutputWorkgroups,
  featureShader,
} from "./upsampling.ts";

/** The network shrinks the picture up to 128 times, so its size has to be a multiple of that. */
const ALIGNMENT = 128;
/**
 * The original network has five blocks at scales 32, 16, 8, 4 and 1. Without the second one and with the last at scale 2
 * it is a third faster, motion is 0.5 dB worse and text 0.4 dB better.
 */
const SCALES = [32, 8, 4, 2];
const WIDTHS = [192, 96, 64, 24];
const RESIDUAL_LAYERS = 8;
const ENCODER_GROUPS = 4;
const ENCODER_LAYERS = 4;
const BLOCK_OUTPUT_GROUPS = 13;
/** Average difference of the shifted frames above which it is a cut and no in-between frame is made. */
const MAX_DISAGREEMENT = 0.06;

export const alignedGrid = ({ width, height }: Grid): Grid => ({
  width: Math.ceil(width / ALIGNMENT) * ALIGNMENT,
  height: Math.ceil(height / ALIGNMENT) * ALIGNMENT,
});

interface Step {
  pipeline: GPUComputePipeline;
  bindings: GPUBindGroup;
  workgroups: [number, number, number];
}

/** A frame prepared for interpolation: the picture at its original resolution and its features. */
export interface EncodedFrame {
  image: GPUTexture;
  features: GPUTexture;
}

type BlockOutput = Record<keyof typeof BLOCK_LAYERS, GPUTextureView>;

const LAYERED: GPUTextureViewDescriptor = { dimension: "2d-array" };
const shrink = ({ width, height }: Grid, by: number): Grid => ({ width: width / by, height: height / by });
const isLast = (block: number) => block === SCALES.length - 1;

/** Estimates motion between two frames with the RIFE 4.25 lite network (hzwer, MIT license). */
export class MotionNetwork {
  readonly full: Grid;
  private readonly device: GPUDevice;
  private readonly targetFormat: GPUTextureFormat;
  private readonly source: Grid;
  private readonly style: Style;
  private readonly sampler: GPUSampler;
  private readonly settings: GPUBuffer;
  private readonly disagreement: GPUBuffer;
  /** Results of the comparison for the final picture: the whole shift, the raw benefit of not moving, and the smoothed one. */
  private readonly motion: GPUTexture;
  private readonly advantage: GPUTexture;
  private readonly stillness: GPUTexture;
  private readonly layers: LayerValues[];
  private readonly buffers: GPUBuffer[] = [];
  private readonly textures: GPUTexture[] = [];
  private readonly outputTextures: GPUTexture[];
  private readonly outputs: BlockOutput[];
  private readonly pipelines = new Map<string, Promise<GPUComputePipeline>>();
  private encoderSteps: ((frame: EncodedFrame) => Step)[] = [];
  private motionSteps: ((a: EncodedFrame, b: EncodedFrame) => Step)[][] = [];
  private composite!: GPURenderPipeline;
  private comparisonPipelines: GPUComputePipeline[] = [];

  private constructor({ device, canvasFormat, vendor }: Gpu, source: Grid, weights: ArrayBuffer) {
    this.device = device;
    this.targetFormat = canvasFormat;
    this.style = styleFor(vendor, device.features.has("shader-f16"));
    this.source = source;
    this.full = alignedGrid(source);
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    this.settings = this.buffer(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.disagreement = this.buffer(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.motion = this.texture(source);
    this.advantage = this.texture(source);
    this.stillness = this.texture(source);
    this.configure(0);
    this.layers = MotionNetwork.splitWeights(weights);
    this.outputTextures = SCALES.map((scale, block) => this.texture(shrink(this.full, scale), this.outputLayers(block)));
    this.outputs = this.outputTextures.map((texture, block) => this.outputViews(texture, block));
  }

  static async create(gpu: Gpu, source: Grid, weights: ArrayBuffer): Promise<MotionNetwork> {
    const network = new MotionNetwork(gpu, source, weights);
    await network.build();
    return network;
  }

  /** `split` is the share of the picture from the left that is not interpolated during a comparison. */
  configure(split: number) {
    const { width, height } = this.source;
    this.device.queue.writeBuffer(this.settings, 0, new Float32Array([0.5, width, height, split]));
  }

  createFeatures(): GPUTexture {
    return this.texture(this.full);
  }

  /** Computes the features of a new frame. They are reused for the next pair. */
  encode(encoder: GPUCommandEncoder, frame: EncodedFrame) {
    this.run(encoder, "rife-encode", this.encoderSteps.map((step) => step(frame)));
  }

  /** Estimates the motion halfway between frames `a` and `b`. */
  estimate(encoder: GPUCommandEncoder, a: EncodedFrame, b: EncodedFrame) {
    this.motionSteps.forEach((steps, i) => this.run(encoder, `rife-block-${i}`, steps.map((step) => step(a, b))));
    encoder.clearBuffer(this.disagreement);
    const [compare, smooth] = this.comparisonPipelines;
    const { width, height } = this.source;
    const workgroups: Step["workgroups"] = [Math.ceil(width / 8), Math.ceil(height / 8), 1];
    const flows = this.outputs.map(({ flow }) => flow);
    const { mask } = this.outputs[this.outputs.length - 1];
    const [motion, advantage, stillness] = [this.motion, this.advantage, this.stillness].map((item) => item.createView());
    const images = [a.image, b.image].map((item) => item.createView());
    const inputs = [{ buffer: this.settings }, this.sampler, ...images, mask, { buffer: this.disagreement }, motion, advantage, ...flows];
    this.run(encoder, "rife-compare", [
      { pipeline: compare, workgroups, bindings: this.bind(compare, inputs) },
      { pipeline: smooth, workgroups, bindings: this.bind(smooth, [this.sampler, advantage, stillness]) },
    ]);
  }

  /** Renders the in-between frame from the upscaled frames into `target`. */
  blend(encoder: GPUCommandEncoder, a: GPUTexture, b: GPUTexture, target: GPUTexture) {
    const bindings = this.bind(this.composite, [
      { buffer: this.settings },
      this.sampler,
      a.createView(),
      b.createView(),
      { buffer: this.disagreement },
      this.motion.createView(),
      this.stillness.createView(),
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
    this.buffers.forEach((buffer) => buffer.destroy());
    this.textures.forEach((texture) => texture.destroy());
  }

  private async build() {
    const [composite, comparison, encoderSteps, motionSteps] = await Promise.all([
      this.buildComposite(),
      Promise.all([comparisonShader(this.full, SCALES), STILLNESS].map((code) => this.pipeline(code))),
      this.buildEncoder(),
      Promise.all(SCALES.map((_, block) => this.buildBlock(block))),
    ]);
    this.composite = composite;
    this.comparisonPipelines = comparison;
    this.encoderSteps = encoderSteps;
    this.motionSteps = motionSteps;
  }

  private buildComposite() {
    const module = this.device.createShaderModule({ code: compositeShader(MAX_DISAGREEMENT) });
    return this.device.createRenderPipelineAsync({
      label: "rife-blend",
      layout: "auto",
      vertex: { module },
      fragment: { module, targets: [{ format: this.targetFormat }] },
    });
  }

  private async buildEncoder(): Promise<typeof this.encoderSteps> {
    const output = shrink(this.full, 2);
    const shape = { output, outputGroups: ENCODER_GROUPS };
    const [first, second, third] = range(ENCODER_LAYERS - 1).map(() => this.features(output, ENCODER_GROUPS));
    const last = { input: output, inputGroups: ENCODER_GROUPS };
    const weights = this.style.constantWeights ? [] : this.weightBindings(ENCODER_LAYERS - 1);
    const [start, ...rest] = await Promise.all([
      this.convolution(0, { ...shape, inputGroups: 1, stride: 2, image: this.full }),
      this.convolution(1, { ...shape, inputGroups: ENCODER_GROUPS, stride: 1 }),
      this.convolution(2, { ...shape, inputGroups: ENCODER_GROUPS, stride: 1 }),
    ]);
    const features = await this.pipeline(featureShader(last, this.style, this.layers[ENCODER_LAYERS - 1]));
    const middle = [rest[0](first, second), rest[1](second, third)];
    const tiles: Step["workgroups"] = [Math.ceil((output.width + 1) / 8), Math.ceil((output.height + 1) / 8), 1];
    return [
      ({ image }) => start(image, first),
      ...middle.map((step) => () => step),
      (frame) => ({
        pipeline: features,
        workgroups: tiles,
        bindings: this.bind(features, [third.createView(LAYERED), frame.features.createView(), ...weights]),
      }),
    ];
  }

  private async buildBlock(block: number): Promise<(typeof this.motionSteps)[number]> {
    const groups = WIDTHS[block] / 4;
    const middleGroups = Math.ceil(groups / 2);
    const gather = { full: this.full, scale: SCALES[block], previous: SCALES.slice(0, block) };
    const inputGroups = gatherGroups(gather);
    const [grid, middle, small] = [1, 2, 4].map((by) => shrink(this.full, SCALES[block] * by));
    const firstLayer = ENCODER_LAYERS + block * (RESIDUAL_LAYERS + 3);
    const output = { input: small, inputGroups: groups, layers: this.outputLayers(block) };
    const outputLayer = firstLayer + RESIDUAL_LAYERS + 2;

    const [gatherPipeline, outputPipeline, first, second, ...residuals] = await Promise.all([
      this.pipeline(gatherShader(gather, this.style.sampleInParts)),
      this.pipeline(blockOutputShader(output, this.style, this.layers[outputLayer])),
      this.convolution(firstLayer, { output: middle, inputGroups, outputGroups: middleGroups, stride: 2, folded: true }),
      this.convolution(firstLayer + 1, { output: small, inputGroups: middleGroups, outputGroups: groups, stride: 2 }),
      ...range(RESIDUAL_LAYERS).map((i) =>
        this.convolution(firstLayer + 2 + i, { output: small, inputGroups: groups, outputGroups: groups, stride: 1, residual: true }),
      ),
    ]);

    const gathered = this.foldedFeatures(grid, inputGroups);
    const between = this.foldedFeatures(middle, middleGroups);
    const pair = [this.features(small, groups), this.features(small, groups)];
    const target = this.outputTextures[block].createView(LAYERED);
    const weights = blockOutputUsesConstants(output, this.style) ? [] : this.weightBindings(outputLayer);
    const steps: Step[] = [
      first(gathered, between),
      second(between, pair[0]),
      ...residuals.map((step, i) => step(pair[i % 2], pair[(i + 1) % 2])),
      {
        pipeline: outputPipeline,
        workgroups: blockOutputWorkgroups(output, this.style),
        bindings: this.bind(outputPipeline, [pair[RESIDUAL_LAYERS % 2].createView(LAYERED), target, ...weights]),
      },
    ];
    const gatherStep = (a: EncodedFrame, b: EncodedFrame): Step => ({
      pipeline: gatherPipeline,
      workgroups: gatherWorkgroups(gather, this.style.sampleInParts),
      bindings: this.bind(gatherPipeline, this.gatherInputs(block, a, b, gathered)),
    });
    return [gatherStep, ...steps.map((step) => () => step)];
  }

  private gatherInputs(block: number, a: EncodedFrame, b: EncodedFrame, target: GPUTexture): GPUBindingResource[] {
    const images = [a.image, b.image, a.features, b.features].map((item) => item.createView());
    const flows = this.outputs.slice(0, block).map(({ flow }) => flow);
    const previous = this.outputs[block - 1];
    const extras = previous ? [previous.mask, previous.extraA, previous.extraB] : [];
    return [{ buffer: this.settings }, this.sampler, ...images, target.createView(LAYERED), ...flows, ...extras];
  }

  /** Prepares one layer. The returned function connects it to its input and output. */
  private async convolution(layer: number, spec: ConvolutionSpec): Promise<(source: GPUTexture, target: GPUTexture) => Step> {
    const pipeline = await this.pipeline(convolutionShader(spec, this.style, this.layers[layer]));
    const workgroups = convolutionWorkgroups(spec, this.style);
    const weights = usesConstants(spec, this.style) ? [] : this.weightBindings(layer);
    return (source, target) => {
      const input = source.createView(spec.image ? {} : LAYERED);
      return { pipeline, workgroups, bindings: this.bind(pipeline, [input, target.createView(LAYERED), ...weights]) };
    };
  }

  private weightBindings(layer: number): GPUBindingResource[] {
    const { weights, biases } = this.layers[layer];
    return [weights, biases].map((values) => {
      const buffer = this.buffer(values.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      this.device.queue.writeBuffer(buffer, 0, values as unknown as BufferSource);
      return { buffer };
    });
  }

  /** Several layers use the same code, compiling it once is enough. */
  private pipeline(code: string): Promise<GPUComputePipeline> {
    const existing = this.pipelines.get(code);
    if (existing) return existing;
    // The detailed network takes long to compile. Doubling the frames is ready sooner and is more visible.
    const created = compileCompute(this.device, "rife", code, true);
    this.pipelines.set(code, created);
    return created;
  }

  /** Shapes of all layers in the order their weights are stored in the file: [input, output, kernel points]. */
  private static layerShapes(): [number, number, number][] {
    const encoder: [number, number, number][] = [[1, 4, 9], [4, 4, 9], [4, 4, 9], [4, 1, 16]];
    const blocks = WIDTHS.flatMap((width, i): [number, number, number][] => {
      const groups = width / 4;
      const middle = Math.ceil(groups / 2);
      const input = i ? NEXT_GATHER_GROUPS : FIRST_GATHER_GROUPS;
      const residual = range(RESIDUAL_LAYERS).map((): [number, number, number] => [groups, groups, 9]);
      return [[input, middle, 9], [middle, groups, 9], ...residual, [groups, BLOCK_OUTPUT_GROUPS, 16]];
    });
    return [...encoder, ...blocks];
  }

  private static splitWeights(data: ArrayBuffer): LayerValues[] {
    const values = new Float16Array(data);
    let offset = 0;
    const take = (count: number) => values.subarray(offset, (offset += count));
    const layers = MotionNetwork.layerShapes().map(([input, output, points]) => ({
      weights: take(input * output * points * 16),
      biases: take(output * 4),
    }));
    if (offset !== values.length) throw new Error("The network weights file has the wrong size");
    return layers;
  }

  /** The last block estimates only the shift and the mask, nothing reads its other outputs. */
  private outputLayers(block: number) {
    return isLast(block) ? BLOCK_LAYERS.mask + 1 : BLOCK_LAYERS.extraB + 1;
  }

  private outputViews(texture: GPUTexture, block: number): BlockOutput {
    const view = (layer: number) =>
      texture.createView({ dimension: "2d", baseArrayLayer: Math.min(layer, this.outputLayers(block) - 1), arrayLayerCount: 1 });
    const { flow, mask, extraA, extraB } = BLOCK_LAYERS;
    return { flow: view(flow), mask: view(mask), extraA: view(extraA), extraB: view(extraB) };
  }

  private buffer(size: number, usage: GPUBufferUsageFlags): GPUBuffer {
    const buffer = this.device.createBuffer({ size, usage });
    this.buffers.push(buffer);
    return buffer;
  }

  /** A texture between two layers, with a border that stays zero. */
  private features({ width, height }: Grid, groups: number): GPUTexture {
    return this.texture({ width: width + 2, height: height + 2 }, groups);
  }

  /** The same for a layer with stride 2: every 2×2 pixels lie in one point. */
  private foldedFeatures(grid: Grid, groups: number): GPUTexture {
    return this.features(shrink(grid, 2), groups * 4);
  }

  private texture({ width, height }: Grid, layers = 1): GPUTexture {
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    const created = this.device.createTexture({ size: [width, height, layers], format: WORK_FORMAT, usage });
    this.textures.push(created);
    return created;
  }

  private bind(pipeline: GPUComputePipeline | GPURenderPipeline, resources: GPUBindingResource[]) {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: resources.map((resource, binding) => ({ binding, resource })),
    });
  }

  private run(encoder: GPUCommandEncoder, label: string, steps: Step[]) {
    const pass = encoder.beginComputePass({ label });
    for (const { pipeline, bindings, workgroups } of steps) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      pass.dispatchWorkgroups(...workgroups);
    }
    pass.end();
  }
}
