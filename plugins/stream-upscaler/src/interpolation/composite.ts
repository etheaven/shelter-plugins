import { FULLSCREEN_VERTEX } from "../shaders/common.ts";
import { flowSum } from "./gather.ts";
import type { Grid } from "./layers.ts";

/** Which pixels the average mismatch is computed from: every sixteenth in both directions. */
const CHECK_STEP = 16;
const CHECK_PRECISION = 1024;
/** How sharply it switches between the shifted and the still picture. Values measured on LoL with chat. */
const STILL_GAIN = 400;
const STILL_BIAS = 0.001;

const SETTINGS = "struct Settings { timestep: f32, sourceWidth: f32, sourceHeight: f32, split: f32 }";

/**
 * For every pixel, compares whether the frames match better with or without the shift. This keeps still text
 * over a moving game in place. It also computes the average mismatch, which reveals a cut or a camera jump,
 * and joins the shifts from all blocks, so that the final picture needs only one sample of them.
 */
export const comparisonShader = (full: Grid, scales: number[]) => /* wgsl */ `
${SETTINGS}
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var bilinear: sampler;
@group(0) @binding(2) var imageA: texture_2d<f32>;
@group(0) @binding(3) var imageB: texture_2d<f32>;
@group(0) @binding(4) var mask: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> disagreement: atomic<u32>;
@group(0) @binding(6) var motion: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var advantage: texture_storage_2d<rgba16float, write>;
${scales.map((_, i) => `@group(0) @binding(${8 + i}) var flow${i}: texture_2d<f32>;`).join("\n")}
${flowSum(scales)}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(imageA);
  if (any(id.xy >= size)) { return; }
  let source = vec2f(settings.sourceWidth, settings.sourceHeight);
  let p = vec2f(id.xy) + 0.5;
  let uv = p / vec2f(${full.width}.0, ${full.height}.0);
  let flow = totalFlow(uv);
  let movedA = textureSampleLevel(imageA, bilinear, (p + flow.xy) / source, 0.0).rgb;
  let movedB = textureSampleLevel(imageB, bilinear, (p + flow.zw) / source, 0.0).rgb;
  let moved = dot(abs(movedA - movedB), vec3f(1.0 / 3.0));
  let still = dot(abs(textureLoad(imageA, id.xy, 0).rgb - textureLoad(imageB, id.xy, 0).rgb), vec3f(1.0 / 3.0));
  textureStore(motion, id.xy, flow);
  textureStore(advantage, id.xy, vec4f(moved - still, textureSampleLevel(mask, bilinear, uv, 0.0).r, 0.0, 0.0));
  if (all(id.xy % ${CHECK_STEP}u == vec2u(${CHECK_STEP / 2}u))) { atomicAdd(&disagreement, u32(moved * ${CHECK_PRECISION}.0)); }
}`;

/** Averages the comparison over a 5×5 neighbourhood. Nine samples placed between pixels cover it. */
export const STILLNESS = /* wgsl */ `
@group(0) @binding(0) var bilinear: sampler;
@group(0) @binding(1) var advantage: texture_2d<f32>;
@group(0) @binding(2) var stillness: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(advantage);
  if (any(id.xy >= size)) { return; }
  var benefit = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      benefit += textureSampleLevel(advantage, bilinear, (vec2f(id.xy) + 0.5 + vec2f(f32(x), f32(y)) * 1.6) / vec2f(size), 0.0).r;
    }
  }
  textureStore(stillness, id.xy, vec4f(benefit / 9.0, textureLoad(advantage, id.xy, 0).g, 0.0, 0.0));
}`;

/** Composes the in-between frame: shifts both upscaled frames along the motion and blends them by the mask. */
export const compositeShader = (maxDisagreement: number) => /* wgsl */ `${FULLSCREEN_VERTEX}
${SETTINGS}
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var bilinear: sampler;
@group(0) @binding(2) var imageA: texture_2d<f32>;
@group(0) @binding(3) var imageB: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> disagreement: u32;
@group(0) @binding(5) var motion: texture_2d<f32>;
@group(0) @binding(6) var stillness: texture_2d<f32>;
@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let pixel = vec2i(position.xy);
  let screen = position.xy / vec2f(textureDimensions(imageA));
  if (screen.x < settings.split) { return vec4f(textureLoad(imageA, pixel, 0).rgb, 1.0); }
  let checked = floor(settings.sourceWidth / ${CHECK_STEP}.0) * floor(settings.sourceHeight / ${CHECK_STEP}.0);
  let average = f32(disagreement) / (${CHECK_PRECISION}.0 * checked);
  if (average > ${maxDisagreement}) { return vec4f(textureLoad(imageB, pixel, 0).rgb, 1.0); }
  let source = vec2f(settings.sourceWidth, settings.sourceHeight);
  let flow = textureSampleLevel(motion, bilinear, screen, 0.0);
  let choice = textureSampleLevel(stillness, bilinear, screen, 0.0).rg;
  let a = textureSampleLevel(imageA, bilinear, screen + flow.xy / source, 0.0).rgb;
  let b = textureSampleLevel(imageB, bilinear, screen + flow.zw / source, 0.0).rgb;
  let weight = 1.0 / (1.0 + exp(-choice.g));
  let still = 1.0 / (1.0 + exp(-(choice.r - ${STILL_BIAS}) * ${STILL_GAIN}.0));
  let unmoved = 0.5 * (textureLoad(imageA, pixel, 0).rgb + textureLoad(imageB, pixel, 0).rgb);
  return vec4f(mix(mix(b, a, weight), unmoved, still), 1.0);
}`;
