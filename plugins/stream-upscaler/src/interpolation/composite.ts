import { FULLSCREEN_VERTEX } from "../shaders/common.ts";
import { flowSum, type Grid } from "./layers.ts";

/** Which pixels the average mismatch is computed from: every sixteenth in both directions. */
const CHECK_STEP = 16;
const CHECK_PRECISION = 1024;
/** How sharply it switches between the shifted and the still picture. Values measured on LoL with chat. */
const STILL_GAIN = 400;
const STILL_BIAS = 0.001;

const BINDINGS = (scales: number[]) => /* wgsl */ `
struct Settings { timestep: f32, sourceWidth: f32, sourceHeight: f32, split: f32 }
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var bilinear: sampler;
@group(0) @binding(2) var imageA: texture_2d<f32>;
@group(0) @binding(3) var imageB: texture_2d<f32>;
${scales.map((_, i) => `@group(0) @binding(${4 + i}) var flow${i}: texture_2d<f32>;`).join("\n")}
${flowSum(scales)}`;

/**
 * For every pixel, compares whether the frames match better with or without the shift. This keeps still text
 * over a moving game in place. It also computes the average mismatch, which reveals
 * a cut or a camera jump.
 */
export const comparisonShader = (full: Grid, scales: number[]) => /* wgsl */ `${BINDINGS(scales)}
@group(0) @binding(${4 + scales.length}) var<storage, read_write> disagreement: atomic<u32>;
@group(0) @binding(${5 + scales.length}) var advantage: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(imageA);
  if (any(id.xy >= size)) { return; }
  let source = vec2f(settings.sourceWidth, settings.sourceHeight);
  let p = vec2f(id.xy) + 0.5;
  let flow = totalFlow(p / vec2f(${full.width}.0, ${full.height}.0));
  let movedA = textureSampleLevel(imageA, bilinear, (p + flow.xy) / source, 0.0).rgb;
  let movedB = textureSampleLevel(imageB, bilinear, (p + flow.zw) / source, 0.0).rgb;
  let moved = dot(abs(movedA - movedB), vec3f(1.0 / 3.0));
  let still = dot(abs(textureLoad(imageA, id.xy, 0).rgb - textureLoad(imageB, id.xy, 0).rgb), vec3f(1.0 / 3.0));
  textureStore(advantage, id.xy, vec4f(moved - still, 0.0, 0.0, 0.0));
  if (all(id.xy % ${CHECK_STEP}u == vec2u(${CHECK_STEP / 2}u))) { atomicAdd(&disagreement, u32(moved * ${CHECK_PRECISION}.0)); }
}`;

/** Composes the in-between frame: shifts both upscaled frames along the motion and blends them by the mask. */
export const compositeShader = (full: Grid, scales: number[], maxDisagreement: number) => /* wgsl */ `${FULLSCREEN_VERTEX}
${BINDINGS(scales)}
@group(0) @binding(${4 + scales.length}) var mask: texture_2d<f32>;
@group(0) @binding(${5 + scales.length}) var<storage, read> disagreement: u32;
@group(0) @binding(${6 + scales.length}) var advantage: texture_2d<f32>;
@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let screen = position.xy / vec2f(textureDimensions(imageA));
  if (screen.x < settings.split) { return vec4f(textureSampleLevel(imageA, bilinear, screen, 0.0).rgb, 1.0); }
  let checked = floor(settings.sourceWidth / ${CHECK_STEP}.0) * floor(settings.sourceHeight / ${CHECK_STEP}.0);
  let average = f32(disagreement) / (${CHECK_PRECISION}.0 * checked);
  if (average > ${maxDisagreement}) { return vec4f(textureSampleLevel(imageB, bilinear, screen, 0.0).rgb, 1.0); }
  let source = vec2f(settings.sourceWidth, settings.sourceHeight);
  let p = screen * source;
  let uv = p / vec2f(${full.width}.0, ${full.height}.0);
  let flow = totalFlow(uv);
  let a = textureSampleLevel(imageA, bilinear, (p + flow.xy) / source, 0.0).rgb;
  let b = textureSampleLevel(imageB, bilinear, (p + flow.zw) / source, 0.0).rgb;
  let weight = 1.0 / (1.0 + exp(-textureSampleLevel(mask, bilinear, uv, 0.0).r));
  // Nine samples placed between pixels cover a 5×5 neighbourhood.
  var benefit = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      benefit += textureSampleLevel(advantage, bilinear, (p + vec2f(f32(x), f32(y)) * 1.6) / source, 0.0).r;
    }
  }
  let still = 1.0 / (1.0 + exp(-(benefit / 9.0 - ${STILL_BIAS}) * ${STILL_GAIN}.0));
  let unmoved = 0.5 * (textureSampleLevel(imageA, bilinear, screen, 0.0).rgb + textureSampleLevel(imageB, bilinear, screen, 0.0).rgb);
  return vec4f(mix(mix(b, a, weight), unmoved, still), 1.0);
}`;
