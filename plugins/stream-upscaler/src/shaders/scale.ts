import { FULLSCREEN_VERTEX, LOAD_CLAMPED } from "./common.ts";
import { OUTPUT_PIXELS } from "./weights.ts";

/** Copies a video frame into a regular texture, so the YUV conversion happens only once. */
export const COPY_VIDEO = /* wgsl */ `${FULLSCREEN_VERTEX}
@group(0) @binding(0) var frame: texture_external;
@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  return vec4f(textureLoad(frame, vec2i(position.xy)).rgb, 1.0);
}`;

/** The network enlarges two input pixels to three. */
const SCALE = OUTPUT_PIXELS / 2;

const CATMULL_ROM = /* wgsl */ `
fn catmullRom(x: f32) -> f32 {
  let t = abs(x);
  if (t >= 2.0) { return 0.0; }
  if (t <= 1.0) { return (1.5 * t - 2.5) * t * t + 1.0; }
  return ((-0.5 * t + 2.5) * t - 4.0) * t + 2.0;
}`;

/** Network output: 1.5× bicubic upscaling plus a correction. Every 3×3 pixels have their correction in one texture point. */
export const COMBINE = /* wgsl */ `${FULLSCREEN_VERTEX}${LOAD_CLAMPED}${CATMULL_ROM}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var fixes: texture_2d_array<f32>;
fn channel(block: vec2i, index: i32) -> f32 { return textureLoad(fixes, block, index / 4, 0)[index % 4]; }
@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let center = position.xy / ${SCALE} - 0.5;
  let base = vec2i(floor(center));
  let f = center - floor(center);
  var color = vec3f(0.0);
  for (var y = -1; y <= 2; y++) {
    for (var x = -1; x <= 2; x++) {
      color += loadClamped(source, base + vec2i(x, y)) * catmullRom(f.x - f32(x)) * catmullRom(f.y - f32(y));
    }
  }
  let pixel = vec2i(position.xy);
  let block = min(pixel / ${OUTPUT_PIXELS}, vec2i(textureDimensions(fixes)) - 1);
  let cell = pixel % ${OUTPUT_PIXELS};
  let i = cell.x + ${OUTPUT_PIXELS} * cell.y;
  let fix = vec3f(channel(block, i), channel(block, 9 + i), channel(block, 18 + i));
  let text = 1.0 / (1.0 + exp(-channel(block, 27)));
  return vec4f(saturate(color + fix), 1.0 - text);
}`;

/** Smooth downscaling, for when the window is smaller than the network's output. */
export const DOWNSCALE = /* wgsl */ `${FULLSCREEN_VERTEX}${LOAD_CLAMPED}${CATMULL_ROM}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> outputSize: vec2f;
@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let ratio = vec2f(textureDimensions(source)) / outputSize;
  let center = position.xy * ratio - 0.5;
  let first = vec2i(ceil(center - 2.0 * ratio));
  let last = vec2i(floor(center + 2.0 * ratio));
  var color = vec4f(0.0);
  var total = 0.0;
  for (var y = first.y; y <= last.y; y++) {
    let wy = catmullRom((center.y - f32(y)) / ratio.y);
    for (var x = first.x; x <= last.x; x++) {
      let w = wy * catmullRom((center.x - f32(x)) / ratio.x);
      color += loadAll(source, vec2i(x, y)) * w;
      total += w;
    }
  }
  return saturate(color / total);
}`;
