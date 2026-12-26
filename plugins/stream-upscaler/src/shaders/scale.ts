import { FULLSCREEN_VERTEX, LOAD_CLAMPED } from "./common.ts";

/** Skopíruje snímku z videa do bežnej textúry, prevod z YUV sa tak robí len raz. */
export const COPY_VIDEO = /* wgsl */ `${FULLSCREEN_VERTEX}
@group(0) @binding(0) var frame: texture_external;
@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  return vec4f(textureLoad(frame, vec2i(position.xy)).rgb, 1.0);
}`;

const CATMULL_ROM = /* wgsl */ `
fn catmullRom(x: f32) -> f32 {
  let t = abs(x);
  if (t >= 2.0) { return 0.0; }
  if (t <= 1.0) { return (1.5 * t - 2.5) * t * t + 1.0; }
  return ((-0.5 * t + 2.5) * t - 4.0) * t + 2.0;
}`;

/** Pri plnej sile sa strácajú tenké ťahy malých písmen. Hodnota je z merania čitateľnosti cez OCR. */
const FIX_STRENGTH = 0.75;

/** Dvojnásobné zväčšenie: bikubika plus oprava zo siete. */
export const COMBINE = /* wgsl */ `${FULLSCREEN_VERTEX}${LOAD_CLAMPED}${CATMULL_ROM}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var fixes: texture_2d_array<f32>;
@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let center = position.xy * 0.5 - 0.5;
  let base = vec2i(floor(center));
  let f = center - floor(center);
  var color = vec3f(0.0);
  for (var y = -1; y <= 2; y++) {
    for (var x = -1; x <= 2; x++) {
      color += loadClamped(source, base + vec2i(x, y)) * catmullRom(f.x - f32(x)) * catmullRom(f.y - f32(y));
    }
  }
  let pixel = vec2i(position.xy);
  let cell = pixel / 2;
  let i = (pixel.x & 1) + 2 * (pixel.y & 1);
  let fix = vec3f(textureLoad(fixes, cell, 0, 0)[i], textureLoad(fixes, cell, 1, 0)[i], textureLoad(fixes, cell, 2, 0)[i]);
  return vec4f(saturate(color + fix * ${FIX_STRENGTH}), 1.0);
}`;

/** Zmenšenie s vyhladením, keď je okno menšie než dvojnásobok zdroja. */
export const DOWNSCALE = /* wgsl */ `${FULLSCREEN_VERTEX}${LOAD_CLAMPED}${CATMULL_ROM}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> outputSize: vec2f;
@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let ratio = vec2f(textureDimensions(source)) / outputSize;
  let center = position.xy * ratio - 0.5;
  let first = vec2i(ceil(center - 2.0 * ratio));
  let last = vec2i(floor(center + 2.0 * ratio));
  var color = vec3f(0.0);
  var total = 0.0;
  for (var y = first.y; y <= last.y; y++) {
    let wy = catmullRom((center.y - f32(y)) / ratio.y);
    for (var x = first.x; x <= last.x; x++) {
      let w = wy * catmullRom((center.x - f32(x)) / ratio.x);
      color += loadClamped(source, vec2i(x, y)) * w;
      total += w;
    }
  }
  return vec4f(saturate(color / total), 1.0);
}`;
