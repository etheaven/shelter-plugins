import { FULLSCREEN_VERTEX, LOAD_CLAMPED } from "./common.ts";

const BRIGHTNESS = /* wgsl */ `
fn brightness(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }`;

/**
 * AMD FidelityFX Super Resolution 1.0, ported to WGSL. The original code is under the MIT license.
 * EASU upscales along edges, RCAS then sharpens without bright halos.
 */
export const EASU = /* wgsl */ `${FULLSCREEN_VERTEX}${LOAD_CLAMPED}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<uniform> outputSize: vec2f;

struct Edge { direction: vec2f, strength: f32 }

fn edge(weight: f32, up: f32, left: f32, center: f32, right: f32, down: f32) -> Edge {
  let dx = right - left;
  let dy = down - up;
  let sx = saturate(abs(dx) / max(max(abs(right - center), abs(center - left)), 1e-5));
  let sy = saturate(abs(dy) / max(max(abs(down - center), abs(center - up)), 1e-5));
  return Edge(vec2f(dx, dy) * weight, (sx * sx + sy * sy) * weight);
}

fn tapWeight(offset: vec2f, direction: vec2f, stretch: vec2f, lobe: f32, limit: f32) -> f32 {
  let v = vec2f(dot(offset, direction), dot(offset, vec2f(-direction.y, direction.x))) * stretch;
  let d = min(dot(v, v), limit);
  let base = 0.4 * d - 1.0;
  let window = lobe * d - 1.0;
  return (1.5625 * base * base - 0.5625) * window * window;
}

@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let center = position.xy * vec2f(textureDimensions(source)) / outputSize - 0.5;
  let origin = vec2i(floor(center));
  let f = center - floor(center);
  // Twelve neighbouring pixels, in order: b c / e f g h / i j k l / n o
  var offsets = array<vec2i, 12>(
    vec2i(0, -1), vec2i(1, -1), vec2i(-1, 0), vec2i(0, 0), vec2i(1, 0), vec2i(2, 0),
    vec2i(-1, 1), vec2i(0, 1), vec2i(1, 1), vec2i(2, 1), vec2i(0, 2), vec2i(1, 2));
  var color: array<vec4f, 12>;
  var l: array<f32, 12>;
  for (var i = 0; i < 12; i++) {
    color[i] = loadAll(source, origin + offsets[i]);
    l[i] = luma(color[i].rgb);
  }
  let s = edge((1.0 - f.x) * (1.0 - f.y), l[0], l[2], l[3], l[4], l[7]);
  let t = edge(f.x * (1.0 - f.y), l[1], l[3], l[4], l[5], l[8]);
  let u = edge((1.0 - f.x) * f.y, l[3], l[6], l[7], l[8], l[10]);
  let v = edge(f.x * f.y, l[4], l[7], l[8], l[9], l[11]);
  var direction = s.direction + t.direction + u.direction + v.direction;
  let lengthSquared = dot(direction, direction);
  direction = select(direction * inverseSqrt(max(lengthSquared, 1e-9)), vec2f(1.0, 0.0), lengthSquared < 1.0 / 32768.0);
  let half = 0.5 * (s.strength + t.strength + u.strength + v.strength);
  let strength = half * half;
  let diagonal = 1.0 / max(abs(direction.x), abs(direction.y));
  let stretch = vec2f(1.0 + (diagonal - 1.0) * strength, 1.0 - 0.5 * strength);
  let lobe = 0.5 - 0.29 * strength;
  var sum = vec4f(0.0);
  var total = 0.0;
  for (var i = 0; i < 12; i++) {
    let w = tapWeight(vec2f(offsets[i]) - f, direction, stretch, lobe, 1.0 / lobe);
    sum += color[i] * w;
    total += w;
  }
  let low = min(min(color[3], color[4]), min(color[7], color[8]));
  let high = max(max(color[3], color[4]), max(color[7], color[8]));
  return clamp(sum / total, low, high);
}`;

/** The picture with the surroundings is this many times smaller. */
export const SURROUNDINGS_SCALE = 4;
/** Twelve points in a spiral, 4 to 26 pixels from the centre. */
const SPIRAL = Array.from({ length: 12 }, (_, i) => {
  const [angle, radius] = [i * 2.4, 4 + 2 * i];
  return `vec2f(${(Math.cos(angle) * radius).toFixed(4)}, ${(Math.sin(angle) * radius).toFixed(4)})`;
});

/** Average brightness of the wider surroundings. It changes slowly, so a small picture is enough. */
export const SURROUNDINGS = /* wgsl */ `${FULLSCREEN_VERTEX}${BRIGHTNESS}
@group(0) @binding(0) var original: texture_2d<f32>;
@group(0) @binding(1) var linearSampler: sampler;
@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(original));
  let center = position.xy * ${SURROUNDINGS_SCALE}.0;
  var around = 0.0;
  for (var i = 0; i < ${SPIRAL.length}; i++) {
    for (var corner = 0; corner < 4; corner++) {
      // Each sample lies between four pixels, together they cover a 4×4 square.
      let offset = vec2f(f32(corner & 1), f32(corner >> 1)) * 2.0 - 1.0;
      around += brightness(textureSampleLevel(original, linearSampler, (center + round(spiral[i]) + offset) / size, 0.0).rgb);
    }
  }
  return vec4f(around / ${SPIRAL.length * 4}.0);
}
const spiral = array<vec2f, ${SPIRAL.length}>(${SPIRAL.join(", ")});`;

/** Sharpens everything except text, optionally with the original picture in the left half for comparison. */
export const SHARPEN = /* wgsl */ `${FULLSCREEN_VERTEX}${LOAD_CLAMPED}${BRIGHTNESS}
struct Settings { outputSize: vec2f, sharpness: f32, split: f32, vivid: f32 }
/** Half the width of the dividing line in pixels. */
const LINE = 2.0;
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var original: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var<uniform> settings: Settings;
@group(0) @binding(4) var surroundings: texture_2d<f32>;

fn sharpen(p: vec2i) -> vec3f {
  let all = loadAll(image, p);
  let center = all.rgb;
  let up = loadClamped(image, p + vec2i(0, -1));
  let left = loadClamped(image, p + vec2i(-1, 0));
  let right = loadClamped(image, p + vec2i(1, 0));
  let down = loadClamped(image, p + vec2i(0, 1));
  let low = min(min(up, left), min(right, down));
  let high = max(max(up, left), max(right, down));
  let hitLow = min(low, center) / max(4.0 * high, vec3f(1e-5));
  let hitHigh = (1.0 - max(high, center)) / min(4.0 * low - 4.0, vec3f(-1e-5));
  let limit = max(-hitLow, hitHigh);
  let around = 0.25 * (luma(up) + luma(left) + luma(right) + luma(down));
  let range = luma(max(high, center) - min(low, center));
  let noise = 1.0 - 0.5 * saturate(abs(around - luma(center)) / max(range, 1e-5));
  let lobe = max(-0.1875, min(max(limit.r, max(limit.g, limit.b)), 0.0)) * settings.sharpness * all.a * noise;
  return saturate((lobe * (up + left + right + down) + center) / (4.0 * lobe + 1.0));
}

/** Emphasises the difference from the wider surroundings and brings out mostly the dull colours. */
fn enliven(color: vec3f, uv: vec2f) -> vec3f {
  let around = textureSampleLevel(surroundings, linearSampler, uv, 0.0).r;
  let level = brightness(color);
  let detail = clamp(level - around, -0.2, 0.2) * (1.0 - 0.5 * abs(2.0 * level - 1.0));
  let contrasted = saturate(color + detail * settings.vivid * 0.6);
  let spread = max(contrasted.r, max(contrasted.g, contrasted.b)) - min(contrasted.r, min(contrasted.g, contrasted.b));
  return saturate(mix(vec3f(brightness(contrasted)), contrasted, 1.0 + settings.vivid * 0.6 * (1.0 - spread)));
}

@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  if (settings.split > 0.0) {
    let border = settings.split * settings.outputSize.x;
    if (position.x < border - LINE) {
      return vec4f(textureSampleLevel(original, linearSampler, position.xy / settings.outputSize, 0.0).rgb, 1.0);
    }
    if (position.x < border + LINE) { return vec4f(1.0); }
  }
  return vec4f(enliven(sharpen(vec2i(position.xy)), position.xy / settings.outputSize), 1.0);
}`;
