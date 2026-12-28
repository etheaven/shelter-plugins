import { lines, output, range, type Grid } from "./layers.ts";

/** Sum of the shifts from all blocks so far, at full resolution. */
export const flowSum = (scales: number[]) => /* wgsl */ `
fn totalFlow(uv: vec2f) -> vec4f {
  return ${scales.map((scale, i) => `textureSampleLevel(flow${i}, bilinear, uv, 0.0) * ${scale.toFixed(1)}`).join(" + ")};
}`;

export interface GatherSpec {
  /** Network size at full resolution (padded to a multiple of 128). */
  full: Grid;
  scale: number;
  /** Scales of the previous blocks. Empty for the first block. */
  previous: number[];
}

export const FIRST_GATHER_GROUPS = 4;
export const NEXT_GATHER_GROUPS = 7;
export const gatherGroups = ({ previous }: Pick<GatherSpec, "previous">) =>
  previous.length ? NEXT_GATHER_GROUPS : FIRST_GATHER_GROUPS;

/** Output pixels of one workgroup, always 4×4 when they are sampled in parts. */
const TILE = 4;
const tileOf = (inParts: boolean) => (inParts ? TILE : 2 * TILE);

export function gatherWorkgroups({ full, scale }: GatherSpec, inParts: boolean): [number, number, number] {
  const tile = tileOf(inParts);
  return [Math.ceil(full.width / scale / tile), Math.ceil(full.height / scale / tile), 1];
}

/**
 * Prepares the input of a block: frames and features shifted by the estimate so far. The first layer of a block has
 * stride 2, so the output is folded. Downscaling in the original network reads only the 2×2 centre pixels.
 * With `inParts` each of them has its own invocation. Some cards sample textures several times faster
 * when neighbouring invocations read neighbouring pixels.
 */
export function gatherShader(spec: GatherSpec, inParts: boolean): string {
  const { full, scale, previous } = spec;
  const count = previous.length;
  const texture = (binding: number, name: string) => `@group(0) @binding(${binding}) var ${name}: texture_2d<f32>;`;
  return `
struct Sample { colors: array<vec4f, 4>, flow: vec4f }
@group(0) @binding(0) var<uniform> settings: vec4f;
@group(0) @binding(1) var bilinear: sampler;
${["imageA", "imageB", "featuresA", "featuresB"].map((name, i) => texture(2 + i, name)).join("\n")}
${output(6, gatherGroups(spec), true)}
${lines(count, (i) => texture(7 + i, `flow${i}`))}
${count ? ["mask", "extraA", "extraB"].map((name, i) => texture(7 + count + i, name)).join("\n") : ""}
${count ? flowSum(previous) : ""}
const FULL = vec2f(${full.width}.0, ${full.height}.0);
fn sampleAt(p: vec2f) -> Sample {
  let imageSize = vec2f(textureDimensions(imageA));
  let flow = ${count ? "totalFlow(p / FULL)" : "vec4f(0.0)"};
  let a = textureSampleLevel(imageA, bilinear, (p + flow.xy) / imageSize, 0.0);
  let b = textureSampleLevel(imageB, bilinear, (p + flow.zw) / imageSize, 0.0);
  let fa = textureSampleLevel(featuresA, bilinear, (p + flow.xy) / FULL, 0.0);
  let fb = textureSampleLevel(featuresB, bilinear, (p + flow.zw) / FULL, 0.0);
  return Sample(array(vec4f(a.rgb, b.r), vec4f(b.gb, fa.rg), vec4f(fa.ba, fb.rg), vec4f(fb.ba, 0.0, 0.0)), flow);
}
/** Writes one channel group and the one four places further, which has the same invocation. */
fn writeGroups(cell: vec2i, part: u32, color: vec4f, flow: vec4f) {
  let uv = (vec2f(cell) + 0.5) * ${scale.toFixed(1)} / FULL;
  ${groupStores(scale, count > 0)}
}
${inParts ? sampledInParts(spec) : sampledAtOnce(spec)}`;
}

/** The outputs of the previous block change so slowly that one sample in the middle equals the average of four. */
const groupStores = (scale: number, hasPrevious: boolean) => `switch (part) {
    case 3u: { store(cell, 3u, vec4f(color.xy, settings.x, ${hasPrevious ? "textureSampleLevel(mask, bilinear, uv, 0.0).r" : "0.0"})); }
    ${hasPrevious ? `case 0u: { store(cell, 0u, color); store(cell, 4u, textureSampleLevel(extraA, bilinear, uv, 0.0)); }
    case 1u: { store(cell, 1u, color); store(cell, 5u, textureSampleLevel(extraB, bilinear, uv, 0.0)); }
    case 2u: { store(cell, 2u, color); store(cell, 6u, flow / ${scale.toFixed(1)}); }` : ""}
    default: { store(cell, part, color); }
  }`;

const sampledAtOnce = ({ full, scale }: GatherSpec) => `
@compute @workgroup_size(${tileOf(false)}, ${tileOf(false)}) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${full.width / scale}u || id.y >= ${full.height / scale}u) { return; }
  let corner = (vec2f(id.xy) + 0.5) * ${scale.toFixed(1)} - 0.5;
  ${lines(4, (k) => `let s${k} = sampleAt(corner + vec2f(${k & 1}.0, ${k >> 1}.0));`)}
  let flow = 0.25 * (${range(4).map((k) => `s${k}.flow`).join(" + ")});
  ${lines(4, (part) => `writeGroups(vec2i(id.xy), ${part}u, 0.25 * (${range(4).map((k) => `s${k}.colors[${part}]`).join(" + ")}), flow);`)}
}`;

const sampledInParts = ({ full, scale }: GatherSpec) => `
var<workgroup> samples: array<Sample, ${TILE * TILE * 4}>;
@compute @workgroup_size(4, ${TILE}, ${TILE})
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let cell = group.xy * ${TILE}u + local.yz;
  let part = local.x;
  let first = (local.z * ${TILE}u + local.y) * 4u;
  samples[first + part] = sampleAt((vec2f(cell) + 0.5) * ${scale.toFixed(1)} - 0.5 + vec2f(vec2u(part & 1u, part >> 1u)));
  workgroupBarrier();
  if (cell.x >= ${full.width / scale}u || cell.y >= ${full.height / scale}u) { return; }
  let color = 0.25 * (${range(4).map((k) => `samples[first + ${k}u].colors[part]`).join(" + ")});
  let flow = 0.25 * (${range(4).map((k) => `samples[first + ${k}u].flow`).join(" + ")});
  writeGroups(vec2i(cell), part, color, flow);
}`;
