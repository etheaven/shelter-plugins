/** A triangle over the whole canvas, shared by all render passes. */
export const FULLSCREEN_VERTEX = /* wgsl */ `
@vertex fn vertexMain(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let corners = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(corners[i], 0.0, 1.0);
}`;

/**
 * Loads a pixel, repeating the edge. The fourth channel says how much the spot should be sharpened:
 * 1 everywhere except text, which the network has already drawn sharp.
 */
export const LOAD_CLAMPED = /* wgsl */ `
fn loadAll(image: texture_2d<f32>, p: vec2i) -> vec4f {
  return textureLoad(image, clamp(p, vec2i(0), vec2i(textureDimensions(image)) - 1), 0);
}
fn loadClamped(image: texture_2d<f32>, p: vec2i) -> vec3f { return loadAll(image, p).rgb; }
fn luma(c: vec3f) -> f32 { return 0.5 * c.r + c.g + 0.5 * c.b; }`;

/** Shared types of the compute shaders. Half precision is faster on most cards. */
export const prelude = (halfPrecision: boolean) => {
  const scalar = halfPrecision ? "f16" : "f32";
  return `${halfPrecision ? "enable f16;" : ""}
alias F = ${scalar};
alias V = vec4<${scalar}>;
alias M = mat4x4<${scalar}>;`;
};
