/** Trojuholník cez celé plátno, spoločný pre všetky vykresľovacie prechody. */
export const FULLSCREEN_VERTEX = /* wgsl */ `
@vertex fn vertexMain(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let corners = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(corners[i], 0.0, 1.0);
}`;

/**
 * Načítanie pixelu so zopakovaním okraja. Štvrtý kanál hovorí, nakoľko sa má miesto doostrovať:
 * 1 všade okrem textu, ktorý už ostrý nakreslila sieť.
 */
export const LOAD_CLAMPED = /* wgsl */ `
fn loadAll(image: texture_2d<f32>, p: vec2i) -> vec4f {
  return textureLoad(image, clamp(p, vec2i(0), vec2i(textureDimensions(image)) - 1), 0);
}
fn loadClamped(image: texture_2d<f32>, p: vec2i) -> vec3f { return loadAll(image, p).rgb; }
fn luma(c: vec3f) -> f32 { return 0.5 * c.r + c.g + 0.5 * c.b; }`;

/** Spoločné typy výpočtových shaderov. Polovičná presnosť je na väčšine kariet rýchlejšia. */
export const prelude = (halfPrecision: boolean) => {
  const scalar = halfPrecision ? "f16" : "f32";
  return `${halfPrecision ? "enable f16;" : ""}
alias F = ${scalar};
alias V = vec4<${scalar}>;
alias M = mat4x4<${scalar}>;`;
};
