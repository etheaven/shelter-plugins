/** Lune bundles binary files as base64 text (see lune.config.js). */
declare module "*.bin" {
  const base64: string;
  export default base64;
}
