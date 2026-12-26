/** Binárne súbory balí Lune ako text base64 (pozri lune.config.js). */
declare module "*.bin" {
  const base64: string;
  export default base64;
}
