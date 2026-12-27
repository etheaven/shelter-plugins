import { defineConfig } from "@uwu/lune";

export default defineConfig({
  // The neural network weights are bundled straight into the plugin as base64 text.
  input: { moduleTypes: { ".bin": "base64" } },
});
