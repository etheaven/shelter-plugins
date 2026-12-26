import { defineConfig } from "@uwu/lune";

export default defineConfig({
  // Váhy neurónových sietí sa zabalia priamo do pluginu ako text base64.
  input: { moduleTypes: { ".bin": "base64" } },
});
