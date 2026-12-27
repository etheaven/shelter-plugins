import assert from "node:assert/strict";
import { test } from "node:test";
import { describeGpu, describeReport } from "../../plugins/stream-upscaler/src/describe.ts";
import type { FrameReport } from "../../plugins/stream-upscaler/src/overlay.ts";

const report: FrameReport = {
  gpu: "nvidia lovelace",
  method: "podrobná sieť",
  source: { width: 1280, height: 720 },
  output: { width: 1920, height: 1080 },
  sourceRate: 30,
  shownRate: 60,
  skipped: 0,
  overloaded: false,
  compared: false,
};

test("bežný stav povie kartu, spôsob, rozlíšenie a snímky", () => {
  assert.equal(describeReport(report), "nvidia lovelace · podrobná sieť · 1280×720 → 1920×1080 · 30 → 60 fps");
});

test("pri porovnaní povie, ktorá strana je ktorá, a problémy pridá na koniec", () => {
  const text = describeReport({ ...report, compared: true, skipped: 4, overloaded: true });
  assert.match(text, /^Vľavo pôvodný obraz, vpravo upscalovaný · nvidia/);
  assert.match(text, /vynechané 4 · GPU nestíha, medzisnímky sú na chvíľu vypnuté$/);
});

test("karta má pri mene čas, až keď je zmeraný", () => {
  assert.equal(describeGpu({ name: "nvidia lovelace", milliseconds: null }), "nvidia lovelace");
  assert.equal(describeGpu({ name: "nvidia lovelace", milliseconds: 9.94 }), "nvidia lovelace (9.9 ms)");
});
