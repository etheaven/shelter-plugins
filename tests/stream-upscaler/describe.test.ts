import assert from "node:assert/strict";
import { test } from "node:test";
import { describeGpu, describeReport } from "../../plugins/stream-upscaler/src/describe.ts";
import type { FrameReport } from "../../plugins/stream-upscaler/src/overlay.ts";

const report: FrameReport = {
  gpu: "nvidia lovelace",
  method: "detailed network",
  source: { width: 1280, height: 720 },
  output: { width: 1920, height: 1080 },
  sourceRate: 30,
  shownRate: 60,
  skipped: 0,
  overloaded: false,
  compared: false,
};

test("the usual status names the card, method, resolution and frame rate", () => {
  assert.equal(describeReport(report), "nvidia lovelace · detailed network · 1280×720 → 1920×1080 · 30 → 60 fps");
});

test("a comparison says which side is which, and problems go at the end", () => {
  const text = describeReport({ ...report, compared: true, skipped: 4, overloaded: true });
  assert.match(text, /^Left: original, right: upscaled · nvidia/);
  assert.match(text, /4 skipped · GPU can't keep up, frame interpolation is paused$/);
});

test("the card's time appears next to its name only once it is measured", () => {
  const card = (milliseconds: Parameters<typeof describeGpu>[0]["milliseconds"]) => describeGpu({ name: "a card", milliseconds });
  assert.equal(card({ medium: null, detailed: null }), "a card");
  assert.equal(card({ medium: null, detailed: 9.94 }), "a card (9.9 ms)");
  assert.equal(card({ medium: null, detailed: 32.8 }), "a card (32.8 ms)");
  assert.equal(card({ medium: 12.9, detailed: 32.8 }), "a card (12.9 ms)");
  assert.equal(card({ medium: null, detailed: Infinity }), "a card");
});
