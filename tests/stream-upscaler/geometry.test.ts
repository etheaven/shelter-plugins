import assert from "node:assert/strict";
import { test } from "node:test";
import { centeredCorner, planOutput } from "../../plugins/stream-upscaler/src/geometry.ts";

const HD = { width: 1280, height: 720 };
const FULL_HD = { width: 1920, height: 1080 };
const upscaled = (width: number, height: number) => ({ output: { width, height }, enlarge: true });
const sharpened = (width: number, height: number) => ({ output: { width, height }, enlarge: false });

test("720p in full screen on a MacBook is drawn at the display's full resolution", () => {
  assert.deepEqual(planOutput(HD, { width: 1512, height: 982 }, 2, "contain"), upscaled(3024, 1701));
});

test("cover fills the whole area, contain fits inside it", () => {
  const box = { width: 1000, height: 1000 };
  assert.deepEqual(planOutput(HD, box, 2, "cover"), upscaled(3556, 2000));
  assert.deepEqual(planOutput(HD, box, 2, "contain"), upscaled(2000, 1125));
});

test("720p in a window on a 1080p monitor is cleaned up even without upscaling", () => {
  assert.deepEqual(planOutput(HD, { width: 1360, height: 765 }, 1, "contain"), upscaled(1360, 765));
  assert.deepEqual(planOutput(HD, { width: 640, height: 360 }, 2, "contain"), upscaled(1280, 720));
  assert.deepEqual(planOutput(HD, { width: 1000, height: 600 }, 1, "contain"), upscaled(1000, 563));
});

test("a small preview is skipped", () => {
  assert.equal(planOutput(HD, { width: 320, height: 180 }, 1, "contain"), null);
  assert.equal(planOutput(HD, { width: 600, height: 337 }, 1, "contain"), null);
});

test("a larger source is upscaled only when needed, otherwise at least sharpened", () => {
  assert.deepEqual(planOutput(FULL_HD, FULL_HD, 1, "contain"), sharpened(1920, 1080));
  assert.deepEqual(planOutput(FULL_HD, { width: 1280, height: 720 }, 1, "contain"), sharpened(1280, 720));
  assert.deepEqual(planOutput(FULL_HD, { width: 1512, height: 851 }, 2, "contain"), upscaled(3024, 1701));
});

test("720p in a half-size window is only sharpened", () => {
  assert.deepEqual(planOutput(HD, { width: 800, height: 450 }, 1, "contain"), sharpened(800, 450));
});

test("the output never exceeds 4K", () => {
  assert.deepEqual(planOutput(HD, { width: 5120, height: 2880 }, 2, "contain"), upscaled(3840, 2160));
  const ultraHd = { width: 3840, height: 2160 };
  assert.deepEqual(planOutput(ultraHd, { width: 5120, height: 2880 }, 2, "contain"), sharpened(3840, 2160));
});

test("a source without a size or a hidden box plans nothing", () => {
  assert.equal(planOutput({ width: 0, height: 0 }, { width: 800, height: 600 }, 2, "contain"), null);
  assert.equal(planOutput({ width: 2, height: 2 }, { width: 800, height: 600 }, 2, "contain"), null);
  assert.equal(planOutput(HD, { width: 0, height: 0 }, 2, "contain"), null);
});

test("the picture starts on a whole display pixel even when the video has a fractional position", () => {
  const boxes = [
    { left: 12.3, top: 7.6, width: 1400.4, height: 787.7 },
    { left: 33.5, top: 20.5, width: 1333.33, height: 750 },
    { left: 0, top: 0, width: 1601, height: 800 },
  ];
  for (const ratio of [1, 1.25, 1.5, 2])
    for (const box of boxes) {
      const { output } = planOutput(HD, box, ratio, "contain")!;
      const { left, top } = centeredCorner(output, box, ratio);
      for (const [corner, start, length, pixels] of [
        [left, box.left, box.width, output.width],
        [top, box.top, box.height, output.height],
      ]) {
        const inPixels = corner * ratio;
        assert.ok(Math.abs(inPixels - Math.round(inPixels)) < 1e-6, `${inPixels}`);
        assert.ok(Math.abs(inPixels + pixels / 2 - (start + length / 2) * ratio) <= 0.5 + 1e-6);
      }
    }
});
