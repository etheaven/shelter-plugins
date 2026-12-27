import assert from "node:assert/strict";
import { test } from "node:test";
import { Pacer, type Shot } from "../../plugins/stream-upscaler/src/interpolation/pacer.ts";

const INTERVAL = 1000 / 30;
const REFRESH = 1000 / 60;

/** Replays frame arrivals and asks what to show on every display refresh. */
function play(arrivals: number[], { latency = 10, interpolate = true } = {}) {
  const pacer = new Pacer();
  const shown: (Shot & { shownAt: number })[] = [];
  const pending = [...arrivals];
  for (let now = 0; now < arrivals[arrivals.length - 1] + 200; now += REFRESH) {
    while (pending.length && pending[0] <= now) pacer.push(pending.shift()!, latency, interpolate);
    const shot = pacer.take(now + REFRESH / 2);
    if (shot) shown.push({ ...shot, shownAt: now });
  }
  return { pacer, shown };
}
const steady = (count: number, jitter = 0) =>
  Array.from({ length: count }, (_, i) => 5 + i * INTERVAL + (jitter ? (((i * 7919) % 11) / 10 - 0.5) * 2 * jitter : 0));

test("turns 30 frames per second into 60 and alternates in-between and real frames", () => {
  const { shown } = play(steady(60));
  const settled = shown.filter(({ frame }) => frame > 8 && frame < 58);
  assert.equal(settled.length, 98);
  settled.forEach((shot, i) => assert.equal(shot.kind, i % 2 ? "frame" : "between"));
});

test("shows irregular arrivals evenly and in the right order", () => {
  const { shown } = play(steady(200, 8));
  const settled = shown.filter(({ frame }) => frame > 60 && frame < 196);
  const gaps = settled.slice(1).map((shot, i) => shot.shownAt - settled[i].shownAt);
  const smooth = gaps.filter((gap) => Math.abs(gap - REFRESH) < 1).length / gaps.length;
  assert.ok(smooth > 0.85, `only ${(smooth * 100).toFixed(0)}% smooth`);
  settled.slice(1).forEach((shot, i) => assert.ok(shot.frame >= settled[i].frame));
});

test("no in-between frame is computed after the stream got stuck", () => {
  const pacer = new Pacer();
  steady(20).forEach((now) => pacer.push(now, 10, true));
  assert.equal(pacer.push(20 * INTERVAL + 400, 10, true).between, false);
  assert.equal(pacer.push(21 * INTERVAL + 400, 10, true).between, true);
});

test("without interpolation it only passes on the real frames", () => {
  const { shown } = play(steady(40), { interpolate: false });
  assert.ok(shown.every(({ kind }) => kind === "frame"));
  assert.ok(shown.length >= 38);
});

test("old pictures are dropped when the display can't keep up", () => {
  const pacer = new Pacer();
  steady(10).forEach((now) => pacer.push(now, 10, true));
  const shot = pacer.take(10_000);
  assert.deepEqual([shot?.kind, shot?.frame], ["frame", 9]);
  assert.equal(pacer.take(10_000), null);
});

test("recognises a change from 30 to 60 frames per second within a quarter of a second", () => {
  const pacer = new Pacer();
  steady(60).forEach((now) => pacer.push(now, 10, true));
  for (let i = 1; i <= 15; i++) pacer.push(59 * INTERVAL + 5 + (i * INTERVAL) / 2, 10, true);
  assert.ok(Math.abs(pacer.interval! - INTERVAL / 2) < 1.5, `interval ${pacer.interval}`);
});

test("estimates the interval from arrivals and forgets it after a reset", () => {
  const { pacer } = play(steady(30, 5));
  assert.ok(Math.abs(pacer.interval! - INTERVAL) < 4);
  pacer.reset();
  assert.equal(pacer.interval, null);
});
