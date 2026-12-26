import assert from "node:assert/strict";
import { test } from "node:test";
import { NetworkPolicy, SmoothPolicy } from "../../plugins/stream-upscaler/src/interpolation/policy.ts";

const normal = { mode: "auto", sourceRate: 30, refreshRate: 60, milliseconds: 15, now: 0 } as const;

test("auto dopĺňa 30 snímok, ale 60 už nechá tak", () => {
  assert.equal(new SmoothPolicy().decide(normal), true);
  assert.equal(new SmoothPolicy().decide({ ...normal, sourceRate: 60, refreshRate: 144 }), false);
});

test("max dopĺňa aj 60 snímok, keď ich displej vie ukázať", () => {
  assert.equal(new SmoothPolicy().decide({ ...normal, mode: "max", sourceRate: 60, refreshRate: 144, milliseconds: 8 }), true);
  assert.equal(new SmoothPolicy().decide({ ...normal, mode: "max", sourceRate: 60, refreshRate: 60 }), false);
});

test("vypnutý režim a takmer stojaci obraz nič nedopĺňajú", () => {
  assert.equal(new SmoothPolicy().decide({ ...normal, mode: "off" }), false);
  assert.equal(new SmoothPolicy().decide({ ...normal, sourceRate: 5 }), false);
});

test("pri trvalom preťažení sa na minútu vypne, krátky výkyv nevadí", () => {
  const policy = new SmoothPolicy();
  const slow = { ...normal, milliseconds: 31 };
  assert.equal(policy.decide({ ...slow, now: 0 }), true);
  assert.equal(policy.decide({ ...normal, now: 1000 }), true);
  assert.equal(policy.decide({ ...slow, now: 2000 }), true);
  assert.equal(policy.decide({ ...slow, now: 3600 }), false);
  assert.equal(policy.isBlocked(3700), true);
  assert.equal(policy.decide({ ...normal, now: 30_000 }), false);
  assert.equal(policy.decide({ ...normal, now: 64_000 }), true);
});

test("pri opakovanom preťažení skúša znova čoraz zriedkavejšie", () => {
  const policy = new SmoothPolicy();
  const slow = { ...normal, milliseconds: 40 };
  /** Preťaží kartu od času `now` a vráti, kedy sa najbližšie pokúsi znova. */
  const overload = (now: number) => {
    assert.equal(policy.decide({ ...slow, now }), true);
    assert.equal(policy.decide({ ...slow, now: now + 1600 }), false);
    let next = now + 1600;
    while (policy.isBlocked(next)) next += 1000;
    return next - now - 1600;
  };
  assert.equal(overload(0), 60_000);
  assert.equal(overload(100_000), 120_000);
  assert.equal(overload(300_000), 240_000);
  assert.equal(overload(700_000), 480_000);
  assert.equal(overload(1_400_000), 600_000);
  assert.equal(overload(2_300_000), 600_000);
});

/** Pustí snímky rýchlosťou 30 za sekundu, z každých štyroch sa `skipped` vynechá. Vráti čas poslednej. */
function play(policy: NetworkPolicy, from: number, seconds: number, skipped: number) {
  let now = from;
  for (let i = 0; i < seconds * 30; i++) policy.record(i % 4 < skipped, (now = from + (i * 1000) / 30));
  return now;
}

test("ojedinelé vynechané snímky podrobnú sieť nevypnú", () => {
  const policy = new NetworkPolicy();
  policy.record(true, 0);
  assert.equal(policy.isResting(play(policy, 100, 20, 0)), false);
});

test("keď karta sústavne vynecháva snímky, na minútu oddýchne s ľahkou sieťou a potom skúsi znova", () => {
  const policy = new NetworkPolicy();
  const now = play(policy, 0, 4, 2);
  assert.equal(policy.isResting(now), true);
  assert.equal(policy.isResting(now + 61_000), false);
});

test("krátke zaseknutie nestačí, treba aspoň sekundu záznamu", () => {
  const policy = new NetworkPolicy();
  assert.equal(policy.isResting(play(policy, 0, 0.5, 4)), false);
});

test("opakovaný neúspech predlžuje oddych podrobnej siete", () => {
  const policy = new NetworkPolicy();
  const first = play(policy, 0, 4, 2);
  assert.equal(policy.isResting(first + 61_000), false);
  const second = play(policy, first + 61_000, 4, 2);
  assert.equal(policy.isResting(second + 61_000), true);
  assert.equal(policy.isResting(second + 121_000), false);
});
