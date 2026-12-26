import assert from "node:assert/strict";
import { test } from "node:test";
import { SmoothPolicy } from "../../plugins/stream-upscaler/src/interpolation/policy.ts";

const normal = { mode: "auto", sourceRate: 30, refreshRate: 60, milliseconds: 15, now: 0, lighten: () => false } as const;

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

test("pred vypnutím medzisnímok najprv odľahčí zväčšovanie", () => {
  const policy = new SmoothPolicy();
  let steps = 1;
  const slow = { ...normal, milliseconds: 31, lighten: () => steps-- > 0 };
  assert.equal(policy.decide({ ...slow, now: 0 }), true);
  assert.equal(policy.decide({ ...slow, now: 1600 }), true);
  assert.equal(policy.isBlocked(1700), false);
  assert.equal(policy.decide({ ...slow, now: 1700 }), true);
  assert.equal(policy.decide({ ...slow, now: 3300 }), false);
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
