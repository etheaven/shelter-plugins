import assert from "node:assert/strict";
import { test } from "node:test";
import { NetworkPolicy, SmoothPolicy } from "../../plugins/stream-upscaler/src/interpolation/policy.ts";

const normal = { mode: "auto", sourceRate: 30, refreshRate: 60, milliseconds: 15, now: 0 } as const;

test("auto fills in 30 frames but leaves 60 alone", () => {
  assert.equal(new SmoothPolicy().decide(normal), true);
  assert.equal(new SmoothPolicy().decide({ ...normal, sourceRate: 60, refreshRate: 144 }), false);
});

test("max fills in 60 frames too, when the display can show them", () => {
  assert.equal(new SmoothPolicy().decide({ ...normal, mode: "max", sourceRate: 60, refreshRate: 144, milliseconds: 8 }), true);
  assert.equal(new SmoothPolicy().decide({ ...normal, mode: "max", sourceRate: 60, refreshRate: 60 }), false);
});

test("off and an almost still picture fill in nothing", () => {
  assert.equal(new SmoothPolicy().decide({ ...normal, mode: "off" }), false);
  assert.equal(new SmoothPolicy().decide({ ...normal, sourceRate: 5 }), false);
});

test("lasting overload turns it off for a minute, a short spike does not matter", () => {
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

test("repeated overload makes attempts less and less frequent", () => {
  const policy = new SmoothPolicy();
  const slow = { ...normal, milliseconds: 40 };
  /** Overloads the card from time `now` and returns when it will try again. */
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

/** Plays frames at 30 per second, `skipped` out of every four are skipped. Returns the time of the last one. */
function play(policy: NetworkPolicy, from: number, seconds: number, skipped: number) {
  let now = from;
  for (let i = 0; i < seconds * 30; i++) policy.record(i % 4 < skipped, (now = from + (i * 1000) / 30));
  return now;
}

test("occasional skipped frames do not turn off the detailed network", () => {
  const policy = new NetworkPolicy();
  policy.record(true, 0);
  assert.equal(policy.isResting(play(policy, 100, 20, 0)), false);
});

test("when the card keeps skipping frames, it rests with the light network for a minute and then tries again", () => {
  const policy = new NetworkPolicy();
  const now = play(policy, 0, 4, 2);
  assert.equal(policy.isResting(now), true);
  assert.equal(policy.isResting(now + 61_000), false);
});

test("a short hiccup is not enough, at least a second of history is needed", () => {
  const policy = new NetworkPolicy();
  assert.equal(policy.isResting(play(policy, 0, 0.5, 4)), false);
});

test("repeated failure makes the detailed network rest longer", () => {
  const policy = new NetworkPolicy();
  const first = play(policy, 0, 4, 2);
  assert.equal(policy.isResting(first + 61_000), false);
  const second = play(policy, first + 61_000, 4, 2);
  assert.equal(policy.isResting(second + 61_000), true);
  assert.equal(policy.isResting(second + 121_000), false);
});
