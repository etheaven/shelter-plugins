import assert from "node:assert/strict";
import { test } from "node:test";
import { fastestRound } from "../../plugins/stream-upscaler/src/benchmark.ts";

/** A card whose round time depends on how long it has been working. */
function fakeCard(milliseconds: (elapsed: number) => number) {
  let now = 0;
  let rounds = 0;
  const run = async () => {
    const took = milliseconds(now);
    now += took * 10;
    rounds++;
    return took;
  };
  return { run, now: () => now, rounds: () => rounds };
}

test("a slow start of a card in power-saving mode does not spoil the result", async () => {
  const card = fakeCard((elapsed) => (elapsed < 400 ? 20 : 6));
  assert.equal(await fastestRound(card.run, card.now), 6);
});

test("a slow card is not measured longer than needed", async () => {
  const card = fakeCard(() => 60);
  assert.equal(await fastestRound(card.run, card.now), 60);
  assert.equal(card.rounds(), 3);
});
