import assert from "node:assert/strict";
import { test } from "node:test";
import { fastestRound } from "../../plugins/stream-upscaler/src/benchmark.ts";

/** Karta, ktorej kolo trvá podľa toho, ako dlho už pracuje. */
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

test("pomalý začiatok karty v úspornom režime výsledok nepokazí", async () => {
  const card = fakeCard((elapsed) => (elapsed < 400 ? 20 : 6));
  assert.equal(await fastestRound(card.run, card.now), 6);
});

test("pomalá karta sa nemeria zbytočne dlho", async () => {
  const card = fakeCard(() => 60);
  assert.equal(await fastestRound(card.run, card.now), 60);
  assert.equal(card.rounds(), 3);
});
