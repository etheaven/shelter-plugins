import assert from "node:assert/strict";
import { test } from "node:test";
import { limitConcurrency, Sequence, shadersAtOnce } from "../../plugins/stream-upscaler/src/workload.ts";

const pause = (milliseconds: number) => new Promise<void>((resolve) => setTimeout(resolve, milliseconds));

test("compiling shaders leaves most of the processor free", () => {
  assert.equal(shadersAtOnce(12), 3);
  assert.equal(shadersAtOnce(24), 6);
  assert.equal(shadersAtOnce(2), 1);
  assert.equal(shadersAtOnce(NaN), 1);
});

test("no more than the allowed number of tasks run at once, and all of them finish", async () => {
  const inTurn = limitConcurrency(3);
  let running = 0;
  let most = 0;
  const results = await Promise.all(
    Array.from({ length: 10 }, (_, i) =>
      inTurn(async () => {
        most = Math.max(most, ++running);
        await pause(i % 2 ? 1 : 3);
        running--;
        return i;
      }),
    ),
  );
  assert.equal(most, 3);
  assert.deepEqual(results, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
});

test("a failed task frees its slot for the next one", async () => {
  const inTurn = limitConcurrency(1);
  const failed = inTurn(async () => Promise.reject(new Error("shader")));
  const next = inTurn(async () => "done");
  await assert.rejects(failed, /shader/);
  assert.equal(await next, "done");
});

test("an urgent task overtakes those still waiting", async () => {
  const inTurn = limitConcurrency(1);
  const order: string[] = [];
  const job = (name: string) => async () => void order.push(name);
  await Promise.all([
    inTurn(job("detailed 1")),
    inTurn(job("detailed 2")),
    inTurn(job("detailed 3")),
    inTurn(job("interpolation"), true),
  ]);
  assert.deepEqual(order, ["detailed 1", "interpolation", "detailed 2", "detailed 3"]);
});

test("preparations do not overlap, so compiling the interpolation shaders does not spoil the card measurement", async () => {
  const events: string[] = [];
  const sequence = new Sequence();
  const job = (name: string) => async () => {
    events.push(`${name} started`);
    await pause(2);
    events.push(`${name} finished`);
  };
  sequence.add(job("interpolation setup"));
  await sequence.add(job("card test"));
  assert.deepEqual(events, [
    "interpolation setup started",
    "interpolation setup finished",
    "card test started",
    "card test finished",
  ]);
});

test("a preparation error reaches the caller, and the next one runs anyway", async () => {
  const sequence = new Sequence();
  const failed = sequence.add(async () => Promise.reject(new Error("it failed")));
  const next = sequence.add(async () => "done");
  await assert.rejects(failed, /it failed/);
  assert.equal(await next, "done");
});
