import assert from "node:assert/strict";
import { mock, test } from "node:test";
import { updateWhenIdle } from "../../plugins/stream-upscaler/src/self-update.ts";

test("updates only when nothing is being watched, and stays quiet once stopped", async () => {
  mock.timers.enable({ apis: ["setInterval"] });
  let idle = false;
  let updates = 0;
  const errors: unknown[] = [];
  const update = async () => {
    updates++;
    if (updates === 2) throw new Error("no internet");
  };
  const stop = updateWhenIdle({ isIdle: () => idle, update, onError: (error) => errors.push(error) });
  const halfHour = 30 * 60_000;

  mock.timers.tick(halfHour);
  assert.equal(updates, 0);
  idle = true;
  mock.timers.tick(halfHour * 2);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(updates, 2);
  assert.equal(errors.length, 1);
  stop();
  mock.timers.tick(halfHour);
  assert.equal(updates, 2);
  mock.timers.reset();
});
