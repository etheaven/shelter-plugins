import assert from "node:assert/strict";
import { test } from "node:test";
import { nearestRate } from "../../plugins/stream-upscaler/src/refresh-rate.ts";

test("určí frekvenciu displeja aj s nepresnými časmi a jedným zaseknutím", () => {
  assert.equal(nearestRate([16.6, 16.8, 16.7, 50, 16.6]), 60);
  assert.equal(nearestRate([6.9, 7, 6.9, 13.9, 6.95]), 144);
  assert.equal(nearestRate([8.3, 8.4, 8.3]), 120);
});
