import assert from "node:assert/strict";
import { test } from "node:test";
import { limitConcurrency, Sequence, shadersAtOnce } from "../../plugins/stream-upscaler/src/workload.ts";

const pause = (milliseconds: number) => new Promise<void>((resolve) => setTimeout(resolve, milliseconds));

test("preklad shaderov nechá väčšinu procesora voľnú", () => {
  assert.equal(shadersAtOnce(12), 3);
  assert.equal(shadersAtOnce(24), 6);
  assert.equal(shadersAtOnce(2), 1);
  assert.equal(shadersAtOnce(NaN), 1);
});

test("naraz beží najviac povolený počet úloh a všetky dobehnú", async () => {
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

test("neúspešná úloha uvoľní miesto ďalšej", async () => {
  const inTurn = limitConcurrency(1);
  const failed = inTurn(async () => Promise.reject(new Error("shader")));
  const next = inTurn(async () => "hotovo");
  await assert.rejects(failed, /shader/);
  assert.equal(await next, "hotovo");
});

test("naliehavá úloha predbehne tie, ktoré ešte čakajú", async () => {
  const inTurn = limitConcurrency(1);
  const order: string[] = [];
  const job = (name: string) => async () => void order.push(name);
  await Promise.all([
    inTurn(job("podrobná 1")),
    inTurn(job("podrobná 2")),
    inTurn(job("podrobná 3")),
    inTurn(job("medzisnímky"), true),
  ]);
  assert.deepEqual(order, ["podrobná 1", "medzisnímky", "podrobná 2", "podrobná 3"]);
});

test("prípravy sa neprekrývajú, preto preklad medzisnímok nepokazí meranie karty", async () => {
  const events: string[] = [];
  const sequence = new Sequence();
  const job = (name: string) => async () => {
    events.push(`${name} začala`);
    await pause(2);
    events.push(`${name} skončila`);
  };
  sequence.add(job("príprava medzisnímok"));
  await sequence.add(job("skúška karty"));
  assert.deepEqual(events, [
    "príprava medzisnímok začala",
    "príprava medzisnímok skončila",
    "skúška karty začala",
    "skúška karty skončila",
  ]);
});

test("chyba prípravy príde tomu, kto ju zadal, a ďalšia ide aj tak", async () => {
  const sequence = new Sequence();
  const failed = sequence.add(async () => Promise.reject(new Error("nešlo to")));
  const next = sequence.add(async () => "hotovo");
  await assert.rejects(failed, /nešlo to/);
  assert.equal(await next, "hotovo");
});
