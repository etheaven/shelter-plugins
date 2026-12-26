export type SmoothMode = "off" | "auto" | "max";

interface Conditions {
  mode: SmoothMode;
  /** Snímky za sekundu, ktoré naozaj prichádzajú. */
  sourceRate: number;
  refreshRate: number;
  /** Čas GPU na jednu snímku vrátane medzisnímky. */
  milliseconds: number;
  now: number;
}

/** Pri menej snímkach ide skôr o prezentáciu alebo zaseknutý prenos než o hru. */
const MIN_SOURCE_RATE = 10;
/** Automatický režim dopĺňa len streamy, ktoré nemajú 60 snímok. */
const AUTO_MAX_SOURCE_RATE = 45;
/** Displej musí vedieť ukázať citeľne viac snímok, než prichádza. */
const MIN_GAIN = 1.4;
/** Koľko z času medzi snímkami smie GPU minúť, aby ostala rezerva pre Discord. */
const MAX_LOAD = 0.88;
const OVERLOAD_MS = 1500;
const FIRST_RETRY_MS = 60_000;
const MAX_RETRY_MS = 600_000;

/** Rozhoduje, či dopočítavať medzisnímky. Keď GPU nestíha, na chvíľu ich vypne, ostrý text má prednosť pred plynulosťou. */
export class SmoothPolicy {
  private overloadedSince: number | null = null;
  private blockedUntil = 0;
  /** Každý pokus na preťaženej karte obraz na chvíľu trhne, preto sa čas medzi nimi predlžuje. */
  private retryMs = FIRST_RETRY_MS;

  isBlocked(now: number) {
    return now < this.blockedUntil;
  }

  decide({ mode, sourceRate, refreshRate, milliseconds, now }: Conditions): boolean {
    if (mode === "off" || sourceRate < MIN_SOURCE_RATE || refreshRate < sourceRate * MIN_GAIN) return this.stop();
    if (mode === "auto" && sourceRate > AUTO_MAX_SOURCE_RATE) return this.stop();
    if (this.isBlocked(now)) return false;

    const overloaded = milliseconds > (1000 / sourceRate) * MAX_LOAD;
    if (!overloaded) this.overloadedSince = null;
    else this.overloadedSince ??= now;
    if (this.overloadedSince === null || now - this.overloadedSince < OVERLOAD_MS) return true;

    this.overloadedSince = null;
    this.blockedUntil = now + this.retryMs;
    this.retryMs = Math.min(this.retryMs * 2, MAX_RETRY_MS);
    return this.stop();
  }

  private stop() {
    this.overloadedSince = null;
    return false;
  }
}

/** Úsek, z ktorého sa počíta podiel vynechaných snímok. */
const RECORD_MS = 3000;
const MIN_RECORDED_FRAMES = 30;
const MAX_SKIPPED_SHARE = 0.25;

/** Keď karta vynecháva snímky aj bez medzisnímok, podrobná sieť si na čas oddýchne a zväčšuje ľahká. */
export class NetworkPolicy {
  private frames: { at: number; skipped: boolean }[] = [];
  private restUntil = 0;
  private restMs = FIRST_RETRY_MS;

  isResting(now: number) {
    return now < this.restUntil;
  }

  /** Zapíše snímku, ktorú mala spracovať podrobná sieť. */
  record(skipped: boolean, now: number) {
    if (this.isResting(now)) return;
    this.frames = [...this.frames.filter(({ at }) => now - at < RECORD_MS), { at: now, skipped }];
    const share = this.frames.filter((frame) => frame.skipped).length / this.frames.length;
    if (this.frames.length < MIN_RECORDED_FRAMES || share < MAX_SKIPPED_SHARE) return;
    this.frames = [];
    this.restUntil = now + this.restMs;
    this.restMs = Math.min(this.restMs * 2, MAX_RETRY_MS);
  }
}
