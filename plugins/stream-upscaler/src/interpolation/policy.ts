export type SmoothMode = "off" | "auto" | "max";

interface Conditions {
  mode: SmoothMode;
  /** Snímky za sekundu, ktoré naozaj prichádzajú. */
  sourceRate: number;
  refreshRate: number;
  /** Čas GPU na jednu snímku vrátane medzisnímky. */
  milliseconds: number;
  now: number;
  /** Skúsi odľahčiť GPU inak než vypnutím medzisnímok. Vráti `false`, keď už niet čo ubrať. */
  lighten: () => boolean;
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

/** Rozhoduje, či dopočítavať medzisnímky. Keď GPU nestíha, najprv uberie zo zväčšovania a potom ich na chvíľu vypne. */
export class SmoothPolicy {
  private overloadedSince: number | null = null;
  private blockedUntil = 0;
  /** Každý pokus na preťaženej karte obraz na chvíľu trhne, preto sa čas medzi nimi predlžuje. */
  private retryMs = FIRST_RETRY_MS;

  isBlocked(now: number) {
    return now < this.blockedUntil;
  }

  decide({ mode, sourceRate, refreshRate, milliseconds, now, lighten }: Conditions): boolean {
    if (mode === "off" || sourceRate < MIN_SOURCE_RATE || refreshRate < sourceRate * MIN_GAIN) return this.stop();
    if (mode === "auto" && sourceRate > AUTO_MAX_SOURCE_RATE) return this.stop();
    if (this.isBlocked(now)) return false;

    const overloaded = milliseconds > (1000 / sourceRate) * MAX_LOAD;
    if (!overloaded) this.overloadedSince = null;
    else this.overloadedSince ??= now;
    if (this.overloadedSince === null || now - this.overloadedSince < OVERLOAD_MS) return true;

    this.overloadedSince = null;
    if (lighten()) return true;
    this.blockedUntil = now + this.retryMs;
    this.retryMs = Math.min(this.retryMs * 2, MAX_RETRY_MS);
    return this.stop();
  }

  private stop() {
    this.overloadedSince = null;
    return false;
  }
}
