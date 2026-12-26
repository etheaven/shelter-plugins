/** Čo sa má v danom okamihu objaviť na obrazovke. */
export interface Shot {
  /** Medzisnímka pred snímkou `frame`, alebo snímka samotná. */
  kind: "between" | "frame";
  frame: number;
  at: number;
}

/** Priemer z dlhšieho úseku, v ktorom sa odchýlky príchodov navzájom vyrušia. */
const HISTORY = 40;
/** Po toľkých výrazne iných medzerách za sebou sa zmenila rýchlosť prenosu a meria sa odznova. */
const RATE_CHANGE_FRAMES = 6;
const RATE_CHANGE_RATIO = 0.35;
const MIN_INTERVAL = 1000 / 240;
/** Pri dlhšej medzere ide o zaseknutý prenos, tam sa pohyb dopočítať nedá. */
const MAX_INTERVAL = 100;
/** Ako rýchlo sa ideálne hodiny prispôsobujú skutočným príchodom snímok. */
const CLOCK_CORRECTION = 0.05;
/** Ako pomaly sa po meškajúcej snímke vracia rezerva na nulu. */
const RESERVE_DECAY = 0.99;

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;

/**
 * Rovnomerne rozloží snímky v čase. Snímky zo siete prichádzajú nepravidelne, preto sa
 * zobrazujú podľa vyhladených hodín a medzisnímka vždy presne v polovici intervalu.
 */
export class Pacer {
  private gaps: number[] = [];
  private lastArrival: number | null = null;
  private clock = 0;
  private reserve = 0;
  private unusualGaps = 0;
  private frame = -1;
  private queue: Shot[] = [];

  /** Obvyklý čas medzi snímkami v ms, alebo `null`, kým ho nepoznáme. */
  get interval(): number | null {
    return this.gaps.length >= 3 ? mean(this.gaps) : null;
  }

  /**
   * Zaradí snímku, ktorá prišla v čase `now`. `latency` je čas, ktorý GPU potrebuje na spracovanie.
   * Vráti číslo snímky a či sa pred ňu má dopočítať medzisnímka.
   */
  push(now: number, latency: number, interpolate: boolean): { frame: number; between: boolean } {
    const gap = this.lastArrival === null ? Infinity : now - this.lastArrival;
    this.lastArrival = now;
    this.frame++;
    if (gap >= MIN_INTERVAL && gap <= MAX_INTERVAL) this.measure(gap);

    const interval = this.interval;
    if (interval === null || gap > MAX_INTERVAL) {
      this.clock = now;
      this.queue = [{ kind: "frame", frame: this.frame, at: now + latency }];
      return { frame: this.frame, between: false };
    }

    const expected = this.clock + interval;
    const error = now - expected;
    this.clock = Math.abs(error) > interval ? now : expected + error * CLOCK_CORRECTION;
    this.reserve = Math.min(interval / 2, Math.max(now - this.clock, this.reserve * RESERVE_DECAY));
    const start = this.clock + this.reserve + latency;
    const shots: Shot[] = interpolate
      ? [
          { kind: "between", frame: this.frame, at: start },
          { kind: "frame", frame: this.frame, at: start + interval / 2 },
        ]
      : [{ kind: "frame", frame: this.frame, at: start }];
    this.queue = [...this.queue, ...shots];
    return { frame: this.frame, between: interpolate };
  }

  private measure(gap: number) {
    const usual = this.interval;
    const unusual = usual !== null && Math.abs(gap - usual) > usual * RATE_CHANGE_RATIO;
    this.unusualGaps = unusual ? this.unusualGaps + 1 : 0;
    if (this.unusualGaps >= RATE_CHANGE_FRAMES) {
      this.unusualGaps = 0;
      this.gaps = this.gaps.slice(-RATE_CHANGE_FRAMES + 1);
    }
    this.gaps = [...this.gaps, gap].slice(-HISTORY);
  }

  /** Najnovší záber, ktorého čas už nastal. Staršie zahodí, aby oneskorenie nenarastalo. */
  take(now: number): Shot | null {
    const due = this.queue.filter(({ at }) => at <= now);
    if (!due.length) return null;
    this.queue = this.queue.filter(({ at }) => at > now);
    return due[due.length - 1];
  }

  reset() {
    this.gaps = [];
    this.queue = [];
    this.reserve = 0;
    this.unusualGaps = 0;
    this.lastArrival = null;
  }
}
