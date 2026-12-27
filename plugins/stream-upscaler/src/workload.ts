const THREADS_PER_SHADER = 4;

/** Preklad všetkých shaderov naraz zaberie celý procesor a okno Discordu by na pár sekúnd zamrzlo. */
export const shadersAtOnce = (threads: number) => Math.floor(threads / THREADS_PER_SHADER) || 1;

/** Vráti funkciu, ktorá naraz pustí najviac `limit` úloh. Ostatné čakajú v poradí, naliehavé pred ostatnými. */
export function limitConcurrency(limit: number) {
  const waiting: (() => void)[] = [];
  let running = 0;
  return async <T>(job: () => Promise<T>, urgent = false): Promise<T> => {
    if (running < limit) running++;
    else await new Promise<void>((resolve) => (urgent ? waiting.unshift(resolve) : waiting.push(resolve)));
    try {
      return await job();
    } finally {
      const next = waiting.shift();
      // Uvoľnené miesto dostane rovno ďalší v poradí.
      if (next) next();
      else running--;
    }
  };
}

/** Prípravy, ktoré sa nesmú prekrývať. Preklad medzisnímok by pokazil meranie karty. */
export class Sequence {
  private last: Promise<unknown> = Promise.resolve();

  /** Spustí úlohu, keď skončia všetky predošlé. Chyba príde len tomu, kto ju zadal, ďalšie úlohy idú aj tak. */
  add<T>(job: () => Promise<T>): Promise<T> {
    const result = this.last.then(job);
    this.last = result.catch(() => {});
    return result;
  }
}
