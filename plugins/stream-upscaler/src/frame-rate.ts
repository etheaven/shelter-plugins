const WINDOW_MS = 1000;

/** Počíta snímky za poslednú sekundu. */
export class FrameRate {
  private times: number[] = [];

  /** Zapíše snímku v čase `now` (ms) a vráti aktuálny počet snímok za sekundu. */
  add(now: number): number {
    this.times = [...this.times.filter((time) => now - time < WINDOW_MS), now];
    return this.times.length;
  }
}
