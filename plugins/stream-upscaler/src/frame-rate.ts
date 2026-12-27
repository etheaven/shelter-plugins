const WINDOW_MS = 1000;

/** Counts the frames in the last second. */
export class FrameRate {
  private times: number[] = [];

  /** Records a frame at time `now` (ms) and returns the current frames per second. */
  add(now: number): number {
    this.times = [...this.times.filter((time) => now - time < WINDOW_MS), now];
    return this.times.length;
  }
}
