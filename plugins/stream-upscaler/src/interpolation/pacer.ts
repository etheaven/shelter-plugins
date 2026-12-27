/** What should appear on the screen at a given moment. */
export interface Shot {
  /** The in-between frame before frame `frame`, or the frame itself. */
  kind: "between" | "frame";
  frame: number;
  at: number;
}

/** Average over a longer stretch, where the arrival deviations cancel out. */
const HISTORY = 40;
/** After this many clearly different gaps in a row, the frame rate has changed and measuring starts over. */
const RATE_CHANGE_FRAMES = 6;
const RATE_CHANGE_RATIO = 0.35;
const MIN_INTERVAL = 1000 / 240;
/** A longer gap means the stream got stuck, motion cannot be computed there. */
const MAX_INTERVAL = 100;
/** How fast the ideal clock adapts to the actual frame arrivals. */
const CLOCK_CORRECTION = 0.05;
/** How slowly the reserve returns to zero after a late frame. */
const RESERVE_DECAY = 0.99;

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;

/**
 * Spreads frames evenly in time. Frames arrive from the network irregularly, so they are
 * shown by a smoothed clock, with the in-between frame always exactly halfway through the interval.
 */
export class Pacer {
  private gaps: number[] = [];
  private lastArrival: number | null = null;
  private clock = 0;
  private reserve = 0;
  private unusualGaps = 0;
  private frame = -1;
  private queue: Shot[] = [];

  /** The usual time between frames in ms, or `null` until we know it. */
  get interval(): number | null {
    return this.gaps.length >= 3 ? mean(this.gaps) : null;
  }

  /**
   * Queues a frame that arrived at time `now`. `latency` is the time the GPU needs to process it.
   * Returns the frame number and whether an in-between frame should be computed before it.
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

  /** The newest picture whose time has come. Drops older ones, so that the delay does not grow. */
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
