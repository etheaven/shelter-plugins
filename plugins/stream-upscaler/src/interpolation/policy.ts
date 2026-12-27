export type SmoothMode = "off" | "auto" | "max";

interface Conditions {
  mode: SmoothMode;
  /** Frames per second that really arrive. */
  sourceRate: number;
  refreshRate: number;
  /** GPU time per frame, including the in-between frame. */
  milliseconds: number;
  now: number;
}

/** With fewer frames it is a presentation or a stuck stream rather than a game. */
const MIN_SOURCE_RATE = 10;
/** Automatic mode only fills in streams that do not have 60 frames. */
const AUTO_MAX_SOURCE_RATE = 45;
/** The display has to be able to show noticeably more frames than arrive. */
const MIN_GAIN = 1.4;
/** How much of the time between frames the GPU may use, leaving some for Discord. */
const MAX_LOAD = 0.88;
const OVERLOAD_MS = 1500;
const FIRST_RETRY_MS = 60_000;
const MAX_RETRY_MS = 600_000;

/** Decides whether to compute in-between frames. When the GPU can't keep up it pauses them, sharp text comes before smoothness. */
export class SmoothPolicy {
  private overloadedSince: number | null = null;
  private blockedUntil = 0;
  /** Every attempt on an overloaded card makes the picture stutter, so the time between attempts grows. */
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

/** The stretch over which the share of skipped frames is computed. */
const RECORD_MS = 3000;
const MIN_RECORDED_FRAMES = 30;
const MAX_SKIPPED_SHARE = 0.25;

/** When the card skips frames even without interpolation, the better network rests for a while and the light one takes over. */
export class NetworkPolicy {
  private frames: { at: number; skipped: boolean }[] = [];
  private restUntil = 0;
  private restMs = FIRST_RETRY_MS;

  isResting(now: number) {
    return now < this.restUntil;
  }

  /** Records a frame that a better network than the light one was meant to process. */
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
