const SAMPLES = 30;
const COMMON_RATES = [60, 75, 100, 120, 144, 165, 180, 240, 360];

/** Finds the nearest common display refresh rate from the times between screen refreshes. */
export function nearestRate(gaps: number[]): number {
  const typical = [...gaps].sort((a, b) => a - b)[gaps.length >> 1];
  const rate = 1000 / typical;
  return COMMON_RATES.reduce((best, item) => (Math.abs(item - rate) < Math.abs(best - rate) ? item : best));
}

export function measureRefreshRate(view: Window): Promise<number> {
  return new Promise((resolve) => {
    const times: number[] = [];
    const sample = (now: number) => {
      times.push(now);
      if (times.length <= SAMPLES) view.requestAnimationFrame(sample);
      else resolve(nearestRate(times.slice(1).map((time, i) => time - times[i])));
    };
    view.requestAnimationFrame(sample);
  });
}
