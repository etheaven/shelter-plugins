const THREADS_PER_SHADER = 4;

/** Compiling all shaders at once takes the whole processor and would freeze the Discord window for a few seconds. */
export const shadersAtOnce = (threads: number) => Math.floor(threads / THREADS_PER_SHADER) || 1;

/** Returns a function that runs at most `limit` tasks at once. The others wait in order, urgent ones first. */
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
      // The next one in line gets the freed slot directly.
      if (next) next();
      else running--;
    }
  };
}

/** Preparations that must not overlap. Compiling the interpolation shaders would spoil the card measurement. */
export class Sequence {
  private last: Promise<unknown> = Promise.resolve();

  /** Runs a task once all previous ones have finished. An error reaches only the caller, later tasks run anyway. */
  add<T>(job: () => Promise<T>): Promise<T> {
    const result = this.last.then(job);
    this.last = result.catch(() => {});
    return result;
  }
}
