interface IdleUpdate {
  /** Či sa práve nič nepozerá. Výmena pluginu by stream na chvíľu trhla. */
  isIdle: () => boolean;
  update: () => Promise<unknown>;
  onError: (error: unknown) => void;
}

const CHECK_MS = 30 * 60_000;

/** Shelter hľadá nové verzie len pri štarte Discordu. Toto ich nasadí aj bez reštartu. Vráti funkciu na zastavenie. */
export function updateWhenIdle({ isIdle, update, onError }: IdleUpdate): () => void {
  const timer = setInterval(() => {
    if (isIdle()) update().catch(onError);
  }, CHECK_MS);
  return () => clearInterval(timer);
}
