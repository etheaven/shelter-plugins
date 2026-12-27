interface IdleUpdate {
  /** Whether nothing is being watched. Replacing the plugin would make the stream stutter. */
  isIdle: () => boolean;
  update: () => Promise<unknown>;
  onError: (error: unknown) => void;
}

const CHECK_MS = 30 * 60_000;

/** Shelter looks for new versions only when Discord starts. This installs them without a restart. Returns a function that stops it. */
export function updateWhenIdle({ isIdle, update, onError }: IdleUpdate): () => void {
  const timer = setInterval(() => {
    if (isIdle()) update().catch(onError);
  }, CHECK_MS);
  return () => clearInterval(timer);
}
