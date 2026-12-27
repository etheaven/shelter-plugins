const HEALED_KEY = "storeHealed";

/**
 * On the first run shelter gives a plugin a plain object instead of persistent storage:
 * changes are not saved and the interface does not react to them. After one plugin restart all is
 * well, so we do that ourselves. The flag prevents a loop in case the restart does not help.
 */
export function restartIfStoreIsDetached(
  store: Record<string, unknown>,
  flushStore: () => void,
  restart: () => void,
): boolean {
  try {
    flushStore();
    return false;
  } catch {
    if (store[HEALED_KEY]) return false;
    store[HEALED_KEY] = true;
    setTimeout(restart);
    return true;
  }
}
