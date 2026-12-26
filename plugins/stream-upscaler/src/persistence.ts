const HEALED_KEY = "storeHealed";

/**
 * Shelter dá pluginu pri prvom spustení obyčajný objekt namiesto trvalého úložiska:
 * zmeny sa neuložia a rozhranie na ne nereaguje. Po jednom reštarte pluginu je už všetko
 * v poriadku, preto ho urobíme sami. Príznak bráni opakovaniu, keby reštart nepomohol.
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
