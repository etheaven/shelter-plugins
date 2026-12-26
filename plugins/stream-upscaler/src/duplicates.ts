/** Značka z chybových hlásení. Názov si pri nahratí súboru píše každý sám, ten na rozpoznanie nestačí. */
const MARK = "[stream-upscaler]";

/** Dve kópie by jeden stream spracovali dvakrát. Vráti ostatné spustené kópie tohto pluginu. */
export function otherCopies(
  ownId: string,
  running: readonly string[],
  installed: Readonly<Record<string, { readonly js: string }>>,
): string[] {
  return running.filter((id) => id !== ownId && installed[id]?.js.includes(MARK));
}
