/** A marker from the error messages. People name a plugin themselves when loading it from a file, so the name is not enough. */
const MARK = "[stream-upscaler]";

/** Two copies would process the same stream twice. Returns the other running copies of this plugin. */
export function otherCopies(
  ownId: string,
  running: readonly string[],
  installed: Readonly<Record<string, { readonly js: string }>>,
): string[] {
  return running.filter((id) => id !== ownId && installed[id]?.js.includes(MARK));
}
