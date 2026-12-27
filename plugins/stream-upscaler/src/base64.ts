/** The weights are over eight megabytes. `Uint8Array.from` with a function would freeze the window for a third of a second. */
export function decodeBase64(text: string): ArrayBuffer {
  const letters = atob(text);
  const bytes = new Uint8Array(letters.length);
  for (let i = 0; i < letters.length; i++) bytes[i] = letters.charCodeAt(i);
  return bytes.buffer;
}
