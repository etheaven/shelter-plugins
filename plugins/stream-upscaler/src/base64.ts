/** Váhy majú vyše osem megabajtov. `Uint8Array.from` s funkciou by s nimi okno zastavil na tretinu sekundy. */
export function decodeBase64(text: string): ArrayBuffer {
  const letters = atob(text);
  const bytes = new Uint8Array(letters.length);
  for (let i = 0; i < letters.length; i++) bytes[i] = letters.charCodeAt(i);
  return bytes.buffer;
}
