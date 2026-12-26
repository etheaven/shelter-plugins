export interface Size {
  width: number;
  height: number;
}

export interface Corner {
  left: number;
  top: number;
}

export interface Plan {
  /** Rozlíšenie, v ktorom treba snímku vykresliť, aby sedela na pixely displeja. */
  output: Size;
  /** `false` znamená, že je zdroj na toto okno dosť podrobný a stačí ho doostriť. */
  enlarge: boolean;
}

/** Pod týmto zväčšením nemá sieť pri veľkom zdroji viditeľný prínos. */
const MIN_ENLARGE = 1.1;
/** Zdroj do 720p sa oplatí vyčistiť sieťou aj bez zväčšenia, v okne na 1080p monitore je takmer v pôvodnej veľkosti. */
const MIN_ENLARGE_SMALL_SOURCE = 0.75;
/** V menšom okne by úpravu nebolo vidno. */
const MIN_SCALE = 0.5;
const SMALL_SOURCE_PIXELS = 1280 * 800;
/** WebRTC posiela na začiatku maličké snímky, tie preskočíme. */
const MIN_SOURCE_SIDE = 64;
const MAX_OUTPUT_WIDTH = 3840;
const MAX_OUTPUT_HEIGHT = 2160;

const minimumEnlarge = ({ width, height }: Size) =>
  width * height <= SMALL_SOURCE_PIXELS ? MIN_ENLARGE_SMALL_SOURCE : MIN_ENLARGE;

function contentScale(source: Size, box: Size, objectFit: string): number {
  const scaleX = box.width / source.width;
  const scaleY = box.height / source.height;
  return objectFit === "cover" ? Math.max(scaleX, scaleY) : Math.min(scaleX, scaleY);
}

/** Rozhodne, ako snímku vykresliť. `null` znamená, že je video príliš malé a spracovanie nemá zmysel. */
export function planOutput(source: Size, box: Size, pixelRatio: number, objectFit: string): Plan | null {
  if (Math.min(source.width, source.height) < MIN_SOURCE_SIDE) return null;

  const wanted = contentScale(source, box, objectFit) * pixelRatio;
  if (!(wanted >= MIN_SCALE)) return null;

  const scale = Math.min(wanted, MAX_OUTPUT_WIDTH / source.width, MAX_OUTPUT_HEIGHT / source.height);
  return {
    output: { width: Math.round(source.width * scale), height: Math.round(source.height * scale) },
    enlarge: scale >= minimumEnlarge(source),
  };
}

/**
 * Ľavý horný roh obrazu v strede videa, v súradniciach okna. Vychádza na celý pixel displeja,
 * inak by prehliadač hotový obraz ešte raz prevzorkoval a rozmazal text.
 */
export function centeredCorner(output: Size, box: Size & Corner, pixelRatio: number): Corner {
  const snap = (start: number, length: number, pixels: number) =>
    Math.round((start + length / 2) * pixelRatio - pixels / 2) / pixelRatio;
  return { left: snap(box.left, box.width, output.width), top: snap(box.top, box.height, output.height) };
}

export const sameSize = (a: Size, b: Size) => a.width === b.width && a.height === b.height;

export const formatSize = ({ width, height }: Size) => `${width}×${height}`;
