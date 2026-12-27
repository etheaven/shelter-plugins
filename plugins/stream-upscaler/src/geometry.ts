export interface Size {
  width: number;
  height: number;
}

export interface Corner {
  left: number;
  top: number;
}

export interface Plan {
  /** The resolution to render the frame at, so that it lines up with the display's pixels. */
  output: Size;
  /** `false` means the source is detailed enough for this window and only needs sharpening. */
  enlarge: boolean;
}

/** Below this scale the network brings no visible benefit for a large source. */
const MIN_ENLARGE = 1.1;
/** A source up to 720p is worth cleaning up even without upscaling, in a window on a 1080p monitor it is almost at its original size. */
const MIN_ENLARGE_SMALL_SOURCE = 0.75;
/** In a smaller window the difference would not be visible. */
const MIN_SCALE = 0.5;
const SMALL_SOURCE_PIXELS = 1280 * 800;
/** WebRTC sends tiny frames at the start, we skip those. */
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

/** Decides how to render the frame. `null` means the video is too small to be worth processing. */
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
 * Top left corner of the picture centred in the video, in window coordinates. Lands on a whole display pixel,
 * otherwise the browser would resample the finished picture once more and blur the text.
 */
export function centeredCorner(output: Size, box: Size & Corner, pixelRatio: number): Corner {
  const snap = (start: number, length: number, pixels: number) =>
    Math.round((start + length / 2) * pixelRatio - pixels / 2) / pixelRatio;
  return { left: snap(box.left, box.width, output.width), top: snap(box.top, box.height, output.height) };
}

export const sameSize = (a: Size, b: Size) => a.width === b.width && a.height === b.height;

export const formatSize = ({ width, height }: Size) => `${width}×${height}`;
