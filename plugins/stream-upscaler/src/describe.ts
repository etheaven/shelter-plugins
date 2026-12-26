import { formatSize } from "./geometry.ts";
import type { FrameReport } from "./overlay.ts";

/** Stav pre človeka, napríklad „nvidia lovelace · podrobná sieť · 1280×720 → 1920×1080 · 30 → 60 fps“. */
export function describeReport(report: FrameReport): string {
  const { gpu, method, source, output, sourceRate, shownRate, skipped, overloaded, compared } = report;
  return [
    compared && "Vľavo pôvodný obraz, vpravo upscalovaný",
    gpu,
    method,
    `${formatSize(source)} → ${formatSize(output)}`,
    `${sourceRate} → ${shownRate} fps`,
    skipped > 0 && `vynechané ${skipped}`,
    overloaded && "GPU nestíha, medzisnímky sú na chvíľu vypnuté",
  ]
    .filter(Boolean)
    .join(" · ");
}
