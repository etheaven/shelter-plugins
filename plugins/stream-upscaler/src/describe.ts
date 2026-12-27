import { formatSize } from "./geometry.ts";
import type { Gpu } from "./gpu.ts";
import type { FrameReport } from "./overlay.ts";

/** Karta a čas jednej snímky podrobnou sieťou, napríklad „nvidia lovelace (9.9 ms)“. */
export const describeGpu = ({ name, milliseconds }: Pick<Gpu, "name" | "milliseconds">) =>
  milliseconds !== null && Number.isFinite(milliseconds) ? `${name} (${milliseconds.toFixed(1)} ms)` : name;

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
