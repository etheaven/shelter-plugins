import { formatSize } from "./geometry.ts";
import { bestNetwork, type Gpu } from "./gpu.ts";
import type { FrameReport } from "./overlay.ts";

/** The card and the time per frame with the best network it keeps up with, for example "nvidia lovelace (9.9 ms)". */
export function describeGpu({ name, milliseconds }: Pick<Gpu, "name" | "milliseconds">): string {
  const time = milliseconds[bestNetwork(milliseconds) ?? "detailed"];
  return time !== null && Number.isFinite(time) ? `${name} (${time.toFixed(1)} ms)` : name;
}

/** Human-readable status, for example "nvidia lovelace · detailed network · 1280×720 → 1920×1080 · 30 → 60 fps". */
export function describeReport(report: FrameReport): string {
  const { gpu, method, source, output, sourceRate, shownRate, skipped, overloaded, compared } = report;
  return [
    compared && "Left: original, right: upscaled",
    gpu,
    method,
    `${formatSize(source)} → ${formatSize(output)}`,
    `${sourceRate} → ${shownRate} fps`,
    skipped > 0 && `${skipped} skipped`,
    overloaded && "GPU can't keep up, frame interpolation is paused",
  ]
    .filter(Boolean)
    .join(" · ");
}
