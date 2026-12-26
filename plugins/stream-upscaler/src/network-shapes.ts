import type { UpscalerShape } from "./shaders/upscaler.ts";

/** Tvary sietí, ktorých váhy sú v súboroch `upscaler-light.bin` a `upscaler-detailed.bin`. */
export const LIGHT_SHAPE: UpscalerShape = { groups: 6, memoryGroups: 3, middleLayers: 6 };
export const DETAILED_SHAPE: UpscalerShape = { groups: 12, memoryGroups: 6, middleLayers: 10 };
