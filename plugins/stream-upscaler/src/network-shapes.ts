import type { UpscalerShape } from "./shaders/upscaler.ts";

/** Shapes of the networks whose weights are in `upscaler-light.bin`, `upscaler-medium.bin` and `upscaler-detailed.bin`. */
export const LIGHT_SHAPE: UpscalerShape = { groups: 6, memoryGroups: 3, middleLayers: 6 };
export const MEDIUM_SHAPE: UpscalerShape = { groups: 8, memoryGroups: 4, middleLayers: 8 };
export const DETAILED_SHAPE: UpscalerShape = { groups: 12, memoryGroups: 6, middleLayers: 10 };
