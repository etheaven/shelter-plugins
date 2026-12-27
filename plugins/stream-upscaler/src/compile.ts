import { limitConcurrency, shadersAtOnce } from "./workload.ts";

const inTurn = limitConcurrency(shadersAtOnce(navigator.hardwareConcurrency));

/** Preloží výpočtový shader. Všetky siete sa delia o ten istý počet súčasných prekladov. */
export function compileCompute(device: GPUDevice, label: string, code: string, urgent = false): Promise<GPUComputePipeline> {
  const compile = () => {
    const module = device.createShaderModule({ label, code });
    return device.createComputePipelineAsync({ label, layout: "auto", compute: { module } });
  };
  return inTurn(compile, urgent);
}
