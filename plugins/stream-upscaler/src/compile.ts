import { limitConcurrency, shadersAtOnce } from "./workload.ts";

const inTurn = limitConcurrency(shadersAtOnce(navigator.hardwareConcurrency));

/** Compiles a compute shader. All networks share the same limit on simultaneous compilations. */
export function compileCompute(
  device: GPUDevice,
  label: string,
  code: string | (() => string),
  urgent = false,
): Promise<GPUComputePipeline> {
  const compile = () => {
    const module = device.createShaderModule({ label, code: typeof code === "string" ? code : code() });
    return device.createComputePipelineAsync({ label, layout: "auto", compute: { module } });
  };
  return inTurn(compile, urgent);
}
