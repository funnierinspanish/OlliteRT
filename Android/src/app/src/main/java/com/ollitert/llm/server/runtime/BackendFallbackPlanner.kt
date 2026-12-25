/*
 * Copyright 2025-2026 @NightMean (https://github.com/NightMean)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.ollitert.llm.server.runtime

import com.ollitert.llm.server.data.model.Accelerator

enum class BackendKind(val label: String) {
  NPU("NPU"),
  GPU("GPU"),
  CPU("CPU"),
}

enum class ActivationPrecision(val label: String) {
  FLOAT16("FLOAT16"),
  DEFAULT("default"),
}

data class BackendPlanStep(
  val backend: BackendKind,
  val visionBackend: BackendKind,
  val activationPrecision: ActivationPrecision,
  val speculativeDecoding: Boolean,
  val cpuThreadCount: Int?,
)

/**
 * Pure backend resolution and fallback chain planner (kept free of LiteRT-LM SDK
 * imports so it stays executable on JDK 21 as well as JDK 25).
 */
internal object BackendFallbackPlanner {

  fun resolveEffectiveAccelerator(
    requestedAccelerator: String,
    modelAccelerators: List<Accelerator>,
    gpuAccessible: Boolean,
    isTensorG4OrNewer: Boolean,
    hasTensorNpuDispatchLib: Boolean,
    isPixelDevice: Boolean,
  ): String {
    val canFallbackToGpu = gpuAccessible && modelAccelerators.contains(Accelerator.GPU)
    val canFallbackToCpu = modelAccelerators.contains(Accelerator.CPU)

    if (requestedAccelerator == Accelerator.NPU.label || requestedAccelerator == Accelerator.TPU.label) {
      val tensorNpuReady = isTensorG4OrNewer && hasTensorNpuDispatchLib
      // On Pixel devices (and Tensor G1-G3 / G4 without dispatch .so), gate NPU/TPU strictly.
      if (isPixelDevice && !tensorNpuReady) {
        return when {
          canFallbackToGpu -> Accelerator.GPU.label
          canFallbackToCpu -> Accelerator.CPU.label
          else -> requestedAccelerator
        }
      }
      if (!isPixelDevice && !hasTensorNpuDispatchLib && canFallbackToGpu && isTensorG4OrNewer) {
        return Accelerator.GPU.label
      }
      return requestedAccelerator
    }

    if (requestedAccelerator == Accelerator.GPU.label && !gpuAccessible && canFallbackToCpu) {
      return Accelerator.CPU.label
    }

    return requestedAccelerator
  }

  /**
   * Builds the ordered initialization fallback chain:
   * - NPU -> GPU(FLOAT16) -> GPU(DEFAULT) -> CPU
   * - GPU -> GPU(FLOAT16) -> GPU(DEFAULT) -> CPU
   * - CPU -> CPU
   */
  fun buildBackendFallbackPlan(
    preferredBackend: BackendKind,
    visionBackend: BackendKind,
    gpuAccessible: Boolean,
    canFallbackToGpu: Boolean,
    canFallbackToCpu: Boolean,
    enableFloat16Gpu: Boolean,
    enableSpeculativeDecoding: Boolean,
    cpuThreadCount: Int?,
  ): List<BackendPlanStep> {
    val steps = mutableListOf<BackendPlanStep>()

    when (preferredBackend) {
      BackendKind.NPU -> {
        steps.add(
          BackendPlanStep(
            backend = BackendKind.NPU,
            visionBackend = visionBackend,
            activationPrecision = ActivationPrecision.DEFAULT,
            speculativeDecoding = enableSpeculativeDecoding,
            cpuThreadCount = null,
          )
        )
        if (gpuAccessible && canFallbackToGpu) {
          addGpuSteps(steps, BackendKind.GPU, enableFloat16Gpu, enableSpeculativeDecoding)
        }
        if (canFallbackToCpu) {
          steps.add(
            BackendPlanStep(
              backend = BackendKind.CPU,
              visionBackend = BackendKind.CPU,
              activationPrecision = ActivationPrecision.DEFAULT,
              speculativeDecoding = false,
              cpuThreadCount = cpuThreadCount,
            )
          )
        }
      }

      BackendKind.GPU -> {
        addGpuSteps(steps, visionBackend, enableFloat16Gpu, enableSpeculativeDecoding)
        if (canFallbackToCpu) {
          steps.add(
            BackendPlanStep(
              backend = BackendKind.CPU,
              visionBackend = BackendKind.CPU,
              activationPrecision = ActivationPrecision.DEFAULT,
              speculativeDecoding = false,
              cpuThreadCount = cpuThreadCount,
            )
          )
        }
      }

      BackendKind.CPU -> {
        steps.add(
          BackendPlanStep(
            backend = BackendKind.CPU,
            visionBackend = visionBackend,
            activationPrecision = ActivationPrecision.DEFAULT,
            speculativeDecoding = false,
            cpuThreadCount = cpuThreadCount,
          )
        )
      }
    }

    return steps
  }

  private fun addGpuSteps(
    steps: MutableList<BackendPlanStep>,
    visionBackend: BackendKind,
    enableFloat16Gpu: Boolean,
    enableSpeculativeDecoding: Boolean,
  ) {
    if (enableFloat16Gpu) {
      steps.add(
        BackendPlanStep(
          backend = BackendKind.GPU,
          visionBackend = visionBackend,
          activationPrecision = ActivationPrecision.FLOAT16,
          speculativeDecoding = enableSpeculativeDecoding,
          cpuThreadCount = null,
        )
      )
    }
    steps.add(
      BackendPlanStep(
        backend = BackendKind.GPU,
        visionBackend = visionBackend,
        activationPrecision = ActivationPrecision.DEFAULT,
        speculativeDecoding = enableSpeculativeDecoding,
        cpuThreadCount = null,
      )
    )
  }
}
