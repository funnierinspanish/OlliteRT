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
import org.junit.Assert.assertEquals
import org.junit.Test

class BackendFallbackChainTest {

  @Test
  fun npuFallbackPlanTraversesNpuGpuFp16GpuDefaultCpu() {
    val plan = BackendFallbackPlanner.buildBackendFallbackPlan(
      preferredBackend = BackendKind.NPU,
      visionBackend = BackendKind.NPU,
      gpuAccessible = true,
      canFallbackToGpu = true,
      canFallbackToCpu = true,
      enableFloat16Gpu = true,
      enableSpeculativeDecoding = true,
      cpuThreadCount = 4,
    )

    assertEquals(4, plan.size)
    assertEquals(BackendKind.NPU, plan[0].backend)
    assertEquals(ActivationPrecision.DEFAULT, plan[0].activationPrecision)
    assertEquals(true, plan[0].speculativeDecoding)

    assertEquals(BackendKind.GPU, plan[1].backend)
    assertEquals(ActivationPrecision.FLOAT16, plan[1].activationPrecision)
    assertEquals(true, plan[1].speculativeDecoding)

    assertEquals(BackendKind.GPU, plan[2].backend)
    assertEquals(ActivationPrecision.DEFAULT, plan[2].activationPrecision)

    assertEquals(BackendKind.CPU, plan[3].backend)
    assertEquals(BackendKind.CPU, plan[3].visionBackend)
    assertEquals(false, plan[3].speculativeDecoding)
    assertEquals(4, plan[3].cpuThreadCount)
  }

  @Test
  fun gpuFallbackPlanTriesFp16ThenDefaultThenCpu() {
    val plan = BackendFallbackPlanner.buildBackendFallbackPlan(
      preferredBackend = BackendKind.GPU,
      visionBackend = BackendKind.GPU,
      gpuAccessible = true,
      canFallbackToGpu = true,
      canFallbackToCpu = true,
      enableFloat16Gpu = true,
      enableSpeculativeDecoding = true,
      cpuThreadCount = 4,
    )

    assertEquals(3, plan.size)
    assertEquals(BackendKind.GPU, plan[0].backend)
    assertEquals(ActivationPrecision.FLOAT16, plan[0].activationPrecision)
    assertEquals(BackendKind.GPU, plan[1].backend)
    assertEquals(ActivationPrecision.DEFAULT, plan[1].activationPrecision)
    assertEquals(BackendKind.CPU, plan[2].backend)
    assertEquals(4, plan[2].cpuThreadCount)
  }

  @Test
  fun npuGatingDowngradesPixel6AndPixel9WithoutDispatchSo() {
    // Pixel 6 Pro (Tensor G1) cannot use Tensor NPU runtime -> GPU
    assertEquals(
      Accelerator.GPU.label,
      BackendFallbackPlanner.resolveEffectiveAccelerator(
        requestedAccelerator = Accelerator.TPU.label,
        modelAccelerators = listOf(Accelerator.TPU, Accelerator.GPU, Accelerator.CPU),
        gpuAccessible = true,
        isTensorG4OrNewer = false,
        hasTensorNpuDispatchLib = true,
        isPixelDevice = true,
      ),
    )

    // Pixel 9 Pro XL without dispatch .so -> GPU
    assertEquals(
      Accelerator.GPU.label,
      BackendFallbackPlanner.resolveEffectiveAccelerator(
        requestedAccelerator = Accelerator.TPU.label,
        modelAccelerators = listOf(Accelerator.TPU, Accelerator.GPU, Accelerator.CPU),
        gpuAccessible = true,
        isTensorG4OrNewer = true,
        hasTensorNpuDispatchLib = false,
        isPixelDevice = true,
      ),
    )

    // Pixel 9 Pro XL with Tensor G4 + dispatch .so -> TPU allowed
    assertEquals(
      Accelerator.TPU.label,
      BackendFallbackPlanner.resolveEffectiveAccelerator(
        requestedAccelerator = Accelerator.TPU.label,
        modelAccelerators = listOf(Accelerator.TPU, Accelerator.GPU, Accelerator.CPU),
        gpuAccessible = true,
        isTensorG4OrNewer = true,
        hasTensorNpuDispatchLib = true,
        isPixelDevice = true,
      ),
    )
  }
}
