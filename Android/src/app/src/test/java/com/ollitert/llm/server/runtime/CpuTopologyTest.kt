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

import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File
import kotlin.io.path.createTempDirectory

class CpuTopologyTest {

  @Test
  fun detectsFourPerformanceCoresOnAllTargetPixels() {
    // Pixel 9 Pro XL (Tensor G4): 1× X4 (3.1 GHz) + 3× A720 (2.6 GHz) + 4× A520 (1.95 GHz)
    val pixel9ProXl = listOf(1_950_000L, 1_950_000L, 1_950_000L, 1_950_000L, 2_600_000L, 2_600_000L, 2_600_000L, 3_100_000L)
    assertEquals(4, CpuTopology.detectPerformanceCoreCount(pixel9ProXl, totalLogicalCores = 8))

    // Pixel 6 Pro (Tensor G1): 2× X1 (2.8 GHz) + 2× A76 (2.25 GHz) + 4× A55 (1.8 GHz)
    val pixel6Pro = listOf(1_800_000L, 1_800_000L, 1_800_000L, 1_800_000L, 2_250_000L, 2_250_000L, 2_800_000L, 2_800_000L)
    assertEquals(4, CpuTopology.detectPerformanceCoreCount(pixel6Pro, totalLogicalCores = 8))

    // Pixel 3 (SD845): 4× Kryo Gold (2.5 GHz) + 4× Silver (1.76 GHz)
    val pixel3 = listOf(1_766_400L, 1_766_400L, 1_766_400L, 1_766_400L, 2_496_000L, 2_496_000L, 2_496_000L, 2_496_000L)
    assertEquals(4, CpuTopology.detectPerformanceCoreCount(pixel3, totalLogicalCores = 8))
  }

  @Test
  fun fallsBackSafelyOnHomogeneousOrMissingSysfs() {
    val homogeneous = List(8) { 2_000_000L }
    assertEquals(4, CpuTopology.detectPerformanceCoreCount(homogeneous, totalLogicalCores = 8))
    assertEquals(4, CpuTopology.detectPerformanceCoreCount(emptyList(), totalLogicalCores = 8))
    assertEquals(2, CpuTopology.detectPerformanceCoreCount(emptyList(), totalLogicalCores = 4))
  }

  @Test
  fun readsSysfsMaxFreqFiles() {
    val root = createTempDirectory("cpu-topology-test").toFile()
    try {
      val freqs = listOf(1_800_000L, 1_800_000L, 2_500_000L, 2_500_000L)
      freqs.forEachIndexed { idx, freq ->
        val freqDir = File(root, "cpu$idx/cpufreq").apply { mkdirs() }
        File(freqDir, "cpuinfo_max_freq").writeText("$freq\n")
      }
      // Non-CPU directory should be ignored.
      File(root, "cpufreq").mkdirs()

      val parsed = CpuTopology.readCpuMaxFreqsKhz(root)
      assertEquals(freqs, parsed)
      assertEquals(2, CpuTopology.detectPerformanceCoreCount(parsed, totalLogicalCores = 4))
    } finally {
      root.deleteRecursively()
    }
  }

  @Test
  fun thermalThrottlingStepsThreadsDown() {
    assertEquals(4, CpuTopology.effectiveCpuThreadCount(basePerfCores = 4, thermalThrottled = false))
    assertEquals(2, CpuTopology.effectiveCpuThreadCount(basePerfCores = 4, thermalThrottled = true))
    assertEquals(2, CpuTopology.effectiveCpuThreadCount(basePerfCores = 2, thermalThrottled = true))
    assertEquals(1, CpuTopology.effectiveCpuThreadCount(basePerfCores = 1, thermalThrottled = true))
  }
}
