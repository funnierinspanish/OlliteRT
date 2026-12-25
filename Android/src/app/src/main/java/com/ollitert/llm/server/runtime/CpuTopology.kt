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

import java.io.File

private val CPU_DIR_REGEX = Regex("^cpu[0-9]+$")

/**
 * Detects big/mid performance-core counts from sysfs so LiteRT CPU execution stays
 * off efficiency cores (A520/A55) that cause barrier stragglers and extra heat.
 *
 * Target Pixels all have 4 performance cores:
 * - Pixel 9 Pro XL (Tensor G4): 1× X4 + 3× A720 + 4× A520 -> 4
 * - Pixel 6 Pro (Tensor G1):    2× X1 + 2× A76  + 4× A55  -> 4
 * - Pixel 3 (SD845):            4× Kryo Gold    + 4× Silver -> 4
 */
object CpuTopology {

  fun detectPerformanceCoreCount(
    maxFreqsKhz: List<Long>,
    totalLogicalCores: Int = Runtime.getRuntime().availableProcessors(),
  ): Int {
    val fallback = (totalLogicalCores / 2).coerceIn(1, 4)
    val valid = maxFreqsKhz.filter { it > 0L }
    if (valid.isEmpty()) return fallback

    val minFreq = valid.minOrNull() ?: return fallback
    val maxFreq = valid.maxOrNull() ?: return fallback
    if (minFreq == maxFreq) return fallback

    val perfCores = valid.count { it > minFreq }
    if (perfCores <= 0 || perfCores >= valid.size) return fallback
    return perfCores.coerceIn(1, 8)
  }

  internal fun readCpuMaxFreqsKhz(cpuRootDir: File = File("/sys/devices/system/cpu")): List<Long> {
    if (!cpuRootDir.isDirectory) return emptyList()
    val cpuDirs = cpuRootDir.listFiles { file ->
      file.isDirectory && CPU_DIR_REGEX.matches(file.name)
    } ?: return emptyList()

    return cpuDirs.sortedBy { it.name.removePrefix("cpu").toIntOrNull() ?: Int.MAX_VALUE }
      .mapNotNull { cpuDir ->
        try {
          val freqFile = File(cpuDir, "cpufreq/cpuinfo_max_freq")
          if (freqFile.isFile) freqFile.readText().trim().toLongOrNull() else null
        } catch (_: Exception) {
          null
        }
      }
  }

  val performanceCoreCount: Int by lazy {
    detectPerformanceCoreCount(
      maxFreqsKhz = readCpuMaxFreqsKhz(),
      totalLogicalCores = Runtime.getRuntime().availableProcessors(),
    )
  }

  /**
   * Computes the CPU thread count for LiteRT execution. Steps threads down
   * (e.g. 4 -> 2) under sustained severe thermal throttling.
   */
  fun effectiveCpuThreadCount(
    basePerfCores: Int = performanceCoreCount,
    thermalThrottled: Boolean = false,
  ): Int {
    val safeBase = basePerfCores.coerceAtLeast(1)
    if (!thermalThrottled) return safeBase
    return (safeBase / 2).coerceAtLeast(2).coerceAtMost(safeBase)
  }
}
