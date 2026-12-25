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

import com.ollitert.llm.server.data.prefs.MAX_UNCACHED_CPU_STORAGE_REQUIRED_BYTES
import com.ollitert.llm.server.data.prefs.MAX_UNCACHED_GPU_STORAGE_REQUIRED_BYTES
import com.ollitert.llm.server.data.prefs.MIN_STORAGE_FOR_MODEL_INIT_BYTES
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class StoragePreflightTest {

  private val mb = 1024L * 1024
  private val gb = 1024L * mb

  @Test
  fun cachedModelUsesFloorRegardlessOfModelSize() {
    assertEquals(
      MIN_STORAGE_FOR_MODEL_INIT_BYTES,
      LiteRtEngineFactory.requiredStorageBytesForModelInit(
        modelFileBytes = 4L * gb,
        hasPopulatedCache = true,
        isCpuOnly = false,
      ),
    )
    assertEquals(
      MIN_STORAGE_FOR_MODEL_INIT_BYTES,
      LiteRtEngineFactory.requiredStorageBytesForModelInit(
        modelFileBytes = 4L * gb,
        hasPopulatedCache = true,
        isCpuOnly = true,
      ),
    )
  }

  @Test
  fun uncachedGpuModelScalesAndCapsAppropriately() {
    // Small 500 MB model: 0.75 * 500 + 256 = 631 MiB
    val small = LiteRtEngineFactory.requiredStorageBytesForModelInit(500L * mb, hasPopulatedCache = false, isCpuOnly = false)
    assertTrue("small GPU should exceed 500 MiB floor", small > MIN_STORAGE_FOR_MODEL_INIT_BYTES)

    // 1.6 GB model: 0.75 * 1.6 GiB + 256 MiB ≈ 1.45 GiB
    val medium = LiteRtEngineFactory.requiredStorageBytesForModelInit((1.6 * gb).toLong(), hasPopulatedCache = false, isCpuOnly = false)
    assertTrue("1.6 GB GPU should exceed 1.4 GiB", medium > (1.4 * gb).toLong())

    // 2.6 GB model: 0.75 * 2.6 GiB + 256 MiB ≈ 2.20 GiB
    val large = LiteRtEngineFactory.requiredStorageBytesForModelInit((2.6 * gb).toLong(), hasPopulatedCache = false, isCpuOnly = false)
    assertTrue("2.6 GB GPU should exceed 2.1 GiB", large > (2.1 * gb).toLong())

    // 3.6 GB model: 0.75 * 3.6 GiB + 256 MiB ≈ 2.95 GiB
    val xlarge = LiteRtEngineFactory.requiredStorageBytesForModelInit((3.6 * gb).toLong(), hasPopulatedCache = false, isCpuOnly = false)
    assertTrue("3.6 GB GPU should be below 3 GiB cap", xlarge <= MAX_UNCACHED_GPU_STORAGE_REQUIRED_BYTES)
    assertTrue("3.6 GB GPU should exceed 2.9 GiB", xlarge > (2.9 * gb).toLong())

    // 8 GB model: capped at 3 GiB
    val huge = LiteRtEngineFactory.requiredStorageBytesForModelInit(8L * gb, hasPopulatedCache = false, isCpuOnly = false)
    assertEquals(MAX_UNCACHED_GPU_STORAGE_REQUIRED_BYTES, huge)
  }

  @Test
  fun uncachedCpuModelScalesMoreConservativelyAndCapsAtOneGib() {
    val small = LiteRtEngineFactory.requiredStorageBytesForModelInit(500L * mb, hasPopulatedCache = false, isCpuOnly = true)
    assertEquals(MIN_STORAGE_FOR_MODEL_INIT_BYTES, small)

    val medium = LiteRtEngineFactory.requiredStorageBytesForModelInit((1.6 * gb).toLong(), hasPopulatedCache = false, isCpuOnly = true)
    assertTrue("1.6 GB CPU should exceed floor", medium > MIN_STORAGE_FOR_MODEL_INIT_BYTES)
    assertTrue("1.6 GB CPU should be under 1 GiB", medium < MAX_UNCACHED_CPU_STORAGE_REQUIRED_BYTES)

    val huge = LiteRtEngineFactory.requiredStorageBytesForModelInit(8L * gb, hasPopulatedCache = false, isCpuOnly = true)
    assertEquals(MAX_UNCACHED_CPU_STORAGE_REQUIRED_BYTES, huge)
  }
}
