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
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GpuAvailabilityTest {

  @Test
  fun probeOpenClSucceedsOnPrimaryOpenClLibrary() {
    val attempted = mutableListOf<String>()
    val result = GpuAvailability.probeOpenCl(
      loadLibrary = { lib -> attempted.add(lib) },
      fileExists = { it == "/vendor/lib64/libOpenCL.so" },
    )

    assertTrue(result.accessible)
    assertEquals("OpenCL", result.loadedLibrary)
    assertEquals(listOf("OpenCL"), attempted)
    assertEquals(listOf("/vendor/lib64/libOpenCL.so"), result.foundPaths)
  }

  @Test
  fun probeOpenClFallsBackToPixelVendorLibrary() {
    val attempted = mutableListOf<String>()
    val result = GpuAvailability.probeOpenCl(
      loadLibrary = { lib ->
        attempted.add(lib)
        if (lib != "OpenCL-pixel") throw UnsatisfiedLinkError("missing $lib")
      },
      fileExists = { it == "/vendor/lib64/libOpenCL-pixel.so" },
    )

    assertTrue(result.accessible)
    assertEquals("OpenCL-pixel", result.loadedLibrary)
    assertEquals(listOf("OpenCL", "OpenCL-pixel"), attempted)
  }

  @Test
  fun probeOpenClFallsBackToMaliAndAdrenoLibraries() {
    val maliResult = GpuAvailability.probeOpenCl(
      loadLibrary = { lib ->
        if (lib != "GLES_mali") throw UnsatisfiedLinkError("missing $lib")
      },
      fileExists = { false },
    )
    assertTrue(maliResult.accessible)
    assertEquals("GLES_mali", maliResult.loadedLibrary)

    val adrenoResult = GpuAvailability.probeOpenCl(
      loadLibrary = { lib ->
        if (lib != "OpenCL_adreno") throw UnsatisfiedLinkError("missing $lib")
      },
      fileExists = { false },
    )
    assertTrue(adrenoResult.accessible)
    assertEquals("OpenCL_adreno", adrenoResult.loadedLibrary)
  }

  @Test
  fun probeOpenClReportsFailureWhenAllCandidatesUnavailable() {
    val result = GpuAvailability.probeOpenCl(
      loadLibrary = { lib -> throw UnsatisfiedLinkError("cannot load $lib") },
      fileExists = { it == "/vendor/lib64/libOpenCL.so" },
    )

    assertFalse(result.accessible)
    assertNull(result.loadedLibrary)
    assertEquals(GpuAvailability.CANDIDATE_LIBRARIES.size, result.attempts.size)
    // Linker failure remains authoritative even if file exists on disk.
    assertEquals(listOf("/vendor/lib64/libOpenCL.so"), result.foundPaths)
  }
}
