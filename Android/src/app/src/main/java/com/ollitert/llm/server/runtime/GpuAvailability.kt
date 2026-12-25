/*
 * Copyright 2025 Google LLC
 * Modifications Copyright 2025-2026 @NightMean (https://github.com/NightMean)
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

import android.os.Build
import android.util.Log
import com.ollitert.llm.server.common.SOC
import com.ollitert.llm.server.data.model.EventCategory
import com.ollitert.llm.server.data.model.LogLevel
import com.ollitert.llm.server.data.repository.RequestLogStore
import java.io.File

private const val TAG = "OlliteRT.GpuAvailability"

data class OpenClProbeResult(
  val accessible: Boolean,
  val loadedLibrary: String?,
  val attempts: List<String>,
  val foundPaths: List<String>,
)

object GpuAvailability {
  internal val CANDIDATE_LIBRARIES: List<String> = listOf(
    "OpenCL",
    "OpenCL-pixel",
    "GLES_mali",
    "OpenCL_adreno",
  )

  internal val SEARCH_PATHS: List<String> = listOf(
    "/system/lib64/libOpenCL.so",
    "/system/lib/libOpenCL.so",
    "/system/vendor/lib64/libOpenCL.so",
    "/system/vendor/lib/libOpenCL.so",
    "/vendor/lib64/libOpenCL.so",
    "/vendor/lib/libOpenCL.so",
    "/system/lib64/libOpenCL-pixel.so",
    "/system/lib/libOpenCL-pixel.so",
    "/system/vendor/lib64/libOpenCL-pixel.so",
    "/system/vendor/lib/libOpenCL-pixel.so",
    "/vendor/lib64/libOpenCL-pixel.so",
    "/vendor/lib/libOpenCL-pixel.so",
    "/system/lib64/libGLES_mali.so",
    "/system/lib/libGLES_mali.so",
    "/system/vendor/lib64/libGLES_mali.so",
    "/system/vendor/lib/libGLES_mali.so",
    "/vendor/lib64/libGLES_mali.so",
    "/vendor/lib/libGLES_mali.so",
    "/system/lib64/libOpenCL_adreno.so",
    "/system/lib/libOpenCL_adreno.so",
    "/system/vendor/lib64/libOpenCL_adreno.so",
    "/system/vendor/lib/libOpenCL_adreno.so",
    "/vendor/lib64/libOpenCL_adreno.so",
    "/vendor/lib/libOpenCL_adreno.so",
  )

  /**
   * Probes candidate OpenCL/vendor GPU library names in linker order.
   * Linker accessibility ([loadLibrary]) is authoritative; [fileExists] is diagnostic only
   * because `/vendor` libraries may exist on disk yet be blocked by linker namespaces.
   */
  internal fun probeOpenCl(
    loadLibrary: (String) -> Unit = System::loadLibrary,
    fileExists: (String) -> Boolean = { File(it).exists() },
  ): OpenClProbeResult {
    val attempts = mutableListOf<String>()
    var loadedLibrary: String? = null

    for (candidate in CANDIDATE_LIBRARIES) {
      val ok = try {
        loadLibrary(candidate)
        attempts.add("$candidate=OK")
        true
      } catch (e: UnsatisfiedLinkError) {
        attempts.add("$candidate=FAIL(${e.message})")
        false
      } catch (e: SecurityException) {
        attempts.add("$candidate=FAIL(${e.message})")
        false
      }
      if (ok) {
        loadedLibrary = candidate
        break
      }
    }

    val foundPaths = SEARCH_PATHS.filter(fileExists)
    return OpenClProbeResult(
      accessible = loadedLibrary != null,
      loadedLibrary = loadedLibrary,
      attempts = attempts,
      foundPaths = foundPaths,
    )
  }

  val probeResult: OpenClProbeResult by lazy {
    Log.i(
      TAG,
      "OpenCL probe: device=${Build.DEVICE} model=${Build.MODEL} SOC=$SOC SDK=${Build.VERSION.SDK_INT}",
    )
    val result = probeOpenCl()
    Log.i(
      TAG,
      "OpenCL probe result: accessible=${result.accessible}, loaded=${result.loadedLibrary}, " +
        "attempts=${result.attempts}, paths_found=${result.foundPaths}",
    )
    if (!result.accessible) {
      RequestLogStore.addEvent(
        "OpenCL probe: accessible=false, attempts=${result.attempts.joinToString()}, " +
          "found=${result.foundPaths.map { it.removePrefix("/system").removePrefix("/") }}",
        level = LogLevel.WARNING,
        category = EventCategory.MODEL,
      )
    }
    result
  }

  val isOpenClAccessible: Boolean
    get() = probeResult.accessible

  val loadedLibraryName: String?
    get() = probeResult.loadedLibrary
}
