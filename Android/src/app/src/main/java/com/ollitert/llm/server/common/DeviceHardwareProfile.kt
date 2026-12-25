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

package com.ollitert.llm.server.common

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import com.ollitert.llm.server.data.prefs.ConfigKeys
import java.io.File

private const val GIB = 1024L * 1024 * 1024

/** Hardware RAM tier used for safe context, multimodal, and MTP defaults. */
enum class DeviceTier(val label: String) {
  HIGH_RAM("high_ram"),
  MID_RAM("mid_ram"),
  STANDARD("standard"),
  LOW_RAM("low_ram"),
}

data class DeviceTierProfile(
  val tier: DeviceTier,
  val maxDefaultContextTokens: Int?,
  val recommendedDefaultContextTokens: Int?,
  val visionAudioEnabledByDefault: Boolean,
  val defaultSpeculativeDecoding: Boolean,
)

/**
 * Pure device-capability and tier classification helpers tailored for Pixel 9 Pro XL
 * (Tensor G4 / 16 GB), Pixel 6 Pro (Tensor G1 / 12 GB), and Pixel 3 (SD845 / 4 GB).
 */
object DeviceHardwareProfile {
  internal val TENSOR_NPU_DISPATCH_LIBS = listOf(
    "libLiteRtDispatch_GoogleTensor.so",
    "liblitert_npu_runtime_google_tensor.so",
  )

  internal const val QUALCOMM_NPU_DISPATCH_LIB = "libLiteRtDispatch_Qualcomm.so"

  fun detectTier(totalRamBytes: Long): DeviceTier = when {
    totalRamBytes <= 0L -> DeviceTier.STANDARD
    totalRamBytes < 6L * GIB -> DeviceTier.LOW_RAM
    totalRamBytes < 8L * GIB -> DeviceTier.STANDARD
    totalRamBytes < 14L * GIB -> DeviceTier.MID_RAM
    else -> DeviceTier.HIGH_RAM
  }

  fun profileForTier(tier: DeviceTier): DeviceTierProfile = when (tier) {
    DeviceTier.HIGH_RAM -> DeviceTierProfile(
      tier = DeviceTier.HIGH_RAM,
      maxDefaultContextTokens = 32_768,
      recommendedDefaultContextTokens = 16_384,
      visionAudioEnabledByDefault = true,
      defaultSpeculativeDecoding = true,
    )
    DeviceTier.MID_RAM -> DeviceTierProfile(
      tier = DeviceTier.MID_RAM,
      maxDefaultContextTokens = 16_384,
      recommendedDefaultContextTokens = 8_192,
      visionAudioEnabledByDefault = true,
      defaultSpeculativeDecoding = true,
    )
    DeviceTier.LOW_RAM -> DeviceTierProfile(
      tier = DeviceTier.LOW_RAM,
      maxDefaultContextTokens = 2_048,
      recommendedDefaultContextTokens = 1_024,
      visionAudioEnabledByDefault = false,
      defaultSpeculativeDecoding = false,
    )
    DeviceTier.STANDARD -> DeviceTierProfile(
      tier = DeviceTier.STANDARD,
      maxDefaultContextTokens = null,
      recommendedDefaultContextTokens = null,
      visionAudioEnabledByDefault = true,
      defaultSpeculativeDecoding = false,
    )
  }

  /**
   * Resolves the effective default context limit for a model when the user has not
   * persisted an explicit override in preferences.
   */
  fun resolveDefaultMaxTokens(
    baseMaxTokens: Int,
    modelMaxContextLength: Int?,
    profile: DeviceTierProfile,
  ): Int {
    val tierMax = profile.maxDefaultContextTokens ?: return baseMaxTokens
    val upperBound = modelMaxContextLength?.takeIf { it > 0 }?.coerceAtMost(tierMax) ?: tierMax
    return when (profile.tier) {
      DeviceTier.LOW_RAM -> baseMaxTokens.coerceAtMost(upperBound)
      DeviceTier.MID_RAM,
      DeviceTier.HIGH_RAM -> {
        val recommended = profile.recommendedDefaultContextTokens ?: return baseMaxTokens.coerceAtMost(upperBound)
        baseMaxTokens.coerceAtLeast(recommended).coerceAtMost(upperBound)
      }
      DeviceTier.STANDARD -> baseMaxTokens
    }
  }

  /**
   * Resolves effective UI/reset default values by layering RAM-tier context and
   * speculative-decoding defaults onto the model's base allowlist defaults.
   */
  fun resolveEffectiveDefaults(
    baseDefaults: Map<String, Any>,
    modelMaxContextLength: Int?,
    supportsSpeculativeDecoding: Boolean,
    profile: DeviceTierProfile,
  ): Map<String, Any> {
    val updated = baseDefaults.toMutableMap()
    val baseMaxTokens = (baseDefaults[ConfigKeys.MAX_TOKENS.id] as? Number)?.toInt()
    if (baseMaxTokens != null && baseMaxTokens > 0) {
      val resolvedMax = resolveDefaultMaxTokens(baseMaxTokens, modelMaxContextLength, profile)
      if (resolvedMax > 0) {
        updated[ConfigKeys.MAX_TOKENS.id] = resolvedMax
      }
    }
    if (supportsSpeculativeDecoding) {
      updated[ConfigKeys.ENABLE_SPECULATIVE_DECODING.id] = profile.defaultSpeculativeDecoding
    }
    return updated.toMap()
  }

  /**
   * Detects Google Tensor G4 or newer (Pixel 9 family / Pixel 10 family).
   * Explicitly excludes Tensor G1 (Pixel 6), G2 (Pixel 7), G3 (Pixel 8), and SD845 (Pixel 3).
   */
  fun isTensorG4OrNewer(soc: String, model: String, device: String): Boolean {
    val s = soc.lowercase()
    val m = model.lowercase()
    val d = device.lowercase()
    val combined = "$s $m $d"

    val excluded = listOf(
      "gs101", "raven", "oriole", "bluejay", "pixel 6",
      "gs201", "cheetah", "panther", "lynx", "pixel 7",
      "pixel 8", "shiba", "husky", "akita",
      "sdm845", "blueline", "crosshatch", "pixel 3",
    )
    if (excluded.any { combined.contains(it) }) return false

    // Plain "zuma" without "pro" is Tensor G3.
    if (s == "zuma") return false

    val tensorG4PlusMarkers = listOf(
      "gs401", "zumapro", "zuma pro", "tensor g4", "laguna", "tensor g5",
      "komodo", "caiman", "tokay", "comet", "pixel 9", "pixel 10",
    )
    return tensorG4PlusMarkers.any { combined.contains(it) }
  }

  /**
   * Checks whether Google Tensor NPU dispatch libraries are packaged in [nativeLibraryDir]
   * without a conflicting Qualcomm QNN dispatch library in the same APK.
   */
  fun hasTensorNpuDispatchLibrary(
    nativeLibraryDir: String?,
    fileExists: (String) -> Boolean = { File(it).exists() },
  ): Boolean {
    if (nativeLibraryDir.isNullOrBlank()) return false
    val base = nativeLibraryDir.trimEnd('/')
    if (fileExists("$base/$QUALCOMM_NPU_DISPATCH_LIB")) return false
    return TENSOR_NPU_DISPATCH_LIBS.any { fileExists("$base/$it") }
  }

  /**
   * Enables FP16 GPU activations by default on supported Mali-G715/G78, Adreno 630+,
   * and OpenCL-accessible devices. Engine initialization retains a safe fallback to
   * default precision if a specific driver rejects FP16.
   */
  fun supportsFloat16GpuActivations(
    soc: String,
    model: String,
    device: String,
    loadedOpenClLib: String?,
  ): Boolean {
    if (loadedOpenClLib != null) return true
    val combined = "${soc.lowercase()} ${model.lowercase()} ${device.lowercase()}"
    val knownSupported = listOf(
      "gs401", "zumapro", "komodo", "caiman", "tokay", "pixel 9",
      "gs101", "raven", "oriole", "pixel 6",
      "sdm845", "blueline", "crosshatch", "pixel 3",
      "mali-g715", "mali-g78", "adreno",
    )
    return knownSupported.any { combined.contains(it) }
  }

  fun detectCurrentProfile(context: Context): DeviceTierProfile {
    val totalRamBytes = try {
      val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
      if (am != null) {
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)
        memInfo.totalMem
      } else {
        0L
      }
    } catch (_: Exception) {
      0L
    }
    return profileForTier(detectTier(totalRamBytes))
  }

  fun isCurrentDeviceTensorG4OrNewer(): Boolean =
    isTensorG4OrNewer(
      soc = SOC,
      model = Build.MODEL.orEmpty(),
      device = Build.DEVICE.orEmpty(),
    )

  fun currentDeviceSupportsFloat16Gpu(loadedOpenClLib: String?): Boolean =
    supportsFloat16GpuActivations(
      soc = SOC,
      model = Build.MODEL.orEmpty(),
      device = Build.DEVICE.orEmpty(),
      loadedOpenClLib = loadedOpenClLib,
    )
}
