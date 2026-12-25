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

import com.ollitert.llm.server.data.prefs.ConfigKeys
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceHardwareProfileTest {

  private val gib = 1024L * 1024 * 1024

  @Test
  fun detectTierMapsTargetPixelsAccurately() {
    // Unknown / JVM stub totalMem
    assertEquals(DeviceTier.STANDARD, DeviceHardwareProfile.detectTier(0L))
    // Pixel 3 (4 GB -> ~3.7 GiB kernel-visible)
    assertEquals(DeviceTier.LOW_RAM, DeviceHardwareProfile.detectTier((3.7 * gib).toLong()))
    // Generic 6 GB device
    assertEquals(DeviceTier.STANDARD, DeviceHardwareProfile.detectTier(6L * gib))
    // Pixel 6 Pro (12 GB -> ~11.3 GiB kernel-visible)
    assertEquals(DeviceTier.MID_RAM, DeviceHardwareProfile.detectTier((11.3 * gib).toLong()))
    // Pixel 9 Pro XL (16 GB -> ~15.2 GiB kernel-visible)
    assertEquals(DeviceTier.HIGH_RAM, DeviceHardwareProfile.detectTier((15.2 * gib).toLong()))
  }

  @Test
  fun tierProfilesConfigureContextVisionAndMtpDefaults() {
    val high = DeviceHardwareProfile.profileForTier(DeviceTier.HIGH_RAM)
    assertEquals(32_768, high.maxDefaultContextTokens)
    assertEquals(16_384, high.recommendedDefaultContextTokens)
    assertTrue(high.visionAudioEnabledByDefault)
    assertTrue(high.defaultSpeculativeDecoding)

    val mid = DeviceHardwareProfile.profileForTier(DeviceTier.MID_RAM)
    assertEquals(16_384, mid.maxDefaultContextTokens)
    assertEquals(8_192, mid.recommendedDefaultContextTokens)
    assertTrue(mid.visionAudioEnabledByDefault)
    assertTrue(mid.defaultSpeculativeDecoding)

    val low = DeviceHardwareProfile.profileForTier(DeviceTier.LOW_RAM)
    assertEquals(2_048, low.maxDefaultContextTokens)
    assertEquals(1_024, low.recommendedDefaultContextTokens)
    assertFalse(low.visionAudioEnabledByDefault)
    assertFalse(low.defaultSpeculativeDecoding)
  }

  @Test
  fun resolveDefaultMaxTokensRespectsTierAndModelBounds() {
    val high = DeviceHardwareProfile.profileForTier(DeviceTier.HIGH_RAM)
    assertEquals(16_384, DeviceHardwareProfile.resolveDefaultMaxTokens(4_000, 32_000, high))
    assertEquals(4_096, DeviceHardwareProfile.resolveDefaultMaxTokens(4_096, 4_096, high))

    val mid = DeviceHardwareProfile.profileForTier(DeviceTier.MID_RAM)
    assertEquals(8_192, DeviceHardwareProfile.resolveDefaultMaxTokens(4_000, 32_000, mid))

    val low = DeviceHardwareProfile.profileForTier(DeviceTier.LOW_RAM)
    assertEquals(2_048, DeviceHardwareProfile.resolveDefaultMaxTokens(4_096, 32_000, low))
    assertEquals(1_024, DeviceHardwareProfile.resolveDefaultMaxTokens(1_024, 4_096, low))
  }

  @Test
  fun resolveEffectiveDefaultsLayersTierContextAndSpecDec() {
    val base = mapOf<String, Any>(
      ConfigKeys.TEMPERATURE.id to 1.0f,
      ConfigKeys.MAX_TOKENS.id to 4_000,
      ConfigKeys.ENABLE_SPECULATIVE_DECODING.id to false,
    )

    val high = DeviceHardwareProfile.resolveEffectiveDefaults(
      baseDefaults = base,
      modelMaxContextLength = 32_000,
      supportsSpeculativeDecoding = true,
      profile = DeviceHardwareProfile.profileForTier(DeviceTier.HIGH_RAM),
    )
    assertEquals(16_384, high[ConfigKeys.MAX_TOKENS.id])
    assertEquals(true, high[ConfigKeys.ENABLE_SPECULATIVE_DECODING.id])
    assertEquals(1.0f, high[ConfigKeys.TEMPERATURE.id])

    val highNoMtp = DeviceHardwareProfile.resolveEffectiveDefaults(
      baseDefaults = base,
      modelMaxContextLength = 8_192,
      supportsSpeculativeDecoding = false,
      profile = DeviceHardwareProfile.profileForTier(DeviceTier.HIGH_RAM),
    )
    assertEquals(8_192, highNoMtp[ConfigKeys.MAX_TOKENS.id])
    assertEquals(false, highNoMtp[ConfigKeys.ENABLE_SPECULATIVE_DECODING.id])

    val mid = DeviceHardwareProfile.resolveEffectiveDefaults(
      baseDefaults = base,
      modelMaxContextLength = 32_000,
      supportsSpeculativeDecoding = true,
      profile = DeviceHardwareProfile.profileForTier(DeviceTier.MID_RAM),
    )
    assertEquals(8_192, mid[ConfigKeys.MAX_TOKENS.id])
    assertEquals(true, mid[ConfigKeys.ENABLE_SPECULATIVE_DECODING.id])

    val low = DeviceHardwareProfile.resolveEffectiveDefaults(
      baseDefaults = base,
      modelMaxContextLength = 32_000,
      supportsSpeculativeDecoding = true,
      profile = DeviceHardwareProfile.profileForTier(DeviceTier.LOW_RAM),
    )
    assertEquals(2_048, low[ConfigKeys.MAX_TOKENS.id])
    assertEquals(false, low[ConfigKeys.ENABLE_SPECULATIVE_DECODING.id])

    val standard = DeviceHardwareProfile.resolveEffectiveDefaults(
      baseDefaults = base,
      modelMaxContextLength = 32_000,
      supportsSpeculativeDecoding = true,
      profile = DeviceHardwareProfile.profileForTier(DeviceTier.STANDARD),
    )
    assertEquals(4_000, standard[ConfigKeys.MAX_TOKENS.id])
    assertEquals(false, standard[ConfigKeys.ENABLE_SPECULATIVE_DECODING.id])
  }

  @Test
  fun isTensorG4OrNewerMatchesOnlyG4Plus() {
    assertTrue(DeviceHardwareProfile.isTensorG4OrNewer("gs401", "Pixel 9 Pro XL", "komodo"))
    assertTrue(DeviceHardwareProfile.isTensorG4OrNewer("zumapro", "Pixel 9", "tokay"))
    assertTrue(DeviceHardwareProfile.isTensorG4OrNewer("laguna", "Pixel 10", "frankel"))

    assertFalse(DeviceHardwareProfile.isTensorG4OrNewer("gs101", "Pixel 6 Pro", "raven"))
    assertFalse(DeviceHardwareProfile.isTensorG4OrNewer("gs201", "Pixel 7 Pro", "cheetah"))
    assertFalse(DeviceHardwareProfile.isTensorG4OrNewer("zuma", "Pixel 8 Pro", "husky"))
    assertFalse(DeviceHardwareProfile.isTensorG4OrNewer("sdm845", "Pixel 3", "blueline"))
  }

  @Test
  fun hasTensorNpuDispatchLibraryRejectsMissingAndQualcommCollision() {
    assertFalse(DeviceHardwareProfile.hasTensorNpuDispatchLibrary(null))
    assertFalse(DeviceHardwareProfile.hasTensorNpuDispatchLibrary("/app/lib/arm64") { false })

    assertTrue(
      DeviceHardwareProfile.hasTensorNpuDispatchLibrary("/app/lib/arm64") { path ->
        path.endsWith("libLiteRtDispatch_GoogleTensor.so")
      }
    )

    assertTrue(
      DeviceHardwareProfile.hasTensorNpuDispatchLibrary("/app/lib/arm64") { path ->
        path.endsWith("liblitert_npu_runtime_google_tensor.so")
      }
    )

    // Must reject if Qualcomm QNN dispatch library is co-bundled (loader collision).
    assertFalse(
      DeviceHardwareProfile.hasTensorNpuDispatchLibrary("/app/lib/arm64") { path ->
        path.endsWith("libLiteRtDispatch_GoogleTensor.so") ||
          path.endsWith("libLiteRtDispatch_Qualcomm.so")
      }
    )
  }

  @Test
  fun supportsFloat16GpuActivationsCoversTargetPixelsAndOpenCl() {
    assertTrue(DeviceHardwareProfile.supportsFloat16GpuActivations("gs401", "Pixel 9 Pro XL", "komodo", null))
    assertTrue(DeviceHardwareProfile.supportsFloat16GpuActivations("gs101", "Pixel 6 Pro", "raven", null))
    assertTrue(DeviceHardwareProfile.supportsFloat16GpuActivations("sdm845", "Pixel 3", "blueline", null))
    assertTrue(DeviceHardwareProfile.supportsFloat16GpuActivations("unknown", "Generic", "generic", "OpenCL"))
    assertFalse(DeviceHardwareProfile.supportsFloat16GpuActivations("unknown", "Generic", "generic", null))
  }
}
