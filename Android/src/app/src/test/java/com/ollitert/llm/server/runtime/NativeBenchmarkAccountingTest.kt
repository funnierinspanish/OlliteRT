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

import com.ollitert.llm.server.common.ServerMetrics
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Before
import org.junit.Test

class NativeBenchmarkAccountingTest {

  @Before
  fun setUp() {
    ServerMetrics.resetForTesting()
  }

  @After
  fun tearDown() {
    ServerMetrics.resetForTesting()
  }

  @Test
  fun createNativeBenchmarkSnapshotValidatesValues() {
    val valid = createNativeBenchmarkSnapshot(
      prefillTokenCount = 24,
      decodeTokenCount = 64,
      prefillTokensPerSecond = 120.5,
      decodeTokensPerSecond = 22.8,
      timeToFirstTokenInSecond = 0.25,
    )
    assertNotNull(valid)
    valid!!
    assertEquals(24, valid.prefillTokenCount)
    assertEquals(64, valid.decodeTokenCount)
    assertEquals(120.5, valid.prefillTokensPerSecond, 0.001)
    assertEquals(22.8, valid.decodeTokensPerSecond, 0.001)
    assertEquals(250L, valid.timeToFirstTokenMs)

    assertNull(createNativeBenchmarkSnapshot(0, 0, 0.0, 0.0, 0.0))

    val sanitized = createNativeBenchmarkSnapshot(
      prefillTokenCount = 12,
      decodeTokenCount = 0,
      prefillTokensPerSecond = Double.NaN,
      decodeTokensPerSecond = Double.POSITIVE_INFINITY,
      timeToFirstTokenInSecond = -1.0,
    )
    assertNotNull(sanitized)
    sanitized!!
    assertEquals(0.0, sanitized.prefillTokensPerSecond, 0.0)
    assertEquals(0.0, sanitized.decodeTokensPerSecond, 0.0)
    assertEquals(0L, sanitized.timeToFirstTokenMs)
  }

  @Test
  fun serverMetricsPrefersNativeThroughputAndTracksSource() {
    ServerMetrics.recordInferenceMetrics(
      inputTokens = 18,
      outputTokens = 64,
      ttfbMs = 500,
      generationMs = 4000,
      nativePrefillSpeed = 95.25,
      nativeDecodeSpeed = 24.5,
      tokenCountSource = "native",
    )

    assertEquals("native", ServerMetrics.lastTokenCountSource.value)
    assertEquals(18, ServerMetrics.lastPromptTokens.value)
    assertEquals(64, ServerMetrics.lastCompletionTokens.value)
    assertEquals(95.25, ServerMetrics.lastPrefillSpeed.value, 0.001)
    assertEquals(24.5, ServerMetrics.lastDecodeSpeed.value, 0.001)

    // Estimated fallback when native speeds are absent/zero.
    ServerMetrics.recordInferenceMetrics(
      inputTokens = 20,
      outputTokens = 50,
      ttfbMs = 200,
      generationMs = 1000,
    )
    assertEquals("estimated", ServerMetrics.lastTokenCountSource.value)
    assertEquals(100.0, ServerMetrics.lastPrefillSpeed.value, 0.001)
    assertEquals(50.0, ServerMetrics.lastDecodeSpeed.value, 0.001)
  }
}
