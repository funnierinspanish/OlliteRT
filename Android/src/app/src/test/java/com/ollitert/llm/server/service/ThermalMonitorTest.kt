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

package com.ollitert.llm.server.service

import android.os.PowerManager
import com.ollitert.llm.server.common.ServerMetrics
import com.ollitert.llm.server.runtime.CpuTopology
import com.ollitert.llm.server.service.http.PrometheusRenderer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class ThermalMonitorTest {

  @Before
  fun setUp() {
    ServerMetrics.resetForTesting()
  }

  @After
  fun tearDown() {
    ServerMetrics.resetForTesting()
  }

  @Test
  fun mapsThermalStatusCodesToReadableLabels() {
    assertEquals("none", ThermalStateTracker.thermalStatusLabel(PowerManager.THERMAL_STATUS_NONE))
    assertEquals("light", ThermalStateTracker.thermalStatusLabel(PowerManager.THERMAL_STATUS_LIGHT))
    assertEquals("moderate", ThermalStateTracker.thermalStatusLabel(PowerManager.THERMAL_STATUS_MODERATE))
    assertEquals("severe", ThermalStateTracker.thermalStatusLabel(PowerManager.THERMAL_STATUS_SEVERE))
    assertEquals("critical", ThermalStateTracker.thermalStatusLabel(PowerManager.THERMAL_STATUS_CRITICAL))
    assertEquals("emergency", ThermalStateTracker.thermalStatusLabel(PowerManager.THERMAL_STATUS_EMERGENCY))
    assertEquals("shutdown", ThermalStateTracker.thermalStatusLabel(PowerManager.THERMAL_STATUS_SHUTDOWN))
    assertEquals("unknown", ThermalStateTracker.thermalStatusLabel(-1))
  }

  @Test
  fun sustainedSevereTriggersThrottlingAndModerateClearsIt() {
    var clock = 0L
    val tracker = ThermalStateTracker(sustainedSevereMs = 30_000L, nowMs = { clock })

    val start = tracker.update(PowerManager.THERMAL_STATUS_SEVERE)
    assertFalse("brief SEVERE spike must not throttle immediately", start.isThrottled)

    clock = 15_000L
    assertFalse("15s SEVERE is below sustained threshold", tracker.evaluate().isThrottled)

    clock = 30_000L
    val throttled = tracker.evaluate()
    assertTrue("30s sustained SEVERE must trigger throttling", throttled.isThrottled)
    assertEquals(2, CpuTopology.effectiveCpuThreadCount(basePerfCores = 4, thermalThrottled = throttled.isThrottled))

    val cleared = tracker.update(PowerManager.THERMAL_STATUS_MODERATE)
    assertFalse("dropping to MODERATE must clear throttling", cleared.isThrottled)
    assertEquals(4, CpuTopology.effectiveCpuThreadCount(basePerfCores = 4, thermalThrottled = cleared.isThrottled))
  }

  @Test
  fun criticalStatusTriggersImmediateThrottling() {
    val tracker = ThermalStateTracker(sustainedSevereMs = 30_000L, nowMs = { 1_000L })
    val snap = tracker.update(PowerManager.THERMAL_STATUS_CRITICAL)
    assertTrue(snap.isThrottled)
    assertEquals("critical", snap.statusLabel)
  }

  @Test
  fun prometheusRendersThermalAndOptimizationGauges() {
    ServerMetrics.setThermalStatus(PowerManager.THERMAL_STATUS_SEVERE, "severe", throttled = true)
    ServerMetrics.setActiveCpuThreadCount(2)
    ServerMetrics.recordInferenceMetrics(
      inputTokens = 10,
      outputTokens = 20,
      ttfbMs = 100,
      generationMs = 500,
      tokenCountSource = "native",
    )

    val output = PrometheusRenderer.render()
    assertTrue(output.contains("ollitert_thermal_status 3"))
    assertTrue(output.contains("ollitert_thermal_throttled 1"))
    assertTrue(output.contains("ollitert_cpu_thread_count 2"))
    assertTrue(output.contains("ollitert_native_token_accounting 1"))
  }
}
