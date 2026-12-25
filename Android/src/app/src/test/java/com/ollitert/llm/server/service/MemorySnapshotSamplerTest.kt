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

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class MemorySnapshotSamplerTest {

  private val sample = MemorySnapshot(
    nativeHeapBytes = 100L,
    appHeapUsedBytes = 200L,
    appTotalPssBytes = 300L,
    deviceAvailRamBytes = 400L,
    deviceTotalRamBytes = 500L,
  )

  @Before
  fun setUp() {
    MemorySnapshotSampler.resetForTesting()
  }

  @Test
  fun firstCallSamplesAndThrottlesWithinInterval() {
    var calls = 0
    val sinks = mutableListOf<MemorySnapshot>()

    assertTrue(MemorySnapshotSampler.sampleIfStale(2_000L, 1_000L, { calls++; sample }, { sinks.add(it) }))
    assertFalse(MemorySnapshotSampler.sampleIfStale(2_000L, 2_500L, { calls++; sample }, { sinks.add(it) }))
    assertTrue(MemorySnapshotSampler.sampleIfStale(2_000L, 3_000L, { calls++; sample }, { sinks.add(it) }))

    assertEquals(2, calls)
    assertEquals(2, sinks.size)
    assertEquals(sample, sinks.first())
  }

  @Test
  fun exceptionInProviderReturnsFalseWithoutInvokingSink() {
    var sinkCalled = false
    val result = MemorySnapshotSampler.sampleIfStale(
      minIntervalMs = 2_000L,
      nowMs = 1_000L,
      sampleProvider = { throw IllegalStateException("boom") },
      sink = { sinkCalled = true },
    )
    assertFalse(result)
    assertFalse(sinkCalled)
  }

  @Test
  fun nullSnapshotReturnsFalseWithoutInvokingSink() {
    var sinkCalled = false
    val result = MemorySnapshotSampler.sampleIfStale(
      minIntervalMs = 2_000L,
      nowMs = 1_000L,
      sampleProvider = { null },
      sink = { sinkCalled = true },
    )
    assertFalse(result)
    assertFalse(sinkCalled)
  }
}
