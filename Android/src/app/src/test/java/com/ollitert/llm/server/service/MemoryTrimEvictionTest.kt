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

import android.content.Context
import com.ollitert.llm.server.common.ServerMetrics
import com.ollitert.llm.server.data.allowlist.ModelCatalogMerger
import com.ollitert.llm.server.data.model.Model
import com.ollitert.llm.server.service.inference.ModelLifecycle
import io.mockk.mockk
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.atomic.AtomicBoolean

class MemoryTrimEvictionTest {

  private lateinit var lifecycle: ModelLifecycle
  private val testModel = Model(name = "DeepSeek-R1-Distill-Qwen-1.5B")

  @Before
  fun setUp() {
    ServerMetrics.resetForTesting()
    lifecycle = ModelLifecycle(
      context = mockk<Context>(relaxed = true),
      modelCatalogMerger = mockk<ModelCatalogMerger>(relaxed = true),
    )
  }

  @After
  fun tearDown() {
    lifecycle.destroy()
    ServerMetrics.resetForTesting()
  }

  @Test
  fun evictIdleConversationKvCacheRunsOnlyWhenIdle() {
    lifecycle.defaultModel = testModel
    val resetCalled = AtomicBoolean(false)
    val inferenceLock = Any()

    // Held request admission blocks eviction.
    val admission = requireNotNull(lifecycle.tryAcquireRequestAdmission())
    assertFalse(
      lifecycle.evictIdleConversationKvCache(inferenceLock) {
        resetCalled.set(true)
        true
      },
    )
    assertFalse(resetCalled.get())

    admission.close()

    // Once idle, KV reset executes.
    assertTrue(
      lifecycle.evictIdleConversationKvCache(inferenceLock) {
        resetCalled.set(true)
        true
      },
    )
    assertTrue(resetCalled.get())
  }

  @Test
  fun evictIdleModelForMemoryPressureUnloadsIdleModelAndMarksIdleUnloaded() {
    lifecycle.defaultModel = testModel
    lifecycle.modelCache[testModel.name] = testModel
    val cleanedModel = AtomicBoolean(false)

    // Active admission prevents unloading mid-request.
    val admission = requireNotNull(lifecycle.tryAcquireRequestAdmission())
    assertFalse(lifecycle.evictIdleModelForMemoryPressure { cleanedModel.set(true) })
    assertFalse(cleanedModel.get())
    assertEquals(testModel, lifecycle.defaultModel)

    admission.close()

    // Idle eviction unpublishes model, marks idle-unloaded, and cleans up.
    assertTrue(lifecycle.evictIdleModelForMemoryPressure { cleanedModel.set(true) })
    assertTrue(cleanedModel.get())
    assertNull(lifecycle.defaultModel)
    assertEquals(testModel.name, lifecycle.keepAliveUnloadedModelName)
    assertTrue(ServerMetrics.isIdleUnloaded.value)
  }

  @Test
  fun evictIdleModelSkipsWhenInferenceInProgress() {
    lifecycle.defaultModel = testModel
    ServerMetrics.onInferenceStarted()
    val cleaned = AtomicBoolean(false)

    assertFalse(lifecycle.evictIdleModelForMemoryPressure { cleaned.set(true) })
    assertFalse(cleaned.get())

    ServerMetrics.onInferenceCompleted()
  }
}
