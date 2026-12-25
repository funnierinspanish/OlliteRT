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

import com.ollitert.llm.server.data.model.Model
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import kotlin.io.path.createTempDirectory

class LiteRtCacheManagerTest {

  private lateinit var cacheRoot: File

  @Before
  fun setUp() {
    cacheRoot = createTempDirectory("litert-cache-test").toFile()
  }

  @After
  fun tearDown() {
    cacheRoot.deleteRecursively()
  }

  @Test
  fun cacheVersionKeyIsDeterministicAndSanitized() {
    val modelA = Model(name = "Gemma-4-E2B", version = "abc/123", downloadFileName = "model v1?.litertlm")
    val modelB = Model(name = "Gemma-4-E2B", version = "abc/123", downloadFileName = "model v1?.litertlm")
    val modelC = Model(name = "Gemma-4-E2B", version = "def/456", downloadFileName = "model v1?.litertlm")

    val keyA = LiteRtCacheManager.cacheVersionKey(modelA)
    val keyB = LiteRtCacheManager.cacheVersionKey(modelB)
    val keyC = LiteRtCacheManager.cacheVersionKey(modelC)

    assertEquals(keyA, keyB)
    assertNotEquals(keyA, keyC)
    assertFalse("key must not contain path separators", keyA.contains('/'))
    assertFalse("key must not contain question marks", keyA.contains('?'))
  }

  @Test
  fun hasPopulatedCacheIgnoresEmptyDirAndLastUsedMarker() {
    val dir = LiteRtCacheManager.cacheDirFor(cacheRoot, "model_a", "v1")
    assertFalse(LiteRtCacheManager.hasPopulatedCache(dir))

    assertTrue(dir.mkdirs())
    assertFalse(LiteRtCacheManager.hasPopulatedCache(dir))

    File(dir, ".last_used").writeText("1234")
    assertFalse("only .last_used marker must not count as populated", LiteRtCacheManager.hasPopulatedCache(dir))

    File(dir, "compiled.xnnpack_cache").writeBytes(ByteArray(0))
    assertFalse("zero-byte file must not count as populated", LiteRtCacheManager.hasPopulatedCache(dir))

    File(dir, "compiled.xnnpack_cache").writeBytes(ByteArray(16) { 1 })
    assertTrue(LiteRtCacheManager.hasPopulatedCache(dir))
  }

  @Test
  fun maxCacheBytesScalesByDeviceStorage() {
    val gib = 1024L * 1024 * 1024
    assertEquals(2L * gib, LiteRtCacheManager.maxCacheBytesForStorage(64_000_000_000L))
    assertEquals(4L * gib, LiteRtCacheManager.maxCacheBytesForStorage(128_000_000_000L))
    assertEquals(6L * gib, LiteRtCacheManager.maxCacheBytesForStorage(256_000_000_000L))
  }

  @Test
  fun enforceCacheBudgetEvictsOlderEntriesAfterColdCompile() {
    val oldDir = LiteRtCacheManager.prepareCacheDir(cacheRoot, "old_model", "v1", maxCacheBytes = 10_000L, nowMs = 1_000L)!!
    File(oldDir, "weights.cache").writeBytes(ByteArray(600))

    val activeDir = LiteRtCacheManager.prepareCacheDir(cacheRoot, "new_model", "v1", maxCacheBytes = 10_000L, nowMs = 2_000L)!!
    // Simulate Engine.initialize() writing a large compiled cache after prepareCacheDir().
    File(activeDir, "compiled.cache").writeBytes(ByteArray(900))
    assertTrue(oldDir.exists())

    LiteRtCacheManager.enforceCacheBudget(cacheRoot, "new_model", "v1", maxCacheBytes = 1_000L)

    assertFalse("older cache dir should be evicted after post-init growth", oldDir.exists())
    assertTrue("active cache dir must be preserved", activeDir.exists())
  }

  @Test
  fun prepareCacheDirEvictsLeastRecentlyUsedAndPreservesActive() {
    val oldDir = LiteRtCacheManager.prepareCacheDir(cacheRoot, "old_model", "v1", maxCacheBytes = 1000L, nowMs = 1_000L)!!
    File(oldDir, "weights.cache").writeBytes(ByteArray(600))

    val midDir = LiteRtCacheManager.prepareCacheDir(cacheRoot, "mid_model", "v1", maxCacheBytes = 1000L, nowMs = 2_000L)!!
    File(midDir, "weights.cache").writeBytes(ByteArray(500))

    // Activating new_model with maxCacheBytes=500 should evict old_model (604B) then mid_model (504B) to fit <= 500B.
    val activeDir = LiteRtCacheManager.prepareCacheDir(cacheRoot, "new_model", "v1", maxCacheBytes = 500L, nowMs = 3_000L)
    assertNotNull(activeDir)
    assertTrue(activeDir!!.exists())
    assertFalse("oldest cache dir should be evicted", oldDir.exists())
    assertFalse("middle cache dir should be evicted to meet cap", midDir.exists())
    assertFalse("empty parent dir should be removed", oldDir.parentFile!!.exists())
  }

  @Test
  fun retireOlderVersionCachesRemovesOnlyPreviousVersions() {
    val v1 = LiteRtCacheManager.cacheDirFor(cacheRoot, "gemma", "v1").apply { mkdirs() }
    val v2 = LiteRtCacheManager.cacheDirFor(cacheRoot, "gemma", "v2").apply { mkdirs() }
    val other = LiteRtCacheManager.cacheDirFor(cacheRoot, "qwen", "v1").apply { mkdirs() }

    val removed = LiteRtCacheManager.retireOlderVersionCaches(cacheRoot, "gemma", "v2")

    assertEquals(1, removed)
    assertFalse(v1.exists())
    assertTrue(v2.exists())
    assertTrue(other.exists())
  }

  @Test
  fun deleteModelCacheRemovesOnlyTargetModel() {
    val target = LiteRtCacheManager.cacheDirFor(cacheRoot, "gemma", "v1").apply { mkdirs() }
    val other = LiteRtCacheManager.cacheDirFor(cacheRoot, "qwen", "v1").apply { mkdirs() }

    assertTrue(LiteRtCacheManager.deleteModelCache(cacheRoot, "gemma"))
    assertFalse(target.exists())
    assertFalse(target.parentFile!!.exists())
    assertTrue(other.exists())
  }
}
