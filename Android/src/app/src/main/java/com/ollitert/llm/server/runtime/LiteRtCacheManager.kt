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

import android.content.Context
import android.os.Environment
import android.os.StatFs
import android.util.Log
import com.ollitert.llm.server.data.model.Model
import java.io.File
import java.security.MessageDigest

private const val TAG = "OlliteRT.CacheMgr"
private const val CACHE_ROOT_DIR_NAME = "litert_cache"
private const val LAST_USED_MARKER = ".last_used"
private const val GIB = 1024L * 1024 * 1024
private const val HUNDRED_GB_DECIMAL = 100_000_000_000L
private const val TWO_HUNDRED_GB_DECIMAL = 200_000_000_000L
private const val MIN_CACHE_CAP_BYTES = 1L * GIB
private const val SMALL_DEVICE_CACHE_CAP_BYTES = 2L * GIB
private const val LARGE_DEVICE_CACHE_CAP_BYTES = 4L * GIB
private const val XLARGE_DEVICE_CACHE_CAP_BYTES = 6L * GIB
private val SAFE_KEY_REGEX = Regex("[^a-zA-Z0-9._-]")

/**
 * Manages persistent per-model LiteRT compiled-artifact / shader cache directories
 * under `noBackupFilesDir/litert_cache/<normalizedName>/<versionKey>` with LRU
 * size capping and cleanup on model retirement/deletion.
 */
object LiteRtCacheManager {

  fun cacheRoot(context: Context): File {
    val baseDir = context.noBackupFilesDir ?: context.filesDir
    return File(baseDir, CACHE_ROOT_DIR_NAME)
  }

  /**
   * Produces a deterministic, filesystem-safe key uniquely identifying a model artifact
   * revision so upgrades automatically isolate their compiled cache.
   */
  fun cacheVersionKey(model: Model): String {
    val raw = if (model.imported) {
      model.storageFileName
    } else {
      "${model.version}_${model.downloadFileName}"
    }
    return sanitizeVersionKey(raw)
  }

  internal fun sanitizeVersionKey(raw: String): String {
    val hash = sha256Short(raw)
    val prefix = SAFE_KEY_REGEX.replace(raw, "_")
      .trim('_')
      .take(48)
      .ifEmpty { "model" }
    return "${prefix}_${hash}"
  }

  internal fun cacheDirFor(cacheRoot: File, modelNormalizedName: String, versionKey: String): File {
    val safeModel = SAFE_KEY_REGEX.replace(modelNormalizedName, "_").ifEmpty { "model" }
    val safeVersion = SAFE_KEY_REGEX.replace(versionKey, "_").ifEmpty { "default" }
    return File(File(cacheRoot, safeModel), safeVersion)
  }

  /**
   * Returns `true` iff [cacheDir] exists and contains at least one non-empty file
   * other than the internal LRU timestamp marker.
   */
  fun hasPopulatedCache(cacheDir: File): Boolean {
    if (!cacheDir.isDirectory) return false
    return cacheDir.walkTopDown().any { file ->
      file.isFile && file.name != LAST_USED_MARKER && file.length() > 0L
    }
  }

  fun hasPopulatedCache(context: Context, model: Model): Boolean {
    val dir = cacheDirFor(cacheRoot(context), model.normalizedName, cacheVersionKey(model))
    return hasPopulatedCache(dir)
  }

  /**
   * Computes a device-appropriate cache ceiling based on `/data` total size:
   * 6 GiB on >= 200 GB devices (Pixel 9 Pro XL 256 GB), 4 GiB on >= 100 GB devices
   * (Pixel 6 Pro / 128 GB), and 2 GiB on smaller devices (Pixel 3 64 GB), bounded
   * within [1 GiB, 6 GiB].
   */
  fun maxCacheBytesForStorage(totalDataBytes: Long): Long {
    val raw = when {
      totalDataBytes >= TWO_HUNDRED_GB_DECIMAL -> XLARGE_DEVICE_CACHE_CAP_BYTES
      totalDataBytes >= HUNDRED_GB_DECIMAL -> LARGE_DEVICE_CACHE_CAP_BYTES
      else -> SMALL_DEVICE_CACHE_CAP_BYTES
    }
    return raw.coerceIn(MIN_CACHE_CAP_BYTES, XLARGE_DEVICE_CACHE_CAP_BYTES)
  }

  /**
   * Creates/updates the model cache directory, touches its LRU marker, and evicts
   * least-recently-used sibling/other-model version directories if total cache usage
   * exceeds [maxCacheBytes]. The active directory is never evicted.
   */
  internal fun prepareCacheDir(
    cacheRoot: File,
    modelNormalizedName: String,
    versionKey: String,
    maxCacheBytes: Long,
    nowMs: Long = System.currentTimeMillis(),
  ): File? {
    val targetDir = cacheDirFor(cacheRoot, modelNormalizedName, versionKey)
    try {
      if (!targetDir.exists() && !targetDir.mkdirs()) {
        Log.w(TAG, "Failed to create LiteRT cache dir: ${targetDir.absolutePath}")
        return null
      }
      touchMarker(targetDir, nowMs)
      evictLruIfNeeded(cacheRoot, targetDir, maxCacheBytes)
      return targetDir
    } catch (e: Exception) {
      Log.w(TAG, "Failed to prepare LiteRT cache dir ${targetDir.absolutePath}: ${e.message}")
      return null
    }
  }

  fun resolveAndPrepareCacheDir(context: Context, model: Model): File? {
    val root = cacheRoot(context)
    val totalDataBytes = try {
      StatFs(Environment.getDataDirectory().path).totalBytes
    } catch (e: Exception) {
      Log.w(TAG, "Failed to query total data storage for cache cap: ${e.message}")
      0L
    }
    val maxBytes = maxCacheBytesForStorage(totalDataBytes)
    val prepared = prepareCacheDir(
      cacheRoot = root,
      modelNormalizedName = model.normalizedName,
      versionKey = cacheVersionKey(model),
      maxCacheBytes = maxBytes,
    )
    if (prepared != null) {
      Log.i(TAG, "Using persistent LiteRT cacheDir=${prepared.absolutePath} (cap=${maxBytes / (1024 * 1024)}MiB)")
    }
    return prepared
  }

  /**
   * Enforces the LRU cache ceiling after engine initialization writes new compiled
   * artifacts into [versionKey]'s cache directory. The active directory is preserved.
   */
  internal fun enforceCacheBudget(
    cacheRoot: File,
    modelNormalizedName: String,
    versionKey: String,
    maxCacheBytes: Long,
  ) {
    val targetDir = cacheDirFor(cacheRoot, modelNormalizedName, versionKey)
    if (!targetDir.isDirectory) return
    evictLruIfNeeded(cacheRoot, targetDir, maxCacheBytes)
  }

  fun enforceCacheBudget(context: Context, model: Model) {
    try {
      val root = cacheRoot(context)
      val totalDataBytes = StatFs(Environment.getDataDirectory().path).totalBytes
      val maxBytes = maxCacheBytesForStorage(totalDataBytes)
      enforceCacheBudget(
        cacheRoot = root,
        modelNormalizedName = model.normalizedName,
        versionKey = cacheVersionKey(model),
        maxCacheBytes = maxBytes,
      )
    } catch (e: Exception) {
      Log.w(TAG, "Failed to enforce LiteRT cache budget for '${model.name}': ${e.message}")
    }
  }

  /**
   * Removes cached artifacts for older versions of [modelNormalizedName], keeping only
   * [keepVersionKey]. Returns the number of version directories removed.
   */
  internal fun retireOlderVersionCaches(
    cacheRoot: File,
    modelNormalizedName: String,
    keepVersionKey: String,
  ): Int {
    val safeModel = SAFE_KEY_REGEX.replace(modelNormalizedName, "_").ifEmpty { "model" }
    val modelCacheDir = File(cacheRoot, safeModel)
    if (!modelCacheDir.isDirectory) return 0
    val safeKeep = SAFE_KEY_REGEX.replace(keepVersionKey, "_").ifEmpty { "default" }
    var removed = 0
    modelCacheDir.listFiles()?.forEach { entry ->
      if (entry.isDirectory && entry.name != safeKeep) {
        if (entry.deleteRecursively()) {
          removed++
        } else {
          Log.w(TAG, "Failed to remove retired cache dir: ${entry.absolutePath}")
        }
      }
    }
    return removed
  }

  fun retireOlderVersionCaches(context: Context, model: Model): Int {
    return try {
      retireOlderVersionCaches(
        cacheRoot = cacheRoot(context),
        modelNormalizedName = model.normalizedName,
        keepVersionKey = cacheVersionKey(model),
      )
    } catch (e: Exception) {
      Log.w(TAG, "Failed to retire older caches for '${model.name}': ${e.message}")
      0
    }
  }

  /** Deletes the entire cache directory for [modelNormalizedName]. */
  internal fun deleteModelCache(cacheRoot: File, modelNormalizedName: String): Boolean {
    val safeModel = SAFE_KEY_REGEX.replace(modelNormalizedName, "_").ifEmpty { "model" }
    val modelCacheDir = File(cacheRoot, safeModel)
    if (!modelCacheDir.exists()) return true
    return modelCacheDir.deleteRecursively()
  }

  fun deleteModelCache(context: Context, modelNormalizedName: String): Boolean {
    return try {
      deleteModelCache(cacheRoot(context), modelNormalizedName)
    } catch (e: Exception) {
      Log.w(TAG, "Failed to delete cache for '$modelNormalizedName': ${e.message}")
      false
    }
  }

  private fun touchMarker(dir: File, nowMs: Long) {
    val marker = File(dir, LAST_USED_MARKER)
    if (!marker.exists()) {
      marker.writeText(nowMs.toString())
    }
    marker.setLastModified(nowMs)
  }

  private data class CacheEntry(
    val dir: File,
    val lastUsedMs: Long,
    val sizeBytes: Long,
  )

  private fun evictLruIfNeeded(cacheRoot: File, activeDir: File, maxCacheBytes: Long) {
    if (!cacheRoot.isDirectory) return
    val activeCanonical = activeDir.canonicalFile
    val entries = mutableListOf<CacheEntry>()
    cacheRoot.listFiles()?.forEach { modelDir ->
      if (!modelDir.isDirectory) return@forEach
      modelDir.listFiles()?.forEach { versionDir ->
        if (!versionDir.isDirectory) return@forEach
        val marker = File(versionDir, LAST_USED_MARKER)
        val lastUsed = if (marker.exists()) marker.lastModified() else versionDir.lastModified()
        entries.add(CacheEntry(versionDir, lastUsed, directorySizeBytes(versionDir)))
      }
    }

    var totalBytes = entries.sumOf { it.sizeBytes }
    if (totalBytes <= maxCacheBytes) return

    val evictable = entries
      .filter { it.dir.canonicalFile != activeCanonical }
      .sortedBy { it.lastUsedMs }

    for (entry in evictable) {
      if (totalBytes <= maxCacheBytes) break
      val parent = entry.dir.parentFile
      if (entry.dir.deleteRecursively()) {
        totalBytes -= entry.sizeBytes
        Log.i(TAG, "Evicted LRU LiteRT cache dir ${entry.dir.absolutePath} (${entry.sizeBytes} bytes)")
        if (parent != null && parent.isDirectory && parent.listFiles().isNullOrEmpty()) {
          parent.delete()
        }
      }
    }
  }

  private fun directorySizeBytes(dir: File): Long {
    var total = 0L
    dir.walkTopDown().forEach { file ->
      if (file.isFile) total += file.length()
    }
    return total
  }

  private fun sha256Short(input: String): String {
    val digest = MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
    return digest.take(4).joinToString("") { "%02x".format(it) }
  }
}
