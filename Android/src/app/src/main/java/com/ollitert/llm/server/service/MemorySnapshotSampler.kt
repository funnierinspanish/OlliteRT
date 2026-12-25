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

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import com.ollitert.llm.server.common.ServerMetrics
import java.util.concurrent.atomic.AtomicLong

private const val TAG = "OlliteRT.MemorySampler"
private const val DEFAULT_MIN_INTERVAL_MS = 2_000L

internal data class MemorySnapshot(
  val nativeHeapBytes: Long,
  val appHeapUsedBytes: Long,
  val appTotalPssBytes: Long,
  val deviceAvailRamBytes: Long,
  val deviceTotalRamBytes: Long,
)

/**
 * Rate-limited headless memory sampler for `/metrics` so Prometheus memory gauges stay
 * populated even when the UI bottom navigation RAM bar is not visible.
 */
object MemorySnapshotSampler {

  private val lastSampledAtMs = AtomicLong(Long.MIN_VALUE)

  fun sampleIfStale(context: Context, minIntervalMs: Long = DEFAULT_MIN_INTERVAL_MS): Boolean {
    return sampleIfStale(
      minIntervalMs = minIntervalMs,
      nowMs = SystemClock.elapsedRealtime(),
      sampleProvider = { captureSnapshot(context) },
      sink = { snap ->
        ServerMetrics.updateMemorySnapshot(
          nativeHeapBytes = snap.nativeHeapBytes,
          appHeapUsedBytes = snap.appHeapUsedBytes,
          appTotalPssBytes = snap.appTotalPssBytes,
          deviceAvailRamBytes = snap.deviceAvailRamBytes,
          deviceTotalRamBytes = snap.deviceTotalRamBytes,
        )
      },
    )
  }

  internal fun sampleIfStale(
    minIntervalMs: Long,
    nowMs: Long,
    sampleProvider: () -> MemorySnapshot?,
    sink: (MemorySnapshot) -> Unit,
  ): Boolean {
    val prev = lastSampledAtMs.get()
    if (prev != Long.MIN_VALUE && nowMs - prev < minIntervalMs) {
      return false
    }
    if (!lastSampledAtMs.compareAndSet(prev, nowMs)) {
      return false
    }
    val snapshot = try {
      sampleProvider()
    } catch (e: Exception) {
      Log.w(TAG, "Failed to sample memory snapshot: ${e.message}")
      return false
    } ?: return false
    sink(snapshot)
    return true
  }

  internal fun resetForTesting() {
    lastSampledAtMs.set(Long.MIN_VALUE)
  }

  private fun captureSnapshot(context: Context): MemorySnapshot {
    val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
    val memInfo = ActivityManager.MemoryInfo()
    activityManager?.getMemoryInfo(memInfo)
    val deviceTotalBytes = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
      memInfo.advertisedMem
    } else {
      memInfo.totalMem
    }
    val rt = Runtime.getRuntime()
    return MemorySnapshot(
      nativeHeapBytes = Debug.getNativeHeapAllocatedSize(),
      appHeapUsedBytes = (rt.totalMemory() - rt.freeMemory()).coerceAtLeast(0L),
      appTotalPssBytes = Debug.getPss() * 1024L,
      deviceAvailRamBytes = memInfo.availMem,
      deviceTotalRamBytes = deviceTotalBytes,
    )
  }
}
