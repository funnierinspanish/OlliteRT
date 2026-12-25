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
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import com.ollitert.llm.server.common.ServerMetrics
import com.ollitert.llm.server.data.model.EventCategory
import com.ollitert.llm.server.data.model.LogLevel
import com.ollitert.llm.server.data.repository.RequestLogStore

private const val TAG = "OlliteRT.Thermal"
internal const val SUSTAINED_SEVERE_THRESHOLD_MS = 30_000L

internal data class ThermalSnapshot(
  val statusCode: Int,
  val statusLabel: String,
  val isThrottled: Boolean,
  val severeDurationMs: Long,
)

/**
 * Pure state machine tracking Android thermal status transitions and sustained
 * `THERMAL_STATUS_SEVERE` duration so CPU fallback threads can step down (4 -> 2)
 * during prolonged heat on 24/7 serving devices (e.g. Pixel 6 Pro).
 */
internal class ThermalStateTracker(
  private val sustainedSevereMs: Long = SUSTAINED_SEVERE_THRESHOLD_MS,
  private val nowMs: () -> Long = SystemClock::elapsedRealtime,
) {
  private var currentStatus: Int = -1
  private var severeSinceMs: Long? = null
  private var throttled: Boolean = false

  fun update(statusCode: Int): ThermalSnapshot {
    val now = nowMs()
    currentStatus = statusCode
    when {
      statusCode >= PowerManager.THERMAL_STATUS_CRITICAL -> {
        if (severeSinceMs == null) severeSinceMs = now
        throttled = true
      }
      statusCode == PowerManager.THERMAL_STATUS_SEVERE -> {
        val started = severeSinceMs ?: now.also { severeSinceMs = it }
        if (now - started >= sustainedSevereMs) {
          throttled = true
        }
      }
      statusCode in 0..PowerManager.THERMAL_STATUS_MODERATE -> {
        severeSinceMs = null
        throttled = false
      }
    }
    return snapshotAt(now)
  }

  fun evaluate(): ThermalSnapshot {
    val now = nowMs()
    val started = severeSinceMs
    if (currentStatus == PowerManager.THERMAL_STATUS_SEVERE && started != null && now - started >= sustainedSevereMs) {
      throttled = true
    }
    return snapshotAt(now)
  }

  private fun snapshotAt(now: Long): ThermalSnapshot {
    val duration = severeSinceMs?.let { (now - it).coerceAtLeast(0L) } ?: 0L
    return ThermalSnapshot(
      statusCode = currentStatus,
      statusLabel = thermalStatusLabel(currentStatus),
      isThrottled = throttled,
      severeDurationMs = duration,
    )
  }

  companion object {
    fun thermalStatusLabel(statusCode: Int): String = when (statusCode) {
      PowerManager.THERMAL_STATUS_NONE -> "none"
      PowerManager.THERMAL_STATUS_LIGHT -> "light"
      PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
      PowerManager.THERMAL_STATUS_SEVERE -> "severe"
      PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
      PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
      PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
      else -> "unknown"
    }
  }
}

/**
 * Monitors Android `PowerManager` thermal status (API 29+) and publishes telemetry
 * into [ServerMetrics] for `/health?metrics=true` and Prometheus `/metrics`.
 */
class ThermalMonitor(context: Context) {
  private val appContext = context.applicationContext ?: context
  private val tracker = ThermalStateTracker()
  private val handler = Handler(Looper.getMainLooper())
  private var powerManager: PowerManager? = null
  private var listener: PowerManager.OnThermalStatusChangedListener? = null
  private var lastLoggedThrottled = false
  private var lastLoggedStatus = -1
  private var started = false

  private val severeCheckRunnable = Runnable {
    val snap = tracker.evaluate()
    publish(snap)
  }

  fun start() {
    if (started) return
    val pm = try {
      appContext.getSystemService(Context.POWER_SERVICE) as? PowerManager
    } catch (e: Exception) {
      Log.w(TAG, "PowerManager unavailable for thermal monitoring: ${e.message}")
      null
    } ?: return
    powerManager = pm

    val cb = PowerManager.OnThermalStatusChangedListener { status ->
      val snap = tracker.update(status)
      scheduleSevereCheckIfNeeded(snap)
      publish(snap)
    }
    listener = cb
    try {
      pm.addThermalStatusListener(cb)
      val initial = tracker.update(pm.currentThermalStatus)
      scheduleSevereCheckIfNeeded(initial)
      publish(initial)
      started = true
      Log.i(TAG, "Thermal monitor started: status=${initial.statusLabel} (${initial.statusCode})")
    } catch (e: Exception) {
      Log.w(TAG, "Failed to register thermal status listener: ${e.message}")
      listener = null
    }
  }

  fun stop() {
    handler.removeCallbacks(severeCheckRunnable)
    val cb = listener
    val pm = powerManager
    listener = null
    started = false
    if (cb != null && pm != null) {
      try {
        pm.removeThermalStatusListener(cb)
      } catch (e: Exception) {
        Log.w(TAG, "Failed to unregister thermal status listener: ${e.message}")
      }
    }
  }

  private fun scheduleSevereCheckIfNeeded(snapshot: ThermalSnapshot) {
    handler.removeCallbacks(severeCheckRunnable)
    if (snapshot.statusCode == PowerManager.THERMAL_STATUS_SEVERE && !snapshot.isThrottled) {
      val remainingMs = (SUSTAINED_SEVERE_THRESHOLD_MS - snapshot.severeDurationMs).coerceAtLeast(1_000L)
      handler.postDelayed(severeCheckRunnable, remainingMs)
    }
  }

  private fun publish(snapshot: ThermalSnapshot) {
    ServerMetrics.setThermalStatus(
      statusCode = snapshot.statusCode,
      statusLabel = snapshot.statusLabel,
      throttled = snapshot.isThrottled,
    )
    if (snapshot.isThrottled != lastLoggedThrottled) {
      lastLoggedThrottled = snapshot.isThrottled
      val msg = if (snapshot.isThrottled) {
        "Thermal throttling active (status=${snapshot.statusLabel}, severeMs=${snapshot.severeDurationMs}) — CPU fallback threads step down"
      } else {
        "Thermal throttling cleared (status=${snapshot.statusLabel})"
      }
      Log.w(TAG, msg)
      RequestLogStore.addEvent(
        msg,
        level = if (snapshot.isThrottled) LogLevel.WARNING else LogLevel.INFO,
        category = EventCategory.SERVER,
      )
    } else if (snapshot.statusCode != lastLoggedStatus && snapshot.statusCode >= PowerManager.THERMAL_STATUS_SEVERE) {
      Log.w(TAG, "Thermal status changed: ${snapshot.statusLabel} (${snapshot.statusCode})")
    }
    lastLoggedStatus = snapshot.statusCode
  }
}
