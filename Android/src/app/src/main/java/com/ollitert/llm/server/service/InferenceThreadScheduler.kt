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
import android.os.Build
import android.os.PerformanceHintManager
import android.os.Process
import android.util.Log
import androidx.annotation.RequiresApi
import java.util.concurrent.AbstractExecutorService
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.ThreadFactory
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

private const val TAG = "OlliteRT.Scheduler"
private const val INFERENCE_THREAD_NAME = "OlliteRT-Inference"
private const val TARGET_WORK_DURATION_NS = 16_666_666L // ~16.6 ms

internal interface PerformanceHintHandle : AutoCloseable {
  fun reportActualWorkDuration(durationNs: Long)
}

@RequiresApi(Build.VERSION_CODES.S)
private class AndroidPerformanceHintHandle(
  private val session: PerformanceHintManager.Session,
) : PerformanceHintHandle {
  override fun reportActualWorkDuration(durationNs: Long) {
    try {
      session.reportActualWorkDuration(durationNs.coerceAtLeast(1L))
    } catch (_: Exception) {
      // Some vendor ADPF HALs throw transiently when screen/power state changes.
    }
  }

  override fun close() {
    try {
      session.close()
    } catch (_: Exception) {
      // Safe best-effort teardown.
    }
  }
}

/**
 * Single-thread inference executor with elevated priority and Android ADPF
 * (`PerformanceHintManager.Session`, API 31+) so screen-off serving stays scheduled
 * on performance cores rather than drifting to efficiency cores.
 */
internal class AdpfInferenceExecutor(
  private val delegate: ExecutorService,
  private val hintSessionFactory: (tid: Int) -> PerformanceHintHandle?,
  private val currentTid: () -> Int = { Process.myTid() },
  private val nanoTime: () -> Long = System::nanoTime,
) : AbstractExecutorService() {

  private val hintSessionRef = AtomicReference<PerformanceHintHandle?>(null)
  private val hintInitAttempted = AtomicBoolean(false)
  private val closed = AtomicBoolean(false)

  override fun execute(command: Runnable) {
    delegate.execute {
      val handle = ensureHintSession()
      val startNs = nanoTime()
      try {
        command.run()
      } finally {
        val elapsedNs = (nanoTime() - startNs).coerceAtLeast(1L)
        handle?.reportActualWorkDuration(elapsedNs)
      }
    }
  }

  private fun ensureHintSession(): PerformanceHintHandle? {
    if (closed.get()) return null
    val existing = hintSessionRef.get()
    if (existing != null) return existing
    if (!hintInitAttempted.compareAndSet(false, true)) return hintSessionRef.get()
    val created = try {
      hintSessionFactory(currentTid())
    } catch (e: Exception) {
      Log.w(TAG, "ADPF PerformanceHintManager session unavailable: ${e.message}")
      null
    }
    if (created != null) {
      if (closed.get() || !hintSessionRef.compareAndSet(null, created)) {
        created.close()
        return null
      }
    }
    return created
  }

  private fun closeHintSession() {
    closed.set(true)
    hintSessionRef.getAndSet(null)?.close()
  }

  override fun shutdown() {
    closeHintSession()
    delegate.shutdown()
  }

  override fun shutdownNow(): MutableList<Runnable> {
    closeHintSession()
    return delegate.shutdownNow()
  }

  override fun isShutdown(): Boolean = delegate.isShutdown

  override fun isTerminated(): Boolean = delegate.isTerminated

  override fun awaitTermination(timeout: Long, unit: TimeUnit): Boolean =
    delegate.awaitTermination(timeout, unit)
}

object InferenceThreadScheduler {

  internal fun createThreadFactory(
    threadName: String = INFERENCE_THREAD_NAME,
    setProcessPriority: () -> Unit = {
      try {
        Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY)
      } catch (_: Throwable) {
        // Ignored on JVM unit tests / restricted contexts.
      }
    },
  ): ThreadFactory = ThreadFactory { runnable ->
    Thread({
      setProcessPriority()
      runnable.run()
    }, threadName).apply {
      isDaemon = true
      priority = (Thread.NORM_PRIORITY + 2).coerceAtMost(Thread.MAX_PRIORITY)
    }
  }

  private fun createAndroidHintSession(context: Context, tid: Int): PerformanceHintHandle? {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return null
    val manager = context.getSystemService(PerformanceHintManager::class.java) ?: return null
    val session = manager.createHintSession(intArrayOf(tid), TARGET_WORK_DURATION_NS) ?: return null
    return AndroidPerformanceHintHandle(session)
  }

  fun createInferenceExecutor(context: Context): ExecutorService {
    val appContext = context.applicationContext ?: context
    val delegate = Executors.newSingleThreadExecutor(createThreadFactory())
    return AdpfInferenceExecutor(
      delegate = delegate,
      hintSessionFactory = { tid -> createAndroidHintSession(appContext, tid) },
    )
  }
}
