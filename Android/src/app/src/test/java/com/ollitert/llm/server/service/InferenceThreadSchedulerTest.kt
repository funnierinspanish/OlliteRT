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
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

class InferenceThreadSchedulerTest {

  @Test
  fun threadFactoryNamesAndElevatesPriority() {
    val priorityCalled = AtomicBoolean(false)
    val threadName = AtomicReference<String>()
    val threadPriority = AtomicInteger()
    val latch = CountDownLatch(1)

    val factory = InferenceThreadScheduler.createThreadFactory(
      setProcessPriority = { priorityCalled.set(true) },
    )
    factory.newThread {
      threadName.set(Thread.currentThread().name)
      threadPriority.set(Thread.currentThread().priority)
      latch.countDown()
    }.start()

    assertTrue(latch.await(5, TimeUnit.SECONDS))
    assertTrue(priorityCalled.get())
    assertEquals("OlliteRT-Inference", threadName.get())
    assertTrue(threadPriority.get() >= Thread.NORM_PRIORITY + 2)
  }

  @Test
  fun adpfExecutorReportsDurationAndClosesHandleOnShutdownNow() {
    val reported = mutableListOf<Long>()
    val closed = AtomicBoolean(false)
    val createdForTid = AtomicInteger(-1)
    val clock = AtomicLong(1_000_000L)

    val fakeHandle = object : PerformanceHintHandle {
      override fun reportActualWorkDuration(durationNs: Long) {
        synchronized(reported) { reported.add(durationNs) }
      }

      override fun close() {
        closed.set(true)
      }
    }

    val delegate = Executors.newSingleThreadExecutor(
      InferenceThreadScheduler.createThreadFactory(setProcessPriority = {}),
    )
    val executor = AdpfInferenceExecutor(
      delegate = delegate,
      hintSessionFactory = { tid ->
        createdForTid.set(tid)
        fakeHandle
      },
      currentTid = { 42 },
      nanoTime = { clock.getAndAdd(5_000_000L) },
    )

    val latch = CountDownLatch(2)
    executor.execute { latch.countDown() }
    executor.execute { latch.countDown() }

    assertTrue(latch.await(5, TimeUnit.SECONDS))
    assertEquals(42, createdForTid.get())
    // Give the finally block a moment to report the second duration.
    val deadline = System.currentTimeMillis() + 2_000
    while (synchronized(reported) { reported.size } < 2 && System.currentTimeMillis() < deadline) {
      Thread.sleep(10)
    }
    assertEquals(2, synchronized(reported) { reported.size })
    assertTrue(reported.all { it == 5_000_000L })

    executor.shutdownNow()
    assertTrue(closed.get())
    assertTrue(executor.isShutdown)
  }
}
