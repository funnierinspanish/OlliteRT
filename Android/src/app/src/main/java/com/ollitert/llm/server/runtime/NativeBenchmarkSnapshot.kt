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

/**
 * SDK-independent snapshot of native `Conversation.getBenchmarkInfo()` counters.
 * Kept free of LiteRT-LM imports so validation logic is pure JVM-testable on JDK 21+.
 */
data class NativeBenchmarkSnapshot(
  val prefillTokenCount: Int,
  val decodeTokenCount: Int,
  val prefillTokensPerSecond: Double,
  val decodeTokensPerSecond: Double,
  val timeToFirstTokenMs: Long,
)

/**
 * Validates and normalizes raw benchmark fields returned by `Conversation.getBenchmarkInfo()`.
 * Returns `null` when no meaningful native token count was recorded.
 */
fun createNativeBenchmarkSnapshot(
  prefillTokenCount: Int,
  decodeTokenCount: Int,
  prefillTokensPerSecond: Double,
  decodeTokensPerSecond: Double,
  timeToFirstTokenInSecond: Double,
): NativeBenchmarkSnapshot? {
  val safePrefill = prefillTokenCount.coerceAtLeast(0)
  val safeDecode = decodeTokenCount.coerceAtLeast(0)
  if (safePrefill == 0 && safeDecode == 0) return null

  val safePrefillSpeed = if (prefillTokensPerSecond.isFinite() && prefillTokensPerSecond >= 0.0) {
    prefillTokensPerSecond
  } else {
    0.0
  }
  val safeDecodeSpeed = if (decodeTokensPerSecond.isFinite() && decodeTokensPerSecond >= 0.0) {
    decodeTokensPerSecond
  } else {
    0.0
  }
  val ttfbMs = if (timeToFirstTokenInSecond.isFinite() && timeToFirstTokenInSecond > 0.0) {
    (timeToFirstTokenInSecond * 1000.0).toLong()
  } else {
    0L
  }
  return NativeBenchmarkSnapshot(
    prefillTokenCount = safePrefill,
    decodeTokenCount = safeDecode,
    prefillTokensPerSecond = safePrefillSpeed,
    decodeTokensPerSecond = safeDecodeSpeed,
    timeToFirstTokenMs = ttfbMs,
  )
}
