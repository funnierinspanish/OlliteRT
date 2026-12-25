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

import com.ollitert.llm.server.data.model.RequestLogEntry
import com.ollitert.llm.server.data.repository.RequestLogStore
import com.ollitert.llm.server.runtime.ConversationSignature
import com.ollitert.llm.server.runtime.ServerLlmModelHelper
import com.ollitert.llm.server.service.formats.ChatCompletionsFormat
import com.ollitert.llm.server.service.http.ResponseRenderer
import com.ollitert.llm.server.service.http.SseWriter
import com.ollitert.llm.server.service.inference.BridgeUtils
import com.ollitert.llm.server.service.inference.ConversationDispatchSession
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class PerformanceAuditFixesTest {

  @Before
  fun setUp() {
    RequestLogStore.resetForTesting()
  }

  @After
  fun tearDown() {
    RequestLogStore.resetForTesting()
  }

  @Test
  fun escapeSseTextReturnsSameInstanceWhenNoEscapingNeeded() {
    val plain = "Hello, world! 12345"
    assertSame("plain token should hit zero-allocation fast path", plain, BridgeUtils.escapeSseText(plain))
  }

  @Test
  fun escapeSseTextEscapesControlAndQuoteCharacters() {
    assertEquals("a\\nb\\tc\\\"d\\\\e\\ff", BridgeUtils.escapeSseText("a\nb\tc\"d\\e\u000Cf"))
    assertEquals("\\u0000\\u001f", BridgeUtils.escapeSseText("\u0000\u001f"))
  }

  @Test
  fun deltaChunkPrefixMatchesLegacyBuilderOutput() {
    val prefix = ResponseRenderer.buildChatStreamDeltaChunkPrefix("chatcmpl-1", "DeepSeek\"v1", 100L)
    val fast = ResponseRenderer.appendChatStreamDeltaChunk(prefix, "hello\nworld")
    val legacy = ResponseRenderer.buildChatStreamDeltaChunk("chatcmpl-1", "DeepSeek\"v1", 100L, "hello\nworld")
    assertEquals(legacy, fast)
  }

  @Test
  fun chatCompletionsFormatBatchesTerminalFramesIntoSingleEmit() = runBlocking {
    val emissions = mutableListOf<String>()
    val writer = object : SseWriter {
      override val isCancelled: Boolean = false
      override suspend fun emit(text: String) { emissions.add(text) }
      override suspend fun finish() {}
    }

    val format = ChatCompletionsFormat(
      modelName = "DeepSeek-R1-Distill-Qwen-1.5B",
      now = 123L,
      stopSequences = null,
      tools = null,
      json = Json { encodeDefaults = true },
      includeUsage = true,
    )

    format.emitCompletion(
      writer = writer,
      fullText = "hi",
      fullThinking = "",
      promptTokens = 10,
      completionTokens = 16,
      ttfbMs = 100,
      totalLatencyMs = 1000,
      maxTokens = 16,
      exactTokens = true,
    )

    assertEquals("terminal frames should be batched into 1 emit", 1, emissions.size)
    val frame = emissions.single()
    assertTrue(frame.contains("\"finish_reason\":\"length\""))
    assertTrue(frame.contains("\"completion_tokens\":16"))
    assertTrue(frame.endsWith(ResponseRenderer.SSE_DONE))
  }

  @Test
  fun cleanConversationReuseChecksStateAndExplicitSeed() {
    val sig = ConversationSignature(
      topK = 64,
      topP = 0.95f,
      temperature = 0.3f,
      systemInstructionText = null,
      hasTools = false,
      hasInitialMessages = false,
      constrainedDecoding = false,
      hasExplicitSeed = false,
    )

    assertTrue(ServerLlmModelHelper.isCleanSignatureMatch(true, true, sig, sig))
    assertFalse(ServerLlmModelHelper.isCleanSignatureMatch(false, true, sig, sig))
    assertFalse(ServerLlmModelHelper.isCleanSignatureMatch(true, false, sig, sig))
    assertFalse(ServerLlmModelHelper.isCleanSignatureMatch(true, true, sig, sig.copy(temperature = 0.7f)))
    assertFalse(ServerLlmModelHelper.isCleanSignatureMatch(true, true, sig, sig.copy(hasExplicitSeed = true)))
  }

  @Test
  fun requestLogStoreMetadataUpdateSkipsBodyBudgetEviction() {
    RequestLogStore.bodyBudgetChars = 5L
    RequestLogStore.add(RequestLogEntry(id = "e1", method = "POST", path = "/v1/chat/completions", requestBody = "1234567890", isPending = true))
    RequestLogStore.update("e1") { it.copy(isGenerating = true) }

    assertEquals(1, RequestLogStore.entries.value.size)
    assertTrue(RequestLogStore.entries.value.first().isGenerating)
  }

  @Test
  fun postResponseResetTriggersOnlyForNonReusableTurns() {
    assertFalse(
      ConversationDispatchSession.shouldSchedulePostResponseReset(
        hasImages = false,
        hasAudio = false,
        hasTools = false,
        hasResponseFormatSchema = false,
        stopSequenceTriggered = false,
        conversationReusable = true,
      )
    )
    assertTrue(ConversationDispatchSession.shouldSchedulePostResponseReset(true, false, false, false, false, true))
    assertTrue(ConversationDispatchSession.shouldSchedulePostResponseReset(false, true, false, false, false, true))
    assertTrue(ConversationDispatchSession.shouldSchedulePostResponseReset(false, false, true, false, false, true))
    assertTrue(ConversationDispatchSession.shouldSchedulePostResponseReset(false, false, false, true, false, true))
    assertTrue(ConversationDispatchSession.shouldSchedulePostResponseReset(false, false, false, false, true, true))
    assertTrue(ConversationDispatchSession.shouldSchedulePostResponseReset(false, false, false, false, false, false))
  }
}
